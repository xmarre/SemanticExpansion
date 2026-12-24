"""Compare the change that a name causes in text states with the natural differences between seeds.

A push along natural differences can only reach a plant if the change caused by its name has a part in the space of
these differences. ``report`` measures that part for the tokens that the generic and the named prompt share. No image is
generated. The result is descriptive: overlap does not show that the model selects a concept through these states.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from semantic_expansion.backends import krea2 as k2
from semantic_expansion.interventions.session import Capture, Session


@torch.no_grad()
def states(transformer, encode, rows, text, seeds, sites, steps, config: k2.SamplingConfig, uncond, dtype, device, batch=4) -> dict:
    """Return ``(site, step) -> (seeds, shared tokens, dim)`` for the category and suffix tokens of one prompt."""
    shared = [*rows.rows("category"), *rows.rows("suffix")]
    guided, found = uncond if config.guidance else None, {}
    for i in range(0, len(seeds), batch):
        part = list(seeds[i : i + batch])
        cond = encode([text] * len(part))
        captures = [Capture(site, frozenset(steps), reduce=lambda s: s[:, shared].float()) for site in sites]
        noise = k2.initial_noise(part, config, dtype, device)
        with Session(transformer, cond, guided, captures=captures) as session:
            k2.denoise(session, noise, config.sigmas()[: max(steps) + 2], config, cond, guided)
        for (site, _, step), state in session.states.items():
            found.setdefault((site, step), []).append(state.cpu())
    return {key: torch.cat(parts) for key, parts in found.items()}


def share(changes: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    """Return the squared share of each change that lies in the span of orthonormal ``directions``."""
    return (changes @ directions.T).square().sum(1) / changes.square().sum(1).clamp_min(1e-24)


def principal(deviations: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Return orthonormal directions, strongest first, with the dimension and the effective rank of the deviations."""
    _, singular, directions = torch.linalg.svd(deviations, full_matrices=False)
    keep = singular > 1e-4 * singular.max()
    variance = singular[keep].square()
    p = variance / variance.sum()
    ranks = {
        "dimension": int(keep.sum()), "participation_ratio": float(1 / p.square().sum()),
        "entropy_rank": float(torch.exp(-(p * p.log()).sum())), "variance_shares": p.tolist(),
    }  # fmt: skip
    return directions[keep], ranks


def random_shares(change: torch.Tensor, directions: torch.Tensor, draws: int, seed: int) -> dict:
    """Share of random changes in the same space, so the dimension is matched.

    ``isotropic`` uses random directions. This equals a fixed change in random spaces of the same dimension.
    ``token_matched`` keeps the length of the change at each token, ``(tokens, dim)``, and draws only its direction.
    """
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn(draws, *change.shape, generator=generator, dtype=directions.dtype)
    matched = torch.nn.functional.normalize(noise, dim=-1) * change.norm(dim=-1, keepdim=True)
    result = {}
    for name, sample in (("isotropic", noise), ("token_matched", matched)):
        values = share(sample.flatten(1), directions)
        result[name] = {"mean": float(values.mean()), "p95": float(values.quantile(0.95))}
    return result


def report(generic: Mapping, named: Mapping[str, Mapping], fit: int, draws: int = 200) -> list[dict]:
    """Describe each site, step and normalization.

    ``generic`` holds the fitted seeds and then the seeds of ``named``. ``raw`` uses the states as they are, so tokens
    with long states dominate. ``token_scaled`` divides each token by the mean length of its generic states.
    ``natural`` is the share of unused generic seeds, an upper reference. ``by_dimension`` uses only the strongest
    directions, and a random direction is expected to reach ``k / size`` there.
    """
    result = []
    for (site, step), state in generic.items():
        for normalization in ("raw", "token_scaled"):
            scale = state[:fit].double().norm(dim=-1).mean(0)[:, None] if normalization == "token_scaled" else 1.0
            scaled = state.double() / scale
            fitted, held_out = scaled[:fit], scaled[fit:]
            mean, length = fitted.mean(0), held_out.flatten(1).norm(dim=1)
            directions, ranks = principal((fitted - mean).flatten(1))
            deviation = held_out - mean
            row = {
                "site": site, "step": step, "normalization": normalization, "size": mean.numel(), **ranks,
                "natural": share(deviation.flatten(1), directions).tolist(),
                "natural_length": (deviation.flatten(1).norm(dim=1) / length).tolist(), "named": {},
            }  # fmt: skip
            for name, found in named.items():
                change = found[site, step].double() / scale - held_out
                flat = change.flatten(1)
                row["named"][name] = {
                    "share": share(flat, directions).tolist(), "length": (flat.norm(dim=1) / length).tolist(),
                    "by_dimension": {
                        str(k): float(share(flat, directions[:k]).mean()) for k in (1, 2, 4, 8) if k < len(directions)
                    },
                    "random": random_shares(change[0], directions, draws, seed=step),
                }  # fmt: skip
            result.append(row)
    return result


def seeds_of(plan: Mapping) -> tuple[list[int], list[int]]:
    """Return the fitted seeds and the seeds that compare names. None of them generates an image of the plan."""
    first, fit = plan["first_seed"], plan["fit_seeds"]
    return list(range(first, first + fit)), list(range(first + fit, first + fit + plan["name_seeds"]))


def measure(sampler, generic: str, names: Sequence[str], plan: Mapping, store: Path | None = None) -> dict:
    """Measure the states of one generic prompt and its named versions. ``store`` keeps the states for later analysis."""
    fit, compared = seeds_of(plan)
    steps = range(sampler.config.steps)

    def run(text, seeds):
        rows = sampler.rows_of(generic, text)
        return states(
            sampler.transformer, sampler.text.encode, rows, text, seeds, plan["sites"], steps, sampler.config, sampler.uncond,
            sampler.dtype, sampler.device,
        )  # fmt: skip

    base = run(generic, [*fit, *compared])
    named = {name: run(f"{generic}, {name}", compared) for name in names}
    if store is not None:
        store.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"generic": base, "named": named}, store)
    return {"fit_seeds": fit, "name_seeds": compared, "places": report(base, named, len(fit))}
