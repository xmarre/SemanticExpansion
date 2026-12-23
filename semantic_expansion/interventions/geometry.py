"""Compare the change that a name causes in text states with the natural differences between seeds.

A push along natural differences can only reach a plant if the change caused by its name has a part in the space of
these differences. ``report`` measures that part for the tokens that the generic and the named prompt share. No image is
generated, and the result describes states and not their effect.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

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


def share(changes: torch.Tensor, basis: torch.Tensor) -> list[float]:
    """Return the squared share of each change that lies in the row space of ``basis``."""
    _, singular, directions = torch.linalg.svd(basis, full_matrices=False)
    directions = directions[singular > 1e-4 * singular.max()]
    return ((changes @ directions.T).square().sum(1) / changes.square().sum(1).clamp_min(1e-24)).tolist()


def report(generic: Mapping, named: Mapping[str, Mapping], fit: int) -> list[dict]:
    """Describe each site and step.

    ``generic`` holds the fitted seeds and then the seeds of ``named``. ``natural`` is the share of unused generic seeds,
    an upper reference. ``random`` is the expected share of a random direction.
    """
    result = []
    for (site, step), state in generic.items():
        flat = state.flatten(1).double()
        fitted, held_out = flat[:fit], flat[fit:]
        mean = fitted.mean(0)
        basis, deviation = fitted - mean, held_out - mean
        row = {
            "site": site, "step": step, "random": (fit - 1) / flat.shape[1], "natural": share(deviation, basis),
            "natural_length": (deviation.norm(dim=1) / held_out.norm(dim=1)).tolist(), "named": {},
        }  # fmt: skip
        for name, found in named.items():
            change = found[site, step].flatten(1).double() - held_out
            row["named"][name] = {"share": share(change, basis), "length": (change.norm(dim=1) / held_out.norm(dim=1)).tolist()}
        result.append(row)
    return result


def seeds_of(plan: Mapping) -> tuple[list[int], list[int]]:
    """Return the fitted seeds and the seeds that compare names. None of them generates an image of the plan."""
    first, fit = plan["first_seed"], plan["fit_seeds"]
    return list(range(first, first + fit)), list(range(first + fit, first + fit + plan["name_seeds"]))


def measure(sampler, generic: str, names: Sequence[str], plan: Mapping) -> dict:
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
    return {"fit_seeds": fit, "name_seeds": compared, "places": report(base, named, len(fit))}
