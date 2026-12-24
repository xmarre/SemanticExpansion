"""Enlarge the part of a text state that depends on the noise.

The text states of one prompt are equal for all seeds until block 0. After it, each seed has its own state, because text
tokens read the image tokens. ``amplified`` moves a state further away from the mean over reference seeds. ``random``
moves it by the same length in a random direction. No names, no other prompts and no other images of the batch are used.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import torch

from semantic_expansion.backends import krea2 as k2
from semantic_expansion.interventions.session import Capture, Session, StateEdit

FORMS = ("amplified", "random")


class References:
    """Mean text states of the unchanged prompt over reference seeds, for each site and step."""

    def __init__(
        self, transformer, cond: k2.TextConditioning, seeds: Sequence[int], sites: Sequence[str], steps: Sequence[int],
        config: k2.SamplingConfig, uncond, dtype, device, batch: int = 4,
    ):  # fmt: skip
        if len(seeds) < 2 or cond.embeds.shape[0] != 1:
            raise ValueError("references need one prompt and at least two seeds")
        self.seeds, self.valid = tuple(seeds), cond.mask[0].cpu()
        guided = uncond if config.guidance else None
        states: dict[tuple[str, int], list[torch.Tensor]] = {(site, step): [] for site in sites for step in steps}
        with torch.no_grad():
            for i in range(0, len(seeds), batch):
                part = list(seeds[i : i + batch])
                # The session finds the branch from the storage, so it needs the conditioning that the model reads.
                expanded = k2.TextConditioning(cond.embeds.repeat(len(part), 1, 1, 1), cond.mask.repeat(len(part), 1))
                captures = [Capture(site, frozenset(steps), reduce=lambda s: s[:, self.valid.to(s.device)].float()) for site in sites]
                noise = k2.initial_noise(part, config, dtype, device)
                with Session(transformer, expanded, guided, captures=captures) as session:
                    k2.denoise(session, noise, config.sigmas()[: max(steps) + 2], config, expanded, guided)
                for key, found in states.items():
                    found.append(session.states[key[0], "cond", key[1]].cpu())
        joined = {key: torch.cat(found) for key, found in states.items()}
        self.mean = {key: state.mean(0) for key, state in joined.items()}
        self.spread = {key: _spread(state) for key, state in joined.items()}


def _spread(state: torch.Tensor) -> dict[str, float]:
    """Describe how much the states of ``(seeds, tokens, dim)`` differ between seeds."""
    deviation = (state - state.mean(0)).norm(dim=-1)
    unit = torch.nn.functional.normalize(state.flatten(1), dim=-1)
    n = len(state)
    return {
        "deviation_over_length": float((deviation / state.norm(dim=-1).clamp_min(1e-12)).mean()),
        "mean_cosine_between_seeds": float(((unit @ unit.T).sum() - n) / (n * (n - 1))),
    }


def push(state: torch.Tensor, mean: torch.Tensor, gain: float, form: str, keys: Sequence[str]) -> torch.Tensor:
    """Move ``(batch, tokens, dim)`` by ``gain - 1`` times the length of its deviation from the mean, for each token."""
    deviation = state - mean
    if form == "amplified":
        return state + (gain - 1) * deviation
    if form != "random":
        raise ValueError(f"unknown form {form!r}")
    directions = []
    for key in keys:
        seed = int.from_bytes(hashlib.sha256(key.encode()).digest()[:7], "big")
        directions.append(torch.randn(state.shape[1:], generator=torch.Generator().manual_seed(seed)))
    direction = torch.nn.functional.normalize(torch.stack(directions).to(state), dim=-1)
    return state + (gain - 1) * deviation.norm(dim=-1, keepdim=True) * direction


def edit(parameters: dict, site: str, references: References, seeds: Sequence[int], steps: frozenset[int]) -> StateEdit:
    """Change the valid text tokens after one transformer block. The change of an image does not depend on its batch."""
    if set(references.seeds) & set(seeds):
        raise ValueError("a generated seed is also a reference seed")
    # One direction per image for all steps, so that the random push adds up over steps like the amplified one.
    keys = [f"{parameters['semantic_seed']}/{seed}" for seed in seeds]

    def change(state: torch.Tensor, context) -> torch.Tensor:
        valid = references.valid.to(state.device)
        mean = references.mean[site, context.step].to(state.device)
        out = state.clone()
        out[:, valid] = push(state[:, valid].float(), mean, parameters["gain"], parameters["form"], keys).to(state.dtype)
        return out

    return StateEdit(site, change, steps=steps)


def report(references: References) -> dict:
    return {
        "reference_seeds": list(references.seeds),
        "spread": [{"site": site, "step": step, **values} for (site, step), values in references.spread.items()],
    }
