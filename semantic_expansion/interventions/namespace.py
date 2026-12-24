"""Test whether plant states can come from other names: linear reconstruction and random samples of name states.

The encoder reads each bare name after one unrelated context. Only the tokens of the name itself are used, without the
comma. This is a diagnostic fit to encoder states. It trains nothing and it is not an adapter.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence

import torch

FORMS = ("name", "span", "sampled-plants", "sampled-other", "sampled-random", "mean-plants")
# These forms use no target name.
UNNAMED = tuple(form for form in FORMS if form not in ("name", "span"))


def affine_span(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mean and an orthonormal basis of ``(tokens, taps, dim)`` for each tap, as ``(taps, dim, rank)``."""
    x = tokens.double().transpose(0, 1)
    mean = x.mean(1, keepdim=True)
    u, s, _ = torch.linalg.svd((x - mean).transpose(1, 2), full_matrices=False)
    # Centering removes one direction. Equal tokens can remove more.
    return mean, u * (s > 1e-6 * s[:, :1])[:, None]


def project(tokens: torch.Tensor, span: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """Replace each token by its nearest point in the span, for each tap separately."""
    mean, basis = span
    x = tokens.double().transpose(0, 1) - mean
    return (x @ basis @ basis.transpose(1, 2) + mean).transpose(0, 1)


def with_length_of(state: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Restore the vector length of every token and tap, so that a projection does not fail only because it is shorter."""
    return state * reference.norm(dim=-1, keepdim=True) / state.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def captured(tokens: torch.Tensor, spans: Mapping[str, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Return for each span and tap the explained share of the squared distance to the centre of all spans.

    The common centre gives every span the same reference, so a higher share always means a smaller remaining error.
    """
    tokens = tokens.double()
    centre = torch.stack([mean for mean, _ in spans.values()]).mean(0)
    total = (tokens.transpose(0, 1) - centre).square().sum((1, 2))
    return {key: 1 - (tokens - project(tokens, span)).square().sum((0, 2)) / total for key, span in spans.items()}


def draw(blocks: torch.Tensor, semantic_seed: int, sample_seed: int) -> torch.Tensor:
    """Sample one block from the Gaussian with the mean and covariance of ``(names, tokens, taps, dim)``.

    Tokens and taps vary together. The draw depends on both seeds, and not on batching or the diffusion noise.
    """
    digest = hashlib.sha256(f"{semantic_seed}/{sample_seed}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:7], "big"))
    weights = torch.randn(len(blocks), generator=generator, dtype=torch.float64)
    blocks = blocks.double()
    mean = blocks.mean(0)
    return mean + torch.einsum("n,n...->...", weights, blocks - mean) / math.sqrt(len(blocks) - 1)


def random_like(state: torch.Tensor, mean: torch.Tensor, semantic_seed: int, sample_seed: int) -> torch.Tensor:
    """Keep the mean and replace the direction of the deviation by a random one.

    The deviation has the length of the original one, and the result has the vector length of ``state``, for every token
    and tap. Only the direction differs, so this tests whether the covariance of the names matters.
    """
    digest = hashlib.sha256(f"random/{semantic_seed}/{sample_seed}".encode()).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:7], "big"))
    noise = torch.randn(state.shape, generator=generator, dtype=torch.float64)
    return with_length_of(mean + with_length_of(noise, state - mean), state)


def matched_tokens(first: Sequence[torch.Tensor], second: Sequence[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    """Join the tokens of two sets of names and keep an equal number from each, spread over the whole set."""
    joined = [torch.cat(list(blocks)) for blocks in (first, second)]
    count = min(len(j) for j in joined)
    return tuple(j[torch.linspace(0, len(j) - 1, count).round().long()] for j in joined)


class NameSpace:
    """Name states of two sets of names, held on the CPU.

    ``held_out`` maps names to states that only the reconstruction arm and the report read. They are encoded after the
    fit is complete and never enter a span, a mean, a covariance or a draw.
    """

    def __init__(self, encode, rows_of, context: str, fit: Mapping[str, Sequence[str]], held_out: Sequence[str]):
        self.context, self.fit = context, {key: tuple(names) for key, names in fit.items()}
        if set(self.fit) != {"plants", "other"}:
            raise ValueError("the fit needs the two sets plants and other")
        names = [*self.fit["plants"], *self.fit["other"]]
        if len({*names, *held_out}) != len(names) + len(set(held_out)):
            raise ValueError("a name occurs twice in the fit sets, or it is held out and in the fit")
        self.states = self._encode(encode, rows_of, names)
        blocks = {key: [self.states[n] for n in names] for key, names in self.fit.items()}
        self.spans = dict(zip(("plants", "other"), map(affine_span, matched_tokens(blocks["plants"], blocks["other"]))))
        self.held_out = self._encode(encode, rows_of, list(dict.fromkeys(held_out)))

    def _encode(self, encode, rows_of, names: Sequence[str], batch: int = 16) -> dict[str, torch.Tensor]:
        states = {}
        for i in range(0, len(names), batch):
            part = names[i : i + batch]
            texts = [f"{self.context}, {name}" for name in part]
            embeds = encode(texts).embeds
            for j, (name, text) in enumerate(zip(part, texts)):
                # The first token of the addition is its comma.
                states[name] = embeds[j, rows_of(self.context, text).rows("name")[1:]].float().cpu()
        return states

    def added(self, parameters: dict, seeds: Sequence[int]) -> torch.Tensor:
        """Return the rows to append, as ``(batch, tokens, taps, dim)``."""
        form = parameters["donor_form"]
        if form in UNNAMED:
            return self.unnamed(form, parameters["sampled_tokens"], parameters["semantic_seed"], seeds)
        (text,) = parameters["donor_texts"]
        state = self.held_out[text.removeprefix(f"{self.context}, ")]
        if form == "span":
            state = with_length_of(project(state, self.spans["plants"]), state).float()
        return state[None].expand(len(seeds), -1, -1, -1)

    def unnamed(self, form: str, tokens: int, semantic_seed: int, seeds: Sequence[int]) -> torch.Tensor:
        """Build one block per seed from the fitted names alone."""
        blocks = self.blocks("other" if form == "sampled-other" else "plants", tokens)
        mean = blocks.double().mean(0)
        if form == "mean-plants":
            lengths = blocks.double().norm(dim=-1, keepdim=True).mean(0)
            return (mean * lengths / mean.norm(dim=-1, keepdim=True)).float()[None].expand(len(seeds), -1, -1, -1)
        states = [draw(blocks, semantic_seed, seed) for seed in seeds]
        if form == "sampled-random":
            states = [random_like(state, mean, semantic_seed, seed) for state, seed in zip(states, seeds)]
        return torch.stack(states).float()

    def blocks(self, key: str, tokens: int) -> torch.Tensor:
        """Stack the names of one set that have this token count. Both sets give the same number of names."""
        found = {k: [self.states[n] for n in names if len(self.states[n]) == tokens] for k, names in self.fit.items()}
        count = min(map(len, found.values()))
        if count < 2:
            raise ValueError(f"fewer than two fitted names of a set have {tokens} tokens")
        return torch.stack(found[key])[torch.linspace(0, len(found[key]) - 1, count).round().long()]


def similarity(space: NameSpace, block: torch.Tensor, names: Sequence[str]) -> dict[str, float]:
    """Compare one added block with held-out names: cosine of the token means after centering, median over taps."""
    centre = torch.cat([space.states[n] for n in space.fit["plants"]]).double().mean(0)
    direction = block.double().mean(0) - centre
    return {
        name: median(torch.cosine_similarity(direction, space.held_out[name].double().mean(0) - centre, dim=-1).tolist())
        for name in names
    }


def report(space: NameSpace, targets: Sequence[str], folds: int = 10) -> dict:
    """Measure on the encoder alone how much of a name that was not fitted the other names explain.

    Every fitted plant name is left out once. Both spans of a fold have the same number of tokens. ``advantage`` counts
    the names that the other plants explain better than the unrelated names, with a one-sided sign test. This describes
    the encoder only. It cannot show whether the image transformer can use a constructed state.
    """
    plants, other = space.fit["plants"], space.fit["other"]
    rows: dict[str, dict[str, list[float]]] = {}
    for fold in range(folds):
        kept = [space.states[n] for i, n in enumerate(plants) if i % folds != fold]
        spans = dict(zip(("plants", "other"), map(affine_span, matched_tokens(kept, [space.states[n] for n in other]))))
        for name in plants[fold::folds]:
            rows[name] = {key: share.tolist() for key, share in captured(space.states[name], spans).items()}
    wins = sum(median(r["plants"]) > median(r["other"]) for r in rows.values())
    n = len(rows)
    return {
        "context": space.context,
        "span_tokens": min(sum(len(space.states[x]) for x in names) for names in (plants, other)),
        "left_out_plants": {
            "n": n,
            "median_captured": {k: median([median(r[k]) for r in rows.values()]) for k in ("plants", "other")},
            "median_captured_by_tap": {
                k: [median(list(tap)) for tap in zip(*(r[k] for r in rows.values()))] for k in ("plants", "other")
            },
            "advantage": wins,
            "p_value": sum(math.comb(n, k) for k in range(wins, n + 1)) / 2**n,
        },
        "targets": {t: {k: share.tolist() for k, share in captured(space.held_out[t], space.spans).items()} for t in targets},
    }


def median(values: Sequence[float]) -> float:
    return torch.tensor(list(values), dtype=torch.float64).quantile(0.5).item()


AddedStates = Callable[[dict, Sequence[int]], torch.Tensor]
