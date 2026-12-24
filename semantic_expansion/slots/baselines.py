"""Operators without a trained network: move a prompt towards specific names with statistics of the training names."""

from __future__ import annotations

from collections.abc import Sequence

import torch

FORMS = ("mean", "gaussian", "moved", "dictionary")


class Transition:
    """Predict the centre of a category from its prompt state and add a deviation that was seen in training.

    ``prompts`` is ``(categories, dim)``. ``targets`` holds ``(names, tokens, dim)`` for each category, with one token
    count. The centre comes from a ridge regression. ``gaussian`` samples the pooled covariance of the deviations,
    ``moved`` copies one deviation from a training category, and ``dictionary`` copies a name of the nearest category.
    """

    def __init__(self, prompts: torch.Tensor, targets: Sequence[torch.Tensor], ridge: float = 1.0):
        x, y = prompts.double(), torch.stack([t.double().mean(0).flatten() for t in targets])
        self.shape, self.targets, self.prompts = targets[0].shape[1:], targets, x
        self.x_mean, self.y_mean = x.mean(0), y.mean(0)
        x, y = x - self.x_mean, y - self.y_mean
        gram = x @ x.T
        penalty = ridge * gram.diagonal().mean() * torch.eye(len(x), dtype=x.dtype)
        self.weights = x.T @ torch.linalg.solve(gram + penalty, y)
        self.deviations = torch.cat([t.double().flatten(1) - t.double().mean(0).flatten() for t in targets])

    def sample(self, form: str, prompt: torch.Tensor, count: int, generator: torch.Generator) -> torch.Tensor:
        if form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}, got {form!r}")
        prompt = prompt.double()
        if form == "dictionary":
            similarity = torch.cosine_similarity(self.prompts - self.x_mean, (prompt - self.x_mean)[None])
            known = self.targets[int(similarity.argmax())]
            return known[torch.randint(len(known), (count,), generator=generator)].float()
        centre = self.y_mean + (prompt - self.x_mean) @ self.weights
        d = self.deviations
        if form == "mean":
            moves = torch.zeros(count, d.shape[1], dtype=d.dtype)
        elif form == "moved":
            moves = d[torch.randint(len(d), (count,), generator=generator)]
        else:
            moves = torch.randn(count, len(d), generator=generator, dtype=d.dtype) @ d / len(d) ** 0.5
        return (centre + moves).unflatten(1, self.shape).float()
