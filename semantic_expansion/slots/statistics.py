"""Statistics of the encoder taps for each token role, over names that training may see.

A module that writes taps needs their mean, scale and covariance (``docs/architecture/injected-conditioning.md``).
"""

from __future__ import annotations

import torch


class Moments:
    """Running first and second moments of ``(rows, taps, dim)`` on the device of the first rows."""

    def __init__(self) -> None:
        self.rows, self.total, self.outer, self.lengths = 0, 0.0, 0.0, []

    def add(self, taps: torch.Tensor) -> None:
        x = taps.double()
        self.rows += len(x)
        self.total = self.total + x.sum(0)
        self.outer = self.outer + torch.einsum("nki,nkj->kij", x, x)
        self.lengths.append(x.norm(dim=-1).cpu())

    def result(self) -> dict[str, torch.Tensor]:
        """Mean, deviation and length for each tap, and the covariance spectrum in falling order."""
        mean = self.total / self.rows
        spectrum = []
        for outer, m in zip(self.outer, mean):
            covariance = outer / self.rows - torch.outer(m, m)
            spectrum.append(torch.linalg.eigvalsh(covariance).flip(0).clamp_min(0))
        variance = self.outer.diagonal(dim1=1, dim2=2) / self.rows - mean.square()
        return {
            "mean": mean.float().cpu(),
            "std": variance.clamp_min(0).sqrt().float().cpu(),
            "spectrum": torch.stack(spectrum).float().cpu(),
            "lengths": torch.cat(self.lengths).float(),
        }


def summary(result: dict[str, torch.Tensor]) -> list[dict]:
    """A few numbers for each tap. ``rank`` is the participation ratio of the spectrum."""
    out = []
    for mean, std, spectrum, lengths in zip(result["mean"], result["std"], result["spectrum"], result["lengths"].T):
        s, variance = spectrum.double(), std.double().square()
        total = float(s.sum())
        shares = s.cumsum(0) / max(total, 1e-30)
        out.append({
            "rows": len(lengths),
            "length_mean": float(lengths.mean()),
            "length_min": float(lengths.min()),
            "length_max": float(lengths.max()),
            "length_of_mean": float(mean.norm()),
            "deviation": total**0.5,
            "rank": total**2 / max(float(s.square().sum()), 1e-30),
            "directions_for_90_percent": int((shares < 0.9).sum()) + 1,
            "largest_dimension_share": float(variance.max()) / max(total, 1e-30),
        })  # fmt: skip
    return out
