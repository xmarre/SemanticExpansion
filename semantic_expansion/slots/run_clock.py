"""Dual-clock timing helper avoiding CLOCK_REALTIME vs CLOCK_MONOTONIC skew.

Timed runners previously mixed ``time.time()`` for loop elapsed timestamps with
``time.monotonic()`` for per-image ``wall_time_s``. On hosts with periodic VM
pauses, wall-clock jumps appear inside ``delta - wall_time_s`` and mimic
Python/IO stalls. Recording both clocks explicitly separates external wall-clock
jumps from code execution time.
"""

from __future__ import annotations

import time
from collections.abc import Callable


class DualClock:
    """Tracks monotonic and epoch elapsed seconds from a single start point."""

    def __init__(
        self,
        *,
        monotonic_fn: Callable[[], float] = time.monotonic,
        epoch_fn: Callable[[], float] = time.time,
        started_epoch: float | None = None,
    ) -> None:
        self._mono = monotonic_fn
        self._epoch = epoch_fn
        self.start_mono = monotonic_fn()
        self.start_epoch = epoch_fn() if started_epoch is None else started_epoch

    def elapsed_monotonic(self) -> float:
        return self._mono() - self.start_mono

    def elapsed_epoch(self) -> float:
        return self._epoch() - self.start_epoch

    def snapshot(self) -> dict[str, float]:
        mono = self.elapsed_monotonic()
        epoch = self.elapsed_epoch()
        return {
            "monotonic_s": round(mono, 3),
            "epoch_s": round(epoch, 3),
            "clock_gap_s": round(epoch - mono, 3),
        }
