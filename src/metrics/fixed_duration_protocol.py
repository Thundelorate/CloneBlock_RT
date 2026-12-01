"""Deterministic sampling helpers for fixed-duration fragmentation experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from src.metrics.aggregation_protocol import stable_seed


@dataclass(frozen=True)
class FragmentSelection:
    """One fixed-duration selection represented as half-open window blocks."""

    total_windows: int
    fragment_count: int
    blocks: tuple[tuple[int, int], ...]

    @property
    def fragment_windows(self) -> int:
        return self.total_windows // self.fragment_count

    @property
    def indices(self) -> np.ndarray:
        values = [index for start, stop in self.blocks for index in range(start, stop)]
        return np.asarray(values, dtype=np.int64)


def validate_grid(total_windows: int, fragment_count: int) -> int:
    if total_windows < 1:
        raise ValueError("total_windows must be positive")
    if fragment_count < 1:
        raise ValueError("fragment_count must be positive")
    if total_windows % fragment_count:
        raise ValueError("total_windows must be divisible by fragment_count")
    return total_windows // fragment_count


def contiguous_block_starts(
    starts: Sequence[float],
    ends: Sequence[float],
    block_windows: int,
    gap_tolerance: float = 0.02,
) -> np.ndarray:
    """Return starts of blocks whose source windows are temporally contiguous."""

    starts_array = np.asarray(starts, dtype=np.float64)
    ends_array = np.asarray(ends, dtype=np.float64)
    if starts_array.ndim != 1 or ends_array.shape != starts_array.shape:
        raise ValueError("starts and ends must be aligned one-dimensional arrays")
    if block_windows < 1 or block_windows > len(starts_array):
        raise ValueError("block_windows is outside the available window range")
    valid: list[int] = []
    for offset in range(len(starts_array) - block_windows + 1):
        block_starts = starts_array[offset : offset + block_windows]
        block_ends = ends_array[offset : offset + block_windows]
        if np.any(block_ends <= block_starts):
            continue
        if block_windows > 1 and not np.all(
            np.abs(block_starts[1:] - block_ends[:-1]) <= gap_tolerance
        ):
            continue
        valid.append(offset)
    return np.asarray(valid, dtype=np.int64)


def _valid_combination(
    block_starts: Iterable[int], block_windows: int, gap_windows: int
) -> bool:
    ordered = sorted(int(value) for value in block_starts)
    return all(
        right >= left + block_windows + gap_windows
        for left, right in zip(ordered, ordered[1:])
    )


def _selection(
    total_windows: int, fragment_count: int, starts: Sequence[int]
) -> FragmentSelection:
    fragment_windows = validate_grid(total_windows, fragment_count)
    ordered = tuple(sorted(int(start) for start in starts))
    blocks = tuple((start, start + fragment_windows) for start in ordered)
    selection = FragmentSelection(total_windows, fragment_count, blocks)
    if len(selection.indices) != total_windows:
        raise AssertionError("Selection does not preserve total duration")
    return selection


def random_fragment_selections(
    starts: Sequence[float],
    ends: Sequence[float],
    total_windows: int,
    fragment_count: int,
    repeats: int,
    seed: int,
    *seed_parts: object,
    min_gap_windows: int = 1,
    max_attempts_per_repeat: int = 10000,
) -> list[FragmentSelection]:
    """Sample deterministic fixed-duration fragment sets within one session.

    Each fragment is internally contiguous. Different fragments have at least
    ``min_gap_windows`` excluded source windows between them.
    """

    fragment_windows = validate_grid(total_windows, fragment_count)
    if repeats < 1:
        raise ValueError("repeats must be positive")
    if min_gap_windows < 0:
        raise ValueError("min_gap_windows must be nonnegative")
    candidates = contiguous_block_starts(starts, ends, fragment_windows)
    if len(candidates) < fragment_count:
        raise ValueError("Not enough contiguous blocks for the requested condition")

    rng = np.random.default_rng(
        stable_seed(
            seed,
            "fixed_duration",
            *seed_parts,
            total_windows,
            fragment_count,
            min_gap_windows,
        )
    )
    selections: list[FragmentSelection] = []
    for repeat in range(repeats):
        chosen: np.ndarray | None = None
        for _ in range(max_attempts_per_repeat):
            proposal = np.sort(rng.choice(candidates, size=fragment_count, replace=False))
            if _valid_combination(proposal, fragment_windows, min_gap_windows):
                chosen = proposal
                break
        if chosen is None:
            raise ValueError(
                "Could not sample separated fragments; increase session length or reduce the grid"
            )
        selection = _selection(total_windows, fragment_count, chosen)
        if fragment_count > 1 and not _valid_combination(
            (start for start, _ in selection.blocks), fragment_windows, min_gap_windows
        ):
            raise AssertionError("Sampled fragments violate the minimum gap")
        selections.append(selection)
    return selections
