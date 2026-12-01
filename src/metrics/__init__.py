"""Metric interfaces with optional audio dependencies loaded on demand."""

from __future__ import annotations

from typing import Any

__all__ = ["ASRMetric", "SpeakerMetric", "cosine_sim", "compute_eer"]


def __getattr__(name: str) -> Any:
    if name == "ASRMetric":
        from .asr import ASRMetric

        return ASRMetric
    if name in {"SpeakerMetric", "cosine_sim", "compute_eer"}:
        from .speaker import SpeakerMetric, compute_eer, cosine_sim

        return {
            "SpeakerMetric": SpeakerMetric,
            "cosine_sim": cosine_sim,
            "compute_eer": compute_eer,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
