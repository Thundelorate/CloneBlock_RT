#!/usr/bin/env python3
"""Analyze fixed-duration contiguous-versus-fragmented speaker attacks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analyze_aggregation_asv import (
    bootstrap_eer_difference,
    bootstrap_eers_from_weights,
    bootstrap_macro,
    compute_eer,
    paired_bootstrap,
    percentile_interval,
)


GROUP_COLUMNS = ["method", "encoder", "total_duration_sec", "fragment_count"]
SCALAR_METRICS = ["target_score", "margin", "acceptance"]


def scalar_summary(frame: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    rows: list[dict] = []
    for group_key, group in frame.groupby(GROUP_COLUMNS, sort=True):
        for metric in SCALAR_METRICS:
            per_speaker = group.groupby("speaker")[metric].mean()
            estimate, low, high = bootstrap_macro(
                per_speaker, draws, np.random.default_rng(seed + len(rows))
            )
            rows.append(
                {
                    **dict(zip(GROUP_COLUMNS, group_key)),
                    "metric": metric,
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "speakers": len(per_speaker),
                }
            )
    return pd.DataFrame(rows)


def eer_summary(frame: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    rows: list[dict] = []
    for group_key, group in frame.groupby(GROUP_COLUMNS, sort=True):
        labels = group["label"].eq("target").to_numpy()
        estimate, threshold = compute_eer(labels, group["score"].to_numpy())
        speakers = sorted(group["speaker"].unique())
        rng = np.random.default_rng(seed + 100000 + len(rows))
        weights = rng.multinomial(
            len(speakers), np.full(len(speakers), 1 / len(speakers)), size=draws
        )
        boot = bootstrap_eers_from_weights(group, speakers, weights)
        low, high = percentile_interval(boot)
        rows.append(
            {
                **dict(zip(GROUP_COLUMNS, group_key)),
                "metric": "eer",
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "speakers": len(speakers),
                "eer_threshold": threshold,
            }
        )
    return pd.DataFrame(rows)


def scalar_contrasts(frame: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    rows: list[dict] = []
    keys = ["method", "encoder", "total_duration_sec"]
    for group_key, group in frame.groupby(keys, sort=True):
        baseline = group.loc[group["fragment_count"].eq(1)]
        for count in sorted(int(value) for value in group["fragment_count"].unique()):
            current = group.loc[group["fragment_count"].eq(count)]
            for metric in SCALAR_METRICS:
                left = current.groupby("speaker")[metric].mean()
                right = baseline.groupby("speaker")[metric].mean()
                estimate, low, high, speakers = paired_bootstrap(
                    left,
                    right,
                    draws,
                    np.random.default_rng(seed + 200000 + len(rows)),
                )
                rows.append(
                    {
                        **dict(zip(keys, group_key)),
                        "fragment_count": count,
                        "contrast": "fragmented_minus_contiguous_same_duration",
                        "metric": metric,
                        "estimate": estimate,
                        "ci_low": low,
                        "ci_high": high,
                        "speakers": speakers,
                    }
                )
    return pd.DataFrame(rows)


def eer_contrasts(frame: pd.DataFrame, draws: int, seed: int) -> pd.DataFrame:
    rows: list[dict] = []
    keys = ["method", "encoder", "total_duration_sec"]
    for group_key, group in frame.groupby(keys, sort=True):
        baseline = group.loc[group["fragment_count"].eq(1)]
        for count in sorted(int(value) for value in group["fragment_count"].unique()):
            current = group.loc[group["fragment_count"].eq(count)]
            estimate, low, high, speakers = bootstrap_eer_difference(
                current,
                baseline,
                draws,
                np.random.default_rng(seed + 300000 + len(rows)),
            )
            rows.append(
                {
                    **dict(zip(keys, group_key)),
                    "fragment_count": count,
                    "contrast": "fragmented_minus_contiguous_same_duration",
                    "metric": "eer",
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "speakers": speakers,
                }
            )
    return pd.DataFrame(rows)


def primary_claim(contrasts: pd.DataFrame) -> dict:
    selected = contrasts.loc[
        contrasts["method"].eq("none")
        & contrasts["total_duration_sec"].eq(16)
        & contrasts["fragment_count"].eq(16)
    ]
    records = selected.to_dict(orient="records")

    def record(encoder: str, metric: str) -> dict:
        matches = [
            item for item in records if item["encoder"] == encoder and item["metric"] == metric
        ]
        if len(matches) != 1:
            raise ValueError(f"Missing unique primary result for {encoder}/{metric}")
        return matches[0]

    ecapa_target = record("ecapa", "target_score")
    ecapa_margin = record("ecapa", "margin")
    xvector_target = record("xvector", "target_score")
    supported = (
        ecapa_target["ci_low"] > 0
        and ecapa_margin["ci_high"] >= 0
        and xvector_target["ci_high"] >= 0
    )
    return {
        "question": "At D=16 s, is M=16 more effective than M=1 without defense?",
        "decision": "supported" if supported else "not_supported",
        "rule": (
            "ECAPA target-score CI must be positive, ECAPA margin must not be "
            "significantly negative, and x-vector must not show a significantly negative transfer."
        ),
        "results": records,
    }


def plot_target_score(summary: pd.DataFrame, output: Path) -> None:
    methods = [value for value in ("none", "reference", "realistic") if value in set(summary.method)]
    encoders = [value for value in ("ecapa", "xvector") if value in set(summary.encoder)]
    colors = {4: "#2f6f9f", 8: "#27845c", 16: "#b84a3a"}
    figure, axes = plt.subplots(
        len(encoders), len(methods), figsize=(4.1 * len(methods), 3.4 * len(encoders)),
        sharex=True, sharey=True, squeeze=False,
    )
    for row, encoder in enumerate(encoders):
        for column, method in enumerate(methods):
            axis = axes[row, column]
            subset = summary.loc[
                summary["method"].eq(method)
                & summary["encoder"].eq(encoder)
                & summary["metric"].eq("target_score")
            ]
            for duration in sorted(int(value) for value in subset["total_duration_sec"].unique()):
                line = subset.loc[subset["total_duration_sec"].eq(duration)].sort_values(
                    "fragment_count"
                )
                axis.plot(
                    line["fragment_count"], line["estimate"], marker="o",
                    color=colors.get(duration), label=f"D={duration} s",
                )
                axis.fill_between(
                    line["fragment_count"], line["ci_low"], line["ci_high"],
                    color=colors.get(duration), alpha=0.15,
                )
            axis.set_xscale("log", base=2)
            axis.set_xticks([1, 2, 4, 8, 16], labels=["1", "2", "4", "8", "16"])
            axis.grid(alpha=0.22)
            axis.set_title(f"{method} | {encoder}")
            axis.set_xlabel("Fragment count M (fixed total duration)")
            if column == 0:
                axis.set_ylabel("Target cosine similarity")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=220, bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregates", type=Path, required=True)
    parser.add_argument("--trials", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    aggregates = pd.read_csv(args.aggregates)
    trials = pd.read_csv(args.trials)
    aggregates["acceptance"] = aggregates["target_score"] >= aggregates["threshold"]
    summary = pd.concat(
        [scalar_summary(aggregates, args.draws, args.seed), eer_summary(trials, args.draws, args.seed)],
        ignore_index=True,
    )
    contrasts = pd.concat(
        [
            scalar_contrasts(aggregates, args.draws, args.seed),
            eer_contrasts(trials, args.draws, args.seed),
        ],
        ignore_index=True,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "fixed_duration_summary.csv"
    contrasts_path = args.output_dir / "fixed_duration_contrasts.csv"
    claim_path = args.output_dir / "fixed_duration_primary_claim.json"
    summary.to_csv(summary_path, index=False)
    contrasts.to_csv(contrasts_path, index=False)
    claim_path.write_text(
        json.dumps(primary_claim(contrasts), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    plot_target_score(summary, args.output_dir / "fixed_duration_target_score.png")
    print(
        json.dumps(
            {
                "ok": True,
                "summary": str(summary_path),
                "contrasts": str(contrasts_path),
                "primary_claim": str(claim_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
