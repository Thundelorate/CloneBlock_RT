#!/usr/bin/env python3
"""Audit fixed-duration experiment structure, pairing, scores, and hashes."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


KEY = [
    "method",
    "encoder",
    "speaker",
    "attack_session",
    "total_duration_sec",
    "fragment_count",
    "repeat",
    "selection_id",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fail(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit_split(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    aggregates_path = Path(manifest["outputs"]["aggregates"])
    trials_path = Path(manifest["outputs"]["trials"])
    fail(aggregates_path.is_file(), f"Missing aggregates: {aggregates_path}")
    fail(trials_path.is_file(), f"Missing trials: {trials_path}")
    fail(sha256(aggregates_path) == manifest["outputs"]["aggregates_sha256"], "Aggregate hash mismatch")
    fail(sha256(trials_path) == manifest["outputs"]["trials_sha256"], "Trial hash mismatch")

    rows = pd.read_csv(aggregates_path)
    trials = pd.read_csv(trials_path)
    required_rows = set(KEY) | {
        "enrollment_session",
        "fragment_duration_sec",
        "selected_blocks",
        "selected_duration_sec",
        "target_score",
        "margin",
        "threshold",
    }
    required_trials = set(KEY) | {"enrollment_speaker", "label", "score"}
    fail(required_rows <= set(rows), f"Missing aggregate columns: {sorted(required_rows - set(rows))}")
    fail(required_trials <= set(trials), f"Missing trial columns: {sorted(required_trials - set(trials))}")
    fail(not rows.duplicated(KEY).any(), "Duplicate aggregate keys")
    fail(np.isfinite(rows[["target_score", "margin", "threshold"]]).all().all(), "Nonfinite aggregate metric")
    fail(np.isfinite(trials["score"]).all(), "Nonfinite trial score")
    fail(set(rows["method"]) == {"none", "reference", "realistic"}, "Unexpected methods")
    fail(set(rows["encoder"]) == {"ecapa", "xvector"}, "Unexpected encoders")
    fail((rows["enrollment_session"] != rows["attack_session"]).all(), "Enrollment/attack session leakage")

    protocol = manifest["protocol"]
    repeats = int(protocol["random_repeats"])
    durations = [int(value) for value in protocol["total_durations_sec"]]
    expected_conditions = {
        (duration, int(count))
        for duration in durations
        for count in protocol["fragment_counts"][str(duration)]
    }
    actual_conditions = set(
        zip(rows["total_duration_sec"].astype(int), rows["fragment_count"].astype(int))
    )
    fail(actual_conditions == expected_conditions, "Condition grid mismatch")
    sessions = rows[["speaker", "attack_session"]].drop_duplicates()
    expected_rows = len(sessions) * len(expected_conditions) * repeats * 3 * 2
    fail(len(rows) == expected_rows, f"Aggregate row count {len(rows)} != {expected_rows}")
    fail(len(trials) == len(rows) * len(manifest["speakers"]), "Trial row count mismatch")

    shared_key = ["speaker", "attack_session", "total_duration_sec", "fragment_count", "repeat"]
    shared = rows.groupby(shared_key, sort=False).agg(
        selection_ids=("selection_id", "nunique"),
        selected_blocks=("selected_blocks", "nunique"),
        copies=("selection_id", "size"),
    )
    fail((shared["selection_ids"] == 1).all(), "Selections differ across methods or encoders")
    fail((shared["selected_blocks"] == 1).all(), "Blocks differ across methods or encoders")
    fail((shared["copies"] == 6).all(), "Each selection must appear for 3 methods x 2 encoders")
    fail(np.allclose(rows["selected_duration_sec"], rows["total_duration_sec"], atol=1e-6), "Total duration mismatch")
    fail(
        np.allclose(
            rows["fragment_duration_sec"],
            rows["total_duration_sec"] / rows["fragment_count"],
            atol=1e-8,
        ),
        "Fragment duration mismatch",
    )

    for record in rows.drop_duplicates(shared_key).itertuples(index=False):
        blocks = json.loads(record.selected_blocks)
        duration = int(record.total_duration_sec)
        count = int(record.fragment_count)
        fragment = duration // count
        fail(len(blocks) == count, "Fragment count does not match serialized blocks")
        fail(all(int(stop) - int(start) == fragment for start, stop in blocks), "Block length mismatch")
        fail(
            all(int(right[0]) - int(left[1]) >= (1 if count > 1 else 0) for left, right in zip(blocks, blocks[1:])),
            "Fragment gap is below the frozen minimum",
        )

    labels = trials.groupby(KEY, sort=False)["label"].agg(
        count="size", targets=lambda values: int((values == "target").sum())
    )
    fail((labels["count"] == len(manifest["speakers"])).all(), "Wrong trials per aggregate")
    fail((labels["targets"] == 1).all(), "Each aggregate must have exactly one target trial")
    target = trials.loc[trials["label"].eq("target"), KEY + ["score"]]
    compared = rows[KEY + ["target_score"]].merge(target, on=KEY, validate="one_to_one")
    fail(np.allclose(compared["target_score"], compared["score"], atol=1e-10), "Target trial score mismatch")

    return {
        "split": manifest["split"],
        "aggregate_rows": len(rows),
        "trial_rows": len(trials),
        "speakers": len(manifest["speakers"]),
        "attack_sessions": len(sessions),
        "conditions": len(expected_conditions),
        "random_repeats": repeats,
        "aggregates_sha256": manifest["outputs"]["aggregates_sha256"],
        "trials_sha256": manifest["outputs"]["trials_sha256"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summaries = [audit_split(path) for path in args.manifest]
    payload = {"ok": True, "splits": summaries}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
