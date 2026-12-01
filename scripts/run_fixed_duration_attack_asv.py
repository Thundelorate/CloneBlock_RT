#!/usr/bin/env python3
"""Run fixed-duration, variable-fragment-count ASV attack evaluation."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as audio_functional
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.run_aggregation_advantage_asv import (
    Session,
    directory_sha256,
    encode,
    file_sha256,
    git_commit,
    load_defense,
    load_encoder,
    load_sessions,
    parse_checkpoints,
    selection_identifier,
    write_csv,
)
from src.metrics.aggregation_protocol import (
    aggregate_embeddings,
    enrollment_centroid,
    l2_normalize,
    score_against_enrollments,
    stable_seed,
    threshold_at_far,
)
from src.metrics.fixed_duration_protocol import (
    FragmentSelection,
    contiguous_block_starts,
    random_fragment_selections,
)
from src.models.defense_stftmask import STFTMaskDefense
from src.transforms.telephony import TelephonyTransform


def read_full_session(session: Session, sample_rate: int) -> np.ndarray:
    paths = {window.path.resolve() for window in session.windows}
    if len(paths) != 1:
        raise ValueError(f"Session {session.session} references multiple audio files")
    path = next(iter(paths))
    waveform, source_rate = sf.read(path, dtype="float32", always_2d=True)
    waveform = waveform.mean(axis=1)
    if source_rate != sample_rate:
        waveform = audio_functional.resample(
            torch.from_numpy(waveform), source_rate, sample_rate
        ).numpy()
    required = int(round(float(session.ends.max()) * sample_rate))
    if len(waveform) < required:
        raise ValueError(
            f"Session audio {path} has {len(waveform)} samples but {required} are required"
        )
    waveform = waveform[:required]
    if not np.all(np.isfinite(waveform)):
        raise ValueError(f"Nonfinite samples in {path}")
    return np.asarray(waveform, dtype=np.float32)


def transform_full_call(
    waveform: np.ndarray,
    defense: STFTMaskDefense | None,
    telephony: TelephonyTransform,
    telephony_params: dict[str, Any],
    sample_rate: int,
    device: torch.device,
) -> np.ndarray:
    if waveform.ndim != 1:
        raise ValueError("Full-call waveform must be one-dimensional")
    if defense is None:
        defended = waveform
    else:
        tensor = torch.from_numpy(waveform[None, :]).to(device)
        with torch.inference_mode():
            defended = defense(tensor).detach().cpu().numpy()[0]
    transformed = telephony.apply_with_params(
        np.asarray(defended, dtype=np.float32),
        sample_rate=sample_rate,
        params=telephony_params,
    )
    transformed = np.asarray(transformed, dtype=np.float32)
    if transformed.shape != waveform.shape or not np.all(np.isfinite(transformed)):
        raise ValueError("Full-call transform changed shape or returned nonfinite samples")
    return transformed


def crop_blocks(
    waveform: np.ndarray,
    session: Session,
    block_starts: np.ndarray,
    block_windows: int,
    sample_rate: int,
) -> np.ndarray:
    samples = int(round(block_windows * (session.ends[0] - session.starts[0]) * sample_rate))
    blocks: list[np.ndarray] = []
    for offset in np.asarray(block_starts, dtype=np.int64):
        start_sec = float(session.starts[offset])
        end_sec = float(session.ends[offset + block_windows - 1])
        begin = int(round(start_sec * sample_rate))
        finish = int(round(end_sec * sample_rate))
        block = waveform[begin:finish]
        if len(block) < samples:
            block = np.pad(block, (0, samples - len(block)))
        elif len(block) > samples:
            block = block[:samples]
        blocks.append(np.asarray(block, dtype=np.float32))
    if not blocks:
        raise ValueError("No blocks were cropped")
    output = np.stack(blocks)
    if output.shape != (len(blocks), samples):
        raise AssertionError("Cropped block matrix has an unexpected shape")
    return output


def encode_batched(
    encoder: Any,
    waveforms: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    batches = [
        encode(encoder, waveforms[offset : offset + batch_size], device)
        for offset in range(0, len(waveforms), batch_size)
    ]
    return np.concatenate(batches, axis=0)


def valid_fragment_counts(duration: int, requested: list[int]) -> list[int]:
    counts = sorted({int(value) for value in requested if value > 0 and duration % value == 0})
    if 1 not in counts:
        raise ValueError(f"Duration {duration} requires fragment_count=1")
    return counts


def build_selections(
    session: Session,
    durations: list[int],
    fragment_counts: list[int],
    repeats: int,
    seed: int,
    min_gap_windows: int,
) -> dict[tuple[int, int], list[FragmentSelection]]:
    selections: dict[tuple[int, int], list[FragmentSelection]] = {}
    for duration in durations:
        for count in valid_fragment_counts(duration, fragment_counts):
            selections[(duration, count)] = random_fragment_selections(
                session.starts,
                session.ends,
                duration,
                count,
                repeats,
                seed,
                session.speaker,
                session.session,
                min_gap_windows=min_gap_windows if count > 1 else 0,
            )
    return selections


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session_pool", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--checkpoint", action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--telephony_config", type=Path, default=REPO / "configs/telephony.yaml")
    parser.add_argument("--ecapa_source", default="speechbrain/spkrec-ecapa-voxceleb")
    parser.add_argument("--xvector_source", default="speechbrain/spkrec-xvect-voxceleb")
    parser.add_argument("--ecapa_savedir", type=Path, default=REPO / "models/spkrec-ecapa-voxceleb")
    parser.add_argument("--xvector_savedir", type=Path, default=REPO / "models/spkrec-xvect-voxceleb")
    parser.add_argument("--thresholds", type=Path)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--sample_rate", type=int, default=16000)
    parser.add_argument("--window_sec", type=float, default=1.0)
    parser.add_argument("--durations", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--fragment_counts", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--random_repeats", type=int, default=100)
    parser.add_argument("--min_gap_windows", type=int, default=1)
    parser.add_argument("--encoder_batch_size", type=int, default=64)
    parser.add_argument("--target_far", type=float, default=0.01)
    parser.add_argument("--bootstrap_draws", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    if abs(args.window_sec - 1.0) > 1e-8:
        parser.error("The frozen protocol requires one-second base windows")
    if args.split == "test" and not args.thresholds:
        parser.error("--thresholds from validation is required for test")
    if args.split == "validation" and args.thresholds:
        parser.error("validation computes thresholds; do not pass --thresholds")
    if not args.durations or any(value < 1 for value in args.durations):
        parser.error("--durations must contain positive integers")
    durations = sorted(set(args.durations))
    fragment_counts = sorted(set(args.fragment_counts))
    for duration in durations:
        valid_fragment_counts(duration, fragment_counts)

    methods = parse_checkpoints(args.checkpoint)
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    session_pool = args.session_pool if args.session_pool.is_absolute() else REPO / args.session_pool
    session_pool_hash = file_sha256(session_pool)
    session_pool_manifest = session_pool.parent / "aggregation_session_pool_manifest.json"
    if not session_pool_manifest.is_file():
        raise FileNotFoundError(session_pool_manifest)
    provenance = json.loads(session_pool_manifest.read_text(encoding="utf-8"))
    split_provenance = next(
        (item for item in provenance.get("splits", []) if item.get("split") == args.split), None
    )
    if split_provenance is None or split_provenance.get("pool_sha256") != session_pool_hash:
        raise ValueError("Session pool does not match the requested split provenance")

    config_path = args.telephony_config if args.telephony_config.is_absolute() else REPO / args.telephony_config
    config_hash = file_sha256(config_path)
    config_payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    telephony_config = config_payload.get("telephony", config_payload)

    max_occupancy = max(
        duration + (count - 1) * args.min_gap_windows
        for duration in durations
        for count in valid_fragment_counts(duration, fragment_counts)
    )
    sessions = load_sessions(session_pool, args.sample_rate, args.window_sec, max_occupancy)
    speakers = sorted({speaker for speaker, _ in sessions})
    enrollment_keys: dict[str, tuple[str, str]] = {}
    attack_keys: list[tuple[str, str]] = []
    for speaker in speakers:
        keys = sorted(key for key in sessions if key[0] == speaker)
        enrollment_keys[speaker] = keys[0]
        attack_keys.extend(keys[1:])

    encoders = {
        "ecapa": load_encoder(args.ecapa_source, args.ecapa_savedir, device),
        "xvector": load_encoder(args.xvector_source, args.xvector_savedir, device),
    }
    encoder_hashes = {
        "ecapa": directory_sha256(args.ecapa_savedir),
        "xvector": directory_sha256(args.xvector_savedir),
    }
    enrollments: dict[str, dict[str, np.ndarray]] = {name: {} for name in encoders}
    for encoder_name, encoder in encoders.items():
        for speaker in speakers:
            session = sessions[enrollment_keys[speaker]]
            enrollments[encoder_name][speaker] = enrollment_centroid(
                encode_batched(encoder, session.waveforms, device, args.encoder_batch_size)
            )

    shared_selections = {
        key: build_selections(
            sessions[key],
            durations,
            fragment_counts,
            args.random_repeats,
            args.seed,
            args.min_gap_windows,
        )
        for key in attack_keys
    }

    aggregate_rows: list[dict[str, Any]] = []
    trial_rows: list[dict[str, Any]] = []
    started = time.monotonic()
    total_units = len(methods) * len(attack_keys)
    completed_units = 0

    for method, checkpoint in methods.items():
        defense = load_defense(checkpoint, device)
        checkpoint_hash = file_sha256(checkpoint) if checkpoint is not None else "none"
        for key in attack_keys:
            session = sessions[key]
            raw_call = read_full_session(session, args.sample_rate)
            channel_seed = stable_seed(args.seed, "call_channel", *key) % (2**31)
            telephony = TelephonyTransform(telephony_config, seed=channel_seed)
            telephony_params = telephony.sample_params()
            query_call = transform_full_call(
                raw_call,
                defense,
                telephony,
                telephony_params,
                args.sample_rate,
                device,
            )

            candidate_starts = {
                duration // count: contiguous_block_starts(
                    session.starts, session.ends, duration // count
                )
                for duration in durations
                for count in valid_fragment_counts(duration, fragment_counts)
            }
            for encoder_name, encoder in encoders.items():
                embedding_lookup: dict[int, dict[int, np.ndarray]] = {}
                for block_windows, starts in sorted(candidate_starts.items()):
                    block_waveforms = crop_blocks(
                        query_call, session, starts, block_windows, args.sample_rate
                    )
                    embeddings = encode_batched(
                        encoder, block_waveforms, device, args.encoder_batch_size
                    )
                    embedding_lookup[block_windows] = {
                        int(start): embedding
                        for start, embedding in zip(starts.tolist(), embeddings)
                    }

                for (duration, count), selections in sorted(shared_selections[key].items()):
                    block_windows = duration // count
                    lookup = embedding_lookup[block_windows]
                    for repeat, selection in enumerate(selections):
                        fragment_embeddings = np.stack(
                            [lookup[start] for start, _ in selection.blocks]
                        )
                        attack_embedding = aggregate_embeddings(
                            fragment_embeddings, range(len(fragment_embeddings))
                        )
                        attack_embedding = l2_normalize(attack_embedding)
                        scores = score_against_enrollments(
                            attack_embedding, session.speaker, enrollments[encoder_name]
                        )
                        indices = selection.indices
                        selected_starts = session.starts[indices]
                        selected_ends = session.ends[indices]
                        selection_id = selection_identifier(
                            "fixed-duration-v1",
                            session.speaker,
                            session.session,
                            duration,
                            count,
                            repeat,
                            selection.blocks,
                        )
                        aggregate_rows.append(
                            {
                                "split": args.split,
                                "method": method,
                                "encoder": encoder_name,
                                "speaker": session.speaker,
                                "enrollment_session": enrollment_keys[session.speaker][1],
                                "attack_session": session.session,
                                "total_duration_sec": duration,
                                "fragment_count": count,
                                "fragment_duration_sec": duration / count,
                                "repeat": repeat,
                                "selection_id": selection_id,
                                "selected_blocks": json.dumps(selection.blocks, separators=(",", ":")),
                                "selected_indices": json.dumps(indices.tolist(), separators=(",", ":")),
                                "selected_intervals": json.dumps(
                                    [
                                        [float(session.starts[start]), float(session.ends[stop - 1])]
                                        for start, stop in selection.blocks
                                    ],
                                    separators=(",", ":"),
                                ),
                                "selected_duration_sec": float(
                                    np.sum(selected_ends - selected_starts)
                                ),
                                "selection_span_sec": float(
                                    selected_ends.max() - selected_starts.min()
                                ),
                                "target_score": scores["target_score"],
                                "max_impostor_score": scores["max_impostor_score"],
                                "margin": scores["margin"],
                                "threshold": "",
                            }
                        )
                        for enrollment_speaker, enrollment in enrollments[encoder_name].items():
                            trial_rows.append(
                                {
                                    "split": args.split,
                                    "method": method,
                                    "encoder": encoder_name,
                                    "speaker": session.speaker,
                                    "enrollment_speaker": enrollment_speaker,
                                    "enrollment_session": enrollment_keys[enrollment_speaker][1],
                                    "attack_session": session.session,
                                    "total_duration_sec": duration,
                                    "fragment_count": count,
                                    "repeat": repeat,
                                    "selection_id": selection_id,
                                    "label": (
                                        "target"
                                        if enrollment_speaker == session.speaker
                                        else "impostor"
                                    ),
                                    "score": float(attack_embedding @ enrollment),
                                }
                            )

            completed_units += 1
            elapsed = time.monotonic() - started
            rate = completed_units / elapsed if elapsed > 0 else 0.0
            eta = (total_units - completed_units) / rate if rate > 0 else float("nan")
            print(
                f"[fixed-duration] {completed_units}/{total_units} "
                f"({100 * completed_units / total_units:.1f}%) method={method} "
                f"speaker={session.speaker} session={session.session} "
                f"elapsed_min={elapsed / 60:.1f} eta_min={eta / 60:.1f}",
                flush=True,
            )

    calibration_duration = min(durations)
    if args.split == "validation":
        thresholds = {}
        for encoder_name in encoders:
            impostors = [
                float(row["score"])
                for row in trial_rows
                if row["encoder"] == encoder_name
                and row["method"] == "none"
                and int(row["total_duration_sec"]) == calibration_duration
                and int(row["fragment_count"]) == 1
                and row["label"] == "impostor"
            ]
            thresholds[encoder_name] = threshold_at_far(impostors, args.target_far)
        threshold_source_hash = None
    else:
        threshold_payload = json.loads(args.thresholds.read_text(encoding="utf-8"))
        thresholds = {name: float(value) for name, value in threshold_payload["thresholds"].items()}
        threshold_source_hash = file_sha256(args.thresholds)
    for row in aggregate_rows:
        row["threshold"] = thresholds[row["encoder"]]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"fixed_duration_{args.split}"
    aggregates_path = args.output_dir / f"{prefix}_aggregates.csv"
    trials_path = args.output_dir / f"{prefix}_trials.csv"
    thresholds_path = args.output_dir / f"{prefix}_thresholds.json"
    manifest_path = args.output_dir / f"{prefix}_manifest.json"
    write_csv(aggregates_path, aggregate_rows)
    write_csv(trials_path, trial_rows)
    threshold_payload = {
        "split": args.split,
        "target_far": args.target_far,
        "thresholds": thresholds,
        "calibration_condition": (
            f"none/D{calibration_duration}/M1 validation impostors"
        ),
    }
    thresholds_path.write_text(json.dumps(threshold_payload, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "git_commit": git_commit(),
        "source_file_sha256": {
            "FIXED_DURATION_FRAGMENTATION_PROTOCOL.md": file_sha256(
                REPO / "FIXED_DURATION_FRAGMENTATION_PROTOCOL.md"
            ),
            "scripts/run_fixed_duration_attack_asv.py": file_sha256(Path(__file__)),
            "src/metrics/fixed_duration_protocol.py": file_sha256(
                REPO / "src/metrics/fixed_duration_protocol.py"
            ),
            "scripts/run_aggregation_advantage_asv.py": file_sha256(
                REPO / "scripts/run_aggregation_advantage_asv.py"
            ),
        },
        "split": args.split,
        "protocol": {
            "version": "fixed-duration-fragmentation-v1",
            "dataset": "VCTK-0.92-mic2",
            "dataset_archive_md5": "8a6ba2946b36fcbef0212cad601f4bfa",
            "dataset_archive_md5_verified": (
                provenance.get("source_kind") == "official_archive"
                and provenance.get("source_archive_md5")
                == "8a6ba2946b36fcbef0212cad601f4bfa"
            ),
            "seed": args.seed,
            "total_durations_sec": durations,
            "fragment_counts": {
                str(duration): valid_fragment_counts(duration, fragment_counts)
                for duration in durations
            },
            "random_repeats": args.random_repeats,
            "min_gap_windows": args.min_gap_windows,
            "base_window_sec": args.window_sec,
            "bootstrap_draws": args.bootstrap_draws,
            "target_far": args.target_far,
            "independent_enrollment": True,
            "one_call_only": True,
            "selection_shared_across_methods_and_encoders": True,
            "full_call_channel_before_cropping": True,
            "validation_threshold_frozen_before_test": args.split == "test",
            "primary_contrast": "none/ecapa/D16/M16 minus none/ecapa/D16/M1",
        },
        "methods": list(methods),
        "checkpoint_sha256": {
            name: file_sha256(path) for name, path in methods.items() if path is not None
        },
        "checkpoint_model_config": {
            name: torch.load(path, map_location="cpu").get("model_config", {})
            for name, path in methods.items()
            if path is not None
        },
        "encoders": list(encoders),
        "encoder_model_sha256": encoder_hashes,
        "speakers": speakers,
        "session_pool": str(session_pool.relative_to(REPO)),
        "session_pool_sha256": session_pool_hash,
        "session_pool_manifest_sha256": file_sha256(session_pool_manifest),
        "telephony_config_sha256": config_hash,
        "thresholds": thresholds,
        "threshold_source_sha256": threshold_source_hash,
        "outputs": {
            "aggregates": str(aggregates_path),
            "aggregates_sha256": file_sha256(aggregates_path),
            "trials": str(trials_path),
            "trials_sha256": file_sha256(trials_path),
        },
        "versions": {
            package: importlib.metadata.version(package)
            for package in ("numpy", "soundfile", "torch", "torchaudio", "speechbrain")
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": True,
                "manifest": str(manifest_path),
                "rows": len(aggregate_rows),
                "trials": len(trial_rows),
                "thresholds": thresholds,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
