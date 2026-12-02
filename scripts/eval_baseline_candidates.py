#!/usr/bin/env python3
"""Validation-only ECAPA screening; no candidate selection or test access."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from pystoi import stoi

from run_fixed_duration_attack_asv import build_selections, crop_blocks, encode_batched, read_full_session, transform_full_call
from run_aggregation_advantage_asv import REPO, load_sessions, load_encoder, load_defense, write_csv, file_sha256
from src.metrics.fixed_duration_protocol import contiguous_block_starts
from src.metrics.aggregation_protocol import aggregate_embeddings, enrollment_centroid, stable_seed, threshold_at_far, score_against_enrollments
from src.transforms.telephony import TelephonyTransform
from analyze_aggregation_asv import compute_eer


def candidates(state):
    reference = 'checkpoints/defense/reference_vctk_v0p2_seed42_20260918_best.pt'
    selected = 'checkpoints/defense/realistic_vctk_selected_seed42_20260918_best.pt'
    result = [('none', None, None), ('reference_native', reference, None),
              ('reference_a024', reference, 0.24), ('selected_native', selected, None)]
    result += [(f'selected_alpha_{a:g}', selected, a) for a in [0.12, 0.18, 0.24, 0.30, 0.40]]
    result += [(name, job['checkpoint'], None) for name, job in state['jobs'].items() if job['status'] == 'complete']
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round_dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.round_dir / 'validation'
    out.mkdir(parents=True, exist_ok=True)
    state = json.loads((args.round_dir / 'state.json').read_text())
    device = torch.device('cuda')
    sessions = load_sessions(REPO / 'data/splits/vctk/session_pool_aggregation_validation.csv', 16000, 1.0, 31)
    speakers = sorted({key[0] for key in sessions})
    enrollment_keys = {s: sorted(k for k in sessions if k[0] == s)[0] for s in speakers}
    attacks = [key for key in sorted(sessions) if key != enrollment_keys[key[0]]]
    encoder = load_encoder('speechbrain/spkrec-ecapa-voxceleb', REPO / 'models/spkrec-ecapa-voxceleb', device)
    enrollments = {s: enrollment_centroid(encode_batched(encoder, sessions[key].waveforms, device, 16))
                   for s, key in enrollment_keys.items()}
    selections = {key: build_selections(sessions[key], [16], [1, 16], 20, 42, 1) for key in attacks}
    cfg = yaml.safe_load((REPO / 'configs/telephony.yaml').read_text())['telephony']
    summary = []
    failures = {}
    threshold = None
    for name, checkpoint, override in candidates(state):
        try:
            model = load_defense((REPO / checkpoint) if checkpoint else None, device)
            if model is not None and override is not None:
                model.cfg.alpha = override
            records, trials, quality = [], [], []
            for key in attacks:
                session = sessions[key]
                raw = read_full_session(session, 16000)
                seed = stable_seed(42, 'baseline_validation', *key) % (2**31)
                channel = TelephonyTransform(cfg, seed=seed)
                params = channel.sample_params()
                clean = transform_full_call(raw, None, channel, params, 16000, device)
                defended = transform_full_call(raw, model, channel, params, 16000, device)
                with torch.inference_mode():
                    pre = raw if model is None else model(torch.from_numpy(raw[None]).to(device)).cpu().numpy()[0]
                delta = pre - raw
                quality.append({'candidate': name, 'speaker': key[0], 'session': key[1],
                    'stoi_tele_clean_vs_tele_defended': float(stoi(clean, defended, 16000)),
                    'perturbation_rms': float(np.sqrt(np.mean(delta ** 2))),
                    'perturbation_linf': float(np.max(np.abs(delta))),
                    'relative_rms': float(np.sqrt(np.mean(delta ** 2) / max(np.mean(raw ** 2), 1e-12)))})
                for count in [1, 16]:
                    length = 16 // count
                    starts = contiguous_block_starts(session.starts, session.ends, length)
                    waves = crop_blocks(defended, session, starts, length, 16000)
                    embedded = encode_batched(encoder, waves, device, 16)
                    lookup = dict(zip(starts.tolist(), embedded))
                    for repeat, selection in enumerate(selections[key][(16, count)]):
                        chosen = np.stack([lookup[start] for start, stop in selection.blocks])
                        embedding = aggregate_embeddings(chosen, range(len(chosen)))
                        scores = score_against_enrollments(embedding, key[0], enrollments)
                        identity = {'candidate': name, 'speaker': key[0], 'session': key[1], 'M': count, 'repeat': repeat}
                        records.append({**identity, **scores})
                        for speaker, enrollment in enrollments.items():
                            trials.append({**identity, 'enrollment_speaker': speaker,
                                'label': 'target' if speaker == key[0] else 'impostor', 'score': float(embedding @ enrollment)})
            if name == 'none':
                threshold = threshold_at_far([t['score'] for t in trials if t['M'] == 1 and t['label'] == 'impostor'], 0.01)
                (out / 'threshold.json').write_text(json.dumps({'threshold': threshold, 'source': 'validation none D16 M1', 'far': 0.01}) + '\n')
            if threshold is None:
                raise RuntimeError('No baseline threshold available')
            for count in [1, 16]:
                group = [r for r in records if r['M'] == count]
                scored = [t for t in trials if t['M'] == count]
                target = [t['score'] for t in scored if t['label'] == 'target']
                impostor = [t['score'] for t in scored if t['label'] == 'impostor']
                eer, _ = compute_eer(np.array([t['label'] == 'target' for t in scored]), np.array([t['score'] for t in scored]))
                summary.append({'candidate': name, 'D': 16, 'M': count, 'encoder': 'ecapa', 'split': 'validation',
                    'alpha': model.cfg.alpha if model else 0.0, 'target_score': np.mean(target),
                    'margin': np.mean([r['margin'] for r in group]), 'eer': eer,
                    'target_acceptance': np.mean(np.array(target) >= threshold),
                    'impostor_acceptance': np.mean(np.array(impostor) >= threshold),
                    'stoi': np.mean([q['stoi_tele_clean_vs_tele_defended'] for q in quality]),
                    'relative_rms': np.mean([q['relative_rms'] for q in quality]),
                    'checkpoint_sha256': file_sha256(REPO / checkpoint) if checkpoint else 'none',
                    'quality_scope': 'STOI only; WER/listening/latency not yet measured'})
            write_csv(out / f'{name}_scores.csv', records)
            write_csv(out / f'{name}_trials.csv', trials)
            write_csv(out / f'{name}_quality.csv', quality)
            write_csv(out / 'summary.csv', summary)
            print('VALIDATED', name, flush=True)
            del model
            torch.cuda.empty_cache()
        except Exception as exc:
            failures[name] = repr(exc)
            (out / 'failures.json').write_text(json.dumps(failures, indent=2) + '\n')
            if name == 'none':
                raise
    (out / 'protocol.json').write_text(json.dumps({'split': 'validation', 'speakers': speakers,
        'D': 16, 'M': [1, 16], 'repeats': 20, 'paired_selections': True, 'full_call_channel': True,
        'scope': 'Screening only; no winner selected and no held-out test access', 'failures': failures}, indent=2) + '\n')
    if failures:
        raise RuntimeError(f'{len(failures)} candidate evaluations failed; successful results saved')


if __name__ == '__main__':
    main()
