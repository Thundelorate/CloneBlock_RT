#!/usr/bin/env python3
"""Train-only gradient/tiny-fit check, not an efficacy evaluation."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from run_train import REPO_ROOT, TorchTelephonyAug, build_wave_batch, load_rows, multi_res_stft_loss, speaker_embed_ecapa
from run_aggregation_advantage_asv import load_defense, load_encoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda')
    rows = load_rows(REPO_ROOT / 'data/splits/vctk/train.csv')[:4]
    x, _ = build_wave_batch(rows, REPO_ROOT / 'data/processed/vctk/wav16k', device)
    model = load_defense(REPO_ROOT / 'checkpoints/defense/reference_vctk_v0p2_seed42_20260918_best.pt', device)
    model.cfg.alpha = 0.24
    encoder = load_encoder('speechbrain/spkrec-ecapa-voxceleb', REPO_ROOT / 'models/spkrec-ecapa-voxceleb', device)
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    aug = TorchTelephonyAug(seed=42)
    params = aug.sample_params(len(x), device)
    with torch.no_grad():
        reference = speaker_embed_ecapa(encoder, aug.apply_with_params(x, params))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    history = []
    initial = {n: p.detach().clone() for n, p in model.named_parameters()}
    for step in range(101):
        y = model(x)
        similarity = F.cosine_similarity(speaker_embed_ecapa(encoder, aug.apply_with_params(y, params)), reference).mean()
        if step == 0:
            gradients = torch.autograd.grad(similarity, list(model.parameters()), retain_graph=True)
            norm = sum(float(g.detach().square().sum()) for g in gradients) ** 0.5
            if not np.isfinite(norm) or norm <= 0:
                raise RuntimeError('No finite nonzero security gradient reaches defense')
        loss = 5 * similarity + multi_res_stft_loss(y, x)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite tiny-fit loss')
        history.append({'step': step, 'cosine': float(similarity.detach()), 'loss': float(loss.detach())})
        if step % 10 == 0:
            print(history[-1], flush=True)
        if step < 100:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
    delta = sum(float((p.detach() - initial[n]).square().sum()) for n, p in model.named_parameters()) ** 0.5
    if not np.isfinite(delta) or delta <= 0:
        raise RuntimeError('Defense weights did not update')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'ok': True, 'gradient_norm': norm, 'weight_delta': delta,
        'scope': 'Train-only fixed batch and differentiable channel; not generalization evidence',
        'rows': [r['path'] for r in rows], 'history': history}, indent=2) + '\n')


if __name__ == '__main__':
    main()
