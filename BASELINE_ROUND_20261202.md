# ECAPA baseline tuning: round 1

This round screens the existing defense before any cross-encoder training.
It does not choose a winner or run held-out test evaluation.

## Frozen tasks

1. Restore the existing seed-42 mic2 preparation and source-disjoint session pools.
2. Check speaker separation against the official aggregation validation/test splits.
3. On four fixed training crops, check nonzero security gradients and weight updates
   during 100 tiny-batch fitting steps. This is a diagnostic, not generalization evidence.
4. Run 12 main trials: attack weight {1, 2.5, 5, 10} x reconstruction weight {0.5, 1, 2}.
5. Run one exploratory identity-margin trial last, paired with attack=2.5, reconstruction=1.
6. Evaluate every completed candidate and historical controls on validation only.

All training trials use alpha=0.24, seed=42, 600 steps, learning rate=0.001,
the same reference checkpoint initialization, energy weight=0.1 and EOT probability=0.8.
The first 25 steps are warmup; the existing weight ramp and hinge threshold=0.85 remain.
The ordinary crop branch uses a seeded subset of 2000 rows; the session loss uses
the separate complete training session pool. These are not the same data budget.

The side loss is an exploratory train-only target-minus-strongest-other-speaker
cosine margin, using clean negative examples in the current batch. It is disabled
in every main trial. It does not establish unlinkability or protection against
adaptive attackers, and could produce a stable alternative identity.

## Validation

ECAPA only; independent clean enrollment; full-call channel processing;
D=16 seconds with M=1 and M=16; 20 random paired selections per attack session.
Historical controls include native reference, alpha-matched reference, native
selected model, and selected model at alpha={0.12,0.18,0.24,0.30,0.40}.

Outputs: cosine scores, strongest-impostor margin, EER, target and impostor
acceptance at a threshold calibrated using validation no-defense D16/M1,
STOI between tele_clean and tele_defended, and actual waveform perturbation norms.
These are validation screening results. WER, listening, latency and confidence
intervals remain pending; no quality-qualified winner is automatically declared.

## Operation

Remote repository: /root/autodl-tmp/projects/CloneBlock_RT

- Preparation: scripts/prepare_baseline_round.sh
- Queue launcher: scripts/start_baseline_round.sh
- tmux session: baseline-round
- State: artifacts/experiments/baseline_20261202_r1/state.json
- Queue log: artifacts/logs/baseline_round_queue.log
- Bundle: artifacts/bundles/baseline_20261202_r1.tar.gz

Each trial has a separate name, log and integrity check. One retry is permitted;
failed trials are marked and the queue continues. Completed trials are skipped
on restart, with the frozen plan/source hashes checked. A partially completed
training attempt is not resumed mid-optimizer; it uses the second attempt instead.
The queue has a 24-hour runtime cap, a two-hour per-command default timeout,
and a four-hour validation timeout within the overall cap. It takes a local
process lock to prevent duplicate queue launches. Stop/timeout is recorded.

After every trial and at round completion, checkpoints, curves, state and input
snapshots are compressed with a SHA-256 checksum. This backup is server-local:
it must be downloaded before deleting the server. tmux survives SSH disconnects,
not server shutdowns. No automated server shutdown is configured.

## Deferred decisions

Longer training, learning-rate refinement, data scaling, multiple seeds,
cross-encoder training, and the final held-out test depend on this round's results.
Do not launch them or select a model based on test results automatically.
