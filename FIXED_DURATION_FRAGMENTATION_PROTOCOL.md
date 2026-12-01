# Fixed-Duration Fragmentation Experiment

## Research question

Within one telephone call, does splitting a fixed amount of speech into multiple
temporally separated fragments produce a stronger speaker representation than
using the same total duration as one continuous segment?

This experiment separates two variables that were confounded in the earlier
K-window experiment:

- `D`: total speech duration available to the attacker, in seconds.
- `M`: number of fragments into which that duration is divided.

The primary comparison holds `D` fixed and varies `M`. The earlier comparison
between K one-second windows and one one-second window measures increased speech
exposure and must not be described as a fragmentation advantage.

## Frozen conditions

- Corpus: official VCTK 0.92, microphone `mic2`.
- Evaluation unit: speaker.
- Enrollment and attack sessions remain source-disjoint.
- Every attack condition is sampled within one constructed call session. No
  cross-call aggregation is used in the primary experiment.
- Total durations: `D in {4, 8, 16}` seconds.
- Fragment counts:
  - `D=4`: `M in {1, 2, 4}`.
  - `D=8`: `M in {1, 2, 4, 8}`.
  - `D=16`: `M in {1, 2, 4, 8, 16}`.
- Fragment duration is exactly `D/M` seconds.
- For `M>1`, adjacent fragments are separated by at least one second that is not
  included in the attack input.
- Each speaker/session/`D`/`M` cell uses 100 deterministic random repeats.
- Primary attack selection is random. Self-consistency selection is not used in
  the primary test because it would confound fragmentation with a larger
  selection space.

## Signal path

For each method and call session, the defense and telephony transform are applied
to the full call waveform before any attack segments are cropped. This gives all
conditions the same call-level channel realization and avoids independently
transforming one-second windows.

- `M=1`: crop one continuous `D`-second segment and invoke the speaker encoder
  once.
- `M>1`: crop `M` separated fragments of duration `D/M`, invoke the speaker
  encoder once per fragment, L2-normalize each embedding, average them, and
  L2-normalize the result.

Selections are generated once and shared across defense methods and speaker
encoders. ECAPA-TDNN is the preregistered primary encoder. x-vector is the
cross-encoder robustness check and must be reported even when its direction
differs from ECAPA.

## Outcomes

- Target similarity to an independent clean enrollment centroid.
- Target-impostor margin.
- Equal-error rate (EER).
- Attack acceptance at a threshold fixed on validation speakers.

All metrics are reported separately for every encoder. Scores from different
encoders are never averaged.

## Primary contrast and decision rule

The preregistered primary contrast is:

`D=16, M=16 minus D=16, M=1`, no defense, ECAPA-TDNN, target similarity.

Use a paired speaker-cluster bootstrap with 2,000 draws and seed 42. A general
fragmentation advantage is supported only if:

1. the ECAPA estimate is positive and its 95% confidence interval excludes zero;
2. target-impostor margin does not show a contradictory significant decrease;
3. x-vector does not show a significant effect in the opposite direction.

If these conditions are not met, the result is reported as encoder-dependent or
unsupported. Statistical significance in one secondary condition does not
override the primary rule.

## Secondary analyses

- Fragment-count curves at each fixed duration.
- Defense comparisons under identical selections.
- Opus 16 kbps and G.711 robustness for the final selected conditions.
- An exact-sample segmentation diagnostic may be reported separately, but it is
  not the primary realistic comparison.
- Equal-duration XTTS-v2 cloning is run only after the ASV experiment is frozen;
  it uses the same `D` and `M` definitions and fixed synthesis texts.

## Interpretation guardrails

- A gain from increasing `D` is a speech-exposure effect, not a fragmentation
  effect.
- This experiment tests one-call attacks and does not require multiple calls.
- The VCTK sessions are constructed from utterances and are not natural telephone
  conversations; this remains a limitation.
- Speaker-representation results are attack proxies. They are not direct evidence
  of cloned-speech naturalness or identity unless confirmed by the XTTS analysis.
