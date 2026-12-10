# Results and what has been verified

## One reproduced inference

[Case 181010](REPLAY.md) was run on a CPU with the public, hash-pinned V2
checkpoint and ten actual prior readings. The model flagged Severe
(score 0.618). Measured power went from 5.09 to 4.25 kW, a 16.57% drop.
The regression head forecast 4.67 kW, underestimating the drop.
[Recorded output](replay-result.json).

## Historical metrics (not recomputed in this replay)

| Metric | V1 | V2 |
|---|---:|---:|
| Severe recall | 47.7% | 80.5% |
| Severe precision | 60.1% | 25.1% |

V1 figures are the [notebook's historical reference](../notebooks/solar_ramp_full_pipeline_colab.py#L7567-L7572).
V2 figures above are stored in the downloaded checkpoint, and the
[notebook documents their computation and warning rule](../notebooks/solar_ramp_full_pipeline_colab.py#L4723-L4777).
Recall measures how many real severe drops were caught. Precision
measures how often a severe warning was correct. The V2 result uses
a 0.30 severe-score override, so the difference cannot be attributed
to model changes alone.

The original pipeline forms future labels before it splits chronologically.
A chronological split by input timestamp alone does not guarantee that
labels do not cross the split boundaries. Full-dataset evaluation now
reports any such crossings. The original benchmark and checkpoint are
kept as historical evidence, not as proof of an untouched test score.

## Post-hoc precision adjustment (operational filter)

A secondary study in the original research script explores filtering out
predictions made when current PV output is below 15% of rated capacity
(low-irradiance conditions, e.g. early morning / late evening / heavy
overcast) — situations where a "ramp" is operationally meaningless because
there's almost no generation to lose in the first place.

Applying this minimum-PV operating threshold as a post-processing step:
- Removes low-signal, low-stakes predictions from the false-alarm count
- Improves Severe-class precision with only a small change in recall
- Is a filter applied on top of the trained model's raw predictions — it
  requires no retraining

This is implemented as an analysis step, not part of the served model; see
the "Post-Hoc Precision Adjustment" section of the reference notebook for
the full threshold sweep and plots.

## Model card

- **Architecture:** ResNet-18 (image) + 1-layer LSTM (10-step PV history) → late-fusion trunk → regression + 3-way classification heads
- **Input:** 64x64 RGB fisheye sky image + ten preceding PV readings
- **Output:** PV output at t+10 min (regression) and ramp class — No-Ramp / Moderate / Severe (classification)
- **Dataset:** [SKIPPD](https://huggingface.co/datasets/solarbench/SKIPPD) (Stanford), first 180,000 chronological rows
- **Split:** historical 80/10/10 chronological split; boundary crossing audit required
- **Weights:** [published V2 checkpoint](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1/tree/a25c7d6e1f58ac34be88e7e0ecf031f1d12deff7) on the HuggingFace Hub
- **Live demo:** [huggingface.co/spaces/srinath44/solar-ramp-unseen1](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1)
