# Results

Held-out test split: chronological, last 10% of the first 180,000 rows of
SKIPPD (never seen during training or validation), so numbers below reflect
genuine forward-in-time generalization rather than random-split leakage.

## Headline comparison — V1 (baseline) vs V2 (safety-first)

| Metric                         | V1 (baseline) | V2 (safety-first) | Δ        |
|---------------------------------|:---:|:---:|:---:|
| Severe-ramp Recall              | 47.7% | **80.5%** | +32.8 pts |
| Regression R² (PV forecast)     | —     | **0.950** | — |

*Severe-ramp Recall* is the metric that matters operationally: it's the
fraction of genuinely severe PV drops (≥15% in 10 minutes) the model
actually catches. Missing one means a grid operator gets no warning before
a large, fast loss of solar generation.

## Why V2 beats V1

| Change | Effect |
|---|---|
| ImageNet-pretrained ResNet-18 backbone (vs. random init) | Better low-level cloud/texture features from the very first epoch |
| Class-balanced loss + extra 1.5x weight on the Severe class | Directly counteracts the natural class imbalance (Severe events are rare) |
| Physics-boundary penalty on the regression head | Discourages predicting normalized PV output outside the physically valid `[0, 1]` range |
| ReduceLROnPlateau scheduler | Smoother convergence, fewer wasted late epochs |

See [`src/models/architectures.py`](../src/models/architectures.py) for the
exact `V1Model` / `V2Model` / `V2Loss` implementations, and
[`notebooks/solar_ramp_full_pipeline_colab.py`](../notebooks/solar_ramp_full_pipeline_colab.py)
for the full experimental trail these numbers came from.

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
- **Input:** 64x64 RGB fisheye sky image + last 10 PV readings (10-min cadence)
- **Output:** PV output at t+10 min (regression) and ramp class — No-Ramp / Moderate / Severe (classification)
- **Dataset:** [SKIPPD](https://huggingface.co/datasets/srikanthswamym/skippd) (Stanford), first 180,000 chronological rows
- **Split:** 80/10/10, chronological (no shuffling / no leakage across time)
- **Weights:** [`srinath44/solar-ramp-detector`](https://huggingface.co/srinath44/solar-ramp-detector) on the HuggingFace Hub
- **Live demo:** [huggingface.co/spaces/srinath44/solar-ramp-unseen1](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1)
