# ☀️SKY-IMAGE FUSION FOR SOLAR PV RAMP PREDICTION USING DEEP LEARNING

**Multimodal deep learning for early warning of severe solar power ramp events, using sky-camera images and PV time series.**

[![Live Demo](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-yellow)](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1)
[![Model](https://img.shields.io/badge/🤗%20HuggingFace-Model%20Weights-blue)](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1/tree/a25c7d6e1f58ac34be88e7e0ecf031f1d12deff7)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**[See a real case](docs/REPLAY.md) · [Check the results](docs/RESULTS.md) · [Run it on a CPU](#quickstart)**

The question: does adding a sky camera improve a 10-minute solar warning
enough to justify the extra sensor? The featured case is a recorded
Stanford observation: **5.09 → 4.25 kW** in ten minutes. V2 flagged Severe
and forecast **4.67 kW**. This is one inspectable replay, not a fresh
estimate of performance.

---

## The problem

Solar PV output can collapse by 15%+ in under 10 minutes when clouds move
over a solar farm — a **ramp event**. Grid operators need advance warning
to dispatch backup generation; missing a severe ramp risks frequency
instability on the grid. Forecasting these events from a single sky camera
and a short PV history is hard: the signal is rare (severe ramps are a
small minority of timesteps), visually subtle, and has real physical
constraints (PV output can never be negative or exceed rated capacity).

This project builds a model that uses a fisheye sky image and the ten
preceding PV readings, and predicts **both** the PV output 10 minutes
ahead **and** the severity of any incoming ramp — No-Ramp / Moderate /
Severe — so a Severe prediction can trigger an operator advisory.

## Results

| Historical benchmark | V1 | V2 |
|---|---:|---:|
| Severe recall (share of real severe drops caught) | 47.7% | 80.5% |
| Severe precision (share of severe warnings that were correct) | 60.1% | 25.1% |

V2 caught more severe drops but raised more false warnings. Its saved
warning rule can override the top class at a Severe score above 0.30.
The V2 values are stored in the published checkpoint; the full historical
benchmark has not been rerun here. See the [evaluation notes](docs/RESULTS.md)
for what still needs verification.

## Live preview

The [hosted Space](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1)
illustrates the interface. It substitutes copies of the current PV value
for measured history, so **use the [GitHub replay](docs/REPLAY.md) to
evaluate a recorded input**, not the live preview. Neither is an
operational grid warning system.

## How it works

```
                    ┌─────────────────────┐
   Fisheye sky      │   ResNet-18 CNN      │
   image (64x64) ──▶│   (encoder)          │──┐
                    └─────────────────────┘  │
                                              ├──▶  Fusion (Linear+ReLU) ──┬──▶ Regression head  → PV(t+10)
                    ┌─────────────────────┐  │                            │
   Last 10 PV       │   1-layer LSTM       │  │                            └──▶ Classification head → {No-Ramp, Moderate, Severe}
   readings     ────▶│  (64 hidden units)  │──┘
                    └─────────────────────┘
```

- **Vision branch:** ResNet-18 over the fisheye sky image captures cloud
  cover, position and texture — the visual precursor to a ramp.
- **Temporal branch:** a single-layer LSTM over the last 10 PV readings
  captures the recent generation trend.
- **Fusion:** the two feature vectors are concatenated and passed through
  a shared trunk feeding two heads — one regression (continuous PV
  forecast), one classification (ramp severity).

Two versions were trained and compared:

| | V1 — Baseline | V2 — Safety-first |
|---|---|---|
| CNN weights | Random init | ImageNet-pretrained |
| Loss | Plain CE + MSE | Class-weighted CE (1.5x on Severe) + MSE + physics-boundary penalty |
| LR schedule | Fixed | ReduceLROnPlateau |
| Goal | Establish a baseline | Prioritize Severe recall; precision fell in the historical run |

Full architecture details, hyperparameters and the training recipe:
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Dataset

[SKIPP’D](https://huggingface.co/datasets/solarbench/SKIPPD) pairs Stanford
sky images with PV measurements. The benchmark data contains one-minute
readings; ten minutes is the **forecast horizon**, not the sampling rate.
The historical notebook used the first 180,000 labeled rows with an
80/10/10 time split. The current code reports labels that crossed split
boundaries; it does not retroactively change the historical run.

## Repository structure

```
.
├── src/
│   ├── config.py              # all hyperparameters & paths in one place
│   ├── data/
│   │   └── dataset.py         # SKIPPD loading, ramp labeling, SolarDataset
│   ├── models/
│   │   └── architectures.py   # V1Model, V2Model, V2Loss
│   ├── train.py                # python -m src.train --version v2
│   ├── evaluate.py             # python -m src.evaluate --version v2
│   └── metrics.py              # confusion matrix / recall / report helpers
├── scripts/
│   └── download_weights.py     # pull trained V2 weights from the HF Hub
├── notebooks/
│   └── solar_ramp_full_pipeline_colab.py   # original research script (kept for audit trail)
├── docs/
│   ├── ARCHITECTURE.md
│   └── RESULTS.md
├── assets/
│   └── demo_screenshot.png
├── requirements.txt
└── LICENSE
```

## Quickstart

From the repository root with Python 3.11 or newer:

```bash
python -m pip install -r requirements.txt
python scripts/download_weights.py
python -m src.evaluate --device cpu --checkpoint checkpoints/V2_checkpoint.pt --case cases/skippd-181010.json
```

The download is about 45 MB. It is pinned and hash-verified. The replay
needs **no full dataset or GPU** and prints the observed outcome separately
from the model's prediction. See [the replay guide](docs/REPLAY.md) for the
stored output and test command.

To inspect an evaluation over a local SKIPPD dataset saved with
`datasets.save_to_disk()`, use `--data-path /path/to/My_SKIPPD_Data`
instead of `--case`. This runs the legacy chronological split and prints
its boundary audit; do not use it as proof of leakage-free evaluation.

## Tech stack

`PyTorch` · `torchvision` (ResNet-18) · `pandas` / `numpy` · `scikit-learn`
(class weighting, metrics) · `HuggingFace datasets` (SKIPPD loading) ·
`HuggingFace Hub` (weights hosting) · `Gradio` (live demo Space)

## Next experiment

Check for future labels crossing split boundaries. Then compare the
camera model with a power-history-only baseline on the same later days.
Report severe misses and false warnings together. This compares what the
camera adds, rather than only comparing two different model versions.

## Author

Built by [**Srinath**](https://github.com/srinath9121) as a BSc Data
Science final-year project. Model card and full metrics: see
[docs/RESULTS.md](docs/RESULTS.md).

## License

[MIT](LICENSE) for code. The bundled SKIPP’D observations and sky image
are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
see [case attribution](docs/REPLAY.md#data-attribution).
