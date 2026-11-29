# ☀️SKY-IMAGE FUSION FOR SOLAR PV RAMP PREDICTION USING DEEP LEARNING

**Multimodal deep learning for early warning of severe solar power ramp events, using sky-camera images and PV time series.**

[![Live Demo](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-yellow)](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1)
[![Model](https://img.shields.io/badge/🤗%20HuggingFace-Model%20Weights-blue)](https://huggingface.co/srinath44/solar-ramp-detector)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## The problem

Solar PV output can collapse by 15%+ in under 10 minutes when clouds move
over a solar farm — a **ramp event**. Grid operators need advance warning
to dispatch backup generation; missing a severe ramp risks frequency
instability on the grid. Forecasting these events from a single sky camera
and a short PV history is hard: the signal is rare (severe ramps are a
small minority of timesteps), visually subtle, and has real physical
constraints (PV output can never be negative or exceed rated capacity).

This project builds a model that watches a fisheye sky image and the last
10 minutes of PV output, and predicts **both** the PV output 10 minutes
ahead **and** the severity of any incoming ramp — No-Ramp / Moderate /
Severe — so a Severe prediction can trigger an operator advisory.

## Live demo

Try it on unseen SKIPPD samples, with adjustable severity threshold and a
"blind mode" that hides the ground truth until you commit to a prediction:

**👉 [huggingface.co/spaces/srinath44/solar-ramp-unseen1](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1)**

![Solar PV Ramp Detector demo screenshot](assets/demo_screenshot.png)

The demo shows, for any of the 169,372 held-out samples: the fisheye sky
image, the class-probability breakdown, the 10-minute PV forecast plotted
against recent history, and a full prediction summary versus ground truth
— including a grid-operator-style advisory banner when a Severe ramp is
detected.

## Results

| Metric                     | V1 (baseline) | V2 (safety-first) |
|-----------------------------|:---:|:---:|
| **Severe-ramp Recall**      | 47.7% | **80.5%** |
| **Regression R²**           | —     | **0.950** |

V2 catches roughly 4 out of 5 genuinely severe ramp events on data it has
never seen, a >30-point recall improvement over the baseline, achieved
through pretrained visual features, class-balanced loss, and a
physics-aware training objective — not by simply lowering the decision
threshold. Full breakdown, confusion matrices, and the reasoning behind
each design choice: **[docs/RESULTS.md](docs/RESULTS.md)**.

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
| Goal | Establish a baseline | Maximize Severe-ramp recall without destroying precision |

Full architecture details, hyperparameters and the training recipe:
**[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Dataset

Built on **[SKIPPD](https://huggingface.co/datasets/srikanthswamym/skippd)**
(Stanford), which pairs fisheye sky-camera images with co-located PV
output readings at 10-minute cadence — first 180,000 rows chronologically,
split 80/10/10 train/val/test with **no shuffling**, since this is a time
series and random splitting would leak future information into training.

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

```bash
git clone https://github.com/srinath9121/solar-power-ramp-forecasting.git
cd solar-power-ramp-forecasting
pip install -r requirements.txt
```

### Run inference with the pretrained model

```bash
python scripts/download_weights.py          # pulls weights from the HF Hub
python -m src.evaluate --version v2 --data-path /path/to/My_SKIPPD_Data
```

### Train from scratch

```bash
python -m src.train --version v2 --epochs 30 --data-path /path/to/My_SKIPPD_Data
```

> The SKIPPD dataset itself is not bundled in this repo (large, licensed
> separately by Stanford) — download it from the
> [dataset page](https://huggingface.co/datasets/srikanthswamym/skippd) and
> point `--data-path` (or the `SKIPPD_DATA_PATH` env var) at it.

## Tech stack

`PyTorch` · `torchvision` (ResNet-18) · `pandas` / `numpy` · `scikit-learn`
(class weighting, metrics) · `HuggingFace datasets` (SKIPPD loading) ·
`HuggingFace Hub` (weights hosting) · `Gradio` (live demo Space)

## Roadmap

- [ ] Multi-horizon forecasting (currently fixed at t+10 min)
- [ ] Ensemble V1 + V2 for uncertainty estimation
- [ ] Attention-based fusion instead of simple concatenation
- [ ] ONNX export for lower-latency edge deployment

## Author

Built by [**Srinath**](https://github.com/srinath9121) as a BSc Data
Science final-year project. Model card and full metrics: see
[docs/RESULTS.md](docs/RESULTS.md).

## License

[MIT](LICENSE)
