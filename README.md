# Solar PV Ramp Forecasting

**Predict solar output and warn of a sharp drop 10 minutes ahead, using one sky photo and recent power readings.**

[![Live Demo](https://img.shields.io/badge/🤗%20HuggingFace-Live%20Demo-yellow)](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1)
[![Model](https://img.shields.io/badge/🤗%20HuggingFace-Model%20Weights-blue)](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1/tree/a25c7d6e1f58ac34be88e7e0ecf031f1d12deff7)
[![Python](https://img.shields.io/badge/Python-3.11%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**[See a real case](docs/REPLAY.md) · [Check the results](docs/RESULTS.md) · [Run it on a CPU](#quickstart) · [See how it works](#how-it-works)**

In one recorded Stanford case, power dropped from **5.09 to 4.25 kW** in
10 minutes. The V2 model warned of a severe drop and forecast **4.67 kW**.
That warning was right, but the power forecast underestimated the drop.
This is one reproducible example, not a benchmark rerun.

## The problem

Passing clouds can make solar power drop quickly. A camera sees the sky;
a power meter shows what the panels are doing. This project combines both
to forecast power 10 minutes ahead and warn about sharp drops. Whether the
camera improves warnings over power readings alone is still an open question.

## Results

| Historical benchmark | V1 | V2 |
|---|---:|---:|
| Severe recall (share of real severe drops caught) | 47.7% | 80.5% |
| Severe precision (share of severe warnings that were correct) | 60.1% | 25.1% |

V2 caught more severe drops but raised more false warnings. Training and
warning rules both changed between versions, so this comparison does not
isolate what the camera adds. The V2 values are stored in the published
checkpoint. See the [evaluation notes](docs/RESULTS.md) for what still
needs verification.

## Live preview

The [hosted Space](https://huggingface.co/spaces/srinath44/solar-ramp-unseen1)
illustrates the interface. It substitutes copies of the current PV value
for measured history, so use the [GitHub replay](docs/REPLAY.md) to run a
recorded input. Neither is an operational grid warning system.

## How it works

At forecast time the model gets **one sky photo** and **the ten power
readings before that photo**. The reading from ten minutes later is kept
out of the model input; it is used to check the forecast afterward.

```text
64 × 64 sky photo → ResNet-18 → 512 image features ┐
                                                   ├→ Join → 256 shared features
10 power readings → LSTM     →  64 trend features ┘             │
                                                                 ├→ Power in 10 min (kW)
                                                                 └→ Ramp class
```

1. **Photo path:** ResNet-18 converts the fisheye image into 512 numbers
   that summarize visual patterns, such as cloud shapes and textures.
2. **Power path:** The LSTM reads the ten values in time order and
   summarizes recent generation in 64 numbers.
3. **Combine and predict:** The model joins all 576 numbers, then uses a
   linear layer with ReLU to produce 256 shared features. Two separate
   outputs use those features: one estimates power (converted back to kW),
   and the other scores No-Ramp, Moderate, and Severe. The ramp class is
   not calculated from the model's power estimate.

The **observed** ramp class is based on the measured power drop from the
forecast time to 10 minutes later:

| Observed power drop | Ramp class |
|---|---|
| Less than 5%, including no drop or an increase | No-Ramp |
| At least 5% but below 15% | Moderate |
| 15% or more | Severe |

V1 and V2 use the same network design. V1 starts with random image
weights; V2 starts with ImageNet weights and gives severe examples extra
weight during training. When using the published V2 checkpoint, a Severe
score above 0.30 triggers a Severe prediction; otherwise the highest
score wins. **15% is a measured drop cutoff. 0.30 is a model-score cutoff,
not a calibrated probability.** The historical V2 training penalty did
not enforce physical bounds in kW.

[Model code](src/models/architectures.py) ·
[Training details and limitations](docs/ARCHITECTURE.md)

## Dataset

[SKIPP’D](https://huggingface.co/datasets/solarbench/SKIPPD) pairs Stanford
sky images with PV measurements. The readings have a one-minute cadence;
ten minutes is the forecast horizon. The historical notebook used the first
180,000 labeled rows with an 80/10/10 time split. For new runs, the
benchmark instead splits the first 180,000 **raw** readings before making
labels. It keeps a forecast only if its ten exact prior readings and its
exact +10-minute answer all fall in the same split. It never fills a gap
with an older reading. Duplicate timestamps stop the run rather than
silently choosing a reading. The historical scores above are unchanged.

## Repository structure

- [Model architecture](src/models/architectures.py): both input paths and outputs.
- [Data preparation](src/data/dataset.py): time windows and ramp labels.
- [Training](src/train.py) and [evaluation](src/evaluate.py): train a model or run the saved checkpoint.
- [Recorded case](cases/skippd-181010.json) and [expected output](docs/replay-result.json): replay inputs and the checked-in result.
- [Tests](tests) and [research notebook](notebooks/solar_ramp_full_pipeline_colab.py): repeatable checks and the original experiments.

## Quickstart

From the repository root with Python 3.11 or newer:

```bash
python -m pip install -r requirements.txt
python scripts/download_weights.py
python -m src.evaluate --device cpu --checkpoint checkpoints/V2_checkpoint.pt --case cases/skippd-181010.json
```

The download is about 45 MB and is pinned and hash-verified. The replay
needs **no full dataset or GPU**. It prints measured values separately from
the forecast. See [the replay guide](docs/REPLAY.md) for the stored output.
To run the repeatable checks:

```bash
python -m unittest discover -s tests -v
```

To evaluate a local SKIPPD dataset saved with `datasets.save_to_disk()`,
use `--data-path /path/to/My_SKIPPD_Data` instead of `--case`. The report
shows how many forecasts were kept and why others were skipped in each
split. Evaluation uses the checkpoint's saved power scaling. New training
runs save it, as does the published V2 checkpoint; weights-only files
without scaling are refused. Testing older weights on the new split does
not change what those weights saw during training.

## Tech stack

`PyTorch` · `torchvision` · `pandas` / `numpy` · `scikit-learn` ·
`Hugging Face datasets` · `Hugging Face Hub` · `Gradio` (live preview)

## Next experiment

Train a power-only model and a camera-plus-power model with the same
strict input windows and compare them on the same test days. Set each
warning cutoff on validation data against the same false-alarm target.
On the test days, report real drops caught, misses, and false warnings
without retuning. This comparison has not been run yet.

## Author

Built by [**Srinath**](https://github.com/srinath9121) as a BSc Data
Science final-year project. See [the model card and metrics](docs/RESULTS.md).

## License

[MIT](LICENSE) for code. The bundled SKIPP’D observations and sky image
are [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
see [case attribution](docs/REPLAY.md#data-attribution).
