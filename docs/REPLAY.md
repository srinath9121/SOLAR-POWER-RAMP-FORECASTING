# Replay one 10-minute solar forecast

![Fisheye sky image from SKIPP'D at the time of the forecast](../cases/skippd-181010.jpg)

**What the model knew at 19:40:10 local time:** This sky image and the
[ten recorded minute readings just before it](../cases/skippd-181010.json).
Power at forecast time was 5.09 kW; this reading is used to calculate the
observed drop, not as a substitute for ten input readings.

| At +10 minutes | Model output | Observed |
|---|---|---|
| Power | 4.67 kW | 4.25 kW |
| Ramp severity | Severe (class score 0.618) | Severe (16.57% drop) |

The classifier caught the severe drop. The separate power head predicted
a smaller drop. The severe score is a model output, not a calibrated
probability or a claim about all cases.

## Run it

From the repository root with Python 3.11 or newer:

```bash
python -m pip install -r requirements.txt
python scripts/download_weights.py
python -m src.evaluate --checkpoint checkpoints/V2_checkpoint.pt --case cases/skippd-181010.json --device cpu
```

You can add `--output-json replay.json` to save the output or `--argmax` to
ignore the checkpoint's 0.30 severe-score override. The
[checked-in output](replay-result.json) came from the CPU command above
with the default policy. The image transform for this run uses 0.5 for
each channel's mean and standard deviation, matching the historical
[notebook dataloader](../notebooks/solar_ramp_full_pipeline_colab.py#L4358-L4363).
It does not use the hosted preview's substitute PV history.

The case was selected as an example of a measured severe drop, not as
a random sample. Its relationship to the exact historical training
split has not been independently verified. **This replay is not
a benchmark rerun.**

Run the repeatable checks with:

```bash
python -m unittest discover -s tests -v
```

## Data attribution

This case uses [SKIPP’D by Nie et al. (2023)](https://github.com/yuhao-nie/Stanford-solar-forecasting-dataset),
[public dataset revision 0bace37](https://huggingface.co/datasets/solarbench/SKIPPD/tree/0bace3791604e6dbdd46e9f8e3f110e0d41b5aed),
default configuration, source split named `train`, rows 181000–181020.
The displayed image is row 181010; the measurement ten minutes later
is row 181020. The measurements and image are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The label and
time window were derived locally from these publicly available observations.
