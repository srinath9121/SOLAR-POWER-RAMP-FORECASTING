# Camera vs. power only

**Does a sky photo help warn of a severe power drop 10 minutes ahead?**
On these 24 Stanford test days, adding a photo caught **15 more severe
cases** and gave **49 fewer false warnings**. The gain is promising, but
it could be smaller or absent on other days.

| Inputs | Severe cases caught | Missed | False warnings |
|---|---:|---:|---:|
| Power only | 416 of 802 (51.9%) | 386 | 508 (3.92%) |
| Power + sky photo | 431 of 802 (53.7%) | 371 | 459 (3.54%) |

Both models scored the same 13,750 one-minute forecast cases from
June 25 to July 18, 2018. False-warning rates are out of 12,948 non-severe
cases. Nearby forecasts can overlap, so these are cases, not separate
incidents. Resampling whole test days put the change in recall between
−1.7 and +5.5 percentage points (95% interval).

## What stayed the same

- Both use the ten exact prior minute readings and the same classifier
  settings. The camera version also gets a 4 × 4 color summary of the
  forecast-time photo. A measured drop of at least 15% is severe.
- [SKIPP’D ground data](https://huggingface.co/datasets/solarbench/SKIPPD)
  was split by local date before building inputs or labels. Readings and
  answers must be in the same split.
- Each warning threshold was set on validation days with at most 5%
  false warnings among non-severe cases. Both thresholds stayed fixed
  when scoring the test days.

This is a CPU experiment with two small classifiers, separate from the
historical V1/V2 deep models. It does not test power-forecast error or
show that the gain holds at another site.

## Run it again

Run these from the repository root. The dataset download is about 1.4 GB;
no GPU or model checkpoint is required.

```bash
python -m pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; snapshot_download('solarbench/SKIPPD', repo_type='dataset', revision='0bace3791604e6dbdd46e9f8e3f110e0d41b5aed', allow_patterns='ground/train-0000[0-2]-of-00005.parquet', local_dir='data/raw/skippd-camera')"
python -m scripts.compare_camera --data-root data/raw/skippd-camera --output-dir outputs/camera
```

The [script](../scripts/compare_camera.py) checks the downloaded files
and saves validation thresholds before scoring test cases. The
[recorded JSON](solar_camera_results.json) has the dates, package versions,
thresholds, and counts by day.
