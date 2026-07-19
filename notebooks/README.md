# Notebooks / Research Reference

`solar_ramp_full_pipeline_colab.py` is the original, end-to-end research
script this project grew out of (exported from Google Colab). It contains
the full exploratory process: dataset inspection, ramp-labeling
experiments, the V1 baseline, the V2 safety-first model, extensive
evaluation plots (confusion matrices, per-class recall heatmaps,
train/val/test comparisons), and a post-hoc precision-adjustment study
using a minimum-PV operating threshold.

It is kept here **unmodified, for reproducibility and audit purposes** —
so every number quoted in the main [README](../README.md) and
[docs/RESULTS.md](../docs/RESULTS.md) can be traced back to the exact
code that produced it.

The production-quality, reusable version of this pipeline lives in
[`src/`](../src): the dataset/labeling logic, both model architectures,
the training loop and the evaluation script are refactored into
importable modules with a proper CLI (`python -m src.train`,
`python -m src.evaluate`) instead of a single linear script.

If you just want to train or evaluate the models, use `src/`. Come here
only if you want to see the original experimentation trail.
