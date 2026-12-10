# Architecture

## Task formulation

Given a fisheye sky image at time `t` plus the **ten exact prior
one-minute PV readings** (excluding the reading at `t`), predict the
output at `t+10 minutes`. New runs build this history from raw readings,
even when a reading cannot itself be used as a forecast example:

1. **Regression:** normalized PV output at `t + 10min`
2. **Classification:** ramp severity class over that horizon —

| Class | Condition on `drop_pct = (pv[t] - pv[t+10]) / pv[t]` |
|---|---|
| 0 — No-Ramp  | `drop_pct < 0.05` |
| 1 — Moderate | `0.05 <= drop_pct < 0.15` |
| 2 — Severe   | `drop_pct >= 0.15` |

Both heads are trained jointly (multi-task learning) so the shared trunk
has to encode information useful for both the exact forecast value and
the coarser severity bucket.

## Vision branch

`torchvision.models.resnet18`, final FC layer replaced with `nn.Identity()`
so the model emits a 512-d feature vector instead of an ImageNet class
score. Images are resized to 64x64 and normalized with `mean=std=0.5` per
channel.

- **V1:** `weights=None` (random init) — establishes what the architecture
  can learn purely from SKIPPD, with no external visual prior.
- **V2:** `weights="DEFAULT"` (ImageNet-pretrained) — gives the encoder a
  head start on general visual features (edges, textures, cloud-like
  patterns) before ever seeing a sky image.

## Temporal branch

A single-layer LSTM (`hidden_size=64`) consumes the 10-step PV history
(reshaped to `(batch, 10, 1)`) and the final hidden state `h_n[-1]` is
taken as a 64-d temporal feature vector.

## Fusion + heads

```python
fused = relu(Linear(512 + 64, 256)(concat([img_feat, lstm_feat])))
reg_out = Linear(256, 1)(fused)     # -> normalized PV(t+10)
cls_out = Linear(256, 3)(fused)     # -> logits over {No-Ramp, Moderate, Severe}
```

Simple late-fusion by concatenation — a deliberate baseline choice; the
roadmap in the main README notes attention-based fusion as a future
improvement.

## Loss functions

**V1** — plain sum of the two task losses, no class weighting:

```
loss = MSELoss(reg_out, target) + CrossEntropyLoss(cls_out, label)
```

**V2** — `V2Loss` (see `src/models/architectures.py`):

```
loss = MSELoss(reg_out, target)
     + CrossEntropyLoss(cls_out, label, weight=class_weights)
     + λ * physics_penalty(reg_out)
```

- `class_weights` = `sklearn.utils.class_weight.compute_class_weight("balanced", ...)`
  computed on the **train split only**, with the Severe class weight
  additionally multiplied by 1.5x — since under-predicting Severe events
  is the costliest failure mode operationally.
- `physics_penalty = relu(-reg_out).mean() + relu(reg_out - 1).mean()`
  with `λ = 0.05` in the historical model. **Known limitation:** the
  target is standardized, so 0 and 1 correspond to the training mean and
  one standard deviation above it, not to zero and nameplate kW. A future
  retraining run should apply bounds in kW or transform both physical
  bounds into standardized units. The published checkpoint is unchanged.

## Training procedure

- **Reproducibility:** fixed seed (42) across `random`, `numpy`, `torch`
  (including CUDA), with `cudnn.deterministic=True`.
- **Mixed precision:** `torch.amp.autocast` + `GradScaler` for faster
  training on GPU without losing numerical stability.
- **Optimizer:** Adam, `lr=1e-4` (V1), `lr=1e-4, weight_decay=1e-5` (V2).
- **LR schedule:** V2 additionally uses `ReduceLROnPlateau` on validation
  loss (`factor=0.5, patience=5`).
- **Early stopping:** save the checkpoint with the best validation loss.
  V1 and V2 use separate patience settings in `src/config.py`.
- **Split:** first sort the raw readings by time, then split 80/10/10.
  The history and future measurement must all come from the same split
  as the forecast. Scaling is fit on training examples and saved with
  the checkpoint. The historical notebook used a different split procedure.

## Warning rule

The published V2 checkpoint chooses Severe when its class score exceeds
0.30, otherwise it chooses the top-scoring class. This is a different
decision rule from pure argmax and can affect recall and precision.
Run the same case with `--argmax` to see that policy separately. Do not
attribute the entire V1–V2 difference to the architecture or training loss.
For a new benchmark, choose thresholds on validation data and keep a
separate chronological evaluation period.
