# Architecture

## Task formulation

Given a fisheye sky image at time `t` and the sequence of PV readings at
`t-90min, ..., t` (10 steps at 10-min cadence), predict:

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
  — a soft constraint pushing the regression head to respect the
  physically valid normalized range `[0, 1]` (PV output can't be negative,
  and normalized output can't exceed the observed maximum). `λ = 0.05`.

## Training procedure

- **Reproducibility:** fixed seed (42) across `random`, `numpy`, `torch`
  (including CUDA), with `cudnn.deterministic=True`.
- **Mixed precision:** `torch.amp.autocast` + `GradScaler` for faster
  training on GPU without losing numerical stability.
- **Optimizer:** Adam, `lr=1e-4` (V1), `lr=1e-4, weight_decay=1e-5` (V2).
- **LR schedule:** V2 additionally uses `ReduceLROnPlateau` on validation
  loss (`factor=0.5, patience=5`).
- **Early stopping:** both versions stop training if validation loss
  doesn't improve by at least `1e-3` for 7 consecutive epochs, and always
  reload the best checkpoint (by validation loss) before final evaluation.
- **Split:** chronological 80/10/10 — never shuffled, since this is a time
  series and shuffling would let the model "see the future" during
  training.

## Why not just use recall-boosting via a lower decision threshold?

A cheaper way to raise Severe recall is to simply lower the softmax
threshold for predicting "Severe." This project deliberately avoids that
shortcut for the headline V1→V2 comparison — the recall gain in V2 comes
from better representations and a better-shaped loss, not from moving the
decision boundary. Threshold tuning is explored separately, as an
explicit **post-hoc operational filter** (see "Post-hoc precision
adjustment" in [RESULTS.md](RESULTS.md)), because in a real deployment an
operator would likely combine both: a well-trained model *and* a
site-specific operating threshold.
