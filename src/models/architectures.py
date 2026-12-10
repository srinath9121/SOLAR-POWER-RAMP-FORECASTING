"""
CNN + LSTM multimodal architectures for Solar PV ramp forecasting.

Both models fuse:
  - a ResNet-18 encoder over the 64x64 fisheye sky image (spatial cloud state)
  - a single-layer LSTM over the last `WINDOW` PV readings (temporal trend)

via late concatenation into a shared trunk, followed by two heads:
  - a regression head predicting normalized PV output at t+10 minutes
  - a classification head predicting the 3-class ramp severity

V1 is the baseline. V2 adds ImageNet-pretrained CNN weights, class-weighted
loss (with an extra boost on the Severe class) and a physics-boundary
penalty on standardized PV outside [0, 1]. This historical penalty does
not enforce physical kW bounds; see docs/ARCHITECTURE.md.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class V1Model(nn.Module):
    """Baseline CNN+LSTM model — ResNet-18 (random init) + 1-layer LSTM."""

    def __init__(self):
        super().__init__()
        self.cnn = models.resnet18(weights=None)
        self.cnn.fc = nn.Identity()

        self.lstm = nn.LSTM(input_size=1, hidden_size=64, num_layers=1, batch_first=True)

        self.fusion = nn.Linear(512 + 64, 256)
        self.reg_head = nn.Linear(256, 1)
        self.cls_head = nn.Linear(256, 3)

    def forward(self, image, pv_hist):
        img_feat = self.cnn(image)

        pv_hist = pv_hist.unsqueeze(-1)
        _, (h_n, _) = self.lstm(pv_hist)
        lstm_feat = h_n[-1]

        fused = torch.relu(self.fusion(torch.cat([img_feat, lstm_feat], dim=1)))
        return self.reg_head(fused).squeeze(), self.cls_head(fused)


class V2Model(nn.Module):
    """Safety-first CNN+LSTM model — ImageNet-pretrained ResNet-18 backbone.

    Same fusion trunk as V1, with different training settings and a
    separate Severe decision policy in the historical benchmark.
    """

    def __init__(self, *, pretrained: bool = True):
        super().__init__()
        self.cnn = models.resnet18(weights="DEFAULT" if pretrained else None)
        self.cnn.fc = nn.Identity()

        self.lstm = nn.LSTM(input_size=1, hidden_size=64, num_layers=1, batch_first=True)

        self.fusion = nn.Linear(512 + 64, 256)
        self.reg_head = nn.Linear(256, 1)
        self.cls_head = nn.Linear(256, 3)

    def forward(self, image, pv_hist):
        img_feat = self.cnn(image)

        pv_hist = pv_hist.unsqueeze(-1)
        _, (h_n, _) = self.lstm(pv_hist)
        lstm_feat = h_n[-1]

        fused = torch.relu(self.fusion(torch.cat([img_feat, lstm_feat], dim=1)))
        return self.reg_head(fused).squeeze(), self.cls_head(fused)


class V2Loss(nn.Module):
    """Multi-task loss for V2: MSE (regression) + weighted CE (classification)
    + a historical penalty on standardized PV outside [0, 1].
    This does not correspond to the physical 0-to-capacity kW range.
    """

    def __init__(self, class_weights: torch.Tensor, lambda_physics: float = 0.05, device: str = "cpu"):
        super().__init__()
        self.mse = nn.MSELoss()
        self.ce = nn.CrossEntropyLoss(weight=class_weights.to(device))
        self.lambda_physics = lambda_physics

    def forward(self, reg_pred, reg_target, cls_pred, cls_target):
        mse_loss = self.mse(reg_pred, reg_target)
        ce_loss = self.ce(cls_pred, cls_target)

        below_zero = torch.relu(-reg_pred)
        above_one = torch.relu(reg_pred - 1.0)
        physics_penalty = (below_zero + above_one).mean()

        return mse_loss + ce_loss + self.lambda_physics * physics_penalty
