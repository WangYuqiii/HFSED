import torch
import torch.nn as nn
import torch.nn.functional as F


class CorrectionHead(nn.Module):
    """Predict a subtractive mask for positive bright residual artifacts.

    Inputs are grayscale maps in [0, 1]: original X, raw enhanced Y, and
    positive residual relu(Y-X).  The output is a soft mask in [0, strength],
    initialized close to zero so a fresh head behaves like an identity wrapper.
    """

    def __init__(self, channels=24, strength=0.75):
        super().__init__()
        self.strength = float(strength)
        self.net = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=2, dilation=2),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, 1, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, -4.0)

    def forward(self, x_gray, y_gray):
        pos = F.relu(y_gray - x_gray)
        mask = torch.sigmoid(self.net(torch.cat([x_gray, y_gray, pos], dim=1)))
        return mask * self.strength

    def correct(self, dirty, raw):
        x = ((dirty.mean(dim=1, keepdim=True) + 1.0) * 0.5).clamp(0.0, 1.0)
        y = ((raw.mean(dim=1, keepdim=True) + 1.0) * 0.5).clamp(0.0, 1.0)
        mask = self.forward(x, y)
        pos = F.relu(raw - dirty)
        corrected = raw - mask * pos
        return corrected.clamp(-1.0, 1.0), mask
