"""Unconditional ImageNet64 discriminator, initialized from scratch."""
import torch
from torch import nn


ARCHITECTURE = {"channels": [32, 64, 128, 256], "groups": 8,
                "kernel_size": 3, "stride": 2, "padding": 1,
                "activation": "SiLU", "pool": "global_average", "outputs": 1}


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        in_channels = 3
        for channels in ARCHITECTURE["channels"]:
            blocks += [nn.Conv2d(in_channels, channels, 3, stride=2, padding=1),
                       nn.GroupNorm(8, channels), nn.SiLU()]
            in_channels = channels
        self.features = nn.Sequential(*blocks)
        self.head = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return [B] raw logits; real=1, fake=0. No sigmoid here."""
        return self.head(self.features(x).mean(dim=(2, 3))).squeeze(1)
