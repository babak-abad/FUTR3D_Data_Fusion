"""Per-point radar encoder.

Radar returns are sparse but carry range and radial velocity directly, which is
exactly what a camera cannot measure. Each raw return (x, y, z, rcs, vx, vy) is
lifted into the shared fusion embedding by a small point-wise MLP so it can be
pooled by the feature sampler alongside image features.
"""

import torch
from torch import nn


class Radar_Encoder(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(in_channels, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, radar_points: torch.Tensor) -> torch.Tensor:
        # radar_points: (batch, num_points, in_channels)
        # returns per-point features: (batch, num_points, embed_dim)
        return self.encode(radar_points)


def split_radar(radar_points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Separate the BEV position (x, y) used for gathering from the full state."""
    positions_xy = radar_points[..., :2]
    return positions_xy, radar_points
