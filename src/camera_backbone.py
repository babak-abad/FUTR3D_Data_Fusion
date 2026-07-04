"""Multi-view camera backbone.

Each of the surround cameras is passed through a shared ResNet-18 trunk and a
lightweight FPN that emits three feature maps at strides 8/16/32. FUTR3D samples
these multi-scale maps at the projected location of every 3D query point, so the
backbone only has to produce good dense features — it never sees a query itself.
"""

import torch
from torch import nn
from torchvision.models import resnet18


class Camera_Backbone(nn.Module):
    def __init__(self, embed_dim: int):
        super().__init__()
        trunk = resnet18(weights=None)
        self.stem = nn.Sequential(trunk.conv1, trunk.bn1, trunk.relu, trunk.maxpool)
        self.layer1 = trunk.layer1   # stride 4,  64 ch
        self.layer2 = trunk.layer2   # stride 8, 128 ch
        self.layer3 = trunk.layer3   # stride 16, 256 ch
        self.layer4 = trunk.layer4   # stride 32, 512 ch

        # Lateral 1x1 convs project each scale to the shared embedding width.
        self.lateral_8 = nn.Conv2d(128, embed_dim, kernel_size=1)
        self.lateral_16 = nn.Conv2d(256, embed_dim, kernel_size=1)
        self.lateral_32 = nn.Conv2d(512, embed_dim, kernel_size=1)

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        # images: (batch, num_cameras, 3, H, W) — fold cameras into the batch so
        # every view shares one backbone, then keep them separate in the output.
        batch, num_cameras = images.shape[:2]
        packed = images.flatten(0, 1)

        x = self.stem(packed)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        maps = [self.lateral_8(c3), self.lateral_16(c4), self.lateral_32(c5)]
        # unpack: each map -> (batch, num_cameras, embed_dim, h, w)
        return [m.unflatten(0, (batch, num_cameras)) for m in maps]
