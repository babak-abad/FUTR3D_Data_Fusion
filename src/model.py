"""FUTR3D camera + radar fusion detector.

Wires the two modality encoders, the modality-agnostic sampler, and the
transformer decoder into one module. A fixed set of learnable object queries each
predict an initial 3D reference point; the decoder then refines them against the
fused sensor features. Drop the radar tensor and the exact same model runs
camera-only — that modality-agnostic property is the whole point of FUTR3D.
"""

import torch
from torch import nn

from camera_backbone import Camera_Backbone
from radar_encoder import Radar_Encoder, split_radar
from mafs import Modality_Agnostic_Feature_Sampler
from fusion_decoder import Fusion_Decoder


class FUTR3D_Fusion(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.camera_backbone = Camera_Backbone(embed_dim=config.embed_dim)
        self.radar_encoder = Radar_Encoder(
            in_channels=config.radar_in_channels, embed_dim=config.embed_dim
        )
        self.sampler = Modality_Agnostic_Feature_Sampler(
            embed_dim=config.embed_dim,
            pc_range=config.pc_range,
            radar_gather_radius=config.radar_gather_radius,
        )
        self.decoder = Fusion_Decoder(config=config)
        self.query_embed = nn.Embedding(config.num_queries, config.embed_dim)
        # Each query carries a learnable reference point, initialized uniformly
        # across the normalized [0, 1] BEV so the queries fan out over the scene
        # instead of collapsing onto the ego origin.
        self.reference_points = nn.Parameter(torch.rand(config.num_queries, 3))

    def forward(self, images, radar_points, lidar2img):
        feature_maps = self.camera_backbone(images)
        radar_xy, _ = split_radar(radar_points=radar_points)
        radar_feats = self.radar_encoder(radar_points=radar_points)

        query = self.query_embed.weight[None].expand(images.shape[0], -1, -1)
        reference_points = self.reference_points.clamp(0, 1)[None].expand(images.shape[0], -1, -1)

        sensors = {
            "feature_maps": feature_maps,
            "lidar2img": lidar2img,
            "radar_xy": radar_xy,
            "radar_feats": radar_feats,
            "image_hw": (self.config.image_height, self.config.image_width),
        }
        return self.decoder(
            query=query,
            reference_points=reference_points,
            sampler=self.sampler,
            sensors=sensors,
        )
