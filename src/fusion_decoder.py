"""Transformer decoder and detection heads.

A stack of DETR-style layers refines the object queries. Each layer lets the
queries talk to each other (self-attention), then injects the fused camera+radar
feature that MAFS sampled at the current reference point, and finally nudges that
reference point closer to a real object. The last layer's queries are decoded
into class scores and 3D boxes with velocity.
"""

import torch
from torch import nn

from mafs import reference_to_metric


def inverse_sigmoid(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


class Fusion_Decoder_Layer(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm_attn = nn.LayerNorm(embed_dim)
        self.norm_sensor = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        self.norm_ffn = nn.LayerNorm(embed_dim)

    def forward(self, query, sensor_feat):
        attended, _ = self.self_attn(query, query, query)
        query = self.norm_attn(query + attended)
        query = self.norm_sensor(query + sensor_feat)
        return self.norm_ffn(query + self.ffn(query))


class Fusion_Decoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pc_range = config.pc_range
        self.layers = nn.ModuleList(
            Fusion_Decoder_Layer(embed_dim=config.embed_dim, num_heads=config.num_heads)
            for _ in range(config.num_decoder_layers)
        )
        # Shared branch that walks each reference point toward an object.
        self.reg_branch = nn.Sequential(
            nn.Linear(config.embed_dim, config.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(config.embed_dim, 3),
        )
        self.cls_head = nn.Linear(config.embed_dim, config.num_classes)
        # box: center offset xyz (3), log-size whl (3), yaw sin/cos (2), velocity (2)
        self.box_head = nn.Linear(config.embed_dim, 10)

    def forward(self, query, reference_points, sampler, sensors):
        for layer in self.layers:
            sensor_feat = sampler(
                reference_points=reference_points,
                feature_maps=sensors["feature_maps"],
                lidar2img=sensors["lidar2img"],
                radar_xy=sensors["radar_xy"],
                radar_feats=sensors["radar_feats"],
                image_hw=sensors["image_hw"],
            )
            query = layer(query=query, sensor_feat=sensor_feat)
            delta = self.reg_branch(query)
            reference_points = torch.sigmoid(inverse_sigmoid(reference_points) + delta)

        centers = reference_to_metric(reference_points=reference_points, pc_range=self.pc_range)
        box = self.box_head(query)
        return {
            "class_logits": self.cls_head(query),
            "centers": centers + box[..., :3],
            "sizes": box[..., 3:6].exp(),
            "yaw": torch.atan2(box[..., 6], box[..., 7]),
            "velocity": box[..., 8:10],
            "reference_points": reference_points,
        }
