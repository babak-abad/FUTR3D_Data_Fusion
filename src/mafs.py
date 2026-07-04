"""Modality-Agnostic Feature Sampler (MAFS).

This is the heart of FUTR3D. Every object query owns a 3D reference point. MAFS
takes that single point and pulls a feature from *whatever sensors are present*:

  * camera — project the point into each view, bilinear-sample the multi-scale
    image features, and average the views where the point is actually visible;
  * radar  — pool the encoded radar returns that land near the point in BEV.

The two are concatenated and mixed by an MLP, so the decoder downstream stays
identical no matter which modalities the scene actually has.
"""

import torch
from torch import nn
from torch.nn import functional as F


def reference_to_metric(reference_points: torch.Tensor, pc_range: tuple) -> torch.Tensor:
    """Map normalized [0, 1] reference points into metric BEV coordinates."""
    lo = reference_points.new_tensor(pc_range[:3])
    hi = reference_points.new_tensor(pc_range[3:])
    return reference_points * (hi - lo) + lo


def project_to_images(points_metric: torch.Tensor, lidar2img: torch.Tensor):
    """Project metric 3D points into every camera image plane.

    Returns pixel coordinates (batch, num_cameras, num_queries, 2) and a boolean
    visibility mask that is False where the point is behind the camera or lands
    outside the image.
    """
    num_queries = points_metric.shape[1]
    ones = points_metric.new_ones(*points_metric.shape[:2], 1)
    points_h = torch.cat([points_metric, ones], dim=-1)          # (b, q, 4)

    projected = torch.matmul(
        lidar2img.unsqueeze(2), points_h[:, None, :, :, None]
    ).squeeze(-1)                                                # (b, cam, q, 4)

    depth = projected[..., 2:3]
    uv = projected[..., :2] / depth.clamp(min=1e-4)
    return uv, (depth[..., 0] > 1e-4)


def sample_camera_features(feature_maps, uv, in_front, image_hw):
    """Bilinear-sample each multi-scale map at uv and average the valid views."""
    height, width = image_hw
    grid = uv.clone()
    grid[..., 0] = grid[..., 0] / width * 2 - 1
    grid[..., 1] = grid[..., 1] / height * 2 - 1
    on_image = (grid.abs() <= 1.0).all(dim=-1) & in_front        # (b, cam, q)

    batch, num_cameras, num_queries = on_image.shape
    sampled = torch.zeros(batch, num_queries, feature_maps[0].shape[2], device=uv.device)
    for level in feature_maps:
        packed = level.flatten(0, 1)                             # (b*cam, C, h, w)
        sample_grid = grid.flatten(0, 1).unsqueeze(2)            # (b*cam, q, 1, 2)
        feats = F.grid_sample(packed, sample_grid, align_corners=False)
        feats = feats.squeeze(-1).permute(0, 2, 1)               # (b*cam, q, C)
        feats = feats.unflatten(0, (batch, num_cameras))         # (b, cam, q, C)
        sampled = sampled + (feats * on_image.unsqueeze(-1)).sum(dim=1)

    hits = on_image.sum(dim=1).clamp(min=1).unsqueeze(-1) * len(feature_maps)
    return sampled / hits


def gather_radar_features(points_metric, radar_xy, radar_feats, radius):
    """Distance-weighted pool of radar returns within `radius` of each point."""
    query_xy = points_metric[..., :2]
    distance = torch.cdist(query_xy, radar_xy)                   # (b, q, points)
    within = distance <= radius
    # Softmax over -distance so nearer returns dominate; returns outside the
    # radius get -inf and vanish. A query with no neighbour has an all -inf row,
    # whose softmax is NaN — clamp that back to 0 so empty rows pool nothing.
    scores = distance.neg().masked_fill(~within, float("-inf"))
    weights = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
    return torch.matmul(weights, radar_feats)                   # (b, q, embed)


class Modality_Agnostic_Feature_Sampler(nn.Module):
    def __init__(self, embed_dim: int, pc_range: tuple, radar_gather_radius: float):
        super().__init__()
        self.pc_range = pc_range
        self.radar_gather_radius = radar_gather_radius
        self.fuse = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, reference_points, feature_maps, lidar2img, radar_xy, radar_feats, image_hw):
        points_metric = reference_to_metric(reference_points=reference_points, pc_range=self.pc_range)
        uv, in_front = project_to_images(points_metric=points_metric, lidar2img=lidar2img)
        camera_feat = sample_camera_features(
            feature_maps=feature_maps, uv=uv, in_front=in_front, image_hw=image_hw
        )
        radar_feat = gather_radar_features(
            points_metric=points_metric,
            radar_xy=radar_xy,
            radar_feats=radar_feats,
            radius=self.radar_gather_radius,
        )
        return self.fuse(torch.cat([camera_feat, radar_feat], dim=-1))
