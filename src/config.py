"""Shared configuration for the FUTR3D camera + radar fusion demo."""

from dataclasses import dataclass, field


@dataclass
class Fusion_Config:
    # Scene / sensor layout (nuScenes-like surround view).
    num_cameras: int = 6
    image_height: int = 224
    image_width: int = 400

    # Radar points carry position plus a small state vector
    # (x, y, z, rcs, vx, vy) — 6 raw channels per return.
    radar_in_channels: int = 6
    max_radar_points: int = 256

    # Detector head.
    num_queries: int = 128
    num_classes: int = 10
    embed_dim: int = 256
    num_decoder_layers: int = 3
    num_heads: int = 8

    # Metric extent of the bird's-eye-view region the queries live in
    # (x_min, y_min, z_min, x_max, y_max, z_max), in metres.
    pc_range: tuple[float, ...] = (-51.2, -51.2, -5.0, 51.2, 51.2, 3.0)

    # Radar returns within this radius (metres) of a query's reference
    # point are pooled into that query's radar feature.
    radar_gather_radius: float = 4.0

    # Multi-scale strides produced by the camera FPN.
    feature_strides: tuple[int, ...] = field(default_factory=lambda: (8, 16, 32))


def default_config() -> Fusion_Config:
    return Fusion_Config()
