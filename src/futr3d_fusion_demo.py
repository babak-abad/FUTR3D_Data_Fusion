"""Run one forward pass of the FUTR3D camera + radar detector on a synthetic
surround-view scene and print the decoded 3D detections.

No nuScenes download and no trained weights are needed: the scene is generated so
the whole pipeline — six-camera backbone, radar encoder, MAFS sampling, and the
transformer decoder — executes end to end on the GPU and returns finite boxes.
Run it from the project root:  python src/futr3d_fusion_demo.py
"""

import math

import numpy as np
import torch

from config import default_config
from mafs import project_to_images, reference_to_metric, gather_radar_features
from model import FUTR3D_Fusion


def make_surround_cameras(config) -> torch.Tensor:
    """Build lidar->image matrices for a ring of `num_cameras` pinhole cameras."""
    fx = fy = 200.0
    cx, cy = config.image_width / 2, config.image_height / 2
    intrinsic = np.array([[fx, 0, cx, 0], [0, fy, cy, 0], [0, 0, 1, 0]], dtype=np.float32)

    matrices = []
    for i in range(config.num_cameras):
        a = 2 * math.pi * i / config.num_cameras
        rotation = np.array(
            [[math.sin(a), -math.cos(a), 0],
             [0, 0, -1],
             [math.cos(a), math.sin(a), 0]], dtype=np.float32
        )
        extrinsic = np.eye(4, dtype=np.float32)
        extrinsic[:3, :3] = rotation
        matrices.append(intrinsic @ extrinsic)
    return torch.from_numpy(np.stack(matrices))[None]      # (1, num_cameras, 3, 4)


def make_radar_returns(config) -> torch.Tensor:
    """Scatter radar returns on a ring, each with rcs and a radial velocity."""
    generator = torch.Generator().manual_seed(0)
    angles = torch.rand(config.max_radar_points, generator=generator) * 2 * math.pi
    ranges = 8 + torch.rand(config.max_radar_points, generator=generator) * 32
    x = ranges * angles.cos()
    y = ranges * angles.sin()
    z = torch.zeros_like(x)
    rcs = torch.rand(config.max_radar_points, generator=generator)
    vx = torch.randn(config.max_radar_points, generator=generator)
    vy = torch.randn(config.max_radar_points, generator=generator)
    return torch.stack([x, y, z, rcs, vx, vy], dim=-1)[None]   # (1, points, 6)


def sensor_coverage(reference_points, lidar2img, radar_xy, config):
    """Count how many queries land in a camera / find radar, to prove both fire."""
    metric = reference_to_metric(reference_points=reference_points, pc_range=config.pc_range)
    _, in_front = project_to_images(points_metric=metric, lidar2img=lidar2img)
    camera_hits = in_front.any(dim=1).sum().item()
    radar = gather_radar_features(
        points_metric=metric,
        radar_xy=radar_xy,
        radar_feats=torch.ones(*radar_xy.shape[:2], 1, device=radar_xy.device),
        radius=config.radar_gather_radius,
    )
    return camera_hits, int((radar.squeeze(-1) > 0).sum().item())


def main() -> None:
    torch.manual_seed(0)
    config = default_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    images = torch.rand(1, config.num_cameras, 3, config.image_height, config.image_width)
    radar_points = make_radar_returns(config=config)
    lidar2img = make_surround_cameras(config=config)

    model = FUTR3D_Fusion(config=config).to(device).eval()
    images, radar_points, lidar2img = (t.to(device) for t in (images, radar_points, lidar2img))

    with torch.no_grad():
        out = model(images=images, radar_points=radar_points, lidar2img=lidar2img)

    scores = out["class_logits"].softmax(dim=-1)
    confidence, labels = scores.max(dim=-1)
    top = confidence[0].topk(8).indices

    hits_cam, hits_radar = sensor_coverage(
        reference_points=out["reference_points"], lidar2img=lidar2img,
        radar_xy=radar_points[..., :2], config=config,
    )

    print(f"device            : {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")
    print(f"queries           : {config.num_queries}")
    print(f"camera-visible    : {hits_cam} queries project into >=1 view")
    print(f"radar-associated  : {hits_radar} queries pooled a nearby return")
    print(f"finite output     : {torch.isfinite(out['centers']).all().item()}")
    print("\ntop-8 detections (center xyz [m] | size whl [m] | yaw [rad] | vel xy [m/s] | class)")
    for q in top.tolist():
        cx, cyc, cz = out["centers"][0, q].tolist()
        w, l, h = out["sizes"][0, q].tolist()
        yaw = out["yaw"][0, q].item()
        vx, vy = out["velocity"][0, q].tolist()
        print(f"  ({cx:6.1f},{cyc:6.1f},{cz:5.1f}) | ({w:4.1f},{l:4.1f},{h:4.1f}) | "
              f"{yaw:5.2f} | ({vx:5.2f},{vy:5.2f}) | class {labels[0, q].item()}")


if __name__ == "__main__":
    main()
