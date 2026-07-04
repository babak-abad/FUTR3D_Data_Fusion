"""Render the FUTR3D fusion demo as bird's-eye-view figures.

Two artefacts are produced under ``assets/``:

  * ``inputs/bev_scene.png``  — the synthetic scene the detector sees: the six
    camera fields of view and the radar returns (coloured by RCS, arrows show
    radial velocity).
  * ``outputs/bev_detections.png`` — the same scene with the decoded 3D boxes
    laid on top, each oriented by its predicted yaw and shaded by confidence.

Run from the project root:  python src/visualize.py
"""

import math
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge

from config import default_config
from futr3d_fusion_demo import make_radar_returns, make_surround_cameras
from model import FUTR3D_Fusion

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def draw_camera_coverage(ax, config) -> None:
    """Draw one 90 deg wedge per camera to show where images can be sampled."""
    half_fov = math.degrees(math.atan((config.image_width / 2) / 200.0))
    radius = config.pc_range[3]
    for i in range(config.num_cameras):
        heading = math.degrees(2 * math.pi * i / config.num_cameras)
        ax.add_patch(
            Wedge(
                center=(0, 0), r=radius,
                theta1=heading - half_fov, theta2=heading + half_fov,
                facecolor="tab:blue", alpha=0.05, edgecolor="tab:blue", linewidth=0.6,
            )
        )


def draw_radar(ax, radar_points) -> None:
    """Scatter radar returns coloured by RCS with radial-velocity arrows."""
    x, y = radar_points[:, 0], radar_points[:, 1]
    rcs, vx, vy = radar_points[:, 3], radar_points[:, 4], radar_points[:, 5]
    ax.quiver(x, y, vx, vy, color="0.5", alpha=0.5, width=0.003,
              scale=40, zorder=2)
    scatter = ax.scatter(x, y, c=rcs, cmap="plasma", s=18, zorder=3,
                         edgecolors="none", label="radar return")
    plt.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04, label="radar RCS")


def draw_detections(ax, out, top_k: int) -> None:
    """Overlay the top-k boxes as yaw-oriented rectangles shaded by confidence."""
    scores = out["class_logits"].softmax(dim=-1)
    confidence, _ = scores.max(dim=-1)
    order = confidence[0].topk(top_k).indices

    peak = confidence[0, order].max().item()
    for q in order.tolist():
        cx, cy = out["centers"][0, q, :2].tolist()
        w, l, _ = out["sizes"][0, q].tolist()
        yaw = out["yaw"][0, q].item()
        alpha = 0.25 + 0.75 * confidence[0, q].item() / peak

        rect = Rectangle(
            (-l / 2, -w / 2), l, w, linewidth=1.4,
            edgecolor="tab:red", facecolor="none", alpha=alpha, zorder=4,
        )
        transform = (matplotlib.transforms.Affine2D()
                     .rotate(yaw).translate(cx, cy) + ax.transData)
        rect.set_transform(transform)
        ax.add_patch(rect)
        ax.plot([cx, cx + math.cos(yaw) * l * 0.6],
                [cy, cy + math.sin(yaw) * l * 0.6],
                color="tab:red", linewidth=1.0, alpha=alpha, zorder=4)


def style_axes(ax, config, title: str) -> None:
    limit = config.pc_range[3]
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.scatter([0], [0], marker="^", s=90, color="black", zorder=5, label="ego")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title(title)
    ax.grid(True, linestyle=":", alpha=0.4)


def render(config, radar_points, out, top_k: int = 16) -> None:
    radar_np = radar_points[0].cpu().numpy()

    (ASSETS / "inputs").mkdir(parents=True, exist_ok=True)
    (ASSETS / "outputs").mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 7))
    draw_camera_coverage(ax=ax, config=config)
    draw_radar(ax=ax, radar_points=radar_np)
    style_axes(ax=ax, config=config, title="FUTR3D input scene (BEV)")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(ASSETS / "inputs" / "bev_scene.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 7))
    draw_camera_coverage(ax=ax, config=config)
    draw_radar(ax=ax, radar_points=radar_np)
    draw_detections(ax=ax, out=out, top_k=top_k)
    style_axes(ax=ax, config=config, title=f"FUTR3D detections (top {top_k})")
    ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(ASSETS / "outputs" / "bev_detections.png", dpi=140)
    plt.close(fig)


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

    render(config=config, radar_points=radar_points, out=out)
    print(f"wrote {ASSETS / 'inputs' / 'bev_scene.png'}")
    print(f"wrote {ASSETS / 'outputs' / 'bev_detections.png'}")


if __name__ == "__main__":
    main()
