"""Render the FUTR3D fusion data-flow as a block diagram.

Draws how the modules in ``src/`` wire together — the two modality encoders,
the modality-agnostic feature sampler, and the iterative decoder — and writes it
to ``assets/diagrams/architecture.png``.

Run from the project root:  python src/diagram.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ASSETS = Path(__file__).resolve().parent.parent / "assets"

PALETTE = {
    "input": "#e8eef7",
    "camera": "#cfe3f7",
    "radar": "#d8f0dd",
    "query": "#f7e6cf",
    "fuse": "#efd9f2",
    "decoder": "#f7d6d6",
    "head": "#e3e3e3",
}


def box(ax, xy, w, h, text, color, fontsize=9):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=color, edgecolor="#404040", linewidth=1.1, zorder=2,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, zorder=3)
    return (x, y, w, h)


def arrow(ax, start, end, label=None, style="-|>", color="#404040", rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            start, end, arrowstyle=style, mutation_scale=14,
            color=color, linewidth=1.2, zorder=1,
            connectionstyle=f"arc3,rad={rad}",
        )
    )
    if label:
        mx, my = (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        ax.text(mx, my + 0.12, label, ha="center", va="bottom",
                fontsize=7.5, color="#555", zorder=3)


def right(b):     # right-edge midpoint of a box
    x, y, w, h = b
    return (x + w, y + h / 2)


def left(b):
    x, y, w, h = b
    return (x, y + h / 2)


def top(b):
    x, y, w, h = b
    return (x + w / 2, y + h)


def bottom(b):
    x, y, w, h = b
    return (x + w / 2, y)


def render() -> None:
    fig, ax = plt.subplots(figsize=(12, 7))

    # Column 1 — raw inputs.
    img = box(ax, (0.2, 5.6), 2.4, 0.9, "camera images\n(B, 6, 3, 224, 400)", PALETTE["input"])
    rad = box(ax, (0.2, 3.3), 2.4, 0.9, "radar returns\n(B, 256, 6)", PALETTE["input"])
    qry = box(ax, (0.2, 1.0), 2.4, 0.9, "query embeddings\n(128, 256)", PALETTE["input"])

    # Column 2 — encoders.
    cam_bb = box(ax, (3.3, 5.5), 2.7, 1.1,
                 "Camera_Backbone\nResNet-18 + FPN\nmaps @ stride 8/16/32", PALETTE["camera"])
    rad_enc = box(ax, (3.3, 3.2), 2.7, 1.1,
                  "Radar_Encoder\npoint-wise MLP\n256 per-point feats", PALETTE["radar"])
    ref = box(ax, (3.3, 1.0), 2.7, 0.9,
              "reference_branch\nsigmoid -> 128 ref points", PALETTE["query"])

    # Column 3 — MAFS.
    mafs = box(ax, (6.9, 3.2), 2.7, 3.4,
               "MAFS\n(per ref point)\n\nproject + bilinear\nsample cameras\n\n+\n\ngather radar\nwithin 4 m\n\n-> concat + fuse",
               PALETTE["fuse"], fontsize=8.5)

    # Column 4 — decoder loop.
    dec = box(ax, (10.2, 3.4), 2.6, 2.0,
              "Fusion_Decoder x3\n\nself-attention\n+ sensor feat\n+ FFN\n-> refine ref point",
              PALETTE["decoder"], fontsize=8.5)

    # Column 5 — heads.
    cls = box(ax, (10.4, 1.4), 2.4, 0.8, "cls_head\nclass logits (10)", PALETTE["head"])
    boxh = box(ax, (10.4, 0.3), 2.4, 0.8, "box_head\ncenter/size/yaw/vel", PALETTE["head"])

    # Wiring.
    arrow(ax, right(img), left(cam_bb))
    arrow(ax, right(rad), left(rad_enc))
    arrow(ax, right(qry), left(ref))

    arrow(ax, right(cam_bb), (6.9, 5.2), label="feature maps")
    arrow(ax, right(rad_enc), (6.9, 4.2), label="radar feats")
    arrow(ax, right(ref), (6.9, 3.5), label="ref points")

    arrow(ax, right(mafs), left(dec), label="sensor feature")
    # decoder feeds refined query back into MAFS each of the 3 layers.
    arrow(ax, bottom(dec), (9.6, 2.9), label="refined ref point", rad=0.3)
    arrow(ax, (9.6, 2.9), (8.25, 3.2), style="-|>", rad=0.3)

    arrow(ax, bottom(dec), top(cls), rad=-0.15)
    arrow(ax, bottom(dec), top(boxh), rad=-0.25)

    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("FUTR3D camera + radar fusion — data flow", fontsize=13, pad=8)

    (ASSETS / "diagrams").mkdir(parents=True, exist_ok=True)
    out = ASSETS / "diagrams" / "architecture.png"
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    render()
