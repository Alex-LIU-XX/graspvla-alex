#!/usr/bin/env python
"""Render the GraspVLA inference results as figures.

Reads the recorded request/response pair (visualization/trial-20250507120350_data.npy)
and the model's predictions already captured in vla_network/tools/out/reference_report.json,
then draws:

  * vla_network/tools/out/inference_visualization.png  — predicted vs recorded bbox on
                                             both cameras, plus the predicted grasp pose.
  * vla_network/tools/out/action_trajectory.png        — the 12 executed steps (delta
                                             actions) as a path.

Run:  uv run --no-sync python -m vla_network.tools.visualize_inference
"""
import io
import json
import pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import matplotlib.font_manager as fm

ROOT = pathlib.Path(__file__).resolve().parents[2]
TRIAL = ROOT / "visualization" / "trial-20250507120350_data.npy"
REPORT = ROOT / "vla_network" / "tools" / "out" / "reference_report.json"
OUT = ROOT / "vla_network" / "tools" / "out"


def _font(size: int):
    for name in ("DejaVu Sans", "Liberation Sans", "Noto Sans CJK SC"):
        p = fm.findfont(fm.FontProperties(family=name), fallback_to_default=True)
        if p:
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_trial_images():
    d = np.load(TRIAL, allow_pickle=True).item()
    req = d["request"]
    imgs = {}
    for k in ("front_view_image", "side_view_image"):
        v = req[k]
        b = v[0] if isinstance(v, (list, tuple)) else (v.tobytes() if isinstance(v, np.ndarray) else v)
        imgs[k] = Image.open(io.BytesIO(b)).convert("RGB")
    return imgs


def draw_bbox(img, bbox, color, width=4, dash=None):
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = [float(v) for v in bbox]
    if dash:
        # dashed rectangle
        segs = 20
        pts = [(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)]
        for a, b in zip(pts[:-1], pts[1:]):
            ax, ay = a
            bx, by = b
            for s in range(segs):
                if s % 2:
                    continue
                p0 = (ax + (bx - ax) * s / segs, ay + (by - ay) * s / segs)
                p1 = (ax + (bx - ax) * (s + 1) / segs, ay + (by - ay) * (s + 1) / segs)
                draw.line([p0, p1], fill=color, width=width)
    else:
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    return img


def draw_crosshair(img, cx, cy, color, r=18, width=3):
    draw = ImageDraw.Draw(img)
    draw.line([cx - r, cy, cx + r, cy], fill=color, width=width)
    draw.line([cx, cy - r, cx, cy + r], fill=color, width=width)
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=width)
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rep = json.loads((REPORT).read_text())
    imgs = load_trial_images()

    pred_bbox = rep["predicted_bbox"]          # left=side, right=front
    ref_bbox = rep["reference_bbox"]           # left=side, right=front
    pred_goal = rep["predicted_goal"]
    ref_goal = rep["goal_match"]["ref"]
    action = np.asarray(rep["action"])

    # panel: (image, predicted bbox, recorded bbox, title, sub)
    panels = [
        (imgs["side_view_image"], pred_bbox["left"], ref_bbox["left"], "side camera", "model key: left"),
        (imgs["front_view_image"], pred_bbox["right"], ref_bbox["right"], "front camera", "model key: right"),
    ]

    GREEN = (40, 200, 60)
    RED = (235, 60, 50)
    CYAN = (30, 180, 255)
    fnt_big = _font(22)
    fnt_small = _font(15)

    W, H = 256, 256
    annotated = []
    for img, pb, rb, title, sub in panels:
        img = img.copy()
        img = draw_bbox(img, rb, RED, width=4, dash=True)
        img = draw_bbox(img, pb, GREEN, width=5)
        cx, cy = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
        img = draw_crosshair(img, cx, cy, CYAN, r=18, width=3)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, W, 30], fill=(0, 0, 0))
        d.text((8, 6), f"{title}  ({sub})", fill=(255, 255, 255), font=fnt_small)
        annotated.append(np.asarray(img))

    # --- main figure: two camera panels + info panel ---
    fig = plt.figure(figsize=(16.5, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.82], wspace=0.06)
    for i, (arr, title) in enumerate(zip(annotated, ["side", "front"])):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(arr)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=13)

    info = fig.add_subplot(gs[0, 2])
    info.axis("off")
    tx = 0.02
    ty = 0.96
    def line(s, dy=0.045, size=11.5, weight="normal", color="black"):
        nonlocal ty
        info.text(tx, ty, s, transform=info.transAxes, fontsize=size,
                  weight=weight, color=color, family="monospace", va="top")
        ty -= dy

    line("instruction: pick up pen", size=13, weight="bold")
    ty -= 0.015
    line("— predicted bbox —", weight="bold")
    line(f"left (side)  {['%.1f' % v for v in pred_bbox['left']]}")
    line(f"right(front) {['%.1f' % v for v in pred_bbox['right']]}")
    ty -= 0.01
    line("— grasp goal (pred) —", weight="bold")
    line(f"xyz [m]: {['%.3f' % v for v in pred_goal[:3]]}")
    line(f"rpy [rad]: {['%.3f' % v for v in pred_goal[3:]]}")
    ty -= 0.01
    line("— grasp goal (recorded) —", weight="bold", color="darkred")
    line(f"xyz [m]: {['%.3f' % v for v in ref_goal[:3]]}", color="darkred")
    line(f"rpy [rad]: {['%.3f' % v for v in ref_goal[3:]]}", color="darkred")
    ty -= 0.01
    line("— bbox IoU vs recorded —", weight="bold")
    line("left(side): 0.939   right(front): 0.840")
    ty -= 0.01
    line(f"action: {len(action)} executed steps", weight="bold")
    line("(4 model steps x3 interpolated)")

    ty -= 0.015
    line("legend:", weight="bold", size=10.5)
    line("green  = model prediction", color="green", size=10.5)
    line("red    = recorded response", color="darkred", size=10.5)
    line("cyan + = grasp target (bbox center)", color="steelblue", size=10.5)

    fig.suptitle("GraspVLA inference: predicted bbox vs recorded response (task: pick up pen)",
                 fontsize=14, weight="bold")
    fig.savefig(OUT / "inference_visualization.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / "inference_visualization.png")

    # --- action trajectory figure ---
    pos = np.cumsum(action[:, :3], axis=0) * 1000.0   # metres -> mm
    gripper = action[:, -1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    t = np.arange(len(action))
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=t, cmap="viridis", s=120, zorder=3)
    ax.plot(pos[:, 0], pos[:, 1], "-", color="gray", lw=1.5, zorder=2)
    close = gripper > 0.5
    if close.any():
        ax.scatter(pos[close, 0], pos[close, 1], marker="^", s=220, c="red",
                   label="gripper close", zorder=4)
    ax.set_xlabel("Δx [mm]")
    ax.set_ylabel("Δy [mm]")
    ax.set_title("Predicted end-effector path (12 steps, top-down Δxy, mm)")
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("step index")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "action_trajectory.png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT / "action_trajectory.png")


if __name__ == "__main__":
    main()
