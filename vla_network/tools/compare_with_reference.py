"""Compare a live GraspVLA server against the recorded request/response pair.

The repository ships `visualization/trial-20250507120350_data.npy`, which contains a
request recorded from a real robot cell together with the response produced by the
released checkpoint.  This script replays the request against a running server
(`vla_network.scripts.serve`), measures latency, and scores the response against the
recording.

Run it while the server is up:

    uv run --no-sync python -m vla_network.tools.compare_with_reference \
        --port 6666 \
        --input visualization/trial-20250507120350_data.npy \
        --out vla_network/tools/out
"""

from __future__ import annotations

import argparse
import io
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from vla_network.scripts.offline_test import _normalize_request, request_server


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def decode_image(value, compressed: bool) -> np.ndarray:
    """Decode one frame of a recorded request."""
    if compressed or isinstance(value, (bytes, bytearray)):
        return np.array(Image.open(io.BytesIO(value)).convert("RGB"))
    return np.asarray(value).copy()


def iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    """Intersection-over-union of two xyxy boxes."""
    xa0, ya0 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    xa1, ya1 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    inter = max(0.0, xa1 - xa0) * max(0.0, ya1 - ya0)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def draw_box(image: np.ndarray, box, color, label: str | None = None,
             label_above: bool = True) -> np.ndarray:
    image = image.copy()
    height, width = image.shape[:2]
    x0, y0, x1, y1 = np.clip(np.asarray(box, dtype=float), 0, [width, height, width, height])
    import cv2

    cv2.rectangle(
        image,
        (int(round(x0)), int(round(y0))),
        (int(round(x1)), int(round(y1))),
        color,
        2,
    )
    if label:
        y = int(y0) - 5 if label_above else min(int(y1) + 13, height - 3)
        x = max(int(x0), 0)
        cv2.putText(image, label, (x, max(y, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, color, 1, cv2.LINE_AA)
    return image


def as_boxes(raw) -> list[np.ndarray]:
    return [np.asarray(box, dtype=float).reshape(4) for box in raw]


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=6666)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--input", default="visualization/trial-20250507120350_data.npy")
    parser.add_argument("--out", default="vla_network/tools/out")
    parser.add_argument("--repeat", type=int, default=3, help="number of timed requests")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.input, allow_pickle=True).item()
    request = _normalize_request(data["request"])
    reference = data.get("response")
    print(f"task: {request['text']!r}")

    # ---- replay the request a few times: latency + determinism of the COT outputs ----
    latencies, responses = [], []
    for _ in range(args.repeat):
        t0 = time.time()
        response = request_server(request, args.host, args.port, args.timeout)
        latencies.append(time.time() - t0)
        responses.append(response)
    print(f"latency over {args.repeat} requests: "
          f"mean {np.mean(latencies) * 1000:.0f} ms, min {np.min(latencies) * 1000:.0f} ms, "
          f"max {np.max(latencies) * 1000:.0f} ms")
    first = responses[0]

    model_keys = ["left", "right"]  # serve.py emits bboxes in model image-key order
    boxes = as_boxes(first["debug"]["bbox"])
    box_stability = float(
        max(abs(boxes[i] - as_boxes(r["debug"]["bbox"])[i]).max()
            for r in responses[1:] for i in range(len(boxes)))
    ) if len(responses) > 1 else 0.0
    print(f"bbox max deviation across repeats: {box_stability:.3g} px (argmax decoding is deterministic)")

    report: dict = {
        "task": request["text"],
        "latency_ms": {"mean": float(np.mean(latencies) * 1000),
                       "min": float(np.min(latencies) * 1000),
                       "max": float(np.max(latencies) * 1000)},
        "bbox_repeat_max_dev_px": box_stability,
        "model_keys": model_keys,
        "predicted_bbox": {k: boxes[i].tolist() for i, k in enumerate(model_keys)},
        "predicted_goal": np.asarray(first["debug"]["pose"]).reshape(6).tolist()
        if "pose" in first["debug"] else None,
        "num_action_steps": len(first["result"]),
        "action": np.asarray(first["result"], dtype=float).tolist(),
    }

    # ---- compare with the recording ----
    if reference is not None:
        ref_boxes = as_boxes(reference["debug"]["bbox"])
        ref_goal = np.concatenate([np.asarray(reference["debug"]["pose"][0]),
                                   np.asarray(reference["debug"]["pose"][1])])

        # The 2025-05-07 recording lists boxes as [front, side] while the current
        # serve.py lists them as [left(side), right(front)].  Score both assignments
        # and keep the better one, reporting which one it was.
        def score(order: list[int]) -> tuple[float, list[float]]:
            pairs = [(boxes[i], ref_boxes[order[i]]) for i in range(len(boxes))]
            ious = [iou(a, b) for a, b in pairs]
            errs = [float(np.abs(a - b).max()) for a, b in pairs]
            return float(np.mean(ious)), errs

        straight_iou, straight_err = score([0, 1])
        swapped_iou, swapped_err = score([1, 0])
        if swapped_iou >= straight_iou:
            order, mean_iou, max_err = [1, 0], swapped_iou, swapped_err
            order_note = "reference order is [front, side] (reversed w.r.t. current serve.py)"
        else:
            order, mean_iou, max_err = [0, 1], straight_iou, straight_err
            order_note = "reference order matches current serve.py"
        print(f"bbox IoU vs recording: mean {mean_iou:.3f} ({order_note})")

        # goal comparison, both in model space and in 256-bin token space
        goal = np.asarray(report["predicted_goal"], dtype=float)
        d_goal = np.abs(goal - ref_goal)
        report["reference_bbox"] = {k: ref_boxes[order[i]].tolist() for i, k in enumerate(model_keys)}
        report["bbox_match"] = {
            "assignment": order_note,
            "mean_iou": mean_iou,
            "max_abs_err_px": max_err,
            "per_camera": {
                k: {"iou": iou(boxes[i], ref_boxes[order[i]]),
                    "max_abs_err_px": max_err[i],
                    "pred": boxes[i].tolist(),
                    "ref": ref_boxes[order[i]].tolist()}
                for i, k in enumerate(model_keys)
            },
        }
        report["goal_match"] = {
            "pred": goal.tolist(),
            "ref": ref_goal.tolist(),
            "abs_err": d_goal.tolist(),
        }
        ref_actions = np.asarray(reference["result"], dtype=float)
        num_action_steps = len(first["result"])
        report["action_match"] = {
            "pred_steps": num_action_steps,
            "ref_steps": int(len(ref_actions)),
            "note": "the recording predates the current dt=0.3 s interpolation "
                    f"({len(ref_actions)} vs {num_action_steps} executed steps); actions are "
                    "samples from the flow-matching prior and are not bit-reproducible",
        }

        # ---- figure: boxes drawn on the original request frames ----
        side = decode_image(request["image_wrist_array"][-1], bool(request.get("compressed")))
        front = decode_image(request["image_array"][-1], bool(request.get("compressed")))
        # the model resizes frames to config.image_size before predicting, so scale the
        # predicted boxes back to the resolution of the recorded frames
        scale = np.array([side.shape[1], side.shape[0], side.shape[1], side.shape[0]]) / 224.0
        panels = [
            ("side (model key 'left')", side, boxes[0] * scale, ref_boxes[order[0]] * scale),
            ("front (model key 'right')", front, boxes[1] * scale, ref_boxes[order[1]] * scale),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for axis, (title, image, pred, ref) in zip(axes, panels):
            vis = draw_box(image, pred, (0, 255, 0), "current", label_above=True)
            vis = draw_box(vis, ref, (255, 64, 64), "recording", label_above=False)
            axis.imshow(vis)
            axis.set_title(f"{title}\nIoU {iou(pred, ref):.3f}", fontsize=10)
            axis.axis("off")
        fig.suptitle("pick up pen | bbox: green=current model, red=2025-05-07 recording")
        fig.tight_layout()
        fig.savefig(out_dir / "reference_bbox_compare.png", dpi=150)
        plt.close(fig)

    with open(out_dir / "reference_report.json", "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print("\n== summary ==")
    print(json.dumps({k: report[k] for k in report
                      if k in ("latency_ms", "bbox_match", "goal_match")}, indent=2)[:4000])
    print(f"\nartifacts written to {out_dir}")


if __name__ == "__main__":
    main()
