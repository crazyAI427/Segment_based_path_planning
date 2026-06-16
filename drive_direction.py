#!/usr/bin/env python
"""Drivable-path + steering-direction visualization (Tesla/Waymo style).

Turns SegFormer-B4 (Cityscapes) semantic segmentation into an autonomous-driving
style overlay:

  * free drivable space (road) shaded green,
  * the ego-anchored drivable *corridor* extracted via connected components,
  * a perspective path "ribbon" along the smoothed corridor centerline,
  * a steering-direction arrow (STRAIGHT / LEFT / RIGHT + angle),
  * obstacle boxes (vehicles / people); ones inside the corridor are flagged
    red and the path ribbon stops before the nearest one,
  * a HUD with the driving decision.

For every *.png / *.jpg in this folder (skipping generated outputs) it writes:
    <name>_drive.png   - the driving overlay
    <name>_drive_panel.png - input | overlay side-by-side

Run:  ./venv/bin/python drive_direction.py
"""
import os
import glob

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")

# ---- Cityscapes label ids (trainId order) --------------------------------
ROAD_IDS = {0}                       # drivable surface (road + lane markings)
VEHICLE_IDS = {13, 14, 15, 16, 17, 18}   # car truck bus train motorcycle bicycle
HUMAN_IDS = {11, 12}                 # person, rider
OBSTACLE_IDS = VEHICLE_IDS | HUMAN_IDS
ID_NAME = {
    11: "person", 12: "rider", 13: "car", 14: "truck", 15: "bus",
    16: "train", 17: "motorcycle", 18: "bicycle",
}

# ---- colors (BGR, since we draw/save with OpenCV) -------------------------
C_FREESPACE = (40, 200, 40)      # green road shading
C_PATH = (255, 200, 0)           # cyan/blue path ribbon
C_CLEAR = (60, 220, 60)          # green  arrow/status
C_CAUTION = (0, 200, 255)        # amber  arrow/status
C_STOP = (40, 40, 240)           # red    arrow/status
C_OBST_PATH = (40, 40, 240)      # red  - obstacle in corridor
C_OBST_SIDE = (200, 200, 60)     # cyan - obstacle off path


# ==========================================================================
# Segmentation
# ==========================================================================
def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = SegformerImageProcessor.from_pretrained(MODEL_DIR)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_DIR).to(device).eval()
    return processor, model, device


def segment(image_rgb, processor, model, device):
    """Return (H, W) int array of Cityscapes class ids at full resolution."""
    H, W = image_rgb.shape[:2]
    inputs = processor(images=Image.fromarray(image_rgb), return_tensors="pt").to(device)
    with torch.no_grad():
        logits = model(**inputs).logits
    logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
    return logits.argmax(dim=1)[0].cpu().numpy().astype(np.int32)


# ==========================================================================
# Drivable corridor + path
# ==========================================================================
def drivable_corridor(seg):
    """Pick the road connected-component anchored at the ego (bottom-center).

    Returns (mask, ok). `ok` is False when there is no usable road near the ego.
    """
    H, W = seg.shape
    road = np.isin(seg, list(ROAD_IDS)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(road, connectivity=8)
    if n <= 1:
        return np.zeros_like(road, bool), False

    # Seed: bottom-center strip (above where the ego hood usually sits).
    strip = labels[int(H * 0.55):, int(W * 0.30):int(W * 0.70)]
    vals = strip[strip > 0]
    if vals.size > 0:
        ego_label = np.bincount(vals).argmax()
    else:
        # No road directly ahead of the ego: fall back to the largest road blob.
        ego_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        if stats[ego_label, cv2.CC_STAT_AREA] < 0.01 * H * W:
            return np.zeros_like(road, bool), False
    return labels == ego_label, True


def trace_centerline(mask):
    """Scan rows bottom->top, returning per-row (y, left, right, center) of the
    contiguous corridor, plus the dict {y: (left, right)} for obstacle tests."""
    H, W = mask.shape
    min_px = max(8, int(W * 0.012))      # ignore slivers / noise
    gap_limit = max(4, int(H * 0.05))    # tolerate small vertical gaps
    rows, extent = [], {}
    started, misses = False, 0
    for y in range(H - 1, -1, -1):
        xs = np.where(mask[y])[0]
        if xs.size >= min_px:
            left, right = int(xs.min()), int(xs.max())
            center = float(np.median(xs))
            rows.append((y, left, right, center))
            extent[y] = (left, right)
            started, misses = True, 0
        elif started:
            misses += 1
            if misses > gap_limit:
                break
    return rows, extent


# ribbon half-width (px) at row y, given the near/far rows and image width.
W_NEAR_FRAC, W_FAR_FRAC = 0.16, 0.025      # full ribbon widths, near and far


def ribbon_half_width(y, y_near, y_far, W):
    span = max(y_near - y_far, 1)
    t = np.clip((y - y_far) / span, 0.0, 1.0)          # 1 near -> 0 far
    return (W * W_FAR_FRAC + W * (W_NEAR_FRAC - W_FAR_FRAC) * t) / 2


def fit_path(rows):
    """Smooth the corridor centerline x = f(y) with a (clamped) polynomial fit.
    Returns (ys, xs_smooth, poly) sampled densely, or None if too few points."""
    if len(rows) < 8:
        return None
    ys = np.array([r[0] for r in rows], dtype=np.float64)
    cx = np.array([r[3] for r in rows], dtype=np.float64)
    deg = 2 if len(rows) >= 20 else 1
    poly = np.polyfit(ys, cx, deg)
    y_lo, y_hi = int(ys.min()), int(ys.max())          # lo=far(top), hi=near(bottom)
    sample_ys = np.arange(y_hi, y_lo - 1, -2)          # near -> far
    sample_xs = np.clip(np.polyval(poly, sample_ys), 0, None)
    return sample_ys.astype(int), sample_xs, poly


# ==========================================================================
# Obstacles
# ==========================================================================
def find_obstacles(seg, path):
    """Box every vehicle/person blob; flag those whose footprint sits inside the
    predicted *path lane* (not merely the wider free space). Returns
    (list_of_obstacles, nearest_in_path_y or None)."""
    H, W = seg.shape
    area_min = max(150, int(0.0004 * H * W))
    obstacles, nearest_y = [], None

    if path is not None:
        ys, _, poly = path
        y_near, y_far = int(ys[0]), int(ys[-1])
    else:
        poly = None

    for cid in OBSTACLE_IDS:
        m = (seg == cid).astype(np.uint8)
        if m.sum() == 0:
            continue
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        for i in range(1, n):
            x, y, w, h, area = stats[i]
            if area < area_min:
                continue
            foot_x = x + w // 2          # footprint = bottom-center of the box
            foot_y = min(y + h, H - 1)

            in_path = False
            if poly is not None and y_far <= foot_y <= y_near:
                center = float(np.polyval(poly, foot_y))
                # lane tolerance: ribbon half-width with margin for vehicle bulk.
                tol = ribbon_half_width(foot_y, y_near, y_far, W) * 1.5 + w * 0.25
                in_path = abs(foot_x - center) <= tol

            obstacles.append({"box": (x, y, w, h), "name": ID_NAME[cid],
                              "in_path": in_path, "near_y": foot_y})
            if in_path:
                nearest_y = max(nearest_y or 0, foot_y)
    return obstacles, nearest_y


# ==========================================================================
# Decision
# ==========================================================================
def decide(path, nearest_obstacle_y, H, corridor_ok):
    """Compute heading + driving decision. Returns a dict of result fields."""
    if not corridor_ok or path is None:
        return {"status": "NO DRIVABLE PATH", "turn": "STOP", "angle": 0.0,
                "color": C_STOP, "ego": None, "look": None}

    ys, xs, _ = path
    ego_x, ego_y = float(xs[0]), float(ys[0])           # nearest point
    look_x, look_y = float(xs[-1]), float(ys[-1])       # farthest clear point

    dx = look_x - ego_x
    dy = max(ego_y - look_y, 1.0)                        # rows ahead (positive)
    angle = float(np.degrees(np.arctan2(dx, dy)))        # +ve => path bends right

    if abs(angle) < 6:
        turn = "STRAIGHT"
    elif angle > 0:
        turn = "SLIGHT RIGHT" if angle < 20 else "RIGHT"
    else:
        turn = "SLIGHT LEFT" if angle > -20 else "LEFT"

    # Obstacle gating overrides the colour / status.
    if nearest_obstacle_y is not None:
        frac = nearest_obstacle_y / H                    # closer -> larger
        if frac > 0.72:
            return {"status": f"STOP - obstacle ahead ({turn.lower()} blocked)",
                    "turn": "STOP", "angle": angle, "color": C_STOP,
                    "ego": (ego_x, ego_y), "look": (look_x, look_y)}
        if frac > 0.55:
            return {"status": f"CAUTION - obstacle ahead, {turn.lower()}",
                    "turn": turn, "angle": angle, "color": C_CAUTION,
                    "ego": (ego_x, ego_y), "look": (look_x, look_y)}

    return {"status": f"CLEAR - go {turn.lower()}", "turn": turn, "angle": angle,
            "color": C_CLEAR, "ego": (ego_x, ego_y), "look": (look_x, look_y)}


# ==========================================================================
# Rendering
# ==========================================================================
def alpha_fill(img, pts, color, alpha):
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts.astype(np.int32)], color)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def render(image_bgr, mask, path, obstacles, result, nearest_obstacle_y):
    H, W = mask.shape
    out = image_bgr.copy()

    # 1) free drivable space (the whole ego corridor), faint green.
    if mask.any():
        green = np.zeros_like(out)
        green[mask] = C_FREESPACE
        cv2.addWeighted(green, 0.35, out, 1.0, 0, out)

    # 2) perspective path ribbon along the centerline, ending before any
    #    in-corridor obstacle.
    if path is not None and result["ego"] is not None:
        ys, xs, _ = path
        y_near, y_far = ys[0], ys[-1]
        if nearest_obstacle_y is not None and result["turn"] == "STOP":
            keep = ys >= nearest_obstacle_y          # stop ribbon at obstacle
            if keep.any():
                ys, xs = ys[keep], xs[keep]
                y_far = ys[-1]
        left_pts, right_pts = [], []
        for y, x in zip(ys, xs):
            half = ribbon_half_width(y, y_near, y_far, W)
            left_pts.append((x - half, y))
            right_pts.append((x + half, y))
        ribbon = np.array(left_pts + right_pts[::-1])
        alpha_fill(out, ribbon, result["color"], 0.45)
        # dashed centerline
        for i in range(0, len(ys), 6):
            cv2.circle(out, (int(xs[i]), int(ys[i])), 2, (255, 255, 255), -1)

    # 3) obstacle boxes
    for o in obstacles:
        x, y, w, h = o["box"]
        col = C_OBST_PATH if o["in_path"] else C_OBST_SIDE
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        tag = o["name"] + (" !" if o["in_path"] else "")
        cv2.putText(out, tag, (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    # 4) direction arrow
    if result["ego"] is not None:
        ex, ey = result["ego"]
        if result["turn"] == "STOP":
            tip = (int(ex), int(ey - H * 0.10))
        else:
            ang = np.radians(result["angle"])
            length = H * 0.22
            tip = (int(ex + np.sin(ang) * length), int(ey - np.cos(ang) * length))
        cv2.arrowedLine(out, (int(ex), int(ey)), tip, result["color"],
                        8, cv2.LINE_AA, tipLength=0.3)

    # 5) HUD
    draw_hud(out, result)
    return out


def draw_hud(out, result):
    H, W = out.shape[:2]
    panel = out.copy()
    cv2.rectangle(panel, (0, 0), (int(W * 0.34), 96), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.55, out, 0.45, 0, out)
    cv2.putText(out, result["status"], (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, result["color"], 2, cv2.LINE_AA)
    cv2.putText(out, f"steer: {result['turn']}", (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"heading: {result['angle']:+.1f} deg", (12, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


# ==========================================================================
def main():
    import sys
    in_dir = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE

    processor, model, device = load_model()
    print(f"Device: {device} | input dir: {in_dir}")

    images = sorted(
        p for ext in ("*.png", "*.jpg", "*.jpeg")
        for p in glob.glob(os.path.join(in_dir, ext))
        if not p.endswith(("_mask.png", "_overlay.png", "_panel.png",
                            "_drive.png", "_drive_panel.png"))
    )
    if not images:
        print("No input images found.")
        return

    for path_ in images:
        name = os.path.splitext(os.path.basename(path_))[0]
        bgr = cv2.imread(path_)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        seg = segment(rgb, processor, model, device)
        mask, ok = drivable_corridor(seg)
        rows, extent = trace_centerline(mask) if ok else ([], {})
        path = fit_path(rows)
        obstacles, nearest_y = find_obstacles(seg, path)
        result = decide(path, nearest_y, seg.shape[0], ok and path is not None)

        out = render(bgr, mask, path, obstacles, result, nearest_y)
        cv2.imwrite(os.path.join(in_dir, f"{name}_drive.png"), out)
        panel = np.hstack([bgr, out])
        cv2.imwrite(os.path.join(in_dir, f"{name}_drive_panel.png"), panel)

        n_path = sum(o["in_path"] for o in obstacles)
        print(f"  {os.path.basename(path_)}: {result['status']} "
              f"| heading {result['angle']:+.1f} deg "
              f"| obstacles {len(obstacles)} ({n_path} in path)")
    print("Done.")


if __name__ == "__main__":
    main()
