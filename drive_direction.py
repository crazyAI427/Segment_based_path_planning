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

# ---- steering / pure-pursuit knobs ---------------------------------------
LOOKAHEAD_FRAC = 0.30    # aim point sits this fraction of image-height ahead
N_WAYPOINTS = 6          # sparse dots drawn between the ego and aim points
EMA_ALPHA = 0.5          # temporal smoothing weight for --video (new vs prev)

# ---- colors (BGR, since we draw/save with OpenCV) -------------------------
C_FREESPACE = (40, 200, 40)      # green road shading
C_AIM = (255, 180, 0)            # aim point / waypoints (Tesla blue-cyan)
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
# Steering target (pure-pursuit) + decision
# ==========================================================================
def path_geometry(path, nearest_obstacle_y, H,
                  lookahead_frac=LOOKAHEAD_FRAC, n_dots=N_WAYPOINTS):
    """Pure-pursuit style steering target. Returns geometry as a dict
    {ego, aim, waypoints} in image pixels, or None when there is no path.

    The car is steered toward a single look-ahead *aim point* sitting
    `lookahead_frac` of the image height ahead, pulled back to the nearest
    in-lane obstacle so we never aim past a blocker. `n_dots` is the number of
    intermediate waypoints drawn between the ego and aim points.
    """
    if path is None:
        return None
    ys, xs, poly = path
    ego_x, ego_y = float(xs[0]), float(ys[0])            # near anchor (the car)
    y_far = float(ys[-1])                                # farthest clear row

    target_y = ego_y - lookahead_frac * H                # look-ahead row (up = ahead)
    target_y = max(target_y, y_far)                      # don't aim past clear space
    if nearest_obstacle_y is not None:                   # nor past a blocker
        target_y = max(target_y, float(nearest_obstacle_y))
    target_y = min(target_y, ego_y)
    aim_x = float(np.clip(np.polyval(poly, target_y), 0, None))

    wp_ys = np.linspace(ego_y, target_y, max(n_dots, 0) + 2)   # +2 for the endpoints
    waypoints = [(float(np.clip(np.polyval(poly, y), 0, None)), float(y)) for y in wp_ys]
    return {"ego": (ego_x, ego_y), "aim": (aim_x, target_y), "waypoints": waypoints}


def classify(geom, nearest_obstacle_y, H, corridor_ok):
    """Turn the (possibly smoothed) ego/aim geometry into a steering decision."""
    if not corridor_ok or geom is None:
        return {"status": "NO DRIVABLE PATH", "turn": "STOP", "angle": 0.0,
                "color": C_STOP, "blocked": True}

    (ego_x, ego_y), (aim_x, aim_y) = geom["ego"], geom["aim"]
    dx = aim_x - ego_x
    dy = max(ego_y - aim_y, 1.0)                          # rows ahead (positive)
    angle = float(np.degrees(np.arctan2(dx, dy)))         # +ve => steer right

    if abs(angle) < 6:
        turn = "STRAIGHT"
    elif angle > 0:
        turn = "SLIGHT RIGHT" if angle < 20 else "RIGHT"
    else:
        turn = "SLIGHT LEFT" if angle > -20 else "LEFT"

    # Obstacle proximity gates the status / colour (size-aware via aim pull-back).
    if nearest_obstacle_y is not None:
        frac = nearest_obstacle_y / H                     # closer -> larger
        if frac > 0.66:
            return {"status": f"STOP - obstacle ahead ({turn.lower()} blocked)",
                    "turn": "STOP", "angle": angle, "color": C_STOP, "blocked": True}
        if frac > 0.50:
            return {"status": f"CAUTION - obstacle ahead, {turn.lower()}",
                    "turn": turn, "angle": angle, "color": C_CAUTION, "blocked": False}

    return {"status": f"CLEAR - go {turn.lower()}", "turn": turn, "angle": angle,
            "color": C_CLEAR, "blocked": False}


def smooth_geometry(geom, prev, alpha=EMA_ALPHA):
    """EMA-smooth the ego/aim points across frames (for --video sequences)."""
    if geom is None or prev is None:
        return geom

    def blend(a, b):
        return (alpha * a[0] + (1 - alpha) * b[0], alpha * a[1] + (1 - alpha) * b[1])

    return {"ego": blend(geom["ego"], prev["ego"]),
            "aim": blend(geom["aim"], prev["aim"]),
            "waypoints": geom["waypoints"]}


# ==========================================================================
# Rendering  (point / aim-based, not a drawn path line)
# ==========================================================================
def render(image_bgr, mask, geom, obstacles, result, aim_radius=0):
    H, W = mask.shape
    out = image_bgr.copy()

    # 1) free drivable space, faint green (context only).
    if mask.any():
        green = np.zeros_like(out)
        green[mask] = C_FREESPACE
        cv2.addWeighted(green, 0.30, out, 1.0, 0, out)

    # 2) obstacle boxes (drawn first so the steering markers sit on top).
    for o in obstacles:
        x, y, w, h = o["box"]
        col = C_OBST_PATH if o["in_path"] else C_OBST_SIDE
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        tag = o["name"] + (" !" if o["in_path"] else "")
        cv2.putText(out, tag, (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    # 3) steering output = ego point + aim point (the per-frame direction).
    if geom is not None:
        ex, ey = map(int, geom["ego"])
        ax, ay = map(int, geom["aim"])
        color = result["color"]
        r_aim = aim_radius if aim_radius > 0 else max(8, int(W * 0.012))
        r_ego = max(5, int(r_aim * 0.6))
        r_dot = max(3, int(r_aim * 0.4))

        # sparse waypoint dots between ego and aim (the trajectory hint)
        for wx, wy in geom["waypoints"][1:-1]:
            cv2.circle(out, (int(wx), int(wy)), r_dot, C_AIM, -1, cv2.LINE_AA)

        # near (ego) point
        cv2.circle(out, (ex, ey), r_ego, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, (ex, ey), r_ego, color, 2, cv2.LINE_AA)

        # front (aim) point - the look-ahead target the car drives toward
        cv2.circle(out, (ax, ay), r_aim, color, -1, cv2.LINE_AA)
        cv2.circle(out, (ax, ay), r_aim + 3, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(out, "AIM", (ax + r_aim + 4, ay + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    # 4) HUD
    draw_hud(out, result, geom)
    return out


def draw_hud(out, result, geom=None):
    H, W = out.shape[:2]
    panel = out.copy()
    cv2.rectangle(panel, (0, 0), (int(W * 0.34), 124), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.55, out, 0.45, 0, out)
    cv2.putText(out, result["status"], (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, result["color"], 2, cv2.LINE_AA)
    cv2.putText(out, f"steer: {result['turn']}", (12, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"heading: {result['angle']:+.1f} deg", (12, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if geom is not None:
        ax, ay = geom["aim"]
        cv2.putText(out, f"aim: ({int(ax)}, {int(ay)})", (12, 108),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_AIM, 1, cv2.LINE_AA)


# ==========================================================================
def main():
    import argparse
    ap = argparse.ArgumentParser(description="Drivable steering-direction overlay.")
    ap.add_argument("input_dir", nargs="?", default=HERE,
                    help="folder of frames/images (default: this folder)")
    ap.add_argument("--video", action="store_true",
                    help="treat inputs as an ordered frame sequence and EMA-smooth "
                         "the aim point across frames")
    ap.add_argument("--aim-radius", type=int, default=0,
                    help="aim-point circle radius in px (0 = auto from width)")
    ap.add_argument("--dots", type=int, default=N_WAYPOINTS - 2,
                    help="number of blue waypoint dots between ego and aim")
    ap.add_argument("--lookahead", type=float, default=LOOKAHEAD_FRAC,
                    help="aim-point distance as a fraction of image height "
                         "(smaller = nearer the car)")
    args = ap.parse_args()
    in_dir = os.path.abspath(args.input_dir)

    processor, model, device = load_model()
    mode = "video (temporal smoothing)" if args.video else "per-frame (independent)"
    print(f"Device: {device} | input dir: {in_dir} | mode: {mode}")

    images = sorted(
        p for ext in ("*.png", "*.jpg", "*.jpeg")
        for p in glob.glob(os.path.join(in_dir, ext))
        if not p.endswith(("_mask.png", "_overlay.png", "_panel.png",
                            "_drive.png", "_drive_panel.png"))
    )
    if not images:
        print("No input images found.")
        return

    prev_geom = None
    for path_ in images:
        name = os.path.splitext(os.path.basename(path_))[0]
        bgr = cv2.imread(path_)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        seg = segment(rgb, processor, model, device)
        mask, ok = drivable_corridor(seg)
        rows, _ = trace_centerline(mask) if ok else ([], {})
        path = fit_path(rows)
        obstacles, nearest_y = find_obstacles(seg, path)

        geom = path_geometry(path, nearest_y, seg.shape[0],
                             lookahead_frac=args.lookahead, n_dots=args.dots)
        if args.video:                       # smooth the aim point across frames
            geom = smooth_geometry(geom, prev_geom)
            prev_geom = geom
        result = classify(geom, nearest_y, seg.shape[0], ok and path is not None)

        out = render(bgr, mask, geom, obstacles, result, aim_radius=args.aim_radius)
        cv2.imwrite(os.path.join(in_dir, f"{name}_drive.png"), out)
        panel = np.hstack([bgr, out])
        cv2.imwrite(os.path.join(in_dir, f"{name}_drive_panel.png"), panel)

        n_path = sum(o["in_path"] for o in obstacles)
        aim = f"({int(geom['aim'][0])},{int(geom['aim'][1])})" if geom else "-"
        print(f"  {os.path.basename(path_)}: {result['status']} "
              f"| heading {result['angle']:+.1f} deg | aim {aim} "
              f"| obstacles {len(obstacles)} ({n_path} in path)")
    print("Done.")


if __name__ == "__main__":
    main()
