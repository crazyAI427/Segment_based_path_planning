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

# ---- camera ground-plane model (metric width estimates) ------------------
# Flat-ground pinhole model. Lateral metres-per-pixel = cam_height / (v - v0),
# which is INDEPENDENT of focal length (it cancels). Forward distance needs
# focal length, so it is the softer estimate. Defaults match the Cityscapes
# capture car; override per camera with the CLI flags.
CAM_HEIGHT_M = 1.22      # camera mounting height above ground (metres)
HORIZON_FRAC = 0.50      # horizon row v0 as a fraction of image height
FOCAL_PX_2048 = 2262.0   # focal length in px at 2048 width (distance only)

# Agent footprints: (width_metres, lateral_safety_margin_metres).
AGENT_PROFILES = {
    "car": (1.80, 0.25),   # passenger car (current ego platform)
    "b2":  (0.45, 0.12),   # Unitree B2 quadruped
    "go2": (0.31, 0.10),   # Unitree Go2 quadruped
    "g1":  (0.45, 0.12),   # Unitree G1 humanoid (shoulder width)
}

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
# Metric estimation (camera ground-plane model)  +  fit / detour decision
# ==========================================================================
def estimate_horizon(seg):
    """Horizon row (as a fraction of height) from where the road vanishes:
    the topmost row still holding a meaningful amount of road. For a flat road
    this is the vanishing point, i.e. the horizon. Clamped to a sane band."""
    road = np.isin(seg, list(ROAD_IDS))
    H, W = seg.shape
    counts = road.sum(axis=1)
    ys = np.where(counts > max(5, int(0.01 * W)))[0]
    frac = (ys.min() / H) if len(ys) else HORIZON_FRAC
    return float(np.clip(frac, 0.35, 0.55))


class Ground:
    """Flat-ground pinhole model for pixel <-> metre conversion."""

    def __init__(self, H, W, cam_h=CAM_HEIGHT_M, horizon_frac=HORIZON_FRAC,
                 focal2048=FOCAL_PX_2048):
        self.H, self.W = H, W
        self.h = cam_h
        self.v0 = horizon_frac * H                 # horizon row
        self.f = focal2048 * (W / 2048.0)          # focal scaled to this width

    def m_per_px(self, v):
        """Lateral metres per pixel at row v (focal-independent)."""
        return self.h / max(v - self.v0, 1.0)

    def width_m(self, px, v):
        return px * self.m_per_px(v)

    def distance_m(self, v):
        """Forward ground distance at row v (depends on focal length)."""
        return self.f * self.h / max(v - self.v0, 1.0)

    def reliable(self, v):
        """Width estimates are trustworthy only well below the horizon."""
        return (v - self.v0) > 0.06 * self.H


def passability(road_mask, box, ground):
    """Free lateral clearance (metres) to the left/right of an obstacle box,
    measured on the road at the obstacle's base row."""
    H, W = road_mask.shape
    x, y, w, h = box
    ox0, ox1 = x, x + w
    v_base = min(y + h - 1, H - 1)
    rows = [r for r in (v_base, v_base - 4, v_base - 8) if ground.v0 + 2 < r < H]
    if not rows:
        return None
    lefts, rights = [], []
    for r in rows:
        row = road_mask[r]
        l, c = 0, min(ox0 - 1, W - 1)
        while c >= 0 and row[c]:
            l += 1; c -= 1
        rr, c = 0, min(ox1, W - 1)
        while c < W and row[c]:
            rr += 1; c += 1
        lefts.append(l); rights.append(rr)
    mpp = ground.m_per_px(v_base)
    return {"left_m": float(np.median(lefts)) * mpp,
            "right_m": float(np.median(rights)) * mpp,
            "v_base": v_base, "dist_m": ground.distance_m(v_base),
            "reliable": ground.reliable(v_base)}


def analyze_fit(seg, obstacles, ground, agent_width, margin):
    """Estimate each obstacle's width (metres) and decide, for the nearest
    in-lane obstacle, whether the agent can DETOUR around it or must STOP.

    Returns a dict (or None when nothing is in the lane). Mutates each obstacle
    with `width_m`, and tags the deciding one with `decider=True`.
    """
    road_mask = np.isin(seg, list(ROAD_IDS))
    for o in obstacles:
        x, y, w, h = o["box"]
        o["width_m"] = ground.width_m(w, min(y + h - 1, ground.H - 1))

    in_lane = [o for o in obstacles if o["in_path"]]
    if not in_lane:
        return None
    target = max(in_lane, key=lambda o: o["near_y"])      # nearest blocker
    target["decider"] = True

    clr = passability(road_mask, target["box"], ground)
    need = agent_width + 2 * margin
    if clr is None:
        # obstacle sits at/above the horizon -> too far to measure; keep going.
        return {"obstacle": target, "need_m": need, "left_m": 0.0, "right_m": 0.0,
                "best_m": 0.0, "side": None, "action": "FAR", "dist_m": None,
                "reliable": False}

    best, side = (clr["left_m"], "left") if clr["left_m"] >= clr["right_m"] \
        else (clr["right_m"], "right")
    action = "DETOUR" if best >= need else "STOP"
    return {"obstacle": target, "need_m": need, "left_m": clr["left_m"],
            "right_m": clr["right_m"], "side": side if action == "DETOUR" else None,
            "best_m": best, "action": action, "dist_m": clr["dist_m"],
            "reliable": clr["reliable"]}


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
def render(image_bgr, mask, geom, obstacles, result, aim_radius=0, fit=None):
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
        tag = o["name"]
        if o.get("width_m") is not None:
            tag += f" {o['width_m']:.1f}m"
        if o["in_path"]:
            tag += " !"
        cv2.putText(out, tag, (x, max(y - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    # 2b) fit / detour verdict drawn on the deciding obstacle.
    if fit is not None:
        x, y, w, h = fit["obstacle"]["box"]
        verdict = (f"{fit['action']}"
                   + (f" {fit['side'].upper()}" if fit.get("side") else "")
                   + f"  gap L{fit['left_m']:.1f} R{fit['right_m']:.1f}m / need {fit['need_m']:.1f}m")
        vcol = {"DETOUR": C_CLEAR, "FAR": C_CAUTION}.get(fit["action"], C_STOP)
        yb = min(y + h + 20, H - 6)
        cv2.putText(out, verdict, (max(x, 4), yb),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, vcol, 2, cv2.LINE_AA)
        if not fit["reliable"]:
            cv2.putText(out, "(far: low confidence)", (max(x, 4), min(yb + 20, H - 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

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
    draw_hud(out, result, geom, fit)
    return out


def draw_hud(out, result, geom=None, fit=None):
    H, W = out.shape[:2]
    n_lines = 4 + (1 if fit is not None else 0)
    panel = out.copy()
    cv2.rectangle(panel, (0, 0), (int(W * 0.40), 26 * n_lines + 8), (0, 0, 0), -1)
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
    if fit is not None:
        vcol = C_CLEAR if fit["action"] == "DETOUR" else C_STOP
        txt = (f"{result.get('agent', 'agent')}: {fit['action']}"
               + (f" {fit['side']}" if fit.get("side") else "")
               + f" (best {fit.get('best_m', 0):.1f} / need {fit['need_m']:.1f}m)")
        cv2.putText(out, txt, (12, 134),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, vcol, 1, cv2.LINE_AA)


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
    ap.add_argument("--agent", choices=sorted(AGENT_PROFILES), default="car",
                    help="ego platform footprint for the fit/detour decision")
    ap.add_argument("--agent-width", type=float, default=None,
                    help="override agent width in metres")
    ap.add_argument("--cam-height", type=float, default=CAM_HEIGHT_M,
                    help="camera height above ground in metres")
    ap.add_argument("--horizon", type=float, default=None,
                    help="horizon row as a fraction of image height "
                         "(default: auto-estimated from where the road vanishes)")
    args = ap.parse_args()
    in_dir = os.path.abspath(args.input_dir)

    base_w, margin = AGENT_PROFILES[args.agent]
    agent_width = args.agent_width if args.agent_width is not None else base_w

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
        result["agent"] = f"{args.agent} {agent_width:.2f}m"

        horizon = args.horizon if args.horizon is not None else estimate_horizon(seg)
        ground = Ground(*seg.shape, cam_h=args.cam_height, horizon_frac=horizon)
        fit = analyze_fit(seg, obstacles, ground, agent_width, margin)
        if fit is not None and fit["action"] == "STOP":   # can't pass -> escalate
            result["status"] = f"STOP - cannot pass ({args.agent})"
            result["color"] = C_STOP

        out = render(bgr, mask, geom, obstacles, result,
                     aim_radius=args.aim_radius, fit=fit)
        cv2.imwrite(os.path.join(in_dir, f"{name}_drive.png"), out)
        panel = np.hstack([bgr, out])
        cv2.imwrite(os.path.join(in_dir, f"{name}_drive_panel.png"), panel)

        n_path = sum(o["in_path"] for o in obstacles)
        aim = f"({int(geom['aim'][0])},{int(geom['aim'][1])})" if geom else "-"
        fit_txt = ""
        if fit is not None:
            fit_txt = (f" | FIT {fit['action']}"
                       + (f" {fit['side']}" if fit.get("side") else "")
                       + f" (L{fit['left_m']:.1f}/R{fit['right_m']:.1f} need {fit['need_m']:.1f}m)")
        print(f"  {os.path.basename(path_)}: {result['status']} "
              f"| heading {result['angle']:+.1f} deg | aim {aim} "
              f"| obstacles {len(obstacles)} ({n_path} in path){fit_txt}")
    print("Done.")


if __name__ == "__main__":
    main()
