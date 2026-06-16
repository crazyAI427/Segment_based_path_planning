# SegFormer-B4 — Cityscapes Semantic Segmentation

Semantic segmentation of street scenes using NVIDIA's (NVlabs)
[**SegFormer-B4**](https://huggingface.co/nvidia/segformer-b4-finetuned-cityscapes-1024-1024)
checkpoint, fine-tuned on **Cityscapes** (19 classes, 1024×1024).

SegFormer pairs a hierarchical Transformer encoder (MiT-B4) with a lightweight
all-MLP decoder. The Cityscapes variant was chosen over the ADE20K one because
the input images are 2048×1024 dashcam street scenes.

## Layout

```
segf_p/
├── infer.py            # inference script
├── requirements.txt    # python dependencies
├── model/              # downloaded model weights (gitignored)
├── venv/               # virtual environment (gitignored)
├── 1.png, 2.png        # input images
└── *_mask/_overlay/_panel.png   # generated outputs (gitignored)
```

## Setup

```bash
python3 -m venv venv
./venv/bin/python -m pip install -r requirements.txt
# transformers 5.x routes the image processor through torchvision:
./venv/bin/python -m pip install torchvision==0.21.0 \
    --extra-index-url https://download.pytorch.org/whl/cu124
```

Tested with torch 2.6.0+cu124 / torchvision 0.21.0+cu124 / transformers 5.12.1
on an NVIDIA RTX A6000 (CUDA 12.8 driver). Falls back to CPU if no GPU.

## Download the model

The weights are fetched into `./model` (run once):

```python
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="nvidia/segformer-b4-finetuned-cityscapes-1024-1024",
    local_dir="model",
)
```

## Run inference

```bash
./venv/bin/python infer.py
```

`infer.py` discovers every `*.png` / `*.jpg` in the folder (skipping its own
outputs), runs GPU inference, upsamples the logits to the original resolution,
and writes for each image:

| File | Description |
|------|-------------|
| `<name>_mask.png`    | colorized segmentation map (official Cityscapes palette) |
| `<name>_overlay.png` | 50/50 blend of mask over the original image |
| `<name>_panel.png`   | side-by-side `input \| overlay` with a class legend |

## Classes

The 19 Cityscapes classes: road, sidewalk, building, wall, fence, pole,
traffic light, traffic sign, vegetation, terrain, sky, person, rider, car,
truck, bus, train, motorcycle, bicycle.

## Drivable-direction visualization (Tesla/Waymo style)

`drive_direction.py` turns the segmentation into an autonomous-driving style
**steering output**. The result is a per-frame *aim point* (a steering target),
not a drawn path line — the way a real controller consumes it.

```bash
./venv/bin/python drive_direction.py [input_dir] \
    [--video] [--aim-radius PX] [--dots N] [--lookahead FRAC]
```

* `input_dir`     — folder of frames/images (default: this folder)
* `--video`       — treat the inputs as an ordered frame sequence and EMA-smooth
  the aim point across frames (use only for true consecutive frames, not a set
  of unrelated images)
* `--aim-radius`  — aim-point circle radius in px (0 = auto from image width);
  the ego dot and waypoint dots scale from it
* `--dots`        — number of blue waypoint dots between the ego and aim points
* `--lookahead`   — aim-point distance as a fraction of image height; **smaller
  = nearer the car** (and, like real pure pursuit, a shorter look-ahead yields a
  larger/twitchier steering angle)

Outputs per image: `<name>_drive.png` and `<name>_drive_panel.png`.

### Output

* **aim point** (large circle) — the pure-pursuit look-ahead target the car
  steers toward; pulled back to stop before the nearest in-lane obstacle
* **ego point** (small circle) — the car's near reference at the frame bottom
* **arrow** — the steering direction, i.e. the `ego -> aim` vector
* small dots — sparse trajectory waypoints (a hint, not a solid line)
* obstacle boxes — red if inside the path lane, cyan if merely detected
* HUD — status, steer label, heading angle, and the aim-point pixel

### How it works

1. **Free space** = `road` pixels. Obstacles (cars, people, bikes) are already
   *non-road* in the segmentation, so they carve themselves out of the surface.
2. **Drivable corridor** — the road connected-component anchored at the ego
   vehicle (bottom-center strip), so disconnected road behind parked cars or
   buildings is ignored.
3. **Centerline** — per-row median of the corridor, smoothed with a degree-2
   polynomial fit (robust to jitter, follows curves).
4. **Aim point (pure pursuit)** — a single look-ahead point `LOOKAHEAD_FRAC` of
   the image height ahead on the centerline, clamped to the clear distance and
   to the nearest in-lane obstacle. The `ego -> aim` vector gives the heading
   (STRAIGHT / SLIGHT|HARD LEFT|RIGHT + angle).
5. **Obstacles** — vehicle/person blobs are boxed. A blob is flagged *in-path*
   (red) only if its footprint falls inside the predicted **path lane** (ribbon
   half-width + margin), otherwise it is shown cyan (detected, off-path).
6. **Decision** — an in-lane obstacle gates the result to CAUTION or STOP by
   proximity, and the aim point is pulled back before the nearest blocker.
7. **Temporal smoothing** (`--video`) — EMA on the aim point across frames so the
   steering target is stable in a video stream rather than flickering per frame.

### Conditions handled

* no road ahead of the ego → `NO DRIVABLE PATH`
* the ego hood at the bottom of the frame (skipped automatically)
* road split by parked cars / islands (component anchored at the ego)
* curving roads (polynomial centerline)
* narrow corridors and small horizon gaps (gap tolerance while tracing)
* obstacle directly in the lane → aim point stops short, status escalates
* frame-to-frame jitter in a video stream (`--video` EMA smoothing)

### Tuning knobs (top of `drive_direction.py`)

* `ROAD_IDS` / `OBSTACLE_IDS` — which classes count as drivable vs. obstacle
* `LOOKAHEAD_FRAC` — how far ahead the aim point sits
* `EMA_ALPHA` — temporal smoothing weight for `--video`
* proximity fractions in `classify()` — CAUTION / STOP thresholds
