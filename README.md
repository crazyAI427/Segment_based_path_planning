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
