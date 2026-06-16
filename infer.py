#!/usr/bin/env python
"""SegFormer-B4 (Cityscapes) semantic-segmentation inference.

Loads the locally-downloaded nvidia/segformer-b4-finetuned-cityscapes-1024-1024
checkpoint from ./model, runs it on every PNG/JPG in this folder, and writes for
each image:
    <name>_mask.png     - colorized segmentation map
    <name>_overlay.png   - mask blended over the original image
    <name>_panel.png     - side-by-side original | overlay (with legend)
"""
import os
import glob

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")

# 19 Cityscapes "trainId" classes, in label order, with the official palette.
CITYSCAPES = [
    ("road",          (128,  64, 128)),
    ("sidewalk",      (244,  35, 232)),
    ("building",      ( 70,  70,  70)),
    ("wall",          (102, 102, 156)),
    ("fence",         (190, 153, 153)),
    ("pole",          (153, 153, 153)),
    ("traffic light", (250, 170,  30)),
    ("traffic sign",  (220, 220,   0)),
    ("vegetation",    (107, 142,  35)),
    ("terrain",       (152, 251, 152)),
    ("sky",           ( 70, 130, 180)),
    ("person",        (220,  20,  60)),
    ("rider",         (255,   0,   0)),
    ("car",           (  0,   0, 142)),
    ("truck",         (  0,   0,  70)),
    ("bus",           (  0,  60, 100)),
    ("train",         (  0,  80, 100)),
    ("motorcycle",    (  0,   0, 230)),
    ("bicycle",       (119,  11,  32)),
]
PALETTE = np.array([c for _, c in CITYSCAPES], dtype=np.uint8)
NAMES = [n for n, _ in CITYSCAPES]


def colorize(seg: np.ndarray) -> np.ndarray:
    """Map a (H, W) class-id array to an (H, W, 3) RGB image via the palette."""
    return PALETTE[seg]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    processor = SegformerImageProcessor.from_pretrained(MODEL_DIR)
    model = SegformerForSemanticSegmentation.from_pretrained(MODEL_DIR).to(device).eval()

    images = sorted(
        p for ext in ("*.png", "*.jpg", "*.jpeg")
        for p in glob.glob(os.path.join(HERE, ext))
        # skip our own outputs
        if not p.endswith(("_mask.png", "_overlay.png", "_panel.png"))
    )
    if not images:
        print("No input images found.")
        return
    print(f"Found {len(images)} image(s): {[os.path.basename(p) for p in images]}")

    for path in images:
        name = os.path.splitext(os.path.basename(path))[0]
        image = Image.open(path).convert("RGB")
        W, H = image.size

        inputs = processor(images=image, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**inputs).logits  # (1, num_labels, h/4, w/4)

        # Upsample logits to the original image size, then argmax -> class ids.
        logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        seg = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        mask_rgb = colorize(seg)
        Image.fromarray(mask_rgb).save(os.path.join(HERE, f"{name}_mask.png"))

        overlay = (0.5 * np.array(image) + 0.5 * mask_rgb).astype(np.uint8)
        Image.fromarray(overlay).save(os.path.join(HERE, f"{name}_overlay.png"))

        # Panel with a legend of the classes actually present.
        present = sorted(np.unique(seg).tolist())
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        axes[0].imshow(image);   axes[0].set_title("input");   axes[0].axis("off")
        axes[1].imshow(overlay); axes[1].set_title("segmentation overlay"); axes[1].axis("off")
        legend = [Patch(facecolor=np.array(PALETTE[i]) / 255, label=NAMES[i]) for i in present]
        axes[1].legend(handles=legend, loc="center left", bbox_to_anchor=(1.0, 0.5),
                       fontsize=8, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(os.path.join(HERE, f"{name}_panel.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)

        print(f"  {os.path.basename(path)}  ->  {name}_mask.png / _overlay.png / _panel.png "
              f"| classes: {[NAMES[i] for i in present]}")

    print("Done.")


if __name__ == "__main__":
    main()
