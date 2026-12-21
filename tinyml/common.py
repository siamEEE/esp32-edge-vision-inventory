"""Shared input contract: VGA JPEG -> center square -> 96x96 grayscale.
Each output byte is floor(sum of 5x5 RGB pixels / 75).
RGB channel order is immaterial. Match firmware exactly except small JPEG-decoder rounding.
"""
from pathlib import Path
import json
import io
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
CLASS_CONFIG = json.loads((HERE/"classes.json").read_text(encoding="utf-8"))
SPLITS = ("train", "val", "test")
SIZE = 96

def classes(profile="demo", explicit=None):
    if explicit:
        all_labels = {r[0] for group in CLASS_CONFIG.values() for r in group}
        labels = [s.strip().upper() for s in explicit.split(",") if s.strip()]
        if len(labels)<2 or len(set(labels))!=len(labels) or not set(labels)<=all_labels:
            raise ValueError("Unknown/duplicate classes, or fewer than two classes")
        return labels
    circuits = [r[0] for r in CLASS_CONFIG["circuits"]]
    components = [r[0] for r in CLASS_CONFIG["components"]]
    if profile in ("demo","all"):
        return circuits+components
    if profile == "fallback":
        keep = {"NO_BREADBOARD","EMPTY_BREADBOARD","IC_CHIP","LED","POTENTIOMETER"}
        return circuits+[k for k in components if k in keep]
    if profile == "led-components":
        return [k for k in circuits if k!="RC_OK"]+components
    if profile == "led-only":
        return [k for k in circuits if k!="RC_OK"]+components[:2]
    if profile == "components":
        return components
    raise ValueError(profile)

def preprocess(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.size != (640,480):
            raise ValueError(f"Expected VGA 640x480; got {im.size}")
        rgb=np.asarray(im.convert("RGB"),dtype=np.uint8)[:,80:560,:]
    return (rgb.reshape(96,5,96,5,3).sum(axis=(1,3,4),dtype=np.uint32)//75).astype(np.uint8)

def png_preview(arr):
    out=io.BytesIO()
    Image.fromarray(arr).resize((384,384),Image.Resampling.NEAREST).save(out,format="PNG")
    return out.getvalue()
