"""VGA JPEG -> central 480x480 -> 96x96 color-aware input.
Channel 0: mean intensity; 1: amplified chroma; 2: green contrast.
Red/blue swap invariant, for camera decoder compatibility.
"""
import io
import numpy as np
from PIL import Image

def block_sums(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.size != (640,480):
            raise ValueError(f"Expected VGA 640x480; got {im.size}")
        rgb=np.asarray(im.convert("RGB"),dtype=np.uint8)[:,80:560,:]
    return rgb.reshape(96,5,96,5,3).sum(axis=(1,3),dtype=np.int32)

def features_from_sums(sums):
    avg=sums//25
    r,g,b=avg[...,0],avg[...,1],avg[...,2]
    gray=sums.sum(axis=-1)//75
    chroma=np.minimum(255,2*(avg.max(axis=-1)-avg.min(axis=-1)))
    green=np.clip(128+2*g-r-b,0,255)
    return np.stack((gray,chroma,green),axis=-1).astype(np.uint8)

def preprocess_color(raw):
    return features_from_sums(block_sums(raw))

def rgb_preview(raw):
    return (block_sums(raw)//25).astype(np.uint8)
