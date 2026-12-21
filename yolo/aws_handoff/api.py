"""CPU-ready single-image detector. Use only the trusted project checkpoint."""
import io
import os
from pathlib import Path
from threading import Lock
from collections import Counter
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO
from fastapi import FastAPI, File, UploadFile, HTTPException

ROOT = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("YOLO_MODEL", str(ROOT / "best.pt")))
DEVICE = os.getenv("YOLO_DEVICE", "cpu")
CONF = float(os.getenv("YOLO_CONF", "0.25"))
TARGETS = {3: "9-Volt-Battery", 6: "Arduino-Uno", 9: "Breadboard",
           35: "LCD-Display", 49: "Relay-Module"}
MAX_BYTES = 5 * 1024 * 1024
_model = None
_lock = Lock()

def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {MODEL_PATH}")
        model = YOLO(str(MODEL_PATH))
        names = model.names
        for i, label in TARGETS.items():
            if names.get(i) != label:
                raise RuntimeError(f"Class mapping mismatch: {i}: {names.get(i)!r}, expected {label!r}")
        _model = model
    return _model

def predict_image(raw, annotate=False):
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Image must be nonempty and no larger than 5 MiB")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ("JPEG", "PNG"):
                raise ValueError("Only JPEG and PNG are supported")
            if im.width * im.height > 12_000_000:
                raise ValueError("Image exceeds pixel limit")
            image = im.convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image") from exc
    with _lock:
        r = get_model().predict(image, imgsz=640, conf=CONF,
                                classes=list(TARGETS), device=DEVICE,
                                verbose=False)[0]
        detections = []
        for b in r.boxes:
            idx = int(b.cls.item())
            detections.append({"class_id": idx, "label": TARGETS[idx],
                               "confidence": float(b.conf.item()),
                               "xyxy": [float(x) for x in b.xyxy[0].tolist()]})
        counts = Counter(d["label"] for d in detections)
        report = {"width": image.width, "height": image.height,
                  "confidence_threshold": CONF,
                  "counts": {name: counts[name] for name in TARGETS.values()},
                  "detections": detections,
                  "timing_ms": {k: float(v) for k, v in r.speed.items() if v is not None}}
        overlay = Image.fromarray(r.plot()[:, :, ::-1].copy()) if annotate else None
    return report, overlay

app = FastAPI(title="Electronics inventory YOLO API", version="1.0")

@app.get("/health")
def health():
    try:
        with _lock:
            get_model()
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Model unavailable; check server logs") from exc
    return {"status": "ok", "device": DEVICE, "classes": TARGETS}

@app.post("/predict")
def predict(file: UploadFile = File(...)):
    raw = file.file.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image too large")
    try:
        report, _ = predict_image(raw)
        return report
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
