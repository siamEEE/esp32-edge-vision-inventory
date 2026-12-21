ELECTRONICS INVENTORY — AWS HANDOFF
==================================
Add the extended training checkpoint as best.pt (not the five-epoch baseline).
20 untouched uploaded VGA JPEGs are included under test_images/<class-name>/.
Five demo classes: 3 9-Volt-Battery, 6 Arduino-Uno, 9 Breadboard,
35 LCD-Display, 49 Relay-Module.
The model still contains 61 classes; inference filters the returned categories.
The checkpoint is not included; copy the extended best.pt into this directory. The 20 included photos are four views per class, with blur, green LED reflections and some partial framing. They are preliminary integration tests, not independent specimen-level accuracy data.

On Linux EC2 (Python 3.11/3.12, CPU instance):
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  python -m pip install -r requirements.txt
  python -m pip install jupyterlab
If OpenCV import reports libGL/libglib missing on Ubuntu, install the
missing system libraries (typically libgl1 and libglib2.0-0 or its OS equivalent).
Use the notebook with the same environment. If the exact Ultralytics pin
cannot be installed, check package availability and report the discrepancy;
do not silently substitute a different checkpoint.
No GPU required for this low-volume still-image API.
Start service:
  python -m uvicorn api:app --host 0.0.0.0 --port 8000 --workers 1
Local smoke test:
  curl http://127.0.0.1:8000/health
  curl -F "file=@test_images/Arduino-Uno/01.jpg" http://127.0.0.1:8000/predict

Integration contract:
  POST /predict, multipart/form-data field "file" (JPEG or PNG, <= 5 MiB)
  Returns JSON width, height, confidence_threshold, counts (including zeros),
  detections [{class_id,label,confidence,xyxy}], timing_ms.
  xyxy is [left,top,right,bottom] in original image pixels.
  Empty detections are valid and counts are all zero.
  /health loads and checks model mapping. Keep one worker initially.
  For a public deployment, require auth/TLS and request limits at a reverse
  proxy; restrict inbound access. Do not expose Jupyter publicly.
  Send device developer endpoint URL, example response, tested model version,
  and any integration/auth requirements.

Local evaluation:
  Notebook writes results/predictions.json, summary.csv, annotated images.
  Single-image scene checks are not bounding-box mAP. Review false positives,
  missed objects and mixed images manually. Keep source photos unchanged.
  Use only the trusted project checkpoint; do not accept user-uploaded weights.
