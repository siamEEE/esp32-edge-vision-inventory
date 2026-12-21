# ESP32-S3 Edge Inventory V3 (USB)
Independent camera-specific scene classifier. Leave working server YOLO alone. No AWS, Wi-Fi or OLED changes. Uses existing VGA USB firmware with LOCAL_BEGIN/LOCAL_JPEG/LOCAL_END framing, COM3 at 115200. If the firmware does not stream that protocol, stop and inspect before replacing anything.

## Physical setup
Open Circuit_Capture_Guide.png. Both circuits are UNPOWERED. Use a white sheet, a temporary camera stand, good light, near-overhead orientation. Fit the entire assembly inside the green ROI. With loose components, move closer until the part occupies 40–70% of the square, but avoid blur. For a long breadboard frame the same populated 30-column segment throughout. Do not hide important connections outside the crop.
- Empty scene: no board or components.
- Empty breadboard: no wires or parts.
- LED reference: A3-A8 red, B8-B14 330 ohm resistor, C14-C16 LED (+ at C14), D16-D25 black.
- RC reference: J26-J22 red, I22-I15 1k resistor, H15-H13 capacitor (+ H15), G13-G4 black. If leads fit one hole pitch use H15/H14 and G14/G4 consistently.
- Restore full assembly before removing a different part. Missing ground means missing visible return wire, not an electrical connectivity test.
- Loose parts: one component at a time. Move gently or vary specimens. Keep defining details visible.

## Capture (regular PowerShell)
Close YOLO viewer (Ctrl+C) and IDF monitor (Ctrl+]). Only one process can use COM3.
    Expand-Archive -LiteralPath "$HOME\Downloads\EdgeInventory_V3.zip" -DestinationPath "D:\Dev\electronics_tinyml"
    cd D:\Dev\electronics_tinyml\EdgeInventory_V3
    $py = "D:\Dev\electronics_yolo\.venv\Scripts\python.exe"
    & $py -c "import serial,numpy,PIL; print('Capture environment OK')"
    & $py .\collect_usb.py --port COM3 --data .\dataset_v3

Open http://127.0.0.1:8768 if it did not open. Right pane shows actual CNN input geometry. Old model scores are ignored. Choose class, split, session ID. Save current image or Capture 3 fresh frames. Change position slightly within burst without changing label. Raw JPEGs are saved; no overlays. Avoid blur and occluded parts.

## Dataset schedule
Minimum 8 train + 3 validation + 3 test per class. Recommended 12+5+5. Capture all training classes first (train_a, train_b), then rebuild/reposition for val_a and repeat freshly for test_a. Never split a burst across partitions. Test is not for model tuning; if tuning based on test, take a new final test session.
16 core classes = 224 minimum, 352 recommended. all = 23 classes, 322 minimum. led-components = 13, led-only = 7, components = 8. Use --classes ID1,ID2,... for custom classes, with exact IDs from classes.json. Extra images are unused in default profile. Paths dataset_v3/train|val|test/CLASS/SESSION/*.jpg. For mislabeled images stop collector, remove wrong file, restart to refresh counts.

## Audit and train (regular PowerShell)
Stop viewer with Ctrl+C. Existing TinyML venv; no reinstall:
    cd D:\Dev\electronics_tinyml\EdgeInventory_V3
    $tfpy = "D:\Dev\electronics_tinyml\.venv\Scripts\python.exe"
    & $tfpy -c "import tensorflow as tf; print(tf.__version__)"
    & $tfpy .\train_v3.py --data .\dataset_v3 --profile demo --audit
    & $tfpy .\train_v3.py --data .\dataset_v3 --profile demo --epochs 65 --out .\artifacts_v3

Audit must pass before training. Change both profile arguments to all if all 23 classes collected. The training pipeline crops VGA center 480x480, reduces each 5x5 RGB block to grayscale using mean, normalizes /255. Train-only augmentation applies small rotation, translation, zoom, brightness, contrast. FP32 CNN -> representative training calibration -> full INT8 -> desktop TFLite evaluation. Review model_info.json, test_predictions.csv and confusion_matrix.csv. Check validation recall to decide scope; held-out test performance is evidence within the capture setup, not general fault recognition.

## Flash (ESP-IDF PowerShell)
Stop all viewers. Install script checks USB framing and artifact shapes, backs up main, replaces ONLY classifier and generated model/label/golden headers. No changes to main.c, pins, PSRAM, dependencies.
    cd D:\Dev\electronics_tinyml\EdgeInventory_V3
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\install_model.ps1
    cd D:\Dev\esp32_idf_tests\electronics_inventory
    ninja -C build -j 1

Only after successful build:
    idf.py -p COM3 flash

Do not flash on build failure. If training to different output pass -Artifacts full path to install script. Then regular PowerShell:
    cd D:\Dev\electronics_tinyml\EdgeInventory_V3
    $py = "D:\Dev\electronics_yolo\.venv\Scripts\python.exe"
    & $py .\collect_usb.py --port COM3 --data .\dataset_v3

Press RESET once while viewer is running if needed for EDGE_MODEL and EDGE_GOLDEN logs. Golden output must match desktop INT8 predicted class and max integer difference <=2, a numerical check only. Right pane displays ESP32 outputs after EDGE_V3 marker. Python only receives/displays predictions. Record live CNN test saves expected/predicted, scores, raw image and timing to live_evaluation/results.csv. Use fresh live_a session.

## Troubleshooting
- COM3 busy: close YOLO/IDF monitor or other serial app; check Device Manager if port changed.
- No frame: check original firmware stream and cable, verify VGA, press RESET once. If only boot logs, check main.c for LOCAL_BEGIN/LOCAL_JPEG/LOCAL_END markers. Do not blindly reflash.
- Invalid image: collector requires complete VGA JPEG; no QVGA.
- EDGE_ERROR: terminal prints actual error. Do not claim inference until resolved.
- Rollback: restore four replaced files from the backup path printed by install_model.ps1, rebuild and flash.
- Low accuracy: inspect validation confusion, improve framing, add independent captures. Train led-components or led-only into a new output directory if RC causes trouble. Do not conceal failures.
