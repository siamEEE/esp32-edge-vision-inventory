FINAL DEMO LAUNCHER — no model training, no changes to YOLO weights
Extract the ZIP into D:\Dev\electronics_tinyml. It creates EdgeInventory_Demo.
Uses existing artifact folders on your PC. Model binaries are not bundled.
Always close the existing dashboard (Ctrl+C) and any IDF monitor (Ctrl+]) first.

1. GPU server demonstration (normal PowerShell; no firmware change):
   cd D:\Dev\electronics_tinyml\EdgeInventory_Demo
   .\demo.ps1 -Action YOLO
   http://127.0.0.1:8767/
   Existing 61-class YOLO11n weights, CUDA device 0, confidence threshold 0.25.
   Laptop is the inference server for the offline USB demonstration, not AWS.

2. Switch physical ESP32 to morning grayscale or color (ESP-IDF PowerShell):
   cd D:\Dev\electronics_tinyml\EdgeInventory_Demo
   .\demo.ps1 -Action List
   .\demo.ps1 -Action Switch -Mode pilot6
   http://127.0.0.1:8768/
   Ctrl+C to stop; for another model:
   .\demo.ps1 -Action Switch -Mode color10
   .\demo.ps1 -Action Switch -Mode morning10
   Only run ONE at a time. Flash + build is required when switching CNN models.
   -Action Flash performs the flash without launching the dashboard.
   -Action CNN opens dashboard only, and selects the last successful flash recorded
   by this script; explicit -Mode color10 is valid if that model is already flashed.
   Successful board flash is recorded in active_cnn.txt; it does not detect manual
   reflashing outside this launcher. Always use the matching profile.
   If execution policy blocks scripts:
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\demo.ps1 -Action YOLO
   Use the same prefix for the other actions.

3. Model choices:
   pilot6          6 classes, old working live pilot (15/18 exploratory test)
   morning10      10 classes, morning Pool2 grayscale (46/59 exploratory test)
   morning10small 10 classes, smaller morning grayscale (34/59 exploratory test)
   gray10         10 classes, final grayscale (44/59 exploratory test)
   color10        10 classes, color-aware CNN (41/59 exploratory test)
   Note: morning10 and gray10 differ in class sets; do not directly compare aggregate
   accuracy as a controlled ablation. Test_b was reused. No live accuracy estimated.
   CNN dashboard relies on metadata to choose labels and actual 96x96 crop display;
   color model uses intensity, amplified chroma and green-contrast features, not raw RGB.
   Only actual classifications received from ESP32 are shown.
   Verify golden PASS if visible on connection; reset board with viewer open if needed.
   Source backup created before every flash. The four changed source files can be
   restored from the printed backup; then build and flash that known version.
   Saved CNN results: Downloads\inspection_results\<artifact_name>\
   Saved YOLO results: D:\Dev\electronics_yolo\demo_results\usb_yolo\

4. Stop old viewer before opening any other viewer. COM3 can be used by one process only.
   For switching back to YOLO after any CNN flash there is NO need to reflash:
   the same USB JPEG protocol supplies images to the laptop YOLO server.
   For best responsiveness, use the known six-class or final model firmware.
   Local CNN inference still executes in firmware while YOLO receives frames.

Validation: Python/JS syntax, synthetic artifact byte/label/golden checks, both
dashboard modes with real JPEG/synthetic device scores, saved-result metadata,
existing YOLO parser self-test. Actual Windows PowerShell, COM3, build and flash
cannot run here; verify on your board. No inference performance claim is simulated.
