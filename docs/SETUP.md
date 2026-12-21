# Setup and reproduction guide

Run all relative paths from the repository root unless a step explicitly changes directory. Use PowerShell 7 on Windows. Linux/macOS equivalents are provided where needed. GPU training requires an NVIDIA GPU and compatible driver; the MCU is not needed for stored-image YOLO or TinyML training. The historical trained binaries are unavailable in this reconstruction, so train or restore trusted artifacts first.

## 1. Get the repository and Python environments

```powershell
git clone https://github.com/siamEEE/esp32-edge-vision-inventory.git
cd esp32-edge-vision-inventory
$repo = (Get-Location).Path
py -3.12 -m venv .venv-ui
& .\.venv-ui\Scripts\python.exe -m pip install --upgrade pip
& .\.venv-ui\Scripts\python.exe -m pip install -r requirements-dashboard.txt
& .\.venv-ui\Scripts\python.exe -m serial.tools.list_ports -v
```

A data-capable USB cable and the correct COM port are required. Record the port displayed after plugging the board in. The original port was COM3, but **use your port**. On Linux, `python3 -m venv .venv-ui`, `.venv-ui/bin/python -m pip install -r requirements-dashboard.txt`, and `python -m serial.tools.list_ports -v`; the port is typically `/dev/ttyACM0` or `/dev/ttyUSB0`. Add your user to the appropriate serial-device group per your distribution if needed.

## 2. Hardware and ESP-IDF

Required: ESP32-S3 with external PSRAM, OV2640 camera and USB data connection. Original board: N16R8 (16 MB flash, 8 MB octal PSRAM). Confirm **exact board pinout** rather than assuming ESP32-S3 modules share the same camera layout. Only use unpowered components / assemblies for inspection.

| OV2640 signal | GPIO in original board |
|---|---:|
| XCLK | 15 |
| SCCB SDA / SCL | 4 / 5 |
| D0, D1, D2, D3 | 11, 9, 8, 10 |
| D4, D5, D6, D7 | 12, 18, 17, 16 |
| VSYNC / HREF / PCLK | 6 / 7 / 13 |
| PWDN / RESET | -1 / -1 (not connected in original module) |

Edit `firmware/main/main.c` camera configuration for another board. Verify power requirements with the board/camera documentation. The camera driver expects a VGA JPEG (640×480) using PSRAM and the original vertical flip. Do not change frame dimensions without also changing the TinyML input preprocessing.

Install [ESP-IDF v5.5.x](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32s3/get-started/index.html) and open its activated ESP-IDF PowerShell (on Linux source the IDF `export.sh`). Original firmware used v5.5.6. In the activated IDF shell, set `$repo` to the absolute path of your cloned repository before running the commands below. Dependency registry reconstruction pins `esp32-camera` 2.0.16 and `esp-tflite-micro` 1.4.4; the original TFLM lockfile is not available. These pins are a supported starting configuration, not a recovered exact lockfile.

```powershell
cd $repo\firmware
idf.py set-target esp32s3
idf.py menuconfig
```

Confirm PSRAM enabled, octal mode at 80 MHz for N16R8, 16 MB flash, CPU 240 MHz. Use the correct console mapping for your physical USB connector: UART0 at 115200 if connected through a UART bridge, or select USB Serial/JTAG under Component config → ESP System Settings → Channel for console output if connected to native GPIO19/20 USB. See [Espressif USB Serial/JTAG console guidance](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/usb-serial-jtag-console.html). Save menuconfig and exit.

The `firmware/` project uses an explicit build mode: `camera` (no CNN), `gray` (1-channel) or `color` (3 color-derived features). Use a separate build folder for each mode so switching doesn't reuse an incompatible source list. The model headers are generated outside the firmware folder by training scripts and passed as an absolute path.

## 3. YOLO on a laptop GPU

Open a normal PowerShell in the repository root. Install the CUDA-enabled PyTorch wheel appropriate for the NVIDIA driver from [PyTorch's official installation selector](https://pytorch.org/get-started/locally/). The example below targets the original CU128 environment; select another supported index as appropriate. Avoid installing CPU-only torch for the live GPU dashboard.

```powershell
py -3.12 -m venv .venv-yolo
$yolo = Join-Path (Get-Location) '.venv-yolo\Scripts\python.exe'
& $yolo -m pip install --upgrade pip
& $yolo -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $yolo -m pip install -r requirements-yolo.txt
& $yolo -c "import torch, ultralytics; print(torch.__version__, ultralytics.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Install GPU torch')"
& $yolo yolo/usb_dashboard.py --self-test
```

### Train detector from the included 61-class data

`yolo/train.py` builds a machine-local dataset YAML from the archived Roboflow class map. No editing Windows-specific paths is required. The original extended run starts from previous `best.pt`; its baseline training configuration and checkpoint are not available. The following is a fresh two-stage reproduction recipe, not an assertion of exact baseline equivalence:

```powershell
& $yolo yolo/train.py --prepare-only
# Stage 1: initialize from the official YOLO11n weights (downloaded by Ultralytics)
& $yolo yolo/train.py --model yolo11n.pt --name baseline --epochs 50 --imgsz 640 --batch 4 --device 0 --workers 0 --patience 15
# Stage 2: match the recovered extended-run configuration
& $yolo yolo/train.py --model artifacts/yolo/baseline/weights/best.pt --name extended --epochs 50 --imgsz 640 --batch 4 --device 0 --workers 0 --patience 15
# Validate the new checkpoint. Use --split test for a held-out test pass.
& $yolo yolo/train.py --model artifacts/yolo/extended/weights/best.pt --val-only --split val --name val_extended
& $yolo yolo/train.py --model artifacts/yolo/extended/weights/best.pt --val-only --split test --name test_extended
```

If you already have the trusted lab `best.pt`, put it at `artifacts/yolo/extended/weights/best.pt` and skip training. Never load an untrusted pickle-based checkpoint. If GPU memory is insufficient, reduce `--batch 4` to 2 or 1 (results may change). `--device cpu` can be used by the trainer, but the live dashboard requires CUDA. Training folders are intentionally not committed, so every new run should use a unique `--name`.

### Inference without an ESP32

```powershell
& $yolo yolo/usb_dashboard.py --no-usb --model artifacts/yolo/extended/weights/best.pt --device 0 --imgsz 640 --conf 0.25 --out outputs/yolo
```

Open http://127.0.0.1:8767/ and choose **Inspect saved JPEG**. The 20 project photographs in `yolo/aws_handoff/test_images/` serve as preliminary inputs. The 0.25 threshold is the minimum accepted detection confidence, not a reported accuracy. Ctrl+C stops the process.

## 4. Live YOLO from the ESP32

First run this in the **ESP-IDF PowerShell**, from `firmware/` after Step 2. The camera-only mode is newly packaged; the original demonstrated firmware instead also ran a CNN before sending JPEG frames.

```powershell
$port = 'COM3'  # replace with your actual port
idf.py -B build-camera -DEDGE_MODE=camera build
idf.py -B build-camera -p $port flash monitor
```

Expected output: `LOCAL_READY`, repeated `LOCAL_BEGIN`, `LOCAL_JPEG` and `LOCAL_END` lines. Ctrl+] closes the IDF monitor. Do not keep it open while using the dashboard.

From the repository root in a normal PowerShell:

```powershell
$yolo = Join-Path (Get-Location) '.venv-yolo\Scripts\python.exe'
& $yolo yolo/usb_dashboard.py --port COM3 --baud 115200 --model artifacts/yolo/extended/weights/best.pt --device 0 --imgsz 640 --conf 0.25 --out outputs/yolo
```

Open http://127.0.0.1:8767/; place one or more components in clear view, inspect live detections and record results. It saves raw and annotated images, JSON/CSV and session metadata under `outputs/yolo/`.

If the actual CNN firmware is already flashed, the same dashboard accepts its JPEG protocol. No further flash is needed for switching from CNN to YOLO; the existing CNN still runs, so it is not a pure camera-only performance baseline.

## 5. Train and export TinyML

A separate CPU TensorFlow environment avoids conflicts with PyTorch/CUDA. The requirements use a reproducible TensorFlow 2.19.1 starting pin supporting Python 3.12, not the exact unrecorded historical patch release. Train from the repository root:

```powershell
py -3.12 -m venv .venv-tinyml
$tf = Join-Path (Get-Location) '.venv-tinyml\Scripts\python.exe'
& $tf -m pip install --upgrade pip
& $tf -m pip install -r requirements-tinyml.txt
# Check full 14-class dataset without fitting
& $tf tinyml/train_v3_pool2.py --data datasets/tinyml --profile demo --test-session test_b --min-train 20 --min-val 5 --min-test 5 --audit
# Gray full14
& $tf tinyml/train_v3_pool2.py --data datasets/tinyml --profile demo --test-session test_b --min-train 20 --min-val 5 --min-test 5 --epochs 250 --out artifacts/gray14
# Same 10-class order for gray and color models
$classes = 'LED_OK,LED_MISSING_LED,RC_OK,EMPTY_BREADBOARD,NO_BREADBOARD,IC_CHIP,LED,POTENTIOMETER,SEVEN_SEGMENT_DISPLAY,PROTOTYPE_BOARD'
& $tf tinyml/train_v3_pool2.py --data datasets/tinyml --classes $classes --test-session test_b --min-train 20 --min-val 5 --min-test 5 --epochs 250 --out artifacts/gray10
& $tf tinyml/train_color.py --data datasets/tinyml --classes $classes --test-session test_b --epochs 160 --out artifacts/color10
```

These are maximum epochs; early stopping restores the best validation-loss checkpoint. The full datasets are present. A new run does not overwrite an existing nonempty output folder; use a new path for repeated experiments. You can select custom subsets of `tinyml/classes.json` using `--classes`. For new research, collect an independent test set rather than reusing `test_b` for model selection.

Each successful trainer run exports FP32 Keras, full INT8 `.tflite`, `model_info.json`, labels, C byte array and `golden_test.h` plus predictions and training history. Check artifact consistency using:

```powershell
& $tf tools/verify_artifact.py artifacts/gray14 gray
& $tf tools/verify_artifact.py artifacts/gray10 gray
& $tf tools/verify_artifact.py artifacts/color10 color
```

The golden test validates execution on one fixed tensor against the reference TFLite output, not correctness of camera input or ground truth. The firmware allows a maximum difference of two quantized units and requires a matching argmax.

## 6. Flash and run TinyML

Close all programs connected to the serial port. Open the activated ESP-IDF PowerShell. From the repository root:

```powershell
$artifact = (Resolve-Path artifacts/gray14).Path
cd firmware
$port = 'COM3'
idf.py -B build-gray -DEDGE_MODE=gray "-DEDGE_ARTIFACT_DIR=$artifact" build
idf.py -B build-gray -p $port flash monitor
```

Check for `EDGE_MODEL`, `EDGE_GOLDEN ... PASS`, and classification lines. A model shape, schema or allocation error must be corrected before use. Exit monitor with Ctrl+]. From a standard PowerShell at repository root:

```powershell
$ui = Join-Path (Get-Location) '.venv-ui\Scripts\python.exe'
& $ui tinyml/esp32_cnn_unified.py --port COM3 --artifacts artifacts/gray14 --output outputs/tinyml
```

Open http://127.0.0.1:8768/. The dashboard displays **actual ESP32 classification scores** and the grayscale crop (PC-calculated preview). It does not run the CNN on the laptop. Stop Ctrl+C. To deploy color10, from repository root in the ESP-IDF shell:

```powershell
$artifact = (Resolve-Path artifacts/color10).Path
cd firmware
idf.py -B build-color -DEDGE_MODE=color "-DEDGE_ARTIFACT_DIR=$artifact" build
idf.py -B build-color -p COM3 flash monitor
```

After closing monitor, use `--artifacts artifacts/color10` when starting the same dashboard. Use the actual COM port. For gray10, substitute `artifacts/gray10` in both steps; reconfigure/build the gray firmware if changing artifacts. The dashboard metadata and flashed model must match. Switch back to YOLO simply by stopping CNN viewer and starting the YOLO viewer, or flash the camera-only build for pure camera mode.

## 7. Collect your own data

Use camera-only or CNN-capable firmware. Stop any other serial monitor/viewer. Do not write into the supplied dataset if preserving original results.

```powershell
$ui = Join-Path (Get-Location) '.venv-ui\Scripts\python.exe'
& $ui tinyml/collect_usb.py --port COM3 --data outputs/new_capture --http-port 8768
```

Open http://127.0.0.1:8768/. Choose class, split and session before saving an explicitly inspected frame. Use at least three independently prepared sessions with different camera placements, lighting and specimens where feasible. Keep every session in only one split. For reference circuits, change one visible component/jumper at a time, with **no live power**. See `archive/EdgeInventory_14/Camera_Capture_Guide.png` and `Circuit_Capture_Guide.png`.

## 8. Optional local or AWS API

The preserved handoff supports a single-image FastAPI endpoint; the original notebook/API filters returned results to five demo classes while the checkpoint supports 61. Remote AWS execution was not independently verified. From the repository root:

```powershell
$yolo = Join-Path (Get-Location) '.venv-yolo\Scripts\python.exe'
& $yolo -m pip install -r yolo/aws_handoff/requirements.txt
$env:YOLO_MODEL = (Resolve-Path artifacts/yolo/extended/weights/best.pt).Path
$env:YOLO_DEVICE = '0' # or 'cpu'
cd yolo/aws_handoff
& $yolo -m uvicorn api:app --host 127.0.0.1 --port 8000 --workers 1
```

In another shell: `curl.exe http://127.0.0.1:8000/health` and `curl.exe -F "file=@test_images/Arduino-Uno/01.jpg" http://127.0.0.1:8000/predict` (from `yolo/aws_handoff`). For EC2, consult `README.txt` and `AWS_YOLO_Inference.ipynb`. Original handoff binds 0.0.0.0 for a controlled environment; don't expose an unauthenticated server on the public Internet. Use proper authentication, transport security, limits and firewall configuration. See upstream licensing obligations in `NOTICE.md`.

## 9. Troubleshooting

| Symptom | Action |
|---|---|
| `idf.py` unknown | Open ESP-IDF terminal / source export.sh. Do not concatenate commands. |
| Device not detected | Verify data cable; inspect `python -m serial.tools.list_ports -v`; use the correct USB connector. |
| Serial port busy | Close all dashboards and monitor (`Ctrl+]`), then reconnect. |
| `LOCAL_READY` missing | Check console output selection (UART bridge or native USB); reset board and check driver log. |
| Camera init error | Confirm board-specific pins, connector, supply, PSRAM and XCLK. |
| `EDGE_ERROR` | Verify header/flatbuffer, labels, interpreter operator family, arena memory, input shape; inspect serial logs. |
| Dashboard metadata mismatch | Flash the exact artifact and point `--artifacts` to its directory. |
| CUDA unavailable | Install CUDA-enabled torch matching driver and confirm `torch.cuda.is_available()`. |
| YOLO model not found | Train or provide trusted 61-class `best.pt`. Built-in COCO YOLO classes are not ElectroCom61. |
| Poor recognition | Stable focus, similar view distance, center object, independent data. Confidence is not accuracy. |
| Slow frame refresh | VGA JPEG decode, ASCII hex transport and intentional 800 ms loop delay are additional costs. |

Always validate numerical golden output, camera frames, and actual target hardware before claiming deployment performance. The recovered scripts were tested historically on the original board; fresh build and training are not verified by a working ESP32 in this repository preparation environment.
