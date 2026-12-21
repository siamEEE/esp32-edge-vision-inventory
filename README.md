# ESP32 Edge Vision Inventory

### Hybrid TinyML and YOLO for electronic component recognition and visual assembly inspection

![ESP32-S3](https://img.shields.io/badge/ESP32--S3-240%20MHz-E7352C) ![ESP-IDF](https://img.shields.io/badge/ESP--IDF-5.5.x-blue) ![TinyML](https://img.shields.io/badge/TinyML-INT8-269C77) ![YOLO](https://img.shields.io/badge/YOLO11n-61%20classes-735DC1) ![Code license](https://img.shields.io/badge/original%20code-MIT-green)

A low-cost visual inspection prototype that uses one ESP32-S3 camera for two complementary inference paths: **on-device INT8 scene classification** and **GPU-powered multi-object detection** with a laptop as the inference server. Both modes provide a browser dashboard over USB without requiring Wi-Fi. An optional FastAPI server and AWS-oriented notebook are included.

Developed for EEE4103 (Microprocessor & Embedded Systems), American International University-Bangladesh. The live course demonstration in December 2026 succeeded with the YOLO path. The TinyML path was separately flashed and tested during development; its live recognition performance remained variable.

<p align="center"><img src="docs/images/multi.jpg" width="95%" alt="Real live YOLO dashboard identifying relay, motion and humidity modules in one camera frame"></p>
<p align="center"><em>Actual project capture: simultaneous component detections from the ESP32 camera on a laptop GPU.</em></p>

**Quick navigation:** [Set up and run](docs/SETUP.md) · [Architecture and models](docs/ARCHITECTURE.md) · [Measured results](docs/RESULTS.md) · [Datasets](datasets/README.md) · [Wokwi](simulation/Wokwi_Inventory_OLED/README.md) · [Licenses](NOTICE.md)

## Capabilities

- Visual classification on an ESP32-S3 using full-integer TensorFlow Lite Micro models.
- YOLO11n object detection, counts and bounding boxes across a 61-class detector vocabulary.
- Native C/C++ ESP-IDF camera firmware, PSRAM frame buffering and a validated USB JPEG protocol.
- Camera-native collection UI with explicit class, split and session controls.
- Grayscale and color-feature CNN training, post-training INT8 quantization, model exports and golden test vectors.
- Independent camera-only firmware option for a lightweight server demo, plus gray and color firmware options.
- Browser dashboard for actual camera frames, scores, result recording and model timing.
- Complete supplied datasets, preserved exploratory results, and Wokwi replay of decision logic.

## Architecture

```mermaid
flowchart TD
    A[OV2640 VGA JPEG] --> B[ESP32-S3 camera firmware and PSRAM]
    B --> C[JPEG decode and center ROI]
    C --> D[96 x 96 INT8 features]
    D --> E[TFLite Micro CNN]
    E --> F[Class scores and timings]
    F --> G[USB serial frame protocol]
    B --> G
    G --> H[PC browser CNN dashboard]
    G --> I[PC GPU YOLO11n]
    I --> J[Bounding boxes and counts]
    J --> K[PC browser YOLO dashboard]
    I -. optional API workflow .-> L[Remote server / AWS]
```

The original firmware invokes the CNN before transmitting the JPEG in both dashboard modes. The rebuilt repository also offers a **new camera-only build** that omits the CNN for YOLO and collection. This build option is a reproducibility convenience, not a measured historical result. The two models are not a single automatically routing hybrid model and mAP is not directly comparable to classification accuracy.

## Hardware

| Component | Configuration |
|---|---|
| MCU | ESP32-S3-N16R8, dual-core Xtensa LX7, 240 MHz |
| Memory | 16 MB flash / 8 MB octal PSRAM |
| Camera | OV2640, 640 × 480 JPEG, 15 MHz XCLK |
| Host | Windows 11 laptop, NVIDIA GeForce RTX 3050 6 GB (original test platform) |
| Connection | USB data cable, serial 115200 nominal baud; USB-to-UART or native Serial/JTAG as configured |
| Toolchain | Native ESP-IDF v5.5.6, TensorFlow Lite Micro, Python |

The camera GPIO mapping is **board-specific**, not a universal ESP32-S3 camera pinout. See [the wiring table and configuration](docs/SETUP.md#2-hardware-and-esp-idf).

## Get started

> **Model availability:** The original trained `.pt`, `.tflite`, `.keras`, and generated C headers were not recovered from the lab laptop. Both original datasets and the training/export code are included. Train fresh artifacts below, or restore trusted original checkpoints if available. New training results may differ from the historic ones.

```powershell
git clone https://github.com/siamEEE/esp32-edge-vision-inventory.git
cd esp32-edge-vision-inventory
```

The clone includes about 145 MB of image data. For publishing a downloaded repository package, see [publication instructions](docs/PUBLISH.md). Python 3.12 is recommended. Follow the [complete step-by-step setup](docs/SETUP.md) for virtual environments, CUDA-enabled PyTorch, ESP-IDF, training, flashing and the dashboards.

| Goal | Follow |
|---|---|
| Run YOLO on stored images | [GPU setup and training](docs/SETUP.md#3-yolo-on-a-laptop-gpu) |
| Use ESP32 live camera with YOLO | [Camera-only firmware and dashboard](docs/SETUP.md#4-live-yolo-from-the-esp32) |
| Build an on-device CNN | [TinyML training and quantization](docs/SETUP.md#5-train-and-export-tinyml) |
| Flash a trained TinyML model | [TinyML firmware and dashboard](docs/SETUP.md#6-flash-and-run-tinyml) |
| Capture fresh labeled images | [Collection](docs/SETUP.md#7-collect-your-own-data) |
| Run a server inference API | [Optional API](docs/SETUP.md#8-optional-local-or-aws-api) |

## Neural networks

| Property | Gray CNN (14 classes) | Color-feature CNN (10 classes) | YOLO11n |
|---|---:|---:|---:|
| Input | 96 × 96 × 1 | 96 × 96 × 3 | 640 × 640 |
| Convolution widths | 8, 16, 24 | 12, 24, 32 | YOLO11n backbone/neck/head |
| Parameters | 32,870 | 47,122 | 2,601,735 (training summary) |
| TFLite / checkpoint size | 38,512 B | 53,296 B | ≈5.5 MB |
| Output | 14 label scores | 10 label scores | 61 detector labels + boxes |
| Inference target | ESP32-S3 | ESP32-S3 | Laptop GPU |

Color-feature inputs use intensity, amplified chroma and green contrast, **not raw RGB**. Both CNNs use three stride-2 convolutions, spatial pooling, a 32-unit dense layer and softmax, then full INT8 quantization. See [network parameterization and quantization details](docs/ARCHITECTURE.md).

## Results

| Measurement | Result | Scope |
|---|---:|---|
| YOLO mAP50 | **90.2%** | ElectroCom61 validation set (438 images) |
| YOLO mAP50–95 | 58.7% | Same validation set |
| YOLO precision / recall | 83.1% / 88.3% | Same validation set |
| TinyML gray14 INT8 accuracy | 56.6% | 47/83 saved test_b images |
| TinyML gray10 INT8 accuracy | 74.6% | 44/59 reused test_b images |
| TinyML color10 INT8 accuracy | 69.5% | 41/59 reused test_b images |
| Representative on-device CNN invocation | 15.964 ms | Earlier live frame, not final model benchmark |
| Representative full device processing | 353.017 ms | JPEG decode + preprocessing + CNN, excludes capture and transport |

### Live examples

<table>
<tr><td width="50%"><img src="docs/images/sonar.jpg" alt="YOLO sonar sensor result"><br><b>YOLO — sonar sensor</b></td><td width="50%"><img src="docs/images/bluetooth.jpg" alt="YOLO Bluetooth module result"><br><b>YOLO — Bluetooth module</b></td></tr>
<tr><td><img src="docs/images/potcrop.jpg" alt="TinyML potentiometer example"><br><b>Embedded CNN — potentiometer (pilot)</b></td><td><img src="docs/images/ledcrop.jpg" alt="TinyML LED assembly example"><br><b>Embedded CNN — LED assembly (pilot)</b></td></tr>
</table>

These are actual sample outputs, not accuracy estimates. The CNN also made high-confidence errors in live testing. [The results page](docs/RESULTS.md) documents failed cases, exact measurement boundaries, historical model records and limitations. No claim of electrical fault verification, automatic offload, or completed remote AWS benchmarking is made.

## Repository map

```text
firmware/            Native ESP-IDF project: camera, gray and color modes
  main/              Camera protocol + model-specific classifiers
tinyml/             Collection, preprocessing, training and embedded dashboard
yolo/               Portable training and GPU USB dashboard; optional API/notebook
datasets/           Complete camera-native and ElectroCom61 datasets
docs/               Setup, architecture, evidence, images and metric records
simulation/         Wokwi OLED functional replay and host checks
archive/            Earlier lab variants and original handoff scripts
tools/              Artifact and dataset validation helpers
```

## Licensing and citation

Original code: [MIT License](LICENSE). [NOTICE](NOTICE.md) explains the third-party license boundaries. ElectroCom61 and the original camera captures are separately attributed under CC BY 4.0. Ultralytics' AGPL-3.0 or commercial-license terms remain relevant to the combined application and models. Original MIT licensing does not override those terms. See [ElectroCom61 attribution](datasets/electrocom61/ATTRIBUTION.md) and [CITATION.cff](CITATION.cff).

**Contributors:** Juhaer Mahtab, Sk Ahamed Multajham Sakin, Asif Istiaque, Rakib Al Hasan and Nazib Hasan Tasin. Department of Electrical and Electronic Engineering, American International University-Bangladesh.

## Validation status

The historical native device and GPU branches were tested on physical hardware in the lab. This repository organizes the recovered source, adds a portable build scaffold and training entry points. Host-side source syntax, dataset contracts and serial parser tests were checked here. The newly packaged ESP-IDF scaffold and fresh training runs must be verified on the target system; they were not flashed or trained on hardware in this workspace.
