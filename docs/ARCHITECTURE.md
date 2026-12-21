# Architecture and model contracts

[Back to README](../README.md) | [Setup](SETUP.md) | [Results](RESULTS.md)

## Device and host responsibilities

The OV2640 supplies VGA JPEG frames through the camera driver to a PSRAM buffer. The ESP32-S3 performs native camera handling and, in gray/color firmware modes, real embedded CNN inference. FreeRTOS schedules a camera task (priority 5, requested stack 12,288 bytes). The recovered implementation discards a stale frame before taking a new one, checks the VGA dimensions and JPEG marker, and returns the frame buffer after use. It has one frame buffer, a 15 MHz XCLK, JPEG quality 12 and nominal 800 ms delay between loop iterations. The laptop receives the serial stream. Its embedded dashboard displays the MCU output and an approximate input preview. Its YOLO dashboard instead runs object detection on the received JPEG locally on the GPU.

```mermaid
flowchart LR
    A[Camera JPEG] --> B[PSRAM]
    B --> C[Decode RGB888]
    C --> D[Crop and 5x5 average]
    D --> E[Quantized input]
    E --> F[TFLite Micro]
    F --> G[Scores and decision]
    B --> H[Serial frame]
    G --> H
    H --> I[Embedded dashboard]
    H --> J[YOLO GPU]
    J --> K[Detection dashboard]
```

The optional camera-only scaffold skips C–G. The firmware sends ASCII hex JPEG lines, sequence and length markers, and the model timings/scores if present. The receiver checks length, sequence and JPEG framing before publication. In a traditional UART configuration ASCII hex doubles the payload and contributes transport latency. Native USB Serial/JTAG need not obey the nominal UART line speed.

## CNN input preprocessing

- Decode VGA JPEG into RGB888 (921,600-byte buffer). Take center 480 × 480 square, then average non-overlapping 5 × 5 pixel blocks to 96 × 96.
- The grayscale input uses the recovered integer intensity mapping in `tinyml/common.py` and `firmware/main/edge_classifier_gray.cc`.
- Color-feature processing uses intensity, doubled chroma magnitude clipped to 255, and green contrast. Exact transforms and integer rounding are in `tinyml/color_features.py` and `firmware/main/edge_classifier_color.cc`. This is a three-channel feature representation, not unmodified RGB.
- Normalize to [0,1] in the host reference and apply the input tensor quantization. The historical input scale was 1/255 with zero point −128, making the unsigned pixel/feature byte minus 128 the corresponding INT8 value. Output softmax scale 1/256, zero point −128. Read actual generated tensor metadata instead of assuming these constants for arbitrary models.

## Layer configuration

| Layer | Gray14 / gray10 | Color10 |
|---|---|---|
| Input | 96×96×1 | 96×96×3 |
| Conv2D, 3×3, stride 2, same, ReLU | 48×48×8 | 48×48×12 |
| Conv2D, 3×3, stride 2, same, ReLU | 24×24×16 | 24×24×24 |
| Conv2D, 3×3, stride 2, same, ReLU | 12×12×24 | 12×12×32 |
| Average pooling, 2×2 | 6×6×24 | 6×6×32 |
| Flatten | 864 | 1,152 |
| Dense, ReLU | 32 | 32 |
| Dropout (training only) | None | 0.15 |
| Dense + softmax | 14 / 10 | 10 |
| Total trainable parameters | 32,870 / 32,738 | 47,122 |

Historical pilot6 used a smaller spatial representation and 11,870 parameters. See [saved model metadata](results/model_info/). These parameter counts include biases. Example: gray first convolution has 3×3×1×8 + 8 = 80 parameters. Full network summary and actual exported flatbuffer size are produced by the trainers.

Training uses manually assigned train/val/test sessions, augmentation exclusively in the training pipeline, Adam, sparse categorical cross-entropy and early stopping on validation loss. Gray augmentation is intentionally modest to preserve visual assembly meaning. Color has rotation, translation, zoom and photometric perturbations. The conversion calibrates using training samples and requests built-in full INT8 operators and INT8 input/output. The validation and test samples must not be used for quantization calibration.

## Firmware model execution

The generated aligned C header stores the flatbuffer. TFLite Micro verifies schema, registers Conv2D, AveragePool2D, Reshape, FullyConnected and Softmax, allocates tensors and checks input/output dimensions and labels. The original gray arena reserve is 98,304 bytes and the color reserve is 163,840 bytes, with allocation strategy in the classifiers. These are reserved capacities rather than measured peak use. A golden input and expected output check numerical agreement against desktop TFLite with matching argmax and at most two integer units error. It does not check camera preprocessing, physical class correctness or generalization.

The acceptance rule is top-1 score at least 60% and top-two margin at least 12 percentage points. Otherwise the UI reports uncertainty. This is an uncalibrated heuristic, not a guarantee of correctness. The visible circuit states are restricted references, not electrical continuity, voltage, polarity or ground measurements.

## YOLO11n detection

The original extended training log shows 181 layers, 2,601,735 trainable-architecture parameters and 6.6 GFLOPs at 640 input, with 499/499 entries transferred from previous lab best.pt. YOLO uses a convolutional backbone with C3k2, SPPF and C2PSA blocks, multi-scale features and an anchor-free detection head with 61 labels. Unlike the embedded classifier, it predicts multiple localized bounding boxes per image and uses score thresholding and non-maximum suppression to form final detections. Inference uses the exact same JPEG the PC receives, not a desktop webcam. 0.25 is the default confidence threshold, not average accuracy.

```mermaid
flowchart LR
    A[JPEG image] --> B[Resize and letterbox]
    B --> C[Backbone features]
    C --> D[Multi-scale feature fusion]
    D --> E[Detection head]
    E --> F[Confidence filter and NMS]
    F --> G[Boxes labels counts]
```

The 61-class detector and 14/10-class embedded classifier have different output contracts and workloads. They are not interchangeable parts of a single neural network. Optional FastAPI/notebook inference is supplied, but there is no proven automatic offload mechanism or remote cloud latency benchmark.
