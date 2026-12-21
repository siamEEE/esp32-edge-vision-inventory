# Results and measurement boundaries

[Back to README](../README.md) | [Architecture](ARCHITECTURE.md)

These results are from the completed lab project, not a new experiment run during repository packaging. Original weights were not recovered. The live class demo succeeded using YOLO, as reported by the project team. TinyML was exercised separately in development.

## YOLO extended run

YOLO11n fine-tuning started from an existing project baseline, ran 50 epochs (batch 4, image size 640, patience 15) on an RTX 3050 Laptop GPU, and selected the best checkpoint from epoch 35. Full validation: 438 images, 2,600 labeled instances, precision 0.831, recall 0.883, mAP50 0.902 and mAP50–95 0.587. These are validation results, not independently measured test-set accuracy.

The log reports 0.3 ms preprocessing, 3.5 ms model inference and 0.8 ms postprocessing per image during batched validation. The live single-frame laptop prediction call is a different measurement: 336 calls, median 148.26 ms, 95th percentile 228.83 ms (minimum 70.14, maximum 425.06). See [raw live timings](results/yolo_live_latency_ms.csv) and [summary](results/yolo_live_latency_summary.json). Neither metric includes the full camera-to-dashboard path.

![Multi-object detection](images/multi.jpg)

![Ultrasonic sensor](images/sonar.jpg)

![Bluetooth module](images/bluetooth.jpg)

Detection quality varied with distance, focus and component appearance. The original model supported 61 labels, not 61 verified high-accuracy hardware examples. Representative displayed confidence values are individual predictions and not precision estimates.

## Embedded CNN experiments

| Variant | Parameters | TFLite bytes | FP32 saved-image accuracy | INT8 saved-image accuracy | INT8 macro-F1 |
|---|---:|---:|---:|---:|---:|
| Pilot6 first | 11,870 | 17,488 | 12/18 | 12/18 | 0.610 |
| Pilot6 improved | 11,870 | 17,488 | 15/18 | 15/18 | 0.832 |
| Morning10 small | 12,002 | 17,632 | 32/59 | 34/59 | 0.568 |
| Morning10 pool2 | 32,738 | 38,368 | 45/59 | 46/59 | 0.781 |
| Gray14 final | 32,870 | 38,512 | 44/83 | 47/83 | 0.568 |
| Gray10 final | 32,738 | 38,368 | 45/59 | 44/59 | 0.756 |
| Color10 | 47,122 | 53,296 | 43/59 | 41/59 | 0.689 |

Source: [embedded metrics](results/embedded_metrics.csv) and original [model metadata including confusion matrices](results/model_info/). Pilot runs use the initial test_a split. Later experiments reuse test_b, and therefore are exploratory comparisons rather than independent final evaluation. Same physical components or conditions may occur across splits. The same-vocabulary gray10 run outperformed color10 in this saved-image test. Color features are not proven to improve recognition.

Representative earlier live frame: JPEG decode 293.947 ms, preprocessing 41.810 ms, CNN invocation 15.964 ms, total processing 353.017 ms. The total includes additional processing overhead, and excludes capture, serial transport and UI refresh. The original V2 golden test matched all INT8 outputs exactly for one tensor and averaged 15.247 ms across ten invokes. These are measurements from earlier variants, **not final14/color10 latency benchmarks**.

![Pilot LED reference assembly](images/ledcrop.jpg)

![Pilot potentiometer](images/potcrop.jpg)

### Failure evidence and limitations

![Prototype board misclassified as breadboard](images/error.jpg)

The prototype board was classified as an empty breadboard at high confidence. The circuit reference states were also frequently confused. Confidence alone did not detect all failures. Grayscale removes color cues, but the color-feature run was not a complete remedy. TinyML received only 96×96 cropped features, small parts and thin wiring can be hard to distinguish. More independent capture sessions, stronger optics, matched preprocessing and controlled evaluation are necessary. A reported score is not evidence of actual circuit functionality.

## Functional simulation

![Wokwi recorded-result replay](images/wokwicropped.jpg)

The Wokwi prototype validated an OLED status display, button handling, LEDs and acceptance-policy replay using stored scores. It did not simulate camera images or execute the real CNN. The physical final demo used a PC dashboard, not an OLED.

## Evidence files

- [Architecture figure](figures/arch_col.pdf)
- [CNN figure](figures/cnn_v2.pdf) and [YOLO figure](figures/yolo_v2.pdf)
- [Exploratory grayscale confusion matrix](figures/gray_cm.pdf) and [color confusion matrix](figures/rgb_cm.pdf)
- [Historical accuracy figure](figures/accuracy_v2.pdf) and [latency figure](figures/latency_v2.pdf)

Figures are preserved from the course report. Interpret measurements using the definitions above rather than comparing unlike workloads or treating selected screenshots as aggregate accuracy.
