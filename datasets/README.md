# Datasets

Two complete datasets are stored as ordinary files (no LFS or extra download needed).

| Dataset | Task | Train | Validation | Test | Total |
|---|---|---:|---:|---:|---:|
| [ElectroCom61](electrocom61/ATTRIBUTION.md) | Detection, 61 labels, YOLO box annotations | 1,478 | 438 | 205 | 2,121 |
| [Camera-native TinyML](tinyml/README.md) | Scene classification, 14 labels, folder annotations | 293 | 82 | 101 | 476 |

The detection data comes from the public ElectroCom61 Roboflow export; retain the original attribution. The custom TinyML images were collected with the ESP32-S3 camera and labeled via the capture dashboard. The 101 test frames include 18 early test_a frames and 83 later test_b frames. Default final training scripts evaluate only test_b. These splits are preserved as captured. Augmentation is done at training time and is not a separate collection of new independent images.

See [setup](../docs/SETUP.md) for usage, [class descriptions](../tinyml/classes.json) for label semantics, and [license boundaries](../NOTICE.md). Run `python tools/check_repo.py` after installing the dashboard dependencies plus PyYAML.
