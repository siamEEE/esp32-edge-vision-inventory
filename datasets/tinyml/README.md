# Camera-native TinyML dataset

Original captured VGA JPEGs (640×480), manually labeled through the USB capture dashboard. 14 categories: 5 reference assembly states, 7 component types and 2 empty/background states. Class descriptions in [`tinyml/classes.json`](../../tinyml/classes.json).

| Partition | Session A | Session B | Total |
|---|---:|---:|---:|
| train | 48 | 245 | 293 |
| val | 18 | 64 | 82 |
| test | 18 | 83 | 101 |
| **Total** | 84 | 392 | 476 |

Structure: `{train,val,test}/CLASS/session/*.jpg`. `counts.csv` gives counts for every class and session. Test session `test_b` was reused during architecture selection; it is exploratory, not a new blind test. `test_a` was early pilot data. Images captured under distinct named sessions can share the physical specimen/background. There are no bounding-box annotations for this dataset, and the circuit labels refer to visible reference assembly states, not electrical measurements. Do not treat `NO_BREADBOARD` as an arbitrary out-of-distribution detector.

Use the collected split as provided for reproducing lab results. For research, collect independent new specimens, conditions, and sessions. License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), attribute the ESP32 Edge Vision Inventory project contributors.
