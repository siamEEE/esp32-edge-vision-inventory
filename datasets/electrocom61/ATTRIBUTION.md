# ElectroCom61 — attribution

**Dataset:** ElectroCom-61, Roboflow export v9 (2024-11-21), DatasetSynthesis.

**Source:** https://universe.roboflow.com/datasetsynthesis/electrocom-61/dataset/9  
**License:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)  
**Dataset record:** https://data.mendeley.com/datasets/6scy6h8sjz/1  
**Publication:** Md. Faiyaz Abdullah Sayeedi, Anas Mohammad Ishfaqul Muktadir Osmani, Taimur Rahman, Jannatul Ferdous Deepti, Raiyan Rahman, and Salekul Islam, “ElectroCom61: A multiclass dataset for detection of electronic components,” *Data in Brief*, vol. 59, 111331, 2025. https://doi.org/10.1016/j.dib.2025.111331

This repository redistributes the supplied v9 export under its original license, with its 61 class names, images, labels and splits unchanged. Only directory structure was shortened, machine-specific `data_local.yaml` and generated cache files were excluded, and reproducible portable YAML generation was added. `README.dataset.txt`, `README.roboflow.txt`, and `data.yaml` preserve upstream metadata. A separate custom TinyML dataset is not part of ElectroCom61.

| Split | Images | Label files |
|---|---:|---:|
| train | 1478 | 1478 |
| valid | 438 | 438 |
| test | 205 | 205 |
| Total | 2121 | 2121 |

The detector learns electronic component appearance, not electrical properties. The source dataset uses a different imaging domain from the OV2640 camera.
