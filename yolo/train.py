"""Portable training and validation entry point for the supplied ElectroCom61 export."""
import argparse
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]

def prepare_yaml(dataset: Path, output: Path) -> Path:
    dataset = dataset.resolve()
    source = yaml.safe_load((dataset / "data.yaml").read_text(encoding="utf-8"))
    if len(source["names"]) != 61 or source["nc"] != 61:
        raise ValueError("Expected 61-class ElectroCom61 export")
    for split in ("train", "valid", "test"):
        for subdir in ("images", "labels"):
            if not (dataset / split / subdir).is_dir():
                raise FileNotFoundError(dataset / split / subdir)
    data = {"path": dataset.as_posix(), "train": "train/images", "val": "valid/images", "test": "test/images", "nc": 61, "names": source["names"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return output.resolve()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "datasets/electrocom61")
    p.add_argument("--model", default="yolo11n.pt", help="Official initialization or trusted local checkpoint")
    p.add_argument("--project", type=Path, default=ROOT / "artifacts/yolo")
    p.add_argument("--name", default="baseline")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--device", default="0", help="GPU index or cpu")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--val-only", action="store_true")
    p.add_argument("--split", choices=["val", "test"], default="val")
    a = p.parse_args()
    data = prepare_yaml(a.data, a.project / "data_local.yaml")
    print(f"Prepared dataset: {data}")
    if a.prepare_only: return
    from ultralytics import YOLO
    model = YOLO(a.model)
    kwargs = dict(data=str(data), imgsz=a.imgsz, batch=a.batch, device=a.device, workers=a.workers, project=str(a.project.resolve()), name=a.name)
    if a.val_only:
        model.val(split=a.split, **kwargs)
    else:
        if (a.project / a.name).exists():
            raise FileExistsError(f"Output already exists: {a.project / a.name}; select a new --name")
        model.train(epochs=a.epochs, patience=a.patience, **kwargs)

if __name__ == "__main__": main()
