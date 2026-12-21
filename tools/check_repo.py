"""Verify the supplied dataset and Python source contracts without training."""
import ast
from collections import Counter
from pathlib import Path
import math
import yaml
from PIL import Image

root = Path(__file__).resolve().parents[1]
dataset = root / "datasets/electrocom61"
source = yaml.safe_load((dataset / "data.yaml").read_text())
assert source["nc"] == len(source["names"]) == 61
for split, count in (("train",1478),("valid",438),("test",205)):
    images = {p.stem:p for p in (dataset/split/"images").iterdir() if p.is_file()}
    labels = {p.stem:p for p in (dataset/split/"labels").glob("*.txt")}
    assert images.keys() == labels.keys() and len(images) == count, split
    for path in images.values():
        with Image.open(path) as image:
            image.verify()
    for path in labels.values():
        for line in path.read_text().splitlines():
            if not line.strip(): continue
            c,*box = line.split()
            assert 0 <= int(c) < 61 and len(box) == 4, path
            assert all(math.isfinite(float(a)) for a in box), path
    print(f"YOLO {split}: {count} paired images and labels")
tiny = root / "datasets/tinyml"
counts = Counter()
for path in tiny.glob("*/*/*/*.jpg"):
    split, label, session, name = path.relative_to(tiny).parts
    with Image.open(path) as im:
        assert im.size == (640,480), path
        im.verify()
    counts[split] += 1
assert counts == {"train":293,"val":82,"test":101}, counts
print("TinyML splits:", dict(counts))
for path in root.rglob("*.py"):
    if any(part.startswith(".") for part in path.relative_to(root).parts):
        continue
    ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
print("Python syntax: PASS")
print("Dataset contracts: PASS")
