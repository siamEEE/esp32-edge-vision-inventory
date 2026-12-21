"""Validate model/header/label coherence before deploying a regenerated model."""
import argparse, json, re
from pathlib import Path


def check(root: Path, mode: str):
    info = json.loads((root / "model_info.json").read_text(encoding="utf-8-sig"))
    model = (root / "components_int8.tflite").read_bytes()
    shape = [1, 96, 96, 3 if mode == "color" else 1]
    if info["input_shape"] != shape or len(info["labels"]) < 2:
        raise ValueError("Invalid model shape or label count")
    if len(model) != info["model_bytes"] or model[4:8] != b"TFL3":
        raise ValueError("Invalid TFLite model size or identifier")
    if mode == "color" and info.get("input_features") != ["intensity", "amplified_chroma", "green_contrast"]:
        raise ValueError("Unexpected color feature contract")
    def array(file, name):
        raw = (root / file).read_text(encoding="utf-8-sig")
        body = re.search(r"\b" + name + r"\s*\[\s*\]\s*=\s*\{([^}]+)\}", raw, re.S).group(1)
        return [int(t.strip()) for t in body.split(",") if t.strip()]
    if bytes(array("component_model.h", "g_component_model")) != model:
        raise ValueError("Model header differs from flatbuffer")
    label_text = (root / "component_labels.h").read_text(encoding="utf-8-sig")
    names = re.search(r"kComponentLabels\s*\[\s*\]\s*=\s*\{([^}]+)\}", label_text, re.S).group(1)
    if json.loads("[" + names + "]") != info["labels"]:
        raise ValueError("Label order differs from metadata")
    if len(array("golden_test.h", "g_golden_input")) != 96 * 96 * shape[-1]:
        raise ValueError("Golden input length mismatch")
    golden = array("golden_test.h", "g_golden_output")
    if golden != info["golden_output"] or len(golden) != len(info["labels"]):
        raise ValueError("Golden output mismatch")
    print(f"PASS {mode}: {len(model):,} bytes, {len(info['labels'])} classes, {shape}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts", type=Path)
    p.add_argument("mode", choices=["gray", "color"])
    a = p.parse_args()
    check(a.artifacts, a.mode)
