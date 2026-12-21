"""Ensure generated headers correspond to selected model metadata/binary."""
import json,re,sys
from pathlib import Path
root=Path(sys.argv[1]); mode=sys.argv[2]
info=json.loads((root/"model_info.json").read_text(encoding="utf-8-sig"))
binary=(root/"components_int8.tflite").read_bytes()
shape=[1,96,96,3 if mode=="color10" else 1]
assert info["input_shape"]==shape, "Unexpected input shape"
expected_count=6 if mode=="pilot6" else 10
assert len(info["labels"])==expected_count, "Unexpected label count"
assert len(binary)==info["model_bytes"], "Model file size mismatch"
assert binary[4:8]==b"TFL3", "Not a TFLite model"
if mode=="color10":
    assert info["input_features"]==["intensity","amplified_chroma","green_contrast"]
def array(file,name):
    content=(root/file).read_text(encoding="utf-8-sig")
    body=re.search(r"\b"+name+r"\s*\[\s*\]\s*=\s*\{([^}]+)\}",content,re.S).group(1)
    return [int(t.strip()) for t in body.replace("\n"," ").split(",") if t.strip()]
assert bytes(array("component_model.h","g_component_model"))==binary,"Header not identical to TFLite file"
labels_header=(root/"component_labels.h").read_text(encoding="utf-8-sig")
names=re.search(r"kComponentLabels\s*\[\s*\]\s*=\s*\{([^}]+)\}",labels_header,re.S).group(1)
assert json.loads("["+names+"]")==info["labels"],"Labels header mismatches metadata"
assert len(array("golden_test.h","g_golden_input"))==96*96*shape[-1],"Golden input length inconsistent"
assert array("golden_test.h","g_golden_output")==info["golden_output"],"Golden output mismatch"
print(f"Artifact verified: {mode}: {len(binary)} bytes, {expected_count} classes, input {shape}")
