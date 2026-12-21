"""Compare real board scores with desktop INT8 scores for the *same saved JPEG*.
Not an accuracy test; no ground truth is inferred.
"""
import argparse,json
from pathlib import Path
import numpy as np
from common import preprocess
from color_features import preprocess_color

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts",type=Path,default=Path("artifacts_color10"))
    p.add_argument("--results",type=Path,default=Path.home()/"Downloads"/"inspection_results_color10")
    p.add_argument("--limit",type=int,default=10)
    a=p.parse_args()
    info=json.loads((a.artifacts/"model_info.json").read_text(encoding="utf-8"))
    binary=(a.artifacts/"components_int8.tflite").read_bytes()
    if len(binary)!=info["model_bytes"]:
        raise RuntimeError("Artifact metadata and model file do not match.")
    labels=info["labels"]
    matches=[]
    for f in sorted(a.results.glob("*/result.json"),reverse=True):
        row=json.loads(f.read_text(encoding="utf-8"))
        if row.get("model_bytes")==len(binary) and row.get("classes")==labels and set(row.get("scores",{}))==set(labels) and (f.parent/"camera.jpg").is_file():
            matches.append((f,row))
    if not matches:raise SystemExit("No matching saved frames. Save results in the matching live dashboard first.")
    import tensorflow as tf
    it=tf.lite.Interpreter(model_content=binary,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    inp=it.get_input_details()[0];out=it.get_output_details()[0]
    if inp["shape"].tolist()!=info["input_shape"] or out["shape"].tolist()!=[1,len(labels)]:
        raise RuntimeError("Artifact tensor contract mismatch")
    si,zi=inp["quantization"];so,zo=out["quantization"]
    if inp["shape"].tolist()==[1,96,96,1]:
        process=lambda raw:preprocess(raw)[...,None]
    elif inp["shape"].tolist()==[1,96,96,3] and info.get("input_features")==["intensity","amplified_chroma","green_contrast"]:
        process=preprocess_color
    else:raise RuntimeError("Unknown preprocessing contract")
    agrees=0
    for f,row in matches[:a.limit]:
        x=process((f.parent/"camera.jpg").read_bytes()).astype(np.float32)/255.
        q=np.clip(np.floor(x/si+.5)+zi,-128,127).astype(np.int8)[None]
        it.set_tensor(inp["index"],q);it.invoke()
        desktop=(it.get_tensor(out["index"])[0].astype(np.int32)-zo)*so*100
        device=np.array([row["scores"][l] for l in labels],dtype=float)
        ia=int(desktop.argmax());ib=int(device.argmax());agrees+=ia==ib
        print(f"Frame {row.get('seq')} | PC {labels[ia]} {desktop[ia]:.1f}% | ESP32 {labels[ib]} {device[ib]:.1f}% | max score difference {abs(desktop-device).max():.2f} percentage points | {'AGREE' if ia==ib else 'DIFFER'}")
    n=min(len(matches),a.limit)
    print(f"Top-1 agreement: {agrees}/{n}. This is NOT accuracy.")
    print("Same wrong label: examine model/data. Different labels: inspect JPEG preprocessing/quantization before retraining.")
    print("Matching model byte count and class list are compatibility checks, not a cryptographic identity check. JPEG decoder rounding can differ.")
if __name__=="__main__":main()
