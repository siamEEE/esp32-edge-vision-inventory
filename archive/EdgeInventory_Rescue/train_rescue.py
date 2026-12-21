"""Train the camera-specific CNN, validate, full INT8 conversion, generate firmware assets."""
import argparse,csv,hashlib,json,sys
from pathlib import Path
import numpy as np
from PIL import Image
from common import preprocess,SPLITS,SIZE

# Rescue scope: visible scene categories, NOT verification of electrical faults.
GROUPS = {
    "POPULATED_BREADBOARD": ["LED_OK","LED_MISSING_RESISTOR","LED_MISSING_LED","LED_MISSING_GROUND","RC_OK"],
    "NO_BREADBOARD":["NO_BREADBOARD"],
    "EMPTY_BREADBOARD":["EMPTY_BREADBOARD"],
    "IC_CHIP":["IC_CHIP"],
    "LED":["LED"],
    "POTENTIOMETER":["POTENTIOMETER"],
    "SEVEN_SEGMENT_DISPLAY":["SEVEN_SEGMENT_DISPLAY"],
    "PROTOTYPE_BOARD":["PROTOTYPE_BOARD"],
}
# Loose resistor and electrolytic capacitor intentionally excluded from this model.


def array_header(name,arr,ctype):
    vals=np.asarray(arr).ravel().tolist()
    return f"alignas(16) static const {ctype} {name}[] = {{\n"+"\n".join("    "+", ".join(map(str,vals[i:i+16]))+"," for i in range(0,len(vals),16))+"\n};\n"

def collect(root,labels,minimum,test_session=None):
    records={s:[] for s in SPLITS}; hashes={};sessions={};counts={}
    for split in SPLITS:
        counts[split]=[]
        for i,label in enumerate(labels):
            paths=sorted(p for original in GROUPS[label] for p in (root/split/original).glob("*/*.jpg"))
            if split=="test" and test_session is not None:
                paths=[p for p in paths if p.parent.name==test_session]
            counts[split].append(len(paths))
            for p in paths:
                session=p.parent.name
                if sessions.setdefault(session,split)!=split:raise ValueError(f"Session {session} appears in multiple splits")
                raw=p.read_bytes(); digest=hashlib.sha256(raw).hexdigest()
                if digest in hashes:raise ValueError(f"Duplicate JPEG: {p} and {hashes[digest]}")
                hashes[digest]=p;records[split].append((p,i))
    print("Class".ljust(32)+" train    val   test")
    for i,label in enumerate(labels):print(label.ljust(32)+" ".join(f"{counts[s][i]:7d}" for s in SPLITS))
    missing=[f"{label}/{s}: {counts[s][i]} < {minimum[k]}" for i,label in enumerate(labels) for k,s in enumerate(SPLITS) if counts[s][i]<minimum[k]]
    if missing:raise ValueError("Capture more real images first:\n"+"\n".join(missing))
    return records,counts

def load(rows):
    images=[preprocess(p.read_bytes()) for p,_ in rows]
    return np.stack(images)[...,None].astype(np.float32)/255.,np.array([i for _,i in rows],np.int32)

def matrix(truth,pred,n):
    m=np.zeros((n,n),dtype=int);np.add.at(m,(truth,pred),1);return m

def report(truth,pred,labels):
    m=matrix(truth,pred,len(labels)); recall=np.diag(m)/m.sum(axis=1)
    precision=np.divide(np.diag(m),m.sum(axis=0),out=np.zeros(len(labels),float),where=m.sum(axis=0)>0)
    f1=np.divide(2*precision*recall,precision+recall,out=np.zeros(len(labels),float),where=precision+recall>0)
    return dict(samples=len(truth),accuracy=float(np.mean(truth==pred)),macro_f1=float(f1.mean()),per_class_recall=dict(zip(labels,recall.tolist())),confusion_matrix=m.tolist())

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--data",type=Path,default=Path("dataset_v3"))
    ap.add_argument("--out",type=Path,default=Path("artifacts_v3"))
    ap.add_argument("--profile",choices=["rescue8"],default="rescue8")
    ap.add_argument("--epochs",type=int,default=160);ap.add_argument("--audit",action="store_true")
    ap.add_argument("--min-train",type=int,default=8);ap.add_argument("--min-val",type=int,default=3);ap.add_argument("--min-test",type=int,default=3)
    ap.add_argument("--test-session",default="test_b",help="Use only this fresh test session (default: test_b). Use ALL to include old pilot tests.")
    args=ap.parse_args()
    labels=list(GROUPS)
    test_session=None if args.test_session=="ALL" else args.test_session
    print("Test session:",test_session or "ALL (includes old test data)")
    records,counts=collect(args.data.resolve(),labels,(args.min_train,args.min_val,args.min_test),test_session)
    # Decode all photos in audit mode too; verify the exact input shape before training.
    X,y=load(records["train"]);V,vy=load(records["val"]);T,ty=load(records["test"])
    print("Dataset audit PASS:",len(y),len(vy),len(ty),"real images")
    if args.audit:return
    if args.out.exists() and any(args.out.iterdir()):raise ValueError(f"Output directory is not empty: {args.out}; use a new name")
    args.out.mkdir(parents=True,exist_ok=True)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    (args.out/"split_manifest.json").write_text(json.dumps({s:[{"file":str(p),"class":labels[i]} for p,i in records[s]] for s in SPLITS},indent=2),encoding="utf-8")
    # Same proven operator family as the old model. Keep spatial features.
    aug=tf.keras.Sequential([
        tf.keras.layers.RandomRotation(0.022,fill_mode="nearest",seed=21),
        tf.keras.layers.RandomTranslation(.035,.035,fill_mode="nearest",seed=22),
        tf.keras.layers.RandomZoom(.06,.06,fill_mode="nearest",seed=23),
        tf.keras.layers.RandomContrast(.12,seed=24)
    ])
    def augmentation(x,z):
        x=aug(x,training=True)
        x=x+tf.random.uniform(tf.stack([tf.shape(x)[0],1,1,1]),-.10,.10)
        return tf.clip_by_value(x,0.,1.),z
    train=tf.data.Dataset.from_tensor_slices((X,y)).shuffle(len(y),seed=42).batch(16).map(augmentation,num_parallel_calls=1).prefetch(1)
    model=tf.keras.Sequential([
        tf.keras.Input(shape=(SIZE,SIZE,1)),
        tf.keras.layers.Conv2D(8,3,strides=2,padding="same",activation="relu"),
        tf.keras.layers.Conv2D(16,3,strides=2,padding="same",activation="relu"),
        tf.keras.layers.Conv2D(24,3,strides=2,padding="same",activation="relu"),
        tf.keras.layers.AveragePooling2D(pool_size=2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(32,activation="relu"),
        tf.keras.layers.Dense(len(labels),activation="softmax")
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(.001),loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    model.summary()
    weights={i:float(np.clip(len(y)/(len(labels)*n),.3,4)) for i,n in enumerate(counts["train"])}
    h=model.fit(train,validation_data=(V,vy),epochs=args.epochs,class_weight=weights,
                callbacks=[tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=7,min_lr=0.00003),
                           tf.keras.callbacks.EarlyStopping(monitor="val_loss",patience=22,restore_best_weights=True)])
    (args.out/"training_history.json").write_text(json.dumps(h.history,indent=2,default=float),encoding="utf-8")
    model.save(str(args.out/"components_fp32.keras"))
    fp_val=model.predict(V,verbose=0).argmax(axis=1)
    fp_test=model.predict(T,verbose=0).argmax(axis=1)
    saved=args.out/"saved_model"
    model.export(str(saved))
    converter=tf.lite.TFLiteConverter.from_saved_model(str(saved))
    converter.optimizations=[tf.lite.Optimize.DEFAULT]
    rng=np.random.default_rng(42)
    cal=[]
    for i in range(len(labels)):
        inds=np.flatnonzero(y==i)
        cal.extend(rng.choice(inds,min(25,len(inds)),replace=False).tolist())
    # Include explicit pixel extrema in representative inputs to match 0..1 input contract.
    def representative():
        for j in cal:yield [X[j:j+1]]
        yield [np.zeros((1,SIZE,SIZE,1),np.float32)]
        yield [np.ones((1,SIZE,SIZE,1),np.float32)]
    converter.representative_dataset=representative
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type=tf.int8;converter.inference_output_type=tf.int8
    binary=converter.convert()
    (args.out/"components_int8.tflite").write_bytes(binary)
    it=tf.lite.Interpreter(model_content=binary,experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES);it.allocate_tensors()
    inp=it.get_input_details()[0];out=it.get_output_details()[0];si,zi=inp["quantization"];so,zo=out["quantization"]
    assert inp["dtype"]==out["dtype"]==np.int8 and si>0 and so>0
    assert list(inp["shape"])==[1,SIZE,SIZE,1] and list(out["shape"])==[1,len(labels)]
    ops=[o["op_name"] for o in it._get_ops_details()]
    unsupported=set(ops)-{"CONV_2D","AVERAGE_POOL_2D","RESHAPE","FULLY_CONNECTED","SOFTMAX"}
    if unsupported:raise RuntimeError("Firmware resolver lacks: "+str(unsupported))
    def quant(x):
        # Firmware uses round-to-nearest, ties away from zero, then adds zero_point.
        return np.clip(np.floor(x/si+.5)+zi,-128,127).astype(np.int8)
    def eval_int8(xs):
        preds=[]; raw=[]
        for x in xs:
            it.set_tensor(inp["index"],quant(x[None]));it.invoke()
            q=it.get_tensor(out["index"]).copy();raw.append(q.ravel());preds.append(int(q.argmax()))
        return np.array(preds),np.array(raw)
    qval,_=eval_int8(V);qt,raw=eval_int8(T)
    # Choose first actual test frame, independently of whether prediction is correct.
    g=0
    q=quant(T[g:g+1]);gold=raw[g]
    info=dict(labels=labels,source_class_groups=GROUPS,excluded_source_classes=["RESISTOR","ELECTROLYTIC_CAPACITOR"],profile=args.profile,test_session=test_session,counts=counts,input_shape=inp["shape"].tolist(),
              parameters=model.count_params(),model_bytes=len(binary),input_scale=float(si),input_zero_point=int(zi),
              output_scale=float(so),output_zero_point=int(zo),operators=ops,
              preprocessing="VGA center x=80..559, y=0..479; 5x5 RGB arithmetic average floor / 255",
              split_policy="Original splits unchanged, five circuit states merged; excluded loose resistor and capacitor. Previously examined test_b is exploratory, not independent final evaluation.",
              fp32_val=report(vy,fp_val,labels),int8_val=report(vy,qval,labels),
              fp32_test=report(ty,fp_test,labels),int8_test=report(ty,qt,labels),
              golden_truth=labels[int(ty[g])],golden_prediction=labels[int(qt[g])],golden_output=gold.tolist())
    (args.out/"model_info.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    (args.out/"component_model.h").write_text("#pragma once\n#include <stdint.h>\n"+array_header("g_component_model",np.frombuffer(binary,np.uint8),"uint8_t")+f"static const unsigned int g_component_model_len = {len(binary)};\n",encoding="utf-8")
    (args.out/"component_labels.h").write_text("#pragma once\n"+f"static const int kComponentCount = {len(labels)};\n"+"static const char * const kComponentLabels[] = {"+", ".join(json.dumps(s) for s in labels)+"};\n",encoding="utf-8")
    (args.out/"golden_test.h").write_text("#pragma once\n#include <stdint.h>\n"+array_header("g_golden_input",q,"int8_t")+array_header("g_golden_output",gold,"int8_t")+f"static const int kGoldenExpectedClass = {int(qt[g])};\n",encoding="utf-8")
    Image.fromarray((T[g,:,:,0]*255).round().astype(np.uint8)).save(args.out/"golden_crop.png")
    with (args.out/"test_predictions.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["file","ground_truth","fp32_prediction","int8_prediction","int8_top_score"])
        for (p,i),fpp,qq,rr in zip(records["test"],fp_test,qt,raw):w.writerow([str(p),labels[i],labels[fpp],labels[qq],float((int(rr[qq])-zo)*so)])
    with (args.out/"confusion_matrix.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f);w.writerow(["actual/predicted"]+labels)
        for l,row in zip(labels,info["int8_test"]["confusion_matrix"]):w.writerow([l]+row)
    print(json.dumps(info,indent=2));print("Artifacts:",args.out.resolve())
    print("Review validation/test recall before flashing. Test is small and scene-specific.")
if __name__=="__main__":
    try:main()
    except ValueError as e:sys.exit(str(e))
