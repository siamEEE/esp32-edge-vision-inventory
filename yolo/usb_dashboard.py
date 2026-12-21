"""USB camera -> laptop YOLO GPU -> offline browser dashboard.

Compatible with main_local_usb.c (LOCAL_BEGIN/LOCAL_JPEG/LOCAL_END).
No ESP32 firmware changes. Run using the existing YOLO Python environment.
"""
import argparse
import base64
import csv
import json
import re
import statistics
import threading
import time
import webbrowser
from collections import Counter, OrderedDict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DEFAULT_MODEL = str(Path(__file__).resolve().parents[1] / "artifacts" / "yolo" / "extended" / "weights" / "best.pt")
DEFAULT_OUT = str(Path(__file__).resolve().parents[1] / "outputs" / "yolo")
MAX_JPEG = 1_000_000
# Keep the latest frames, so INSPECT uses exactly the displayed frame.
HISTORY = 24


class FrameParser:
    def __init__(self):
        self.frame = None

    def feed(self, line):
        line = line.strip()
        if line.startswith("LOCAL_BEGIN "):
            self.frame = None
            try:
                _, seq, size = line.split()
                seq, size = int(seq), int(size)
                if not 4 <= size <= MAX_JPEG:
                    return
                self.frame = dict(seq=seq, size=size, data=bytearray(),
                                  start=time.perf_counter())
            except ValueError:
                pass
        elif line.startswith("LOCAL_JPEG ") and self.frame:
            try:
                self.frame["data"].extend(bytes.fromhex(line.split(" ", 1)[1]))
                if len(self.frame["data"]) > self.frame["size"]:
                    self.frame = None
            except ValueError:
                self.frame = None
        elif line.startswith("LOCAL_END "):
            f, self.frame = self.frame, None
            if not f or line != f"LOCAL_END {f['seq']}":
                return
            raw = bytes(f["data"])
            if len(raw) != f["size"] or not raw.startswith(b"\xff\xd8"):
                return
            return dict(seq=f["seq"], raw=raw,
                        receive_ms=round((time.perf_counter()-f["start"])*1000, 2))
        elif line.startswith("LOCAL_ERROR"):
            self.frame = None
        # Intentionally ignore all CNN scores and logs from current firmware.


class Camera:
    def __init__(self):
        self.lock = threading.Lock()
        self.frames = OrderedDict()
        self.next_id = 0
        self.status = "Waiting for USB camera"
        self.last = None

    def set_status(self, msg):
        with self.lock:
            self.status = msg

    def publish(self, frame):
        with self.lock:
            self.next_id += 1
            frame.update(id=self.next_id, source="ESP32 USB", received=time.time())
            self.frames[self.next_id] = frame
            while len(self.frames) > HISTORY:
                self.frames.popitem(last=False)
            self.last = frame
            self.status = "USB connected"

    def get(self, frame_id):
        with self.lock:
            return self.frames.get(frame_id)

    def snapshot(self):
        with self.lock:
            f = self.last
            status = self.status
        if f is None:
            return {"status": status, "frame": None}
        return {"status": status, "frame": {
            "id": f["id"], "seq": f["seq"], "bytes": len(f["raw"]),
            "receive_ms": f["receive_ms"], "received": f["received"],
            "jpeg": base64.b64encode(f["raw"]).decode("ascii")}}


def read_serial(camera, port, baud, stop):
    import serial
    while not stop.is_set():
        try:
            sp = serial.Serial(port=None, baudrate=baud, timeout=0.25)
            sp.dtr = False
            sp.rts = False
            sp.port = port
            sp.open()
            with sp:
                camera.set_status(f"{port} connected; waiting for a complete frame")
                p, buf = FrameParser(), b""
                while not stop.is_set():
                    buf += sp.read(max(1, min(sp.in_waiting, 8192)))
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        decoded = line.decode("ascii", errors="replace")
                        if decoded.startswith("LOCAL_ERROR"):
                            camera.set_status(decoded.strip())
                        f = p.feed(decoded)
                        if f is not None:
                            camera.publish(f)
                    if len(buf) > 16384:
                        buf = b""
                        p = FrameParser()
        except (serial.SerialException, OSError) as e:
            camera.set_status(f"USB unavailable: {e}. Close the other viewer or serial monitor.")
            stop.wait(2)


def parse_expected(text, names):
    """Blank=unscored, 'empty'=zero expected, otherwise exact class=count."""
    text = text.strip()
    if not text:
        return None
    if text.lower() == "empty":
        return {}
    lookup = {name.lower(): name for name in names}
    counts = {}
    for item in text.split(","):
        if "=" not in item:
            raise ValueError("Use Class-Name=number, e.g. Arduino-Uno=1, 9-Volt-Battery=2")
        key, qty = (s.strip() for s in item.split("=", 1))
        if key.lower() not in lookup:
            raise ValueError("Unknown class: " + key + ". See the model class list.")
        n = int(qty)
        if not 1 <= n <= 100:
            raise ValueError("Each expected count must be between 1 and 100; use empty for zero objects.")
        name = lookup[key.lower()]
        if name in counts:
            raise ValueError("Repeated expected class: " + name)
        counts[name] = n
    return counts


def count_metrics(expected, predicted):
    if expected is None:
        return None
    keys = set(expected) | set(predicted)
    matches = sum(min(expected.get(k, 0), predicted.get(k, 0)) for k in keys)
    return {"matched_counts": matches,
            "extra_counts": sum(predicted.values()) - matches,
            "missing_counts": sum(expected.values()) - matches,
            "exact_inventory": expected == predicted}


def jpeg_data(raw):
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii")


class Demo:
    def __init__(self, args):
        import cv2
        import numpy as np
        import torch
        from ultralytics import YOLO
        self.cv2, self.np, self.torch = cv2, np, torch
        self.args = args
        if not Path(args.model).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.model}")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install a CUDA-enabled PyTorch build and check NVIDIA drivers.")
        self.gpu = torch.cuda.get_device_name(args.device)
        print(f"Loading {args.model}\nGPU: {self.gpu}", flush=True)
        self.model = YOLO(args.model)
        self.names = [str(v) for _, v in sorted(self.model.names.items())] if isinstance(self.model.names, dict) else list(self.model.names)
        # Warm up the GPU before measuring actual trials.
        self.model.predict(np.zeros((480,640,3), dtype=np.uint8), imgsz=args.imgsz,
                           conf=args.conf, device=args.device, verbose=False)
        torch.cuda.synchronize(args.device)
        self.camera = Camera()
        self.busy = threading.Lock()
        self.records = []
        self.last_live = None
        self.folder = Path(args.out) / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.folder.mkdir(parents=True)
        self.meta = dict(model=str(Path(args.model).resolve()), model_bytes=Path(args.model).stat().st_size,
                         gpu=self.gpu, cuda=torch.version.cuda, torch_version=torch.__version__,
                         imgsz=args.imgsz, conf=args.conf, port=args.port, baud=args.baud,
                         session_start=datetime.now().astimezone().isoformat())
        (self.folder/"session.json").write_text(json.dumps(self.meta,indent=2),encoding="utf-8")
        print("Saving evidence to:",self.folder,flush=True)

    def inspect(self, payload):
        if not self.busy.acquire(blocking=False):
            raise ValueError("An inspection is already running.")
        try:
            record = payload.get("record", True) is not False
            expected = parse_expected(str(payload.get("expected", "")), self.names) if record else None
            if payload.get("record_cached"):
                cache = self.last_live
                if cache is None or cache[0]["frame_id"] != payload.get("frame_id"):
                    raise ValueError("Live result changed. Wait for the next result, or pause live inference before recording.")
                rec, raw, ann = cache
                rec = dict(rec)
                rec["expected"] = expected
                rec["count_metrics"] = count_metrics(expected, rec["predicted"])
                return self.save_result(rec, raw, ann, payload.get("name", ""))
            if payload.get("uploaded"):
                raw = base64.b64decode(payload["uploaded"],validate=True)
                if not 4 <= len(raw) <= 8_000_000 or not raw.startswith(b"\xff\xd8"):
                    raise ValueError("Choose a valid JPEG below 8 MB.")
                f = dict(raw=raw, seq=None, id=None, receive_ms=None,
                         source="Saved JPEG", received=None)
            else:
                f = self.camera.get(int(payload["frame_id"]))
                if f is None:
                    raise ValueError("Displayed frame expired. Wait for a fresh frame or use a saved JPEG.")
                if time.time() - f["received"] > 20:
                    raise ValueError("Camera frame is more than 20 seconds old. Check the USB connection.")
            raw = f["raw"]
            t0 = time.perf_counter()
            img = self.cv2.imdecode(self.np.frombuffer(raw,dtype=self.np.uint8),self.cv2.IMREAD_COLOR)
            decode_ms = (time.perf_counter()-t0)*1000
            if img is None:
                raise ValueError("JPEG decode failed.")
            self.torch.cuda.synchronize(self.args.device)
            t1 = time.perf_counter()
            result = self.model.predict(img, imgsz=self.args.imgsz, conf=self.args.conf,
                        device=self.args.device, verbose=False)[0]
            self.torch.cuda.synchronize(self.args.device)
            predict_ms = (time.perf_counter()-t1)*1000
            boxes = result.boxes
            detections = []
            if boxes is not None:
                for cls, conf, xyxy in zip(boxes.cls.cpu().tolist(), boxes.conf.cpu().tolist(),
                                           boxes.xyxy.cpu().tolist()):
                    detections.append({"class":result.names[int(cls)], "confidence":round(float(conf),5),
                                       "xyxy":[round(x,2) for x in xyxy]})
            predicted = dict(Counter(d["class"] for d in detections))
            annotated = result.plot()
            ok, encoded = self.cv2.imencode(".jpg",annotated,[self.cv2.IMWRITE_JPEG_QUALITY,95])
            if not ok:
                raise RuntimeError("Annotated image encoding failed.")
            ann = encoded.tobytes()
            processing_ms = (time.perf_counter()-t0)*1000
            metrics = count_metrics(expected,predicted)
            rec = dict(frame_id=f["id"],source=f["source"],frame_seq=f["seq"],
                       timestamp=datetime.now().astimezone().isoformat(),width=img.shape[1],height=img.shape[0],
                       jpeg_bytes=len(raw),receive_window_ms=f["receive_ms"],
                       decode_ms=round(decode_ms,2),host_predict_ms=round(predict_ms,2),
                       preprocess_ms=round(result.speed.get("preprocess",0),3),
                       inference_ms=round(result.speed.get("inference",0),3),
                       postprocess_ms=round(result.speed.get("postprocess",0),3),
                       pc_processing_ms=round(processing_ms,2),total_detections=len(detections),
                       expected=expected,predicted=predicted,count_metrics=metrics,detections=detections)
            if record:
                return self.save_result(rec, raw, ann, payload.get("name", ""))
            self.last_live = (rec, raw, ann)
            print(f"LIVE YOLO frame {rec['frame_seq']}: {predicted or 'NO DETECTIONS'} | inference {rec['inference_ms']} ms",flush=True)
            return {**rec,"recorded":False,"annotated_image":jpeg_data(ann),
                    "summary":self.summary(),"folder":str(self.folder)}
        finally:
            self.busy.release()

    def save_result(self, rec, raw, ann, label):
        rec = dict(rec)
        idx = len(self.records)+1
        name = str(label).strip()[:80] or f"trial_{idx:03}"
        stem = f"{idx:03d}_" + re.sub(r"[^A-Za-z0-9_-]+","_",name).strip("_")[:50]
        rec.update(trial=idx,name=name,raw_file=stem+"_raw.jpg",annotated_file=stem+"_detected.jpg")
        (self.folder/rec["raw_file"]).write_bytes(raw)
        (self.folder/rec["annotated_file"]).write_bytes(ann)
        (self.folder/(stem+"_result.json")).write_text(json.dumps(rec,indent=2),encoding="utf-8")
        self.records.append(rec)
        self.write_summary()
        print(f"SAVED trial {idx}: {rec['predicted']} | inference {rec['inference_ms']} ms",flush=True)
        return {**rec,"recorded":True,"annotated_image":jpeg_data(ann),
                "summary":self.summary(),"folder":str(self.folder)}

    def summary(self):
        rows = self.records
        scored = [r["count_metrics"] for r in rows if r["count_metrics"] is not None]
        s = {"trials":len(rows),"scored_trials":len(scored),
             "exact_inventory_matches":sum(m["exact_inventory"] for m in scored)}
        if scored:
            s["exact_inventory_rate_pct"] = round(s["exact_inventory_matches"]/len(scored)*100,2)
            for k in ("matched_counts","extra_counts","missing_counts"):
                s[k]=sum(m[k] for m in scored)
        for key in ("inference_ms","host_predict_ms","pc_processing_ms","receive_window_ms","jpeg_bytes"):
            vals = sorted(r[key] for r in rows if r[key] is not None)
            if vals:
                s[key] = {"n":len(vals),"mean":round(statistics.mean(vals),3),
                          "median":round(statistics.median(vals),3),
                          "p95":round(vals[max(0, (95*len(vals)+99)//100-1)],3)}
        return s

    def write_summary(self):
        # CSV is convenient for Excel/report plots. JSON retains all bounding boxes.
        rows = []
        for r in self.records:
            row = {k:v for k,v in r.items() if k not in ("detections","count_metrics","expected","predicted")}
            row.update(expected=json.dumps(r["expected"]),predicted=json.dumps(r["predicted"]))
            m = r["count_metrics"] or {}
            row.update({k:m.get(k,"") for k in ("matched_counts","missing_counts","extra_counts","exact_inventory")})
            rows.append(row)
        with (self.folder/"trials.csv").open("w",newline="",encoding="utf-8-sig") as fp:
            w=csv.DictWriter(fp,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        (self.folder/"summary.json").write_text(json.dumps(self.summary(),indent=2),encoding="utf-8")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Electronics inventory | USB YOLO</title>
<style>
:root{color-scheme:dark;font-family:Segoe UI,system-ui,sans-serif;background:#11181f;color:#e8eef3}
body{max-width:1380px;margin:0 auto;padding:24px}h1{font-size:25px;margin:0}h2{font-size:18px;margin:0 0 12px}
p{color:#aebfce;line-height:1.45}header{display:flex;justify-content:space-between;gap:16px;align-items:center;margin-bottom:18px}
.pill{background:#233d39;color:#8aefd0;border:1px solid #39665b;border-radius:18px;padding:8px 12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}.panel{background:#1a2530;border:1px solid #344655;border-radius:12px;padding:16px;min-width:0}
.shot{aspect-ratio:4/3;background:#0a1118;border-radius:8px;overflow:hidden;display:flex;align-items:center;justify-content:center}
.shot img{width:100%;height:100%;object-fit:contain}.shot img:not([src]){display:none}
button,input{font:inherit;border:1px solid #50677a;border-radius:7px;background:#15202b;color:#eee;padding:10px}
button{cursor:pointer}button:disabled{opacity:.5;cursor:default}button.primary{background:#227fc1;border-color:#52a8dc;color:#fff;font-weight:600}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0}.fields{display:grid;gap:8px;margin-bottom:12px}label{font-size:13px;color:#afc0ce}input[type=text]{width:100%;box-sizing:border-box}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin:16px 0}.metrics div{background:#192632;border:1px solid #304656;padding:12px;border-radius:8px}.metrics b{display:block;font-size:22px;margin-top:6px}
small{color:#adc1d0}#status{color:#ffcf86}#message{min-height:1.4em;color:#89d5ff;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse}td,th{text-align:left;padding:8px;border-bottom:1px solid #354655}th{font-size:12px;color:#adbdca}td:last-child,th:last-child{text-align:right}
#folder{overflow-wrap:anywhere}details{margin:8px 0}#classes{overflow-wrap:anywhere;font-size:13px;color:#adbdca}
@media(max-width:850px){.grid{grid-template-columns:1fr}.metrics{grid-template-columns:1fr 1fr}header{display:block}}
</style></head><body>
<header><div><h1>Electronics inventory verification</h1><p id="config">YOLO11n · Electronic component detection</p></div></header>
<div class="grid"><section class="panel"><h2>Live ESP32 camera</h2><div class="shot"><img id="live" alt="Live ESP32 camera"></div>
<p id="status">Waiting for camera…</p><small id="frame"></small>
<div class="controls"><button class="primary" id="inspect" disabled>Record YOLO result</button><button id="pause">Pause live inference</button><button id="filebtn">Inspect saved JPEG</button><input id="file" type="file" accept="image/jpeg,.jpg,.jpeg" hidden></div>
<div class="fields"><label for="name">Trial name (optional)</label><input type="text" id="name" placeholder="e.g. mixed_kit_01">
<label for="expected">Expected class counts (optional, for evaluation)</label><input type="text" id="expected" placeholder="Arduino-Uno=1, 9-Volt-Battery=2">
<small>Use <b>empty</b> for an empty scene or leave blank for an unscored test. Specify all objects for scored trials.</small></div>
<details><summary>Model configuration and class names</summary><p id="settings"></p><p id="classes"></p></details><p id="message" role="status"></p></section>
<section class="panel"><h2>Live YOLO detection</h2><div class="shot"><img id="result" alt="YOLO annotated result"></div>
<p id="verdict">Waiting for automatic GPU inference…</p><table><thead><tr><th>Detected component</th><th>Confidence</th></tr></thead><tbody id="detections"></tbody></table><small id="counts"></small></section></div>
<div class="metrics"><div><small>YOLO inference</small><b id="inf">—</b></div><div><small>Host predict call</small><b id="predict">—</b></div><div><small>Receive window*</small><b id="rx">—</b></div><div><small>Objects detected</small><b id="total">—</b></div></div>
<section class="panel"><h2>Session evidence</h2><p id="summary">No inspections recorded yet.</p><small id="folder"></small>
<p><small>* Host-observed interval between firmware BEGIN and END messages, including existing edge CNN activity and serial transmission. NOT pure USB or full capture-to-dashboard latency. YOLO inference is separate from receive time. Count agreement is not bounding-box mAP.</small></p></section>
<script>

const $=id=>document.getElementById(id);
let frame=null, lastAutoId=null, shownId=null, busy=false, paused=false;
function text(id,value){$(id).textContent=value}
function buttons(){
 $("inspect").disabled=busy||shownId===null;
 $("filebtn").disabled=busy;
 $("pause").textContent=paused?"Resume live inference":"Pause live inference";
}
async function poll(){
 try{
  let response=await fetch("/state",{cache:"no-store"});
  if(!response.ok)throw Error(response.status);
  let s=await response.json();
  text("status",s.status+(s.frame?" · last frame "+Math.round(Date.now()/1000-s.frame.received)+" s ago":""));
  if(s.frame&&(!frame||s.frame.id!==frame.id)){
   frame=s.frame;
   $("live").src="data:image/jpeg;base64,"+frame.jpeg;
   text("frame","Camera frame "+frame.seq+" · "+frame.bytes+" JPEG bytes");
  }
  buttons();
  if(!paused&&!busy&&frame&&frame.id!==lastAutoId&&Date.now()/1000-frame.received<20){
   lastAutoId=frame.id;
   await inspect({frame_id:frame.id,record:false});
  }
 }catch(e){text("status","Viewer server disconnected: "+e.message);frame=null;buttons()}
 finally{setTimeout(poll,300)}
}
function ms(v){return v==null?"—":Number(v).toFixed(2)+" ms"}
async function inspect(payload){
 if(busy)return;
 busy=true;buttons();
 text("message",payload.record_cached?"Saving displayed YOLO result…":"Running YOLO on GPU…");
 try{
  if(payload.record!==false){payload.name=$("name").value;payload.expected=$("expected").value}
  let response=await fetch("/inspect",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  let r=await response.json();
  if(!response.ok)throw Error(r.error||"Inference failed");
  $("result").src=r.annotated_image;
  shownId=r.frame_id??null;
  const verdict=r.count_metrics?(r.count_metrics.exact_inventory?"PASS · exact inventory counts":"REVIEW · expected and predicted counts differ"):
    (r.total_detections?"YOLO inference complete":"YOLO inference complete — no objects above confidence threshold");
  text("verdict",verdict+" · "+r.source+(r.frame_seq!==null?" · frame "+r.frame_seq:"")+(r.recorded?" · saved trial "+r.trial:"")+" · "+r.width+"×"+r.height);
  $("detections").replaceChildren();
  for(let d of r.detections){
   let row=document.createElement("tr");
   for(let v of [d.class,(100*d.confidence).toFixed(1)+"%"]){let cell=document.createElement("td");cell.textContent=v;row.append(cell)}
   $("detections").append(row);
  }
  text("counts",Object.entries(r.predicted).map(([k,v])=>k+" × "+v).join(" · ")||"No detections");
  text("inf",ms(r.inference_ms));text("predict",ms(r.host_predict_ms));text("rx",ms(r.receive_window_ms));text("total",r.total_detections);
  let s=r.summary;
  text("summary",s.trials+" saved trials · "+s.scored_trials+" scored · "+s.exact_inventory_matches+" exact count matches"+(s.inference_ms?" · Mean saved inference: "+s.inference_ms.mean.toFixed(2)+" ms":""));
  text("folder",r.folder);
  text("message",r.recorded?"Saved raw image, annotated result and CSV.":("Actual GPU inference: "+ms(r.inference_ms)+" · "+r.total_detections+" detections. Record the result if needed."));
 }catch(e){text("message","INFERENCE ERROR: "+e.message);console.error(e)}
 finally{busy=false;buttons()}
}
$("inspect").onclick=()=>{if(shownId!==null)inspect({frame_id:shownId,record_cached:true,record:true})};
$("pause").onclick=()=>{paused=!paused;buttons();if(!paused)lastAutoId=null};
$("filebtn").onclick=()=>{$("file").click()};
$("file").onchange=()=>{
 let f=$("file").files[0];if(!f)return;
 if(f.size>8000000){text("message","JPEG must be under 8 MB");$("file").value="";return}
 paused=true;buttons();
 let reader=new FileReader();
 reader.onload=()=>inspect({uploaded:reader.result.split(",")[1],record:true});
 reader.readAsDataURL(f);$("file").value="";
};
fetch("/meta").then(r=>r.json()).then(m=>{
 text("config","YOLO11n · "+m.names.length+" component classes");
 text("settings","Confidence threshold: "+m.conf+" · Inference input size: "+m.imgsz+" · "+m.gpu);
 text("classes",m.names.join(", "));text("folder",m.folder)
}).catch(e=>text("message","Cannot load server configuration: "+e.message));
poll();
</script></body></html>"""


def handler_for(demo):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, obj, status=200, html=False):
            data=PAGE.encode("utf-8") if html else json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type","text/html; charset=utf-8" if html else "application/json")
            self.send_header("Content-Length",str(len(data)))
            self.send_header("Cache-Control","no-store")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError):
                pass
        def do_GET(self):
            if self.path=="/": self.respond(None,html=True)
            elif self.path=="/state": self.respond(demo.camera.snapshot())
            elif self.path=="/meta": self.respond({**demo.meta,"names":demo.names,"folder":str(demo.folder)})
            else: self.respond({"error":"Not found"},404)
        def do_POST(self):
            if self.path!="/inspect":
                return self.respond({"error":"Not found"},404)
            try:
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<12_000_000:
                    raise ValueError("Invalid request size.")
                obj=json.loads(self.rfile.read(n))
                self.respond(demo.inspect(obj))
            except (ValueError,KeyError,TypeError) as e:
                self.respond({"error":str(e)},400)
            except Exception as e:
                print("Inspection failed:",repr(e),flush=True)
                self.respond({"error":str(e)},500)
        def log_message(self,*args): pass
    return Handler


def self_test():
    # Synthetic transport tests; no GPU or camera needed.
    p=FrameParser()
    raw=b"\xff\xd8abc\xff\xd9"
    assert p.feed("noise") is None
    assert p.feed("LOCAL_BEGIN 12 7") is None
    p.feed("Prediction: ignored")
    p.feed("LOCAL_JPEG "+raw[:3].hex())
    p.feed("LOCAL_JPEG "+raw[3:].hex())
    f=p.feed("LOCAL_END 12")
    assert f["raw"]==raw and f["seq"]==12
    p.feed("LOCAL_BEGIN 13 7")
    p.feed("LOCAL_JPEG zz")
    assert p.feed("LOCAL_END 13") is None
    p.feed("LOCAL_BEGIN 14 7")
    p.feed("LOCAL_JPEG "+raw.hex())
    assert p.feed("LOCAL_END 15") is None
    c=Camera();c.publish(f)
    assert c.get(1)["raw"]==raw
    assert base64.b64decode(c.snapshot()["frame"]["jpeg"])==raw
    assert parse_expected("empty",["A"])=={}
    assert parse_expected("",["A"]) is None
    assert parse_expected("a=2, B=1",["A","B"])=={"A":2,"B":1}
    assert count_metrics({"A":2,"B":1},{"A":1,"C":1})==dict(matched_counts=1,extra_counts=1,missing_counts=2,exact_inventory=False)
    assert count_metrics({}, {})["exact_inventory"]
    print("PASS: serial framing, corrupt frame rejection, frame storage, count scoring.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port",default="COM3")
    ap.add_argument("--baud",type=int,default=115200)
    ap.add_argument("--model",default=DEFAULT_MODEL)
    ap.add_argument("--out",default=DEFAULT_OUT)
    ap.add_argument("--device",type=int,default=0)
    ap.add_argument("--imgsz",type=int,default=640)
    ap.add_argument("--conf",type=float,default=0.25)
    ap.add_argument("--http-port",type=int,default=8767)
    ap.add_argument("--no-usb",action="store_true",help="Saved JPEG tests only")
    ap.add_argument("--self-test",action="store_true")
    a=ap.parse_args()
    if a.self_test: return self_test()
    if not 0<a.conf<=1: ap.error("--conf must be between 0 and 1")
    if not a.no_usb:
        import serial  # Fail clearly if pyserial is not installed.
        if not hasattr(serial,"Serial"):
            raise RuntimeError("Install pyserial, not the unrelated serial package.")
    demo=Demo(a)
    stop=threading.Event()
    srv=ThreadingHTTPServer(("127.0.0.1",a.http_port),handler_for(demo))
    if not a.no_usb:
        threading.Thread(target=read_serial,args=(demo.camera,a.port,a.baud,stop),daemon=True).start()
    else: demo.camera.set_status("Saved JPEG mode — USB disabled")
    url=f"http://127.0.0.1:{a.http_port}/"
    print("Open "+url+" | Ctrl+C to stop. Close IDF monitor and old USB viewer.",flush=True)
    webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nSession evidence:",demo.folder,flush=True)
    finally:
        stop.set();srv.server_close()


if __name__=="__main__":
    main()
