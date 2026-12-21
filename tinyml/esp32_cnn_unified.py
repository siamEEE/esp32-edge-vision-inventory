"""Inference-only dashboard for the existing EdgeInventory_14 USB firmware.

Place next to collect_usb.py and common.py. No TensorFlow/PyTorch on the PC.
The browser displays only scores received from the physical ESP32-S3.
"""
import argparse,base64,io,json,math,re,threading,time,webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

from collect_usb import Parser
from common import CLASS_CONFIG,classes,preprocess,png_preview
from color_features import rgb_preview

KNOWN_LABELS=set(classes("demo"))|{"POPULATED_BREADBOARD"}
NAMES={
    "POPULATED_BREADBOARD":"Populated breadboard",
    "LED_OK":"Complete LED circuit","LED_MISSING_RESISTOR":"LED circuit · missing resistor",
    "LED_MISSING_LED":"LED circuit · missing LED","LED_MISSING_GROUND":"LED circuit · missing ground",
    "RC_OK":"Complete RC circuit","NO_BREADBOARD":"Empty surface / no board","EMPTY_BREADBOARD":"Empty breadboard",
    "RESISTOR":"Resistor","IC_CHIP":"IC chip","LED":"LED","POTENTIOMETER":"Potentiometer",
    "SEVEN_SEGMENT_DISPLAY":"7-segment display","PROTOTYPE_BOARD":"Prototype board",
    "ELECTROLYTIC_CAPACITOR":"Electrolytic capacitor",
}
TIMINGS=("JPEG decode","Preprocessing","CNN inference","Total processing")

class Viewer:
    def __init__(self,info,output):
        self.labels=list(info["labels"])
        if len(self.labels)<2 or len(self.labels)!=len(set(self.labels)) or not set(self.labels)<=KNOWN_LABELS or info["input_shape"] not in ([1,96,96,1],[1,96,96,3]):
            raise ValueError("Unexpected model labels or input shape.")
        self.color=info["input_shape"][-1]==3
        if self.color and info.get("input_features")!=["intensity","amplified_chroma","green_contrast"]:
            raise ValueError("Unrecognized color input features")
        self.info=info;self.output=output;self.lock=threading.Lock()
        self.latest=None;self.frames={};self.counter=0;self.status="Waiting for ESP32-S3"
        self.connected=False;self.boot_model=None;self.golden=None;self.error=None
    def connection(self,connected,status):
        with self.lock:
            self.connected=connected;self.status=status
            if connected:self.boot_model=None;self.golden=None;self.error=None;self.latest=None;self.frames.clear()
    def diagnostic(self,line):
        with self.lock:
            if line.startswith("EDGE_MODEL "):
                self.boot_model=line
                m=re.search(r"bytes=(\d+) classes=(\d+)",line)
                if m and (int(m[1])!=self.info["model_bytes"] or int(m[2])!=len(self.labels)):
                    self.error="Firmware model size/class count differs from selected artifact"
                else:self.error=None
            elif line.startswith("EDGE_GOLDEN "):
                self.golden=line
                if line.endswith("FAIL"):self.error="Golden-vector verification failed"
            elif line.startswith(("EDGE_ERROR","LOCAL_ERROR")):self.error=line
    def publish(self,f):
        try:crop=png_preview(rgb_preview(f["raw"]) if self.color else preprocess(f["raw"]))
        except Exception as e:
            with self.lock:self.status="Invalid JPEG: "+str(e)
            return
        scores=f.get("scores",{})
        valid=(f.get("v3") and set(scores)==set(self.labels) and
               all(math.isfinite(v) and 0<=v<=100 for v in scores.values()) and
               set(TIMINGS)<=set(f.get("times",{})) and
               all(math.isfinite(v) and v>=0 for v in f["times"].values()) and
               (f.get("prediction") in self.labels or f.get("prediction") in ["UNCERTAIN ("+x+")" for x in self.labels]))
        with self.lock:
            self.counter+=1
            f.update(id=self.counter,received=time.time(),crop=base64.b64encode(crop).decode(),valid=bool(valid))
            self.latest=f;self.frames[f["id"]]=f
            while len(self.frames)>12:self.frames.pop(next(iter(self.frames)))
            self.status="USB connected"
    def snapshot(self,since=0):
        with self.lock:
            f=self.latest
            state=dict(status=self.status,connected=self.connected,error=self.error,golden=self.golden,
                       boot_model=self.boot_model,labels=[{"id":l,"name":NAMES[l]} for l in self.labels],
                       model_bytes=self.info["model_bytes"],parameters=self.info["parameters"],
                       mode="Color-aware" if self.color else "Grayscale", artifact=self.info.get("artifact_name",""),
                       frame=None)
            if f:
                obj={k:v for k,v in f.items() if k not in ("raw","crop")}
                if f["id"]!=since:obj.update(jpeg=base64.b64encode(f["raw"]).decode(),crop=f["crop"])
                state["frame"]=obj
            return state
    def save(self,frame_id):
        with self.lock:
            f=self.frames.get(frame_id)
            if not self.connected or self.error or not f or not f["valid"] or time.time()-f["received"]>12:
                raise ValueError("Wait for a fresh valid device result.")
            f=dict(f);golden=self.golden;boot=self.boot_model
        folder=self.output/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+f"_seq{f['seq']}")
        folder.mkdir(parents=True)
        (folder/"camera.jpg").write_bytes(f["raw"])
        (folder/"input_preview.png").write_bytes(base64.b64decode(f["crop"]))
        row={k:v for k,v in f.items() if k not in ("raw","crop")}
        row.update(timestamp=datetime.now().isoformat(),model_bytes=self.info["model_bytes"],
                   classes=self.labels,input_shape=self.info["input_shape"],artifact=self.info.get("artifact_name",""),boot_model=boot,golden=golden,ground_truth=None,
                   source="Physical ESP32-S3 USB inference; ground truth not assigned")
        (folder/"result.json").write_text(json.dumps(row,indent=2),encoding="utf-8")
        return {"path":str(folder)}

def serial_loop(viewer,port,baud,stop):
    import serial
    while not stop.is_set():
        try:
            sp=serial.Serial(port=None,baudrate=baud,timeout=.25)
            sp.dtr=False;sp.rts=False;sp.port=port;sp.open()
            with sp:
                viewer.connection(True,port+" connected; waiting for frame")
                parser=Parser();buf=b""
                while not stop.is_set():
                    buf+=sp.read(max(1,min(sp.in_waiting,8192)))
                    while b"\n" in buf:
                        line,buf=buf.split(b"\n",1);s=line.decode("ascii",errors="replace").strip()
                        if s.startswith(("EDGE_MODEL","EDGE_GOLDEN","EDGE_ERROR","EDGE_ARENA","LOCAL_ERROR")):
                            print(s,flush=True);viewer.diagnostic(s)
                        f=parser.feed(s)
                        if f:viewer.publish(f)
                    if len(buf)>16384:buf=b"";parser=Parser()
        except (serial.SerialException,OSError) as e:
            viewer.connection(False,str(e)+" — close any other serial viewer/monitor");stop.wait(2)

PAGE=r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Embedded Visual Inspection</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#10171f;color:#edf3f7;font:15px system-ui,Segoe UI,sans-serif}
main{max-width:1470px;margin:auto;padding:20px 24px}header{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-bottom:18px}h1{font-size:25px;letter-spacing:-.5px;margin:0 0 5px}h2{font-size:17px;margin:0 0 12px}p{margin:0}.muted{color:#a6b8c7;font-size:13px}.status{font-size:13px;padding:8px 12px;border-radius:7px;border:1px solid #425466;max-width:45%;overflow-wrap:anywhere}.good{color:#67e3af}.warn{color:#ffc46d}.bad{color:#ff9191}.layout{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,1fr);gap:16px;align-items:start}.card{background:#192633;border:1px solid #324354;border-radius:12px;padding:16px;min-width:0}.camera{position:relative;aspect-ratio:4/3;background:#080d12;border-radius:7px;overflow:hidden;display:grid;place-items:center}.camera img{width:100%;height:100%;object-fit:contain}.roi{position:absolute;left:12.5%;width:75%;top:0;bottom:0;border:2px solid #53d3a5;pointer-events:none}.frameinfo{display:flex;justify-content:space-between;align-items:center;gap:10px;margin-top:10px}.metrics{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:16px 0}.metric{background:#12202c;padding:12px;border-radius:7px}.metric strong{display:block;font-size:22px;margin-top:4px;line-height:1.2;font-variant-numeric:tabular-nums}.controls{display:flex;align-items:center;gap:10px;flex-wrap:wrap}button{border:1px solid #487f9e;border-radius:6px;color:white;padding:9px 14px;background:#196f98;font:600 14px system-ui;cursor:pointer}button:disabled{opacity:.4;cursor:default}.input-result{display:grid;grid-template-columns:minmax(108px, .64fr) 1fr;gap:14px;align-items:start;margin-bottom:14px}.input{width:100%;aspect-ratio:1;object-fit:contain;background:#0b141d;border-radius:7px;image-rendering:pixelated}.result{display:flex;flex-direction:column;gap:7px}.decision{font-size:24px;font-weight:650;letter-spacing:-.4px;overflow-wrap:anywhere}.confidence{font-size:27px;font-weight:600;font-variant-numeric:tabular-nums}#candidate{line-height:1.35}.sectionhead{display:flex;align-items:center;justify-content:space-between;border-top:1px solid #42505d;padding-top:12px;margin-bottom:8px}.sectionhead h2{margin:0}.scoregrid{display:grid;grid-template-columns:1fr;gap:3px}.score{display:grid;grid-template-columns:minmax(0,1fr) minmax(65px,.4fr) 48px;gap:8px;align-items:center;padding:3px 5px;font-size:12px;line-height:1.25;border-radius:4px}.score.top{background:#274653;color:#a2f1d1}.score .track{height:6px;background:#334657;border-radius:4px;overflow:hidden}.fill{height:100%;background:#77a6b8;border-radius:4px}.score.top .fill{background:#6ae1b3}.num{text-align:right;font-variant-numeric:tabular-nums}#message{min-height:18px;overflow-wrap:anywhere}#placeholder{position:absolute;color:#9ab0bf}.foot{margin-top:12px;line-height:1.5}.error{margin:10px 0;color:#ff9191;overflow-wrap:anywhere}.hidden{display:none!important}@media(max-width:850px){main{padding:14px}.layout{grid-template-columns:1fr}header{align-items:flex-start}.status{max-width:50%}}
</style></head><body><main>
<header><div><h1>Embedded Visual Inspection</h1><p id="subtitle" class="muted">ESP32-S3 · INT8 CNN</p></div><div id="status" class="status">Waiting for camera</div></header>
<div class="layout">
<section class="card"><h2>Live ESP32 camera</h2><div class="camera"><span id="placeholder">Waiting for USB frames</span><img id="photo" class="hidden" alt="ESP32 camera"><div class="roi"></div></div>
<div class="frameinfo"><small id="frame" class="muted">No frame</small><small class="muted">640 × 480 VGA</small></div>
<div class="metrics"><div class="metric"><span class="muted">CNN inference</span><strong id="inference">—</strong></div><div class="metric"><span class="muted">Total processing</span><strong id="total">—</strong></div><div class="metric"><span class="muted">JPEG decoding</span><strong id="decode">—</strong></div><div class="metric"><span class="muted">Preprocessing</span><strong id="pre">—</strong></div></div>
<div class="controls"><button id="save" disabled>Save inspection result</button><span class="muted" id="message"></span></div>
<p class="muted foot" id="model">Model information loading</p><p class="muted foot" id="golden"></p><p class="error" id="error"></p>
</section>
<section class="card"><h2 id="inputTitle">CNN input and classification</h2><div class="input-result"><div><img id="crop" class="input" alt="96 × 96 crop preview"><small id="cropLabel" class="muted">96 × 96 input preview</small></div><div class="result"><span class="muted" id="decisionLabel">Device decision</span><div id="decision" class="decision">Waiting</div><p id="candidate" class="muted"></p><span id="conf" class="confidence">—</span><span class="muted">Top-1 confidence</span></div></div>
<div class="sectionhead"><h2>Class scores</h2><small id="count" class="muted">Classes</small></div><div class="scoregrid" id="scores"></div>
</section></div></main>
<script>
const $=id=>document.getElementById(id);
let current=null,last=null,labels=[],lastSaved=null,busy=false;
const txt=(id,v)=>$(id).textContent=v;
const fmt=v=>typeof v==="number"?v.toFixed(2)+" ms":"—";
function buildRows(scores,top){
 const container=$("scores");container.replaceChildren();
 const ordered=[...labels].sort((a,b)=>(scores[b.id]??-1)-(scores[a.id]??-1));
 for(const l of ordered){const v=scores[l.id],r=document.createElement("div");r.className="score"+(l.id===top?" top":"");
 const name=document.createElement("span");name.textContent=l.name;
 const track=document.createElement("div");track.className="track";const fill=document.createElement("div");fill.className="fill";fill.style.width=(typeof v==="number"?Math.max(0,Math.min(v,100)):0)+"%";track.append(fill);
 const num=document.createElement("span");num.className="num";num.textContent=typeof v==="number"?v.toFixed(1)+"%":"—";
 r.append(name,track,num);container.append(r);}
}
function render(s){last=s;labels=s.labels;txt("subtitle","ESP32-S3 · "+s.mode+" · "+labels.length+"-class INT8 CNN");txt("inputTitle",s.mode+" input and classification");txt("cropLabel",s.mode==="Color-aware"?"96 × 96 RGB crop · 3 derived features":"96 × 96 grayscale input");const f=s.frame;
 const age=f?Date.now()/1000-f.received:Infinity;
 const valid=!!(s.connected&&!s.error&&f&&f.valid&&age<12);
 txt("status",s.status+(f?" · "+Math.max(0,Math.round(age))+" s ago":""));
 $("status").className="status "+(valid?"good":s.error?"bad":"warn");
 txt("model","Model "+(s.model_bytes/1000).toFixed(1)+" kB · "+s.parameters.toLocaleString()+" parameters");
 txt("golden",s.golden?(s.golden.endsWith("PASS")?"Golden-vector verification: PASS":s.golden):"");
 txt("error",s.error||((f&&!f.valid)?"Expected all model class scores and timing fields. Check that the final firmware is flashed.":""));
 if(f&&f.id!==current?.id&&f.jpeg){$("photo").src="data:image/jpeg;base64,"+f.jpeg;$("photo").classList.remove("hidden");$("placeholder").classList.add("hidden");$("crop").src="data:image/png;base64,"+f.crop;}
 current=f;
 txt("frame",f?"Frame "+f.seq+" · "+f.size+" JPEG bytes":"No frame");
 if(valid){const sorted=Object.entries(f.scores).sort((a,b)=>b[1]-a[1]);const top=sorted[0][0],name=labels.find(x=>x.id===top)?.name||top,unc=f.prediction.startsWith("UNCERTAIN");
 const acceptedName=labels.find(x=>x.id===f.prediction)?.name||f.prediction;
 txt("decision",unc?"Uncertain":acceptedName);$("decision").className="decision "+(unc?"warn":"good");txt("decisionLabel",unc?"Below acceptance criteria":"Device classification");txt("candidate",unc?"Top candidate: "+name:"");txt("conf",sorted[0][1].toFixed(1)+"%");buildRows(f.scores,top);
 txt("inference",fmt(f.times["CNN inference"]));txt("total",fmt(f.times["Total processing"]));txt("decode",fmt(f.times["JPEG decode"]));txt("pre",fmt(f.times["Preprocessing"]));txt("count",labels.length+" / "+labels.length+" live scores");
 }else{txt("decision",f&&age>=12?"Frame stale":"Waiting");$("decision").className="decision warn";txt("candidate","Waiting for valid device inference");txt("decisionLabel","Device decision");txt("conf","—");buildRows({},null);for(const id of ["inference","total","decode","pre"])txt(id,"—");txt("count",labels.length+" classes");}
 $("save").disabled=!valid||busy||current.id===lastSaved;
}
async function poll(){try{const since=current?.id||0;const r=await fetch("/state?since="+since,{cache:"no-store"});if(!r.ok)throw Error(r.status);render(await r.json());}catch(e){txt("status","Dashboard disconnected");$("status").className="status bad";$("save").disabled=true;txt("decision","Disconnected");$("decision").className="decision bad";txt("candidate","");txt("conf","—");buildRows({},null);for(const id of ["inference","total","decode","pre"])txt(id,"—");}finally{setTimeout(poll,350);}}
$("save").onclick=async()=>{if(!current||busy)return;busy=true;const id=current.id;$("save").disabled=true;
 try{const res=await fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({frame_id:id})});const r=await res.json();if(!res.ok)throw Error(r.error);lastSaved=id;txt("message","Saved frame "+id+" to inspection_results.");}
 catch(e){txt("message",e.message)}finally{busy=false;}};
poll();
</script></body></html>"""

def handler_for(viewer):
    from urllib.parse import urlsplit,parse_qs
    class Handler(BaseHTTPRequestHandler):
        def reply(self,payload,status=200,html=False):
            raw=PAGE.encode("utf-8") if html else json.dumps(payload).encode("utf-8")
            self.send_response(status);self.send_header("Content-Type","text/html; charset=utf-8" if html else "application/json")
            self.send_header("Content-Length",str(len(raw)));self.send_header("Cache-Control","no-store");self.end_headers()
            try:self.wfile.write(raw)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_GET(self):
            path=urlsplit(self.path)
            if path.path=="/":self.reply(None,html=True)
            elif path.path=="/state":
                try:since=int(parse_qs(path.query).get("since",["0"])[0])
                except ValueError:since=0
                self.reply(viewer.snapshot(since))
            else:self.reply({"error":"Not found"},404)
        def do_POST(self):
            try:
                if self.path!="/save":return self.reply({"error":"Not found"},404)
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<1024:raise ValueError("Invalid request")
                self.reply(viewer.save(int(json.loads(self.rfile.read(n))["frame_id"])))
            except Exception as e:self.reply({"error":str(e)},400)
        def log_message(self,*args):pass
    return Handler

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port",default="COM3");ap.add_argument("--baud",type=int,default=115200)
    ap.add_argument("--http-port",type=int,default=8768);ap.add_argument("--artifacts",type=Path,required=True)
    ap.add_argument("--output",type=Path,default=Path.home()/"Downloads"/"inspection_results")
    a=ap.parse_args();import serial
    info=json.loads((a.artifacts/"model_info.json").read_text(encoding="utf-8-sig"));info["artifact_name"]=a.artifacts.name
    viewer=Viewer(info,(a.output/a.artifacts.name).resolve());stop=threading.Event()
    srv=ThreadingHTTPServer(("127.0.0.1",a.http_port),handler_for(viewer))
    threading.Thread(target=serial_loop,args=(viewer,a.port,a.baud,stop),daemon=True).start()
    url=f"http://127.0.0.1:{a.http_port}/"
    print("Expected model:",len(info["labels"]),"classes,",info["model_bytes"],"bytes","\nOpen",url,"\nSave results to",viewer.output,"\nCtrl+C to stop",flush=True);webbrowser.open(url)
    try:srv.serve_forever()
    except KeyboardInterrupt:pass
    finally:stop.set();srv.server_close()
if __name__=="__main__":main()
