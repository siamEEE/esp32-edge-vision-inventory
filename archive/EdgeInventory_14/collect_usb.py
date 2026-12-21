"""Capture real ESP32 JPEG frames over existing serial protocol; no new firmware needed.
After flashing v3 the same viewer displays actual ESP32 CNN scores.
"""
import argparse,base64,csv,hashlib,json,re,threading,time,webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from common import CLASS_CONFIG, SPLITS, preprocess, png_preview

ALL_LABELS={r[0] for v in CLASS_CONFIG.values() for r in v}
class Parser:
    def __init__(self): self.f=None
    def feed(self,line):
        line=line.strip()
        if line.startswith("LOCAL_BEGIN "):
            self.f=None
            try:
                _,seq,n=line.split()
                n=int(n)
                if 4<=n<=1_000_000:
                    self.f=dict(seq=int(seq),size=n,raw=bytearray(),scores={},times={},prediction=None,v3=False,started=time.perf_counter())
            except ValueError: pass
            return
        f=self.f
        if f is None:return
        if line.startswith("LOCAL_JPEG "):
            try:
                f["raw"].extend(bytes.fromhex(line.split(" ",1)[1]))
                if len(f["raw"])>f["size"]: self.f=None
            except ValueError:self.f=None
        elif line.startswith("LOCAL_END "):
            self.f=None
            if line!=f"LOCAL_END {f['seq']}" or len(f["raw"])!=f["size"] or f["raw"][:2]!=b"\xff\xd8":return
            f["raw"]=bytes(f["raw"])
            f["rx_ms"]=round((time.perf_counter()-f.pop("started"))*1000,2)
            return f
        elif line=="EDGE_V3":
            f["v3"]=True
        elif line.startswith("Prediction:"):
            f["prediction"]=line.split(":",1)[1].strip()
        else:
            m=re.fullmatch(r"(.+?)\s*:\s*([\d.]+)%",line)
            if m: f["scores"][m[1]]=float(m[2])
            m=re.fullmatch(r"(JPEG decode|Preprocessing|CNN inference|Total processing):\s*([\d.]+)\s*ms",line)
            if m:f["times"][m[1]]=float(m[2])

class Store:
    def __init__(self,root):
        self.root=root;root.mkdir(parents=True,exist_ok=True)
        self.lock=threading.Lock(); self.latest=None;self.frames={};self.i=0
        self.status="Waiting for ESP32"; self.saved=set();self.hashes={};self.sessions={};self.counts={};self.final_test={}
        for split in SPLITS:
            for p in (root/split).rglob("*.jpg"):
                parts=p.relative_to(root).parts
                if len(parts)!=4 or parts[1] not in ALL_LABELS:continue
                _,label,session,_=parts
                countkey=(split,label)
                prior=self.sessions.get(session)
                if prior and prior!=split:raise ValueError(f"Session {session} reused in different splits")
                self.sessions[session]=split
                self.hashes[hashlib.sha256(p.read_bytes()).hexdigest()]=(split,label)
                self.counts[countkey]=self.counts.get(countkey,0)+1
                if split=="test" and session=="test_b":self.final_test[label]=self.final_test.get(label,0)+1
    def set_status(self,status):
        with self.lock:self.status=status
    def publish(self,f):
        try: crop=png_preview(preprocess(f["raw"]))
        except Exception as e:self.set_status(f"Invalid frame: {e}");return
        with self.lock:
            self.i+=1;f.update(id=self.i,received=time.time(),crop=base64.b64encode(crop).decode())
            self.latest=f;self.frames[self.i]=f
            while len(self.frames)>30:self.frames.pop(next(iter(self.frames)))
            self.status="USB connected"
    def snapshot(self):
        with self.lock:
            f=self.latest
            counts={s:{k:self.counts.get((s,k),0) for k in sorted(ALL_LABELS)} for s in SPLITS}
            fresh={k:self.final_test.get(k,0) for k in sorted(ALL_LABELS)}
            if not f:return dict(status=self.status,frame=None,counts=counts,fresh_test=fresh)
            return dict(status=self.status,counts=counts,fresh_test=fresh,frame={**{k:v for k,v in f.items() if k!="raw"},"jpeg":base64.b64encode(f["raw"]).decode()})
    def save(self,payload):
        split,label,session=str(payload["split"]),str(payload["label"]),str(payload["session"]).strip()
        if split not in SPLITS or label not in ALL_LABELS or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}",session):
            raise ValueError("Choose split, class and a session ID (letters/numbers/underscore)")
        with self.lock:
            f=self.frames.get(int(payload["frame_id"]))
            if f is None or time.time()-f["received"]>30:raise ValueError("Frame expired; wait for fresh camera frame")
            mode=payload.get("mode","dataset")
            if mode not in ("dataset","evaluation"):raise ValueError("Invalid save mode")
            if mode=="evaluation" and (not f["v3"] or not f["prediction"] or label not in f["scores"]):
                raise ValueError("Evaluation requires selected class to be in the running ESP32 model")
            key=(mode,f["id"])
            if key in self.saved:raise ValueError("Frame already saved; wait for a new frame")
            digest=hashlib.sha256(f["raw"]).hexdigest()
            if mode=="dataset":
                if self.sessions.get(session,split)!=split:raise ValueError("Session already used in another split")
                if digest in self.hashes:raise ValueError("Identical JPEG already in dataset; capture a new view")
                folder=self.root/split/label/session
            else:folder=self.root.parent/"live_evaluation"/session/label
            folder.mkdir(parents=True,exist_ok=True)
            p=folder/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+f"_seq{f['seq']}.jpg")
            p.write_bytes(f["raw"])
            self.saved.add(key)
            if mode=="dataset":
                self.sessions[session]=split;self.hashes[digest]=(split,label)
                self.counts[(split,label)]=self.counts.get((split,label),0)+1
                if split=="test" and session=="test_b":self.final_test[label]=self.final_test.get(label,0)+1
            else:
                csvpath=self.root.parent/"live_evaluation"/"results.csv"
                row=dict(timestamp=datetime.now().isoformat(),session=session,expected=label,prediction=f["prediction"],
                         correct=(f["prediction"]==label),frame=f["seq"],inference_ms=f["times"].get("CNN inference"),
                         total_processing_ms=f["times"].get("Total processing"),scores=json.dumps(f["scores"]),file=str(p))
                with csvpath.open("a",newline="",encoding="utf-8") as out:
                    w=csv.DictWriter(out,fieldnames=list(row))
                    if out.tell()==0:w.writeheader()
                    w.writerow(row)
            print("SAVED",p,flush=True)
            return {"path":str(p),"label":label,"count":self.final_test.get(label,0) if split=="test" and session=="test_b" else self.counts.get((split,label),0),"prediction":f["prediction"]}

def serial_loop(store,port,baud,stop):
    import serial
    while not stop.is_set():
        try:
            sp=serial.Serial(port=None,baudrate=baud,timeout=.25)
            sp.dtr=False;sp.rts=False;sp.port=port;sp.open()
            with sp:
                store.set_status(port+" connected; waiting for frame");p=Parser();buf=b""
                while not stop.is_set():
                    buf+=sp.read(max(1,min(sp.in_waiting,8192)))
                    while b"\n" in buf:
                        line,buf=buf.split(b"\n",1);s=line.decode("ascii",errors="replace")
                        if s.startswith("LOCAL_ERROR"):store.set_status(s)
                        if s.startswith(("EDGE_MODEL","EDGE_GOLDEN","EDGE_ERROR","EDGE_ARENA")):print(s,flush=True)
                        f=p.feed(s)
                        if f:store.publish(f)
                    if len(buf)>16384:buf=b"";p=Parser()
        except (serial.SerialException,OSError) as e:
            store.set_status(str(e)+" — close YOLO viewer/IDF monitor");stop.wait(2)

PAGE=r"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Edge inventory dataset</title><style>
*{box-sizing:border-box}body{margin:0 auto;max-width:1400px;padding:20px;background:#111921;color:#ecf0f4;font:16px system-ui}h1{font-size:26px;margin:0}h2{font-size:18px}p,small{color:#adc0cf}.panels{display:grid;grid-template-columns:1.4fr 1fr;gap:16px}.card{background:#1b2835;border:1px solid #344859;border-radius:12px;padding:16px}.camera{position:relative;aspect-ratio:4/3;background:#0b1116;overflow:hidden}.camera img{width:100%;height:100%;object-fit:contain}.roi{position:absolute;left:12.5%;width:75%;height:100%;border:3px solid #49d8a6;pointer-events:none}.crop{width:min(100%,384px);aspect-ratio:1;background:#091115;display:block;margin:auto;image-rendering:pixelated}button,select,input{font:inherit;color:#fff;background:#25394b;border:1px solid #566b7c;border-radius:6px;padding:10px}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}.primary{background:#177db3;font-weight:bold}.row{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0;align-items:center}.field{display:grid;gap:5px;flex:1;min-width:140px}label{font-size:13px;color:#a9bdca}select,input{width:100%}#message{min-height:22px;color:#8be8be;overflow-wrap:anywhere}.warn{color:#ffc875}table{width:100%;border-collapse:collapse;font-size:13px}td,th{padding:6px;text-align:left;border-bottom:1px solid #38485a}.score{display:flex;justify-content:space-between;font-size:14px}@media(max-width:800px){.panels{grid-template-columns:1fr}}
</style></head><body><h1>Edge inventory inspection</h1><p id="status">Waiting for camera</p>
<div class="panels"><section class="card"><h2>ESP32 camera</h2><div class="camera"><img id="photo"><div class="roi"></div></div><small id="frame"></small>
<div class="row"><div class="field"><label>Class / expected state</label><select id="label"></select></div><div class="field"><label>Capture split</label><select id="split"><option>train</option><option>val</option><option>test</option></select></div><div class="field"><label>Session ID</label><input id="session" value="train_b"></div></div>
<p id="hint"></p><small id="selectedProgress"></small><div class="row"><button class="primary" id="save" disabled>Save current image</button><button id="burst" disabled>Capture 3 fresh frames</button><button id="cancel" disabled>Stop burst</button><button id="eval" disabled>Record live CNN test</button></div><small>For each burst, slightly reposition the item between frames. Do not move the board until burst is complete. Rebuild/reposition before validation and test sessions.</small>
<p id="message"></p></section><section class="card"><h2>Exact input geometry · 96 × 96 grayscale</h2><img id="crop" class="crop"><p>Keep the complete item or assembly inside the green square. Small components should be much closer to the camera.</p><small id="modelnote"></small><div id="prediction" class="warn">Capture mode — old firmware predictions are ignored.</div><div id="scores"></div><small id="timing"></small></section></div>
<section class="card" style="margin-top:16px"><h2>Dataset progress</h2><p id="progressSummary">Loading saved counts...</p><small>Targets per class: 20 training, 5 validation, 5 fresh test. Previous train/val images count. Only test_b counts toward final testing; old test_a remains untouched.</small><table><thead><tr><th>Class</th><th>Train / 20</th><th>Val / 5</th><th>Fresh test / 5</th></tr></thead><tbody id="counts"></tbody></table></section>
<script>
const $=id=>document.getElementById(id);
let cfg=[],frame=null,saving=false,burst=null,lastSaved=null,lastState=null;
const targets=[20,5,5];
function countsOf(s,k){return [s.counts.train[k]||0,s.counts.val[k]||0,s.fresh_test[k]||0]}
function selectedProgress(){if(lastState){let n=countsOf(lastState,$("label").value);txt("selectedProgress","Selected class: train "+n[0]+"/20 · val "+n[1]+"/5 · fresh test "+n[2]+"/5")}}
function txt(id,s){$(id).textContent=s}
function selection(){return {label:$("label").value,split:$("split").value,session:$("session").value}}
function buttons(){let fresh=frame&&Date.now()/1000-frame.received<20&&frame.id!==lastSaved;$("save").disabled=!fresh||saving||!!burst;$("burst").disabled=!fresh||saving||!!burst;$("cancel").disabled=!burst;$("eval").disabled=saving||!!burst||!fresh||!frame?.v3||!frame?.prediction||!Object.prototype.hasOwnProperty.call(frame?.scores||{},$("label").value);for(let id of ["label","split","session"])$(id).disabled=!!burst}
async function save(f,sel,mode){if(saving)return false;saving=true;buttons();try{let res=await fetch("/save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({...sel,frame_id:f.id,mode:mode})});let r=await res.json();if(!res.ok)throw Error(r.error);lastSaved=f.id;txt("message",mode==="evaluation"?"Saved device evaluation: "+r.prediction:"Saved "+r.label+" · "+r.count+" in "+sel.split);return true}catch(e){txt("message",e.message);return false}finally{saving=false;buttons()}}
function hint(){let r=cfg.find(r=>r[0]===$("label").value);txt("hint",r?r[2]:"");selectedProgress();buttons()}
function render(s){lastState=s;txt("status",s.status+(s.frame?" · last frame "+Math.round(Date.now()/1000-s.frame.received)+" s ago":""));if(s.frame&&s.frame.id!==frame?.id){frame=s.frame;$("photo").src="data:image/jpeg;base64,"+frame.jpeg;$("crop").src="data:image/png;base64,"+frame.crop;txt("frame","Frame "+frame.seq+" · "+frame.size+" bytes");
txt("modelnote",frame.v3?"Running ESP32 model: "+Object.keys(frame.scores).length+" classes. Captured labels do not depend on predictions.":"");
txt("prediction",frame.v3?(frame.prediction||"Waiting for ESP32 result"):"Capture mode — old firmware predictions are ignored.");
$("scores").replaceChildren();if(frame.v3){for(let [k,v] of Object.entries(frame.scores).sort((a,b)=>b[1]-a[1])){let r=document.createElement("div");r.className="score";let l=document.createElement("span"),n=document.createElement("span");l.textContent=k;n.textContent=v.toFixed(1)+"%";r.append(l,n);$("scores").append(r)}}
txt("timing",frame.v3?Object.entries(frame.times).map(([k,v])=>k+": "+v+" ms").join(" | "):"")}
let total=0,goal=cfg.length*30,done=0;
$("counts").replaceChildren();for(let r of cfg){let tr=document.createElement("tr"),n=countsOf(s,r[0]);
total+=n.reduce((a,v,i)=>a+Math.min(v,targets[i]),0);
if(n.every((v,i)=>v>=targets[i]))done++;
let label=document.createElement("td");label.textContent=r[1];tr.append(label);
for(let i=0;i<3;i++){let td=document.createElement("td");td.textContent=n[i]+" / "+targets[i];td.style.color=n[i]>=targets[i]?"#8be8be":"";tr.append(td)}$("counts").append(tr)}
txt("progressSummary",done+" / "+cfg.length+" classes complete · "+total+" / "+goal+" target images · "+(goal-total)+" remaining");selectedProgress()}
async function poll(){try{let r=await fetch("/state",{cache:"no-store"});render(await r.json());if(burst&&frame&&frame.id!==burst.last&&Date.now()/1000-frame.received<20){let b=burst;b.last=frame.id;let ok=await save(frame,b.sel,"dataset");if(burst===b){if(ok){b.remaining--;txt("message","Burst: "+b.remaining+" remaining");if(b.remaining===0)burst=null}else burst=null}}}catch(e){txt("status","Viewer disconnected: "+e.message)}finally{buttons();setTimeout(poll,400)}}
$("label").onchange=hint;$("split").onchange=()=>{$("session").value=$("split").value+"_b"};
$("save").onclick=()=>save(frame,selection(),"dataset");$("burst").onclick=()=>{burst={sel:selection(),remaining:3,last:lastSaved};buttons()};$("cancel").onclick=()=>{burst=null;buttons()};$("eval").onclick=()=>save(frame,selection(),"evaluation");
fetch("/classes").then(r=>r.json()).then(c=>{cfg=[...c.circuits,...c.components];
for(let [key,name] of [["circuits","Circuit verification"],["components","Components and inspection states"]]){
let g=document.createElement("optgroup");g.label=name;for(let r of c[key]){let o=document.createElement("option");o.value=r[0];o.textContent=r[1];g.append(o)}$("label").append(g)}
$("label").value="EMPTY_BREADBOARD";hint();poll()}).catch(e=>txt("status",e.message));
</script></body></html>"""

def handler_for(store):
    class Handler(BaseHTTPRequestHandler):
        def reply(self,obj,status=200,html=False):
            raw=PAGE.encode() if html else json.dumps(obj).encode()
            self.send_response(status);self.send_header("Content-Type","text/html; charset=utf-8" if html else "application/json");self.send_header("Content-Length",str(len(raw)));self.send_header("Cache-Control","no-store");self.end_headers()
            try:self.wfile.write(raw)
            except (BrokenPipeError,ConnectionResetError):pass
        def do_GET(self):
            if self.path=="/":self.reply(None,html=True)
            elif self.path=="/state":self.reply(store.snapshot())
            elif self.path=="/classes":self.reply(CLASS_CONFIG)
            else:self.reply({"error":"Not found"},404)
        def do_POST(self):
            try:
                if self.path!="/save":return self.reply({"error":"Not found"},404)
                n=int(self.headers.get("Content-Length","0"))
                if not 0<n<16384:raise ValueError("Invalid request")
                self.reply(store.save(json.loads(self.rfile.read(n))))
            except Exception as e:self.reply({"error":str(e)},400)
        def log_message(self,*args):pass
    return Handler

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--port",default="COM3");ap.add_argument("--baud",type=int,default=115200)
    ap.add_argument("--data",type=Path,default=Path("dataset_v3"));ap.add_argument("--http-port",type=int,default=8768)
    a=ap.parse_args();import serial
    store=Store(a.data.resolve());stop=threading.Event()
    srv=ThreadingHTTPServer(("127.0.0.1",a.http_port),handler_for(store))
    threading.Thread(target=serial_loop,args=(store,a.port,a.baud,stop),daemon=True).start()
    url=f"http://127.0.0.1:{a.http_port}/";print("Dataset:",store.root,"\nOpen",url,"| Ctrl+C to stop",flush=True);webbrowser.open(url)
    try:srv.serve_forever()
    except KeyboardInterrupt:pass
    finally:stop.set();srv.server_close()
if __name__=="__main__":main()
