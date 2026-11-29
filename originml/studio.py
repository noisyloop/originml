"""Run with python -m originml.studio MODEL_DIRECTORY."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from .desktop import load_bundle
from .memory import MemoryStore
from .conversation import Conversation

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>OriginML Studio</title><style>
*{box-sizing:border-box}body{margin:0;background:#151619;color:#eee;font:16px system-ui;display:flex;height:100dvh}
aside{width:220px;background:#202125;padding:20px;overflow:auto}main{flex:1;display:flex;flex-direction:column;min-width:0}
header,form{padding:16px;border-bottom:1px solid #333}#chat{flex:1;overflow:auto;padding:24px}
article{max-width:760px;margin:12px auto;padding:14px;background:#25262b;border-radius:10px;white-space:pre-wrap;overflow-wrap:anywhere}
article.user{background:#303b50}input,button,textarea{font:inherit;color:inherit;background:#292b31;border:1px solid #555;border-radius:7px;padding:10px}
button{cursor:pointer}textarea{width:100%;resize:vertical}form{border-top:1px solid #333}small{color:#aaa}aside button{display:block;width:100%;margin:8px 0;text-align:left}label{display:block;margin:12px 0}input[type=number]{width:90px}
@media(max-width:600px){aside{width:130px;padding:8px}#chat{padding:8px}}
</style><aside><h2>OriginML</h2><small>Local studio</small><button id="new">New chat</button><div id="sessions"></div><label>Temperature <input id="temp" type="number" min="0" max="5" step=".1" value=".8"></label><label>New tokens <input id="limit" type="number" min="1" max="200" value="30"></label><label for="instructions">Custom instructions</label><textarea id="instructions" rows="5" maxlength="4000" placeholder="How should Origin respond?"></textarea><button id="saveInstructions" disabled>Save instructions</button><small id="instructionStatus"></small></aside>
<main><header>OriginML Studio · <small id="status">Ready</small></header><div id="chat"></div><form id="form"><textarea id="prompt" placeholder="Message Origin..." required></textarea><button id="send">Send</button></form></main>
<script>
const $=id=>document.getElementById(id);let session="default",busy=false;
async function api(path,data){const r=await fetch(path,data===undefined?{}:{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(data)});const j=await r.json();if(!r.ok)throw Error(j.error||"Request failed");return j}
function add(role,content){const a=document.createElement("article");a.className=role;a.textContent=role+": "+content;$("chat").append(a);a.scrollIntoView()}
async function refresh(){const rows=await api("/history?session="+encodeURIComponent(session));$("chat").replaceChildren();rows.forEach(r=>add(r.role,r.content));const names=await api("/sessions");$("sessions").replaceChildren();for(const name of new Set([session,...names])){const b=document.createElement("button");b.textContent=name;b.onclick=()=>{if(!busy){session=name;refresh().catch(showError)}};$("sessions").append(b)}}
function showError(e){$("status").textContent=e.message}
$("new").onclick=()=>{if(!busy){session="chat-"+Date.now();refresh().catch(showError)}};
$("form").onsubmit=async e=>{e.preventDefault();if(busy)return;const prompt=$("prompt").value.trim();if(!prompt)return;busy=true;$("send").disabled=true;$("status").textContent="Generating...";try{await api("/reply",{session,prompt,temperature:Number($("temp").value),max_new_tokens:Number($("limit").value)});$("prompt").value="";await refresh();$("status").textContent="Ready"}catch(e){showError(e)}finally{busy=false;$("send").disabled=false}};
$("saveInstructions").onclick=async()=>{const button=$("saveInstructions");button.disabled=true;try{await api("/instructions",{instructions:$("instructions").value});$("instructionStatus").textContent="Saved"}catch(e){$("instructionStatus").textContent=e.message}finally{button.disabled=false}};
api("/instructions").then(data=>{$("instructions").value=data.instructions;$("saveInstructions").disabled=false}).catch(showError);
refresh().catch(showError);
</script></html>"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--port",type=int,default=8765)
    args = parser.parse_args()
    model,tokenizer = load_bundle(args.model)
    with MemoryStore(Path.home()/".originml"/"memory.sqlite3") as store:
        class Handler(BaseHTTPRequestHandler):
            def respond(self,value,status=200,html=False):
                body = value.encode() if html else json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type","text/html; charset=utf-8" if html else "application/json")
                self.send_header("Content-Length",str(len(body)))
                self.send_header("X-Content-Type-Options","nosniff")
                self.end_headers()
                self.wfile.write(body)
            def valid_host(self):
                return self.headers.get("Host") in (f"127.0.0.1:{args.port}",f"localhost:{args.port}")
            def do_GET(self):
                from urllib.parse import urlsplit,parse_qs
                if not self.valid_host():
                    return self.respond({"error":"Invalid host"},403)
                url = urlsplit(self.path)
                if url.path=="/":
                    self.respond(PAGE,html=True)
                elif url.path=="/instructions":
                    self.respond({"instructions":store.get_setting("custom_instructions")})
                elif url.path=="/history":
                    self.respond(store.history(parse_qs(url.query).get("session",["default"])[0],100))
                elif url.path=="/sessions":
                    self.respond([r[0] for r in store.db.execute("SELECT DISTINCT session FROM messages ORDER BY session")])
                else:
                    self.respond({"error":"Not found"},404)
            def do_POST(self):
                if not self.valid_host() or self.headers.get("Origin") not in (f"http://127.0.0.1:{args.port}",f"http://localhost:{args.port}"):
                    return self.respond({"error":"Invalid origin"},403)
                if self.path not in ("/reply","/instructions"):
                    return self.respond({"error":"Not found"},404)
                try:
                    size = int(self.headers.get("Content-Length","0"))
                    if not 0<size<=65536 or self.headers.get_content_type()!="application/json":
                        raise ValueError("Invalid request")
                    data = json.loads(self.rfile.read(size))
                    if self.path=="/instructions":
                        value = data["instructions"]
                        if not isinstance(value,str) or len(value)>4000:
                            raise ValueError("Instructions must be text of at most 4000 characters")
                        store.set_setting("custom_instructions",value.strip())
                        return self.respond({"saved":True})
                    n,t = data["max_new_tokens"],data["temperature"]
                    if type(n) is not int or not 1<=n<=200 or not 0<=t<=5:
                        raise ValueError("Invalid generation settings")
                    answer = Conversation(model,tokenizer,store,data["session"]).reply(data["prompt"],max_new_tokens=n,temperature=t)
                    self.respond({"answer":answer})
                except Exception as exc:
                    self.respond({"error":str(exc)},400)
        with HTTPServer(("127.0.0.1",args.port),Handler) as server:
            print(f"OriginML Studio: http://127.0.0.1:{args.port}",flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass

if __name__=="__main__":
    main()
