"""A small local browser UI for trying BlindSpot with Ollama."""

from __future__ import annotations

import json
import mimetypes
import os
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from blindspot.core.family import list_families
from blindspot.core.generate import GenerateConfig, generate
from blindspot.eval.runner import run_eval
from blindspot.models import make_model
from blindspot.report.build import build_report

PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>BlindSpot</title><style>
*{box-sizing:border-box}body{font:16px system-ui,sans-serif;background:#f4f6f8;color:#18212b;margin:0}
main{max-width:760px;margin:48px auto;padding:0 20px}h1{margin-bottom:4px}p{color:#526170;line-height:1.5}
section{background:white;border:1px solid #dce2e8;border-radius:12px;padding:22px;margin:22px 0}
label{display:block;font-weight:600;margin:14px 0 6px}input,select{font:inherit;padding:10px;width:100%;border:1px solid #bbc5cf;border-radius:7px}
button{font:inherit;font-weight:650;background:#1769aa;color:white;border:0;border-radius:7px;padding:11px 18px;margin-top:18px;cursor:pointer}
button:disabled{opacity:.55;cursor:wait}#status{padding:10px 12px;border-radius:7px;background:#eef3f7}#output{white-space:pre-wrap}
a{color:#1769aa}.muted{font-size:14px;color:#657382}
</style></head><body><main><h1>BlindSpot</h1><p>Generate visual tasks and try a local vision model through Ollama.</p>
<section><h2>Local model</h2><div id="status">Checking Ollama…</div>
<label for="model">Vision model</label><select id="model"><option value="">Checking installed models…</option></select>
<p class="muted">Choose a vision-capable model such as llava or qwen2.5vl. Pull one with <code>ollama pull MODEL</code> if the list is empty.</p></section>
<section><h2>Run a quick test</h2><p>Creates a small task set, evaluates the selected Ollama model, and builds an HTML report.</p>
<label for="scenes">Scenes per family</label><input id="scenes" type="number" min="1" max="6" value="1">
<button id="run">Generate and evaluate</button><p id="output"></p></section>
<section><h2>Included task families</h2><p>gauges · charts · tables · shelves · gridmaps · diagrams</p></section>
</main><script>
const statusEl=document.querySelector('#status'), modelEl=document.querySelector('#model'), runEl=document.querySelector('#run'), out=document.querySelector('#output');
async function refresh(){try{const r=await fetch('/api/status');const d=await r.json();statusEl.textContent=d.available?`Ollama connected at ${d.host} · ${d.models.length} model(s) found`:`Ollama unavailable at ${d.host}. Start the Ollama app, then refresh this page.`;modelEl.innerHTML='';for(const m of d.models){const o=document.createElement('option');o.value=m;o.textContent=m;modelEl.append(o)}if(!d.models.length){const o=document.createElement('option');o.value='';o.textContent='No models found';modelEl.append(o)}runEl.disabled=!d.models.length}catch(e){statusEl.textContent='Could not check Ollama: '+e;runEl.disabled=true}}
runEl.addEventListener('click',async()=>{runEl.disabled=true;out.textContent='Generating tasks and running the local model…';try{const r=await fetch('/api/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:modelEl.value,scenes:Number(document.querySelector('#scenes').value)})});const d=await r.json();if(!r.ok)throw Error(d.error||'Run failed');out.replaceChildren();const status=document.createElement('span');status.textContent=d.warning?'Report generated with an evaluation issue: '+d.warning:'Finished.';const link=document.createElement('a');link.href=d.report_url;link.target='_blank';link.textContent='Open report';out.append(status,document.createElement('br'),link,document.createElement('br'),document.createTextNode('Run files: '+d.run_dir),document.createElement('br'),document.createTextNode(d.summary||''))}catch(e){out.textContent='Run failed: '+e.message}finally{runEl.disabled=false}});refresh();
</script></body></html>'''


def ollama_status() -> dict:
    host = (os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    try:
        with urlopen(f"{host}/api/tags", timeout=2) as response:
            payload = json.loads(response.read().decode("utf-8"))
        models = [item["name"] for item in payload.get("models", []) if item.get("name")]
        return {"available": True, "host": host, "models": models}
    except (URLError, TimeoutError, OSError, ValueError):
        return {"available": False, "host": host, "models": []}


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, data: dict) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/status":
            self._json(200, ollama_status())
        elif self.path.startswith("/runs/"):
            base = (Path.cwd() / "runs").resolve()
            target = (base / self.path.removeprefix("/runs/")).resolve()
            if base not in target.parents or not target.is_file():
                self.send_error(404)
                return
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        if self.path != "/api/run":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            scenes = int(body.get("scenes", 1))
            model_name = str(body.get("model", ""))
            if not 1 <= scenes <= 6:
                raise ValueError("Scenes must be between 1 and 6")
            if model_name not in ollama_status()["models"]:
                raise ValueError("Choose an installed Ollama model and make sure Ollama is running")
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            run_dir = Path("runs") / f"ui-{stamp}"
            generate(GenerateConfig(families=[f.name for f in list_families()], n_scenes=scenes, seed=0), run_dir)
            # Make the generated scene data immediately reportable, even if a
            # fatal model error interrupts evaluation before any answer is saved.
            report = build_report(run_dir)
            result_path = None
            warning = None
            try:
                result_path = run_eval(run_dir, make_model(f"ollama:{model_name}"), workers=1)
            except (Exception, SystemExit) as exc:
                warning = str(exc) or exc.__class__.__name__
            try:
                report = build_report(run_dir)
            except Exception as exc:
                warning = (warning + "; " if warning else "") + f"report refresh failed: {exc}"
            summary = (f"Evaluation results: {result_path.as_posix()}" if result_path
                       else "No evaluation result file was completed.")
            self._json(200, {"run_dir": run_dir.as_posix(), "report_url": "/" + report.as_posix(),
                             "summary": summary, "warning": warning})
        except Exception as exc:
            self._json(400, {"error": str(exc)})

    def log_message(self, format: str, *args) -> None:
        print(f"[BlindSpot UI] {self.address_string()} - {format % args}")


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"BlindSpot UI: http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
