import base64
import os
import tempfile
import time
import traceback
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
import uvicorn

from pipeline import DepthToMeshPipeline

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = None
latest_glb_bytes: bytes = b""

def get_pipeline() -> DepthToMeshPipeline:
    global pipeline
    if pipeline is None:
        pipeline = DepthToMeshPipeline()
    return pipeline

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Depth -> Trimesh -> 3D Studio</title>
  <script type="module" src="https://googleapis.com"></script>
  <style>
    * { box-sizing: border-box; }
    body { margin: 0; background: #1c1e24; color: #eee; font-family: system-ui, sans-serif; overflow: hidden; }
    #bar {
      position: absolute; top: 12px; left: 12px; right: 12px; z-index: 10;
      background: rgba(20, 22, 28, 0.94); border: 1px solid #303542;
      padding: 10px 14px; border-radius: 8px; display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
    }
    .ctrl { display: flex; align-items: center; gap: 6px; font-size: 12px; color: #cbd5e1; }
    .ctrl.dimmed { opacity: 0.42; pointer-events: none; }
    select { background: #262932; color: #eee; border: 1px solid #3b4252; border-radius: 5px; padding: 5px 8px; }
    input[type="range"] { width: 90px; accent-color: #3b82f6; }
    input[type="checkbox"] { accent-color: #3b82f6; width: 15px; height: 15px; cursor: pointer; }
    button, a.btn {
      background: #3b82f6; color: #fff; border: none; padding: 7px 12px;
      border-radius: 6px; font-weight: 600; cursor: pointer; text-decoration: none; font-size: 12px;
    }
    button:disabled { background: #475569; cursor: not-allowed; }
    a.btn.hidden { display: none; }
    a.btn.green { background: #10b981; }
    a.btn.slate { background: #334155; }
    #status { font-size: 12px; color: #94a3b8; margin-left: auto; }
    model-viewer {
      width: 100vw; height: 100vh; background-color: #1c1e24;
      --poster-color: #1c1e24;
    }
    #stages {
      position: absolute; top: 72px; left: 12px; z-index: 10;
      display: flex; flex-direction: column; gap: 10px; width: 190px;
    }
    .stage-card {
      background: rgba(20, 22, 28, 0.92); border: 1px solid #303542;
      border-radius: 8px; padding: 8px; display: none;
    }
    .stage-card.visible { display: block; }
    .stage-title { font-size: 11px; font-weight: 600; color: #94a3b8; margin-bottom: 6px; text-transform: uppercase; letter-spacing: 0.04em; }
    .stage-card img {
      width: 100%; max-height: 150px; object-fit: contain; border-radius: 4px;
      background: repeating-conic-gradient(#262932 0% 25%, #1e2028 0% 50%) 50% / 12px 12px;
    }
    #console {
      position: absolute; bottom: 0; left: 0; right: 0; height: 135px; z-index: 10;
      background: rgba(13, 15, 19, 0.94); border-top: 1px solid #303542;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
      color: #94a3b8; padding: 8px 12px; overflow-y: auto; white-space: pre-wrap;
    }
    .log-ok { color: #4ade80; }
    .log-err { color: #f87171; }
  </style>
</head>
<body>
  <div id="bar">
    <input type="file" id="fileInput" accept="image/*,.png,.jpg,.jpeg,.webp" />
    <label class="ctrl" style="cursor:pointer;">
      <input type="checkbox" id="isolateToggle" checked />
      <span>Isolate Subject</span>
    </label>
    <div id="maskerCtrl" class="ctrl">
      <label for="segModel">Masker:</label>
      <select id="segModel">
        <option value="u2netp">u2netp (4.7 MB fast)</option>
        <option value="isnet">isnet-general (176 MB sharp)</option>
      </select>
    </div>
    <div id="confCtrl" class="ctrl">
      <label for="threshSlider">Isolation Confidence:</label>
      <input type="range" id="threshSlider" min="0.05" max="0.85" step="0.05" value="0.25" />
      <span id="threshVal">0.25</span>
    </div>
    <div class="ctrl">
      <label for="depthSlider">Depth:</label>
      <input type="range" id="depthSlider" min="0.10" max="1.00" step="0.05" value="0.40" />
      <span id="depthVal">0.40</span>
    </div>
    <button id="compileBtn" disabled>Compile 3D</button>
    <a id="downloadBtn" class="btn green hidden" download="output.glb">Download .glb</a>
    <a id="extViewerBtn" class="btn slate hidden" target="_blank" rel="noopener">Open in 3DViewer.net</a>
    <span id="status">Choose an image, then click Compile 3D</span>
  </div>

  <div id="stages">
    <div id="card1" class="stage-card">
      <div class="stage-title">1. Subject Cutout</div>
      <img id="imgStage1" />
    </div>
    <div id="card2" class="stage-card">
      <div class="stage-title">2. Depth Map</div>
      <img id="imgStage2" />
    </div>
  </div>

  <model-viewer
    id="viewer"
    camera-controls
    touch-action="pan-y"
    shadow-intensity="0.8"
    exposure="1.1"
    environment-image="neutral"
    alt="Compiled 3D Asset"
  ></model-viewer>

  <div id="console">[ready] Inline 3D viewport active. Waiting for image...</div>

  <script>
    window.logMsg = function(msg, cls = '') {
      const logBox = document.getElementById('console');
      const line = document.createElement('div');
      if (cls) line.className = cls;
      line.textContent = `[${new Date().toLocaleTimeString()}] ${msg}`;
      logBox.appendChild(line);
      logBox.scrollTop = logBox.scrollHeight;
    };

    const fileInput = document.getElementById('fileInput');
    const compileBtn = document.getElementById('compileBtn');
    const downloadBtn = document.getElementById('downloadBtn');
    const extViewerBtn = document.getElementById('extViewerBtn');
    const statusEl = document.getElementById('status');
    const isolateToggle = document.getElementById('isolateToggle');
    const threshSlider = document.getElementById('threshSlider');
    const depthSlider = document.getElementById('depthSlider');
    const viewer = document.getElementById('viewer');

    isolateToggle.addEventListener('change', () => {
      const active = isolateToggle.checked;
      document.getElementById('maskerCtrl').classList.toggle('dimmed', !active);
      document.getElementById('confCtrl').classList.toggle('dimmed', !active);
    });

    threshSlider.addEventListener('input', () => {
      document.getElementById('threshVal').textContent = Number(threshSlider.value).toFixed(2);
    });
    depthSlider.addEventListener('input', () => {
      document.getElementById('depthVal').textContent = Number(depthSlider.value).toFixed(2);
    });

    fileInput.addEventListener('change', () => {
      const file = fileInput.files[0];
      compileBtn.disabled = !file;
      if (file) {
        statusEl.textContent = `Selected: ${file.name}`;
        window.logMsg(`File staged: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`);
      }
    });

    async function fileToHighQualityJpeg(file) {
      const bitmap = await createImageBitmap(file);
      const canvas = document.createElement('canvas');
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = '#808080';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();
      return new Promise((resolve, reject) => {
        canvas.toBlob(
          (blob) => (blob ? resolve(blob) : reject(new Error('Canvas JPEG conversion failed'))),
          'image/jpeg',
          0.95
        );
      });
    }

    compileBtn.addEventListener('click', async () => {
      const file = fileInput.files[0];
      if (!file) return;

      compileBtn.disabled = true;
      downloadBtn.classList.add('hidden');
      extViewerBtn.classList.add('hidden');
      statusEl.textContent = 'Preparing & uploading...';

      const isolate = isolateToggle.checked;
      const segModel = document.getElementById('segModel').value;
      const thresh = threshSlider.value;
      const depth = depthSlider.value;

      try {
        const jpegBlob = await fileToHighQualityJpeg(file);
        window.logMsg(
          `Uploading ${(jpegBlob.size / 1024).toFixed(1)} KB JPEG (isolate=${isolate}, masker=${segModel}, confidence=${thresh}, depth=${depth})...`
        );

        const form = new FormData();
        form.append('file', jpegBlob, 'input.jpg');
        form.append('isolate_subject', isolate ? 'true' : 'false');
        form.append('seg_model', segModel);
        form.append('mask_threshold', thresh);
        form.append('depth_scale', depth);

        const res = await fetch('/compile', { method: 'POST', body: form });
        const rawText = await res.text();
        let data;
        try {
          data = JSON.parse(rawText);
        } catch {
          throw new Error(`HTTP ${res.status}: ${rawText.slice(0, 140)}`);
        }

        if (!res.ok) throw new Error(data.error || 'Server error');

        data.logs.forEach(entry => window.logMsg(entry));

        if (data.stage1_b64) {
          document.getElementById('imgStage1').src = 'data:image/png;base64,' + data.stage1_b64;
          document.getElementById('card1').classList.add('visible');
        }
        if (data.stage2_b64) {
          document.getElementById('imgStage2').src = 'data:image/png;base64,' + data.stage2_b64;
          document.getElementById('card2').classList.add('visible');
        }

        const binary = Uint8Array.from(atob(data.glb_base64), c => c.charCodeAt(0));
        const blob = new Blob([binary], { type: 'model/gltf-binary' });
        const blobUrl = URL.createObjectURL(blob);

        viewer.src = blobUrl;

        downloadBtn.href = blobUrl;
        downloadBtn.classList.remove('hidden');

        const publicGlbUrl = `${window.location.origin}/latest.glb?t=${Date.now()}`;
        extViewerBtn.href = `https://3dviewer.net{encodeURIComponent(publicGlbUrl)}`;
        extViewerBtn.classList.remove('hidden');

        statusEl.textContent = 'Rendered inline (Drag to orbit, scroll to zoom)';
        window.logMsg('GLB mounted in inline <model-viewer>.', 'log-ok');
      } catch (err) {
        statusEl.textContent = 'Failed — see console below';
        window.logMsg('ERROR: ' + err.message, 'log-err');
      } finally {
        compileBtn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def index():
    return HTML_PAGE

@app.get("/latest.glb")
def get_latest_glb():
    if not latest_glb_bytes:
        return Response(status_code=404, content=b"No GLB compiled yet")
    return Response(content=latest_glb_bytes, media_type="model/gltf-binary")

@app.post("/compile")
async def compile_image(
    file: UploadFile = File(...),
    isolate_subject: str = Form("true"),
    seg_model: str = Form("u2netp"),
    mask_threshold: float = Form(0.25),
    depth_scale: float = Form(0.40),
):
    global latest_glb_bytes
    logs = []
    isolate_bool = isolate_subject.lower() == "true"
    suffix = os.path.splitext(file.filename or ".jpg")[1] or ".jpg"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        t0 = time.perf_counter()
        pipe = get_pipeline()
        result = pipe.compile_mesh(
            tmp_path,
            depth_scale=depth_scale,
            isolate_subject=isolate_bool,
            mask_threshold=mask_threshold,
            seg_model=seg_model,
        )
        mesh = result["mesh"]
        t1 = time.perf_counter()
        logs.append(
            f"Compiled in {t1 - t0:.2f}s (isolate={isolate_bool}) -> {len(mesh.vertices):,} verts, {len(mesh.faces):,} faces | Texture: {result['texture_res']}."
        )

        glb_bytes = mesh.export(file_type="glb")
        latest_glb_bytes = glb_bytes
        glb_b64 = base64.b64encode(glb_bytes).decode("ascii")
        return JSONResponse({
            "glb_base64": glb_b64,
            "stage1_b64": result["stage1_cutout_b64"],
            "stage2_b64": result["stage2_depth_b64"],
            "logs": logs,
        })
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={"error": f"{exc}\n{traceback.format_exc()}"},
        )
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
