from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, FileResponse
import os, uuid, subprocess
import numpy as np
import librosa
import soundfile as sf
import noisereduce as nr

app = FastAPI(title="Speech Preprocessing Web App")

BASE = "storage"
UP = os.path.join(BASE, "uploads")
OUT = os.path.join(BASE, "outputs")
os.makedirs(UP, exist_ok=True)
os.makedirs(OUT, exist_ok=True)

INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Speech Preprocessing</title>
  <style>
    :root{
      --bg:#0b1020;
      --card:#111a33;
      --card2:#0f1730;
      --text:#e8ecff;
      --muted:#aab4e6;
      --line:rgba(255,255,255,.10);
      --primary:#6ea8fe;
      --ok:#34d399;
      --warn:#fbbf24;
      --bad:#fb7185;
      --shadow:0 14px 40px rgba(0,0,0,.35);
      --radius:18px;
    }
    *{box-sizing:border-box}
    body{
      margin:0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      background: radial-gradient(1200px 800px at 20% 10%, #14214a 0%, var(--bg) 55%);
      color:var(--text);
    }
    .wrap{
      max-width: 980px;
      margin: 0 auto;
      padding: 22px 16px 40px;
    }
    header{
      display:flex;
      justify-content:space-between;
      align-items:flex-start;
      gap:12px;
      margin-bottom: 14px;
    }
    .title h1{
      margin:0;
      font-size: 22px;
      letter-spacing:.2px;
    }
    .title p{
      margin:6px 0 0;
      color:var(--muted);
      font-size: 13px;
      line-height: 1.4;
    }
    .badge{
      background: rgba(110,168,254,.12);
      border:1px solid rgba(110,168,254,.25);
      color: var(--primary);
      padding: 8px 10px;
      border-radius: 999px;
      font-size: 12px;
      white-space:nowrap;
    }

    .grid{
      display:grid;
      grid-template-columns: 1fr;
      gap: 14px;
    }
    @media (min-width: 900px){
      .grid{ grid-template-columns: 1.05fr .95fr; }
    }

    .card{
      background: linear-gradient(180deg, rgba(255,255,255,.06), rgba(255,255,255,.03));
      border:1px solid var(--line);
      border-radius: var(--radius);
      box-shadow: var(--shadow);
      overflow:hidden;
    }
    .card .hd{
      padding: 14px 16px;
      background: rgba(17,26,51,.55);
      border-bottom: 1px solid var(--line);
      display:flex;
      justify-content:space-between;
      align-items:center;
      gap:10px;
    }
    .card .hd .h{
      display:flex; flex-direction:column; gap:3px;
    }
    .card .hd .h b{font-size: 14px;}
    .card .hd .h span{font-size: 12px; color: var(--muted);}
    .card .bd{ padding: 14px 16px; }

    .row{ display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
    .btn{
      border:1px solid rgba(255,255,255,.14);
      background: rgba(255,255,255,.06);
      color: var(--text);
      padding: 10px 12px;
      border-radius: 12px;
      cursor:pointer;
      font-weight: 600;
      font-size: 13px;
      display:inline-flex;
      align-items:center;
      gap:8px;
      transition: transform .08s ease, background .15s ease, border-color .15s ease;
      user-select:none;
    }
    .btn:hover{ background: rgba(255,255,255,.10); border-color: rgba(255,255,255,.20); }
    .btn:active{ transform: scale(.98); }
    .btn:disabled{
      opacity:.45;
      cursor:not-allowed;
      transform:none;
    }
    .btn.primary{
      background: rgba(110,168,254,.18);
      border-color: rgba(110,168,254,.35);
    }
    .btn.ok{
      background: rgba(52,211,153,.16);
      border-color: rgba(52,211,153,.34);
    }
    .btn.warn{
      background: rgba(251,191,36,.14);
      border-color: rgba(251,191,36,.34);
    }

    .sep{ height:1px; background: var(--line); margin: 14px 0; }
    .small{ font-size: 12px; color: var(--muted); }
    .kpi{
      display:grid;
      grid-template-columns: 1fr 1fr;
      gap:10px;
      margin-top: 10px;
    }
    .kpi .box{
      background: rgba(0,0,0,.16);
      border: 1px solid var(--line);
      border-radius: 14px;
      padding: 10px 12px;
    }
    .kpi .box .t{ font-size: 11px; color: var(--muted); }
    .kpi .box .v{ font-weight: 700; margin-top:4px; font-size: 13px; }

    .status{
      display:flex;
      align-items:flex-start;
      justify-content:space-between;
      gap:10px;
      margin-top:10px;
      padding: 10px 12px;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: rgba(0,0,0,.14);
    }
    .status b{ font-size: 12px; }
    .status span{ font-size: 12px; color: var(--muted); line-height:1.35; }
    progress{
      width:100%;
      height: 12px;
      margin-top: 10px;
      border-radius: 999px;
      overflow:hidden;
      background: rgba(255,255,255,.08);
    }
    progress::-webkit-progress-bar{ background: rgba(255,255,255,.08); }
    progress::-webkit-progress-value{ background: rgba(110,168,254,.9); }

    .file{
      width:100%;
      padding: 10px 12px;
      border-radius: 12px;
      border: 1px dashed rgba(255,255,255,.22);
      background: rgba(0,0,0,.14);
      color: var(--muted);
    }

    .audioBox{
      background: rgba(0,0,0,.16);
      border:1px solid var(--line);
      border-radius: 16px;
      padding: 10px 12px;
    }
    audio{ width:100%; margin-top: 6px; }
    a.link{
      display:inline-flex;
      gap:8px;
      align-items:center;
      margin-top: 10px;
      padding: 10px 12px;
      border-radius: 12px;
      border: 1px solid rgba(110,168,254,.35);
      background: rgba(110,168,254,.14);
      color: var(--text);
      text-decoration:none;
      font-weight: 700;
      font-size: 13px;
    }
    .hint{
      margin-top: 10px;
      font-size: 12px;
      color: var(--muted);
      line-height: 1.4;
    }
    .pill{
      display:inline-block;
      font-size: 11px;
      color: var(--muted);
      border:1px solid var(--line);
      padding: 6px 8px;
      border-radius: 999px;
      background: rgba(0,0,0,.12);
    }
  </style>
</head>

<body>
  <div class="wrap">
    <header>
      <div class="title">
        <h1>Speech Preprocessing Web App</h1>
        <p>
          Brauzerda yozib olish yoki audio fayl yuklash → Serverda dastlabki ishlov berish
          (normalize + noise reduction + silence trim) → clean.wav qaytarish.
        </p>
      </div>
      <div class="badge">FastAPI • FFmpeg • Librosa</div>
    </header>

    <div class="grid">
      <!-- LEFT: Controls -->
      <div class="card">
        <div class="hd">
          <div class="h">
            <b>1) Audio kiritish</b>
            <span>Yozib oling yoki diskdan tanlang</span>
          </div>
          <span class="pill">Input</span>
        </div>
        <div class="bd">
          <div class="row">
            <button id="startBtn" class="btn ok">🎙 Start Record</button>
            <button id="stopBtn" class="btn warn" disabled>⏹ Stop</button>
            <button id="sendBtn" class="btn primary" disabled>☁️ Yozuvni yuborish</button>
          </div>

          <div class="sep"></div>

          <div class="small">Yoki diskdan audio tanlang:</div>
          <input class="file" type="file" id="fileInput" accept="audio/*"/>
          <div class="row" style="margin-top:10px;">
            <button id="sendFileBtn" class="btn primary" disabled>☁️ Faylni yuborish</button>
          </div>

          <div class="status">
            <div>
              <b>Status</b><br/>
              <span id="status">tayyor</span>
            </div>
            <div class="pill" id="modePill">—</div>
          </div>

          <progress id="prog" value="0" max="100"></progress>

          <div class="kpi">
            <div class="box">
              <div class="t">Input</div>
              <div class="v" id="inName">—</div>
            </div>
            <div class="box">
              <div class="t">Output</div>
              <div class="v" id="outName">—</div>
            </div>
          </div>

          <div class="hint">
            Eslatma: Mikrofon ishlashi uchun ba’zi brauzerlarda HTTPS talab qilinadi
            (localhost bundan mustasno).
          </div>
        </div>
      </div>

      <!-- RIGHT: Players -->
      <div class="card">
        <div class="hd">
          <div class="h">
            <b>2) Natija</b>
            <span>Input va Output audio’ni eshiting</span>
          </div>
          <span class="pill">Preview</span>
        </div>
        <div class="bd">
          <div class="audioBox">
            <div class="small">Input audio</div>
            <audio id="inAudio" controls></audio>
          </div>

          <div class="sep"></div>

          <div class="audioBox">
            <div class="small">Output audio (clean.wav)</div>
            <audio id="outAudio" controls></audio>
            <a id="downloadLink" class="link" style="display:none" download="clean.wav">⬇️ clean.wav yuklab olish</a>
          </div>
        </div>
      </div>
    </div>
  </div>

<script>
let mediaRecorder, chunks = [];
let recordedBlob = null;
let selectedFile = null;

const startBtn = document.getElementById('startBtn');
const stopBtn  = document.getElementById('stopBtn');
const sendBtn  = document.getElementById('sendBtn');

const fileInput = document.getElementById('fileInput');
const sendFileBtn = document.getElementById('sendFileBtn');

const statusEl = document.getElementById('status');
const prog     = document.getElementById('prog');
const inAudio  = document.getElementById('inAudio');
const outAudio = document.getElementById('outAudio');
const downloadLink = document.getElementById('downloadLink');

const inName = document.getElementById('inName');
const outName = document.getElementById('outName');
const modePill = document.getElementById('modePill');

function setStatus(s){ statusEl.textContent = s; }
function setMode(s){ modePill.textContent = s; }
function resetOutput(){
  outAudio.src = "";
  downloadLink.style.display = "none";
  outName.textContent = "—";
}
function setProgress(v){ prog.value = v; }

fileInput.onchange = () => {
  if (fileInput.files.length > 0) {
    selectedFile = fileInput.files[0];
    recordedBlob = null; // mode switch
    inAudio.src = URL.createObjectURL(selectedFile);
    sendFileBtn.disabled = false;
    sendBtn.disabled = true;
    setMode("📂 File");
    inName.textContent = selectedFile.name;
    setStatus("Diskdan fayl tanlandi");
    resetOutput();
    setProgress(0);
  }
};

sendFileBtn.onclick = async () => {
  if (!selectedFile) return;
  setStatus("Fayl yuborilmoqda...");
  setProgress(25);

  const fd = new FormData();
  fd.append("file", selectedFile);

  const res = await fetch("/preprocess", { method: "POST", body: fd });
  if (!res.ok) { setStatus("Xatolik: " + res.status); return; }

  setProgress(70);
  const wavBlob = await res.blob();
  const url = URL.createObjectURL(wavBlob);

  outAudio.src = url;
  downloadLink.href = url;
  downloadLink.style.display = "inline-flex";

  outName.textContent = "clean.wav";
  setProgress(100);
  setStatus("✅ Clean audio tayyor");
};

startBtn.onclick = async () => {
  chunks = [];
  recordedBlob = null;
  selectedFile = null; // mode switch
  fileInput.value = "";
  sendFileBtn.disabled = true;

  resetOutput();
  setProgress(0);
  setMode("🎙 Record");
  inName.textContent = "recording...";

  const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  mediaRecorder = new MediaRecorder(stream);

  mediaRecorder.ondataavailable = e => { if (e.data.size > 0) chunks.push(e.data); };
  mediaRecorder.onstop = () => {
    recordedBlob = new Blob(chunks, { type: mediaRecorder.mimeType || 'audio/webm' });
    inAudio.src = URL.createObjectURL(recordedBlob);
    sendBtn.disabled = false;
    inName.textContent = "recorded audio";
    setStatus("Yozuv tayyor");
  };

  mediaRecorder.start();
  startBtn.disabled = true;
  stopBtn.disabled = false;
  sendBtn.disabled = true;
  setStatus("🎙 Yozilyapti...");
};

stopBtn.onclick = () => {
  if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
  startBtn.disabled = false;
  stopBtn.disabled = true;
};

sendBtn.onclick = async () => {
  if (!recordedBlob) return;

  setStatus("Yozuv yuborilmoqda...");
  setProgress(25);

  const fd = new FormData();
  fd.append("file", recordedBlob, "audio.webm");

  const res = await fetch("/preprocess", { method: "POST", body: fd });
  if (!res.ok) { setStatus("Xatolik: " + res.status); return; }

  setProgress(70);
  const wavBlob = await res.blob();
  const url = URL.createObjectURL(wavBlob);

  outAudio.src = url;
  downloadLink.href = url;
  downloadLink.style.display = "inline-flex";

  outName.textContent = "clean.wav";
  setProgress(100);
  setStatus("✅ Tayyor: clean.wav");
};
</script>
</body>
</html>
"""

def ffmpeg_to_wav(in_path: str, wav_path: str):
    # 16kHz mono wav
    cmd = [
        "ffmpeg", "-y",
        "-i", in_path,
        "-ac", "1",
        "-ar", "16000",
        wav_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def normalize_audio(y: np.ndarray, target_db: float = -20.0) -> np.ndarray:
    rms = np.sqrt(np.mean(y**2) + 1e-9)
    scalar = 10 ** (target_db / 20) / rms
    return y * scalar

def preprocess_wav(in_wav: str, out_wav: str):
    y, sr = librosa.load(in_wav, sr=16000, mono=True)
    y = normalize_audio(y)
    y = nr.reduce_noise(y=y, sr=sr)
    y, _ = librosa.effects.trim(y, top_db=25)
    sf.write(out_wav, y, sr)

@app.get("/", response_class=HTMLResponse)
def home():
    return INDEX_HTML

@app.post("/preprocess")
async def preprocess_api(file: UploadFile = File(...)):
    uid = str(uuid.uuid4())
    in_path = os.path.join(UP, f"{uid}_{file.filename}")
    wav_in = os.path.join(UP, f"{uid}.wav")
    wav_out = os.path.join(OUT, f"{uid}_clean.wav")

    with open(in_path, "wb") as f:
        f.write(await file.read())

    # webm/ogg/mp3 -> wav
    ffmpeg_to_wav(in_path, wav_in)

    # preprocessing
    preprocess_wav(wav_in, wav_out)

    return FileResponse(wav_out, media_type="audio/wav", filename="clean.wav")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8010, reload=True)
