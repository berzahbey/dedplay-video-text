import os
import re
import time
import threading
import subprocess
from pathlib import Path
from flask import Flask, render_template_string, send_from_directory, jsonify, request
from faster_whisper import WhisperModel

METUBE_DIR = Path("/data/metube")
MANUAL_DIR = Path("/data/manual")
UPLOAD_DIR = MANUAL_DIR / "uploads"
OUTPUT_DIR = Path("/data/output")
STATE_FILE = Path("/models/processed_files.txt")
TEMP_DIR = Path("/tmp/transcribe_work")

MODEL_SIZE = os.getenv("WHISPER_MODEL", "medium")
LANGUAGE = os.getenv("WHISPER_LANG", "tr") or None
CPU_THREADS = int(os.getenv("OMP_NUM_THREADS", "12"))

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".m4v", ".mp3", ".wav", ".m4a", ".ogg", ".flac"}

for d in (MANUAL_DIR, UPLOAD_DIR, OUTPUT_DIR, TEMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

if not STATE_FILE.exists():
    STATE_FILE.write_text("", encoding="utf-8")

status_lock = threading.Lock()
state = {
    "status": "Başlatılıyor...",
    "current_file": "-",
    "progress": 0,
    "duration": 0,
    "elapsed": 0,
    "model": MODEL_SIZE,
    "lang": LANGUAGE or "auto",
    "queue": []
}

def safe_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return name or f"upload_{int(time.time())}.mp4"

def unique_dest_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem
    suffix = candidate.suffix
    counter = 1
    while True:
        alt = directory / f"{stem}_{counter}{suffix}"
        if not alt.exists():
            return alt
        counter += 1

def load_processed() -> set:
    return set(line.strip() for line in STATE_FILE.read_text(encoding="utf-8").splitlines() if line.strip())

def mark_processed(key: str):
    processed = load_processed()
    if key not in processed:
        with STATE_FILE.open("a", encoding="utf-8") as f:
            f.write(key + "\n")

def output_exists(filepath: Path, out_rel_path: Path) -> bool:
    target_dir = OUTPUT_DIR / out_rel_path.parent
    out_txt = target_dir / f"{filepath.stem}.txt"
    out_srt = target_dir / f"{filepath.stem}.srt"
    txt_ok = out_txt.is_file() and out_txt.stat().st_size > 0
    srt_ok = out_srt.is_file() and out_srt.stat().st_size > 0
    return txt_ok and srt_ok

def is_file_ready(filepath: Path) -> bool:
    if any(filepath.parent.glob(f"{filepath.name}*.part")) or any(filepath.parent.glob(f"{filepath.name}*.ytdl")):
        return False
    try:
        size1 = filepath.stat().st_size
        time.sleep(2)
        size2 = filepath.stat().st_size
        return size1 > 0 and size1 == size2
    except FileNotFoundError:
        return False

def format_timestamp(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"

def extract_audio(video_path: Path, wav_path: Path):
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(wav_path)
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

def collect_pending():
    processed = load_processed()
    items = []
    sources = [
        ("metube", METUBE_DIR, Path("")),
        ("manual", MANUAL_DIR, Path("manual"))
    ]
    for source_name, base_dir, out_prefix in sources:
        if not base_dir.exists():
            continue
        for item in sorted(base_dir.rglob("*")):
            if item.is_file() and item.suffix.lower() in VIDEO_EXTS and not item.name.startswith("."):
                rel_path = item.relative_to(base_dir)
                state_key = f"{source_name}:{rel_path.as_posix()}"
                out_rel_path = out_prefix / rel_path
                if state_key in processed:
                    continue
                if output_exists(item, out_rel_path):
                    mark_processed(state_key)
                    continue
                display_name = f"[{source_name}] {rel_path.as_posix()}"
                items.append((item, state_key, out_rel_path, display_name))
    return items

def worker_loop():
    with status_lock:
        state["status"] = f"Model yükleniyor ({MODEL_SIZE})..."
    print(f"[BAŞLATILIYOR] Model yükleniyor: {MODEL_SIZE} (int8, {CPU_THREADS} thread)...")
    model = WhisperModel(
        MODEL_SIZE,
        device="cpu",
        compute_type="int8",
        cpu_threads=CPU_THREADS,
        download_root="/models"
    )
    print("[HAZIR] MeTube, yerel klasör ve çoklu web yükleme izleniyor...")

    while True:
        pending = collect_pending()
        with status_lock:
            state["queue"] = [x[3] for x in pending]
            if not pending:
                state["status"] = "Beklemede (Yeni dosya bekleniyor)"
                state["current_file"] = "-"
                state["progress"] = 0

        for filepath, state_key, out_rel_path, display_name in pending:
            if output_exists(filepath, out_rel_path):
                mark_processed(state_key)
                continue
            if not is_file_ready(filepath):
                continue
            process_file(model, filepath, state_key, out_rel_path, display_name)
        time.sleep(4)

def process_file(model, filepath: Path, state_key: str, out_rel_path: Path, display_name: str):
    if output_exists(filepath, out_rel_path):
        mark_processed(state_key)
        print(f"[ATLANDI] Zaten mevcut: {display_name}")
        return

    print(f"[İŞLENİYOR] {display_name}")
    start_time = time.time()
    wav_path = TEMP_DIR / f"{filepath.stem}_{os.getpid()}.wav"

    with status_lock:
        state["status"] = "Ses ayrıştırılıyor (ffmpeg)..."
        state["current_file"] = display_name
        state["progress"] = 0
        state["elapsed"] = 0

    try:
        extract_audio(filepath, wav_path)
        segments, info = model.transcribe(
            str(wav_path),
            language=LANGUAGE,
            beam_size=3,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500)
        )

        total_dur = round(info.duration, 1) if info.duration else 0
        with status_lock:
            state["status"] = "Metne dönüştürülüyor..."
            state["duration"] = total_dur

        txt_lines = []
        srt_lines = []

        for idx, seg in enumerate(segments, start=1):
            text = seg.text.strip()
            if not text:
                continue
            txt_lines.append(text)
            srt_lines.append(f"{idx}\n{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n{text}\n")
            if total_dur > 0:
                pct = min(99, int((seg.end / total_dur) * 100))
                with status_lock:
                    state["progress"] = pct
                    state["elapsed"] = round(time.time() - start_time, 1)

        target_dir = OUTPUT_DIR / out_rel_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)

        out_txt = target_dir / f"{filepath.stem}.txt"
        out_srt = target_dir / f"{filepath.stem}.srt"

        out_txt.write_text("\n".join(txt_lines), encoding="utf-8")
        out_srt.write_text("\n".join(srt_lines), encoding="utf-8")

        mark_processed(state_key)
        elapsed = round(time.time() - start_time, 1)
        print(f"[TAMAMLANDI] {display_name} | Dil: {info.language} | Süre: {elapsed} sn")

        with status_lock:
            state["progress"] = 100

    except Exception as e:
        print(f"[HATA] {display_name}: {e}")
        with status_lock:
            state["status"] = f"Hata: {e}"
    finally:
        if wav_path.exists():
            wav_path.unlink()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024 * 1024  # 20 GB üst sınır

HTML_PAGE = """
<!doctype html>
<html lang="tr">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Dedplay Video-Text</title>
  <style>
    body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 20px; }
    .container { max-width: 980px; margin: 0 auto; }
    h1 { font-size: 1.5rem; margin-bottom: 16px; color: #38bdf8; }
    .card { background: #1e293b; border-radius: 12px; padding: 20px; margin-bottom: 20px; border: 1px solid #334155; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 0.8rem; background: #0284c7; color: #fff; }
    .progress-wrap { background: #0f172a; border-radius: 8px; height: 22px; overflow: hidden; margin: 14px 0; border: 1px solid #334155; }
    .progress-bar { background: #22c55e; height: 100%; width: 0%; transition: width 0.5s; text-align: center; font-size: 0.8rem; line-height: 22px; color: #052e16; font-weight: bold; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td { text-align: left; padding: 10px; border-bottom: 1px solid #334155; font-size: 0.9rem; word-break: break-word; }
    a.btn, button.btn { display: inline-block; padding: 8px 14px; background: #0284c7; color: #fff; text-decoration: none; border: none; border-radius: 8px; font-size: 0.85rem; cursor: pointer; margin-right: 6px; }
    a.btn.sec { background: #334155; color: #38bdf8; padding: 5px 10px; font-size: 0.8rem; }
    a.btn:hover, button.btn:hover { opacity: 0.9; }
    input[type="file"] { color: #cbd5e1; margin-bottom: 8px; display: block; }
    .muted { color: #94a3b8; font-size: 0.85rem; }
    .selected-list { margin: 6px 0 12px 0; padding-left: 18px; color: #cbd5e1; font-size: 0.85rem; }
  </style>
</head>
<body>
<div class="container">
  <h1>Dedplay Video → Metin Dönüştürücü</h1>

  <div class="card">
    <h3>Tek veya Çoklu Dosya Yükle (iPhone, Tablet, PC)</h3>
    <form id="uploadForm">
      <input type="file" id="fileInput" name="files" multiple accept="video/*,audio/*,.mp4,.mkv,.mov,.webm,.avi,.mp3,.wav,.m4a,.ogg,.flac">
      <ul class="selected-list" id="selectedList"></ul>
      <button type="submit" class="btn" id="uploadBtn">Kuyruğa Yükle</button>
      <span class="muted" id="uploadStatus"></span>
    </form>
    <div class="muted" style="margin-top:10px;">Sunucu klasörü: <code>/DATA/AppData/video-transcribe/manual-input</code></div>
  </div>

  <div class="card">
    <div><span class="badge" id="status">Yükleniyor...</span> <span class="muted" id="meta"></span></div>
    <h3 id="current" style="margin:12px 0 6px 0;">-</h3>
    <div class="progress-wrap"><div class="progress-bar" id="bar">0%</div></div>
    <div class="muted" id="timer">Geçen süre: 0 sn</div>
  </div>

  <div class="card">
    <h3>Tamamlanan Dosyalar</h3>
    <table>
      <thead><tr><th>Dosya</th><th>Boyut</th><th>Çıktılar</th></tr></thead>
      <tbody id="files"></tbody>
    </table>
  </div>

  <div class="card">
    <h3>Sırada Bekleyenler (<span id="qcount">0</span>)</h3>
    <ul id="queue" class="muted"></ul>
  </div>
</div>
<script>
const fileInput = document.getElementById('fileInput');
const selectedList = document.getElementById('selectedList');
const uploadBtn = document.getElementById('uploadBtn');

fileInput.addEventListener('change', () => {
  const files = Array.from(fileInput.files || []);
  if (!files.length) {
    selectedList.innerHTML = '';
    return;
  }
  selectedList.innerHTML = files.map(f => `<li>${f.name} (${(f.size / (1024*1024)).toFixed(1)} MB)</li>`).join('');
});

document.getElementById('uploadForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const files = Array.from(fileInput.files || []);
  if (!files.length) return;
  const st = document.getElementById('uploadStatus');
  uploadBtn.disabled = true;
  let uploadedCount = 0;

  for (let i = 0; i < files.length; i++) {
    const f = files[i];
    st.innerText = `Yükleniyor (${i + 1}/${files.length}): ${f.name}...`;
    const fd = new FormData();
    fd.append('files', f);
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    const out = await res.json();
    uploadedCount += (out.saved ? out.saved.length : 0);
  }

  st.innerText = `${uploadedCount} dosya sırayla kuyruğa eklendi.`;
  fileInput.value = '';
  selectedList.innerHTML = '';
  uploadBtn.disabled = false;
  refresh();
});

async function refresh() {
  const res = await fetch('/api/status');
  const d = await res.json();
  document.getElementById('status').innerText = d.status;
  document.getElementById('meta').innerText = `Model: ${d.model} | Dil: ${d.lang}`;
  document.getElementById('current').innerText = d.current_file;
  const bar = document.getElementById('bar');
  bar.style.width = d.progress + '%';
  bar.innerText = d.progress + '%';
  document.getElementById('timer').innerText = `Geçen süre: ${d.elapsed} sn` + (d.duration ? ` / Video: ${Math.round(d.duration/60)} dk` : '');

  document.getElementById('qcount').innerText = d.queue.length;
  document.getElementById('queue').innerHTML = d.queue.map(f => `<li>${f}</li>`).join('') || '<li>Bekleyen dosya yok</li>';

  document.getElementById('files').innerHTML = d.outputs.map(o => `
    <tr>
      <td>${o.name}</td>
      <td>${o.size} KB</td>
      <td>
        <a class="btn sec" href="/files/${encodeURI(o.txt)}" target="_blank">TXT Oku</a>
        <a class="btn sec" href="/files/${encodeURI(o.txt)}" download>TXT İndir</a>
        ${o.has_srt ? `<a class="btn sec" href="/files/${encodeURI(o.srt)}" download>SRT İndir</a>` : ''}
      </td>
    </tr>
  `).join('') || '<tr><td colspan="3" class="muted">Henüz tamamlanan dosya yok</td></tr>';
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML_PAGE)

@app.route("/api/upload", methods=["POST"])
def api_upload():
    files = request.files.getlist("files")
    saved = []
    for f in files:
        if not f or not f.filename:
            continue
        fname = safe_filename(f.filename)
        if Path(fname).suffix.lower() not in VIDEO_EXTS:
            continue
        dest = unique_dest_path(UPLOAD_DIR, fname)
        f.save(str(dest))
        saved.append(dest.name)
    return jsonify({"saved": saved, "message": f"{len(saved)} dosya kuyruğa eklendi."})

@app.route("/api/status")
def api_status():
    outputs = []
    if OUTPUT_DIR.exists():
        for txt_file in sorted(OUTPUT_DIR.rglob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True):
            rel_txt = txt_file.relative_to(OUTPUT_DIR).as_posix()
            srt_file = txt_file.with_suffix(".srt")
            outputs.append({
                "name": rel_txt,
                "txt": rel_txt,
                "srt": srt_file.relative_to(OUTPUT_DIR).as_posix(),
                "has_srt": srt_file.exists(),
                "size": round(txt_file.stat().st_size / 1024, 1)
            })
    with status_lock:
        data = dict(state)
    data["outputs"] = outputs
    return jsonify(data)

@app.route("/files/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == "__main__":
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=8049)
