#!/usr/bin/env python3
import os
import re
import time
import threading
import subprocess
import logging
from pathlib import Path
from flask import Flask, render_template_string, send_from_directory, jsonify, request
from faster_whisper import WhisperModel
from epub_generator import EPUBGenerator

# Config
METUBE_DIR = Path("/data/metube")
MANUAL_DIR = Path("/data/manual")
UPLOAD_DIR = MANUAL_DIR / "uploads"
OUTPUT_DIR = Path("/data/output")
STATE_FILE = Path("/models/processed_files.txt")
TEMP_DIR = Path("/tmp/transcribe_work")

MODEL_SIZE = os.getenv("WHISPER_MODEL", "medium")
LANGUAGE = os.getenv("WHISPER_LANG", "tr") or None
CPU_THREADS = int(os.getenv("OMP_NUM_THREADS", "12"))
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
OUTPUT_FORMATS = [f.strip() for f in os.getenv("OUTPUT_FORMATS", "txt,srt,epub").split(",")]

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".m4v", ".mp3", ".wav", ".m4a", ".ogg", ".flac"}

for d in (MANUAL_DIR, UPLOAD_DIR, OUTPUT_DIR, TEMP_DIR):
    d.mkdir(parents=True, exist_ok=True)
if not STATE_FILE.exists():
    STATE_FILE.write_text("", encoding="utf-8")

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
logger = logging.getLogger(__name__)

status_lock = threading.Lock()
state = {
    "status": "Başlatılıyor...",
    "current_file": "-",
    "progress": 0,
    "duration": 0,
    "elapsed": 0,
    "model": MODEL_SIZE,
    "lang": LANGUAGE or "auto",
    "queue": [],
}

def safe_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return name or f"upload_{int(time.time())}.mp4"

def unique_dest_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists(): return candidate
    stem = candidate.stem; suffix = candidate.suffix; counter = 1
    while True:
        alt = directory / f"{stem}_{counter}{suffix}"
        if not alt.exists(): return alt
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
    stem = filepath.stem
    for fmt in OUTPUT_FORMATS:
        out_file = target_dir / f"{stem}.{fmt}"
        if not out_file.is_file() or out_file.stat().st_size == 0:
            return False
    return True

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
    cmd = ["ffmpeg", "-y", "-i", str(video_path), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(wav_path)]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)


def build_epub_from_txt(txt_path: Path, epub_path: Path) -> bool:
    try:
        raw_text = txt_path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return False
        lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
        if not lines:
            return False
        class _Seg:
            def __init__(self, start, end, text):
                self.start = start
                self.end = end
                self.text = text
        segs = []
        step = 10.0
        for i, ln in enumerate(lines):
            segs.append(_Seg(i * step, (i + 1) * step, ln))
        generator = EPUBGenerator(type('Config', (), {
            'epub_title_template': os.getenv("EPUB_TITLE_TEMPLATE", "{filename}"),
            'epub_author': os.getenv("EPUB_AUTHOR", "Video Transcribe"),
            'epub_language': os.getenv("EPUB_LANGUAGE", "tr"),
            'epub_add_timestamps': os.getenv("EPUB_ADD_TIMESTAMPS", "true").lower() == "true",
            'epub_chapter_per_segment': os.getenv("EPUB_CHAPTER_PER_SEGMENT", "true").lower() == "true",
        })())
        return generator.generate(segs, txt_path, epub_path, len(segs) * step, os.getenv("EPUB_LANGUAGE", "tr"))
    except Exception as e:
        logger.error(f"Fallback EPUB build failed for {txt_path}: {e}")
        return False

def auto_generate_missing_epubs():
    if "epub" not in OUTPUT_FORMATS or not OUTPUT_DIR.exists():
        return
    processed = load_processed()
    state_changed = False
    for txt_file in sorted(OUTPUT_DIR.rglob("*.txt")):
        if not txt_file.is_file() or txt_file.stat().st_size == 0:
            continue
        epub_file = txt_file.with_suffix(".epub")
        if epub_file.is_file() and epub_file.stat().st_size > 0:
            continue
        rel_txt = txt_file.relative_to(OUTPUT_DIR)
        stem = txt_file.stem
        # Kaynak medya dosyası varsa doğrudan video/ses üzerinden tam işle
        source_found = False
        for source_name, base_dir, out_prefix in [("metube", METUBE_DIR, Path("")), ("manual", MANUAL_DIR, Path("manual"))]:
            if not base_dir.exists():
                continue
            search_dir = base_dir / rel_txt.parent if out_prefix == Path("") else base_dir / (rel_txt.parent.relative_to(out_prefix) if rel_txt.parent != out_prefix else Path("."))
            if not search_dir.exists():
                continue
            for cand in search_dir.iterdir():
                if cand.is_file() and cand.suffix.lower() in VIDEO_EXTS and cand.stem == stem:
                    key = f"{source_name}:{cand.relative_to(base_dir).as_posix()}"
                    if key in processed:
                        processed.remove(key)
                        state_changed = True
                    source_found = True
                    break
            if source_found:
                break
        if not source_found:
            logger.info(f"[OTO-EPUB] Kaynak medya bulunamadı, mevcut TXT'den EPUB üretiliyor: {rel_txt.as_posix()}")
            build_epub_from_txt(txt_file, epub_file)
    if state_changed:
        STATE_FILE.write_text("\n".join(sorted(processed)) + ("\n" if processed else ""), encoding="utf-8")

def collect_pending():
    processed = load_processed()
    items = []
    sources = [("metube", METUBE_DIR, Path("")), ("manual", MANUAL_DIR, Path("manual"))]
    for source_name, base_dir, out_prefix in sources:
        if not base_dir.exists(): continue
        for item in sorted(base_dir.rglob("*")):
            if not (item.is_file() and item.suffix.lower() in VIDEO_EXTS and not item.name.startswith(".")):
                continue
            rel_path = item.relative_to(base_dir)
            state_key = f"{source_name}:{rel_path.as_posix()}"
            out_rel_path = out_prefix / rel_path
            if state_key in processed: continue
            if output_exists(item, out_rel_path):
                mark_processed(state_key)
                continue
            display_name = f"[{source_name}] {rel_path.as_posix()}"
            items.append((item, state_key, out_rel_path, display_name))
    return items

def write_outputs(segments, filepath: Path, out_rel_path: Path, video_duration: float):
    target_dir = OUTPUT_DIR / out_rel_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = filepath.stem
    txt_lines = []
    srt_lines = []
    epub_segments = []
    for idx, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        if not text: continue
        txt_lines.append(text)
        srt_lines.append(f"{idx}\n{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n{text}\n")
        epub_segments.append(seg)
    results = {}
    if "txt" in OUTPUT_FORMATS:
        try:
            out_txt = target_dir / f"{stem}.txt"
            out_txt.write_text("\n".join(txt_lines), encoding="utf-8")
            results["txt"] = True
        except Exception as e:
            logger.error(f"TXT write failed: {e}")
            results["txt"] = False
    if "srt" in OUTPUT_FORMATS:
        try:
            out_srt = target_dir / f"{stem}.srt"
            out_srt.write_text("\n".join(srt_lines), encoding="utf-8")
            results["srt"] = True
        except Exception as e:
            logger.error(f"SRT write failed: {e}")
            results["srt"] = False
    if "epub" in OUTPUT_FORMATS:
        try:
            out_epub = target_dir / f"{stem}.epub"
            generator = EPUBGenerator(type('Config', (), {
                'epub_title_template': os.getenv("EPUB_TITLE_TEMPLATE", "{filename}"),
                'epub_author': os.getenv("EPUB_AUTHOR", "Video Transcribe"),
                'epub_language': os.getenv("EPUB_LANGUAGE", "tr"),
                'epub_add_timestamps': os.getenv("EPUB_ADD_TIMESTAMPS", "true").lower() == "true",
                'epub_chapter_per_segment': os.getenv("EPUB_CHAPTER_PER_SEGMENT", "true").lower() == "true",
            })())
            success = generator.generate(epub_segments, filepath, out_epub, video_duration, "tr")
            results["epub"] = success
        except Exception as e:
            logger.error(f"EPUB write failed: {e}")
            results["epub"] = False
    return results

def process_file(model, filepath: Path, state_key: str, out_rel_path: Path, display_name: str):
    if output_exists(filepath, out_rel_path):
        mark_processed(state_key)
        logger.info(f"[ATLANDI] Zaten mevcut: {display_name}")
        return True
    logger.info(f"[İŞLENİYOR] {display_name}")
    start_time = time.time()
    wav_path = TEMP_DIR / f"{filepath.stem}_{os.getpid()}.wav"
    with status_lock:
        state["status"] = "Ses ayrıştırılıyor (ffmpeg)..."
        state["current_file"] = display_name
        state["progress"] = 0
        state["elapsed"] = 0
    try:
        extract_audio(filepath, wav_path)
        segments, info = model.transcribe(str(wav_path), language=LANGUAGE, beam_size=3, vad_filter=True, vad_parameters=dict(min_silence_duration_ms=500))
        total_dur = round(info.duration, 1) if info.duration else 0
        with status_lock:
            state["status"] = "Metne dönüştürülüyor..."
            state["duration"] = total_dur
        segments_list = []
        for idx, seg in enumerate(segments):
            segments_list.append(seg)
            if total_dur > 0:
                pct = min(99, int((seg.end / total_dur) * 100))
                with status_lock:
                    state["progress"] = pct
                    state["elapsed"] = round(time.time() - start_time, 1)
        write_results = write_outputs(segments_list, filepath, out_rel_path, total_dur)
        required = set(OUTPUT_FORMATS)
        successful = {fmt for fmt, ok in write_results.items() if ok}
        if required.issubset(successful):
            mark_processed(state_key)
            elapsed = round(time.time() - start_time, 1)
            logger.info(f"[TAMAMLANDI] {display_name} | Dil: {info.language} | Süre: {elapsed} sn | Çıktılar: {', '.join(successful)}")
            with status_lock: state["progress"] = 100
            return True
        else:
            failed = required - successful
            logger.error(f"[KISMİ BAŞARISIZ] {display_name} - Eksik formatlar: {failed}")
            with status_lock: state["status"] = f"Kısmi hata: {', '.join(failed)} dosyası oluşturulamadı"
            return False
    except Exception as e:
        logger.error(f"[HATA] {display_name}: {e}")
        with status_lock: state["status"] = f"Hata: {e}"
        return False
    finally:
        if wav_path.exists():
            try: wav_path.unlink()
            except Exception: pass

def worker_loop():
    with status_lock:
        state["status"] = f"Model yükleniyor ({MODEL_SIZE})..."
    logger.info(f"[BAŞLATILIYOR] Model yükleniyor: {MODEL_SIZE} ({COMPUTE_TYPE}, {CPU_THREADS} thread)...")
    model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE, cpu_threads=CPU_THREADS, download_root="/models")
    logger.info("[HAZIR] MeTube, yerel klasör ve çoklu web yükleme izleniyor...")
    while True:
        try:
            auto_generate_missing_epubs()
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
        except Exception as e:
            logger.error(f"Worker loop error: {e}")
            with status_lock: state["status"] = f"Worker hatası: {e}"
        time.sleep(4)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024 * 1024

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
    .badge.warning { background: #f59e0b; }
    .badge.error { background: #ef4444; }
    .badge.success { background: #22c55e; }
    .progress-wrap { background: #0f172a; border-radius: 8px; height: 22px; overflow: hidden; margin: 14px 0; border: 1px solid #334155; }
    .progress-bar { background: #22c55e; height: 100%; width: 0%; transition: width 0.5s; text-align: center; font-size: 0.8rem; line-height: 22px; color: #052e16; font-weight: bold; }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; }
    th, td { text-align: left; padding: 10px; border-bottom: 1px solid #334155; font-size: 0.9rem; word-break: break-word; }
    a.btn, button.btn { display: inline-block; padding: 8px 14px; background: #0284c7; color: #fff; text-decoration: none; border: none; border-radius: 8px; font-size: 0.85rem; cursor: pointer; margin-right: 6px; }
    a.btn.sec { background: #334155; color: #38bdf8; padding: 5px 10px; font-size: 0.8rem; }
    a.btn.danger { background: #ef4444; color: #fff; }
    a.btn:hover, button.btn:hover { opacity: 0.9; }
    input[type="file"] { color: #cbd5e1; margin-bottom: 8px; display: block; }
    .muted { color: #94a3b8; font-size: 0.85rem; }
    .selected-list { margin: 6px 0 12px 0; padding-left: 18px; color: #cbd5e1; font-size: 0.85rem; }
    .format-badge { display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 0.7rem; margin-right: 4px; background: #334155; color: #94a3b8; }
    .format-badge.txt { background: #1e3a5f; color: #38bdf8; }
    .format-badge.srt { background: #1e3a5f; color: #f59e0b; }
    .format-badge.epub { background: #1e3a5f; color: #a855f7; }
    .actions { display: flex; gap: 4px; flex-wrap: wrap; }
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
      <thead><tr><th>Dosya</th><th>Boyut</th><th>Formatlar</th><th>İşlemler</th></tr></thead>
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
  if (!files.length) { selectedList.innerHTML = ''; return; }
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
    const fd = new FormData(); fd.append('files', f);
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    const out = await res.json();
    uploadedCount += (out.saved ? out.saved.length : 0);
  }
  st.innerText = `${uploadedCount} dosya sırayla kuyruğa eklendi.`;
  fileInput.value = ''; selectedList.innerHTML = ''; uploadBtn.disabled = false; refresh();
});
async function refresh() {
  try {
  const res = await fetch('/api/status');
  const d = await res.json();
  const statusEl = document.getElementById('status');
  statusEl.innerText = d.status;
  statusEl.className = 'badge' + (d.status.includes('Hata') ? ' error' : d.status.includes('Beklemede') ? '' : ' success');
  document.getElementById('meta').innerText = `Model: ${d.model} | Dil: ${d.lang}`;
  document.getElementById('current').innerText = d.current_file;
  const bar = document.getElementById('bar');
  bar.style.width = d.progress + '%'; bar.innerText = d.progress + '%';
  document.getElementById('timer').innerText = `Geçen süre: ${d.elapsed} sn` + (d.duration ? ` / Video: ${Math.round(d.duration/60)} dk` : '');
  document.getElementById('qcount').innerText = d.queue.length;
  document.getElementById('queue').innerHTML = d.queue.map(f => `<li>${f}</li>`).join('') || '<li>Bekleyen dosya yok</li>';
  document.getElementById('files').innerHTML = d.outputs.map(o => `
    <tr>
      <td>${o.name}</td>
      <td>${o.size} KB</td>
      <td><span class="format-badge txt">TXT</span>${o.has_srt ? '<span class="format-badge srt">SRT</span>' : ''}${o.has_epub ? '<span class="format-badge epub">EPUB</span>' : ''}</td>
      <td class="actions"><a class="btn sec" href="/files/${encodeURI(o.txt)}" target="_blank">TXT Oku</a><a class="btn sec" href="/files/${encodeURI(o.txt)}" download>TXT İndir</a>${o.has_srt ? `<a class="btn sec" href="/files/${encodeURI(o.srt)}" download>SRT İndir</a>` : ''}${o.has_epub ? `<a class="btn sec" href="/files/${encodeURI(o.epub)}" download>EPUB İndir</a>` : ''}<a class="btn danger" href="/api/reprocess/${encodeURI(o.name)}" onclick="return confirm('Bu dosyayı tekrar işlemek istiyor musunuz?')">Tekrar İşle</a></td>
    </tr>
  `).join('') || '<tr><td colspan="4" class="muted">Henüz tamamlanan dosya yok</td></tr>';
  } catch (err) {
    console.error('Status refresh error:', err);
  }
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
        if not f or not f.filename: continue
        fname = safe_filename(f.filename)
        if Path(fname).suffix.lower() not in VIDEO_EXTS: continue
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
            epub_file = txt_file.with_suffix(".epub")
            has_srt = srt_file.exists()
            has_epub = epub_file.exists()
            outputs.append({"name": rel_txt, "txt": rel_txt, "srt": srt_file.relative_to(OUTPUT_DIR).as_posix() if has_srt else "", "epub": epub_file.relative_to(OUTPUT_DIR).as_posix() if has_epub else "", "has_srt": has_srt, "has_epub": has_epub, "size": round(txt_file.stat().st_size / 1024, 1)})
    with status_lock:
        data = dict(state)
    data["outputs"] = outputs
    return jsonify(data)

@app.route("/api/reprocess/<path:filename>", methods=["POST", "GET"])
def api_reprocess(filename):
    processed = load_processed()
    matched_key = None
    for key in processed:
        if key.endswith(filename) or key.endswith(filename.replace(".txt", "")):
            matched_key = key
            break
    if matched_key:
        processed.remove(matched_key)
        STATE_FILE.write_text("\n".join(sorted(processed)) + "\n", encoding="utf-8")
        logger.info(f"Reprocessing requested for: {filename}")
        return jsonify({"success": True, "message": f"{filename} tekrar kuyruğa eklendi."})
    return jsonify({"success": False, "message": "Dosya bulunamadı veya zaten kuyrukta."}), 404

@app.route("/api/health")
def api_health():
    with status_lock: status = state["status"]
    return jsonify({"status": "healthy" if "Hata" not in status and "Model hatası" not in status else "degraded", "details": status, "model": MODEL_SIZE})

@app.route("/files/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)

if __name__ == "__main__":
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()
    app.run(host="0.0.0.0", port=8049)
