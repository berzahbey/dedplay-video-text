#!/usr/bin/env python3
"""
Video Transcribe - MeTube ve manuel upload klasörlerini izleyip
faster-whisper ile metne dönüştüren Flask uygulaması.

Çıktı formatları: TXT, SRT, EPUB
"""
import os
import re
import time
import threading
import subprocess
import logging
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, List, Dict, Any

from flask import Flask, render_template_string, send_from_directory, jsonify, request
from faster_whisper import WhisperModel

from config import config
from epub_generator import EPUBGenerator


# Logging setup
logging.basicConfig(
    level=getattr(logging, config.log_level),
    format=config.log_format
)
logger = logging.getLogger(__name__)

# Constants from config
METUBE_DIR = config.metube_dir
MANUAL_DIR = config.manual_dir
UPLOAD_DIR = config.upload_dir
OUTPUT_DIR = config.output_dir
STATE_FILE = config.state_file
TEMP_DIR = config.temp_dir

MODEL_SIZE = config.model_size
LANGUAGE = config.language
CPU_THREADS = config.cpu_threads
COMPUTE_TYPE = config.compute_type
DEVICE = config.device

VIDEO_EXTS = config.video_extensions

# Ensure directories exist (config handles this)
config.ensure_dirs()


# Thread-safe state
status_lock = threading.Lock()

@dataclass
class AppState:
    status: str = "Başlatılıyor..."
    current_file: str = "-"
    progress: int = 0
    duration: float = 0.0
    elapsed: float = 0.0
    model: str = MODEL_SIZE
    lang: str = LANGUAGE or "auto"
    queue: List[str] = None
    outputs: List[Dict] = None

    def __post_init__(self):
        if self.queue is None:
            self.queue = []
        if self.outputs is None:
            self.outputs = []

    def to_dict(self) -> Dict:
        with status_lock:
            return asdict(self)


state = AppState()


def safe_filename(name: str) -> str:
    """Sanitize filename for safe filesystem usage."""
    name = Path(name).name
    name = re.sub(r'[\\/:*?"<>|]+', "_", name).strip()
    return name or f"upload_{int(time.time())}.mp4"


def unique_dest_path(directory: Path, filename: str) -> Path:
    """Generate unique destination path if file exists."""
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
    """Load set of already processed file keys."""
    try:
        content = STATE_FILE.read_text(encoding="utf-8")
        return set(line.strip() for line in content.splitlines() if line.strip())
    except Exception as e:
        logger.warning(f"Could not read state file: {e}")
        return set()


def mark_processed(key: str):
    """Mark a file as processed."""
    processed = load_processed()
    if key not in processed:
        try:
            with STATE_FILE.open("a", encoding="utf-8") as f:
                f.write(key + "\n")
        except Exception as e:
            logger.error(f"Failed to mark processed {key}: {e}")


def unmark_processed(key: str) -> bool:
    """Remove a file from processed list (for reprocessing)."""
    try:
        processed = load_processed()
        if key in processed:
            processed.remove(key)
            STATE_FILE.write_text("\n".join(sorted(processed)) + "\n", encoding="utf-8")
            return True
    except Exception as e:
        logger.error(f"Failed to unmark processed {key}: {e}")
    return False


def output_exists(filepath: Path, out_rel_path: Path) -> bool:
    """Check if all required output files exist and are non-empty."""
    target_dir = OUTPUT_DIR / out_rel_path.parent
    stem = filepath.stem

    required_formats = config.output_formats

    for fmt in required_formats:
        out_file = target_dir / f"{stem}.{fmt}"
        if not out_file.is_file() or out_file.stat().st_size == 0:
            return False
    return True


def is_file_ready(filepath: Path) -> bool:
    """Check if file is fully written (not currently being downloaded)."""
    # Check for partial download markers
    if any(filepath.parent.glob(f"{filepath.name}*.part")) or \
       any(filepath.parent.glob(f"{filepath.name}*.ytdl")):
        return False

    try:
        size1 = filepath.stat().st_size
        time.sleep(config.file_ready_wait)
        size2 = filepath.stat().st_size
        return size1 > 0 and size1 == size2
    except FileNotFoundError:
        return False


def format_timestamp(seconds: float) -> str:
    """Format seconds as SRT timestamp: HH:MM:SS,mmm"""
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def extract_audio(video_path: Path, wav_path: Path) -> None:
    """Extract audio from video using ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-i", str(video_path),
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(wav_path)
    ]
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=300
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.decode()}")


def collect_pending() -> List[tuple]:
    """Collect files that need processing."""
    processed = load_processed()
    items = []

    for source_name, base_dir, out_prefix in config.get_source_dirs():
        if not base_dir.exists():
            logger.debug(f"Source directory not found: {base_dir}")
            continue

        for item in sorted(base_dir.rglob("*")):
            if not (item.is_file() and item.suffix.lower() in VIDEO_EXTS and not item.name.startswith(".")):
                continue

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


def write_outputs(
    segments: list,
    filepath: Path,
    out_rel_path: Path,
    video_duration: float
) -> Dict[str, bool]:
    """Write all configured output formats."""
    target_dir = OUTPUT_DIR / out_rel_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = filepath.stem

    results = {}

    # Prepare content
    txt_lines = []
    srt_lines = []
    epub_segments = []

    for idx, seg in enumerate(segments, start=1):
        text = seg.text.strip()
        if not text:
            continue
        txt_lines.append(text)
        srt_lines.append(f"{idx}\n{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n{text}\n")
        epub_segments.append(seg)

    # Write TXT
    if "txt" in config.output_formats:
        try:
            out_txt = target_dir / f"{stem}.txt"
            out_txt.write_text("\n".join(txt_lines), encoding="utf-8")
            results["txt"] = True
        except Exception as e:
            logger.error(f"TXT write failed: {e}")
            results["txt"] = False

    # Write SRT
    if "srt" in config.output_formats:
        try:
            out_srt = target_dir / f"{stem}.srt"
            out_srt.write_text("\n".join(srt_lines), encoding="utf-8")
            results["srt"] = True
        except Exception as e:
            logger.error(f"SRT write failed: {e}")
            results["srt"] = False

    # Write EPUB
    if "epub" in config.output_formats:
        try:
            out_epub = target_dir / f"{stem}.epub"
            generator = EPUBGenerator(config)
            success = generator.generate(
                epub_segments, filepath, out_epub, video_duration, "tr"
            )
            results["epub"] = success
        except Exception as e:
            logger.error(f"EPUB write failed: {e}")
            results["epub"] = False

    return results


def process_file(
    model: WhisperModel,
    filepath: Path,
    state_key: str,
    out_rel_path: Path,
    display_name: str
) -> bool:
    """Process a single video/audio file."""
    if output_exists(filepath, out_rel_path):
        mark_processed(state_key)
        logger.info(f"[ATLANDI] Zaten mevcut: {display_name}")
        return True

    logger.info(f"[İŞLENİYOR] {display_name}")
    start_time = time.time()
    wav_path = TEMP_DIR / f"{filepath.stem}_{os.getpid()}.wav"

    with status_lock:
        state.status = "Ses ayrıştırılıyor (ffmpeg)..."
        state.current_file = display_name
        state.progress = 0
        state.elapsed = 0

    try:
        # Extract audio
        extract_audio(filepath, wav_path)

        # Transcribe
        segments, info = model.transcribe(
            str(wav_path),
            language=LANGUAGE,
            beam_size=config.beam_size,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=config.vad_min_silence_ms)
        )

        total_dur = round(info.duration, 1) if info.duration else 0

        with status_lock:
            state.status = "Metne dönüştürülüyor..."
            state.duration = total_dur

        # Consume generator and write outputs
        segments_list = list(segments)

        # Update progress during processing
        for idx, seg in enumerate(segments_list):
            if total_dur > 0:
                pct = min(99, int((seg.end / total_dur) * 100))
                with status_lock:
                    state.progress = pct
                    state.elapsed = round(time.time() - start_time, 1)

        # Write all output formats
        write_results = write_outputs(segments_list, filepath, out_rel_path, total_dur)

        # Check if all required formats succeeded
        required = set(config.output_formats)
        successful = {fmt for fmt, ok in write_results.items() if ok}

        if required.issubset(successful):
            mark_processed(state_key)
            elapsed = round(time.time() - start_time, 1)
            logger.info(f"[TAMAMLANDI] {display_name} | Dil: {info.language} | Süre: {elapsed} sn | Çıktılar: {', '.join(successful)}")

            with status_lock:
                state.progress = 100
            return True
        else:
            failed = required - successful
            logger.error(f"[KISMİ BAŞARISIZ] {display_name} - Eksik formatlar: {failed}")
            with status_lock:
                state.status = f"Kısmi hata: {', '.join(failed)} dosyası oluşturulamadı"
            return False

    except subprocess.TimeoutExpired:
        logger.error(f"[HATA] {display_name}: ffmpeg timeout")
        with status_lock:
            state.status = "Hata: ffmpeg timeout"
        return False
    except Exception as e:
        logger.error(f"[HATA] {display_name}: {e}")
        with status_lock:
            state.status = f"Hata: {e}"
        return False
    finally:
        # Cleanup temp wav
        if wav_path.exists():
            try:
                wav_path.unlink()
            except Exception:
                pass


def worker_loop():
    """Background worker that processes pending files."""
    with status_lock:
        state.status = f"Model yükleniyor ({MODEL_SIZE})..."

    logger.info(f"[BAŞLATILIYOR] Model yükleniyor: {MODEL_SIZE} ({COMPUTE_TYPE}, {CPU_THREADS} thread)...")

    try:
        model = WhisperModel(
            MODEL_SIZE,
            device=DEVICE,
            compute_type=COMPUTE_TYPE,
            cpu_threads=CPU_THREADS,
            download_root=str(config.models_dir)
        )
    except Exception as e:
        logger.critical(f"Model yüklenemedi: {e}")
        with status_lock:
            state.status = f"Model hatası: {e}"
        return

    logger.info("[HAZIR] MeTube, yerel klasör ve çoklu web yükleme izleniyor...")

    while True:
        try:
            pending = collect_pending()

            with status_lock:
                state.queue = [x[3] for x in pending]
                if not pending:
                    state.status = "Beklemede (Yeni dosya bekleniyor)"
                    state.current_file = "-"
                    state.progress = 0

            for filepath, state_key, out_rel_path, display_name in pending:
                if output_exists(filepath, out_rel_path):
                    mark_processed(state_key)
                    continue
                if not is_file_ready(filepath):
                    logger.debug(f"Dosya henüz hazır değil: {display_name}")
                    continue
                process_file(model, filepath, state_key, out_rel_path, display_name)

        except Exception as e:
            logger.error(f"Worker loop error: {e}")
            with status_lock:
                state.status = f"Worker hatası: {e}"

        time.sleep(config.scan_interval)


# Flask App
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.max_content_length


# HTML Template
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

  const statusEl = document.getElementById('status');
  statusEl.innerText = d.status;
  statusEl.className = 'badge' + (d.status.includes('Hata') ? ' error' : d.status.includes('Beklemede') ? '' : ' success');

  document.getElementById('meta').innerText = `Model: ${d.model} | Dil: ${d.lang} | Thread: ${d.cpu_threads || '?'}`;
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
        <span class="format-badge txt">TXT</span>
        ${o.has_srt ? '<span class="format-badge srt">SRT</span>' : ''}
        ${o.has_epub ? '<span class="format-badge epub">EPUB</span>' : ''}
      </td>
      <td class="actions">
        <a class="btn sec" href="/files/${encodeURI(o.txt)}" target="_blank">TXT Oku</a>
        <a class="btn sec" href="/files/${encodeURI(o.txt)}" download>TXT İndir</a>
        ${o.has_srt ? `<a class="btn sec" href="/files/${encodeURI(o.srt)}" download>SRT İndir</a>` : ''}
        ${o.has_epub ? `<a class="btn sec" href="/files/${encodeURI(o.epub)}" download>EPUB İndir</a>` : ''}
        <a class="btn danger" href="/api/reprocess/${encodeURI(o.name)}" onclick="return confirm('Bu dosyayı tekrar işlemek istiyor musunuz?')">Tekrar İşle</a>
      </td>
    </tr>
  `).join('') || '<tr><td colspan="4" class="muted">Henüz tamamlanan dosya yok</td></tr>';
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
            stem = txt_file.stem
            rel_dir = txt_file.parent.relative_to(OUTPUT_DIR).as_posix()

            srt_file = txt_file.with_suffix(".srt")
            epub_file = txt_file.with_suffix(".epub")

            has_srt = srt_file.exists()
            has_epub = epub_file.exists()

            outputs.append({
                "name": rel_txt,
                "txt": rel_txt,
                "srt": srt_file.relative_to(OUTPUT_DIR).as_posix() if has_srt else "",
                "epub": epub_file.relative_to(OUTPUT_DIR).as_posix() if has_epub else "",
                "has_srt": has_srt,
                "has_epub": has_epub,
                "size": round(txt_file.stat().st_size / 1024, 1)
            })

    with status_lock:
        data = state.to_dict()

    data["outputs"] = outputs
    data["cpu_threads"] = CPU_THREADS
    return jsonify(data)


@app.route("/api/reprocess/<path:filename>", methods=["POST", "GET"])
def api_reprocess(filename):
    """Reprocess a file by removing it from processed list."""
    # Find the state key for this file
    processed = load_processed()
    matched_key = None

    for key in processed:
        if key.endswith(filename) or key.endswith(filename.replace(".txt", "")):
            matched_key = key
            break

    if matched_key and unmark_processed(matched_key):
        logger.info(f"Reprocessing requested for: {filename} (key: {matched_key})")
        return jsonify({"success": True, "message": f"{filename} tekrar kuyruğa eklendi."})
    else:
        return jsonify({"success": False, "message": "Dosya bulunamadı veya zaten kuyrukta."}), 404


@app.route("/api/health")
def api_health():
    """Health check endpoint for Docker/load balancer."""
    with status_lock:
        status = state.status
    return jsonify({
        "status": "healthy" if "Hata" not in status and "Model hatası" not in status else "degraded",
        "details": status,
        "model": MODEL_SIZE,
        "uptime": time.time()  # Simplified
    })


@app.route("/files/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    # Start background worker
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()

    logger.info(f"Starting Flask server on {config.host}:{config.port}")
    app.run(host=config.host, port=config.port)