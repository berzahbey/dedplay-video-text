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
from config import config
from epub_generator import EPUBGenerator
from text_cleanup import Corrections, clean_segments, clean_text, is_hallucination

# Config (tüm ayarlar artık ortam değişkenlerinden / config.py'den gelir)
METUBE_DIR = config.metube_dir
MANUAL_DIR = config.manual_dir
UPLOAD_DIR = config.upload_dir
OUTPUT_DIR = config.output_dir
MODELS_DIR = config.models_dir
STATE_FILE = config.state_file
TEMP_DIR = config.temp_dir

MODEL_SIZE = config.model_size
LANGUAGE = config.language
CPU_THREADS = config.cpu_threads
COMPUTE_TYPE = config.compute_type
DEVICE = config.device
OUTPUT_FORMATS = [f for f in config.output_formats if f]
BEAM_SIZE = config.beam_size
VAD_MIN_SILENCE_MS = config.vad_min_silence_ms
SCAN_INTERVAL = max(1, config.scan_interval)
FILE_READY_WAIT = max(5, config.file_ready_wait)
MAX_FAILURES = int(os.getenv("MAX_FAILURES", "3"))
INITIAL_PROMPT = os.getenv("WHISPER_INITIAL_PROMPT", "").strip() or None
CORRECTIONS_FILE = Path(os.getenv("CORRECTIONS_FILE", str(MODELS_DIR / "duzeltmeler.txt")))

VIDEO_EXTS = config.video_extensions
# yt-dlp birleştirme öncesi ara dosyalar: "Başlık.f137.mp4", "Başlık.f140.m4a", "Başlık.temp.mp4"
YTDLP_PARTIAL_RE = re.compile(r"\.(f\d+(-\d+)?|temp)\.[^.]+$", re.IGNORECASE)

config.ensure_dirs()

logging.basicConfig(level=getattr(logging, config.log_level.upper(), logging.INFO), format=config.log_format)
logger = logging.getLogger(__name__)

corrections = Corrections(CORRECTIONS_FILE)
corrections.ensure_template()

status_lock = threading.Lock()
state_file_lock = threading.Lock()
state = {
    "status": "Başlatılıyor...",
    "current_file": "-",
    "progress": 0,
    "duration": 0,
    "elapsed": 0,
    "model": MODEL_SIZE,
    "lang": LANGUAGE or "auto",
    "queue": [],
    "failed": [],
}
# state_key -> {"count": int, "mtime": float, "error": str, "name": str}
failures = {}
epub_fallback_attempted = set()


def safe_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r'[\\/:*?"<>|]+', "_", name).strip().lstrip(".")
    return name or f"upload_{int(time.time())}.mp4"


def unique_dest_path(directory: Path, filename: str) -> Path:
    candidate = directory / filename
    if not candidate.exists():
        return candidate
    stem = candidate.stem; suffix = candidate.suffix; counter = 1
    while True:
        alt = directory / f"{stem}_{counter}{suffix}"
        if not alt.exists():
            return alt
        counter += 1


def load_processed() -> set:
    with state_file_lock:
        try:
            return set(ln.strip() for ln in STATE_FILE.read_text(encoding="utf-8").splitlines() if ln.strip())
        except FileNotFoundError:
            return set()


def mark_processed(key: str):
    with state_file_lock:
        try:
            existing = set(ln.strip() for ln in STATE_FILE.read_text(encoding="utf-8").splitlines() if ln.strip())
        except FileNotFoundError:
            existing = set()
        if key not in existing:
            with STATE_FILE.open("a", encoding="utf-8") as f:
                f.write(key + "\n")


def unmark_processed(keys):
    with state_file_lock:
        try:
            existing = [ln.strip() for ln in STATE_FILE.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except FileNotFoundError:
            return
        kept = [k for k in existing if k not in keys]
        STATE_FILE.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")


def output_exists(filepath: Path, out_rel_path: Path) -> bool:
    target_dir = OUTPUT_DIR / out_rel_path.parent
    stem = filepath.stem
    for fmt in OUTPUT_FORMATS:
        out_file = target_dir / f"{stem}.{fmt}"
        if not out_file.is_file() or out_file.stat().st_size == 0:
            return False
    return True


def is_file_ready(filepath: Path) -> bool:
    """Dosya hâlâ yazılıyorsa (indirme/yükleme) False döner. Uyumadan, mtime yaşına bakar."""
    try:
        siblings = os.listdir(filepath.parent)
    except OSError:
        return False
    if any(s.startswith(filepath.name) and (s.endswith(".part") or s.endswith(".ytdl")) for s in siblings):
        return False
    try:
        st = filepath.stat()
    except FileNotFoundError:
        return False
    return st.st_size > 0 and (time.time() - st.st_mtime) >= FILE_READY_WAIT


def format_timestamp(seconds: float) -> str:
    total_ms = int(round(max(0.0, seconds) * 1000))
    hrs, rem = divmod(total_ms, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{millis:03d}"


def extract_audio(video_path: Path, wav_path: Path):
    cmd = ["ffmpeg", "-nostdin", "-y", "-i", str(video_path), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", str(wav_path)]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if res.returncode != 0:
        tail = res.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["bilinmeyen hata"]
        raise RuntimeError(f"ffmpeg ses çıkaramadı: {tail[0]}")


class _Seg:
    __slots__ = ("start", "end", "text")

    def __init__(self, start, end, text):
        self.start = start
        self.end = end
        self.text = text


def _epub_generator():
    return EPUBGenerator(config)


def build_epub_from_txt(txt_path: Path, epub_path: Path) -> bool:
    try:
        lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return False
        step = 10.0
        segs = [_Seg(i * step, (i + 1) * step, ln) for i, ln in enumerate(lines)]
        return _epub_generator().generate(segs, txt_path, epub_path, len(segs) * step, config.epub_language)
    except Exception as e:
        logger.error(f"Fallback EPUB build failed for {txt_path}: {e}")
        return False


def auto_generate_missing_epubs():
    if "epub" not in OUTPUT_FORMATS or not OUTPUT_DIR.exists():
        return
    for txt_file in sorted(OUTPUT_DIR.rglob("*.txt")):
        if txt_file in epub_fallback_attempted:
            continue
        if not txt_file.is_file() or txt_file.stat().st_size == 0:
            continue
        epub_file = txt_file.with_suffix(".epub")
        if epub_file.is_file() and epub_file.stat().st_size > 0:
            continue
        epub_fallback_attempted.add(txt_file)  # başarısız olursa her 4 sn'de tekrar denenmesin
        logger.info(f"[OTO-EPUB] Eksik EPUB üretiliyor: {txt_file.relative_to(OUTPUT_DIR).as_posix()}")
        build_epub_from_txt(txt_file, epub_file)


def iter_sources():
    return [("metube", METUBE_DIR, Path("")), ("manual", MANUAL_DIR, Path("manual"))]


def is_candidate(item: Path) -> bool:
    return (
        item.is_file()
        and item.suffix.lower() in VIDEO_EXTS
        and not item.name.startswith(".")
        and not YTDLP_PARTIAL_RE.search(item.name)
    )


def collect_pending():
    processed = load_processed()
    items = []
    for source_name, base_dir, out_prefix in iter_sources():
        if not base_dir.exists():
            continue
        for item in sorted(base_dir.rglob("*")):
            if not is_candidate(item):
                continue
            rel_path = item.relative_to(base_dir)
            state_key = f"{source_name}:{rel_path.as_posix()}"
            out_rel_path = out_prefix / rel_path
            if state_key in processed:
                continue
            if output_exists(item, out_rel_path):
                mark_processed(state_key)
                continue
            fail = failures.get(state_key)
            if fail and fail["count"] >= MAX_FAILURES:
                try:
                    if item.stat().st_mtime == fail["mtime"]:
                        continue  # dosya değişmedikçe tekrar deneme
                except FileNotFoundError:
                    continue
                failures.pop(state_key, None)
            display_name = f"[{source_name}] {rel_path.as_posix()}"
            items.append((item, state_key, out_rel_path, display_name))
    return items


def write_srt(path: Path, entries):
    blocks = [
        f"{i}\n{format_timestamp(s)} --> {format_timestamp(e)}\n{t}\n"
        for i, (s, e, t) in enumerate(entries, start=1)
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")


def write_outputs(segments, filepath: Path, out_rel_path: Path, video_duration: float):
    target_dir = OUTPUT_DIR / out_rel_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = filepath.stem
    entries = clean_segments(segments, corrections)
    results = {}
    if "txt" in OUTPUT_FORMATS:
        try:
            (target_dir / f"{stem}.txt").write_text("\n".join(t for _, _, t in entries), encoding="utf-8")
            results["txt"] = True
        except Exception as e:
            logger.error(f"TXT write failed: {e}")
            results["txt"] = False
    if "srt" in OUTPUT_FORMATS:
        try:
            write_srt(target_dir / f"{stem}.srt", entries)
            results["srt"] = True
        except Exception as e:
            logger.error(f"SRT write failed: {e}")
            results["srt"] = False
    if "epub" in OUTPUT_FORMATS:
        try:
            epub_segments = [_Seg(s, e, t) for s, e, t in entries]
            results["epub"] = _epub_generator().generate(
                epub_segments, filepath, target_dir / f"{stem}.epub", video_duration, config.epub_language
            )
        except Exception as e:
            logger.error(f"EPUB write failed: {e}")
            results["epub"] = False
    return results


def _record_failure(state_key, filepath, display_name, error):
    entry = failures.setdefault(state_key, {"count": 0, "mtime": 0, "error": "", "name": display_name})
    entry["count"] += 1
    entry["error"] = str(error)[:300]
    try:
        entry["mtime"] = filepath.stat().st_mtime
    except FileNotFoundError:
        pass


def process_file(model, filepath: Path, state_key: str, out_rel_path: Path, display_name: str):
    if output_exists(filepath, out_rel_path):
        mark_processed(state_key)
        logger.info(f"[ATLANDI] Zaten mevcut: {display_name}")
        return True
    logger.info(f"[İŞLENİYOR] {display_name}")
    start_time = time.time()
    wav_path = TEMP_DIR / f"work_{os.getpid()}_{threading.get_ident()}.wav"
    with status_lock:
        state["status"] = "Ses ayrıştırılıyor (ffmpeg)..."
        state["current_file"] = display_name
        state["progress"] = 0
        state["elapsed"] = 0
        state["duration"] = 0
    try:
        extract_audio(filepath, wav_path)
        segments, info = model.transcribe(
            str(wav_path),
            language=LANGUAGE,
            beam_size=BEAM_SIZE,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=VAD_MIN_SILENCE_MS),
            initial_prompt=INITIAL_PROMPT,
        )
        total_dur = round(info.duration, 1) if info.duration else 0
        with status_lock:
            state["status"] = "Metne dönüştürülüyor..."
            state["duration"] = total_dur
        segments_list = []
        for seg in segments:
            segments_list.append(seg)
            with status_lock:
                if total_dur > 0:
                    state["progress"] = min(99, int((seg.end / total_dur) * 100))
                state["elapsed"] = round(time.time() - start_time, 1)
        write_results = write_outputs(segments_list, filepath, out_rel_path, total_dur)
        required = set(OUTPUT_FORMATS)
        successful = {fmt for fmt, ok in write_results.items() if ok}
        if required.issubset(successful):
            mark_processed(state_key)
            failures.pop(state_key, None)
            elapsed = round(time.time() - start_time, 1)
            logger.info(f"[TAMAMLANDI] {display_name} | Dil: {info.language} | Süre: {elapsed} sn | Çıktılar: {', '.join(sorted(successful))}")
            with status_lock:
                state["progress"] = 100
                state["elapsed"] = elapsed
            return True
        failed = required - successful
        msg = f"Kısmi hata: {', '.join(sorted(failed))} dosyası oluşturulamadı"
        logger.error(f"[KISMİ BAŞARISIZ] {display_name} - Eksik formatlar: {failed}")
        _record_failure(state_key, filepath, display_name, msg)
        with status_lock:
            state["status"] = msg
        return False
    except Exception as e:
        logger.error(f"[HATA] {display_name}: {e}")
        _record_failure(state_key, filepath, display_name, e)
        with status_lock:
            state["status"] = f"Hata: {e}"
        return False
    finally:
        if wav_path.exists():
            try:
                wav_path.unlink()
            except Exception:
                pass


def _failed_list():
    return [
        {"name": f["name"], "count": f["count"], "error": f["error"]}
        for f in failures.values() if f["count"] >= MAX_FAILURES
    ]


def worker_loop():
    with status_lock:
        state["status"] = f"Model yükleniyor ({MODEL_SIZE})..."
    logger.info(f"[BAŞLATILIYOR] Model yükleniyor: {MODEL_SIZE} ({COMPUTE_TYPE}, {CPU_THREADS} thread)...")
    try:
        model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE,
                             cpu_threads=CPU_THREADS, download_root=str(MODELS_DIR))
    except Exception as e:
        logger.error(f"Model yüklenemedi: {e}")
        with status_lock:
            state["status"] = f"Model hatası: {e}"
        return
    logger.info("[HAZIR] MeTube, yerel klasör ve çoklu web yükleme izleniyor...")
    while True:
        try:
            auto_generate_missing_epubs()
            pending = collect_pending()
            with status_lock:
                state["queue"] = [x[3] for x in pending]
                state["failed"] = _failed_list()
                if not pending:
                    state["status"] = "Beklemede (Yeni dosya bekleniyor)"
                    state["current_file"] = "-"
                    state["progress"] = 0
                    state["duration"] = 0
            for filepath, state_key, out_rel_path, display_name in pending:
                if output_exists(filepath, out_rel_path):
                    mark_processed(state_key)
                    continue
                if not is_file_ready(filepath):
                    continue
                process_file(model, filepath, state_key, out_rel_path, display_name)
                with status_lock:
                    state["queue"] = [q for q in state["queue"] if q != display_name]
                    state["failed"] = _failed_list()
        except Exception as e:
            logger.error(f"Worker loop error: {e}")
            with status_lock:
                state["status"] = f"Worker hatası: {e}"
        time.sleep(SCAN_INTERVAL)


# ---------------------------------------------------------------------------
# Mevcut çıktılarda kelime düzeltme
# ---------------------------------------------------------------------------

_SRT_BLOCK_RE = re.compile(r"(\d{2}:\d{2}:\d{2},\d{3}) --> (\d{2}:\d{2}:\d{2},\d{3})\s*\n(.*?)(?:\n\s*\n|\Z)", re.S)


def _ts_to_sec(ts: str) -> float:
    h, m, rest = ts.split(":")
    s, ms = rest.split(",")
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def fix_output(txt_path: Path) -> dict:
    """Bir çıktının TXT/SRT/EPUB dosyalarına temizlik + düzeltme sözlüğünü uygular."""
    changed = {}
    srt_path = txt_path.with_suffix(".srt")
    entries = None
    if srt_path.is_file():
        raw = srt_path.read_text(encoding="utf-8")
        segs = [_Seg(_ts_to_sec(a), _ts_to_sec(b), " ".join(t.split("\n")))
                for a, b, t in _SRT_BLOCK_RE.findall(raw)]
        entries = clean_segments(segs, corrections)
        write_srt(srt_path, entries)
        changed["srt"] = srt_path.read_text(encoding="utf-8") != raw
    if txt_path.is_file():
        raw = txt_path.read_text(encoding="utf-8")
        if entries is not None:
            new = "\n".join(t for _, _, t in entries)
        else:
            lines = [clean_text(ln, corrections) for ln in raw.splitlines()]
            new = "\n".join(ln for ln in lines if ln and not is_hallucination(ln))
        txt_path.write_text(new, encoding="utf-8")
        changed["txt"] = new != raw
    if "epub" in OUTPUT_FORMATS and (changed.get("txt") or changed.get("srt") or not txt_path.with_suffix(".epub").exists()):
        if entries:
            segs = [_Seg(s, e, t) for s, e, t in entries]
            changed["epub"] = _epub_generator().generate(segs, txt_path, txt_path.with_suffix(".epub"), entries[-1][1], config.epub_language)
        else:
            changed["epub"] = build_epub_from_txt(txt_path, txt_path.with_suffix(".epub"))
    return changed


def resolve_output_txt(name: str):
    """Kullanıcıdan gelen yolu OUTPUT_DIR içinde güvenli bir .txt yoluna çevirir."""
    target = (OUTPUT_DIR / name).resolve()
    root = OUTPUT_DIR.resolve()
    if root not in target.parents or target.suffix != ".txt":
        return None
    return target


def find_source_for_output(rel_txt: str):
    """Çıktı yolundan (ör. manual/uploads/x.txt) kaynak video dosyasını ve state anahtarını bulur."""
    rel = Path(rel_txt)
    candidates = []
    if rel.parts and rel.parts[0] == "manual":
        candidates.append(("manual", MANUAL_DIR, Path(*rel.parts[1:])))
    candidates.append(("metube", METUBE_DIR, rel))
    for source_name, base_dir, sub in candidates:
        folder = base_dir / sub.parent
        if not folder.is_dir():
            continue
        for item in folder.iterdir():
            if is_candidate(item) and item.stem == sub.stem:
                return item, f"{source_name}:{item.relative_to(base_dir).as_posix()}"
    return None, None


# ---------------------------------------------------------------------------
# Web arayüzü
# ---------------------------------------------------------------------------

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = config.max_content_length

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
    a.btn.sec, button.btn.sec { background: #334155; color: #38bdf8; padding: 5px 10px; font-size: 0.8rem; }
    button.btn.warn { background: #f59e0b; color: #1f1300; padding: 5px 10px; font-size: 0.8rem; }
    button.btn.danger { background: #ef4444; color: #fff; padding: 5px 10px; font-size: 0.8rem; }
    a.btn:hover, button.btn:hover { opacity: 0.9; }
    button.btn:disabled { opacity: 0.5; cursor: wait; }
    input[type="file"] { color: #cbd5e1; margin-bottom: 8px; display: block; }
    .muted { color: #94a3b8; font-size: 0.85rem; }
    .err { color: #fca5a5; font-size: 0.8rem; }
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
      <input type="file" id="fileInput" name="files" multiple accept="video/*,audio/*,.mp4,.mkv,.mov,.webm,.avi,.flv,.m4v,.mp3,.wav,.m4a,.ogg,.flac">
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
    <button class="btn sec" id="fixAllBtn" title="Düzeltme sözlüğünü ve temizliği tüm çıktılara uygular">Tümünde Kelime Hatalarını Düzelt</button>
    <span class="muted" id="fixStatus"></span>
    <table>
      <thead><tr><th>Dosya</th><th>Boyut</th><th>Formatlar</th><th>İşlemler</th></tr></thead>
      <tbody id="files"></tbody>
    </table>
  </div>
  <div class="card">
    <h3>Sırada Bekleyenler (<span id="qcount">0</span>)</h3>
    <ul id="queue" class="muted"></ul>
  </div>
  <div class="card" id="failedCard" style="display:none">
    <h3>Başarısız Dosyalar</h3>
    <ul id="failed" class="muted"></ul>
  </div>
</div>
<script>
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fileUrl = p => '/files/' + p.split('/').map(encodeURIComponent).join('/');
const fileInput = document.getElementById('fileInput');
const selectedList = document.getElementById('selectedList');
const uploadBtn = document.getElementById('uploadBtn');
fileInput.addEventListener('change', () => {
  const files = Array.from(fileInput.files || []);
  selectedList.innerHTML = files.map(f => `<li>${esc(f.name)} (${(f.size / (1024*1024)).toFixed(1)} MB)</li>`).join('');
});
function uploadOne(f, onProgress) {
  return new Promise(resolve => {
    const xhr = new XMLHttpRequest();
    const fd = new FormData(); fd.append('files', f);
    xhr.open('POST', '/api/upload');
    xhr.upload.onprogress = e => { if (e.lengthComputable) onProgress(Math.round(e.loaded / e.total * 100)); };
    xhr.onload = () => { let out = {}; try { out = JSON.parse(xhr.responseText); } catch (_) {}
      resolve({ ok: xhr.status >= 200 && xhr.status < 300, status: xhr.status, out }); };
    xhr.onerror = () => resolve({ ok: false, status: 0, out: {} });
    xhr.send(fd);
  });
}
document.getElementById('uploadForm').addEventListener('submit', async (e) => {
  e.preventDefault();
  const files = Array.from(fileInput.files || []);
  if (!files.length) return;
  const st = document.getElementById('uploadStatus');
  uploadBtn.disabled = true;
  let ok = 0; const errors = [];
  for (let i = 0; i < files.length; i++) {
    const f = files[i];
    const r = await uploadOne(f, pct => { st.innerText = `Yükleniyor (${i + 1}/${files.length}): ${f.name} — %${pct}`; });
    if (r.ok && r.out.saved && r.out.saved.length) ok += r.out.saved.length;
    else errors.push(`${f.name}: ${r.status === 413 ? 'dosya çok büyük' : (r.out.message || 'yüklenemedi')}`);
  }
  st.innerText = `${ok} dosya kuyruğa eklendi.` + (errors.length ? ' Hata: ' + errors.join(' | ') : '');
  fileInput.value = ''; selectedList.innerHTML = ''; uploadBtn.disabled = false; refresh();
});
async function postAction(url, btn, confirmText) {
  if (confirmText && !confirm(confirmText)) return;
  if (btn) btn.disabled = true;
  try {
    const res = await fetch(url, { method: 'POST' });
    const out = await res.json().catch(() => ({}));
    document.getElementById('fixStatus').innerText = out.message || (res.ok ? 'Tamam' : 'Hata');
  } catch (err) {
    document.getElementById('fixStatus').innerText = 'Bağlantı hatası';
  }
  if (btn) btn.disabled = false;
  refresh();
}
document.getElementById('fixAllBtn').addEventListener('click', e =>
  postAction('/api/fix-all', e.target, 'Düzeltme sözlüğü ve temizlik tüm çıktılara uygulansın mı?'));
document.getElementById('files').addEventListener('click', e => {
  const b = e.target.closest('button[data-act]'); if (!b) return;
  const name = b.dataset.name;
  if (b.dataset.act === 'fix') postAction('/api/fix/' + name.split('/').map(encodeURIComponent).join('/'), b);
  if (b.dataset.act === 'reprocess') postAction('/api/reprocess/' + name.split('/').map(encodeURIComponent).join('/'), b,
    'Bu dosya baştan tekrar işlenecek (mevcut TXT/SRT/EPUB silinir). Devam?');
});
async function refresh() {
  try {
    const res = await fetch('/api/status');
    const d = await res.json();
    const statusEl = document.getElementById('status');
    statusEl.innerText = d.status;
    const s = d.status.toLowerCase();
    statusEl.className = 'badge' + (s.includes('hata') ? ' error' : s.includes('beklemede') ? '' : ' success');
    document.getElementById('meta').innerText = `Model: ${d.model} | Dil: ${d.lang}`;
    document.getElementById('current').innerText = d.current_file;
    const bar = document.getElementById('bar');
    bar.style.width = d.progress + '%'; bar.innerText = d.progress + '%';
    document.getElementById('timer').innerText = `Geçen süre: ${d.elapsed} sn` + (d.duration ? ` / Video: ${Math.round(d.duration/60)} dk` : '');
    document.getElementById('qcount').innerText = d.queue.length;
    document.getElementById('queue').innerHTML = d.queue.map(f => `<li>${esc(f)}</li>`).join('') || '<li>Bekleyen dosya yok</li>';
    const failed = d.failed || [];
    document.getElementById('failedCard').style.display = failed.length ? '' : 'none';
    document.getElementById('failed').innerHTML = failed.map(f => `<li>${esc(f.name)} <span class="err">(${f.count} deneme: ${esc(f.error)})</span></li>`).join('');
    document.getElementById('files').innerHTML = d.outputs.map(o => `
      <tr>
        <td>${esc(o.name)}</td>
        <td>${o.size} KB</td>
        <td><span class="format-badge txt">TXT</span>${o.has_srt ? '<span class="format-badge srt">SRT</span>' : ''}${o.has_epub ? '<span class="format-badge epub">EPUB</span>' : ''}</td>
        <td class="actions"><a class="btn sec" href="${fileUrl(o.txt)}" target="_blank">TXT Oku</a><a class="btn sec" href="${fileUrl(o.txt)}" download>TXT İndir</a>${o.has_srt ? `<a class="btn sec" href="${fileUrl(o.srt)}" download>SRT İndir</a>` : ''}${o.has_epub ? `<a class="btn sec" href="${fileUrl(o.epub)}" download>EPUB İndir</a>` : ''}<button class="btn warn" data-act="fix" data-name="${esc(o.name)}">Düzelt</button><button class="btn danger" data-act="reprocess" data-name="${esc(o.name)}">Tekrar İşle</button></td>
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
        if not f or not f.filename:
            continue
        fname = safe_filename(f.filename)
        if Path(fname).suffix.lower() not in VIDEO_EXTS:
            continue
        dest = unique_dest_path(UPLOAD_DIR, fname)
        # Önce gizli geçici ada yaz, bitince taşı: yarım dosya asla işlenmez
        tmp = UPLOAD_DIR / f".uploading_{int(time.time() * 1000)}_{dest.name}"
        try:
            f.save(str(tmp))
            tmp.rename(dest)
        except Exception as e:
            logger.error(f"Upload failed for {fname}: {e}")
            try:
                tmp.unlink()
            except OSError:
                pass
            return jsonify({"saved": saved, "message": f"Kaydedilemedi: {e}"}), 500
        saved.append(dest.name)
    if not saved:
        return jsonify({"saved": [], "message": "Desteklenmeyen dosya türü."}), 400
    return jsonify({"saved": saved, "message": f"{len(saved)} dosya kuyruğa eklendi."})


@app.route("/api/status")
def api_status():
    outputs = []
    if OUTPUT_DIR.exists():
        txts = [p for p in OUTPUT_DIR.rglob("*.txt") if p.is_file()]
        for txt_file in sorted(txts, key=lambda p: p.stat().st_mtime, reverse=True):
            rel_txt = txt_file.relative_to(OUTPUT_DIR).as_posix()
            srt_file = txt_file.with_suffix(".srt")
            epub_file = txt_file.with_suffix(".epub")
            has_srt = srt_file.exists()
            has_epub = epub_file.exists()
            outputs.append({
                "name": rel_txt, "txt": rel_txt,
                "srt": srt_file.relative_to(OUTPUT_DIR).as_posix() if has_srt else "",
                "epub": epub_file.relative_to(OUTPUT_DIR).as_posix() if has_epub else "",
                "has_srt": has_srt, "has_epub": has_epub,
                "size": round(txt_file.stat().st_size / 1024, 1),
            })
    with status_lock:
        data = dict(state)
    data["outputs"] = outputs
    return jsonify(data)


@app.route("/api/reprocess/<path:filename>", methods=["POST"])
def api_reprocess(filename):
    txt_path = resolve_output_txt(filename)
    if txt_path is None:
        return jsonify({"success": False, "message": "Geçersiz dosya yolu."}), 400
    rel_txt = txt_path.relative_to(OUTPUT_DIR.resolve()).as_posix()
    source, state_key = find_source_for_output(rel_txt)
    if source is None:
        return jsonify({"success": False, "message": "Kaynak video bulunamadı; çıktılar silinmedi."}), 404
    for fmt in ("txt", "srt", "epub"):
        p = txt_path.with_suffix(f".{fmt}")
        if p.exists():
            p.unlink()
    unmark_processed({state_key})
    failures.pop(state_key, None)
    epub_fallback_attempted.discard(txt_path)
    logger.info(f"Reprocessing requested for: {state_key}")
    return jsonify({"success": True, "message": f"{Path(rel_txt).stem} tekrar kuyruğa eklendi."})


@app.route("/api/fix/<path:filename>", methods=["POST"])
def api_fix(filename):
    txt_path = resolve_output_txt(filename)
    if txt_path is None or not txt_path.is_file():
        return jsonify({"success": False, "message": "Dosya bulunamadı."}), 404
    try:
        changed = fix_output(txt_path)
    except Exception as e:
        logger.error(f"Fix failed for {filename}: {e}")
        return jsonify({"success": False, "message": f"Düzeltme hatası: {e}"}), 500
    msg = "Düzeltildi." if any(changed.values()) else "Değişiklik gerekmedi."
    return jsonify({"success": True, "message": f"{txt_path.stem}: {msg}", "changed": changed})


fix_all_lock = threading.Lock()


def _fix_all_worker():
    with fix_all_lock:
        count = 0
        for txt in sorted(OUTPUT_DIR.rglob("*.txt")):
            try:
                if any(fix_output(txt).values()):
                    count += 1
            except Exception as e:
                logger.error(f"Fix failed for {txt}: {e}")
        logger.info(f"[DÜZELTME] Toplu düzeltme bitti, {count} dosya değişti.")


@app.route("/api/fix-all", methods=["POST"])
def api_fix_all():
    if fix_all_lock.locked():
        return jsonify({"success": False, "message": "Toplu düzeltme zaten çalışıyor."}), 409
    threading.Thread(target=_fix_all_worker, daemon=True).start()
    return jsonify({"success": True, "message": "Toplu düzeltme başladı (arka planda)."})


@app.route("/api/health")
def api_health():
    with status_lock:
        status = state["status"]
    degraded = "hata" in status.lower()
    return jsonify({"status": "degraded" if degraded else "healthy", "details": status, "model": MODEL_SIZE})


@app.route("/files/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)


if __name__ == "__main__":
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()
    app.run(host=config.host, port=config.port, threaded=True)
