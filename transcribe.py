#!/usr/bin/env python3
import os
import re
import json
import time
import threading
import subprocess
import logging
import wave
import numpy as np
from pathlib import Path
from flask import Flask, Response, send_file, send_from_directory, jsonify, request
from faster_whisper import WhisperModel
from config import config
from epub_generator import EPUBGenerator
from pdf_generator import generate_pdf
from text_cleanup import Corrections, clean_segments, clean_text, is_hallucination
from word_check import SuspectScanner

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
# PDF, OUTPUT_FORMATS'a dokunmadan da açılır (ZimaOS'taki mevcut ayarlar değiştirilmeden çalışsın diye)
if os.getenv("PDF_OUTPUT", "true").lower() == "true" and "pdf" not in OUTPUT_FORMATS:
    OUTPUT_FORMATS.append("pdf")
BEAM_SIZE = config.beam_size
VAD_MIN_SILENCE_MS = config.vad_min_silence_ms
SCAN_INTERVAL = max(1, config.scan_interval)
FILE_READY_WAIT = max(5, config.file_ready_wait)
MAX_FAILURES = int(os.getenv("MAX_FAILURES", "3"))
INITIAL_PROMPT = os.getenv("WHISPER_INITIAL_PROMPT", "").strip() or None
CORRECTIONS_FILE = Path(os.getenv("CORRECTIONS_FILE", str(MODELS_DIR / "duzeltmeler.txt")))
HOTWORDS_FILE = Path(os.getenv("HOTWORDS_FILE", str(MODELS_DIR / "ozel_kelimeler.txt")))
META_FILE = Path(os.getenv("META_FILE", str(MODELS_DIR / "output_meta.json")))
REQUEUE_FILE = Path(os.getenv("REQUEUE_FILE", str(MODELS_DIR / "requeue_files.txt")))
SKIPPED_FILE = Path(os.getenv("SKIPPED_FILE", str(MODELS_DIR / "skipped_files.txt")))
IGNORE_WORDS_FILE = Path(os.getenv("IGNORE_WORDS_FILE", str(MODELS_DIR / "yoksay_kelimeler.txt")))
# Whisper döngü (aynı cümleyi tekrar tekrar yazma) önleme ayarları
CONDITION_ON_PREVIOUS = os.getenv("CONDITION_ON_PREVIOUS_TEXT", "false").lower() == "true"
REPETITION_PENALTY = float(os.getenv("REPETITION_PENALTY", "1.0"))
NO_REPEAT_NGRAM = int(os.getenv("NO_REPEAT_NGRAM_SIZE", "0"))
HALLUCINATION_SILENCE = float(os.getenv("HALLUCINATION_SILENCE_THRESHOLD", "0") or 0)

VIDEO_EXTS = config.video_extensions
# yt-dlp birleştirme öncesi ara dosyalar: "Başlık.f137.mp4", "Başlık.f140.m4a", "Başlık.temp.mp4"
YTDLP_PARTIAL_RE = re.compile(r"\.(f\d+(-\d+)?|temp)\.[^.]+$", re.IGNORECASE)

config.ensure_dirs()

logging.basicConfig(level=getattr(logging, config.log_level.upper(), logging.INFO), format=config.log_format)
logger = logging.getLogger(__name__)

# Kalıcı günlük: konteyner yeniden başlasa da son olaylar /models/app.log'da kalır
try:
    from logging.handlers import RotatingFileHandler
    _fh = RotatingFileHandler(str(config.models_dir / "app.log"), maxBytes=2_000_000, backupCount=1, encoding="utf-8")
    _fh.setFormatter(logging.Formatter(config.log_format))
    logging.getLogger().addHandler(_fh)
except Exception as _e:
    logger.warning(f"Kalıcı günlük açılamadı: {_e}")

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
    "started_at": None,
    "model": MODEL_SIZE,
    "lang": LANGUAGE or "auto",
    "queue": [],
    "failed": [],
    "current_key": None,
    "skipped_count": 0,
    "heartbeat": None,     # işçi en son ne zaman ilerleme bildirdi (donma tespiti için)
    "docs_status": "",     # arka planda eksik EPUB/PDF üretimi (ana kuyruğu bloklamaz)
    "fix_progress": None,  # toplu düzeltme: {"done": n, "total": m, "changed": k}
}
# state_key -> {"count": int, "mtime": float, "error": str, "name": str}
FAILURES_FILE = Path(os.getenv("FAILURES_FILE", str(MODELS_DIR / "failures.json")))
INPROGRESS_FILE = Path(os.getenv("INPROGRESS_FILE", str(MODELS_DIR / "in_progress.json")))
MAX_CRASHES = int(os.getenv("MAX_CRASHES", "2"))


def _load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError, OSError):
        return default


def _save_json(path: Path, data):
    try:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        logging.getLogger(__name__).error(f"{path.name} yazılamadı: {e}")


# Hata sayaçları diske yazılır: konteyner yeniden başlasa da sıfırlanmaz
failures = _load_json(FAILURES_FILE, {})
epub_fallback_attempted = set()
cancel_requests = set()
priority_keys = set()  # "tekrar işle" ile sıranın başına alınanlar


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


skipped_lock = threading.Lock()


def load_skipped() -> set:
    with skipped_lock:
        try:
            return set(ln.strip() for ln in SKIPPED_FILE.read_text(encoding="utf-8").splitlines() if ln.strip())
        except FileNotFoundError:
            return set()


def add_skipped(keys):
    with skipped_lock:
        try:
            existing = set(ln.strip() for ln in SKIPPED_FILE.read_text(encoding="utf-8").splitlines() if ln.strip())
        except FileNotFoundError:
            existing = set()
        existing |= set(keys)
        SKIPPED_FILE.write_text("\n".join(sorted(existing)) + "\n", encoding="utf-8")


def clear_skipped():
    with skipped_lock:
        SKIPPED_FILE.write_text("", encoding="utf-8")


meta_lock = threading.Lock()
_infer_cache = {}


def _load_meta() -> dict:
    try:
        return json.loads(META_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}


def set_meta(rel_txt: str, **fields):
    with meta_lock:
        d = _load_meta()
        d.setdefault(rel_txt, {}).update(fields)
        META_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=0), encoding="utf-8")


def drop_meta(rel_txts):
    with meta_lock:
        d = _load_meta()
        changed = False
        for r in rel_txts:
            changed |= d.pop(r, None) is not None
        if changed:
            META_FILE.write_text(json.dumps(d, ensure_ascii=False, indent=0), encoding="utf-8")


def infer_model(txt_path: Path) -> str:
    """Kaydı olmayan eski çıktılar için tahmin: large-v3-turbo uzun satırlar (çok cümle) üretir,
    medium kısa satırlar. Ortalama satır uzunluğu ~85 karakterden büyükse turbo sayılır."""
    try:
        st = txt_path.stat()
    except FileNotFoundError:
        return ""
    key = (str(txt_path), st.st_mtime, st.st_size)
    if key not in _infer_cache:
        try:
            lines = [ln for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except OSError:
            lines = []
        avg = (sum(map(len, lines)) / len(lines)) if lines else 0
        _infer_cache[key] = "large-v3-turbo" if avg >= 85 else "medium"
    return _infer_cache[key]


requeue_lock = threading.Lock()


def load_requeue() -> dict:
    """Yeniden işlenecekler: state_key -> çıktı txt yolu (OUTPUT_DIR'e göre). Eski çıktılar yenisi gelene kadar durur."""
    with requeue_lock:
        try:
            lines = REQUEUE_FILE.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return {}
    out = {}
    for ln in lines:
        key, _, name = ln.partition("\t")
        if key.strip():
            out[key.strip()] = name.strip()
    return out


def _save_requeue(d: dict):
    REQUEUE_FILE.write_text("".join(f"{k}\t{v}\n" for k, v in d.items()), encoding="utf-8")


def add_requeue(pairs):
    with requeue_lock:
        d = {}
        try:
            for ln in REQUEUE_FILE.read_text(encoding="utf-8").splitlines():
                k, _, v = ln.partition("\t")
                if k.strip():
                    d[k.strip()] = v.strip()
        except FileNotFoundError:
            pass
        d.update(pairs)
        _save_requeue(d)


def remove_requeue(keys):
    keys = set(keys)
    with requeue_lock:
        try:
            lines = REQUEUE_FILE.read_text(encoding="utf-8").splitlines()
        except FileNotFoundError:
            return
        d = {}
        for ln in lines:
            k, _, v = ln.partition("\t")
            if k.strip() and k.strip() not in keys:
                d[k.strip()] = v.strip()
        _save_requeue(d)


class Cancelled(Exception):
    pass


def load_hotwords():
    """Whisper'a her pencerede ipucu olarak verilen özel isim/terim listesi."""
    words = []
    env = os.getenv("WHISPER_HOTWORDS", "").strip()
    if env:
        words.append(env)
    try:
        for ln in HOTWORDS_FILE.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                words.append(ln)
    except FileNotFoundError:
        pass
    return ", ".join(words) or None


def proper_nouns() -> frozenset:
    """Özel isim listesindeki kelimeler (büyük harfleri korunur)."""
    hw = load_hotwords() or ""
    from text_cleanup import _tr_lower
    words = set()
    for part in re.split(r"[,\n]", hw):
        for w in part.split():
            w = w.strip("\"'“”‘’().;:!?")
            if w[:1].isupper():
                words.add(_tr_lower(w.split("'")[0]))
    return frozenset(words)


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


CHUNK_SEC = int(os.getenv("CHUNK_SEC", "1200"))  # uzun sesler bu uzunlukta parçalara bölünür (0 = bölme)
FFMPEG_STALL_SEC = int(os.getenv("FFMPEG_STALL_SEC", "600"))  # bu kadar sn ilerleme yoksa ffmpeg durdurulur


def probe_duration(video_path: Path) -> float:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(video_path)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=60,
        ).stdout.decode().strip()
        return float(out) if out and out != "N/A" else 0.0
    except Exception:
        return 0.0


def extract_audio(video_path: Path, wav_path: Path, state_key: str = None):
    """Sesi WAV'a çıkarır. İlerlemeyi arayüze yansıtır, iptal edilebilir, takılırsa durdurulur."""
    total = probe_duration(video_path)
    if total:
        with status_lock:
            state["duration"] = round(total, 1)
    cmd = ["ffmpeg", "-nostdin", "-y", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
           "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-progress", "pipe:1", "-nostats", str(wav_path)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    err_lines = []
    threading.Thread(target=lambda: err_lines.extend(proc.stderr.read().decode("utf-8", "replace").splitlines()),
                     daemon=True).start()
    last_change = [time.time()]
    out_us = [0]

    def _read_progress():
        for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                try:
                    v = int(line.split("=", 1)[1])
                except ValueError:
                    continue
                if v > out_us[0]:
                    out_us[0] = v
                    last_change[0] = time.time()

    threading.Thread(target=_read_progress, daemon=True).start()
    while proc.poll() is None:
        time.sleep(1)
        if state_key and state_key in cancel_requests:
            proc.kill()
            proc.wait()
            raise Cancelled()
        if time.time() - last_change[0] > FFMPEG_STALL_SEC:
            proc.kill()
            proc.wait()
            raise RuntimeError(f"ffmpeg {FFMPEG_STALL_SEC} sn boyunca ilerlemedi (dosya bozuk olabilir)")
        secs = out_us[0] / 1_000_000
        with status_lock:
            if total > 0:
                pct = min(99, int(secs / total * 100))
                state["status"] = f"Ses ayrıştırılıyor (ffmpeg) %{pct}"
            else:
                state["status"] = f"Ses ayrıştırılıyor (ffmpeg) {int(secs // 60)} dk"
            state["heartbeat"] = time.time()
    if proc.returncode != 0:
        time.sleep(0.2)
        tail = [l for l in err_lines if l.strip()][-1:] or ["bilinmeyen hata"]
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


def _txt_lines(txt_path: Path):
    return [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def build_pdf_from_txt(txt_path: Path, pdf_path: Path) -> bool:
    try:
        return generate_pdf(_txt_lines(txt_path), txt_path.stem, pdf_path, config.epub_author)
    except Exception as e:
        logger.error(f"PDF build failed for {txt_path}: {e}")
        return False


def auto_generate_missing_docs():
    """Eski çıktılarda eksik EPUB/PDF varsa TXT'den üretir (her dosya için bir kez denenir)."""
    wanted = [f for f in ("epub", "pdf") if f in OUTPUT_FORMATS]
    if not wanted or not OUTPUT_DIR.exists():
        return
    for txt_file in sorted(OUTPUT_DIR.rglob("*.txt")):
        if txt_file in epub_fallback_attempted:
            continue
        try:
            st = txt_file.stat()
        except FileNotFoundError:
            continue
        if not txt_file.is_file() or st.st_size == 0:
            continue
        if time.time() - st.st_mtime < 300:
            continue  # yeni yazılmış: işçi EPUB/PDF'ini zaten üretiyor olabilir
        missing = [f for f in wanted
                   if not (txt_file.with_suffix(f".{f}").is_file() and txt_file.with_suffix(f".{f}").stat().st_size > 0)]
        if not missing:
            continue
        epub_fallback_attempted.add(txt_file)  # başarısız olursa her taramada tekrar denenmesin
        rel = txt_file.relative_to(OUTPUT_DIR).as_posix()
        logger.info(f"[OTO-BELGE] Eksik {', '.join(m.upper() for m in missing)} üretiliyor: {rel}")
        with status_lock:
            state["docs_status"] = f"Eksik {'/'.join(m.upper() for m in missing)} üretiliyor: {txt_file.stem}"
        try:
            if "epub" in missing:
                build_epub_from_txt(txt_file, txt_file.with_suffix(".epub"))
            if "pdf" in missing:
                build_pdf_from_txt(txt_file, txt_file.with_suffix(".pdf"))
        finally:
            with status_lock:
                state["docs_status"] = ""


def docs_loop():
    """Eksik EPUB/PDF üretimini ayrı iş parçacığında yapar; transkripsiyon kuyruğu beklemez."""
    time.sleep(20)
    while True:
        try:
            auto_generate_missing_docs()
        except Exception as e:
            logger.error(f"Oto-belge hatası: {e}")
            with status_lock:
                state["docs_status"] = ""
        time.sleep(30)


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
    skipped = load_skipped()
    requeue = load_requeue()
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
            if state_key in skipped:
                continue
            if state_key not in requeue:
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
                _drop_failure(state_key)
            display_name = f"[{source_name}] {rel_path.as_posix()}"
            if state_key in requeue:
                display_name += " (yenileme)"
            items.append((item, state_key, out_rel_path, display_name))
    # Sıra: önce "hemen tekrar işle" denenler, sonra web'den yüklenenler, sonra yeni modelle
    # yenilenecek eski dosyalar, en son yeni MeTube videoları (alfabetik)
    items.sort(key=lambda x: (0 if x[1] in priority_keys else 1 if x[1].startswith("manual:")
                              else 2 if x[1] in requeue else 3))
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
    entries = clean_segments(segments, corrections, proper_nouns())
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
    if "pdf" in OUTPUT_FORMATS:
        results["pdf"] = generate_pdf([t for _, _, t in entries], stem, target_dir / f"{stem}.pdf", config.epub_author)
    return results


def _record_failure(state_key, filepath, display_name, error):
    entry = failures.setdefault(state_key, {"count": 0, "mtime": 0, "error": "", "name": display_name})
    entry["count"] += 1
    entry["error"] = str(error)[:300]
    try:
        entry["mtime"] = filepath.stat().st_mtime
    except FileNotFoundError:
        pass
    _save_json(FAILURES_FILE, failures)


def _drop_failure(key):
    if failures.pop(key, None) is not None:
        _save_json(FAILURES_FILE, failures)


def recover_from_crash():
    """Önceki çalışma bir dosyanın ortasında çöktüyse (ör. bellek yetmedi) bunu hata sayar.
    MAX_CRASHES kez çöktüren dosya 'başarısız' listesine alınır, sonsuz döngü olmaz."""
    marker = _load_json(INPROGRESS_FILE, None)
    if not marker or not marker.get("key") or marker.get("done"):
        return
    key, name = marker["key"], marker.get("name", marker["key"])
    crashes = int(marker.get("crashes", 0)) + 1
    logger.warning(f"[ÇÖKME] Önceki çalışma şu dosyada yarıda kaldı ({crashes}. kez): {name}")
    entry = failures.setdefault(key, {"count": 0, "mtime": 0, "error": "", "name": name})
    entry["error"] = f"İşlenirken uygulama {crashes} kez çöktü (bellek yetmemiş olabilir)"
    entry["mtime"] = marker.get("mtime", 0)
    if crashes >= MAX_CRASHES:
        entry["count"] = max(entry["count"], MAX_FAILURES)
    _save_json(FAILURES_FILE, failures)
    _save_json(INPROGRESS_FILE, {"key": key, "name": name, "crashes": crashes, "mtime": entry["mtime"], "done": True})


def process_file(model, filepath: Path, state_key: str, out_rel_path: Path, display_name: str, force: bool = False):
    if not force and output_exists(filepath, out_rel_path):
        mark_processed(state_key)
        logger.info(f"[ATLANDI] Zaten mevcut: {display_name}")
        return True
    logger.info(f"[İŞLENİYOR] {display_name}")
    start_time = time.time()
    wav_path = TEMP_DIR / f"work_{os.getpid()}_{threading.get_ident()}.wav"
    with status_lock:
        state["status"] = "Ses ayrıştırılıyor (ffmpeg)..."
        state["heartbeat"] = start_time
        state["current_file"] = display_name
        state["progress"] = 0
        state["elapsed"] = 0
        state["duration"] = 0
        state["started_at"] = start_time
        state["current_key"] = state_key
    prev = _load_json(INPROGRESS_FILE, {}) or {}
    try:
        src_mtime = filepath.stat().st_mtime
    except FileNotFoundError:
        src_mtime = 0
    _save_json(INPROGRESS_FILE, {"key": state_key, "name": display_name, "mtime": src_mtime,
                                 "crashes": prev.get("crashes", 0) if prev.get("key") == state_key else 0})
    try:
        extract_audio(filepath, wav_path, state_key)
        if state_key in cancel_requests:
            raise Cancelled()
        with wave.open(str(wav_path), "rb") as wf:
            sr = wf.getframerate()
            total_frames = wf.getnframes()
        total_dur = round(total_frames / sr, 1) if sr else 0
        chunk_frames = int(CHUNK_SEC * sr) if CHUNK_SEC > 0 else total_frames
        n_chunks = max(1, -(-total_frames // max(1, chunk_frames)))
        with status_lock:
            state["duration"] = total_dur
            state["progress"] = 0
        segments_list = []
        info = None
        hotwords = load_hotwords()
        # Uzun videolar parça parça işlenir: tüm saatlerce sesi tek seferde belleğe alıp VAD'dan
        # geçirmek 8 GB sınırını aşıp konteyneri çökertiyor, dosya da sonsuza dek baştan başlıyordu.
        for ci in range(n_chunks):
            if state_key in cancel_requests:
                raise Cancelled()
            offset = ci * chunk_frames / sr
            with wave.open(str(wav_path), "rb") as wf:
                wf.setpos(ci * chunk_frames)
                raw = wf.readframes(chunk_frames)
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            del raw
            if audio.size < sr // 2:
                continue
            part = f" (parça {ci + 1}/{n_chunks})" if n_chunks > 1 else ""
            mi = mem_info()
            logger.info(f"[PARÇA {ci + 1}/{n_chunks}] {display_name} · konteyner {mi['container_mb']} MB"
                        f" · sunucuda boş {mi['server_free_mb']} MB")
            with status_lock:
                state["status"] = f"Konuşma bölümleri aranıyor{part}..."
                state["heartbeat"] = time.time()
            segments, chunk_info = model.transcribe(
                audio,
                language=LANGUAGE,
                beam_size=BEAM_SIZE,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=VAD_MIN_SILENCE_MS),
                initial_prompt=INITIAL_PROMPT,
                hotwords=hotwords,
                condition_on_previous_text=CONDITION_ON_PREVIOUS,
                repetition_penalty=REPETITION_PENALTY,
                no_repeat_ngram_size=NO_REPEAT_NGRAM,
                word_timestamps=HALLUCINATION_SILENCE > 0,
                hallucination_silence_threshold=HALLUCINATION_SILENCE or None,
            )
            info = info or chunk_info
            for seg in segments:
                if state_key in cancel_requests:
                    raise Cancelled()
                segments_list.append(_Seg(seg.start + offset, seg.end + offset, seg.text))
                with status_lock:
                    state["status"] = f"Metne dönüştürülüyor{part}..."
                    if total_dur > 0:
                        state["progress"] = min(99, int(((seg.end + offset) / total_dur) * 100))
                    state["elapsed"] = round(time.time() - start_time, 1)
                    state["heartbeat"] = time.time()
            del audio
            with status_lock:
                if total_dur > 0:
                    state["progress"] = min(99, int(min(total_frames, (ci + 1) * chunk_frames) / total_frames * 100))
        with status_lock:
            state["status"] = "Dosyalar yazılıyor (TXT/SRT/EPUB/PDF)..."
            state["heartbeat"] = time.time()
        write_results = write_outputs(segments_list, filepath, out_rel_path, total_dur)
        invalidate_outputs_cache()
        required = set(OUTPUT_FORMATS)
        successful = {fmt for fmt, ok in write_results.items() if ok}
        if required.issubset(successful):
            mark_processed(state_key)
            remove_requeue([state_key])
            set_meta((out_rel_path.parent / f"{filepath.stem}.txt").as_posix(), model=MODEL_SIZE, at=int(time.time()))
            _drop_failure(state_key)
            elapsed = round(time.time() - start_time, 1)
            logger.info(f"[TAMAMLANDI] {display_name} | Dil: {getattr(info, 'language', LANGUAGE)} | Süre: {elapsed} sn | Çıktılar: {', '.join(sorted(successful))}")
            with status_lock:
                state["status"] = f"Tamamlandı: {filepath.stem}"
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
    except Cancelled:
        logger.info(f"[İPTAL] {display_name}")
        with status_lock:
            state["status"] = "İptal edildi"
        return False
    except Exception as e:
        logger.error(f"[HATA] {display_name}: {e}")
        _record_failure(state_key, filepath, display_name, e)
        with status_lock:
            state["status"] = f"Hata: {e}"
        return False
    finally:
        cancel_requests.discard(state_key)
        _save_json(INPROGRESS_FILE, {})  # normal bitti (başarılı/hatalı/iptal): çökme sayılmaz
        with status_lock:
            state["current_key"] = None
            # bitmiş dosya ekranda "işleniyor" gibi asılı kalmasın
            state["current_file"] = "-"
            state["started_at"] = None
            state["progress"] = 0
            state["duration"] = 0
        if wav_path.exists():
            try:
                wav_path.unlink()
            except Exception:
                pass


def _failed_list():
    return [
        {"key": k, "name": f["name"], "count": f["count"], "error": f["error"]}
        for k, f in failures.items() if f["count"] >= MAX_FAILURES
    ]


def worker_loop():
    with status_lock:
        state["status"] = f"Model yükleniyor ({MODEL_SIZE})..."
    logger.info(f"[BAŞLATILIYOR] Model yükleniyor: {MODEL_SIZE} ({COMPUTE_TYPE}, {CPU_THREADS} thread)...")
    recover_from_crash()
    with status_lock:
        state["failed"] = _failed_list()
    model, attempt = None, 0
    while model is None:
        attempt += 1
        try:
            model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE,
                                 cpu_threads=CPU_THREADS, download_root=str(MODELS_DIR))
        except Exception as e:
            # eskiden burada işçi tamamen duruyordu ve arayüz sonsuza dek bekliyordu
            logger.error(f"Model yüklenemedi (deneme {attempt}): {e}")
            with status_lock:
                state["status"] = f"Model hatası (60 sn sonra tekrar denenecek): {str(e)[:200]}"
            time.sleep(60)
            with status_lock:
                state["status"] = f"Model yükleniyor ({MODEL_SIZE}), deneme {attempt + 1}..."
    logger.info("[HAZIR] MeTube, yerel klasör ve çoklu web yükleme izleniyor...")
    threading.Thread(target=docs_loop, daemon=True).start()
    while True:
        try:
            with status_lock:
                state["heartbeat"] = time.time()
            pending = collect_pending()
            with status_lock:
                state["queue"] = [{"key": x[1], "name": x[3]} for x in pending]
                state["failed"] = _failed_list()
                state["skipped_count"] = len(load_skipped())
                if not pending:
                    state["status"] = "Beklemede (Yeni dosya bekleniyor)"
                    state["current_file"] = "-"
                    state["progress"] = 0
                    state["duration"] = 0
                    state["started_at"] = None
            requeue_now = load_requeue()
            for filepath, state_key, out_rel_path, display_name in pending:
                force = state_key in requeue_now
                if not force and output_exists(filepath, out_rel_path):
                    mark_processed(state_key)
                    continue
                if not is_file_ready(filepath):
                    continue
                skipped_now = load_skipped()
                if state_key in skipped_now or not filepath.exists():
                    continue  # bu taramada arayüzden kaldırılmış
                if force and state_key not in load_requeue():
                    continue  # yenileme arayüzden geri alınmış
                process_file(model, filepath, state_key, out_rel_path, display_name, force=force)
                priority_keys.discard(state_key)
                with status_lock:
                    state["queue"] = [q for q in state["queue"] if q["key"] != state_key]
                    state["failed"] = _failed_list()
                break  # her dosyadan sonra yeniden tara: yeni yüklenen / tekrar işlenen öne geçsin
            else:
                if pending:
                    # sırada dosya var ama hiçbiri hazır değil (indirme/yükleme sürüyor)
                    with status_lock:
                        state["status"] = f"Beklemede ({len(pending)} dosya indirmenin bitmesini bekliyor)"
                        state["current_file"] = "-"
                        state["started_at"] = None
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
        entries = clean_segments(segs, corrections, proper_nouns())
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
    if "pdf" in OUTPUT_FORMATS and (changed.get("txt") or changed.get("srt") or not txt_path.with_suffix(".pdf").exists()):
        changed["pdf"] = build_pdf_from_txt(txt_path, txt_path.with_suffix(".pdf"))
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

INDEX_HTML = (Path(__file__).parent / "index.html").read_text(encoding="utf-8")
ICON_PATH = Path(__file__).parent / "icon.png"


@app.route("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


@app.route("/icon.png")
def icon():
    if ICON_PATH.is_file():
        return send_file(ICON_PATH, mimetype="image/png", max_age=86400)
    return ("", 404)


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


_outputs_cache = {"at": 0.0, "data": []}
_outputs_lock = threading.Lock()
OUTPUTS_CACHE_SEC = float(os.getenv("OUTPUTS_CACHE_SEC", "6"))


def invalidate_outputs_cache():
    _outputs_cache["at"] = 0.0


def list_outputs():
    """Kütüphane listesi. Her 3 sn'lik yoklamada tüm klasörü taramamak için kısa süre önbelleğe alınır;
    aynı anda gelen istekler tek taramayı paylaşır (eskiden istekler üst üste binip arayüzü donduruyordu)."""
    if time.time() - _outputs_cache["at"] < OUTPUTS_CACHE_SEC:
        return _outputs_cache["data"]
    with _outputs_lock:
        if time.time() - _outputs_cache["at"] < OUTPUTS_CACHE_SEC:
            return _outputs_cache["data"]
        try:
            data = _build_outputs()
        except Exception as e:
            logger.error(f"Çıktı listesi okunamadı: {e}")
            data = _outputs_cache["data"]
        _outputs_cache["data"] = data
        _outputs_cache["at"] = time.time()
        return data


def _build_outputs():
    outputs = []
    requeued_names = set(load_requeue().values())
    meta = _load_meta()
    if OUTPUT_DIR.exists():
        txts = []
        for p in OUTPUT_DIR.rglob("*.txt"):
            try:
                if p.is_file():
                    txts.append((p.stat().st_mtime, p))
            except OSError:
                pass
        for _, txt_file in sorted(txts, key=lambda x: x[0], reverse=True):
            rel_txt = txt_file.relative_to(OUTPUT_DIR).as_posix()
            srt_file = txt_file.with_suffix(".srt")
            epub_file = txt_file.with_suffix(".epub")
            pdf_file = txt_file.with_suffix(".pdf")
            has_srt = srt_file.exists()
            has_epub = epub_file.exists()
            has_pdf = pdf_file.exists()
            parent = Path(rel_txt).parent.as_posix()
            outputs.append({
                "name": rel_txt, "txt": rel_txt,
                "title": txt_file.stem,
                "requeued": rel_txt in requeued_names,
                "model": (meta.get(rel_txt) or {}).get("model") or infer_model(txt_file),
                "model_known": bool((meta.get(rel_txt) or {}).get("model")),
                "folder": "" if parent == "." else parent,
                "mtime": int(txt_file.stat().st_mtime),
                "srt": srt_file.relative_to(OUTPUT_DIR).as_posix() if has_srt else "",
                "epub": epub_file.relative_to(OUTPUT_DIR).as_posix() if has_epub else "",
                "pdf": pdf_file.relative_to(OUTPUT_DIR).as_posix() if has_pdf else "",
                "has_srt": has_srt, "has_epub": has_epub, "has_pdf": has_pdf,
                "size": round(txt_file.stat().st_size / 1024, 1),
            })
    return outputs


@app.after_request
def _invalidate_after_change(resp):
    if request.method == "POST":
        invalidate_outputs_cache()  # silme/yenileme/düzeltme sonrası liste hemen güncellensin
    return resp


@app.route("/api/status")
def api_status():
    with status_lock:
        data = dict(state)
        data["queue"] = list(state["queue"])
        data["failed"] = list(state["failed"])
    data["outputs"] = list_outputs()
    data["server_time"] = time.time()
    hour = time.time() - 3600
    data["restarts_last_hour"] = unexpected_restarts()
    return jsonify(data)


@app.route("/api/corrections", methods=["GET"])
def api_corrections_get():
    try:
        content = CORRECTIONS_FILE.read_text(encoding="utf-8") if CORRECTIONS_FILE.exists() else ""
    except OSError as e:
        return jsonify({"message": f"Okunamadı: {e}"}), 500
    return jsonify({"content": content, "rules": corrections.rule_count()})


@app.route("/api/hotwords", methods=["GET"])
def api_hotwords_get():
    try:
        content = HOTWORDS_FILE.read_text(encoding="utf-8") if HOTWORDS_FILE.exists() else ""
    except OSError as e:
        return jsonify({"message": f"Okunamadı: {e}"}), 500
    return jsonify({"content": content})


@app.route("/api/hotwords", methods=["POST"])
def api_hotwords_set():
    data = request.get_json(silent=True) or {}
    content = data.get("content")
    if not isinstance(content, str) or len(content) > 20_000:
        return jsonify({"message": "Geçersiz içerik (en fazla 20.000 karakter)."}), 400
    try:
        HOTWORDS_FILE.write_text(content.replace("\r\n", "\n"), encoding="utf-8")
    except OSError as e:
        return jsonify({"message": f"Kaydedilemedi: {e}"}), 500
    return jsonify({"message": "Özel kelimeler kaydedildi."})


@app.route("/api/corrections", methods=["POST"])
def api_corrections_set():
    data = request.get_json(silent=True) or {}
    content = data.get("content")
    if not isinstance(content, str) or len(content) > 1_000_000:
        return jsonify({"message": "Geçersiz içerik."}), 400
    try:
        CORRECTIONS_FILE.write_text(content.replace("\r\n", "\n"), encoding="utf-8")
    except OSError as e:
        return jsonify({"message": f"Kaydedilemedi: {e}"}), 500
    return jsonify({"message": "Kaydedildi.", "rules": corrections.rule_count()})


@app.route("/api/reprocess/<path:filename>", methods=["POST"])
def api_reprocess(filename):
    txt_path = resolve_output_txt(filename)
    if txt_path is None:
        return jsonify({"success": False, "message": "Geçersiz dosya yolu."}), 400
    rel_txt = txt_path.relative_to(OUTPUT_DIR.resolve()).as_posix()
    source, state_key = find_source_for_output(rel_txt)
    if source is None:
        return jsonify({"success": False, "message": "Kaynak video bulunamadı; çıktılar silinmedi."}), 404
    for fmt in ("txt", "srt", "epub", "pdf"):
        p = txt_path.with_suffix(f".{fmt}")
        if p.exists():
            p.unlink()
    unmark_processed({state_key})
    priority_keys.add(state_key)
    with status_lock:  # sıra listesinde hemen, şu an işlenenin arkasında görünsün
        q = [x for x in state["queue"] if x["key"] != state_key]
        pos = 1 if q and q[0]["key"] == state["current_key"] else 0
        src, _, rel = state_key.partition(":")
        q.insert(pos, {"key": state_key, "name": f"[{src}] {rel}"})
        state["queue"] = q
    _drop_failure(state_key)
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
        txts = sorted(OUTPUT_DIR.rglob("*.txt"))
        try:
            for i, txt in enumerate(txts):
                with status_lock:
                    state["fix_progress"] = {"done": i, "total": len(txts), "changed": count}
                try:
                    if any(fix_output(txt).values()):
                        count += 1
                except Exception as e:
                    logger.error(f"Fix failed for {txt}: {e}")
        finally:
            with status_lock:
                state["fix_progress"] = {"done": len(txts), "total": len(txts), "changed": count, "finished": time.time()}
            invalidate_outputs_cache()
        logger.info(f"[DÜZELTME] Toplu düzeltme bitti, {count} dosya değişti.")


def start_fix_all() -> bool:
    if fix_all_lock.locked():
        return False
    threading.Thread(target=_fix_all_worker, daemon=True).start()
    return True


@app.route("/api/fix-all", methods=["POST"])
def api_fix_all():
    if not start_fix_all():
        return jsonify({"success": False, "message": "Toplu düzeltme zaten çalışıyor."}), 409
    return jsonify({"success": True, "message": "Toplu düzeltme başladı (arka planda)."})


# ---------------------------------------------------------------------------
# Şüpheli kelimeler
# ---------------------------------------------------------------------------

suspects = SuspectScanner(OUTPUT_DIR, load_hotwords, corrections, IGNORE_WORDS_FILE)


@app.route("/api/suspects", methods=["GET"])
def api_suspects():
    return jsonify(suspects.snapshot())


@app.route("/api/suspects/scan", methods=["POST"])
def api_suspects_scan():
    started = suspects.start()
    return jsonify({"success": True, "message": "Tarama başladı." if started else "Tarama zaten sürüyor."})


@app.route("/api/suspects/ignore", methods=["POST"])
def api_suspects_ignore():
    words = (request.get_json(silent=True) or {}).get("words")
    if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
        return jsonify({"message": "Geçersiz istek."}), 400
    n = suspects.add_ignored(words)
    return jsonify({"success": True, "message": f"{n} kelime yoksayıldı."})


@app.route("/api/corrections/add", methods=["POST"])
def api_corrections_add():
    data = request.get_json(silent=True) or {}
    rules = data.get("rules")
    if not isinstance(rules, list) or len(rules) > 2000:
        return jsonify({"message": "Geçersiz istek."}), 400
    try:
        parsed = [(str(r.get("wrong", "")), str(r.get("right", "")), bool(r.get("star"))) for r in rules if isinstance(r, dict)]
        n = corrections.add_rules(parsed)
    except OSError as e:
        return jsonify({"message": f"Kaydedilemedi: {e}"}), 500
    msg = f"Sözlüğe {n} kural eklendi."
    if n and data.get("apply"):
        msg += " Tüm dosyalara uygulanıyor…" if start_fix_all() else " (Toplu düzeltme zaten sürüyor.)"
    return jsonify({"success": True, "message": msg, "added": n, "rules": corrections.rule_count()})


def _source_path_for_key(key: str):
    source, _, rel = key.partition(":")
    base = {"metube": METUBE_DIR, "manual": MANUAL_DIR}.get(source)
    if base is None or not rel:
        return None, None
    path = (base / rel).resolve()
    if base.resolve() not in path.parents:
        return None, None
    return source, path


@app.route("/api/queue/remove", methods=["POST"])
def api_queue_remove():
    """Sıradaki (veya şu an işlenen) dosyaları işlenmeden kaldırır.

    manual (web'den yüklenen) dosyalar diskten silinir; MeTube klasörü salt okunur
    bağlandığı için oradaki dosyalar 'atlananlar' listesine alınır.
    """
    data = request.get_json(silent=True) or {}
    keys = data.get("keys")
    if data.get("all"):
        with status_lock:
            keys = [q["key"] for q in state["queue"]]
    if not isinstance(keys, list) or not keys:
        return jsonify({"message": "Kaldırılacak dosya seçilmedi."}), 400
    deleted, skipped, unrequeued = 0, [], []
    requeue = load_requeue()
    for key in keys:
        if not isinstance(key, str):
            continue
        if key in requeue:
            # Yenileme sırasından çıkar; eski çıktı kalır, kaynak dosyaya dokunulmaz
            unrequeued.append(key)
            with status_lock:
                if state["current_key"] == key:
                    cancel_requests.add(key)
            continue
        source, path = _source_path_for_key(key)
        if source is None:
            continue
        with status_lock:
            if state["current_key"] == key:
                cancel_requests.add(key)  # şu an işleniyorsa yarıda kes
        _drop_failure(key)
        if source == "manual":
            try:
                path.unlink()
                deleted += 1
                continue
            except FileNotFoundError:
                continue
            except OSError:
                pass  # silinemezse atla listesine al
        skipped.append(key)
    if skipped:
        add_skipped(skipped)
    if unrequeued:
        remove_requeue(unrequeued)
    with status_lock:
        removed = set(keys)
        state["queue"] = [q for q in state["queue"] if q["key"] not in removed]
        state["failed"] = [f for f in state["failed"] if f["key"] not in removed]
        state["skipped_count"] = len(load_skipped())
    parts = []
    if deleted:
        parts.append(f"{deleted} yüklenen dosya silindi")
    if skipped:
        parts.append(f"{len(skipped)} MeTube dosyası atlanacak")
    if unrequeued:
        parts.append(f"{len(unrequeued)} dosyanın yenilenmesi iptal edildi (eski metin duruyor)")
    logger.info(f"[KALDIRILDI] silinen={deleted} atlanan={len(skipped)}")
    return jsonify({"success": True, "message": (", ".join(parts) or "Değişiklik yok") + "."})


@app.route("/api/outputs/requeue", methods=["POST"])
def api_outputs_requeue():
    """Seçilen hazır dosyaları güncel modelle yeniden işlemek için yeni MeTube videolarının ÖNÜNE ekler.
    Eski TXT/PDF/EPUB/SRT yenisi gelene kadar silinmez."""
    data = request.get_json(silent=True) or {}
    names = data.get("names")
    if not isinstance(names, list) or not names:
        return jsonify({"message": "Dosya seçilmedi."}), 400
    pairs, missing = {}, 0
    for name in names:
        txt_path = resolve_output_txt(name) if isinstance(name, str) else None
        if txt_path is None:
            continue
        rel_txt = txt_path.relative_to(OUTPUT_DIR.resolve()).as_posix()
        _, state_key = find_source_for_output(rel_txt)
        if not state_key:
            missing += 1
            continue
        pairs[state_key] = rel_txt
        _drop_failure(state_key)
    if pairs:
        add_requeue(pairs)
        with status_lock:  # sıra listesinde hemen görünsün (bir sonraki taramayı beklemeden)
            have = {q["key"] for q in state["queue"]}
            for k in pairs:
                if k not in have:
                    src, _, rel = k.partition(":")
                    # şu an işlenenin hemen arkasına (yeni MeTube videolarının önüne)
                    pos = 1 if state["queue"] and state["queue"][0]["key"] == state["current_key"] else 0
                    while pos < len(state["queue"]) and (state["queue"][pos]["key"].startswith("manual:")
                                                         or state["queue"][pos]["name"].endswith("(yenileme)")):
                        pos += 1
                    state["queue"].insert(pos, {"key": k, "name": f"[{src}] {rel} (yenileme)"})
    msg = f"{len(pairs)} dosya yeni videolardan önce yenilenecek; eski metinler yenisi gelene kadar duruyor."
    if missing:
        msg += f" {missing} dosyanın kaynak videosu bulunamadı."
    logger.info(f"[YENİLEME] {len(pairs)} dosya sıraya alındı, {missing} kaynaksız")
    return jsonify({"success": bool(pairs), "message": msg}), (200 if pairs else 404)


@app.route("/api/skipped/restore", methods=["POST"])
def api_skipped_restore():
    n = len(load_skipped())
    clear_skipped()
    cancel_requests.clear()
    with status_lock:
        state["skipped_count"] = 0
    return jsonify({"success": True, "message": f"{n} atlanan dosya tekrar sıraya alınacak."})


@app.route("/api/outputs/delete", methods=["POST"])
def api_outputs_delete():
    data = request.get_json(silent=True) or {}
    names = data.get("names")
    if not isinstance(names, list) or not names:
        return jsonify({"message": "Silinecek dosya seçilmedi."}), 400
    count = 0
    for name in names:
        txt_path = resolve_output_txt(name) if isinstance(name, str) else None
        if txt_path is None:
            continue
        rel_txt = txt_path.relative_to(OUTPUT_DIR.resolve()).as_posix()
        _, state_key = find_source_for_output(rel_txt)
        if state_key:
            mark_processed(state_key)  # kaynak video duruyorsa yeniden işlenmesin
            remove_requeue([state_key])
        drop_meta([rel_txt])
        removed = False
        for fmt in ("txt", "srt", "epub", "pdf"):
            p = txt_path.with_suffix(f".{fmt}")
            if p.exists():
                p.unlink()
                removed = True
        epub_fallback_attempted.discard(txt_path)
        count += removed
        # boş kalan alt klasörü temizle
        parent = txt_path.parent
        try:
            if parent != OUTPUT_DIR.resolve() and not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass
    logger.info(f"[SİLİNDİ] {count} çıktı")
    return jsonify({"success": True, "message": f"{count} dosya silindi."})


@app.route("/api/outputs/download", methods=["POST"])
def api_outputs_download():
    """Seçilen çıktıları tek ZIP (klasör) olarak indirir. Form ile gönderilir: names (JSON liste), formats (virgüllü)."""
    import tempfile
    import zipfile
    try:
        names = json.loads(request.form.get("names") or "[]")
    except ValueError:
        names = []
    fmts = [f for f in (request.form.get("formats") or "txt,pdf,epub,srt").split(",") if f in ("txt", "pdf", "epub", "srt")]
    if not isinstance(names, list) or not names or not fmts:
        return jsonify({"message": "İndirilecek dosya seçilmedi."}), 400
    root = OUTPUT_DIR.resolve()
    files = []
    for name in names:
        txt_path = resolve_output_txt(name) if isinstance(name, str) else None
        if txt_path is None:
            continue
        for fmt in fmts:
            p = txt_path.with_suffix(f".{fmt}")
            if p.is_file():
                files.append((p, p.relative_to(root).as_posix()))
    if not files:
        return jsonify({"message": "Seçilen formatta dosya yok."}), 404
    stamp = time.strftime("%Y-%m-%d_%H%M")
    folder = f"Dedplay-Video-Text_{stamp}"
    tmp = tempfile.NamedTemporaryFile(prefix="indir_", suffix=".zip", dir=str(TEMP_DIR), delete=False)
    tmp.close()
    try:
        with zipfile.ZipFile(tmp.name, "w", allowZip64=True) as zf:
            for p, arc in files:
                # metinler sıkıştırılır; PDF/EPUB zaten sıkıştırılmış, olduğu gibi eklenir (hızlı)
                ctype = zipfile.ZIP_DEFLATED if p.suffix in (".txt", ".srt") else zipfile.ZIP_STORED
                zf.write(p, f"{folder}/{arc}", compress_type=ctype)
    except Exception as e:
        Path(tmp.name).unlink(missing_ok=True)
        logger.error(f"ZIP oluşturulamadı: {e}")
        return jsonify({"message": f"ZIP oluşturulamadı: {e}"}), 500

    def stream(path=tmp.name):
        try:
            with open(path, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    yield chunk
        finally:
            Path(path).unlink(missing_ok=True)

    size = Path(tmp.name).stat().st_size
    logger.info(f"[İNDİR] {len(names)} çıktı, {len(files)} dosya, {size // 1024} KB")
    return Response(stream(), mimetype="application/zip", headers={
        "Content-Disposition": f'attachment; filename="{folder}.zip"', "Content-Length": str(size)})


@app.route("/api/health")
def api_health():
    with status_lock:
        status = state["status"]
    degraded = "hata" in status.lower()
    return jsonify({"status": "degraded" if degraded else "healthy", "details": status, "model": MODEL_SIZE})


@app.route("/files/<path:filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_DIR, filename)

# ---------------------------------------------------------------------------
# Tanılama: yeniden başlama sayısı, çökme öncesi bellek, disk, son günlük satırları
# ---------------------------------------------------------------------------
BOOTS_FILE = MODELS_DIR / "boots.json"
PULSE_FILE = MODELS_DIR / "pulse.json"
BOOT_TIME = time.time()


def _read_int(path):
    try:
        v = Path(path).read_text().strip()
        return None if v == "max" else int(v)
    except Exception:
        return None


def mem_info():
    """Konteynerin bellek kullanımı (cgroup v2 / v1) ve sunucunun toplam/boş belleği, MB cinsinden."""
    mb = lambda b: round(b / 1048576) if b else b
    cur = _read_int("/sys/fs/cgroup/memory.current") or _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    lim = _read_int("/sys/fs/cgroup/memory.max") or _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    if lim and lim > 1 << 50:
        lim = None
    rss = None
    try:
        for ln in Path("/proc/self/status").read_text().splitlines():
            if ln.startswith("VmRSS:"):
                rss = int(ln.split()[1]) * 1024
    except Exception:
        pass
    host_total = host_avail = None
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemTotal:"):
                host_total = int(ln.split()[1]) * 1024
            elif ln.startswith("MemAvailable:"):
                host_avail = int(ln.split()[1]) * 1024
    except Exception:
        pass
    oom = None
    try:
        for ln in Path("/sys/fs/cgroup/memory.events").read_text().splitlines():
            if ln.startswith("oom_kill "):
                oom = int(ln.split()[1])
    except Exception:
        pass
    return {"app_mb": mb(rss), "container_mb": mb(cur), "limit_mb": mb(lim),
            "server_total_mb": mb(host_total), "server_free_mb": mb(host_avail), "oom_kills": oom}


def pulse_loop():
    """Her 5 sn'de son durumu diske yazar; uygulama aniden ölürse bir sonraki açılışta neyin içindeyken öldüğü görülür."""
    while True:
        try:
            with status_lock:
                snap = {"status": state["status"], "file": state["current_file"], "progress": state["progress"]}
            snap.update(mem_info())
            snap["at"] = time.time()
            prev = _load_json(PULSE_FILE, {}) or {}
            snap["peak_container_mb"] = max(snap.get("container_mb") or 0,
                                            prev.get("peak_container_mb", 0) if prev.get("boot") == BOOT_TIME else 0)
            snap["boot"] = BOOT_TIME
            _save_json(PULSE_FILE, snap)
        except Exception:
            pass
        time.sleep(5)


def record_boot():
    last = _load_json(PULSE_FILE, None)
    boots = _load_json(BOOTS_FILE, [])
    entry = {"at": BOOT_TIME}
    if last and last.get("graceful"):
        entry["graceful"] = True
    elif last and last.get("at"):
        entry["previous_run"] = {k: last.get(k) for k in ("at", "status", "file", "progress", "container_mb",
                                                         "peak_container_mb", "limit_mb", "server_free_mb", "oom_kills")}
        entry["previous_run"]["lived_sec"] = round(last["at"] - (last.get("boot") or last["at"]))
        logger.warning(f"[YENİDEN BAŞLADI] Önceki çalışma son durumu: {entry['previous_run']}")
    boots = (boots + [entry])[-30:]
    _save_json(BOOTS_FILE, boots)


def unexpected_restarts(window=3600):
    """Son 1 saatte, önceki çalışma normal kapatılmadan (çökme/öldürülme) gerçekleşen açılış sayısı."""
    since = time.time() - window
    return sum(1 for b in _load_json(BOOTS_FILE, []) if b.get("at", 0) > since and b.get("previous_run"))


def _fmt_t(ts):
    return time.strftime("%d.%m %H:%M:%S", time.localtime(ts)) if ts else "-"


@app.route("/api/diag")
def api_diag():
    boots = _load_json(BOOTS_FILE, [])
    hour = time.time() - 3600
    disk = {}
    for name, d in (("temp", TEMP_DIR), ("output", OUTPUT_DIR), ("models", MODELS_DIR)):
        try:
            st = os.statvfs(d)
            disk[name + "_free_gb"] = round(st.f_bavail * st.f_frsize / 1e9, 1)
        except OSError:
            pass
    return jsonify({"uptime_sec": round(time.time() - BOOT_TIME), "restarts_last_hour": unexpected_restarts(),
                    "memory": mem_info(), "disk": disk, "boots": boots[-10:]})


@app.route("/diag")
def diag_page():
    """Tarayıcıda okunabilir düz metin tanılama sayfası: http://SUNUCU:8049/diag"""
    d = api_diag().get_json()
    m = d["memory"]
    out = ["DEDPLAY VIDEO-TEXT — TANILAMA", "=" * 40,
           f"Çalışma süresi: {d['uptime_sec'] // 60} dk {d['uptime_sec'] % 60} sn",
           f"Son 1 saatte yeniden başlama: {max(0, d['restarts_last_hour'])}",
           f"Bellek: uygulama {m['app_mb']} MB · konteyner {m['container_mb']} / {m['limit_mb'] or 'sınırsız'} MB"
           f" · sunucuda boş {m['server_free_mb']} / {m['server_total_mb']} MB · OOM sayısı {m['oom_kills']}",
           f"Disk boş (GB): {d['disk']}", "", "SON AÇILIŞLAR (önceki çalışma kapanmadan hemen önceki durum):"]
    for b in reversed(d["boots"]):
        pr = b.get("previous_run")
        if b.get("graceful"):
            out.append(f"  {_fmt_t(b['at'])}  açıldı (önceki çalışma normal kapatıldı: güncelleme/yeniden başlatma)")
            continue
        if not pr:
            out.append(f"  {_fmt_t(b['at'])}  açıldı (önceki kayıt yok)")
            continue
        out.append(f"  {_fmt_t(b['at'])}  açıldı · önceki çalışma {pr.get('lived_sec')} sn yaşadı, son nabız {_fmt_t(pr.get('at'))}")
        out.append(f"      durum: {pr.get('status')} · dosya: {pr.get('file')} · %{pr.get('progress')}")
        out.append(f"      bellek: {pr.get('container_mb')} MB (zirve {pr.get('peak_container_mb')} MB, sınır {pr.get('limit_mb')})"
                   f" · sunucuda boş {pr.get('server_free_mb')} MB · OOM {pr.get('oom_kills')}")
    out += ["", "SON GÜNLÜK SATIRLARI:"]
    try:
        lines = (MODELS_DIR / "app.log").read_text(encoding="utf-8", errors="replace").splitlines()[-80:]
    except OSError:
        lines = ["(günlük yok)"]
    out += lines
    return Response("\n".join(out), mimetype="text/plain; charset=utf-8")


def _graceful_exit(signum, frame):
    """ZimaOS güncelleme/yeniden başlatmada SIGTERM gönderir: bu bir çökme değildir.
    Yarım kalan dosya sonraki açılışta baştan işlenir ama çökme sayılmaz."""
    logger.info("[DURDURULUYOR] Kapatma sinyali alındı (güncelleme/yeniden başlatma) — çökme sayılmayacak")
    _save_json(INPROGRESS_FILE, {})
    _save_json(PULSE_FILE, {"graceful": True, "at": time.time()})
    os._exit(0)


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGTERM, _graceful_exit)
    signal.signal(signal.SIGINT, _graceful_exit)
    # Her 3 sn'lik /api/status yoklaması günlüğü doldurmasın; yalnızca uyarı ve hatalar yazılsın
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    record_boot()
    threading.Thread(target=pulse_loop, daemon=True).start()
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()
    app.run(host=config.host, port=config.port, threaded=True)
