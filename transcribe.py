import os
import time
import subprocess
from pathlib import Path
from faster_whisper import WhisperModel

INPUT_DIR = Path("/data/input")
OUTPUT_DIR = Path("/data/output")
STATE_FILE = Path("/models/processed_files.txt")
TEMP_DIR = Path("/tmp/transcribe_work")

MODEL_SIZE = os.getenv("WHISPER_MODEL", "large-v3-turbo")
LANGUAGE = os.getenv("WHISPER_LANG", "") or None
CPU_THREADS = int(os.getenv("OMP_NUM_THREADS", "8"))

VIDEO_EXTS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".m4v", ".mp3", ".wav", ".m4a", ".ogg", ".flac"}

for d in (OUTPUT_DIR, TEMP_DIR):
    d.mkdir(parents=True, exist_ok=True)

if not STATE_FILE.exists():
    STATE_FILE.write_text("", encoding="utf-8")

def load_processed() -> set:
    return set(line.strip() for line in STATE_FILE.read_text(encoding="utf-8").splitlines() if line.strip())

def mark_processed(rel_path: str):
    with STATE_FILE.open("a", encoding="utf-8") as f:
        f.write(rel_path + "\n")

print(f"[BAŞLATILIYOR] Model yükleniyor: {MODEL_SIZE} (int8, {CPU_THREADS} thread)...")
model = WhisperModel(
    MODEL_SIZE,
    device="cpu",
    compute_type="int8",
    cpu_threads=CPU_THREADS,
    download_root="/models"
)
print("[HAZIR] MeTube downloads klasörü ve alt klasörleri izleniyor...")

def is_file_ready(filepath: Path) -> bool:
    # MeTube indirmesi devam ediyorsa yanında .part veya .ytdl dosyası olur
    if any(filepath.parent.glob(f"{filepath.name}*.part")) or any(filepath.parent.glob(f"{filepath.name}*.ytdl")):
        return False
    try:
        size1 = filepath.stat().st_size
        time.sleep(3)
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

def process_file(filepath: Path, rel_str: str):
    print(f"[İŞLENİYOR] {rel_str}")
    start_time = time.time()
    wav_path = TEMP_DIR / f"{filepath.stem}.wav"

    try:
        extract_audio(filepath, wav_path)
        segments, info = model.transcribe(
            str(wav_path),
            language=LANGUAGE,
            beam_size=3,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500)
        )

        txt_lines = []
        srt_lines = []

        for idx, seg in enumerate(segments, start=1):
            text = seg.text.strip()
            if not text:
                continue
            txt_lines.append(text)
            srt_lines.append(f"{idx}\n{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}\n{text}\n")

        # Alt klasör yapısını output içinde de korur
        rel_parent = Path(rel_str).parent
        target_dir = OUTPUT_DIR / rel_parent
        target_dir.mkdir(parents=True, exist_ok=True)

        out_txt = target_dir / f"{filepath.stem}.txt"
        out_srt = target_dir / f"{filepath.stem}.srt"

        out_txt.write_text("\n".join(txt_lines), encoding="utf-8")
        out_srt.write_text("\n".join(srt_lines), encoding="utf-8")

        mark_processed(rel_str)
        elapsed = round(time.time() - start_time, 1)
        print(f"[TAMAMLANDI] {rel_str} | Dil: {info.language} | Süre: {elapsed} sn")

    except Exception as e:
        print(f"[HATA] {rel_str}: {e}")
    finally:
        if wav_path.exists():
            wav_path.unlink()

while True:
    if INPUT_DIR.exists():
        processed = load_processed()
        for item in sorted(INPUT_DIR.rglob("*")):
            if item.is_file() and item.suffix.lower() in VIDEO_EXTS and not item.name.startswith("."):
                rel_str = str(item.relative_to(INPUT_DIR))
                if rel_str not in processed and is_file_ready(item):
                    process_file(item, rel_str)
    time.sleep(5)
