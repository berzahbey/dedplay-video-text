"""Configuration management for video-transcribe."""
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Config:
    """Application configuration loaded from environment variables."""

    # Directory paths
    metube_dir: Path = field(default_factory=lambda: Path(os.getenv("METUBE_DIR", "/data/metube")))
    manual_dir: Path = field(default_factory=lambda: Path(os.getenv("MANUAL_DIR", "/data/manual")))
    upload_dir: Path = field(default_factory=lambda: Path(os.getenv("UPLOAD_DIR", "/data/manual/uploads")))
    output_dir: Path = field(default_factory=lambda: Path(os.getenv("OUTPUT_DIR", "/data/output")))
    models_dir: Path = field(default_factory=lambda: Path(os.getenv("MODELS_DIR", "/models")))
    state_file: Path = field(default_factory=lambda: Path(os.getenv("STATE_FILE", "/models/processed_files.txt")))
    temp_dir: Path = field(default_factory=lambda: Path(os.getenv("TEMP_DIR", "/tmp/transcribe_work")))

    # Whisper settings
    model_size: str = os.getenv("WHISPER_MODEL", "medium")
    language: Optional[str] = os.getenv("WHISPER_LANG", "tr") or None
    cpu_threads: int = int(os.getenv("OMP_NUM_THREADS", "12"))
    compute_type: str = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    device: str = os.getenv("WHISPER_DEVICE", "cpu")

    # Flask settings
    host: str = os.getenv("FLASK_HOST", "0.0.0.0")
    port: int = int(os.getenv("FLASK_PORT", "8049"))
    max_content_length: int = int(os.getenv("MAX_CONTENT_LENGTH", str(20 * 1024 * 1024 * 1024)))  # 20GB

    # Processing settings
    scan_interval: int = int(os.getenv("SCAN_INTERVAL", "4"))
    file_ready_wait: int = int(os.getenv("FILE_READY_WAIT", "2"))
    vad_min_silence_ms: int = int(os.getenv("VAD_MIN_SILENCE_MS", "500"))
    beam_size: int = int(os.getenv("BEAM_SIZE", "3"))

    # Output formats
    output_formats: list = field(default_factory=lambda: [
        f.strip() for f in os.getenv("OUTPUT_FORMATS", "txt,srt,epub").split(",")
    ])

    # EPUB settings
    epub_title_template: str = os.getenv("EPUB_TITLE_TEMPLATE", "{filename}")
    epub_author: str = os.getenv("EPUB_AUTHOR", "Video Transcribe")
    epub_language: str = os.getenv("EPUB_LANGUAGE", "tr")
    epub_add_timestamps: bool = os.getenv("EPUB_ADD_TIMESTAMPS", "false").lower() == "true"
    epub_chapter_per_segment: bool = os.getenv("EPUB_CHAPTER_PER_SEGMENT", "true").lower() == "true"

    # Logging
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_format: str = os.getenv("LOG_FORMAT", "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")

    # Supported extensions
    video_extensions: set = field(default_factory=lambda: {
        ".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".m4v",
        ".mp3", ".wav", ".m4a", ".ogg", ".flac"
    })

    def __post_init__(self):
        """Create required directories (lazy, only when needed)."""
        # Directories will be created on first access via ensure_dirs()
        pass

    def ensure_dirs(self):
        """Ensure all required directories exist. Call before processing."""
        for dir_path in [
            self.manual_dir, self.upload_dir, self.output_dir,
            self.models_dir, self.temp_dir
        ]:
            try:
                dir_path.mkdir(parents=True, exist_ok=True)
            except (OSError, PermissionError):
                pass  # Ignore in read-only environments

        try:
            if not self.state_file.exists():
                self.state_file.write_text("", encoding="utf-8")
        except (OSError, PermissionError):
            pass

    def get_source_dirs(self):
        """Return list of (source_name, base_dir, output_prefix) tuples."""
        return [
            ("metube", self.metube_dir, Path("")),
            ("manual", self.manual_dir, Path("manual"))
        ]


# Global config instance
config = Config()