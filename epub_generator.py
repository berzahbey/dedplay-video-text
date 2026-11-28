"""EPUB generation module for video transcripts."""
import html
import logging
from pathlib import Path
from datetime import datetime
from ebooklib import epub
from ebooklib.epub import EpubHtml, EpubItem, EpubNav, EpubNcx

logger = logging.getLogger(__name__)


class EPUBGenerator:
    """Generates EPUB files from whisper transcription segments."""

    def __init__(self, config):
        self.config = config

    def generate(
        self,
        segments: list,
        video_path: Path,
        output_path: Path,
        video_duration: float,
        detected_language: str
    ) -> bool:
        """Generate EPUB from transcription segments."""
        try:
            book = epub.EpubBook()
            self._set_metadata(book, video_path, video_duration, detected_language)
            self._add_styles(book)

            chapters = self._create_chapters(book, segments, video_path.stem)
            if not chapters:
                logger.error(f"EPUB generation skipped (no text segments): {video_path}")
                return False

            book.toc = chapters
            book.spine = ["nav"] + chapters
            book.add_item(EpubNcx())
            book.add_item(EpubNav())

            epub.write_epub(str(output_path), book, {})
            logger.info(f"EPUB generated: {output_path}")
            return True

        except Exception as e:
            logger.error(f"EPUB generation failed for {video_path}: {e}")
            return False

    def _set_metadata(self, book: epub.EpubBook, video_path: Path, duration: float, language: str):
        """Set EPUB metadata."""
        title = self.config.epub_title_template.format(filename=video_path.stem)
        lang = getattr(self.config, "epub_language", None) or language or "tr"
        author = getattr(self.config, "epub_author", None) or "Video Transcribe"

        book.set_identifier(f"video-transcribe-{abs(hash(video_path.stem))}-{int(datetime.now().timestamp())}")
        book.set_title(title)
        book.set_language(lang)
        book.add_author(author)
        book.add_metadata("DC", "description", f"Transcript of {video_path.name} ({self._format_duration(duration)})")
        book.add_metadata("DC", "date", datetime.now().isoformat())
        book.add_metadata("DC", "publisher", "Video Transcribe App")
        book.add_metadata("DC", "subject", "Video Transcript")

    def _build_xhtml(self, title: str, body_html: str, lang: str) -> str:
        safe_title = html.escape(title)
        safe_lang = html.escape(lang or "tr")
        return (
            '<?xml version="1.0" encoding="utf-8"?>\n'
            '<!DOCTYPE html>\n'
            f'<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{safe_lang}" lang="{safe_lang}">\n'
            "<head>\n"
            f"  <title>{safe_title}</title>\n"
            '  <link rel="stylesheet" type="text/css" href="style.css" />\n'
            "</head>\n"
            "<body>\n"
            f'  <div class="chapter">\n{body_html}\n  </div>\n'
            "</body>\n"
            "</html>\n"
        )

    def _create_chapters(self, book: epub.EpubBook, segments: list, base_name: str) -> list:
        """Create EPUB chapters from segments."""
        if getattr(self.config, "epub_chapter_per_segment", True):
            return self._create_segment_chapters(book, segments, base_name)
        single = self._create_single_chapter(book, segments, base_name)
        return [single] if single else []

    def _create_segment_chapters(self, book: epub.EpubBook, segments: list, base_name: str) -> list:
        """Create grouped chapters from segments."""
        chapters = []
        chapter_size = 50
        current_chapter = []
        valid_segments = []

        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                valid_segments.append((seg.start, seg.end, text))

        total_valid = len(valid_segments)
        chapter_num = 0
        for idx, (start, end, text) in enumerate(valid_segments, 1):
            current_chapter.append((idx, start, end, text))
            if len(current_chapter) >= chapter_size or idx == total_valid:
                chapter_num += 1
                chapter = self._create_chapter_from_segments(book, current_chapter, chapter_num)
                chapters.append(chapter)
                book.add_item(chapter)
                current_chapter = []

        return chapters

    def _create_chapter_from_segments(self, book: epub.EpubBook, segments_data: list, chapter_num: int) -> EpubHtml:
        """Create a chapter HTML from segment data."""
        start_time = segments_data[0][1]
        end_time = segments_data[-1][2]
        title = f"Bölüm {chapter_num}: {self._format_timestamp(start_time)} - {self._format_timestamp(end_time)}"
        filename = f"chapter_{chapter_num}.xhtml"
        lang = getattr(self.config, "epub_language", None) or "tr"

        parts = [f"  <h1>{html.escape(title)}</h1>"]
        for _, start, _, text in segments_data:
            escaped_text = html.escape(text)
            if getattr(self.config, "epub_add_timestamps", True):
                ts = html.escape(self._format_timestamp(start))
                parts.append(f'  <p><span class="timestamp">[{ts}]</span> {escaped_text}</p>')
            else:
                parts.append(f"  <p>{escaped_text}</p>")

        chapter = EpubHtml(title=title, file_name=filename, lang=lang)
        chapter.set_content(self._build_xhtml(title, "\n".join(parts), lang).encode("utf-8"))
        return chapter

    def _create_single_chapter(self, book: epub.EpubBook, segments: list, base_name: str):
        """Create a single chapter with all segments."""
        title = base_name
        filename = "chapter_1.xhtml"
        lang = getattr(self.config, "epub_language", None) or "tr"

        parts = [f"  <h1>{html.escape(title)}</h1>"]
        has_any = False
        for seg in segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            has_any = True
            escaped_text = html.escape(text)
            if getattr(self.config, "epub_add_timestamps", True):
                ts = html.escape(self._format_timestamp(seg.start))
                parts.append(f'  <p><span class="timestamp">[{ts}]</span> {escaped_text}</p>')
            else:
                parts.append(f"  <p>{escaped_text}</p>")

        if not has_any:
            return None

        chapter = EpubHtml(title=title, file_name=filename, lang=lang)
        chapter.set_content(self._build_xhtml(title, "\n".join(parts), lang).encode("utf-8"))
        book.add_item(chapter)
        return chapter

    def _add_styles(self, book: epub.EpubBook):
        """Add CSS styles to the EPUB."""
        css_content = """body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  line-height: 1.6;
  color: #1a1a1a;
  margin: 0;
  padding: 1em;
}
.chapter { max-width: 800px; margin: 0 auto; }
h1 { color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 0.5em; margin-top: 2em; }
h1:first-child { margin-top: 0; }
p { margin: 0.8em 0; text-align: justify; }
.timestamp { color: #7f8c8d; font-size: 0.85em; font-family: monospace; margin-right: 0.5em; }
"""
        style = EpubItem(
            uid="style_css",
            file_name="style.css",
            media_type="text/css",
            content=css_content.encode("utf-8")
        )
        book.add_item(style)

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds as HH:MM:SS."""
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"

    def _format_duration(self, seconds: float) -> str:
        """Format duration as human readable string."""
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        if hrs > 0:
            return f"{hrs} saat {mins} dakika"
        return f"{mins} dakika"
