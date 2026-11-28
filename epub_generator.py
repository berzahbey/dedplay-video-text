"""EPUB generation module for video transcripts."""
import html
import logging
from pathlib import Path
from datetime import datetime
from ebooklib import epub
from ebooklib.epub import EpubHtml, EpubItem, EpubNav, EpubNcx

logger = logging.getLogger(__name__)


class EPUBGenerator:
    """Generates plain-text EPUB files without chapters or timestamps."""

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
        """Generate EPUB from transcription segments as a single text flow."""
        try:
            book = epub.EpubBook()
            self._set_metadata(book, video_path, video_duration, detected_language)
            self._add_styles(book)

            doc = self._create_clean_document(book, segments, video_path.stem)
            if doc is None:
                logger.error(f"EPUB generation skipped (no text segments): {video_path}")
                return False

            book.toc = [doc]
            book.spine = ["nav", doc]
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
            f'  <div class="content">\n{body_html}\n  </div>\n'
            "</body>\n"
            "</html>\n"
        )

    def _create_clean_document(self, book: epub.EpubBook, segments: list, base_name: str):
        """Create a single document with paragraphs only (no chapters, no timestamps)."""
        title = base_name
        filename = "content.xhtml"
        lang = getattr(self.config, "epub_language", None) or "tr"

        parts = [f"  <h1>{html.escape(title)}</h1>"]
        has_any = False
        for seg in segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            has_any = True
            parts.append(f"  <p>{html.escape(text)}</p>")

        if not has_any:
            return None

        doc = EpubHtml(title=title, file_name=filename, lang=lang)
        doc.set_content(self._build_xhtml(title, "\n".join(parts), lang).encode("utf-8"))
        book.add_item(doc)
        return doc

    def _add_styles(self, book: epub.EpubBook):
        """Add clean reading styles."""
        css_content = """body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  line-height: 1.65;
  color: #1a1a1a;
  margin: 0;
  padding: 1em;
}
.content { max-width: 800px; margin: 0 auto; }
h1 { color: #2c3e50; border-bottom: 1px solid #cbd5e1; padding-bottom: 0.4em; margin-bottom: 1.2em; font-size: 1.4em; }
p { margin: 0.75em 0; text-align: justify; }
"""
        style = EpubItem(
            uid="style_css",
            file_name="style.css",
            media_type="text/css",
            content=css_content.encode("utf-8")
        )
        book.add_item(style)

    def _format_duration(self, seconds: float) -> str:
        """Format duration as human readable string."""
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        if hrs > 0:
            return f"{hrs} saat {mins} dakika"
        return f"{mins} dakika"
