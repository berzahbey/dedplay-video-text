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
        """
        Generate EPUB from transcription segments.

        Args:
            segments: List of whisper segments with start, end, text
            video_path: Original video file path
            output_path: Output EPUB file path
            video_duration: Total video duration in seconds
            detected_language: Detected language code

        Returns:
            True if successful, False otherwise
        """
        try:
            book = epub.EpubBook()

            # Set metadata
            self._set_metadata(book, video_path, video_duration, detected_language)

            # Create chapters
            chapters = self._create_chapters(book, segments, video_path.stem)

            # Add navigation
            book.toc = chapters
            book.add_item(EpubNcx())
            book.add_item(EpubNav())

            # Add CSS
            self._add_styles(book)

            # Write EPUB
            epub.write_epub(str(output_path), book, {})
            logger.info(f"EPUB generated: {output_path}")
            return True

        except Exception as e:
            logger.error(f"EPUB generation failed for {video_path}: {e}")
            return False

    def _set_metadata(self, book: epub.EpubBook, video_path: Path, duration: float, language: str):
        """Set EPUB metadata."""
        title = self.config.epub_title_template.format(filename=video_path.stem)

        book.set_identifier(f"video-transcribe-{video_path.stem}-{int(datetime.now().timestamp())}")
        book.set_title(title)
        book.set_language(self.config.epub_language or language or "tr")
        book.add_author(self.config.epub_author)
        book.add_metadata("DC", "description", f"Transcript of {video_path.name} ({self._format_duration(duration)})")
        book.add_metadata("DC", "date", datetime.now().isoformat())
        book.add_metadata("DC", "publisher", "Video Transcribe App")
        book.add_metadata("DC", "subject", "Video Transcript")

    def _create_chapters(self, book: epub.EpubBook, segments: list, base_name: str) -> list:
        """Create EPUB chapters from segments."""
        chapters = []

        if self.config.epub_chapter_per_segment:
            # One chapter per segment (or grouped)
            chapters = self._create_segment_chapters(book, segments, base_name)
        else:
            # Single chapter with all content
            chapters = [self._create_single_chapter(book, segments, base_name)]

        return chapters

    def _create_segment_chapters(self, book: epub.EpubBook, segments: list, base_name: str) -> list:
        """Create one chapter per segment/group of segments."""
        chapters = []
        chapter_size = 50  # Segments per chapter
        current_chapter = []
        chapter_num = 0

        for idx, seg in enumerate(segments, 1):
            text = seg.text.strip()
            if not text:
                continue

            current_chapter.append((idx, seg.start, seg.end, text))

            # Create chapter when we have enough segments or at the end
            if len(current_chapter) >= chapter_size or idx == len(segments):
                chapter_num += 1
                chapter = self._create_chapter_from_segments(
                    book, current_chapter, base_name, chapter_num
                )
                chapters.append(chapter)
                book.add_item(chapter)
                current_chapter = []

        return chapters

    def _create_chapter_from_segments(self, book: epub.EpubBook, segments_data: list, base_name: str, chapter_num: int) -> EpubHtml:
        """Create a chapter HTML from segment data."""
        start_time = segments_data[0][1]
        end_time = segments_data[-1][2]

        title = html.escape(f"Bölüm {chapter_num}: {self._format_timestamp(start_time)} - {self._format_timestamp(end_time)}")
        filename = f"chapter_{chapter_num}.xhtml"

        content_parts = [f"<h1>{title}</h1>"]

        for seg_idx, start, end, text in segments_data:
            if self.config.epub_add_timestamps:
                timestamp = f'<span class="timestamp">[{self._format_timestamp(start)}]</span> '
                content_parts.append(f'<p>{timestamp}{html.escape(text)}</p>')
            else:
                content_parts.append(f'<p>{html.escape(text)}</p>')

        content = "\n".join(content_parts)

        chapter = EpubHtml(title=title, file_name=filename, lang=self.config.epub_language)
        chapter.content = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{self.config.epub_language}" lang="{self.config.epub_language}">
<head>
    <title>{title}</title>
    <link rel="stylesheet" type="text/css" href="style.css" />
</head>
<body>
    <div class="chapter">
        {content}
    </div>
</body>
</html>"""

        return chapter

    def _create_single_chapter(self, book: epub.EpubBook, segments: list, base_name: str) -> EpubHtml:
        """Create a single chapter with all segments."""
        title = html.escape(base_name)
        filename = "chapter_1.xhtml"

        content_parts = [f"<h1>{title}</h1>"]

        for seg in segments:
            text = seg.text.strip()
            if not text:
                continue
            if self.config.epub_add_timestamps:
                timestamp = f'<span class="timestamp">[{self._format_timestamp(seg.start)}]</span> '
                content_parts.append(f'<p>{timestamp}{html.escape(text)}</p>')
            else:
                content_parts.append(f'<p>{html.escape(text)}</p>')

        content = "\n".join(content_parts)

        chapter = EpubHtml(title=title, file_name=filename, lang=self.config.epub_language)
        chapter.content = f"""<?xml version="1.0" encoding="utf-8"?>
<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="{self.config.epub_language}" lang="{self.config.epub_language}">
<head>
    <title>{title}</title>
    <link rel="stylesheet" type="text/css" href="style.css" />
</head>
<body>
    <div class="chapter">
        {content}
    </div>
</body>
</html>"""

        book.add_item(chapter)
        return chapter

    def _add_styles(self, book: epub.EpubBook):
        """Add CSS styles to the EPUB."""
        css_content = """
body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    line-height: 1.6;
    color: #1a1a1a;
    margin: 0;
    padding: 1em;
}

.chapter {
    max-width: 800px;
    margin: 0 auto;
}

h1 {
    color: #2c3e50;
    border-bottom: 2px solid #3498db;
    padding-bottom: 0.5em;
    margin-top: 2em;
}

h1:first-child {
    margin-top: 0;
}

p {
    margin: 0.8em 0;
    text-align: justify;
}

.timestamp {
    color: #7f8c8d;
    font-size: 0.85em;
    font-family: monospace;
    margin-right: 0.5em;
}

hr {
    border: none;
    border-top: 1px solid #ecf0f1;
    margin: 2em 0;
}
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