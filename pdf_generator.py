"""Transkriptten okunaklı PDF üretir (Türkçe karakter destekli DejaVu yazı tipiyle)."""
import logging
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

logger = logging.getLogger(__name__)

_FONT_DIRS = [Path("/usr/share/fonts/truetype/dejavu"), Path("/usr/share/fonts/dejavu"), Path("/Library/Fonts")]
_font_ready = None


def _register_fonts():
    global _font_ready
    if _font_ready is not None:
        return _font_ready
    for d in _FONT_DIRS:
        reg, bold = d / "DejaVuSans.ttf", d / "DejaVuSans-Bold.ttf"
        if reg.is_file():
            pdfmetrics.registerFont(TTFont("DV", str(reg)))
            pdfmetrics.registerFont(TTFont("DV-B", str(bold if bold.is_file() else reg)))
            _font_ready = ("DV", "DV-B")
            return _font_ready
    logger.warning("DejaVu yazı tipi bulunamadı; PDF'de Türkçe karakterler bozuk görünebilir.")
    _font_ready = ("Helvetica", "Helvetica-Bold")
    return _font_ready


def group_paragraphs(lines, target_chars: int = 650):
    """Kısa transkript satırlarını cümle sonunda bölünen okunaklı paragraflara birleştirir."""
    paras, buf = [], ""
    for ln in lines:
        ln = ln.strip()
        if not ln:
            continue
        buf = f"{buf} {ln}".strip()
        if len(buf) >= target_chars and buf[-1] in ".!?…":
            paras.append(buf)
            buf = ""
    if buf:
        paras.append(buf)
    return paras


def generate_pdf(lines, title: str, output_path: Path, author: str = "Dedplay Video-Text") -> bool:
    try:
        regular, bold = _register_fonts()
        paras = group_paragraphs(lines)
        if not paras:
            return False
        title_style = ParagraphStyle("t", fontName=bold, fontSize=17, leading=22, spaceAfter=4, textColor="#1f2a44")
        meta_style = ParagraphStyle("m", fontName=regular, fontSize=9, leading=12, textColor="#6b7280", spaceAfter=14)
        body = ParagraphStyle("b", fontName=regular, fontSize=11.5, leading=17.5, alignment=TA_JUSTIFY,
                              spaceAfter=9, textColor="#1a1a1a")

        def footer(canvas, doc):
            canvas.saveState()
            canvas.setFont(regular, 8.5)
            canvas.setFillColor("#9ca3af")
            canvas.drawCentredString(A4[0] / 2, 1.2 * cm, str(doc.page))
            canvas.restoreState()

        doc = SimpleDocTemplate(str(output_path), pagesize=A4, title=title, author=author,
                                leftMargin=2.3 * cm, rightMargin=2.3 * cm, topMargin=2.2 * cm, bottomMargin=2.2 * cm)
        story = [Paragraph(escape(title), title_style),
                 Paragraph(escape(f"Transkript · {datetime.now():%d.%m.%Y}"), meta_style),
                 Spacer(1, 4)]
        story += [Paragraph(escape(p), body) for p in paras]
        doc.build(story, onFirstPage=footer, onLaterPages=footer)
        logger.info(f"PDF generated: {output_path}")
        return True
    except Exception as e:
        logger.error(f"PDF generation failed for {output_path}: {e}")
        try:
            output_path.unlink()
        except OSError:
            pass
        return False
