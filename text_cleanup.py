"""Transkript metin temizleme ve kelime düzeltme.

1. Whisper'ın sessiz/müzikli bölümlerde uydurduğu kalıp cümleleri siler
   ("Altyazı M.K.", "Abone olmayı unutmayın" vb.).
2. Art arda tekrar eden segmentleri ve "ve ve ve" gibi kelime tekrarlarını toplar.
3. Noktalama öncesi boşlukları düzeltir.
4. Kullanıcının düzeltme sözlüğünü uygular (STATE klasöründeki duzeltmeler.txt):

       # yorum satırı
       yanlış kelime => doğru kelime
       inşallah => inşaallah

   Eşleşme tam kelime ve büyük/küçük harf duyarsızdır; ilk harfin büyüklüğü korunur.
"""
import logging
import re
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# Segmentin TAMAMI bunlardan biriyse silinir (küçük harfe çevrilip noktalama atılarak karşılaştırılır).
HALLUCINATIONS = {
    "altyazı mk", "altyazı m k", "alt yazı mk", "altyazı mkaya",
    "abone olmayı unutmayın", "abone olun", "kanalıma abone olmayı unutmayın",
    "izlediğiniz için teşekkürler", "izlediğiniz için teşekkür ederim",
    "beğenmeyi ve abone olmayı unutmayın", "videoyu beğenmeyi unutmayın",
    "bir sonraki videoda görüşmek üzere", "görüşmek üzere",
    "thank you for watching", "thanks for watching", "please subscribe",
    "subtitles by the amaraorg community", "altyazılar amaraorg topluluğu tarafından",
    "müzik", "music", "alkış", "applause",
}

_PUNCT_RE = re.compile(r"[^\wçğıöşüâîû ]+", re.IGNORECASE)
_WORD_REPEAT_RE = re.compile(r"\b(\w+)(?:[\s,]+\1\b){2,}", re.IGNORECASE)
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.;:!?…])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def _tr_lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def _norm(s: str) -> str:
    s = _tr_lower(s)
    s = s.replace("♪", " ").replace("[", " ").replace("]", " ").replace("(", " ").replace(")", " ")
    s = _PUNCT_RE.sub("", s)
    return " ".join(s.split())


def is_hallucination(text: str) -> bool:
    n = _norm(text)
    return (not n) or n in HALLUCINATIONS


class Corrections:
    """duzeltmeler.txt dosyasını okur; dosya değişince otomatik yeniden yükler."""

    def __init__(self, path: Path):
        self.path = path
        self._mtime = None
        self._rules = []
        self._lock = threading.Lock()

    def _load(self):
        try:
            mtime = self.path.stat().st_mtime
        except FileNotFoundError:
            self._rules, self._mtime = [], None
            return
        if mtime == self._mtime:
            return
        rules = []
        for ln in self.path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln or ln.startswith("#") or "=>" not in ln:
                continue
            wrong, right = (p.strip() for p in ln.split("=>", 1))
            if not wrong:
                continue
            pattern = re.compile(r"(?<!\w)" + re.escape(wrong) + r"(?!\w)", re.IGNORECASE)
            rules.append((pattern, right))
        self._rules, self._mtime = rules, mtime
        logger.info(f"[DÜZELTME] {len(rules)} kural yüklendi: {self.path}")

    def apply(self, text: str) -> str:
        with self._lock:
            self._load()
            rules = list(self._rules)

        for pattern, right in rules:
            def repl(m, right=right):
                found = m.group(0)
                if right and found[:1].isupper():
                    return right[:1].upper() + right[1:]
                return right
            text = pattern.sub(repl, text)
        return text

    def rule_count(self) -> int:
        with self._lock:
            self._mtime = None  # dosya aynı saniyede değişmiş olabilir; her sorguda taze oku
            self._load()
            return len(self._rules)

    def ensure_template(self):
        if self.path.exists():
            return
        try:
            self.path.write_text(
                "# Kelime düzeltme sözlüğü - her satır: yanlış => doğru\n"
                "# Kaydedildikten sonra yeni dosyalara otomatik uygulanır.\n"
                "# Eski dosyalar için arayüzdeki 'Düzelt' butonunu kullanın.\n"
                "# Örnek:\n"
                "# inşallah => inşaallah\n",
                encoding="utf-8",
            )
        except OSError:
            pass


def clean_text(text: str, corrections: "Corrections | None" = None) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    text = _WORD_REPEAT_RE.sub(r"\1", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    if corrections is not None:
        text = corrections.apply(text)
    return text.strip()


def clean_segments(segments, corrections: "Corrections | None" = None):
    """(start, end, text) üçlüleri döner; uydurma ve tekrar segmentleri atılır."""
    out = []
    prev_norm = None
    for seg in segments:
        text = clean_text(getattr(seg, "text", ""), corrections)
        if not text or is_hallucination(text):
            continue
        n = _norm(text)
        if n == prev_norm:
            # Aynı cümle art arda tekrarlanıyorsa (Whisper döngüsü) birleştir
            out[-1] = (out[-1][0], seg.end, out[-1][2])
            continue
        prev_norm = n
        out.append((seg.start, seg.end, text))
    return out
