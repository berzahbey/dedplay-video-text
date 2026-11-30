"""Transkript metin temizleme ve kelime düzeltme.

1. Whisper'ın sessiz/müzikli bölümlerde uydurduğu kalıp cümleleri siler
   ("Altyazı M.K.", "Abone olmayı unutmayın" vb.).
2. Art arda tekrar eden segmentleri ve "ve ve ve" gibi kelime tekrarlarını toplar.
3. Noktalama öncesi boşlukları düzeltir.
4. Kullanıcının düzeltme sözlüğünü uygular (STATE klasöründeki duzeltmeler.txt):

       # yorum satırı
       yanlış kelime => doğru kelime
       inşallah => inşaallah
       pomodora* => pomodoro*     (ekli halleri de: pomodoralar -> pomodorolar)

   Eşleşme tam kelime ve büyük/küçük harf duyarsızdır; ilk harfin büyüklüğü korunur.
   Sonunda * olan kural kelime başını eşler, kelimenin geri kalanını (ekleri) korur.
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


def tr_upper(s: str) -> str:
    return s.replace("i", "İ").replace("ı", "I").upper()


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
            prefix = wrong.endswith("*")
            wrong = wrong.rstrip("*").strip()
            right = right.rstrip("*").strip() if prefix else right
            if not wrong:
                continue
            tail = r"(\w*)" if prefix else r"(?!\w)"
            pattern = re.compile(r"(?<!\w)" + re.escape(wrong) + tail, re.IGNORECASE)
            rules.append((pattern, right, prefix, _tr_lower(wrong)))
        self._rules, self._mtime = rules, mtime
        logger.info(f"[DÜZELTME] {len(rules)} kural yüklendi: {self.path}")

    def apply(self, text: str) -> str:
        with self._lock:
            self._load()
            rules = list(self._rules)

        for pattern, right, prefix, _ in rules:
            def repl(m, right=right, prefix=prefix):
                found = m.group(0)
                out = right
                if out and found[:1].isupper():
                    out = tr_upper(out[:1]) + out[1:]
                return out + (m.group(1) if prefix else "")
            text = pattern.sub(repl, text)
        return text

    def wrong_words(self) -> set:
        """Sözlükte zaten düzeltilen kelimeler (küçük harfle)."""
        with self._lock:
            self._load()
            return {r[3] for r in self._rules}

    def add_rules(self, rules) -> int:
        """[(yanlış, doğru, ekli_mi)] kurallarını dosyanın sonuna ekler; zaten olanları atlar."""
        have = self.wrong_words()
        lines = []
        for wrong, right, star in rules:
            wrong, right = (wrong or "").strip(), (right or "").strip()
            if not wrong or not right or _tr_lower(wrong) in have or "=>" in wrong + right or "\n" in wrong + right:
                continue
            have.add(_tr_lower(wrong))
            lines.append(f"{wrong}* => {right}*" if star else f"{wrong} => {right}")
        if lines:
            with self._lock:
                old = self.path.read_text(encoding="utf-8") if self.path.exists() else ""
                sep = "" if not old or old.endswith("\n") else "\n"
                self.path.write_text(old + sep + "\n".join(lines) + "\n", encoding="utf-8")
                self._mtime = None
        return len(lines)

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


def _wkey(w: str) -> str:
    return _tr_lower(w).strip(".,;:!?…\"'“”‘’()[]-–—")


def collapse_phrase_loops(text: str, max_n: int = 8) -> str:
    """'bir şey bir şey bir şey' / 'ne diyorduk ne diyorduk' gibi Whisper döngülerini tek kopyaya indirir.

    1-2 kelimelik öbekler en az 3 kez, 3+ kelimelik öbekler en az 2 kez art arda tekrar ederse kısaltılır
    ("evet evet" gibi doğal ikilemeler korunur).
    """
    words = text.split()
    if len(words) < 3:
        return text
    keys = [_wkey(w) for w in words]
    out, i = [], 0
    while i < len(words):
        best_n, best_rep = 0, 1
        for n in range(1, min(max_n, (len(words) - i) // 2) + 1):
            if not any(keys[i:i + n]):
                continue
            rep = 1
            while keys[i + rep * n:i + (rep + 1) * n] == keys[i:i + n]:
                rep += 1
            if rep >= (3 if n <= 2 else 2) and rep * n > best_rep * best_n:
                best_n, best_rep = n, rep
        if best_n:
            out.extend(words[i + (best_rep - 1) * best_n:i + best_rep * best_n])  # son kopyayı (noktalamasıyla) tut
            i += best_rep * best_n
        else:
            out.append(words[i])
            i += 1
    return " ".join(out)


_SENT_END = ".!?…"


def fix_title_case(text: str, keep=frozenset()) -> str:
    """'Merkezini Bulmak. Sandığınız Kadar Kolay Bir Şey Değil' gibi her kelimesi büyük harfle
    başlayan Whisper çıktısını normal cümle düzenine çevirir. Kısaltmalar (DEHB, ÖSS) ve
    özel isim listesindeki kelimeler korunur."""
    words = text.split()
    alpha = [w for w in words if any(ch.isalpha() for ch in w)]
    if len(alpha) < 6:
        return text
    caps = sum(1 for w in alpha if w.lstrip("\"'“‘(").lstrip()[:1].isupper())
    if caps / len(alpha) < 0.8:
        return text
    out, start = [], True
    for w in words:
        core = w.strip("\"'“”‘’().,;:!?…")
        base = core.split("'")[0].split("’")[0]
        is_acronym = len(base) > 1 and base.isupper()
        if start or is_acronym or _tr_lower(base) in keep:
            out.append(w)
        else:
            i = next((k for k, ch in enumerate(w) if ch.isalpha()), None)
            out.append(w if i is None else w[:i] + _tr_lower(w[i]) + w[i + 1:])
        start = w[-1:] in _SENT_END
    return " ".join(out)


def clean_text(text: str, corrections: "Corrections | None" = None) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    text = collapse_phrase_loops(text)
    text = _WORD_REPEAT_RE.sub(r"\1", text)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _MULTI_SPACE_RE.sub(" ", text)
    if corrections is not None:
        text = corrections.apply(text)
    return text.strip()


def clean_segments(segments, corrections: "Corrections | None" = None, keep=frozenset()):
    """(start, end, text) üçlüleri döner; uydurma ve tekrar segmentleri atılır.

    keep: büyük harfi korunacak özel isimler (küçük harfle, ör. {"pomodoro", "whatsapp"})."""
    out = []
    recent = []  # son kabul edilen 4 segmentin normal hali
    for seg in segments:
        text = clean_text(getattr(seg, "text", ""), corrections)
        if not text or is_hallucination(text):
            continue
        text = fix_title_case(text, keep)
        n = _norm(text)
        if recent and n == recent[-1]:
            # Aynı cümle art arda tekrarlanıyorsa (Whisper döngüsü) birleştir
            out[-1] = (out[-1][0], seg.end, out[-1][2])
            continue
        if len(n) >= 12 and n in recent:
            continue  # A-B-A-B şeklindeki döngüler
        recent = (recent + [n])[-4:]
        # Önceki cümle bittiyse (. ! ? …) yeni cümleyi büyük harfle başlat
        if (not out or out[-1][2][-1:] in ".!?…") and text[:1].islower():
            text = tr_upper(text[:1]) + text[1:]
        out.append((seg.start, seg.end, text))
    return out
