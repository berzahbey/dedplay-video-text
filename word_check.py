"""Şüpheli kelime tarayıcısı.

Tüm TXT çıktılarını tarar ve Whisper'ın büyük olasılıkla yanlış yazdığı kelimeleri,
doğru yazılış önerisiyle listeler. Sözlük gerektirmez; kütüphanenin kendisini kullanır:

1. Özel isim/terim listesi (ozel_kelimeler.txt): metinde bir terimin 1 harf farklı yazılmış
   hali geçiyorsa ("pomodora", "pomodorayı") -> "pomodora* => pomodoro*" önerilir.
2. Kütüphane genelinde: çok az geçen bir kelime, çok sık geçen bir kelimeden yalnızca
   1 harf farklıysa (ör. "inşalah" 1 kez, "inşallah" 40 kez) -> düzeltme önerilir.
   Türkçe eklerden kaynaklanan doğal farklar (geldim/geldin, evde/evden) elenir.

Türkçe sözlük süzgeci (zeyrek): Türkçede gerçekten var olan kelimeler ("hadesten", "kitabı")
listeye hiç girmez; yalnızca hiçbir Türkçe kelimeye karşılık gelmeyen yazımlar önerilir.

Sonuçlar kullanıcıya öneri olarak gösterilir; hiçbir dosya otomatik değiştirilmez.
"""
import logging
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

from text_cleanup import _tr_lower

logger = logging.getLogger(__name__)

# Kesme işaretinden sonraki ekleri ("İstanbul'da" -> "da") ayrı kelime saymamak için
_WORD_RE = re.compile(r"(?<![\w'’])[^\W\d_]+", re.UNICODE)

RARE_MAX = 2          # bu kadar ya da daha az geçen kelimeler şüpheli olabilir
COMMON_MIN = 5        # önerilen doğru kelime en az bu kadar geçmeli
COMMON_RATIO = 4      # ve şüpheli kelimeden en az bu kat sık geçmeli
MIN_LEN = 4
MAX_RESULTS = 400
SIMILAR_MIN_LEN = 5  # 'benzer kelime' önerisi için en kısa kelime (kısa kelimelerde isabet düşük)
HOT_PREFIX_MIN = 6   # bundan kısa özel isimler yalnızca tam kelime olarak eşleşir
HOT_SUFFIX_MAX = 8   # isme eklenen ek en fazla bu kadar harf olabilir


def _dist(a: str, b: str, limit: int = 2) -> int:
    """Damerau-Levenshtein (komşu harf yer değiştirme dahil); limit aşılınca limit+1 döner."""
    la, lb = len(a), len(b)
    if abs(la - lb) > limit:
        return limit + 1
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        row_min = cur[0]
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
            row_min = min(row_min, v)
        if row_min > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[lb]


def _first_diff(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


class _TurkishLexicon:
    """zeyrek ile 'bu Türkçe bir kelime mi?' kontrolü. Yalnızca tarama sırasında yüklenir (~100 MB),
    sonra bellekten atılır. Kütüphane yoksa süzgeç devre dışı kalır, tarama yine çalışır."""

    def __init__(self):
        self._an = None
        self.available = False
        try:
            logging.getLogger("zeyrek").setLevel(logging.ERROR)
            import zeyrek
            self._an = zeyrek.MorphAnalyzer()
            self.available = True
        except Exception as e:
            logger.warning(f"[ŞÜPHELİ] Türkçe sözlük yüklenemedi, süzgeç kapalı: {e}")
        self._cache = {}

    def is_word(self, w: str) -> bool:
        if not self.available:
            return False
        if w not in self._cache:
            try:
                self._cache[w] = any(p.pos != "Unk" for p in self._an.analyze_word(w))
            except Exception:
                self._cache[w] = False
        return self._cache[w]


def _deletes(w: str):
    yield w
    for i in range(len(w)):
        yield w[:i] + w[i + 1:]


def _is_suffix_variant(rare: str, common: str) -> bool:
    """Fark yalnızca kelime sonundaysa (Türkçe ek farkı: geldim/geldin, evde/evden) doğal sayılır."""
    if rare.startswith(common) or common.startswith(rare):
        return True
    if _first_diff(rare, common) < min(len(rare), len(common)) - 2:
        return False  # fark kelimenin ortasında: gerçek yazım hatası olabilir
    # Sonda fark var; ama ardından ortak bir son geliyorsa ("inşalah"/"inşallah") ek farkı değildir
    return _first_diff(rare[::-1], common[::-1]) < 2


class SuspectScanner:
    def __init__(self, output_dir: Path, hotwords_fn, corrections, ignore_file: Path):
        self.output_dir = output_dir
        self.hotwords_fn = hotwords_fn
        self.corrections = corrections
        self.ignore_file = ignore_file
        self._lock = threading.Lock()
        self.state = {"running": False, "progress": 0, "files": 0, "words": 0,
                      "scanned_at": None, "results": [], "error": ""}

    # ---------- yoksay listesi ----------
    def ignored(self) -> set:
        try:
            return {_tr_lower(ln.strip()) for ln in self.ignore_file.read_text(encoding="utf-8").splitlines()
                    if ln.strip() and not ln.startswith("#")}
        except FileNotFoundError:
            return set()

    def add_ignored(self, words):
        cur = self.ignored()
        new = [w for w in (_tr_lower(x.strip()) for x in words) if w and w not in cur]
        if new:
            with self.ignore_file.open("a", encoding="utf-8") as f:
                f.write("\n".join(new) + "\n")
        return len(new)

    # ---------- sonuçlar ----------
    def snapshot(self) -> dict:
        """Tarama sonucunu, sonradan yoksayılan / sözlüğe eklenen kelimeler çıkarılmış olarak döner."""
        with self._lock:
            data = dict(self.state)
        skip = self.ignored() | self.corrections.wrong_words()
        data["results"] = [r for r in data["results"] if r["wrong"] not in skip]
        return data

    def start(self) -> bool:
        with self._lock:
            if self.state["running"]:
                return False
            self.state.update(running=True, progress=0, error="")
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _set(self, **kw):
        with self._lock:
            self.state.update(kw)

    def _run(self):
        t0 = time.time()
        try:
            results, nfiles, nwords = self._scan()
            self._set(results=results, files=nfiles, words=nwords, scanned_at=time.time(), progress=100)
            logger.info(f"[ŞÜPHELİ] {nfiles} dosya, {nwords} kelime tarandı, {len(results)} öneri "
                        f"({time.time() - t0:.1f} sn)")
        except Exception as e:
            logger.exception("Şüpheli kelime taraması başarısız")
            self._set(error=str(e))
        finally:
            self._set(running=False)

    def _scan(self):
        files = sorted(p for p in self.output_dir.rglob("*.txt") if p.is_file())
        counts = Counter()
        lower_seen = set()  # en az bir kez küçük harfle yazılmış kelimeler (gerisi özel isim olabilir)
        doc_freq = Counter()
        texts = {}
        for i, p in enumerate(files):
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            raw = _WORD_RE.findall(text)
            lower_seen.update(_tr_lower(w) for w in raw if w[:1].islower())
            words = [_tr_lower(w) for w in raw]
            counts.update(words)
            doc_freq.update(set(words))
            texts[p] = text
            self._set(progress=int((i + 1) / max(1, len(files)) * 70))
        nwords = sum(counts.values())

        skip = self.ignored() | self.corrections.wrong_words()
        found = {}  # wrong -> öneri
        lex = _TurkishLexicon()

        # 1) Özel isimler / terimler
        hot_display = {}
        for part in re.split(r"[,\n]", self.hotwords_fn() or ""):
            for w in part.split():
                w = w.strip("\"'“”‘’().;:!?").split("'")[0].split("’")[0]
                # Yalnızca özel isimler (büyük harfle başlayan); "sahih", "tefsir" gibi terimler
                # Whisper'a ipucu olarak gider ama burada "salih" gibi gerçek kelimeleri yanlış yakalar.
                if len(w) >= MIN_LEN and w[:1].isupper():
                    hot_display.setdefault(_tr_lower(w), w)
        if hot_display:
            by_first = defaultdict(list)
            for w in counts:
                by_first[w[:1]].append(w)
            for h, disp in hot_display.items():
                stems = defaultdict(list)
                # Kısa isimler ("Tema", "Enis") ve kısaltmalar ("DEHB") yalnızca tam kelime olarak eşleşir;
                # yoksa "tamam", "doktor" gibi her kelimenin başı bir isme benzetilir.
                exact_only = len(h) < HOT_PREFIX_MIN or disp.isupper()
                lens = (len(h),) if exact_only else ((len(h) - 1, len(h), len(h) + 1) if len(h) >= 8 else (len(h), len(h) + 1))
                for w in by_first.get(h[:1], ()):
                    if w.startswith(h):
                        continue
                    for L in lens:
                        p = w[:L]
                        if exact_only and p != w:
                            continue
                        if len(w) - len(p) > HOT_SUFFIX_MAX:
                            continue
                        if len(p) >= MIN_LEN and p != h and _dist(p, h, 1) == 1 and not h.startswith(p):
                            stems[p].append(w)
                            break
                for p, forms in stems.items():
                    if p in skip or p in hot_display:
                        continue
                    bad = [w for w in forms if not lex.is_word(w)]
                    if not bad:
                        continue  # hepsi gerçek Türkçe kelime ("hadesten", "hadesi")
                    if len(bad) == len(forms) and not exact_only:
                        found[p] = {"wrong": p, "right": disp, "star": True, "count": sum(counts[w] for w in forms),
                                    "right_count": counts.get(h, 0), "reason": "özel isim"}
                    else:  # karışık: yalnızca Türkçe olmayan halleri tek tek öner
                        for w in bad:
                            if w not in skip:
                                found[w] = {"wrong": w, "right": disp + w[len(p):], "star": False, "count": counts[w],
                                            "right_count": counts.get(h, 0), "reason": "özel isim"}

        # 2) Nadir kelime ~ sık kelime
        common = {w: c for w, c in counts.items() if c >= COMMON_MIN and len(w) >= MIN_LEN - 1}
        index = defaultdict(list)
        for w in common:
            for d in set(_deletes(w)):
                index[d].append(w)
        for w, c in counts.items():
            if c > RARE_MAX or len(w) < SIMILAR_MIN_LEN or w in skip or w in found or w in common:
                continue
            if w not in lower_seen:
                continue  # hep büyük harfle yazılmış: muhtemelen özel isim ("Luna", "Bible")
            best = None
            for d in set(_deletes(w)):
                for cand in index.get(d, ()):
                    if cand == w or common[cand] < max(COMMON_MIN, COMMON_RATIO * c):
                        continue
                    if _is_suffix_variant(w, cand) or _dist(w, cand, 1) != 1:
                        continue
                    if best is None or common[cand] > common[best]:
                        best = cand
            if best and not lex.is_word(w):  # Türkçede var olan kelimeler yazım hatası sayılmaz
                found[w] = {"wrong": w, "right": best, "star": False, "count": c,
                            "right_count": common[best], "reason": "benzer kelime"}
        self._set(progress=85, lexicon=lex.available)
        del lex  # ~100 MB sözlüğü bellekten bırak

        # Bağlam (örnek cümle) ve dosya adları
        results = sorted(found.values(), key=lambda r: (r["reason"] != "özel isim", -r["right_count"], r["wrong"]))
        results = results[:MAX_RESULTS]
        pats = {r["wrong"]: re.compile(r"(?<![\w'’])" + re.escape(r["wrong"]) + (r"\w*" if r["star"] else r"(?!\w)"),
                                       re.IGNORECASE) for r in results}
        for r in results:
            r["examples"] = []
        for p, text in texts.items():
            low = _tr_lower(text)
            for r in results:
                if len(r["examples"]) >= 2 or r["wrong"] not in low:
                    continue
                m = pats[r["wrong"]].search(low)
                if not m:
                    continue
                a, b = max(0, m.start() - 50), min(len(text), m.end() + 50)
                r["examples"].append({"file": p.relative_to(self.output_dir).as_posix(),
                                      "before": ("…" if a else "") + text[a:m.start()].replace("\n", " "),
                                      "word": text[m.start():m.end()],
                                      "after": text[m.end():b].replace("\n", " ") + ("…" if b < len(text) else "")})
        return results, len(files), nwords
