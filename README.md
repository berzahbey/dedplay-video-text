# Dedplay Video-Text

MeTube indirme klasörünü ve manuel yükleme klasörünü izleyen, **faster-whisper** (int8 CPU optimizasyonlu) kullanarak videoları metne dönüştüren Docker uygulaması.

**Çıktı formatları:** `.txt` (düz metin) • `.pdf` (okunaklı belge) • `.epub` (e-kitap) • `.srt` (zaman damgalı altyazı)

---

## 🚀 Hızlı Başlangıç

### 1. Depoyu klonlayın
```bash
git clone https://github.com/berzahbey/dedplay-video-text.git /DATA/AppData/video-transcribe
cd /DATA/AppData/video-transcribe
```

### 2. Gerekli klasörleri oluşturun
```bash
mkdir -p output models manual-input
```

### 3. Docker Compose ile başlatın
```bash
docker compose up -d --build
```

### 4. Web arayüzüne erişin
Tarayıcınızda: `http://SUNUCU_IP:8049`

---

## 📁 Klasör Yapısı

```
/DATA/AppData/video-transcribe/
├── manual-input/          # Manuel yükleme klasörü (web arayüzünden yüklenenler)
│   └── uploads/
├── output/                # Çıktı dosyaları (.txt, .srt, .epub)
├── models/                # Whisper model önbelleği (indirilen modeller burda kalır)
├── docker-compose.yml
├── Dockerfile
├── transcribe.py
├── config.py
├── epub_generator.py
└── requirements.txt
```

**MeTube entegrasyonu için:** `docker-compose.yml` dosyasındaki `/media/ZimaOS-HD/AppData/metube-youtubedl/downloads` yolunu kendi MeTube indirme klasörünüzle güncelleyin.

---

## ⚙️ Konfigürasyon (Environment Variables)

| Değişken | Varsayılan | Açıklama |
|----------|------------|----------|
| **Whisper Ayarları** |
| `WHISPER_MODEL` | `medium` | Model boyutu: `tiny`, `base`, `small`, `medium`, `large-v3` |
| `WHISPER_LANG` | `tr` | Dil kodu (boş = otomatik) |
| `WHISPER_COMPUTE_TYPE` | `int8` | `int8`, `int8_float16`, `float16`, `float32` |
| `WHISPER_DEVICE` | `cpu` | `cpu` veya `cuda` |
| `OMP_NUM_THREADS` | `12` | CPU thread sayısı |
| `BEAM_SIZE` | `3` | Beam search genişliği |
| `VAD_MIN_SILENCE_MS` | `500` | VAD minimum sessizlik süresi |
| **Dizin Ayarları** |
| `METUBE_DIR` | `/data/metube` | MeTube indirme klasörü |
| `MANUAL_DIR` | `/data/manual` | Manuel klasör kökü |
| `OUTPUT_DIR` | `/data/output` | Çıktı klasörü |
| `MODELS_DIR` | `/models` | Model önbelleği |
| `TEMP_DIR` | `/tmp/transcribe_work` | Geçici dosyalar |
| **Çıktı Formatları** |
| `OUTPUT_FORMATS` | `txt,srt,epub` | Virgülle ayrılmış: `txt`, `srt`, `epub` |
| **EPUB Ayarları** |
| `EPUB_TITLE_TEMPLATE` | `{filename}` | EPUB başlık şablonu |
| `EPUB_AUTHOR` | `Video Transcribe` | Yazar adı |
| `EPUB_LANGUAGE` | `tr` | EPUB dili |
| `EPUB_ADD_TIMESTAMPS` | `true` | Zaman damgaları ekle |
| `EPUB_CHAPTER_PER_SEGMENT` | `true` | Segment başına bölüm |
| **Flask Ayarları** |
| `FLASK_HOST` | `0.0.0.0` | Dinlenecek host |
| `FLASK_PORT` | `8049` | Port |
| `MAX_CONTENT_LENGTH` | `21474836480` | Max upload boyutu (20GB) |
| **İşleme Ayarları** |
| `SCAN_INTERVAL` | `4` | Klasör tarama aralığı (sn) |
| `FILE_READY_WAIT` | `2` | Dosya hazırlık bekleme (sn) |
| **Loglama** |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |

---

## 🌐 Web Arayüzü Özellikleri

- **Dosya Yükleme:** Sürükle-bırak / çoklu seçim (20GB'a kadar)
- **İlerleme Takibi:** Gerçek zamanlı ilerleme çubuğu, geçen süre, video süresi
- **Kuyruk Görüntüleme:** Bekleyen dosyalar listesi
- **Tamamlananlar:** TXT/SRT/EPUB indirme linkleri, tekrar işleme butonu
- **Model Bilgisi:** Kullanılan model, dil, thread sayısı

---

## 📖 EPUB Çıktı Formatı

EPUB dosyaları **zengin formatta** üretilir:

- **Kitap Metadata:** Başlık, yazar, dil, açıklama, tarih
- **İçindekiler (TOC):** Otomatik navigasyon
- **Bölümler:** Her ~50 segmentte bir yeni bölüm (ayarlanabilir)
- **Zaman Damgaları:** Her paragrafın başında `[HH:MM:SS]` formatında
- **CSS Stillendirme:** Okunabilir, mobil uyumlu tasarım
- **EPUB 3 Standardı:** Tüm okuyucularla uyumlu (Apple Books, Google Play Books, Kobo, Calibre, vb.)

### EPUB Yapılandırması

```yaml
environment:
  - OUTPUT_FORMATS=txt,srt,epub
  - EPUB_CHAPTER_PER_SEGMENT=true    # Her segment ayrı bölüm (false = tek bölüm)
  - EPUB_ADD_TIMESTAMPS=true         # Zaman damgalarını göster
  - EPUB_TITLE_TEMPLATE="{filename}" # Başlık şablonu
```

---

## 🔧 Geliştirme / Yerel Çalıştırma

### Bağımlılıkları kurun
```bash
pip install -r requirements.txt
```

### Uygulamayı başlatın
```bash
python transcribe.py
```

### Test EPUB oluşturma
```python
from epub_generator import EPUBGenerator
from config import config
# ... segmentler ile test edin
```

---

## 🐳 Docker Hub'a Push (Opsiyonel)

```bash
# Build etiketle
docker build -t berzahbey/dedplay-video-text:latest .

# Login
docker login

# Push
docker push berzahbey/dedplay-video-text:latest
```

Sonra `docker-compose.yml` içindeki `image:` satırını açın ve `build:` kısmını kaldırın.

---

## 📄 PDF Çıktısı

Her transkript için Türkçe karakter destekli, paragraflara bölünmüş A4 PDF üretilir. Daha önce işlenmiş dosyaların eksik PDF'leri uygulama açılınca otomatik oluşturulur. Kapatmak için: `PDF_OUTPUT=false`.

## ✏️ Kelime Hatalarını Düzeltme

Uygulama her yeni transkriptte otomatik olarak:
- Whisper'ın sessiz bölümlerde uydurduğu kalıp cümleleri siler ("Altyazı M.K.", "Abone olmayı unutmayın" vb.),
- art arda tekrarlanan cümleleri ve "ve ve ve" gibi kelime tekrarlarını temizler,
- noktalamadan önceki boşlukları düzeltir,
- **düzeltme sözlüğünü** uygular.

Düzeltme sözlüğünü arayüzdeki **Kelime ayarları** düğmesinden düzenleyebilirsiniz. Aynı pencerede Whisper'a ipucu olarak verilen **özel isimler ve terimler** listesi de var (`models/ozel_kelimeler.txt`); isimlerin baştan doğru yazılmasını sağlar. Sözlükte sonu `*` olan kurallar ekli halleri de düzeltir (`pomodora* => pomodoro*`) (dosya: `/DATA/AppData/video-transcribe/models/duzeltmeler.txt`):

```
yanlış => doğru
inşallah => inşaallah
```

Eski dosyalar için kartlardaki **Düzelt** (tek dosya) veya **Tümünü düzelt** düğmesini kullanın. Video tekrar işlenmez, sadece metin düzeltilir.

İsteğe bağlı: `WHISPER_INITIAL_PROMPT` ortam değişkeniyle Whisper'a özel isim/terim ipucu verebilirsiniz.

## 🗑️ Sıradan Kaldırma ve Silme

- **Sıradaki dosyalar:** "Sırada" bölümünde **Göster**'e basın; tek tek (✕) ya da seçerek/toplu kaldırabilirsiniz. Şu an işlenen dosya için **İptal et** düğmesi var.
  - Web'den yüklenen dosyalar diskten silinir.
  - MeTube klasörü salt okunur bağlandığı için oradaki videolar silinmez, **atlananlar** listesine (`models/skipped_files.txt`) alınır ve bir daha işlenmez. "geri al" ile tekrar sıraya alınabilir.
- **Hazır dosyalar:** kütüphanede satırları seçip **Seçilenleri sil** veya ⋯ menüsünden **Sil**. TXT/PDF/EPUB/SRT birlikte silinir, video tekrar işlenmez.

## ↻ Eski Dosyaları Yeni Modelle Yenileme

Model değiştirdikten sonra (ör. `medium` → `large-v3-turbo`) eski transkriptleri yenilemek için kütüphanede dosyaları seçip **Seçilenleri yeniden işle**'ye basın (tek dosya için ⋯ → **Yeni modelle yenile**).
- Dosyalar yeni MeTube videolarının **önüne** eklenir (web'den yüklenenlerden sonra).
- Eski TXT/PDF/EPUB/SRT, yenisi hazır olana kadar silinmez; bekleyenler kütüphanede **yenilenecek** etiketiyle görünür.
- Vazgeçmek için "Sırada" listesinde ✕'ye basın — eski metin olduğu gibi kalır.
- Her satırda dosyanın hangi modelle işlendiği etiketlenir (**medium** sarı, güncel model yeşil). **Model** filtresinden "medium"ı seçip başlıktaki kutuyla hepsini işaretleyerek eskileri tek seferde yenileyebilirsiniz. (Bu özellikten önce işlenmiş dosyaların modeli satır uzunluğundan tahmin edilir.)
- Hemen işlenmesini istediğiniz tek dosya için ⋯ → **Hemen tekrar işle (sıranın başına)**.

## 🔂 Tekrar Döngülerini Azaltma

Whisper bazen aynı cümleyi defalarca yazar. Varsayılan olarak `CONDITION_ON_PREVIOUS_TEXT=false` ile bunun ana sebebi kapatılır; ayrıca "bir şey bir şey bir şey" gibi öbek tekrarları ve A-B-A-B cümle döngüleri temizlenir. İleri ayarlar (isteğe bağlı): `REPETITION_PENALTY` (ör. `1.1`), `NO_REPEAT_NGRAM_SIZE` (ör. `0`), `HALLUCINATION_SILENCE_THRESHOLD` (ör. `2`, işlemi biraz yavaşlatır).

## 🔁 Güncelleme (ZimaOS arayüzü)

`main` dalına yapılan her push, GitHub Actions ile `berzahbey/dedplay-video-text:latest` imajını derleyip Docker Hub'a gönderir. Sonra ZimaOS arayüzünden uygulamayı güncellemeniz yeterli.

İlk kurulumda GitHub → Settings → Secrets and variables → Actions altına iki secret ekleyin:
- `DOCKERHUB_USERNAME` = `berzahbey`
- `DOCKERHUB_TOKEN` = Docker Hub → Account Settings → Personal access tokens'tan alınan token (Read & Write)

---

## 🔄 Tekrar İşleme

Web arayüzünden "Tekrar İşle" butonu ile veya API ile:

```bash
curl -X POST http://localhost:8049/api/reprocess/dosya_adi.txt
```

Bu işlem mevcut TXT/SRT/EPUB çıktılarını siler, dosyayı `processed_files.txt` listesinden çıkarır ve bir sonraki taramada baştan işler. Kaynak video bulunamazsa hiçbir şey silinmez.

---

## 🩺 Health Check

```bash
curl http://localhost:8049/api/health
```

Dönüş:
```json
{
  "status": "healthy",
  "details": "Beklemede (Yeni dosya bekleniyor)",
  "model": "medium"
}
```

Docker HEALTHCHECK bu endpoint'i kullanır.

---

## 📊 Model Seçim Rehberi

| Model | Parametre | Hız (CPU) | Kalite | RAM | Kullanım Alanı |
|-------|-----------|-----------|--------|-----|----------------|
| `tiny` | 39M | ~32x | Düşük | ~1GB | Hızlı testler |
| `base` | 74M | ~16x | Orta | ~1GB | Genel kullanım |
| `small` | 244M | ~6x | İyi | ~2GB | **Dengeli (önerilen)** |
| `medium` | 769M | ~2x | **Çok İyi** | ~5GB | **Üretim (varsayılan)** |
| `large-v3` | 1550M | ~1x | En İyi | ~10GB | Maksimum kalite |

**Not:** `int8` quantization ile model boyutları ve RAM kullanımı ~%50 düşer, kalite kaybı minimal.

---

## 🐛 Sorun Giderme

### Model indirmiyor / hata veriyor
```bash
# Modeller klasörü izinleri
chmod -R 777 /DATA/AppData/video-transcribe/models
```

### ffmpeg bulunamadı
```bash
# Container içinde test
docker exec -it video-transcribe ffmpeg -version
```

### Çıktı dosyaları oluşmuyor
1. Logları kontrol edin: `docker logs video-transcribe`
2. `processed_files.txt` dosyasını kontrol edin (dosya zaten işlenmiş olabilir)
3. "Tekrar İşle" butonunu kullanın

### EPUB oluşmuyor
- `OUTPUT_FORMATS` içine `epub` eklendi mi?
- `ebooklib` kurulu mu? (requirements.txt'de var)
- Loglarda "EPUB generation failed" hatası var mı?

---

## 📝 Lisans

MIT License - Serbest kullanım ve dağıtım.

---

## 🤝 Katkı

1. Fork yapın
2. Feature branch oluşturun (`git checkout -b feature/yeni-ozellik`)
3. Commit yapın (`git commit -am 'Yeni özellik: ...'`)
4. Pushlayın (`git push origin feature/yeni-ozellik`)
5. Pull Request açın

---

## 📞 İletişim

- GitHub: [@berzahbey](https://github.com/berzahbey)
- Issues: [GitHub Issues](https://github.com/berzahbey/dedplay-video-text/issues)