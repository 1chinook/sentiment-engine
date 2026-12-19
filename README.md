# Sentiment Engine

Canlı yayın klip otomasyonu (`stream_chat`), film analiz araçları (`movie_reviews`) ve piyasa tahmin sistemleri (`market_pulse`) için asenkron veri toplama, Türkçe/İngilizce NLP duygu/hype analizi, Spike/Webhook bildirimleri ve Dead Letter Queue (DLQ) kurtarma sunan FastAPI mikroservisi.

| Alan | Değer |
|---|---|
| **Kategori** | Backend API + Web Kontrol Paneli |
| **Teknoloji** | Python 3.11 + FastAPI + Uvicorn + SQLAlchemy |
| **Port / URL** | `8001` · `http://localhost:8001/dashboard` |
| **Başlatıcı** | `start.ps1` / `..\UYGULAMALAR\03-Yapay-Zeka-ve-Medya\Sentiment Engine.exe` veya `docker compose up --build -d` |
| **Doğrulama** | `.\.venv\Scripts\python.exe -m pytest` |

## Özellikler

- **Çok Dilli Duygu ve Hype Puanlama:** Türkçe/İngilizce Twitch sohbeti, film yorumu ve piyasa başlığı analizi; rutin sohbet gürültüsü filtreleme.
- **Dayanıklı Orkestrasyon:** Eşzamanlılık kilidi, üstel geri çekilme, `logs/failed_batches.jsonl` DLQ yedekleme ve atomik kurtarma.
- **Spike & Webhook Bildirimleri:** Ani pozitif hype veya negatif tepki patlamalarında dış servislere HTTP `POST` bildirimi.
- **Canlı Panel ve Swagger UI:** `/dashboard`, `/docs` ve `/api/v1/health` uç noktaları.

## Klasör Yapısı

```text
sentiment-engine/
├── app/                    # FastAPI uygulaması, API rotaları, NLP/hype servisleri
├── alembic/                # Veritabanı migration dosyaları
├── scripts/                # Yük simülasyonu ve yardımcı betikler
├── tests/                  # Pytest birim ve entegrasyon testleri
├── start.ps1               # Tek tık yerel başlatıcı (port 8001)
├── Dockerfile              # Konteyner imajı
├── docker-compose.yml      # PostgreSQL 16 + API orkestrasyonu
├── requirements.txt        # Python bağımlılıkları
├── AGENTS.md               # Mühendislik kuralları
└── README.md
```

## Kurulum ve Çalıştırma

### Yerel Başlatma (Windows — Önerilen)
`..\UYGULAMALAR\03-Yapay-Zeka-ve-Medya\Sentiment Engine.exe` veya `.\start.ps1` çalıştırın (`.venv` ortamını otomatik algılar, `8001` portunu temizleyip yeniden başlatır ve kontrol panelini açar).

### Docker Compose
Tek komutla **PostgreSQL 16** ve **`sentiment-engine`** servisini ayağa kaldırın:

```bash
docker compose up --build -d
```

- **Web Dashboard:** http://localhost:8001/dashboard
- **Swagger UI:** http://localhost:8001/docs
- **Sağlık Kontrolü:** http://localhost:8001/api/v1/health

## Testler ve Doğrulama

```powershell
# Yerel (.venv)
.\.venv\Scripts\python.exe -m pytest

# Docker içinde
docker compose exec sentiment-engine pytest
```

---

## Mimari Genel Bakış

```mermaid
flowchart LR
    subgraph Ingestors["Veri Toplama (Ingestion)"]
        Mock["MockStreamIngestor<br/>(TEST_SIMULATION)"]
        Real["CompositeProductionIngestor<br/>(RSS/Atom + Twitch IRC)"]
    end

    subgraph Core["Merkezi Orkestrasyon"]
        Orch["PipelineOrchestrator<br/>• Concurrency Lock (_is_running)<br/>• Exponential Backoff (1s, 2s, 4s)<br/>• asyncio.to_thread NLP İzolasyonu"]
        NLP["SentimentAnalyzer (Singleton)<br/>cardiffnlp/twitter-xlm-roberta-base-sentiment"]
        Alert["SpikeAlertDetector<br/>Hype / Backlash Webhook"]
    end

    subgraph Storage["Veri Katmanı & Dayanıklılık"]
        PG[("PostgreSQL 16<br/>Async SQLAlchemy 2.0")]
        DLQ["Local DLQ<br/>logs/failed_batches.jsonl"]
        BadDLQ["Isolated Corrupted<br/>logs/corrupted_dlq.jsonl"]
    end

    Ingestors --> Orch
    Orch -->|to_thread| NLP
    Orch -->|bulk_insert| PG
    Orch -.->|DB Hatasında Rollback & Yedek| DLQ
    DLQ -.->|recover_dlq Atomik Kurtarma| PG
    DLQ -.->|Bozuk JSON İzolasyonu| BadDLQ
    Orch --> Alert
    Alert -->|HTTP POST Webhook| Ext["Klip Otomasyonu & Dış Servisler"]
```

---

## Temel API Uç Noktaları

| Metot | Uç Nokta | Açıklama |
| :--- | :--- | :--- |
| `POST` | `/api/v1/analyze` | Tekil (`text`) veya toplu (`texts`) metinleri anlık analiz eder; etiket (`positive`, `negative`, `neutral`), güven skoru (`0.0 - 1.0`), polarite skoru (`-1.0 - 1.0`) ve süreyi (`ms`) döndürür. |
| `GET` | `/api/v1/sentiment/{topic}` | Belirli bir konu (`stream_chat`, `movie_reviews`, `market_pulse`) için son **5 dakikalık** ve **1 saatlik** hareketli ortalamaları, mesaj hacmini ve dakikalık zaman serisini döndürür. |
| `POST` | `/api/v1/simulation/trigger` | Belirli bir konuda pozitif/negatif/nötr yönde anlık sentetik veri patlaması (spike) tetikler. |
| `GET` | `/api/v1/alerts` | Algılanan son duygu patlamalarını (hype / backlash) ve kayıtlı webhook adreslerini listeler. |
| `POST` | `/api/v1/alerts/webhooks` | Ani duygu patlamalarında otomatik `POST` bildirimi alacak dış servis (örn. klip otomasyonu) webhook URL'sini kaydeder. |
| `POST` | `/api/v1/orchestrator/recover-dlq` | `logs/failed_batches.jsonl` dosyasındaki kayıtları PostgreSQL'e manuel kurtarır. |
| `GET` | `/api/v1/health` | PostgreSQL bağlantısı, APScheduler worker durumu, DLQ bekleyen kayıt sayısı ve NLP model durumunu döndürür. |

---

## Diğer Projeleriniz İçin Entegrasyon Örnekleri (Python `httpx`)

### 1. Canlı Yayın Klip Otomasyonu Entegrasyonu (Webhook + `stream_chat`)
Klip otomasyon servisinizin, sohbette ani bir **pozitif hype** veya **negatif tepki** patlaması olduğunda otomatik tetiklenmesi için webhook kaydedin:

```python
import httpx

SENTIMENT_ENGINE_URL = "http://localhost:8001"

async def setup_clip_webhook():
    async with httpx.AsyncClient(base_url=SENTIMENT_ENGINE_URL) as client:
        # 1. Klip servisinizin webhook adresini kaydedin
        await client.post(
            "/api/v1/alerts/webhooks",
            json={"url": "http://clip-automation-service:9000/webhooks/hype-spike"},
        )

        # 2. İsterseniz canlı yayın sohbetinin son 5 dakikalık hype ortalamasını sorgulayın
        resp = await client.get("/api/v1/sentiment/stream_chat")
        stats = resp.json()
        if stats["window_5m"]["moving_avg_sentiment"] > 0.60:
            print("Yüksek Hype! Klip tetikleniyor...")
```

### 2. Film Analiz Araçları Entegrasyonu (`POST /api/v1/analyze`)
```python
import httpx

async def analyze_movie_reviews(reviews: list[str]):
    async with httpx.AsyncClient(base_url="http://localhost:8001") as client:
        resp = await client.post(
            "/api/v1/analyze",
            json={
                "texts": reviews,
                "topic": "movie_reviews",
                "source": "movie_analyzer_app",
                "persist": True,
            },
        )
        return resp.json()
```

### 3. Piyasa Tahmin Sistemleri Entegrasyonu (`GET /api/v1/sentiment/market_pulse`)
```python
import httpx

async def get_market_sentiment_signal():
    async with httpx.AsyncClient(base_url="http://localhost:8001") as client:
        resp = await client.get("/api/v1/sentiment/market_pulse")
        data = resp.json()
        return {
            "ma_5m": data["window_5m"]["moving_avg_sentiment"],
            "ma_1h": data["window_1h"]["moving_avg_sentiment"],
            "volume_1h": data["window_1h"]["message_volume"],
        }
```

---

## Çalışma Modları ve Güvenlik (`.env`)

- **`WORK_MODE=TEST_SIMULATION` (Varsayılan):** `MockStreamIngestor` ile her 10 saniyede bir gerçekçi Türkçe/İngilizce Twitch/Kick sohbeti, film yorumu ve piyasa başlığı üretir.
- **`WORK_MODE=PRODUCTION`:** `CompositeProductionIngestor` devreye girer; `MARKET_RSS_URLS`, `MOVIE_RSS_URLS` üzerinden gerçek RSS/Atom beslemelerini ve `TWITCH_CHANNEL` tanımlıysa anonim Twitch IRC sohbetini canlı dinler.
- **`API_KEY` Güvenliği:** `.env` içinde `API_KEY=gizli-anahtar` tanımlandığında yazma/analiz uç noktaları `X-API-Key: gizli-anahtar` başlığını zorunlu tutar. Boş bırakıldığında geliştirme kolaylığı için açık çalışır.

---

## Testler ve Yük Simülasyonu

```bash
# Birim, Orkestratör/DLQ, Spike Alert ve API Entegrasyon Testleri
docker compose exec sentiment-engine pytest

# Yüksek Hacimli Eşzamanlı Stres ve DB Tutarlılık Testi
docker compose exec sentiment-engine python scripts/simulate_load.py --base-url http://localhost:8001
```

Ana modeli ve iki dilli yedek yöntemi aynı Türkçe örneklerle karşılaştırmak için `text,label` sütunlu bir UTF-8 CSV kullan. Etiketler `positive`, `neutral` veya `negative` olmalı.

```sh
python -m scripts.compare_backends etiketli-ornekler.csv
```

Komut her yöntem için doğruluk, karışıklık matrisi ve işleme süresini raporlar. Ana model yüklenemediğinde karşılaştırma hata koduyla sona erer.
