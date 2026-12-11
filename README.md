# POULTRY SMARTBOX — AI Pipeline, Streamlit Dashboard, LLM & Telegram Bot

Backend Python, pipeline Machine Learning, dan dashboard interaktif untuk **POULTRY SMARTBOX** (*AI-Based Smart Poultry House Environmental Monitoring & Early Warning System*). Repositori ini menangani akuisisi log sensor, pembersihan dataset, pelatihan model klasifikasi, ekspor header C++ untuk Edge AI, analisis berbasis **Google Gemini LLM**, serta notifikasi darurat melalui **Bot Telegram**.

> [!NOTE]
> Repositori ini merupakan bagian dari ekosistem **POULTRY SMARTBOX**:
> - **ESP32 Utama (`poultry-smartbox-esp32`)** — Akuisisi sensor, Edge AI, OLED, alarm, dan Web Telemetry API.
> - **ESP32-CAM (`poultry-smartbox-esp32cam`)** — Live MJPEG stream, snapshot JPEG, dan kontrol lampu flash.
> - **AI & Dashboard (`poultry-smartbox-ai-dashboard`)** — Dashboard Streamlit, pipeline ML, Gemini LLM, dan Bot Telegram.

---

## Fitur Utama

- **Live Monitoring Dashboard (`poultry_ai/app.py`):** Antarmuka Streamlit responsif (desktop & mobile) dengan pembaruan parsial (`@st.fragment`), grafik historis multi-sensor, kalkulasi *Temperature-Humidity Index* (THI), serta integrasi live stream & kontrol lampu flash ESP32-CAM.
- **Data Engineering & ML Pipeline (`prepare_dataset.py`, `train_model.py`, `edge_exporter.py`):** Pembersihan log sensor nyata (`171` baris valid pada 3 kelas: `NORMAL`, `WASPADA`, `KRITIS`), komparasi algoritma (`RandomForest`, `DecisionTree`, `LogisticRegression`), visualisasi metrik, dan ekspor otomatis model tree ke header C++ `edge_model.h`.
- **Multi-Transport Acquisition (`transport.py`, `data_logger.py`, `live_inference.py`):** Mendukung komunikasi melalui **HTTP**, **Serial USB**, dan **MQTT** (`broker.hivemq.com`) untuk logging dataset maupun inferensi langsung.
- **AI Assistant (`llm_assistant.py`):** Integrasi **Google Gemini API** (`gemini-2.5-flash`) untuk menganalisis kondisi lingkungan kandang dan menghasilkan rekomendasi tindakan teknis.
- **Bot Telegram & Early Warning (`telegram_bot.py`):** Pengiriman peringatan otomatis saat status berubah ke `WASPADA` atau `KRITIS` lengkap dengan snapshot kamera terbaru serta mekanisme *cooldown* (eskalasi ke `KRITIS` tetap terkirim langsung).

---

## Struktur Repositori

```text
poultry-smartbox-ai-dashboard/
├── data/
│   ├── edge_impulse/                  # Ekspor CSV siap unggah ke Edge Impulse
│   ├── dataset_summary.json           # Ringkasan hasil cleaning dataset
│   ├── poultry_dataset_clean.csv      # Dataset bersih (171 baris, 3 kelas)
│   └── raw_sensor_log.csv             # Log mentah sensor
├── models/
│   ├── confusion_matrix.png           # Visualisasi confusion matrix
│   ├── feature_importance.png         # Visualisasi bobot fitur RandomForest
│   ├── metrics.json                   # Laporan metrik evaluasi model
│   └── poultry_model.joblib           # Model terlatih (scikit-learn)
├── poultry_ai/
│   ├── __init__.py
│   ├── app.py                         # Dashboard Streamlit utama
│   ├── config.py                      # Konfigurasi path, env, & konstanta fitur
│   ├── data_logger.py                 # Logger sensor (HTTP / Serial / MQTT)
│   ├── edge_exporter.py               # Generator header C++ edge_model.h
│   ├── features.py                    # Ekstraksi & validasi fitur (termasuk THI)
│   ├── live_inference.py              # Pipeline inferensi real-time + alert
│   ├── llm_assistant.py               # Klien Google Gemini API
│   ├── prepare_dataset.py             # Pembersihan & pelabelan dataset
│   ├── telegram_bot.py                # Bot Telegram interaktif & alert
│   ├── train_model.py                 # Training & komparasi model ML
│   └── transport.py                   # Abstraksi koneksi HTTP, Serial, & MQTT
├── tests/
│   └── test_pipeline.py               # Unit test pipeline (pytest)
├── .env.example                       # Template variabel lingkungan
├── .gitignore
├── pyrightconfig.json
├── README.md
└── requirements.txt
```

---

## Konfigurasi Variabel Lingkungan (`.env`)

Salin `.env.example` menjadi `.env` pada root proyek dan sesuaikan nilainya. File `.env` otomatis dimuat oleh `poultry_ai/config.py`.

| Variabel | Default | Keterangan |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(kosong)* | API Key Google Gemini untuk fitur AI Assistant |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Nama model Gemini yang digunakan |
| `TELEGRAM_BOT_TOKEN` | *(kosong)* | Token Bot Telegram dari `@BotFather` |
| `TELEGRAM_CHAT_ID` | *(kosong)* | Chat ID / Group ID tujuan notifikasi Telegram |
| `TELEGRAM_COOLDOWN_SEC` | `300` | Jeda minimal (detik) antar-peringatan status berulang |
| `ESP32_URL` | `http://192.168.8.1` | Base URL perangkat ESP32 Utama |
| `CAM_URL` | `http://192.168.8.2` | Base URL modul ESP32-CAM |

> [!IMPORTANT]
> Jangan pernah melakukan commit file `.env` atau kredensial API ke repositori Git. File `.env` sudah dikecualikan secara bawaan di dalam [`.gitignore`](.gitignore).

---

## Instalasi & Menjalankan Dashboard

### 1. Setup Virtual Environment

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

> [!TIP]
> Untuk pengguna Linux / macOS, aktifkan environment dengan `source .venv/bin/activate` dan salin file menggunakan `cp .env.example .env`.

### 2. Menjalankan Dashboard Streamlit

```powershell
streamlit run poultry_ai/app.py
```

---

## Alur Pipeline Data, ML & CLI

Setiap modul dalam paket `poultry_ai` dapat dijalankan secara mandiri melalui terminal (`python -m ...`):

### 1. Logging Data Sensor (`data_logger.py`)

```powershell
# Polling HTTP dari ESP32 Utama setiap 2 detik dengan label sesi
python -m poultry_ai.data_logger --mode http --url http://192.168.8.1 --interval 2 --label NORMAL --skip-invalid
```

### 2. Pembersihan & Validasi Dataset (`prepare_dataset.py`)

```powershell
python -m poultry_ai.prepare_dataset --input data/raw_sensor_log.csv --output data/poultry_dataset_clean.csv --apply-rule-labels
```

### 3. Training Model & Ekspor Edge AI (`train_model.py`)

```powershell
python -m poultry_ai.train_model --csv data/poultry_dataset_clean.csv --test-size 0.2
```

> [!NOTE]
> Secara default, `train_model.py` membandingkan `DecisionTree`, `RandomForest`, dan `LogisticRegression`, menyimpan model terbaik ke `models/poultry_model.joblib`, dan mengekspor logika tree ke header C++ `edge_model.h` (gunakan flag `--no-edge-export` untuk melewati tahap ekspor C++).

### 4. Live Inference & Bot Telegram (`live_inference.py` / `telegram_bot.py`)

```powershell
# Menjalankan inferensi real-time dengan notifikasi Telegram otomatis
python -m poultry_ai.live_inference --mode http --url http://192.168.8.1 --cam-url http://192.168.8.2 --telegram

# Menjalankan Bot Telegram interaktif secara terpisah
python -m poultry_ai.telegram_bot --esp-url http://192.168.8.1 --cam-url http://192.168.8.2
```

### 5. Menjalankan Unit Test (`pytest`)

```powershell
pytest -v
```

---

## Ringkasan Dataset & Performa Model (`models/metrics.json`)

Dataset bersih pada [`data/poultry_dataset_clean.csv`](data/poultry_dataset_clean.csv) terdiri dari **171 baris** (`136` train / `35` test) dengan distribusi kelas: `NORMAL` (80), `KRITIS` (70), dan `WASPADA` (21).

### Bobot Fitur (*Feature Importance* — RandomForest)

| Fitur | Deskripsi | Feature Importance |
| :--- | :--- | :--- |
| `temp_c` | Suhu lingkungan kandang (deg C) | `0.3350` |
| `thi` | *Temperature-Humidity Index* (`0.8*T + (RH/100)*(T - 14.4) + 46.4`) | `0.2722` |
| `humidity_pct` | Kelembapan relatif (%) | `0.2157` |
| `mq_filtered` | Nilai ADC terfilter sensor gas MQ-135 | `0.1508` |
| `ir_level` | Status digital sensor pintu IR (`0` / `1`) | `0.0187` |
| `light_raw` | Status digital sensor cahaya LDR (`0` / `1`) | `0.0076` |

### Contoh Output Evaluasi (`models/metrics.json`)

```json
{
  "best_model": "RandomForest",
  "total_rows": 171,
  "train_rows": 136,
  "test_rows": 35,
  "best_metrics": {
    "accuracy": 1.0,
    "precision_macro": 1.0,
    "recall_macro": 1.0,
    "f1_macro": 1.0,
    "f1_weighted": 1.0
  }
}
```

> [!WARNING]
> Pada [`data/dataset_summary.json`](data/dataset_summary.json), tercatat peringatan *class imbalance* (`WASPADA` = 21 baris vs `NORMAL` = 80 baris). Penambahan sampel data lapangan untuk kelas `WASPADA` disarankan sebelum digunakan di lingkungan produksi skala besar.
