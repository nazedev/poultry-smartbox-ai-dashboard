"""Konfigurasi terpusat untuk pipeline data, ML, dan dashboard POULTRY SMARTBOX."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def load_dotenv_file(env_path: Path) -> None:
    """Memuat variabel dari file .env lokal tanpa menimpa env var yang sudah ada."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


load_dotenv_file(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
FIRMWARE_MAIN_SRC = BASE_DIR / "firmware" / "esp32_main" / "src"

RAW_CSV_PATH = DATA_DIR / "raw_sensor_log.csv"
CLEAN_CSV_PATH = DATA_DIR / "poultry_dataset_clean.csv"
DATASET_SUMMARY_PATH = DATA_DIR / "dataset_summary.json"
LIVE_PRED_CSV_PATH = DATA_DIR / "live_predictions.csv"
HISTORY_DB_PATH = DATA_DIR / "poultry_history.db"

MODEL_PATH = MODELS_DIR / "poultry_model.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
CONFUSION_MATRIX_PNG = MODELS_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PNG = MODELS_DIR / "feature_importance.png"
EDGE_MODEL_HEADER = FIRMWARE_MAIN_SRC / "edge_model.h"

DEFAULT_ESP32_URL = os.getenv("ESP32_URL", "http://192.168.8.1")
DEFAULT_CAM_URL = os.getenv("CAM_URL", "http://192.168.8.2")
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
TELEGRAM_COOLDOWN_SEC = int(os.getenv("TELEGRAM_COOLDOWN_SEC", "300"))
DEFAULT_SERIAL_BAUD = 115200
DEFAULT_MQTT_BROKER = "broker.hivemq.com"
DEFAULT_MQTT_PORT = 1883
DEFAULT_MQTT_TOPIC_TELEMETRY = "poultry/smartbox/telemetry"
DEFAULT_MQTT_TOPIC_PREDICTION = "poultry/smartbox/prediction"

MIN_DATASET_ROWS = 150
CLASSES = ["NORMAL", "WASPADA", "KRITIS"]
FEATURE_COLUMNS = [
    "temp_c",
    "humidity_pct",
    "mq_filtered",
    "light_raw",
    "ir_level",
    "thi",
]

RAW_LOG_COLUMNS = [
    "logged_at",
    "source_mode",
    "device",
    "uptime_ms",
    "rtc_status",
    "timestamp",
    "dht_valid",
    "temp_c",
    "humidity_pct",
    "light_mode",
    "light_raw",
    "light_category",
    "mq_raw",
    "mq_filtered",
    "mq_adc_pct",
    "mq_warmup_ok",
    "gas_status",
    "ir_level",
    "ir_transitions",
    "door_status",
    "ack",
    "data_quality",
    "label",
    "notes",
]
