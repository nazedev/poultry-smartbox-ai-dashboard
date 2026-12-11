"""Service Python Live ML Inference + Feedback ke Aktuator ESP32 + Penyimpanan Riwayat SQLite/CSV."""

from __future__ import annotations

import argparse
import csv
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from poultry_ai.config import (
    DEFAULT_CAM_URL,
    DEFAULT_ESP32_URL,
    DEFAULT_MQTT_BROKER,
    DEFAULT_MQTT_PORT,
    DEFAULT_MQTT_TOPIC_PREDICTION,
    DEFAULT_MQTT_TOPIC_TELEMETRY,
    DEFAULT_SERIAL_BAUD,
    FEATURE_COLUMNS,
    HISTORY_DB_PATH,
    LIVE_PRED_CSV_PATH,
    MODEL_PATH,
    TELEGRAM_COOLDOWN_SEC,
)
from poultry_ai.features import extract_feature_row
from poultry_ai.telegram_bot import TelegramNotifier
from poultry_ai.transport import (
    MqttTransport,
    SerialTransport,
    fetch_telemetry_http,
    push_prediction_http,
)


def load_trained_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model terlatih belum ada di {model_path}. Jalankan train_model.py dengan dataset nyata terlebih dahulu."
        )
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError("Format file model tidak valid.")
    return bundle


def predict_from_telemetry(bundle: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any] | None:
    feat = extract_feature_row(payload)
    if feat is None:
        return None
    model = bundle["model"]
    features = bundle.get("features", FEATURE_COLUMNS)
    row_df = pd.DataFrame([[feat[col] for col in features]], columns=features)
    label = str(model.predict(row_df)[0])
    conf: float | None = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(row_df)[0]
        conf = float(max(proba))
    return {"prediction": label, "confidence": conf, "features": feat}


def init_history_db(db_path: Path = HISTORY_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS telemetry_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    esp_timestamp TEXT,
                    temp_c REAL,
                    humidity_pct REAL,
                    mq_raw INTEGER,
                    mq_filtered REAL,
                    light_raw INTEGER,
                    ir_level INTEGER,
                    thi REAL,
                    prediction TEXT,
                    confidence REAL,
                    alarm INTEGER,
                    source_mode TEXT
                )
                """
            )


def save_prediction_record(
    payload: dict[str, Any],
    pred_result: dict[str, Any] | None,
    source_mode: str,
    csv_path: Path = LIVE_PRED_CSV_PATH,
    db_path: Path = HISTORY_DB_PATH,
) -> None:
    now_iso = datetime.now().isoformat(timespec="seconds")
    feat = pred_result["features"] if pred_result else extract_feature_row(payload)
    label = pred_result["prediction"] if pred_result else ""
    conf = pred_result["confidence"] if pred_result else None
    alarm = 1 if label == "KRITIS" else 0

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "recorded_at",
        "esp_timestamp",
        "temp_c",
        "humidity_pct",
        "mq_raw",
        "mq_filtered",
        "light_raw",
        "ir_level",
        "thi",
        "prediction",
        "confidence",
        "alarm",
        "source_mode",
    ]
    write_hdr = not csv_path.exists() or csv_path.stat().st_size == 0
    row = {
        "recorded_at": now_iso,
        "esp_timestamp": payload.get("timestamp") or "",
        "temp_c": payload.get("temp_c"),
        "humidity_pct": payload.get("humidity_pct"),
        "mq_raw": payload.get("mq_raw"),
        "mq_filtered": payload.get("mq_filtered"),
        "light_raw": payload.get("light_raw"),
        "ir_level": payload.get("ir_level"),
        "thi": feat["thi"] if feat else None,
        "prediction": label,
        "confidence": round(conf, 4) if conf is not None else None,
        "alarm": alarm,
        "source_mode": source_mode,
    }
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if write_hdr:
            writer.writeheader()
        writer.writerow(row)

    init_history_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn:
        with conn:
            conn.execute(
                """
                INSERT INTO telemetry_history (
                    recorded_at, esp_timestamp, temp_c, humidity_pct, mq_raw, mq_filtered,
                    light_raw, ir_level, thi, prediction, confidence, alarm, source_mode
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row["recorded_at"],
                    row["esp_timestamp"],
                    row["temp_c"],
                    row["humidity_pct"],
                    row["mq_raw"],
                    row["mq_filtered"],
                    row["light_raw"],
                    row["ir_level"],
                    row["thi"],
                    row["prediction"],
                    row["confidence"],
                    row["alarm"],
                    row["source_mode"],
                ),
            )


def run_live(args: argparse.Namespace) -> None:
    bundle = load_trained_bundle(Path(args.model))
    serial_conn: SerialTransport | None = None
    mqtt_conn: MqttTransport | None = None

    if args.mode == "serial":
        if not args.port:
            raise ValueError("Mode serial memerlukan --port (mis. COM3)")
        serial_conn = SerialTransport(args.port, baudrate=args.baud)
    elif args.mode == "mqtt":
        mqtt_conn = MqttTransport(args.broker, args.mqtt_port, args.topic_telemetry, args.topic_prediction)

    notifier: TelegramNotifier | None = None
    if args.telegram:
        notifier = TelegramNotifier(cooldown_sec=args.telegram_cooldown)
        if not notifier.is_configured:
            print("[WARN] --telegram aktif tetapi TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID belum diset di .env")

    last_uptime: Any = None
    print(f"[INFERENCE] Aktif ({args.mode}) | Model={args.model}. Tekan Ctrl+C untuk berhenti.")
    try:
        while True:
            payload: dict[str, Any] | None = None
            try:
                if args.mode == "http":
                    payload = fetch_telemetry_http(args.url, timeout=3.0)
                elif args.mode == "serial" and serial_conn is not None:
                    payload = serial_conn.read_telemetry()
                elif args.mode == "mqtt" and mqtt_conn is not None:
                    payload = mqtt_conn.read_telemetry(timeout=3.0)
            except Exception as exc:
                print(f"[WARN] Gagal baca telemetry: {exc}")
                time.sleep(args.interval)
                continue

            if payload is None:
                time.sleep(0.2)
                continue

            uptime = payload.get("uptime_ms")
            if uptime is not None and uptime == last_uptime:
                time.sleep(0.4)
                continue
            last_uptime = uptime

            res = predict_from_telemetry(bundle, payload)
            if res is None:
                print("[SKIP] Pembacaan sensor tidak valid (dht_valid=false / nilai null). Prediksi tidak dikirim.")
                time.sleep(args.interval if args.mode == "http" else 0.1)
                continue

            lbl = res["prediction"]
            conf = res["confidence"]
            try:
                if args.mode == "http":
                    push_prediction_http(args.url, lbl, conf, source="python_http")
                elif args.mode == "serial" and serial_conn is not None:
                    serial_conn.send_prediction(lbl, conf)
                elif args.mode == "mqtt" and mqtt_conn is not None:
                    mqtt_conn.send_prediction(lbl, conf)
                pushed = "OK"
            except Exception as exc:
                pushed = f"ERR ({exc})"

            save_prediction_record(payload, res, args.mode)
            if notifier and notifier.is_configured:
                sent = notifier.notify_if_needed(payload, res, cam_url=args.cam_url)
                if sent:
                    print(f"[TELEGRAM] Notifikasi {lbl} (+foto jika kamera aktif) terkirim.")
            conf_pct = f"{conf * 100:.1f}%" if conf is not None else "N/A"
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}] T={payload.get('temp_c')}C RH={payload.get('humidity_pct')}% "
                f"MQ={payload.get('mq_raw')} -> PRED={lbl} ({conf_pct}) | Push ESP32={pushed}"
            )
            if args.mode == "http":
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[INFERENCE] Dihentikan.")
    finally:
        if serial_conn:
            serial_conn.close()
        if mqtt_conn:
            mqtt_conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Live ML Inference & Actuator Feedback untuk POULTRY SMARTBOX.")
    parser.add_argument("--mode", choices=["http", "serial", "mqtt"], default="http")
    parser.add_argument("--url", default=DEFAULT_ESP32_URL)
    parser.add_argument("--port", default="")
    parser.add_argument("--baud", type=int, default=DEFAULT_SERIAL_BAUD)
    parser.add_argument("--broker", default=DEFAULT_MQTT_BROKER)
    parser.add_argument("--mqtt-port", type=int, default=DEFAULT_MQTT_PORT)
    parser.add_argument("--topic-telemetry", default=DEFAULT_MQTT_TOPIC_TELEMETRY)
    parser.add_argument("--topic-prediction", default=DEFAULT_MQTT_TOPIC_PREDICTION)
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--telegram", action="store_true", help="Kirim alert WASPADA/KRITIS ke Bot Telegram.")
    parser.add_argument("--cam-url", default=DEFAULT_CAM_URL, help="URL ESP32-CAM untuk lampiran foto alert.")
    parser.add_argument("--telegram-cooldown", type=int, default=TELEGRAM_COOLDOWN_SEC)
    run_live(parser.parse_args())


if __name__ == "__main__":
    main()
