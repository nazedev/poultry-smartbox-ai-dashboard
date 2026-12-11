"""Data Logger sensor nyata POULTRY SMARTBOX menuju CSV (HTTP / Serial / MQTT)."""

from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from poultry_ai.config import (
    CLASSES,
    DEFAULT_ESP32_URL,
    DEFAULT_MQTT_BROKER,
    DEFAULT_MQTT_PORT,
    DEFAULT_MQTT_TOPIC_PREDICTION,
    DEFAULT_MQTT_TOPIC_TELEMETRY,
    DEFAULT_SERIAL_BAUD,
    MIN_DATASET_ROWS,
    RAW_CSV_PATH,
    RAW_LOG_COLUMNS,
)
from poultry_ai.features import extract_feature_row, is_truthy
from poultry_ai.transport import MqttTransport, SerialTransport, fetch_telemetry_http


def telemetry_to_log_row(
    payload: dict[str, Any],
    source_mode: str,
    label: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Mengubah JSON telemetri ESP32 menjadi satu baris siap simpan ke CSV."""
    clean_label = label.strip().upper()
    if clean_label and clean_label not in CLASSES and clean_label != "UNLABELED":
        raise ValueError(f"Label tidak dikenal: {label!r}. Pilih dari {CLASSES} atau kosong.")

    feat = extract_feature_row(payload)
    if feat is not None:
        quality = "OK"
    elif is_truthy(payload.get("dht_valid")):
        quality = "PARTIAL"
    else:
        quality = "INVALID_SENSOR"

    return {
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "source_mode": source_mode,
        "device": payload.get("device", "poultry-devkit"),
        "uptime_ms": payload.get("uptime_ms", ""),
        "rtc_status": payload.get("rtc_status", ""),
        "timestamp": payload.get("timestamp") or "",
        "dht_valid": is_truthy(payload.get("dht_valid")),
        "temp_c": payload.get("temp_c") if payload.get("temp_c") is not None else "",
        "humidity_pct": payload.get("humidity_pct") if payload.get("humidity_pct") is not None else "",
        "light_mode": payload.get("light_mode", ""),
        "light_raw": payload.get("light_raw") if payload.get("light_raw") is not None else "",
        "light_category": payload.get("light_category", ""),
        "mq_raw": payload.get("mq_raw") if payload.get("mq_raw") is not None else "",
        "mq_filtered": payload.get("mq_filtered") if payload.get("mq_filtered") is not None else "",
        "mq_adc_pct": payload.get("mq_adc_pct") if payload.get("mq_adc_pct") is not None else "",
        "mq_warmup_ok": is_truthy(payload.get("mq_warmup_ok")),
        "gas_status": payload.get("gas_status", "raw_uncalibrated"),
        "ir_level": payload.get("ir_level") if payload.get("ir_level") is not None else "",
        "ir_transitions": payload.get("ir_transitions") if payload.get("ir_transitions") is not None else "",
        "door_status": payload.get("door_status", ""),
        "ack": is_truthy(payload.get("ack")),
        "data_quality": quality,
        "label": clean_label or "UNLABELED",
        "notes": notes.strip(),
    }


def append_log_row(csv_path: Path, row: dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=RAW_LOG_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def summarize_csv_counts(csv_path: Path) -> dict[str, Any]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return {"total": 0, "valid_ok": 0, "labels": {}}
    total = 0
    valid_ok = 0
    label_counts: Counter[str] = Counter()
    with csv_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            total += 1
            if r.get("data_quality") == "OK":
                valid_ok += 1
            lbl = (r.get("label") or "UNLABELED").strip().upper()
            label_counts[lbl] += 1
    return {"total": total, "valid_ok": valid_ok, "labels": dict(label_counts)}


def run_logger(args: argparse.Namespace) -> None:
    csv_path = Path(args.output)
    serial_conn: SerialTransport | None = None
    mqtt_conn: MqttTransport | None = None

    if args.mode == "serial":
        if not args.port:
            raise ValueError("Mode serial memerlukan --port (mis. --port COM3)")
        serial_conn = SerialTransport(args.port, baudrate=args.baud)
        if args.sync_rtc:
            serial_conn.sync_rtc()
            print("[RTC] Perintah SET_TIME dikirim ke ESP32.")
    elif args.mode == "mqtt":
        mqtt_conn = MqttTransport(args.broker, args.mqtt_port, args.topic_telemetry, DEFAULT_MQTT_TOPIC_PREDICTION)

    session_saved = 0
    last_uptime: Any = None
    print(f"[LOGGER] Mode={args.mode} | Output={csv_path} | Label sesi={args.label or 'UNLABELED'}")
    print(f"[LOGGER] Target minimal Stage 3: {MIN_DATASET_ROWS} baris valid. Tekan Ctrl+C untuk berhenti.")

    try:
        while True:
            if args.target and session_saved >= args.target:
                print(f"[LOGGER] Target sesi ({args.target} baris) tercapai.")
                break

            payload: dict[str, Any] | None = None
            try:
                if args.mode == "http":
                    payload = fetch_telemetry_http(args.url, timeout=3.0)
                elif args.mode == "serial" and serial_conn is not None:
                    payload = serial_conn.read_telemetry()
                elif args.mode == "mqtt" and mqtt_conn is not None:
                    payload = mqtt_conn.read_telemetry(timeout=3.0)
            except Exception as exc:
                print(f"[WARN] Gagal membaca data: {exc}")
                time.sleep(args.interval)
                continue

            if payload is None:
                time.sleep(0.2)
                continue

            uptime = payload.get("uptime_ms")
            if uptime is not None and uptime == last_uptime:
                time.sleep(0.5)
                continue
            last_uptime = uptime

            row = telemetry_to_log_row(payload, args.mode, label=args.label, notes=args.notes)
            if args.skip_invalid and row["data_quality"] != "OK":
                print(f"[SKIP] Kualitas data={row['data_quality']} (dht_valid={row['dht_valid']})")
                time.sleep(args.interval if args.mode == "http" else 0.1)
                continue

            append_log_row(csv_path, row)
            session_saved += 1
            stats = summarize_csv_counts(csv_path)
            print(
                f"[{session_saved}] {row['logged_at']} | T={row['temp_c']}C RH={row['humidity_pct']}% "
                f"MQ={row['mq_raw']} L={row['light_raw']} IR={row['ir_level']} | "
                f"qual={row['data_quality']} lbl={row['label']} | Total valid CSV={stats['valid_ok']}/{MIN_DATASET_ROWS}"
            )

            if args.mode == "http":
                time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n[LOGGER] Dihentikan oleh pengguna.")
    finally:
        if serial_conn is not None:
            serial_conn.close()
        if mqtt_conn is not None:
            mqtt_conn.close()
        final_stats = summarize_csv_counts(csv_path)
        print(f"[SUMMARY] File: {csv_path} | Total={final_stats['total']} | Valid={final_stats['valid_ok']} | Kelas={final_stats['labels']}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Logger data sensor nyata POULTRY SMARTBOX ke CSV.")
    parser.add_argument("--mode", choices=["http", "serial", "mqtt"], default="http", help="Metode komunikasi IoT.")
    parser.add_argument("--url", default=DEFAULT_ESP32_URL, help="Base URL ESP32 untuk mode HTTP.")
    parser.add_argument("--port", default="", help="Port COM untuk mode serial (mis. COM3).")
    parser.add_argument("--baud", type=int, default=DEFAULT_SERIAL_BAUD, help="Baud rate serial.")
    parser.add_argument("--sync-rtc", action="store_true", help="Sinkronkan waktu DS3231 dari jam PC saat mulai.")
    parser.add_argument("--broker", default=DEFAULT_MQTT_BROKER, help="Broker MQTT.")
    parser.add_argument("--mqtt-port", type=int, default=DEFAULT_MQTT_PORT, help="Port MQTT.")
    parser.add_argument("--topic-telemetry", default=DEFAULT_MQTT_TOPIC_TELEMETRY, help="Topik telemetry MQTT.")
    parser.add_argument("--output", default=str(RAW_CSV_PATH), help="Lokasi file CSV output.")
    parser.add_argument("--interval", type=float, default=2.0, help="Interval polling HTTP (detik).")
    parser.add_argument("--target", type=int, default=0, help="Stop otomatis setelah N baris sesi (0=tanpa batas).")
    parser.add_argument("--label", default="", help="Label sesi: NORMAL, WASPADA, KRITIS, atau kosong.")
    parser.add_argument("--notes", default="", help="Catatan protokol pengujian (mis. suhu ruang normal).")
    parser.add_argument("--skip-invalid", action="store_true", help="Lewati baris dengan dht_valid=false.")
    return parser


if __name__ == "__main__":
    run_logger(build_parser().parse_args())
