"""Unit & integration tests untuk pipeline POULTRY SMARTBOX (menggunakan temp_dir, bukan folder data/ produksi)."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from poultry_ai.data_logger import append_log_row, summarize_csv_counts, telemetry_to_log_row
from poultry_ai.features import compute_thi, extract_feature_row
from poultry_ai.live_inference import load_trained_bundle, predict_from_telemetry, save_prediction_record
from poultry_ai.llm_assistant import build_grounded_context
from poultry_ai.prepare_dataset import prepare_dataset
from poultry_ai.telegram_bot import TelegramNotifier, format_alert_message
from poultry_ai.train_model import train_and_evaluate


def _make_sample_payload(temp_c: float, rh: float, mq: int, light_raw: int, ir_level: int, dht_valid: bool = True, uptime: int = 1000) -> dict:
    return {
        "schema_version": 2,
        "device": "poultry-devkit",
        "uptime_ms": uptime,
        "rtc_status": "read_ok",
        "timestamp": f"2026-12-08T16:00:{uptime % 60:02d}",
        "dht_valid": dht_valid,
        "temp_c": temp_c if dht_valid else None,
        "humidity_pct": rh if dht_valid else None,
        "light_mode": "digital_do",
        "light_raw": light_raw,
        "light_category": "Gelap" if light_raw == 1 else "Terang",
        "mq_raw": mq,
        "mq_filtered": float(mq),
        "mq_adc_pct": int(mq * 100 / 4095),
        "mq_warmup_ok": False,
        "gas_status": "raw_uncalibrated",
        "ir_level": ir_level,
        "ir_transitions": 1,
        "door_status": "Tertutup" if ir_level == 0 else "Terbuka",
        "ack": False,
    }


class TestPoultryPipeline(unittest.TestCase):
    def test_feature_extraction_rejects_invalid_dht(self) -> None:
        bad = _make_sample_payload(28.0, 55.0, 120, 0, 0, dht_valid=False)
        self.assertIsNone(extract_feature_row(bad))

        good = _make_sample_payload(28.0, 60.0, 150, 1, 0, dht_valid=True)
        feat = extract_feature_row(good)
        self.assertIsNotNone(feat)
        self.assertAlmostEqual(feat["thi"], compute_thi(28.0, 60.0), places=3)

    def test_end_to_end_logger_prepare_train_infer_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_csv = root / "raw.csv"
            clean_csv = root / "clean.csv"
            summary_json = root / "summary.json"
            model_path = root / "model.joblib"
            metrics_path = root / "metrics.json"
            cm_png = root / "cm.png"
            fi_png = root / "fi.png"
            edge_h = root / "edge_model.h"
            live_csv = root / "live.csv"
            history_db = root / "history.db"

            # Tambahkan 2 baris invalid (harus dibuang saat cleaning)
            for i in range(2):
                row_bad = telemetry_to_log_row(_make_sample_payload(25.0, 50.0, 100, 0, 0, dht_valid=False, uptime=i + 1), "http")
                self.assertEqual(row_bad["data_quality"], "INVALID_SENSOR")
                append_log_row(raw_csv, row_bad)

            # Tambahkan 165 baris valid tersebar di 3 kelas (55 per kelas)
            uid = 100
            for i in range(55):
                p = _make_sample_payload(26.5 + (i % 5) * 0.4, 58.0 + (i % 6), 450 + i * 5, i % 2, 0, uptime=uid)
                append_log_row(raw_csv, telemetry_to_log_row(p, "http", label="NORMAL"))
                uid += 1
            for i in range(55):
                p = _make_sample_payload(31.5 + (i % 4) * 0.3, 81.0 + (i % 4), 1900 + i * 8, 1, i % 2, uptime=uid)
                append_log_row(raw_csv, telemetry_to_log_row(p, "http", label="WASPADA"))
                uid += 1
            for i in range(55):
                p = _make_sample_payload(35.0 + (i % 4) * 0.4, 85.0 + (i % 5), 2950 + i * 10, 1, 1, uptime=uid)
                append_log_row(raw_csv, telemetry_to_log_row(p, "http", label="KRITIS"))
                uid += 1

            counts = summarize_csv_counts(raw_csv)
            self.assertEqual(counts["total"], 167)
            self.assertEqual(counts["valid_ok"], 165)

            prep = prepare_dataset(raw_csv, clean_csv, summary_json, apply_rule_labels=False, strict_stage3=True)
            self.assertEqual(prep["clean_rows"], 165)
            self.assertEqual(prep["dropped_invalid_sensor"], 2)
            self.assertTrue(prep["ready_for_stage3_training"])

            res = train_and_evaluate(
                csv_path=clean_csv,
                model_path=model_path,
                metrics_path=metrics_path,
                cm_png_path=cm_png,
                fi_png_path=fi_png,
                edge_header_path=edge_h,
                allow_small=False,
            )
            self.assertTrue(res["meets_stage3_minimum"])
            self.assertGreaterEqual(res["best_metrics"]["accuracy"], 0.85)
            self.assertTrue(model_path.exists())
            self.assertTrue(cm_png.exists())
            self.assertTrue(edge_h.exists())
            edge_text = edge_h.read_text(encoding="utf-8")
            self.assertIn("#define EDGE_MODEL_READY 1", edge_text)
            self.assertIn("edgePredictClass", edge_text)

            bundle = load_trained_bundle(model_path)
            live_payload = _make_sample_payload(36.0, 87.0, 3200, 1, 1, uptime=9999)
            pred = predict_from_telemetry(bundle, live_payload)
            self.assertIsNotNone(pred)
            self.assertEqual(pred["prediction"], "KRITIS")

            save_prediction_record(live_payload, pred, "test_http", csv_path=live_csv, db_path=history_db)
            self.assertTrue(live_csv.exists())
            with closing(sqlite3.connect(history_db)) as conn:
                rows = conn.execute("SELECT prediction, alarm FROM telemetry_history").fetchall()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0], ("KRITIS", 1))

            ctx = build_grounded_context(live_payload, pred, None, is_simulation=False)
            self.assertEqual(ctx["ml_prediction"]["label"], "KRITIS")
            self.assertEqual(json.loads(metrics_path.read_text(encoding="utf-8"))["best_model"], res["best_model"])

    def test_strict_stage3_rejects_insufficient_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_csv = root / "small.csv"
            for i in range(10):
                p = _make_sample_payload(27.0, 60.0, 500, 0, 0, uptime=i + 1)
                append_log_row(raw_csv, telemetry_to_log_row(p, "http", label="NORMAL"))

            with self.assertRaises(ValueError):
                prepare_dataset(raw_csv, root / "clean.csv", root / "sum.json", strict_stage3=True)

    def test_apply_rule_labels_and_streamlit_simulation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_csv = root / "unlabeled.csv"
            for i in range(150):
                mod = i % 3
                if mod == 0:
                    p = _make_sample_payload(27.0 + (i % 4) * 0.2, 60.0, 500, 0, 0, uptime=i + 1)
                elif mod == 1:
                    p = _make_sample_payload(31.1 + (i % 3) * 0.2, 65.0, 1900, 1, 0, uptime=i + 1)
                else:
                    p = _make_sample_payload(35.5 + (i % 3) * 0.2, 86.0, 3100, 1, 1, uptime=i + 1)
                append_log_row(raw_csv, telemetry_to_log_row(p, "serial", label=""))

            prep = prepare_dataset(raw_csv, root / "clean.csv", root / "sum.json", apply_rule_labels=True, strict_stage3=True)
            self.assertEqual(prep["clean_rows"], 150)
            self.assertEqual(prep["num_classes"], 3)
            self.assertEqual(prep["rule_labeled_rows"], 150)

        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "poultry_ai" / "app.py")
        at = AppTest.from_file(app_path, default_timeout=25).run()
        self.assertFalse(at.exception)

        at.selectbox[0].select("Mode Simulasi (Demo)").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.metric), 6)
        self.assertGreaterEqual(len(at.success), 1)  # Banner NORMAL menggunakan st.success
        self.assertEqual(len(at.error), 0)

        at.selectbox[1].select("Waspada (Hangat / Lembap)").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.warning), 2)  # Banner simulasi + WASPADA

        at.selectbox[1].select("Kritis (Panas / Gas Tinggi)").run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.error), 1)  # Banner KRITIS menggunakan st.error

    def test_telegram_notifier_cooldown_and_formatting(self) -> None:
        notifier = TelegramNotifier(bot_token="dummy", chat_ids=["12345"], cooldown_sec=300)
        self.assertTrue(notifier.is_configured)
        self.assertFalse(notifier.should_notify("NORMAL", now_ts=1000.0))
        self.assertTrue(notifier.should_notify("WASPADA", now_ts=1000.0))

        # Simulasi sudah terkirim WASPADA pada t=1000
        notifier._last_sent_ts = 1000.0
        notifier._last_sent_label = "WASPADA"
        self.assertFalse(notifier.should_notify("WASPADA", now_ts=1050.0))
        # Eskalasi ke KRITIS harus langsung lolos meski masih dalam cooldown
        self.assertTrue(notifier.should_notify("KRITIS", now_ts=1050.0))
        # Setelah cooldown lewat, WASPADA boleh kirim lagi
        self.assertTrue(notifier.should_notify("WASPADA", now_ts=1305.0))

        msg = format_alert_message(
            _make_sample_payload(35.2, 84.0, 2900, 1, 1, uptime=500),
            {"prediction": "KRITIS", "confidence": 0.94},
            llm_note="Suhu tinggi, nyalakan kipas.",
        )
        self.assertIn("STATUS KRITIS", msg)
        self.assertIn("94.0%", msg)
        self.assertIn("Suhu tinggi", msg)


if __name__ == "__main__":
    unittest.main()
