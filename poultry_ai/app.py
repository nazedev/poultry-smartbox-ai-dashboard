"""Dashboard Streamlit Stage 3 untuk POULTRY SMARTBOX (Responsif & Partial Fragment Update)."""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Pastikan root project masuk sys.path saat dijalankan via `streamlit run poultry_ai/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from poultry_ai.config import (  # noqa: E402
    CLASSES,
    CLEAN_CSV_PATH,
    CONFUSION_MATRIX_PNG,
    DEFAULT_CAM_URL,
    DEFAULT_ESP32_URL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MQTT_BROKER,
    DEFAULT_MQTT_PORT,
    DEFAULT_MQTT_TOPIC_PREDICTION,
    DEFAULT_MQTT_TOPIC_TELEMETRY,
    DEFAULT_SERIAL_BAUD,
    FEATURE_IMPORTANCE_PNG,
    METRICS_PATH,
    MIN_DATASET_ROWS,
    MODEL_PATH,
    RAW_CSV_PATH,
)
from poultry_ai.data_logger import append_log_row, summarize_csv_counts, telemetry_to_log_row  # noqa: E402
from poultry_ai.features import extract_feature_row, suggest_reference_label  # noqa: E402
from poultry_ai.live_inference import load_trained_bundle, predict_from_telemetry  # noqa: E402
from poultry_ai.llm_assistant import ask_gemini, ask_ollama, build_grounded_context  # noqa: E402
from poultry_ai.prepare_dataset import prepare_dataset  # noqa: E402
from poultry_ai.telegram_bot import TelegramNotifier  # noqa: E402
from poultry_ai.train_model import train_and_evaluate  # noqa: E402
from poultry_ai.transport import (  # noqa: E402
    MqttTransport,
    SerialTransport,
    fetch_camera_snapshot,
    fetch_camera_status,
    fetch_telemetry_http,
    list_serial_ports,
    push_prediction_http,
    trigger_camera_flash,
)


st.set_page_config(
    page_title="POULTRY SMARTBOX · Dashboard",
    page_icon="🐔",
    layout="wide",
    initial_sidebar_state="auto",
)


CUSTOM_CSS = """
<style>
  .block-container {
    padding-top: 1.25rem;
    padding-bottom: 2rem;
    max-width: 1240px;
  }
  [data-testid="stMetric"] {
    background: rgba(20, 90, 54, 0.05);
    border: 1px solid rgba(20, 90, 54, 0.14);
    border-radius: 12px;
    padding: 0.75rem 0.9rem;
  }
  [data-testid="stMetricLabel"] {
    font-size: 0.85rem;
    font-weight: 600;
  }
  [data-testid="stMetricValue"] {
    font-size: 1.45rem;
  }
  .stTabs [data-baseweb="tab-list"] {
    gap: 0.35rem;
    flex-wrap: wrap;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 0.45rem 0.85rem;
  }
  .cam-stream-img {
    width: 100%;
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.35);
    display: block;
    background: #0f172a;
  }
  @media (max-width: 768px) {
    .block-container {
      padding-top: 0.8rem;
      padding-left: 0.75rem;
      padding-right: 0.75rem;
    }
    h1 {
      font-size: 1.45rem !important;
    }
    h2, h3 {
      font-size: 1.12rem !important;
    }
    [data-testid="stMetric"] {
      padding: 0.6rem 0.7rem;
    }
    [data-testid="stMetricValue"] {
      font-size: 1.2rem;
    }
  }
</style>
"""


def _init_state() -> None:
    defaults: dict[str, Any] = {
        "history": [],
        "latest_payload": None,
        "latest_pred": None,
        "last_sample_ts": None,
        "last_error": None,
        "last_uptime_logged": None,
        "cam_status": None,
        "cam_bytes": None,
        "cam_error": None,
        "chat_messages": [],
        "push_status": None,
        "last_sim_key": None,
        "tg_notifier": TelegramNotifier(),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _summarize_clean_csv(csv_path: Path) -> dict[str, Any]:
    """Menghitung jumlah baris valid dan distribusi kelas pada poultry_dataset_clean.csv."""
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return {"total": 0, "valid_ok": 0, "labels": {}}
    try:
        df = pd.read_csv(csv_path)
    except Exception:
        return {"total": 0, "valid_ok": 0, "labels": {}}
    if df.empty:
        return {"total": 0, "valid_ok": 0, "labels": {}}
    total = int(len(df))
    labels: dict[str, int] = {}
    if "label" in df.columns:
        vc = df["label"].dropna().astype(str).str.strip().str.upper().value_counts()
        labels = {str(k): int(v) for k, v in vc.items()}
    return {"total": total, "valid_ok": total, "labels": labels}


def _build_simulation_payload(scenario: str) -> dict[str, Any]:
    now_iso = datetime.now().isoformat(timespec="seconds")
    presets = {
        "Normal (Nyaman)": (27.4, 61.0, 520, 0, "Terang", 0, 0.15, "NORMAL"),
        "Waspada (Hangat / Lembap)": (31.2, 65.0, 1950, 1, "Gelap", 0, 14.5, "WASPADA"),
        "Kritis (Panas / Gas Tinggi)": (35.6, 86.0, 3150, 1, "Gelap", 1, 58.2, "KRITIS"),
    }
    temp_c, rh, mq, light_raw, light_cat, ir_lvl, nh3_ppm, nh3_stat = presets[scenario]
    return {
        "schema_version": 2,
        "device": "simulation-mode",
        "uptime_ms": int(time.time() * 1000) % 10_000_000,
        "rtc_status": "simulation",
        "timestamp": now_iso,
        "dht_valid": True,
        "temp_c": temp_c,
        "humidity_pct": rh,
        "light_mode": "digital_do",
        "light_raw": light_raw,
        "light_category": light_cat,
        "light_calibrated": False,
        "mq_raw": mq,
        "mq_filtered": float(mq),
        "mq_adc_pct": int(mq * 100 / 4095),
        "mq_warmup_ok": True,
        "gas_status": "simulation",
        "nh3_ppm_estimate": nh3_ppm,
        "nh3_display": f"{nh3_ppm:.2f} ppm",
        "nh3_status": nh3_stat,
        "ir_level": ir_lvl,
        "ir_transitions": 2,
        "door_status": "Terbuka" if ir_lvl == 1 else "Tertutup",
        "ack": False,
        "ack_remaining_s": 0,
        "prediction": None,
        "confidence": None,
        "prediction_source": "simulation",
        "prediction_stale": False,
        "alarm": nh3_ppm >= 10.0,
        "ap_ip": "SIMULATION",
        "sta_connected": False,
        "sta_ip": "",
    }


@st.cache_resource
def _cached_model_bundle(mtime: float) -> dict[str, Any] | None:
    del mtime
    if not MODEL_PATH.exists():
        return None
    return load_trained_bundle(MODEL_PATH)


def _get_model_bundle() -> dict[str, Any] | None:
    if not MODEL_PATH.exists():
        return None
    return _cached_model_bundle(MODEL_PATH.stat().st_mtime)


def _poll_once(
    mode: str,
    esp_url: str,
    serial_port: str,
    mqtt_broker: str,
    mqtt_port: int,
    mqtt_topic_tel: str,
    mqtt_topic_pred: str,
    sim_scenario: str,
    auto_push_pred: bool,
    auto_record_csv: bool,
    record_label: str,
    record_notes: str,
) -> None:
    payload: dict[str, Any] | None = None
    serial_conn: SerialTransport | None = None
    mqtt_conn: MqttTransport | None = None
    try:
        if mode == "HTTP (ESP32 Wi-Fi)":
            payload = fetch_telemetry_http(esp_url, timeout=3.0)
        elif mode == "USB Serial":
            if not serial_port:
                raise RuntimeError("Port Serial belum dipilih.")
            serial_conn = SerialTransport(serial_port, baudrate=DEFAULT_SERIAL_BAUD, timeout=2.0)
            payload = serial_conn.read_telemetry(max_lines=15)
            if payload is None:
                raise RuntimeError("Tidak ada baris JSON telemetri valid dari Serial.")
        elif mode == "MQTT (Broker)":
            mqtt_conn = MqttTransport(mqtt_broker, mqtt_port, mqtt_topic_tel, mqtt_topic_pred)
            payload = mqtt_conn.read_telemetry(timeout=3.0)
            if payload is None:
                raise RuntimeError("Timeout menunggu pesan MQTT.")
        else:
            payload = _build_simulation_payload(sim_scenario)

        bundle = _get_model_bundle()
        pred_result: dict[str, Any] | None = None
        if bundle is not None:
            pred_result = predict_from_telemetry(bundle, payload)
        elif mode == "Mode Simulasi (Demo)":
            feat = extract_feature_row(payload)
            if feat:
                lbl, _ = suggest_reference_label(
                    feat["temp_c"], feat["humidity_pct"], feat["mq_filtered"], feat["light_raw"], feat["ir_level"]
                )
                pred_result = {"prediction": lbl, "confidence": None, "features": feat, "note": "fallback_rubric_no_model"}

        if auto_push_pred and pred_result and mode != "Mode Simulasi (Demo)":
            lbl = pred_result["prediction"]
            conf = pred_result.get("confidence")
            try:
                if mode == "HTTP (ESP32 Wi-Fi)":
                    push_prediction_http(esp_url, lbl, conf, source="streamlit_ml")
                    st.session_state.push_status = f"Terkirim: {lbl}"
                elif mode == "USB Serial" and serial_conn is not None:
                    serial_conn.send_prediction(lbl, conf)
                    st.session_state.push_status = f"Terkirim Serial: {lbl}"
                elif mode == "MQTT (Broker)" and mqtt_conn is not None:
                    mqtt_conn.send_prediction(lbl, conf)
                    st.session_state.push_status = f"Terkirim MQTT: {lbl}"
            except Exception as push_exc:
                st.session_state.push_status = f"Gagal push: {push_exc}"

        if auto_record_csv and mode != "Mode Simulasi (Demo)":
            uptime = payload.get("uptime_ms")
            if uptime is None or uptime != st.session_state.last_uptime_logged:
                row = telemetry_to_log_row(payload, mode, label=record_label, notes=record_notes)
                append_log_row(RAW_CSV_PATH, row)
                st.session_state.last_uptime_logged = uptime

        st.session_state.latest_payload = payload
        st.session_state.latest_pred = pred_result
        st.session_state.last_sample_ts = time.time()
        st.session_state.last_error = None

        feat_hist = extract_feature_row(payload)
        mq_raw_val = payload.get("mq_raw")
        mq_filt_val = payload.get("mq_filtered", mq_raw_val)
        hist_entry = {
            "recorded_at": datetime.now().strftime("%H:%M:%S"),
            "temp_c": payload.get("temp_c"),
            "humidity_pct": payload.get("humidity_pct"),
            "mq_raw": mq_raw_val,
            "mq_filtered": mq_filt_val,
            "nh3_ppm": payload.get("nh3_ppm_estimate"),
            "light_raw": payload.get("light_raw"),
            "ir_level": payload.get("ir_level"),
            "thi": feat_hist["thi"] if feat_hist else None,
            "prediction": pred_result["prediction"] if pred_result else payload.get("prediction"),
        }
        st.session_state.history.append(hist_entry)
        if len(st.session_state.history) > 200:
            st.session_state.history = st.session_state.history[-200:]
    except Exception as exc:
        st.session_state.last_error = str(exc)
    finally:
        if serial_conn is not None:
            serial_conn.close()
        if mqtt_conn is not None:
            mqtt_conn.close()


def _poll_camera(cam_url: str) -> None:
    try:
        st.session_state.cam_status = fetch_camera_status(cam_url, timeout=2.0)
        st.session_state.cam_bytes = fetch_camera_snapshot(cam_url, timeout=3.5)
        st.session_state.cam_error = None
    except Exception as exc:
        st.session_state.cam_error = str(exc)


def _render_prediction_banner(payload: dict[str, Any] | None, pred_res: dict[str, Any] | None, bundle_loaded: bool) -> None:
    if payload is None:
        st.info("Belum ada sampel diterima. Klik **Ambil Sampel** atau aktifkan **Auto Polling** di sidebar.")
        return

    label = pred_res["prediction"] if pred_res else payload.get("prediction")
    conf = pred_res.get("confidence") if pred_res else payload.get("confidence")
    conf_text = f"{conf * 100:.1f}%" if conf is not None else "-"
    alarm_on = bool(payload.get("alarm")) or (label == "KRITIS")

    if not bundle_loaded and payload.get("device") != "simulation-mode" and not payload.get("prediction"):
        st.warning("Model ML belum dilatih (`models/poultry_model.joblib` belum ditemukan). Latih di Tab *Dataset*.")
        return

    if label == "KRITIS":
        st.error(f"**STATUS AI: KRITIS** · Keyakinan `{conf_text}` · Alarm `{'AKTIF' if alarm_on else 'OFF'}`")
    elif label == "WASPADA":
        st.warning(f"**STATUS AI: WASPADA** · Keyakinan `{conf_text}` · Pantau Kondisi Kandang")
    elif label == "NORMAL":
        st.success(f"**STATUS AI: NORMAL** · Keyakinan `{conf_text}` · Kondisi Stabil")
    else:
        st.info("**STATUS AI: MENUNGGU** · Menunggu pembacaan sensor valid")


def _render_sensor_cards(payload: dict[str, Any]) -> None:
    """Grid responsif 2x3 agar tetap rapi di HP maupun desktop."""
    nh3_ppm = payload.get("nh3_ppm_estimate")
    nh3_stat = payload.get("nh3_status") or "-"
    mq_val = payload.get("mq_filtered", payload.get("mq_raw", "-"))

    row1 = st.columns(3)
    row1[0].metric(
        "Suhu (DHT11)",
        f"{payload.get('temp_c', '-')} °C",
        delta="Valid" if payload.get("dht_valid") else "Invalid",
    )
    row1[1].metric("Kelembapan", f"{payload.get('humidity_pct', '-')} %")
    if isinstance(nh3_ppm, (int, float)):
        row1[2].metric("NH₃ / MQ-135", f"{nh3_ppm:.2f} ppm", delta=f"{nh3_stat} · ADC {mq_val}")
    else:
        row1[2].metric("MQ-135 (ADC)", f"{mq_val}", delta=str(nh3_stat))

    ack_on = bool(payload.get("ack"))
    rem_s = payload.get("ack_remaining_s")
    if ack_on and isinstance(rem_s, (int, float)) and rem_s > 0:
        ack_delta = f"Reset {int(rem_s // 3600)}j {int((rem_s % 3600 + 59) // 60)}m"
    else:
        ack_delta = str(payload.get("rtc_status", "-"))

    row2 = st.columns(3)
    row2[0].metric("Cahaya", f"{payload.get('light_category', '-')}", delta=f"DO={payload.get('light_raw', '-')}")
    row2[1].metric("Pintu IR", f"{payload.get('door_status', '-')}", delta=f"Level {payload.get('ir_level', '-')}")
    row2[2].metric("Cek Alat (ACK)", "SUDAH" if ack_on else "BELUM", delta=ack_delta)

    st.caption(f"Waktu RTC: `{payload.get('timestamp') or '-'}` · Alarm Buzzer: `{'AKTIF' if payload.get('alarm') else 'OFF'}`")


def _render_charts(hist_df: pd.DataFrame) -> None:
    if hist_df.empty:
        st.info("Grafik historis akan tampil setelah minimal 1 sampel masuk.")
        return

    fig_th = go.Figure()
    fig_th.add_trace(go.Scatter(x=hist_df["recorded_at"], y=hist_df["temp_c"], mode="lines+markers", name="Suhu (°C)"))
    fig_th.add_trace(
        go.Scatter(x=hist_df["recorded_at"], y=hist_df["humidity_pct"], mode="lines+markers", name="Kelembapan (%)", yaxis="y2")
    )
    fig_th.update_layout(
        template="plotly_white",
        height=270,
        margin=dict(l=8, r=8, t=28, b=8),
        yaxis=dict(title="°C"),
        yaxis2=dict(title="%", overlaying="y", side="right"),
        legend=dict(orientation="h", y=1.16),
    )
    st.plotly_chart(fig_th, width="stretch", config={"displayModeBar": False})

    fig_mq = px.line(
        hist_df,
        x="recorded_at",
        y=["mq_raw", "mq_filtered"],
        markers=True,
        title="MQ-135 (ADC 0–4095)",
        height=230,
        template="plotly_white",
    )
    fig_mq.update_layout(margin=dict(l=8, r=8, t=34, b=8), legend=dict(orientation="h", y=1.18), yaxis_title="ADC", xaxis_title="")
    st.plotly_chart(fig_mq, width="stretch", config={"displayModeBar": False})


def _stream_url_from_base(cam_url: str) -> str:
    base = cam_url.strip().rstrip("/")
    if ":" in base.split("//")[-1]:
        base = base.rsplit(":", 1)[0]
    return f"{base}:81/stream"


def main() -> None:
    _init_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.title("🐔 POULTRY SMARTBOX")
    st.caption("Monitoring Kandang Real-Time · Edge AI / RandomForest · ESP32-CAM · AI Assistant")

    with st.sidebar:
        st.header("⚙️ Koneksi & Kontrol")
        mode = (
            st.selectbox(
                "Sumber Data IoT",
                ["HTTP (ESP32 Wi-Fi)", "USB Serial", "MQTT (Broker)", "Mode Simulasi (Demo)"],
            )
            or "HTTP (ESP32 Wi-Fi)"
        )

        esp_url = DEFAULT_ESP32_URL
        serial_port = ""
        mqtt_broker = DEFAULT_MQTT_BROKER
        mqtt_port = DEFAULT_MQTT_PORT
        mqtt_topic_tel = DEFAULT_MQTT_TOPIC_TELEMETRY
        mqtt_topic_pred = DEFAULT_MQTT_TOPIC_PREDICTION
        sim_scenario = "Normal (Nyaman)"

        if mode == "HTTP (ESP32 Wi-Fi)":
            esp_url = st.text_input("URL ESP32 Utama", value=DEFAULT_ESP32_URL) or DEFAULT_ESP32_URL
        elif mode == "USB Serial":
            ports = list_serial_ports()
            serial_port = (
                (st.selectbox("Port Serial", ports) or "")
                if ports
                else (st.text_input("Port Serial (mis. COM7)", "") or "")
            )
        elif mode == "MQTT (Broker)":
            mqtt_broker = st.text_input("MQTT Broker", value=DEFAULT_MQTT_BROKER) or DEFAULT_MQTT_BROKER
            mqtt_port_val = st.number_input("Port MQTT", value=DEFAULT_MQTT_PORT, step=1)
            mqtt_port = int(mqtt_port_val) if mqtt_port_val is not None else DEFAULT_MQTT_PORT
            mqtt_topic_tel = st.text_input("Topik Telemetry", value=DEFAULT_MQTT_TOPIC_TELEMETRY) or DEFAULT_MQTT_TOPIC_TELEMETRY
            mqtt_topic_pred = st.text_input("Topik Prediksi", value=DEFAULT_MQTT_TOPIC_PREDICTION) or DEFAULT_MQTT_TOPIC_PREDICTION
        else:
            sim_scenario = (
                st.selectbox(
                    "Skenario Simulasi",
                    ["Normal (Nyaman)", "Waspada (Hangat / Lembap)", "Kritis (Panas / Gas Tinggi)"],
                )
                or "Normal (Nyaman)"
            )

        st.divider()
        cam_url = st.text_input("URL ESP32-CAM", value=DEFAULT_CAM_URL) or DEFAULT_CAM_URL
        auto_poll = st.toggle("Auto Polling Real-Time (tanpa refresh halaman)", value=False)
        poll_interval = int(st.slider("Interval Polling (detik)", 2, 15, 3))
        auto_push_pred = st.checkbox("Kirim prediksi ke ESP32", value=False)
        enable_tg_alert = st.checkbox(
            "Alert Telegram (WASPADA/KRITIS)",
            value=bool(st.session_state.tg_notifier.is_configured),
            disabled=not st.session_state.tg_notifier.is_configured,
            help="Set TELEGRAM_BOT_TOKEN & TELEGRAM_CHAT_ID di .env.",
        )

        col_btn1, col_btn2 = st.columns(2)
        manual_fetch = col_btn1.button("Ambil Sampel", width="stretch")
        if col_btn2.button("Reset Grafik", width="stretch"):
            st.session_state.history = []

        with st.expander("📝 Rekam Dataset Tambahan"):
            if mode == "Mode Simulasi (Demo)":
                st.caption("Perekaman dinonaktifkan pada Mode Simulasi.")
                auto_record_csv = False
                record_label = ""
                record_notes = ""
            else:
                auto_record_csv = st.checkbox("Rekam otomatis ke raw_sensor_log.csv", value=False)
                record_label = st.selectbox("Label Sesi", ["UNLABELED", *CLASSES]) or "UNLABELED"
                record_notes = st.text_input("Catatan Sesi", placeholder="mis. kandang malam") or ""

        with st.expander("🤖 Konfigurasi LLM (Opsional)"):
            llm_provider = st.radio("Provider LLM", ["Google Gemini API", "Ollama (Lokal)"]) or "Google Gemini API"
            gemini_key = ""
            gemini_model = DEFAULT_GEMINI_MODEL
            ollama_url = "http://localhost:11434"
            ollama_model = "llama3.2"
            if llm_provider == "Google Gemini API":
                env_gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
                if env_gemini_key:
                    st.caption("✅ Gemini API key aktif dari `.env`.")
                gemini_key = (
                    st.text_input("Gemini API Key (override .env)", type="password")
                    or env_gemini_key
                )
                gemini_model = st.text_input("Model Gemini", value=DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL
            else:
                ollama_url = st.text_input("URL Ollama", value="http://localhost:11434") or "http://localhost:11434"
                ollama_model = st.text_input("Model Ollama", value="llama3.2") or "llama3.2"

    is_simulation = mode == "Mode Simulasi (Demo)"
    sim_trigger = is_simulation and st.session_state.last_sim_key != (mode, sim_scenario)
    if sim_trigger:
        st.session_state.last_sim_key = (mode, sim_scenario)

    if manual_fetch or sim_trigger:
        _poll_once(
            mode=mode,
            esp_url=esp_url,
            serial_port=serial_port,
            mqtt_broker=mqtt_broker,
            mqtt_port=mqtt_port,
            mqtt_topic_tel=mqtt_topic_tel,
            mqtt_topic_pred=mqtt_topic_pred,
            sim_scenario=sim_scenario,
            auto_push_pred=auto_push_pred,
            auto_record_csv=auto_record_csv,
            record_label=record_label,
            record_notes=record_notes,
        )

    if is_simulation:
        st.warning("⚠️ **MODE SIMULASI AKTIF** — Data di bawah adalah data simulasi, bukan bacaan sensor fisik.")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["📡 Live Monitoring", "🗂️ Dataset (150+)", "📊 Evaluasi ML", "💬 AI Assistant"]
    )

    with tab1:
        def _render_live_block() -> None:
            if auto_poll:
                _poll_once(
                    mode=mode,
                    esp_url=esp_url,
                    serial_port=serial_port,
                    mqtt_broker=mqtt_broker,
                    mqtt_port=mqtt_port,
                    mqtt_topic_tel=mqtt_topic_tel,
                    mqtt_topic_pred=mqtt_topic_pred,
                    sim_scenario=sim_scenario,
                    auto_push_pred=auto_push_pred,
                    auto_record_csv=auto_record_csv,
                    record_label=record_label,
                    record_notes=record_notes,
                )
                if enable_tg_alert and not is_simulation and st.session_state.latest_payload and st.session_state.latest_pred:
                    try:
                        st.session_state.tg_notifier.notify_if_needed(
                            st.session_state.latest_payload,
                            st.session_state.latest_pred,
                            cam_url=cam_url,
                        )
                    except Exception:
                        pass

            last_ts = st.session_state.last_sample_ts
            age_sec = (time.time() - last_ts) if last_ts else None
            if st.session_state.last_error:
                st.error(f"Koneksi bermasalah: {st.session_state.last_error}")
            elif age_sec is not None:
                fresh_tag = "STALE (>15 dtk)" if age_sec > 15 else "REAL-TIME"
                st.caption(f"Status: **{fresh_tag}** · Umur sampel: **{age_sec:.1f} dtk** · Mode: `{mode}`")

            p_now = st.session_state.latest_payload
            pr_now = st.session_state.latest_pred
            b_now = _get_model_bundle()
            h_df = pd.DataFrame(st.session_state.history)

            _render_prediction_banner(p_now, pr_now, b_now is not None)
            if p_now:
                _render_sensor_cards(p_now)

            st.subheader("📈 Grafik Historis Sensor")
            _render_charts(h_df)

            if not h_df.empty:
                with st.expander("Lihat Tabel Riwayat Sesi (25 Terbaru)"):
                    st.dataframe(h_df.tail(25).iloc[::-1], width="stretch")

        # Partial refresh ONLY on live telemetry block — sidebar, camera stream, & tabs lain TIDAK ikut refresh!
        if hasattr(st, "fragment"):
            live_frag = st.fragment(run_every=poll_interval if auto_poll else None)(_render_live_block)
            live_frag()
        else:
            _render_live_block()

        st.divider()
        st.subheader("📷 Kamera ESP32-CAM")
        cam_mode = st.radio(
            "Mode Tampilan Kamera",
            ["Live Stream Langsung", "Snapshot (Foto)"],
            horizontal=True,
            label_visibility="collapsed",
        )
        cbtn1, cbtn2, cbtn3 = st.columns(3)
        if cbtn1.button("📸 Ambil Foto", width="stretch"):
            _poll_camera(cam_url)
        if cbtn2.button("💡 Lampu (3 dtk)", width="stretch"):
            try:
                trigger_camera_flash(cam_url, on=True)
                st.toast("Lampu flash dinyalakan (3 detik).")
            except Exception as flash_exc:
                st.session_state.cam_error = str(flash_exc)
        if cbtn3.button("🔌 Matikan Lampu", width="stretch"):
            try:
                trigger_camera_flash(cam_url, on=False)
                st.toast("Lampu flash dimatikan.")
            except Exception as flash_exc:
                st.session_state.cam_error = str(flash_exc)

        stream_url = _stream_url_from_base(cam_url)
        if cam_mode == "Live Stream Langsung" and not is_simulation:
            st.markdown(
                f'<img class="cam-stream-img" src="{stream_url}" alt="Live Stream ESP32-CAM" />',
                unsafe_allow_html=True,
            )
            st.caption(f"Stream: `{stream_url}`")
        else:
            if st.session_state.cam_error:
                st.warning(f"Kamera belum terjangkau: {st.session_state.cam_error}")
            elif st.session_state.cam_bytes:
                st.image(st.session_state.cam_bytes, caption="Snapshot OV2640", width="stretch")
            else:
                st.info("Klik **Ambil Foto** untuk mengambil gambar terbaru dari ESP32-CAM.")

        if st.session_state.cam_status:
            with st.expander("Detail Status JSON Kamera"):
                st.json(st.session_state.cam_status)

    with tab2:
        st.subheader("🗂️ Status Dataset Nyata (Stage 3)")
        clean_stats = _summarize_clean_csv(CLEAN_CSV_PATH)
        raw_stats = summarize_csv_counts(RAW_CSV_PATH)

        active_valid = max(clean_stats["valid_ok"], raw_stats["valid_ok"])
        active_labels = clean_stats["labels"] if clean_stats["total"] > 0 else raw_stats["labels"]
        num_classes_filled = len([k for k in active_labels if k in CLASSES])

        m1, m2, m3 = st.columns(3)
        m1.metric("Dataset Bersih Aktif", f"{clean_stats['total']} / {MIN_DATASET_ROWS}")
        m2.metric("Jumlah Kelas Terisi", f"{num_classes_filled} / 3")
        m3.metric("Log Tambahan (raw_sensor_log)", raw_stats["total"])

        progress = min(active_valid / float(MIN_DATASET_ROWS), 1.0)
        status_txt = "Syarat minimal terpenuhi" if active_valid >= MIN_DATASET_ROWS else "Masih kurang"
        st.progress(progress, text=f"Progres syarat minimal {MIN_DATASET_ROWS} baris: {active_valid}/{MIN_DATASET_ROWS} ({status_txt})")

        if active_labels:
            dist_df = pd.DataFrame(
                [{"Kelas": k, "Jumlah Baris": v} for k, v in active_labels.items()]
            )
            st.dataframe(dist_df, width="stretch", hide_index=True)
        else:
            st.info("Belum ada data tersimpan di `data/poultry_dataset_clean.csv` maupun `data/raw_sensor_log.csv`.")

        payload_now = st.session_state.latest_payload
        if payload_now and not is_simulation:
            if st.button("💾 Simpan Bacaan Saat Ini ke raw_sensor_log.csv", width="stretch"):
                row = telemetry_to_log_row(payload_now, mode, label=record_label, notes=record_notes)
                append_log_row(RAW_CSV_PATH, row)
                st.success(f"Baris disimpan (label `{row['label']}`, kualitas `{row['data_quality']}`).")

        st.divider()
        st.write("**Pipeline Training & Validasi:**")
        apply_rule_ui = st.checkbox("Isi baris UNLABELED dengan rubrik referensi", value=True)
        act1, act2 = st.columns(2)
        if act1.button("1. Gabung & Validasi Log Baru ke Dataset", width="stretch"):
            try:
                res_prep = prepare_dataset(
                    input_csv=RAW_CSV_PATH,
                    output_csv=CLEAN_CSV_PATH,
                    apply_rule_labels=apply_rule_ui,
                    strict_stage3=True,
                    merge_existing=True,
                )
                st.success(f"Siap training: {res_prep['clean_rows']} baris, kelas={res_prep['class_distribution']}")
            except Exception as prep_exc:
                st.error(f"Validasi gagal: {prep_exc}")
        if act2.button("2. Latih Ulang Model Scikit-learn", width="stretch"):
            try:
                res_train = train_and_evaluate(csv_path=CLEAN_CSV_PATH)
                st.cache_resource.clear()
                st.success(
                    f"Model terbaik: {res_train['best_model']} | "
                    f"Accuracy={res_train['best_metrics']['accuracy']*100:.2f}%, "
                    f"F1={res_train['best_metrics']['f1_macro']*100:.2f}%"
                )
            except Exception as train_exc:
                st.error(f"Training gagal: {train_exc}")

        if CLEAN_CSV_PATH.exists():
            with st.expander("Pratinjau Dataset Bersih (poultry_dataset_clean.csv)"):
                st.dataframe(pd.read_csv(CLEAN_CSV_PATH).tail(30), width="stretch")

    with tab3:
        st.subheader("📊 Evaluasi Model ML (Scikit-learn)")
        if not METRICS_PATH.exists():
            st.info("Belum ada hasil evaluasi (`models/metrics.json`). Jalankan training terlebih dahulu.")
        else:
            metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
            bm = metrics["best_metrics"]
            st.success(
                f"Model Terpilih: **{metrics['best_model']}** · "
                f"Dataset: **{metrics['total_rows']} baris** (Train {metrics['train_rows']} / Test {metrics['test_rows']})"
            )

            row_k1 = st.columns(2)
            row_k1[0].metric("Accuracy", f"{bm['accuracy'] * 100:.2f}%")
            row_k1[1].metric("Precision (Macro)", f"{bm['precision_macro'] * 100:.2f}%")
            row_k2 = st.columns(2)
            row_k2[0].metric("Recall (Macro)", f"{bm['recall_macro'] * 100:.2f}%")
            row_k2[1].metric("F1-Score (Macro)", f"{bm['f1_macro'] * 100:.2f}%")

            if bm["accuracy"] >= 0.999:
                st.info(
                    "**Mengapa metrik uji bernilai 100%?** "
                    "Pada 169 baris dataset saat ini, tiga kelas (`NORMAL`, `WASPADA`, `KRITIS`) direkam dari 3 kondisi "
                    "yang rentang suhu/kelembapannya terpisah tegas tanpa tumpang tindih pada 34 baris uji. "
                    "Nilai 100% mencerminkan evaluasi pada split uji tersebut; tambahkan sampel di kondisi transisi/malam "
                    "bila ingin menguji batas klasifikasi lebih ketat."
                )

            col_img1, col_img2 = st.columns(2)
            if CONFUSION_MATRIX_PNG.exists():
                col_img1.image(str(CONFUSION_MATRIX_PNG), caption="Confusion Matrix", width="stretch")
            if FEATURE_IMPORTANCE_PNG.exists():
                col_img2.image(str(FEATURE_IMPORTANCE_PNG), caption="Feature Importance", width="stretch")

            comp_rows = [
                {
                    "Model": name,
                    "Accuracy": f"{m['accuracy'] * 100:.2f}%",
                    "Precision": f"{m['precision_macro'] * 100:.2f}%",
                    "Recall": f"{m['recall_macro'] * 100:.2f}%",
                    "F1-Score": f"{m['f1_macro'] * 100:.2f}%",
                }
                for name, m in metrics.get("all_models", {}).items()
            ]
            if comp_rows:
                st.write("**Perbandingan Kandidat Model:**")
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    with tab4:
        st.subheader("💬 AI Assistant (LLM Grounded)")
        st.caption("Menjawab berdasarkan data sensor & prediksi aktual tanpa memengaruhi sistem inti.")

        payload_chat = st.session_state.latest_payload
        pred_chat = st.session_state.latest_pred
        hist_chat_df = pd.DataFrame(st.session_state.history)
        ctx = build_grounded_context(
            payload_chat, pred_chat, hist_chat_df if not hist_chat_df.empty else None, is_simulation=is_simulation
        )
        with st.expander("Lihat Konteks JSON yang Dikirim ke LLM"):
            st.json(ctx)

        q1, q2, q3 = st.columns(3)
        quick_q = None
        if q1.button("Status kandang sekarang", width="stretch"):
            quick_q = "Jelaskan kondisi kandang ayam saat ini berdasarkan pembacaan sensor dan hasil prediksi model ML."
        if q2.button("Ringkas tren sensor", width="stretch"):
            quick_q = "Berikan ringkasan tren suhu, kelembapan, dan gas MQ-135 dari histori sampel terakhir."
        if q3.button("Saran untuk peternak", width="stretch"):
            quick_q = "Apa rekomendasi tindakan praktis untuk peternak berdasarkan status sistem sekarang?"

        for msg in st.session_state.chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        raw_chat = st.chat_input("Tanyakan kondisi kandang...")
        user_prompt: str | None = (
            (raw_chat.text if hasattr(raw_chat, "text") else str(raw_chat)) if raw_chat else quick_q
        )
        if user_prompt:
            st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
            with st.chat_message("user"):
                st.markdown(user_prompt)

            with st.chat_message("assistant"):
                try:
                    if llm_provider == "Google Gemini API":
                        answer = ask_gemini(user_prompt, ctx, api_key=gemini_key, model_name=gemini_model)
                    else:
                        answer = ask_ollama(user_prompt, ctx, base_url=ollama_url, model_name=ollama_model)
                except Exception as exc:
                    answer = f"Layanan LLM tidak tersedia saat ini: `{exc}`. Sistem monitoring & prediksi inti tetap berjalan."
                st.markdown(answer)
                st.session_state.chat_messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
