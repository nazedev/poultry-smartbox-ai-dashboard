"""Bot Telegram & Notifikasi Peringatan Dini POULTRY SMARTBOX (Alert, Foto Kamera, Laporan, & Q&A LLM)."""

from __future__ import annotations

import argparse
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from poultry_ai.config import (
    DEFAULT_CAM_URL,
    DEFAULT_ESP32_URL,
    DEFAULT_GEMINI_MODEL,
    HISTORY_DB_PATH,
    TELEGRAM_COOLDOWN_SEC,
)
from poultry_ai.llm_assistant import ask_gemini, ask_ollama, build_grounded_context
from poultry_ai.transport import fetch_camera_snapshot, fetch_telemetry_http, trigger_camera_flash


def _parse_chat_ids(raw: str) -> list[str]:
    return [cid.strip() for cid in raw.split(",") if cid.strip()]


def load_recent_history_df(db_path: Path = HISTORY_DB_PATH, limit: int = 50) -> pd.DataFrame:
    if not db_path.exists():
        return pd.DataFrame()
    with closing(sqlite3.connect(db_path)) as conn:
        try:
            df = pd.read_sql_query(
                "SELECT * FROM telemetry_history ORDER BY id DESC LIMIT ?",
                conn,
                params=(limit,),
            )
            return df.iloc[::-1].reset_index(drop=True)
        except Exception:
            return pd.DataFrame()


def format_alert_message(
    payload: dict[str, Any],
    pred_result: dict[str, Any],
    llm_note: str | None = None,
) -> str:
    label = pred_result.get("prediction", "UNKNOWN")
    conf = pred_result.get("confidence")
    conf_str = f"{conf * 100:.1f}%" if conf is not None else "N/A"
    icon = "🚨" if label == "KRITIS" else "⚠️" if label == "WASPADA" else "✅"
    lines = [
        f"{icon} *POULTRY SMARTBOX — STATUS {label}* (Conf: {conf_str})",
        f"• Waktu: `{payload.get('timestamp') or datetime.now().isoformat(timespec='seconds')}`",
        f"• Suhu: `{payload.get('temp_c', '-')} °C` | Kelembapan: `{payload.get('humidity_pct', '-')} %`",
        f"• MQ-135 (ADC): `{payload.get('mq_filtered', payload.get('mq_raw', '-'))}` (`{payload.get('gas_status', 'raw')}`)",
        f"• Cahaya: `{payload.get('light_category', '-')}` | Pintu: `{payload.get('door_status', '-')}` | ACK: `{'YA' if payload.get('ack') else 'TIDAK'}`",
    ]
    if llm_note:
        lines.append(f"\n*Analisis AI:*\n{llm_note.strip()}")
    return "\n".join(lines)


class TelegramNotifier:
    """Pengirim notifikasi push Telegram sinkron dengan cooldown anti-spam."""

    def __init__(
        self,
        bot_token: str | None = None,
        chat_ids: list[str] | None = None,
        cooldown_sec: int = TELEGRAM_COOLDOWN_SEC,
    ) -> None:
        self.bot_token = (bot_token if bot_token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")).strip()
        if chat_ids is not None:
            self.chat_ids = [c.strip() for c in chat_ids if c.strip()]
        else:
            self.chat_ids = _parse_chat_ids(os.environ.get("TELEGRAM_CHAT_ID", ""))
        self.cooldown_sec = max(0, int(cooldown_sec))
        self._last_sent_ts: float = 0.0
        self._last_sent_label: str | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.bot_token and self.chat_ids)

    def should_notify(self, label: str, now_ts: float | None = None) -> bool:
        if label not in {"WASPADA", "KRITIS"}:
            self._last_sent_label = label
            return False
        now = time.time() if now_ts is None else now_ts
        escalated = (label == "KRITIS" and self._last_sent_label != "KRITIS")
        if escalated or self._last_sent_label is None or (now - self._last_sent_ts >= self.cooldown_sec):
            return True
        return False

    def send_text(self, text: str, parse_mode: str = "Markdown", timeout: float = 10.0) -> list[bool]:
        if not self.is_configured:
            return []
        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        results: list[bool] = []
        for cid in self.chat_ids:
            resp = requests.post(
                url,
                json={"chat_id": cid, "text": text, "parse_mode": parse_mode},
                timeout=timeout,
            )
            results.append(resp.ok)
        return results

    def send_photo(self, photo_bytes: bytes, caption: str = "", parse_mode: str = "Markdown", timeout: float = 15.0) -> list[bool]:
        if not self.is_configured:
            return []
        url = f"https://api.telegram.org/bot{self.bot_token}/sendPhoto"
        results: list[bool] = []
        for cid in self.chat_ids:
            resp = requests.post(
                url,
                data={"chat_id": cid, "caption": caption[:1024], "parse_mode": parse_mode},
                files={"photo": ("kandang.jpg", photo_bytes, "image/jpeg")},
                timeout=timeout,
            )
            results.append(resp.ok)
        return results

    def notify_if_needed(
        self,
        payload: dict[str, Any],
        pred_result: dict[str, Any],
        cam_url: str = DEFAULT_CAM_URL,
        history_df: pd.DataFrame | None = None,
        use_llm: bool = True,
    ) -> bool:
        if not self.is_configured:
            return False
        label = str(pred_result.get("prediction") or "")
        now = time.time()
        if not self.should_notify(label, now_ts=now):
            return False

        llm_note: str | None = None
        if use_llm and os.environ.get("GEMINI_API_KEY", "").strip():
            try:
                ctx = build_grounded_context(payload, pred_result, history_df, is_simulation=False)
                llm_note = ask_gemini(
                    "Berikan ringkasan sangat singkat (2-3 kalimat) penyebab status ini dan 1-2 tindakan cepat untuk peternak.",
                    ctx,
                    model_name=DEFAULT_GEMINI_MODEL,
                    timeout=10.0,
                )
            except Exception:
                llm_note = None

        msg = format_alert_message(payload, pred_result, llm_note=llm_note)
        photo_bytes: bytes | None = None
        try:
            if str(payload.get("light_category", "")).lower() == "gelap":
                try:
                    trigger_camera_flash(cam_url, on=True, timeout=1.5)
                except Exception:
                    pass
            photo_bytes = fetch_camera_snapshot(cam_url, timeout=3.5)
        except Exception:
            photo_bytes = None

        if photo_bytes:
            ok_list = self.send_photo(photo_bytes, caption=msg)
        else:
            ok_list = self.send_text(msg)

        if any(ok_list):
            self._last_sent_ts = now
            self._last_sent_label = label
            return True
        return False


def _get_latest_context(esp_url: str, db_path: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None, pd.DataFrame]:
    hist_df = load_recent_history_df(db_path, limit=50)
    latest_payload: dict[str, Any] | None = None
    pred_result: dict[str, Any] | None = None

    try:
        latest_payload = fetch_telemetry_http(esp_url, timeout=2.5)
        if latest_payload.get("prediction"):
            pred_result = {
                "prediction": latest_payload.get("prediction"),
                "confidence": latest_payload.get("confidence"),
            }
    except Exception:
        latest_payload = None

    if latest_payload is None and not hist_df.empty:
        last = hist_df.iloc[-1].to_dict()
        latest_payload = {
            "timestamp": last.get("esp_timestamp") or last.get("recorded_at"),
            "temp_c": last.get("temp_c"),
            "humidity_pct": last.get("humidity_pct"),
            "mq_raw": last.get("mq_raw"),
            "mq_filtered": last.get("mq_filtered"),
            "light_raw": last.get("light_raw"),
            "ir_level": last.get("ir_level"),
            "gas_status": "raw_uncalibrated",
        }
        if last.get("prediction"):
            pred_result = {"prediction": last.get("prediction"), "confidence": last.get("confidence")}

    return latest_payload, pred_result, hist_df


def run_telegram_bot(
    esp_url: str = DEFAULT_ESP32_URL,
    cam_url: str = DEFAULT_CAM_URL,
    db_path: Path = HISTORY_DB_PATH,
) -> None:
    try:
        from telegram import Update
        from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters
    except ImportError as exc:
        raise RuntimeError(
            "Package 'python-telegram-bot' belum terpasang. Jalankan: pip install python-telegram-bot>=21.0"
        ) from exc

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise ValueError("TELEGRAM_BOT_TOKEN belum diisi di .env")

    allowed_ids = set(_parse_chat_ids(os.environ.get("TELEGRAM_CHAT_ID", "")))

    def _authorized(update: Update) -> bool:
        if not allowed_ids:
            return True
        chat = update.effective_chat
        return chat is not None and str(chat.id) in allowed_ids

    async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not _authorized(update) or update.message is None:
            return
        await update.message.reply_text(
            "🐔 *POULTRY SMARTBOX Bot*\n"
            "Perintah tersedia:\n"
            "• `/status` — Cek sensor & prediksi ML terkini\n"
            "• `/foto` — Ambil foto kandang dari ESP32-CAM\n"
            "• `/lampu` — Nyalakan flash kamera 3 detik lalu ambil foto\n"
            "• `/laporan` — Ringkasan historis & analisis Gemini AI\n"
            "• Atau ketik pertanyaan langsung untuk AI Assistant.",
            parse_mode="Markdown",
        )

    async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not _authorized(update) or update.message is None:
            return
        payload, pred, _ = _get_latest_context(esp_url, db_path)
        if not payload:
            await update.message.reply_text("Data sensor belum tersedia (ESP32 dan riwayat DB kosong).")
            return
        msg = format_alert_message(payload, pred or {"prediction": payload.get("prediction") or "BELUM_ADA"})
        await update.message.reply_text(msg, parse_mode="Markdown")

    async def cmd_foto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not _authorized(update) or update.message is None:
            return
        try:
            jpg = fetch_camera_snapshot(cam_url, timeout=4.0)
            await update.message.reply_photo(photo=jpg, caption=f"📷 Snapshot kandang ({datetime.now().strftime('%H:%M:%S')})")
        except Exception as exc:
            await update.message.reply_text(f"Gagal mengambil foto dari {cam_url}: {exc}")

    async def cmd_lampu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not _authorized(update) or update.message is None:
            return
        try:
            trigger_camera_flash(cam_url, on=True, timeout=2.0)
        except Exception:
            pass
        try:
            jpg = fetch_camera_snapshot(cam_url, timeout=4.0)
            await update.message.reply_photo(photo=jpg, caption=f"💡📷 Snapshot + flash ({datetime.now().strftime('%H:%M:%S')})")
        except Exception as exc:
            await update.message.reply_text(f"Gagal mengambil foto setelah flash: {exc}")

    async def cmd_laporan(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not _authorized(update) or update.message is None:
            return
        payload, pred, hist_df = _get_latest_context(esp_url, db_path)
        ctx = build_grounded_context(payload, pred, hist_df if not hist_df.empty else None, is_simulation=False)
        try:
            answer = ask_gemini(
                "Buat laporan singkat kondisi kandang berdasarkan data terbaru dan ringkasan historis, beserta rekomendasi tindakan.",
                ctx,
                model_name=DEFAULT_GEMINI_MODEL,
            )
        except Exception as exc:
            answer = (
                f"LLM tidak tersedia ({exc}).\n"
                f"Ringkasan konteks aktual: {ctx.get('recent_history_summary')}"
            )
        await update.message.reply_text(answer)

    async def handle_chat(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        del context
        if not _authorized(update) or update.message is None or not update.message.text:
            return
        payload, pred, hist_df = _get_latest_context(esp_url, db_path)
        ctx = build_grounded_context(payload, pred, hist_df if not hist_df.empty else None, is_simulation=False)
        question = update.message.text.strip()
        try:
            if os.environ.get("GEMINI_API_KEY", "").strip():
                answer = ask_gemini(question, ctx, model_name=DEFAULT_GEMINI_MODEL)
            else:
                answer = ask_ollama(question, ctx)
        except Exception as exc:
            answer = f"Layanan LLM tidak tersedia saat ini: {exc}"
        await update.message.reply_text(answer)

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler(["start", "help"], cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("foto", cmd_foto))
    app.add_handler(CommandHandler("lampu", cmd_lampu))
    app.add_handler(CommandHandler("laporan", cmd_laporan))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_chat))
    print(f"[TELEGRAM] Bot aktif | ESP32={esp_url} | CAM={cam_url} | DB={db_path}")
    app.run_polling()


def main() -> None:
    parser = argparse.ArgumentParser(description="Bot Telegram & AI Reporter POULTRY SMARTBOX.")
    parser.add_argument("--esp-url", default=DEFAULT_ESP32_URL)
    parser.add_argument("--cam-url", default=DEFAULT_CAM_URL)
    parser.add_argument("--db", default=str(HISTORY_DB_PATH))
    args = parser.parse_args()
    run_telegram_bot(esp_url=args.esp_url, cam_url=args.cam_url, db_path=Path(args.db))


if __name__ == "__main__":
    main()
