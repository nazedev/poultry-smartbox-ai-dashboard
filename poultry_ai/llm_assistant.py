"""Integrasi LLM Opsional (Google Gemini API atau Ollama Lokal) berbasis konteks sensor nyata."""

from __future__ import annotations

import json
import os
from typing import Any

import pandas as pd
import requests


SYSTEM_INSTRUCTION = (
    "Kamu adalah asisten AI untuk sistem monitoring kandang ayam POULTRY SMARTBOX. "
    "Jawab secara ringkas, jelas, dan praktis dalam Bahasa Indonesia. "
    "ATURAN KETAT: Gunakan HANYA data sensor, hasil prediksi ML, dan ringkasan historis yang diberikan pada konteks. "
    "Jangan mengarang nilai sensor, confidence score, atau prediksi. "
    "Jika MQ-135 berstatus 'raw_uncalibrated', JANGAN menyebut nilai ppm gas tervalidasi; jelaskan sebagai nilai ADC mentah/terfilter. "
    "Jika data tidak tersedia, nyatakan secara jujur. Rekomendasi bersifat saran pendukung, bukan pengganti sistem keselamatan."
)


def build_grounded_context(
    latest_payload: dict[str, Any] | None,
    pred_result: dict[str, Any] | None,
    history_df: pd.DataFrame | None,
    is_simulation: bool = False,
) -> dict[str, Any]:
    """Menyusun konteks JSON terstruktur dari data aktual agar LLM tidak berhalusinasi."""
    hist_summary: dict[str, Any] = {"available_samples": 0}
    if history_df is not None and not history_df.empty:
        tail = history_df.tail(30)
        hist_summary = {
            "available_samples": int(len(tail)),
            "temp_c_min": round(float(tail["temp_c"].min()), 2) if "temp_c" in tail and tail["temp_c"].notna().any() else None,
            "temp_c_max": round(float(tail["temp_c"].max()), 2) if "temp_c" in tail and tail["temp_c"].notna().any() else None,
            "temp_c_mean": round(float(tail["temp_c"].mean()), 2) if "temp_c" in tail and tail["temp_c"].notna().any() else None,
            "humidity_pct_mean": round(float(tail["humidity_pct"].mean()), 2) if "humidity_pct" in tail and tail["humidity_pct"].notna().any() else None,
            "mq_filtered_mean": round(float(tail["mq_filtered"].mean()), 1) if "mq_filtered" in tail and tail["mq_filtered"].notna().any() else None,
            "recent_predictions": tail["prediction"].dropna().astype(str).value_counts().to_dict() if "prediction" in tail else {},
        }

    return {
        "mode": "SIMULASI_UJI" if is_simulation else "SENSOR_AKTUAL",
        "latest_telemetry": latest_payload or "TIDAK_TERSEDIA",
        "ml_prediction": {
            "label": pred_result.get("prediction") if pred_result else None,
            "confidence": round(float(pred_result["confidence"]), 4)
            if pred_result and pred_result.get("confidence") is not None
            else None,
            "features": pred_result.get("features") if pred_result else None,
        },
        "recent_history_summary": hist_summary,
    }


DEFAULT_GEMINI_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-3.5-flash-lite",
]


def ask_gemini(
    question: str,
    context: dict[str, Any],
    api_key: str | None = None,
    model_name: str | None = None,
    timeout: float = 20.0,
) -> str:
    key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key:
        raise ValueError("API key Gemini belum diisi (isi di sidebar atau set GEMINI_API_KEY).")

    preferred = (model_name or os.environ.get("GEMINI_MODEL", "")).strip()
    candidates_order = [preferred, *DEFAULT_GEMINI_MODELS] if preferred else list(DEFAULT_GEMINI_MODELS)
    models_to_try = list(dict.fromkeys(m for m in candidates_order if m))

    prompt = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"KONTEKS SISTEM (JSON):\n{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
        f"PERTANYAAN PENGGUNA:\n{question}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 600},
    }

    last_err: Exception | None = None
    for candidate_model in models_to_try:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{candidate_model}:generateContent"
        resp = requests.post(url, params={"key": key}, json=body, timeout=timeout)
        if resp.status_code == 404:
            last_err = RuntimeError(f"Model {candidate_model} tidak ditemukan (404)")
            continue
        if not resp.ok:
            raise RuntimeError(f"Gemini API error ({resp.status_code}): {resp.text[:300]}")
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini tidak mengembalikan jawaban.")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip() or "(Jawaban kosong)"

    raise RuntimeError(f"Semua model Gemini gagal: {last_err}")


def ask_ollama(
    question: str,
    context: dict[str, Any],
    base_url: str = "http://localhost:11434",
    model_name: str = "llama3.2",
    timeout: float = 30.0,
) -> str:
    url = f"{base_url.strip().rstrip('/')}/api/generate"
    prompt = (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"KONTEKS SISTEM (JSON):\n{json.dumps(context, ensure_ascii=False, indent=2)}\n\n"
        f"PERTANYAAN PENGGUNA:\n{question}"
    )
    body = {"model": model_name, "prompt": prompt, "stream": False}
    resp = requests.post(url, json=body, timeout=timeout)
    resp.raise_for_status()
    return str(resp.json().get("response", "")).strip() or "(Jawaban kosong)"
