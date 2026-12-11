"""Ekstraksi fitur & aturan pelabelan referensi yang konsisten antara training dan inference."""

from __future__ import annotations

import math
from typing import Any

from poultry_ai.config import FEATURE_COLUMNS


def is_truthy(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    if isinstance(val, str):
        return val.strip().lower() in {"true", "1", "yes", "ya"}
    return False


def to_finite_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def compute_thi(temp_c: float, humidity_pct: float) -> float:
    """Temperature-Humidity Index (THI) standar untuk lingkungan ternak/unggas."""
    return round(0.8 * temp_c + (humidity_pct / 100.0) * (temp_c - 14.4) + 46.4, 3)


def extract_feature_row(payload: dict[str, Any]) -> dict[str, float] | None:
    """Mengambil vektor fitur yang valid dari payload telemetri/baris CSV."""
    if not is_truthy(payload.get("dht_valid")):
        return None

    temp_c = to_finite_float(payload.get("temp_c"))
    humidity_pct = to_finite_float(payload.get("humidity_pct"))
    mq_filtered = to_finite_float(payload.get("mq_filtered"))
    if mq_filtered is None:
        mq_filtered = to_finite_float(payload.get("mq_raw"))
    light_raw = to_finite_float(payload.get("light_raw"))
    ir_level = to_finite_float(payload.get("ir_level"))

    if None in (temp_c, humidity_pct, mq_filtered, light_raw, ir_level):
        return None

    if not (0.0 <= temp_c <= 60.0 and 0.0 <= humidity_pct <= 100.0 and 0.0 <= mq_filtered <= 4095.0):
        return None

    thi = compute_thi(temp_c, humidity_pct)
    return {
        "temp_c": float(temp_c),
        "humidity_pct": float(humidity_pct),
        "mq_filtered": float(mq_filtered),
        "light_raw": float(light_raw),
        "ir_level": float(ir_level),
        "thi": float(thi),
    }


def features_to_vector(feat: dict[str, float]) -> list[float]:
    return [feat[col] for col in FEATURE_COLUMNS]


def suggest_reference_label(
    temp_c: float,
    humidity_pct: float,
    mq_filtered: float,
    light_raw: float,
    ir_level: float,
) -> tuple[str, str]:
    """
    Rubrik pelabelan referensi berbasis kenyamanan termal kandang ayam & anomali ADC relatif MQ-135.
    Catatan: Ambang MQ-135 di sini memakai nilai ADC mentah/terfilter (0-4095), BUKAN kadar ppm terkalibrasi.
    """
    del light_raw, ir_level  # Disimpan sebagai fitur model; label awal mengacu kondisi termal & gas relatif
    thi = compute_thi(temp_c, humidity_pct)

    reasons: list[str] = []
    if temp_c >= 34.0 or temp_c <= 18.0:
        reasons.append(f"suhu ekstrem ({temp_c:.1f} C)")
    if thi >= 84.0:
        reasons.append(f"THI kritis ({thi:.1f})")
    if mq_filtered >= 2800.0:
        reasons.append(f"MQ ADC tinggi ({mq_filtered:.0f})")
    if reasons:
        return "KRITIS", "; ".join(reasons)

    if temp_c >= 31.0 or temp_c <= 21.0:
        reasons.append(f"suhu di luar nyaman ({temp_c:.1f} C)")
    if humidity_pct >= 80.0 or humidity_pct <= 35.0:
        reasons.append(f"kelembapan ekstrem ({humidity_pct:.0f}%)")
    if thi >= 78.0:
        reasons.append(f"THI waspada ({thi:.1f})")
    if mq_filtered >= 1800.0:
        reasons.append(f"MQ ADC meningkat ({mq_filtered:.0f})")
    if reasons:
        return "WASPADA", "; ".join(reasons)

    return "NORMAL", f"suhu {temp_c:.1f} C, RH {humidity_pct:.0f}%, THI {thi:.1f} dalam rentang normal"
