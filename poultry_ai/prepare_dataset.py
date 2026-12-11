"""Cleaning, validasi syarat Stage 3 (>=150 baris, >=3 kelas), dan pelabelan dataset POULTRY SMARTBOX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from poultry_ai.config import (
    CLASSES,
    CLEAN_CSV_PATH,
    DATASET_SUMMARY_PATH,
    FEATURE_COLUMNS,
    MIN_DATASET_ROWS,
    RAW_CSV_PATH,
)
from poultry_ai.features import extract_feature_row, suggest_reference_label


def prepare_dataset(
    input_csv: Path,
    output_csv: Path = CLEAN_CSV_PATH,
    summary_json: Path = DATASET_SUMMARY_PATH,
    apply_rule_labels: bool = False,
    strict_stage3: bool = True,
    merge_existing: bool = False,
) -> dict[str, Any]:
    """Membersihkan raw CSV, memvalidasi fitur, dan menyimpan dataset bersih siap training."""
    if not input_csv.exists():
        raise FileNotFoundError(f"Dataset mentah tidak ditemukan: {input_csv}")

    raw_df = pd.read_csv(input_csv)
    raw_count = len(raw_df)
    if raw_count == 0:
        raise ValueError("File CSV mentah kosong.")

    cleaned_rows: list[dict[str, Any]] = []
    dropped_invalid = 0
    dropped_unlabeled = 0
    rule_labeled_count = 0

    for _, row in raw_df.iterrows():
        row_dict = row.to_dict()
        feat = extract_feature_row(row_dict)
        if feat is None:
            dropped_invalid += 1
            continue

        raw_label = str(row_dict.get("label", "") or "").strip().upper()
        if raw_label in {"", "NAN", "NONE", "UNLABELED"}:
            if apply_rule_labels:
                raw_label, reason = suggest_reference_label(
                    feat["temp_c"],
                    feat["humidity_pct"],
                    feat["mq_filtered"],
                    feat["light_raw"],
                    feat["ir_level"],
                )
                label_source = f"reference_rule: {reason}"
                rule_labeled_count += 1
            else:
                dropped_unlabeled += 1
                continue
        elif raw_label not in CLASSES:
            dropped_invalid += 1
            continue
        else:
            label_source = "manual_session"

        clean_record: dict[str, Any] = {
            "logged_at": row_dict.get("logged_at", ""),
            "timestamp": row_dict.get("timestamp", ""),
            "uptime_ms": row_dict.get("uptime_ms", ""),
            **feat,
            "mq_raw": row_dict.get("mq_raw", feat["mq_filtered"]),
            "label": raw_label,
            "label_source": label_source,
            "notes": "" if pd.isna(row_dict.get("notes")) else str(row_dict.get("notes", "")),
        }
        cleaned_rows.append(clean_record)

    if not cleaned_rows:
        raise ValueError(
            "Tidak ada baris valid berlabel setelah cleaning. "
            "Kumpulkan data dengan label atau jalankan dengan --apply-rule-labels."
        )

    new_df = pd.DataFrame(cleaned_rows)
    # Hilangkan duplikat identik hanya pada log baru
    dedup_cols = [c for c in ["timestamp", "uptime_ms", *FEATURE_COLUMNS, "label"] if c in new_df.columns]
    before_dedup = len(new_df)
    new_df = new_df.drop_duplicates(subset=dedup_cols).reset_index(drop=True)
    duplicates_removed = before_dedup - len(new_df)

    if merge_existing and output_csv.exists() and output_csv.stat().st_size > 0:
        try:
            existing_df = pd.read_csv(output_csv)
            req_cols = [*FEATURE_COLUMNS, "label"]
            if all(c in existing_df.columns for c in req_cols):
                existing_df = existing_df.dropna(subset=req_cols).copy()
                existing_df["label"] = existing_df["label"].astype(str).str.strip().str.upper()
                existing_df = existing_df[existing_df["label"].isin(CLASSES)].reset_index(drop=True)
                # Cegah duplikasi baris baru jika tombol ditekan berulang, tanpa menghapus data lama
                if "timestamp" in existing_df.columns and "uptime_ms" in existing_df.columns:
                    def _norm_key(val: Any) -> str:
                        if pd.isna(val):
                            return ""
                        s = str(val).strip()
                        return s[:-2] if s.endswith(".0") else s

                    existing_keys = {
                        (_norm_key(ts), _norm_key(up))
                        for ts, up in zip(existing_df["timestamp"], existing_df["uptime_ms"])
                        if _norm_key(ts) or _norm_key(up)
                    }
                    keep_mask = [
                        (_norm_key(ts), _norm_key(up)) not in existing_keys
                        for ts, up in zip(new_df["timestamp"], new_df["uptime_ms"])
                    ]
                    duplicates_removed += int(len(new_df) - sum(keep_mask))
                    new_df = new_df[keep_mask].reset_index(drop=True)
                clean_df = pd.concat([existing_df, new_df], ignore_index=True)
            else:
                clean_df = new_df
        except Exception:
            clean_df = new_df
    else:
        clean_df = new_df

    class_counts = {str(k): int(v) for k, v in clean_df["label"].value_counts().to_dict().items()}
    total_clean = len(clean_df)
    num_classes = len(class_counts)
    meets_rows = total_clean >= MIN_DATASET_ROWS
    meets_classes = num_classes >= 3

    warnings: list[str] = []
    if not meets_rows:
        warnings.append(f"Jumlah baris bersih ({total_clean}) belum mencapai minimal Stage 3 ({MIN_DATASET_ROWS} baris).")
    if not meets_classes:
        warnings.append(f"Jumlah kelas ({num_classes}) belum mencapai minimal Stage 3 (3 kelas: {CLASSES}).")
    if class_counts:
        min_cls = min(class_counts.values())
        max_cls = max(class_counts.values())
        if max_cls > 3 * max(min_cls, 1):
            warnings.append(f"Terjadi class imbalance cukup tinggi (min={min_cls}, max={max_cls}).")

    if strict_stage3 and not (meets_rows and meets_classes):
        raise ValueError("Dataset belum memenuhi syarat minimal Stage 3:\n- " + "\n- ".join(warnings))

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(output_csv, index=False, encoding="utf-8")

    summary: dict[str, Any] = {
        "input_csv": str(input_csv),
        "output_csv": str(output_csv),
        "raw_rows": int(raw_count),
        "clean_rows": int(total_clean),
        "dropped_invalid_sensor": int(dropped_invalid),
        "dropped_unlabeled": int(dropped_unlabeled),
        "duplicates_removed": int(duplicates_removed),
        "rule_labeled_rows": int(rule_labeled_count),
        "class_distribution": class_counts,
        "num_classes": int(num_classes),
        "meets_min_rows_150": bool(meets_rows),
        "meets_min_classes_3": bool(meets_classes),
        "ready_for_stage3_training": bool(meets_rows and meets_classes),
        "features": FEATURE_COLUMNS,
        "warnings": warnings,
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Cleaning & validasi dataset Stage 3 POULTRY SMARTBOX.")
    parser.add_argument("--input", default=str(RAW_CSV_PATH), help="CSV mentah hasil logger.")
    parser.add_argument("--output", default=str(CLEAN_CSV_PATH), help="CSV bersih siap training.")
    parser.add_argument("--apply-rule-labels", action="store_true",
                        help="Isi baris UNLABELED menggunakan rubrik referensi kenyamanan kandang.")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Tetap simpan hasil meski <150 baris atau <3 kelas (khusus inspeksi awal).")
    args = parser.parse_args()

    summary = prepare_dataset(
        input_csv=Path(args.input),
        output_csv=Path(args.output),
        apply_rule_labels=args.apply_rule_labels,
        strict_stage3=not args.allow_incomplete,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
