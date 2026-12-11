"""Pipeline training & evaluasi ML Scikit-learn untuk POULTRY SMARTBOX (Stage 3)."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from poultry_ai.config import (
    CLASSES,
    CLEAN_CSV_PATH,
    CONFUSION_MATRIX_PNG,
    EDGE_MODEL_HEADER,
    FEATURE_COLUMNS,
    FEATURE_IMPORTANCE_PNG,
    METRICS_PATH,
    MIN_DATASET_ROWS,
    MODEL_PATH,
)
from poultry_ai.edge_exporter import export_tree_model_to_header

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _build_candidates() -> dict[str, Any]:
    return {
        "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=42, class_weight="balanced"),
        "RandomForest": RandomForestClassifier(
            n_estimators=40, max_depth=6, random_state=42, class_weight="balanced"
        ),
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        ),
    }


def _save_confusion_matrix_png(cm: np.ndarray, labels: list[str], model_name: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlGn", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Prediksi Model")
    ax.set_ylabel("Label Aktual")
    ax.set_title(f"Confusion Matrix - {model_name}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_feature_importance_png(estimator: Any, out_path: Path) -> dict[str, float] | None:
    importances: np.ndarray | None = None
    if hasattr(estimator, "feature_importances_"):
        importances = np.asarray(estimator.feature_importances_, dtype=float)
    elif isinstance(estimator, Pipeline) and hasattr(estimator.named_steps.get("clf"), "coef_"):
        coef = np.abs(estimator.named_steps["clf"].coef_)
        importances = coef.mean(axis=0)
        total = importances.sum()
        if total > 0:
            importances = importances / total

    if importances is None:
        return None

    mapping = {feat: round(float(val), 4) for feat, val in zip(FEATURE_COLUMNS, importances)}
    sorted_items = sorted(mapping.items(), key=lambda x: x[1], reverse=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    names = [k for k, _ in sorted_items][::-1]
    vals = [v for _, v in sorted_items][::-1]
    ax.barh(names, vals, color="#1f7a4c")
    ax.set_xlabel("Relatif Pentingnya Fitur")
    ax.set_title("Feature Importance Model")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return mapping


def train_and_evaluate(
    csv_path: Path = CLEAN_CSV_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    cm_png_path: Path = CONFUSION_MATRIX_PNG,
    fi_png_path: Path = FEATURE_IMPORTANCE_PNG,
    edge_header_path: Path | None = EDGE_MODEL_HEADER,
    test_size: float = 0.2,
    allow_small: bool = False,
) -> dict[str, Any]:
    """Melatih, membandingkan, dan mengevaluasi model Scikit-learn pada dataset bersih."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset bersih tidak ditemukan: {csv_path}. Jalankan prepare_dataset.py dahulu.")

    df = pd.read_csv(csv_path)
    missing_cols = [c for c in [*FEATURE_COLUMNS, "label"] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib hilang di CSV: {missing_cols}")

    df = df.dropna(subset=[*FEATURE_COLUMNS, "label"]).copy()
    df["label"] = df["label"].astype(str).str.strip().str.upper()

    n_rows = len(df)
    n_classes = df["label"].nunique()
    if not allow_small:
        if n_rows < MIN_DATASET_ROWS:
            raise ValueError(f"Dataset hanya {n_rows} baris; syarat minimal Stage 3 adalah {MIN_DATASET_ROWS} baris.")
        if n_classes < 3:
            raise ValueError(f"Dataset hanya memiliki {n_classes} kelas; syarat minimal Stage 3 adalah 3 kelas.")
    elif n_rows < 15 or n_classes < 2:
        raise ValueError("Dataset terlalu kecil bahkan untuk mode uji.")

    X = df[FEATURE_COLUMNS].astype(float)
    y = df["label"]
    ordered_labels = [c for c in CLASSES if c in set(y)] + sorted(set(y) - set(CLASSES))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    candidates = _build_candidates()
    results: dict[str, dict[str, Any]] = {}
    trained_models: dict[str, Any] = {}

    for name, clf in candidates.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        cm = confusion_matrix(y_test, y_pred, labels=ordered_labels)
        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        report = classification_report(y_test, y_pred, labels=ordered_labels, output_dict=True, zero_division=0)

        results[name] = {
            "accuracy": round(acc, 4),
            "precision_macro": round(prec_macro, 4),
            "recall_macro": round(rec_macro, 4),
            "f1_macro": round(f1_macro, 4),
            "f1_weighted": round(f1_weighted, 4),
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
        }
        trained_models[name] = clf

    tie_priority = {"RandomForest": 2, "LogisticRegression": 1, "DecisionTree": 0}
    best_name = max(
        results.keys(),
        key=lambda k: (results[k]["f1_macro"], results[k]["accuracy"], tie_priority.get(k, 0)),
    )
    best_model = trained_models[best_name]
    best_metrics = results[best_name]

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "features": FEATURE_COLUMNS, "classes": list(best_model.classes_)}, model_path)

    best_cm = np.array(best_metrics["confusion_matrix"])
    _save_confusion_matrix_png(best_cm, ordered_labels, best_name, cm_png_path)
    feat_importance = _save_feature_importance_png(best_model, fi_png_path)

    edge_exported_from: str | None = None
    if edge_header_path is not None:
        # Ekspor model tree terbaik (DecisionTree atau RandomForest) ke C++ edge_model.h
        tree_candidate_name = (
            best_name if best_name in {"DecisionTree", "RandomForest"}
            else max(["RandomForest", "DecisionTree"], key=lambda k: results[k]["f1_macro"])
        )
        tree_model = trained_models[tree_candidate_name]
        export_tree_model_to_header(tree_model, list(tree_model.classes_), edge_header_path, tree_candidate_name)
        edge_exported_from = tree_candidate_name

    payload: dict[str, Any] = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_csv": str(csv_path),
        "total_rows": int(n_rows),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "features": FEATURE_COLUMNS,
        "labels": ordered_labels,
        "class_distribution": {str(k): int(v) for k, v in y.value_counts().to_dict().items()},
        "best_model": best_name,
        "best_metrics": best_metrics,
        "feature_importance": feat_importance,
        "all_models": results,
        "edge_header_path": str(edge_header_path) if edge_header_path else None,
        "edge_exported_from": edge_exported_from,
        "meets_stage3_minimum": bool(n_rows >= MIN_DATASET_ROWS and n_classes >= 3),
    }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Training & evaluasi model ML POULTRY SMARTBOX.")
    parser.add_argument("--csv", default=str(CLEAN_CSV_PATH), help="Path dataset CSV bersih berlabel.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Proporsi test set (default 0.2).")
    parser.add_argument("--allow-small", action="store_true",
                        help="Izinkan training <150 baris hanya untuk smoke test teknis.")
    parser.add_argument("--no-edge-export", action="store_true", help="Lewati ekspor C++ edge_model.h.")
    args = parser.parse_args()

    res = train_and_evaluate(
        csv_path=Path(args.csv),
        test_size=args.test_size,
        allow_small=args.allow_small,
        edge_header_path=None if args.no_edge_export else EDGE_MODEL_HEADER,
    )
    bm = res["best_metrics"]
    print(f"[DONE] Model terbaik: {res['best_model']} | Baris={res['total_rows']} (Train={res['train_rows']}, Test={res['test_rows']})")
    print(
        f"[METRICS] Accuracy={bm['accuracy']:.4f} | Precision(macro)={bm['precision_macro']:.4f} "
        f"| Recall(macro)={bm['recall_macro']:.4f} | F1(macro)={bm['f1_macro']:.4f}"
    )
    print(f"[CM] Labels={res['labels']} -> {bm['confusion_matrix']}")
    if res["edge_exported_from"]:
        print(f"[EDGE] Header C++ diekspor dari {res['edge_exported_from']} ke {res['edge_header_path']}")


if __name__ == "__main__":
    main()
