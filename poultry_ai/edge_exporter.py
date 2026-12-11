"""Ekspor model pohon keputusan Scikit-learn (DecisionTree / RandomForest) ke C++ header ESP32."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier, _tree

from poultry_ai.config import FEATURE_COLUMNS


def _emit_tree_fn(tree_idx: int, estimator: DecisionTreeClassifier, feature_names: Sequence[str], num_classes: int) -> str:
    tree_ = estimator.tree_
    fn_names = [feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined" for i in tree_.feature]
    lines = [f"static void eval_tree_{tree_idx}(const float f[6], float scores[{num_classes}]) {{"]

    def recurse(node: int, depth: int) -> None:
        indent = "  " * depth
        if tree_.feature[node] != _tree.TREE_UNDEFINED:
            f_idx = int(tree_.feature[node])
            thresh = float(tree_.threshold[node])
            lines.append(f"{indent}if (f[{f_idx}] <= {thresh:.6f}f) {{ // {fn_names[node]}")
            recurse(int(tree_.children_left[node]), depth + 1)
            lines.append(f"{indent}}} else {{")
            recurse(int(tree_.children_right[node]), depth + 1)
            lines.append(f"{indent}}}")
        else:
            counts = tree_.value[node][0]
            total = float(counts.sum()) or 1.0
            for c_idx in range(num_classes):
                prob = float(counts[c_idx]) / total
                lines.append(f"{indent}scores[{c_idx}] += {prob:.6f}f;")

    recurse(0, 1)
    lines.append("}")
    return "\n".join(lines)


def export_tree_model_to_header(
    model: DecisionTreeClassifier | RandomForestClassifier,
    class_names: Sequence[str],
    output_path: Path,
    model_name: str,
) -> Path:
    """Menghasilkan file C++ edge_model.h yang dapat dikompilasi langsung oleh ESP32."""
    if isinstance(model, DecisionTreeClassifier):
        trees = [model]
    elif isinstance(model, RandomForestClassifier):
        trees = list(model.estimators_)
    else:
        raise TypeError("Hanya DecisionTreeClassifier atau RandomForestClassifier yang didukung untuk ekspor C++.")

    num_classes = len(class_names)
    class_array = ", ".join(f'"{c}"' for c in class_names)
    tree_blocks = [_emit_tree_fn(i, est, FEATURE_COLUMNS, num_classes) for i, est in enumerate(trees)]
    call_blocks = "\n".join(f"  eval_tree_{i}(f, scores);" for i in range(len(trees)))

    header = f"""#pragma once

// Dihasilkan otomatis dari model terlatih: {model_name}
// Fitur input berurutan: {", ".join(FEATURE_COLUMNS)}
// Set #define USE_EDGE_MODEL 1 pada src/main.cpp untuk mengaktifkan inference langsung di ESP32.

#define EDGE_MODEL_READY 1

{chr(10).join(tree_blocks)}

inline const char* edgePredictClass(
    float temp_c,
    float humidity_pct,
    float mq_filtered,
    int light_raw,
    int ir_level,
    float* out_confidence
) {{
  const float thi = 0.8f * temp_c + (humidity_pct / 100.0f) * (temp_c - 14.4f) + 46.4f;
  const float f[6] = {{temp_c, humidity_pct, mq_filtered, (float)light_raw, (float)ir_level, thi}};
  float scores[{num_classes}] = {{0.0f}};
{call_blocks}

  static const char* kClasses[{num_classes}] = {{{class_array}}};
  int bestIdx = 0;
  float sumScores = 0.0f;
  for (int i = 0; i < {num_classes}; i++) {{
    sumScores += scores[i];
    if (scores[i] > scores[bestIdx]) bestIdx = i;
  }}
  if (out_confidence) {{
    *out_confidence = (sumScores > 0.0f) ? (scores[bestIdx] / sumScores) : 0.0f;
  }}
  return kClasses[bestIdx];
}}
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(header, encoding="utf-8")
    return output_path
