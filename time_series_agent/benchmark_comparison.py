#!/usr/bin/env python3
"""
Benchmark comparison for tabular datasets.

Supports both:
1. Single-dataset mode: same behavior as before.
2. Multi-dataset mode: repeat `--data` / `--result` or let the script scan
   `--output` recursively for `tabular_results_*.json`, then aggregate all
   dataset-level results into combined CSV / JSON / average plots.
"""

import argparse
import glob
import json
import re
import sys
import textwrap
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error

matplotlib.use("Agg")
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

from utils.tabular_data_utils import TabularDataLoader, TabularDataSplitter
from utils.tabular_model_library import (
    CLASSIFICATION_MODEL_FUNCTIONS,
    REGRESSION_MODEL_FUNCTIONS,
    get_tabular_model_function,
)


def compute_metrics(y_true, y_pred, task_type):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    if task_type == "regression":
        mae = float(mean_absolute_error(y_true, y_pred))
        mse = float(mean_squared_error(y_true, y_pred))
        rmse = float(np.sqrt(mse))
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    return {"accuracy": acc, "f1": f1}


def primary_metric(task_type):
    return "mae" if task_type == "regression" else "accuracy"


def metric_names(task_type):
    return ["mae", "rmse", "r2"] if task_type == "regression" else ["accuracy", "f1"]


def lower_is_better(metric):
    return metric in ("mae", "mse", "rmse")


def sort_key(metrics, task_type):
    if task_type == "regression":
        return metrics.get("mae", float("inf"))
    return 1.0 - metrics.get("accuracy", 0.0)


def fmt(metrics, task_type):
    if task_type == "regression":
        return (
            f"MAE={metrics.get('mae', float('nan')):.4f}  "
            f"RMSE={metrics.get('rmse', float('nan')):.4f}  "
            f"R2={metrics.get('r2', float('nan')):.4f}"
        )
    return (
        f"Acc={metrics.get('accuracy', float('nan')):.4f}  "
        f"F1={metrics.get('f1', float('nan')):.4f}"
    )


DEFAULT_HP_SPACE = {
    "regression": {
        "RandomForest": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10]},
        "GradientBoosting": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth": [3, 5],
        },
        "XGBoost": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5],
        },
        "LightGBM": {"n_estimators": [50, 100, 200], "learning_rate": [0.05, 0.1]},
        "Ridge": {"alpha": [0.01, 0.1, 1.0, 10.0]},
        "Lasso": {"alpha": [0.001, 0.01, 0.1, 1.0]},
        "ElasticNet": {"alpha": [0.01, 0.1, 1.0], "l1_ratio": [0.3, 0.5, 0.7]},
        "SVR": {"C": [0.1, 1.0, 10.0], "kernel": ["rbf", "linear"]},
        "MLP": {"hidden_layer_sizes": [[64], [128], [64, 32]], "max_iter": [500]},
        "LinearRegression": {},
    },
    "classification": {
        "RandomForest": {"n_estimators": [50, 100, 200], "max_depth": [None, 5, 10]},
        "GradientBoosting": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.05, 0.1, 0.2],
            "max_depth": [3, 5],
        },
        "XGBoost": {
            "n_estimators": [50, 100, 200],
            "learning_rate": [0.05, 0.1],
            "max_depth": [3, 5],
        },
        "LightGBM": {"n_estimators": [50, 100, 200], "learning_rate": [0.05, 0.1]},
        "LogisticRegression": {"C": [0.01, 0.1, 1.0, 10.0]},
        "DecisionTree": {"max_depth": [3, 5, 10, None]},
        "KNN": {"n_neighbors": [3, 5, 9, 15]},
        "MLP": {"hidden_layer_sizes": [[64], [128], [64, 32]], "max_iter": [500]},
        "NaiveBayes": {},
    },
}


def grid_search_one(X_train, y_train, X_val, y_val, model_name, task_type):
    from itertools import product

    fn = get_tabular_model_function(model_name, task_type)
    space = DEFAULT_HP_SPACE.get(task_type, {}).get(model_name, {})
    if not space:
        preds = fn(X_train, y_train, X_val, {})
        return {}, compute_metrics(y_val, preds, task_type)

    param_names = list(space.keys())
    param_vals = [v if isinstance(v, list) else [v] for v in space.values()]
    best_params, best_metrics, best_score = {}, {}, float("inf")

    for combo in list(product(*param_vals))[:30]:
        params = dict(zip(param_names, combo))
        try:
            preds = fn(X_train, y_train, X_val, params)
            metrics = compute_metrics(y_val, preds, task_type)
            score = sort_key(metrics, task_type)
            if score < best_score:
                best_score, best_params, best_metrics = score, params, metrics
        except Exception:
            pass

    if not best_metrics:
        preds = fn(X_train, y_train, X_val, {})
        best_metrics = compute_metrics(y_val, preds, task_type)
    return best_params, best_metrics


def ensemble_predict(model_infos, X_train, y_train, X_test, task_type):
    preds_list = []
    for info in model_infos:
        fn = get_tabular_model_function(info["model"], task_type)
        try:
            preds = np.array(fn(X_train, y_train, X_test, info.get("hyperparameters", {})))
            preds_list.append(preds)
        except Exception as exc:
            print(f"    skip {info['model']}: {exc}")

    if not preds_list:
        raise RuntimeError("All models failed in ensemble")

    if task_type == "regression":
        return np.mean(np.stack(preds_list, axis=0), axis=0)

    mat = np.stack(preds_list, axis=0)
    return np.array(
        [
            np.unique(mat[:, i], return_counts=True)[0][
                np.argmax(np.unique(mat[:, i], return_counts=True)[1])
            ]
            for i in range(mat.shape[1])
        ]
    )


def run_baseline(X_train, y_train, X_test, y_test, task_type):
    model_fns = REGRESSION_MODEL_FUNCTIONS if task_type == "regression" else CLASSIFICATION_MODEL_FUNCTIONS
    results = {}
    for name, fn in model_fns.items():
        try:
            preds = fn(X_train, y_train, X_test, {})
            results[name] = compute_metrics(y_test, preds, task_type)
            print(f"  [baseline] {name}: {fmt(results[name], task_type)}")
        except Exception as exc:
            print(f"  [baseline] {name}: FAILED ({exc})")
    return results


def _build_few_shot_prompt(X_train, y_train, X_test_row, feature_names, task_type, n_examples=8):
    idx = np.random.choice(len(X_train), min(n_examples, len(X_train)), replace=False)
    examples = []
    for i in idx:
        row = X_train.iloc[i] if hasattr(X_train, "iloc") else X_train[i]
        feat_str = ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in zip(feature_names, row)
        )
        target = y_train.iloc[i] if hasattr(y_train, "iloc") else y_train[i]
        examples.append(f"  Features: {feat_str}\n  Target: {target}")

    test_feat_str = ", ".join(
        f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in zip(feature_names, X_test_row)
    )

    if task_type == "regression":
        task_desc = "Predict the numeric target value."
        answer_fmt = "Return ONLY a single number, e.g.: 42.5"
    else:
        unique_classes = sorted(set(y_train.iloc[i] if hasattr(y_train, "iloc") else y_train[i] for i in idx))
        task_desc = f"Classify into one of: {unique_classes}."
        answer_fmt = f"Return ONLY the class label, e.g.: {unique_classes[0]}"

    examples_str = "\n".join(examples)
    prompt = textwrap.dedent(
        f"""
        You are a machine learning model. {task_desc}

        Training examples:
        {examples_str}

        Now predict for:
          Features: {test_feat_str}

        {answer_fmt}
        Answer:
        """
    ).strip()
    return prompt


def _parse_llm_prediction(text, task_type, y_train):
    text = text.strip().split("\n")[0].strip()
    if task_type == "regression":
        nums = re.findall(r"-?\d+\.?\d*(?:e[+-]?\d+)?", text)
        if nums:
            try:
                return float(nums[0])
            except ValueError:
                pass
        return float(np.mean(y_train))

    label = re.sub(r"[\'\"\[\]{}]", "", text).strip()
    if label:
        return label
    vals, counts = np.unique(y_train, return_counts=True)
    return vals[np.argmax(counts)]


def run_llm_direct(X_train, y_train, X_test, y_test, task_type, llm, n_examples=8, max_samples=200, batch_log=20):
    feature_names = list(X_train.columns) if hasattr(X_train, "columns") else [f"f{i}" for i in range(X_train.shape[1])]
    n = min(max_samples, len(X_test))
    X_test_sub = X_test.iloc[:n] if hasattr(X_test, "iloc") else X_test[:n]
    y_test_sub = y_test.iloc[:n] if hasattr(y_test, "iloc") else y_test[:n]

    preds = []
    from langchain_core.messages import HumanMessage, SystemMessage

    for i in range(n):
        row = X_test_sub.iloc[i] if hasattr(X_test_sub, "iloc") else X_test_sub[i]
        prompt = _build_few_shot_prompt(X_train, y_train, row, feature_names, task_type, n_examples)
        try:
            resp = llm.invoke(
                [
                    SystemMessage(
                        content="You are a precise prediction model. Output only the predicted value, nothing else."
                    ),
                    HumanMessage(content=prompt),
                ]
            )
            pred = _parse_llm_prediction(resp.content, task_type, y_train)
        except Exception as exc:
            print(f"    LLM call {i} failed: {exc}")
            pred = float(np.mean(y_train)) if task_type == "regression" else np.unique(y_train)[0]
        preds.append(pred)

        if (i + 1) % batch_log == 0:
            print(f"    LLM direct: {i + 1}/{n} done")

    metrics = compute_metrics(y_test_sub, preds, task_type)
    print(f"  [llm-direct] {fmt(metrics, task_type)}  (on {n} samples)")
    return metrics, preds, y_test_sub


def run_our_system(X_train, y_train, X_val, y_val, X_test, y_test, task_type, k=3):
    print(f"  Running HPO on all models, selecting top-{k}...")
    model_fns = REGRESSION_MODEL_FUNCTIONS if task_type == "regression" else CLASSIFICATION_MODEL_FUNCTIONS
    scored = []
    for name in model_fns:
        try:
            best_params, val_metrics = grid_search_one(X_train, y_train, X_val, y_val, name, task_type)
            scored.append(
                {
                    "model": name,
                    "hyperparameters": best_params,
                    "val_score": sort_key(val_metrics, task_type),
                }
            )
            print(f"    {name}: val={fmt(val_metrics, task_type)}  params={best_params}")
        except Exception as exc:
            print(f"    {name}: FAILED ({exc})")

    if not scored:
        raise RuntimeError("All models failed in run_our_system")

    scored.sort(key=lambda item: item["val_score"])
    top_k = scored[:k]
    selected = [item["model"] for item in top_k]
    print(f"  Top-{k} selected: {selected}")

    X_tv = pd.concat([X_train, X_val], ignore_index=True)
    y_tv = pd.concat([y_train, y_val], ignore_index=True)
    ens_preds = ensemble_predict(top_k, X_tv, y_tv, X_test, task_type)
    ens_metrics = compute_metrics(y_test, ens_preds, task_type)
    print(f"  Ensemble: {fmt(ens_metrics, task_type)}")
    return {"ensemble": ens_metrics, "selected": selected}


def _extract_test_metrics(result_payload):
    if not result_payload:
        return {}
    return result_payload.get("test_metrics", {}) or result_payload.get("experiment_summary", {}).get("test_metrics", {})


def _extract_final_training_scope(result_payload):
    if not result_payload:
        return "train"
    summary = result_payload.get("experiment_summary", {})
    return summary.get("final_training_scope", "train")


def _build_selected_model_infos(summary):
    if not summary:
        return []
    selected = summary.get("selected_models", []) or []
    hyperparameters = summary.get("best_hyperparameters", {}) or {}
    val_metrics = summary.get("val_metrics", {}) or {}
    infos = []
    for model_name in selected:
        infos.append(
            {
                "model": model_name,
                "hyperparameters": hyperparameters.get(model_name, {}) or {},
                "val_metrics": val_metrics.get(model_name, {}) or {},
            }
        )
    return infos


def _ensemble_with_val_weights(preds_by_model, model_infos, task_type):
    if not preds_by_model:
        raise RuntimeError("No predictions available for ensemble")

    model_names = list(preds_by_model.keys())
    if task_type == "regression":
        errors = []
        for info in model_infos:
            if info["model"] in preds_by_model:
                metrics = info.get("val_metrics", {}) or {}
                errors.append(float(metrics.get("mae", 1.0)))
        if len(errors) != len(model_names):
            errors = [1.0] * len(model_names)
        inv = np.array([1.0 / max(err, 1e-9) for err in errors], dtype=float)
        weights = inv / inv.sum()
        matrix = np.stack([preds_by_model[name] for name in model_names], axis=0)
        return np.average(matrix, axis=0, weights=weights)

    matrix = np.stack([preds_by_model[name] for name in model_names], axis=0)
    return np.array(
        [
            np.unique(matrix[:, i], return_counts=True)[0][
                np.argmax(np.unique(matrix[:, i], return_counts=True)[1])
            ]
            for i in range(matrix.shape[1])
        ]
    )


def _replay_selected_models(model_infos, X_train, y_train, X_test, y_test, task_type):
    preds_by_model = {}
    for info in model_infos:
        try:
            fn = get_tabular_model_function(info["model"], task_type)
            preds_by_model[info["model"]] = np.array(fn(X_train, y_train, X_test, info.get("hyperparameters", {})))
        except Exception as exc:
            print(f"    replay skip {info['model']}: {exc}")

    if not preds_by_model:
        raise RuntimeError("Failed to replay selected models from stored result")

    ensemble_preds = _ensemble_with_val_weights(preds_by_model, model_infos, task_type)
    return compute_metrics(y_test, ensemble_preds, task_type)


def get_real_system_result(result_payload, X_train, y_train, X_test, y_test, task_type):
    summary = result_payload.get("experiment_summary", {}) if result_payload else {}
    stored_test_metrics = _extract_test_metrics(result_payload)
    stored_ensemble = stored_test_metrics.get("ensemble", {})
    selected = summary.get("selected_models", []) or []

    if stored_ensemble:
        print("  Using stored ensemble metrics from system result JSON.")
        return {"ensemble": stored_ensemble, "selected": selected}

    model_infos = _build_selected_model_infos(summary)
    if model_infos:
        print("  Stored ensemble metrics missing, replaying selected models from result JSON.")
        ensemble_metrics = _replay_selected_models(model_infos, X_train, y_train, X_test, y_test, task_type)
        return {"ensemble": ensemble_metrics, "selected": selected}

    print("  Result JSON missing selected models, falling back to surrogate HPO pipeline.")
    return run_our_system(X_train, y_train, X_train, y_train, X_test, y_test, task_type, k=3)


COLORS = {
    "baseline": "#5B9BD5",
    "llm_direct": "#ED7D31",
    "our_system": "#70AD47",
    "ensemble": "#2E86AB",
}


def _annotate_bars(ax, bars, vals, fontsize=9):
    for bar, val in zip(bars, vals):
        if not np.isnan(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{val:.4f}",
                ha="center",
                va="bottom",
                fontsize=fontsize,
                fontweight="bold",
            )


def _mark_best(bars, vals, metric):
    valid = [(i, v) for i, v in enumerate(vals) if not np.isnan(v)]
    if not valid:
        return
    best_i = min(valid, key=lambda item: item[1] if lower_is_better(metric) else -item[1])[0]
    bars[best_i].set_edgecolor("gold")
    bars[best_i].set_linewidth(2.5)


def best_baseline(baseline_results, task_type):
    if not baseline_results:
        return None, {}
    metric = primary_metric(task_type)
    if lower_is_better(metric):
        model_name = min(baseline_results, key=lambda name: baseline_results[name].get(metric, float("inf")))
    else:
        model_name = max(baseline_results, key=lambda name: baseline_results[name].get(metric, -float("inf")))
    return model_name, baseline_results[model_name]


def plot_all(dataset_name, baseline, llm_direct_metric, our_system, task_type, output_dir, n_llm_samples):
    metric_list = metric_names(task_type)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    best_baseline_name, best_baseline_metrics = best_baseline(baseline, task_type)
    ens_metrics = our_system.get("ensemble", {})

    fig, axes = plt.subplots(1, len(metric_list), figsize=(5 * len(metric_list), 5))
    if len(metric_list) == 1:
        axes = [axes]

    three_groups = [
        (f"Best Baseline\n({best_baseline_name})", best_baseline_metrics, COLORS["baseline"]),
        (f"LLM Direct\n(n={n_llm_samples})", llm_direct_metric, COLORS["llm_direct"]),
        ("Our System\nEnsemble", ens_metrics, COLORS["ensemble"]),
    ]

    for ax, metric in zip(axes, metric_list):
        labels = [group[0] for group in three_groups]
        vals = [group[1].get(metric, np.nan) for group in three_groups]
        colors = [group[2] for group in three_groups]
        bars = ax.bar(range(3), vals, color=colors, alpha=0.85, edgecolor="black", width=0.55)
        _annotate_bars(ax, bars, vals, fontsize=10)
        _mark_best(bars, vals, metric)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=9)
        direction = "lower is better" if lower_is_better(metric) else "higher is better"
        ax.set_title(f"{metric.upper()} ({direction})", fontweight="bold")

    fig.suptitle(f"Benchmark Comparison - {dataset_name}", fontweight="bold", fontsize=13)
    plt.tight_layout()
    chart_path = output_dir / "comparison_three_way.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {chart_path}")

    primary = primary_metric(task_type)
    fig, ax = plt.subplots(figsize=(14, 6))
    model_names = sorted(baseline.keys())
    x = np.arange(len(model_names))

    baseline_vals = [baseline[name].get(primary, np.nan) for name in model_names]
    bars = ax.bar(
        x,
        baseline_vals,
        0.35,
        label="Baseline (default params)",
        color=COLORS["baseline"],
        alpha=0.85,
        edgecolor="black",
    )
    _annotate_bars(ax, bars, baseline_vals, fontsize=8)
    _mark_best(bars, baseline_vals, primary)

    llm_val = llm_direct_metric.get(primary, np.nan)
    if not np.isnan(llm_val):
        ax.axhline(
            llm_val,
            color=COLORS["llm_direct"],
            linewidth=2.2,
            linestyle="--",
            label=f"LLM Direct (n={n_llm_samples}): {llm_val:.4f}",
        )

    ens_val = ens_metrics.get(primary, np.nan)
    if not np.isnan(ens_val):
        ax.axhline(
            ens_val,
            color=COLORS["ensemble"],
            linewidth=2.2,
            linestyle="-.",
            label=f"Our System Ensemble: {ens_val:.4f}",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=35, ha="right", fontsize=9)
    direction = "lower is better" if lower_is_better(primary) else "higher is better"
    ax.set_ylabel(primary.upper())
    ax.set_title(f"All Baseline Models vs Our System - {primary.upper()} ({direction})", fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    chart_path = output_dir / "comparison_primary.png"
    fig.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {chart_path}")


def print_table(dataset_name, baseline, llm_direct_metric, our_system, task_type, n_llm_samples):
    metrics = metric_names(task_type)
    col_w = 10
    name_w = 28
    sep = "=" * (name_w + (col_w + 2) * len(metrics))

    def best_row_index(values, metric):
        valid = [(i, v) for i, v in enumerate(values) if not np.isnan(v)]
        if not valid:
            return -1
        return min(valid, key=lambda item: item[1] if lower_is_better(metric) else -item[1])[0]

    best_baseline_name, best_baseline_metrics = best_baseline(baseline, task_type)
    rows = [
        (f"Best Baseline ({best_baseline_name})", best_baseline_metrics),
        (f"LLM Direct (n={n_llm_samples})", llm_direct_metric),
        ("Our System (Ensemble)", our_system.get("ensemble", {})),
    ]

    print(f"\nDataset: {dataset_name}")
    print(sep)
    print("BENCHMARK COMPARISON SUMMARY")
    print(sep)

    header = f"{'Method':<{name_w}}"
    for metric in metrics:
        header += f"  {metric.upper():>{col_w}}"
    print(header)
    print("-" * len(sep))

    col_vals = {metric: [row[1].get(metric, float("nan")) for row in rows] for metric in metrics}
    best_idx = {metric: best_row_index(col_vals[metric], metric) for metric in metrics}

    for i, (label, result_metrics) in enumerate(rows):
        row = f"{label:<{name_w}}"
        for metric in metrics:
            value = result_metrics.get(metric, float("nan"))
            cell = f"{value:>{col_w}.4f}" if not np.isnan(value) else f"{'---':>{col_w}}"
            marker = " *" if i == best_idx[metric] else "  "
            row += f"{marker[0]}{cell}{marker[1]}"
        print(row)

    print(sep)
    print("  * = best value per metric")
    if n_llm_samples:
        print(f"  LLM Direct evaluated on {n_llm_samples} test samples")
    print(sep)


def sanitize_name(name):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return cleaned or "dataset"


def make_unique_name(base_name, used_names):
    candidate = sanitize_name(base_name)
    if candidate not in used_names:
        used_names.add(candidate)
        return candidate
    idx = 2
    while f"{candidate}_{idx}" in used_names:
        idx += 1
    unique = f"{candidate}_{idx}"
    used_names.add(unique)
    return unique


def load_result_metadata(result_path):
    if result_path is None:
        return {}
    with open(result_path, encoding="utf-8") as handle:
        payload = json.load(handle)
    summary = payload.get("experiment_summary", {})
    config = summary.get("config", {})
    data_path = config.get("data_path")
    dataset_name = Path(data_path).stem if data_path else Path(result_path).stem
    return {
        "result_path": str(result_path),
        "payload": payload,
        "summary": summary,
        "config": config,
        "task_type": summary.get("task_type"),
        "target_column": summary.get("target_column"),
        "data_path": data_path,
        "dataset_name": dataset_name,
        "selected_models": summary.get("selected_models", []),
    }


def resolve_result_files(result_args, search_root):
    if result_args:
        discovered = []
        for item in result_args:
            matches = sorted(glob.glob(item, recursive=True))
            if matches:
                discovered.extend(matches)
            elif Path(item).exists():
                discovered.append(str(Path(item)))
        files = [str(Path(path).resolve()) for path in discovered]
    else:
        files = [str(path.resolve()) for path in sorted(Path(search_root).rglob("tabular_results_*.json"))]

    unique = []
    seen = set()
    for path in files:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    return unique


def expand_values(values, count):
    if values is None:
        return [None] * count
    if len(values) == 1:
        return values * count
    if len(values) != count:
        raise ValueError("Number of overrides must be either 1 or equal to number of datasets.")
    return values


def build_run_specs(result_files, data_args=None, target_args=None):
    data_args = data_args or []
    target_args = target_args or []
    specs = []
    used_names = set()

    if result_files:
        metadata_list = [load_result_metadata(path) for path in result_files]
        if data_args:
            data_paths = expand_values(data_args, len(metadata_list))
        else:
            data_paths = [meta.get("data_path") for meta in metadata_list]
        target_overrides = expand_values(target_args if target_args else None, len(metadata_list))

        for meta, data_path, target_override in zip(metadata_list, data_paths, target_overrides):
            if not data_path:
                raise ValueError(f"Missing data path for result: {meta.get('result_path')}")
            dataset_name = make_unique_name(meta.get("dataset_name") or Path(data_path).stem, used_names)
            specs.append(
                {
                    "dataset_name": dataset_name,
                    "data_path": str(data_path),
                    "target_column": target_override or meta.get("target_column"),
                    "task_type": meta.get("task_type"),
                    "config": meta.get("config", {}),
                    "result_path": meta.get("result_path"),
                    "result_payload": meta.get("payload", {}),
                    "selected_models": meta.get("selected_models", []),
                }
            )
        return specs

    if not data_args:
        raise ValueError("No datasets found. Provide --data or --result, or place result JSONs under --output.")

    target_overrides = expand_values(target_args if target_args else None, len(data_args))
    for data_path, target_override in zip(data_args, target_overrides):
        dataset_name = make_unique_name(Path(data_path).stem, used_names)
        specs.append(
            {
                "dataset_name": dataset_name,
                "data_path": str(data_path),
                "target_column": target_override,
                "task_type": None,
                "config": {},
                "result_path": None,
                "result_payload": {},
                "selected_models": [],
            }
        )
    return specs


def summarize_records(records, output_dir):
    if len(records) <= 1:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    rows = []
    for record in records:
        best_model_name, best_model_metrics = best_baseline(record["baseline"], record["task_type"])
        for method, model_name, metrics in [
            ("best_baseline", best_model_name, best_model_metrics),
            ("llm_direct", None, record["llm_direct"]),
            ("our_system", ",".join(record["our_system_selected"]), record["our_system"]),
        ]:
            row = {
                "dataset": record["dataset_name"],
                "data_path": record["data_path"],
                "result_path": record["result_path"],
                "task_type": record["task_type"],
                "method": method,
                "model": model_name,
                "llm_direct_n": record["llm_direct_n"],
            }
            row.update(metrics)
            rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = output_dir / f"benchmark_comparison_all_datasets_{ts}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Combined CSV saved: {csv_path}")

    avg_metric_cols = [col for col in ["mae", "rmse", "r2", "accuracy", "f1"] if col in df.columns]
    averages = df.groupby(["task_type", "method"], dropna=False)[avg_metric_cols].mean(numeric_only=True).reset_index()
    avg_csv_path = output_dir / f"benchmark_comparison_average_by_task_{ts}.csv"
    averages.to_csv(avg_csv_path, index=False, encoding="utf-8-sig")
    print(f"Average CSV saved: {avg_csv_path}")

    summary_payload = {"timestamp": ts, "dataset_count": len(records), "results": records}
    json_path = output_dir / f"benchmark_comparison_all_datasets_{ts}.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)
    print(f"Combined JSON saved: {json_path}")

    for task_type in sorted(df["task_type"].dropna().unique()):
        task_df = df[df["task_type"] == task_type].copy()
        if task_df.empty:
            continue

        metrics = metric_names(task_type)
        methods = ["best_baseline", "llm_direct", "our_system"]
        method_labels = ["Best Baseline", "LLM Direct", "Our System"]
        method_colors = [COLORS["baseline"], COLORS["llm_direct"], COLORS["ensemble"]]
        datasets = list(dict.fromkeys(task_df["dataset"].tolist()))

        fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), max(5, 0.45 * len(datasets) + 3)))
        if len(metrics) == 1:
            axes = [axes]

        x = np.arange(len(datasets))
        width = 0.22

        for ax, metric in zip(axes, metrics):
            pivot = task_df.pivot_table(index="dataset", columns="method", values=metric, aggfunc="first").reindex(
                index=datasets, columns=methods
            )
            all_vals = []
            bars_by_method = []
            for idx, (method, label, color) in enumerate(zip(methods, method_labels, method_colors)):
                vals = pivot[method].to_numpy(dtype=float)
                offsets = x + (idx - (len(methods) - 1) / 2) * width
                bars = ax.bar(offsets, vals, width, label=label, color=color, alpha=0.85, edgecolor="black")
                bars_by_method.append(bars)
                all_vals.extend([v for v in vals if not np.isnan(v)])
                for bar, val in zip(bars, vals):
                    if not np.isnan(val):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height() * 1.01,
                            f"{val:.4f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                            rotation=0,
                        )

            valid = []
            for bars, method in zip(bars_by_method, methods):
                vals = pivot[method].to_numpy(dtype=float)
                for bar, val in zip(bars, vals):
                    if not np.isnan(val):
                        valid.append((bar, val))
            if valid:
                best_bar = min(valid, key=lambda item: item[1] if lower_is_better(metric) else -item[1])[0]
                best_bar.set_edgecolor("gold")
                best_bar.set_linewidth(2.5)

            ax.set_xticks(x)
            ax.set_xticklabels(datasets, rotation=20, ha="right", fontsize=9)
            direction = "lower is better" if lower_is_better(metric) else "higher is better"
            ax.set_title(f"{metric.upper()} ({direction})", fontweight="bold")
            ax.grid(axis="y", linestyle="--", alpha=0.25)

        fig.suptitle(f"Benchmark Comparison Across Datasets - {task_type}", fontweight="bold", fontsize=14)
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=len(methods), frameon=False, bbox_to_anchor=(0.5, 1.02))
        plt.tight_layout()
        fig_path = output_dir / f"benchmark_by_dataset_{task_type}_{ts}.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Cross-dataset plot saved: {fig_path}")

        averages_by_method = task_df.groupby("method")[metrics].mean(numeric_only=True).reindex(methods)
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
        if len(metrics) == 1:
            axes = [axes]
        for ax, metric in zip(axes, metrics):
            vals = averages_by_method[metric].to_numpy(dtype=float)
            bars = ax.bar(range(len(methods)), vals, color=method_colors, alpha=0.85, edgecolor="black", width=0.55)
            _annotate_bars(ax, bars, vals, fontsize=10)
            _mark_best(bars, vals, metric)
            ax.set_xticks(range(len(methods)))
            ax.set_xticklabels(method_labels, fontsize=9)
            direction = "lower is better" if lower_is_better(metric) else "higher is better"
            ax.set_title(f"{metric.upper()} ({direction})", fontweight="bold")

        fig.suptitle(f"Average Benchmark Comparison - {task_type}", fontweight="bold", fontsize=13)
        plt.tight_layout()
        fig_path = output_dir / f"benchmark_average_{task_type}_{ts}.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Average plot saved: {fig_path}")


def save_single_dataset_json(record, output_dir):
    clean_record = {
        "timestamp": record["timestamp"],
        "dataset_name": record["dataset_name"],
        "data_path": record["data_path"],
        "result_path": record["result_path"],
        "task_type": record["task_type"],
        "baseline": record["baseline"],
        "llm_direct": record["llm_direct"],
        "llm_direct_n": record["llm_direct_n"],
        "our_system": record["our_system"],
        "our_system_selected": record["our_system_selected"],
    }
    output_path = Path(output_dir) / f"benchmark_comparison_{record['timestamp']}.json"
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(clean_record, handle, indent=2, ensure_ascii=False)
    print(f"Comparison JSON saved: {output_path}")


def evaluate_dataset(spec, args, output_dir):
    dataset_name = spec["dataset_name"]
    cfg = spec.get("config", {})

    print("\n" + "=" * 80)
    print(f"Dataset: {dataset_name}")
    print(f"Data path: {spec['data_path']}")
    if spec.get("result_path"):
        print(f"Result JSON: {spec['result_path']}")
    print("=" * 80)

    df, target_column = TabularDataLoader.load(spec["data_path"], spec.get("target_column"))
    task_type = spec.get("task_type")
    if not task_type or task_type == "auto":
        task_type = TabularDataLoader.infer_task_type(df, target_column)

    X_train, X_val, X_test, y_train, y_val, y_test = TabularDataSplitter.split(
        df,
        target_column,
        task_type,
        train_ratio=cfg.get("train_ratio", 0.6),
        val_ratio=cfg.get("val_ratio", 0.2),
        test_ratio=cfg.get("test_ratio", 0.2),
        random_seed=cfg.get("random_seed", 42),
    )
    print(f"Target: {target_column}  |  Task: {task_type}")

    final_training_scope = _extract_final_training_scope(spec.get("result_payload", {}))
    if final_training_scope == "train_val":
        X_fit = pd.concat([X_train, X_val], ignore_index=True)
        y_fit = pd.concat([y_train, y_val], ignore_index=True)
    else:
        X_fit, y_fit = X_train, y_train

    print("\n[1/3] Baseline - all models, default params...")
    print(f"  Using {final_training_scope} split for final training fairness.")
    baseline_results = run_baseline(X_fit, y_fit, X_test, y_test, task_type)

    model_path = args.model_path or cfg.get("llm_model_path")
    if not model_path:
        print("\n[2/3] Skipping LLM Direct (no model path provided)")
        llm_direct_metric = {metric: float("nan") for metric in metric_names(task_type)}
        n_llm = 0
    else:
        print(
            f"\n[2/3] LLM Direct - few-shot prediction "
            f"(n_examples={args.n_examples}, max_samples={args.max_samples})..."
        )
        from utils.llm_factory import get_llm

        llm = get_llm(
            provider="local_qwen",
            model_path=model_path,
            load_in_4bit=args.load_in_4bit,
            temperature=0.0,
        )
        llm_direct_metric, _, _ = run_llm_direct(
            X_fit,
            y_fit,
            X_test,
            y_test,
            task_type,
            llm,
            n_examples=args.n_examples,
            max_samples=args.max_samples,
        )
        n_llm = min(args.max_samples, len(X_test))

    print("\n[3/3] Our System - stored result from the real agent pipeline...")
    our_system_results = get_real_system_result(
        spec.get("result_payload", {}),
        X_train,
        y_train,
        X_test,
        y_test,
        task_type,
    )
    our_flat = {"ensemble": our_system_results["ensemble"]}

    print_table(dataset_name, baseline_results, llm_direct_metric, our_flat, task_type, n_llm)
    print(f"\nGenerating charts -> {output_dir}")
    plot_all(dataset_name, baseline_results, llm_direct_metric, our_flat, task_type, output_dir, n_llm)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    record = {
        "timestamp": ts,
        "dataset_name": dataset_name,
        "data_path": spec["data_path"],
        "result_path": spec.get("result_path"),
        "task_type": task_type,
        "baseline": {
            name: {metric: round(value, 6) for metric, value in metrics.items()}
            for name, metrics in baseline_results.items()
        },
        "llm_direct": {metric: round(value, 6) for metric, value in llm_direct_metric.items()},
        "llm_direct_n": n_llm,
        "our_system": {metric: round(value, 6) for metric, value in our_flat["ensemble"].items()},
        "our_system_selected": our_system_results.get("selected", []),
    }
    save_single_dataset_json(record, output_dir)
    return record


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result",
        action="append",
        default=None,
        help="Result JSON path or glob pattern. Repeat for multiple datasets.",
    )
    parser.add_argument(
        "--data",
        action="append",
        default=None,
        help="CSV data path. Repeat for multiple datasets. If omitted, use data_path from result JSON.",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=None,
        help="Target column override. Repeat to align with multiple datasets.",
    )
    parser.add_argument("--model_path", default=None, help="Local Qwen model path for LLM Direct.")
    parser.add_argument("--load_in_4bit", action="store_true", default=True, help="Use 4-bit quantization for LLM Direct.")
    parser.add_argument("--n_examples", type=int, default=8, help="Few-shot examples per LLM call.")
    parser.add_argument("--max_samples", type=int, default=100, help="Max test samples for LLM Direct.")
    parser.add_argument("--output", default="results_tabular")
    return parser.parse_args()


def main():
    args = parse_args()
    result_files = resolve_result_files(args.result, args.output)
    specs = build_run_specs(result_files, args.data, args.target)
    multi_dataset = len(specs) > 1

    print(f"Discovered {len(specs)} dataset(s) for benchmark comparison.")
    records = []
    for spec in specs:
        dataset_output = Path(args.output) / spec["dataset_name"] if multi_dataset else Path(args.output)
        dataset_output.mkdir(parents=True, exist_ok=True)
        record = evaluate_dataset(spec, args, dataset_output)
        records.append(record)

    summarize_records(records, args.output)
    print("\nDone!")


if __name__ == "__main__":
    main()
