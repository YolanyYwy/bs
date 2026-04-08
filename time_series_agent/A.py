#!/usr/bin/env python3
"""
Ablation study for tabular datasets.

Supports both:
1. Single-dataset mode.
2. Multi-dataset mode: repeat `--data` / `--result` or let the script scan
   `--output` recursively for `tabular_results_*.json`, then aggregate all
   dataset-level ablation results into combined CSV / JSON / average plots.
"""

import argparse
import glob
import json
import re
import sys
import warnings
from datetime import datetime
from itertools import product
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


def _best_single(model_infos, X_tv, y_tv, X_test, y_test, task_type):
    best_metrics, best_name, best_score = {}, "N/A", float("inf")
    for info in model_infos:
        fn = get_tabular_model_function(info["model"], task_type)
        try:
            preds = fn(X_tv, y_tv, X_test, info.get("hyperparameters", {}))
            metrics = compute_metrics(y_test, preds, task_type)
            score = sort_key(metrics, task_type)
            if score < best_score:
                best_score, best_metrics, best_name = score, metrics, info["model"]
        except Exception:
            pass
    return best_metrics, best_name


def run_A_full_system(X_train, y_train, X_val, y_val, X_test, y_test, task_type, k=3, final_training_scope="train_val"):
    print("  [A] Full System (val-based selection, HPO, ensemble)...")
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
                    "val_metrics": val_metrics,
                }
            )
            print(f"    {name}: val={val_metrics}  params={best_params}")
        except Exception as exc:
            print(f"    {name}: FAILED ({exc})")
    if not scored:
        raise RuntimeError("All models failed in run_A_full_system")
    scored.sort(key=lambda item: item["val_score"])
    top_k = scored[:k]
    selected_names = [item["model"] for item in top_k]
    print(f"    Top-{k} selected: {selected_names}")

    if final_training_scope == "train_val":
        X_fit = pd.concat([X_train, X_val], ignore_index=True)
        y_fit = pd.concat([y_train, y_val], ignore_index=True)
    else:
        X_fit, y_fit = X_train, y_train
    result = _run_selected_models(top_k, X_fit, y_fit, X_test, y_test, task_type)
    print(f"    ensemble: {result['ensemble']}")
    result["selected"] = selected_names
    return result


def run_B_no_analysis(X_train, y_train, X_val, y_val, X_test, y_test, task_type, k=3, seed=42, final_training_scope="train_val"):
    """
    w/o Analysis Agent: randomly select k models.
    Simulates what happens when the Analysis Agent's data-driven model selection is removed.
    """
    import random
    print("  [B] w/o Analysis Agent (random model selection, HPO, ensemble)...")

    all_models = (
        list(REGRESSION_MODEL_FUNCTIONS.keys()) if task_type == "regression"
        else list(CLASSIFICATION_MODEL_FUNCTIONS.keys())
    )
    rng = random.Random(seed)
    random_candidates = rng.sample(all_models, min(k, len(all_models)))
    print(f"    randomly selected: {random_candidates}")

    model_infos = []
    for name in random_candidates:
        best_params, val_metrics = grid_search_one(X_train, y_train, X_val, y_val, name, task_type)
        model_infos.append({"model": name, "hyperparameters": best_params, "val_metrics": val_metrics})
        print(f"    {name} best_params={best_params}  val_mae={val_metrics.get('mae', 'N/A'):.4f}")

    if final_training_scope == "train_val":
        X_fit = pd.concat([X_train, X_val], ignore_index=True)
        y_fit = pd.concat([y_train, y_val], ignore_index=True)
    else:
        X_fit, y_fit = X_train, y_train
    result = _run_selected_models(model_infos, X_fit, y_fit, X_test, y_test, task_type)
    result['selected'] = random_candidates

    # Print test metrics for each model
    print(f"    Test metrics:")
    for name in random_candidates:
        fn = get_tabular_model_function(name, task_type)
        try:
            test_preds = fn(X_fit, y_fit, X_test, model_infos[[m['model'] for m in model_infos].index(name)]['hyperparameters'])
            test_metrics = compute_metrics(y_test, test_preds, task_type)
            print(f"      {name}: test_mae={test_metrics.get('mae', 'N/A'):.4f}")
        except:
            pass
    print(f"    Ensemble: test_mae={result['ensemble'].get('mae', 'N/A'):.4f}")
    return result


def run_C_no_hpo(our_result, X_train, y_train, X_val, y_val, X_test, y_test, task_type, final_training_scope="train_val"):
    """
    C: w/o Model Agent HPO - use truly random hyperparameters (not from search space).
    This tests whether HPO provides value over completely random parameter selection.
    """
    print("  [C] w/o Parameter Optimization (LLM-selected, truly random params)...")
    summary = our_result.get("experiment_summary", {})
    selected = summary.get("selected_models", [])
    if not selected:
        model_fns = REGRESSION_MODEL_FUNCTIONS if task_type == "regression" else CLASSIFICATION_MODEL_FUNCTIONS
        selected = sorted(model_fns.keys())[:3]
    print(f"    selected models: {selected}")

    import random
    n_random_runs = 5  # Run the entire process 5 times with different random seeds

    # Define truly random parameter generation functions
    def generate_truly_random_params(model_name, seed):
        """Generate truly random parameters (not from predefined search space)"""
        random.seed(seed)
        np.random.seed(seed)

        params = {}

        if model_name == "RandomForest":
            params = {
                'n_estimators': random.randint(10, 500),
                'max_depth': random.choice([None, random.randint(1, 50)]),
                'min_samples_split': random.randint(2, 20),
                'min_samples_leaf': random.randint(1, 20)
            }
        elif model_name == "GradientBoosting":
            params = {
                'n_estimators': random.randint(10, 500),
                'learning_rate': random.uniform(0.001, 0.5),
                'max_depth': random.randint(1, 20),
                'subsample': random.uniform(0.5, 1.0)
            }
        elif model_name == "XGBoost":
            params = {
                'n_estimators': random.randint(10, 500),
                'learning_rate': random.uniform(0.001, 0.5),
                'max_depth': random.randint(1, 20),
                'subsample': random.uniform(0.5, 1.0)
            }
        elif model_name == "LightGBM":
            params = {
                'n_estimators': random.randint(10, 500),
                'learning_rate': random.uniform(0.001, 0.5),
                'max_depth': random.randint(1, 50),
                'subsample': random.uniform(0.5, 1.0)
            }
        elif model_name == "Ridge":
            params = {
                'alpha': 10 ** random.uniform(-3, 3)  # 0.001 to 1000
            }
        elif model_name == "Lasso":
            params = {
                'alpha': 10 ** random.uniform(-4, 2)  # 0.0001 to 100
            }
        elif model_name == "ElasticNet":
            params = {
                'alpha': 10 ** random.uniform(-3, 2),
                'l1_ratio': random.uniform(0.0, 1.0)
            }
        elif model_name == "SVR":
            params = {
                'C': 10 ** random.uniform(-2, 3),  # 0.01 to 1000
                'kernel': random.choice(['rbf', 'linear', 'poly']),
                'gamma': random.choice(['scale', 'auto'])
            }
        elif model_name == "MLP":
            params = {
                'hidden_layer_sizes': tuple([random.randint(10, 200) for _ in range(random.randint(1, 3))]),
                'alpha': 10 ** random.uniform(-5, 0),
                'learning_rate_init': 10 ** random.uniform(-4, -1),
                'max_iter': random.randint(100, 1000)
            }
        elif model_name == "LinearRegression":
            params = {}  # No hyperparameters
        else:
            # For other models, use empty params
            params = {}

        return params

    # Store results from each run
    all_run_results = []

    for run_idx in range(n_random_runs):
        seed = 42 + run_idx
        print(f"\n    === Random Run {run_idx+1}/{n_random_runs} (seed={seed}) ===")

        model_infos = []
        for name in selected:
            fn = get_tabular_model_function(name, task_type)

            # Generate truly random parameters
            random_params = generate_truly_random_params(name, seed + hash(name) % 1000)

            if random_params:
                print(f"      {name}: random_params={random_params}")
            else:
                print(f"      {name}: no hyperparameters, using defaults")

            # Evaluate on validation set
            try:
                val_preds = fn(X_train, y_train, X_val, random_params)
                val_metrics = compute_metrics(y_val, val_preds, task_type)
                model_infos.append({"model": name, "hyperparameters": random_params, "val_metrics": val_metrics})
                print(f"      {name}: val_mae={val_metrics.get('mae', 'N/A'):.4f}")
            except Exception as e:
                print(f"      {name}: FAILED with random params ({e}), trying defaults")
                # If random params fail, use defaults
                val_preds = fn(X_train, y_train, X_val, {})
                val_metrics = compute_metrics(y_val, val_preds, task_type)
                model_infos.append({"model": name, "hyperparameters": {}, "val_metrics": val_metrics})
                print(f"      {name}: val_mae={val_metrics.get('mae', 'N/A'):.4f} (defaults)")

        # Train on full training set and evaluate on test
        if final_training_scope == "train_val":
            X_fit = pd.concat([X_train, X_val], ignore_index=True)
            y_fit = pd.concat([y_train, y_val], ignore_index=True)
        else:
            X_fit, y_fit = X_train, y_train

        # Get predictions and metrics for this run
        run_result = _run_selected_models(model_infos, X_fit, y_fit, X_test, y_test, task_type)
        all_run_results.append(run_result)

        # Print results for this run
        print(f"      Run {run_idx+1} ensemble test_mae: {run_result['ensemble'].get('mae', 'N/A'):.4f}")

    # Calculate average metrics across all runs
    print(f"\n    === Averaging results over {n_random_runs} runs ===")

    # Average ensemble metrics
    ensemble_maes = [r['ensemble'].get('mae', float('inf')) for r in all_run_results]
    ensemble_rmses = [r['ensemble'].get('rmse', float('inf')) for r in all_run_results]
    ensemble_r2s = [r['ensemble'].get('r2', 0.0) for r in all_run_results]

    avg_ensemble_metrics = {
        'mae': np.mean(ensemble_maes),
        'rmse': np.mean(ensemble_rmses),
        'r2': np.mean(ensemble_r2s),
        'mae_std': np.std(ensemble_maes),
        'rmse_std': np.std(ensemble_rmses),
        'r2_std': np.std(ensemble_r2s)
    }

    print(f"    Ensemble: test_mae={avg_ensemble_metrics['mae']:.4f}±{avg_ensemble_metrics['mae_std']:.4f}")
    print(f"              test_rmse={avg_ensemble_metrics['rmse']:.4f}±{avg_ensemble_metrics['rmse_std']:.4f}")
    print(f"              test_r2={avg_ensemble_metrics['r2']:.4f}±{avg_ensemble_metrics['r2_std']:.4f}")

    # Average best single model metrics
    best_single_maes = [r['best_single'].get('mae', float('inf')) for r in all_run_results]
    avg_best_single_metrics = {
        'mae': np.mean(best_single_maes),
        'rmse': np.mean([r['best_single'].get('rmse', float('inf')) for r in all_run_results]),
        'r2': np.mean([r['best_single'].get('r2', 0.0) for r in all_run_results])
    }

    # Return averaged results
    result = {
        'ensemble': avg_ensemble_metrics,
        'best_single': avg_best_single_metrics,
        'best_single_name': all_run_results[0]['best_single_name'] if all_run_results else 'Unknown',
        'all_runs': all_run_results  # Keep individual run results for reference
    }

    return result


def run_D_no_preprocess(raw_df, target_col, our_result, task_type, cfg, final_training_scope="train_val"):
    print("  [D] w/o Data Preprocessing (raw data, HPO, ensemble)...")
    X_train_r, X_val_r, X_test_r, y_train_r, y_val_r, y_test_r = TabularDataSplitter.split(
        raw_df,
        target_col,
        task_type,
        train_ratio=cfg.get("train_ratio", 0.6),
        val_ratio=cfg.get("val_ratio", 0.2),
        test_ratio=cfg.get("test_ratio", 0.2),
        random_seed=cfg.get("random_seed", 42),
    )
    X_train_r = X_train_r.fillna(0)
    X_val_r = X_val_r.fillna(0)
    X_test_r = X_test_r.fillna(0)
    if final_training_scope == "train_val":
        X_fit_r = pd.concat([X_train_r, X_val_r], ignore_index=True)
        y_fit_r = pd.concat([y_train_r, y_val_r], ignore_index=True)
    else:
        X_fit_r, y_fit_r = X_train_r, y_train_r

    summary = our_result.get("experiment_summary", {})
    selected = summary.get("selected_models", [])
    if not selected:
        model_fns = REGRESSION_MODEL_FUNCTIONS if task_type == "regression" else CLASSIFICATION_MODEL_FUNCTIONS
        selected = sorted(model_fns.keys())[:3]
    print(f"    using models: {selected}")

    model_infos = []
    for name in selected:
        best_params, val_metrics = grid_search_one(X_train_r, y_train_r, X_val_r, y_val_r, name, task_type)
        model_infos.append({"model": name, "hyperparameters": best_params, "val_metrics": val_metrics})
        print(f"    {name} best_params={best_params}  val_mae={val_metrics.get('mae', 'N/A'):.4f}")
    result = _run_selected_models(model_infos, X_fit_r, y_fit_r, X_test_r, y_test_r, task_type)

    # Print test metrics for each model
    print(f"    Test metrics:")
    for name in selected:
        fn = get_tabular_model_function(name, task_type)
        try:
            test_preds = fn(X_fit_r, y_fit_r, X_test_r, model_infos[[m['model'] for m in model_infos].index(name)]['hyperparameters'])
            test_metrics = compute_metrics(y_test_r, test_preds, task_type)
            print(f"      {name}: test_mae={test_metrics.get('mae', 'N/A'):.4f}")
        except:
            pass
    print(f"    Ensemble: test_mae={result['ensemble'].get('mae', 'N/A'):.4f}")
    return result


def run_E_no_ensemble(X_train, y_train, X_val, y_val, X_test, y_test, task_type, k=3, final_training_scope="train_val"):
    """
    w/o Predict Agent (Ensemble): Use best single model only.
    This shows the value of ensemble over single model.
    """
    print("  [E] w/o Ensemble (best single model only)...")

    # Run full pipeline to get top-k models
    model_fns = REGRESSION_MODEL_FUNCTIONS if task_type == "regression" else CLASSIFICATION_MODEL_FUNCTIONS
    scored = []
    for name in model_fns:
        try:
            best_params, val_metrics = grid_search_one(X_train, y_train, X_val, y_val, name, task_type)
            scored.append({
                "model": name,
                "hyperparameters": best_params,
                "val_score": sort_key(val_metrics, task_type),
                "val_metrics": val_metrics,
            })
        except Exception:
            pass

    if not scored:
        raise RuntimeError("All models failed in run_E_no_ensemble")

    scored.sort(key=lambda item: item["val_score"])
    best_model = scored[0]  # ONLY use the best single model
    print(f"    best single model: {best_model['model']}")

    # Train on train+val, predict on test
    if final_training_scope == "train_val":
        X_fit = pd.concat([X_train, X_val], ignore_index=True)
        y_fit = pd.concat([y_train, y_val], ignore_index=True)
    else:
        X_fit, y_fit = X_train, y_train

    fn = get_tabular_model_function(best_model['model'], task_type)
    preds = fn(X_fit, y_fit, X_test, best_model['hyperparameters'])
    metrics = compute_metrics(y_test, preds, task_type)

    print(f"    single model metrics: {metrics}")

    return {
        'ensemble': metrics,  # use same key for consistency
        'best_single': metrics,
        'best_single_name': best_model['model'],
        'selected': [best_model['model']],
    }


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


def _run_selected_models(model_infos, X_fit, y_fit, X_test, y_test, task_type):
    preds_by_model = {}
    for info in model_infos:
        try:
            fn = get_tabular_model_function(info["model"], task_type)
            preds_by_model[info["model"]] = np.array(fn(X_fit, y_fit, X_test, info.get("hyperparameters", {})))
        except Exception as exc:
            print(f"    replay skip {info['model']}: {exc}")

    if not preds_by_model:
        raise RuntimeError("Failed to run selected models")

    ensemble_preds = _ensemble_with_val_weights(preds_by_model, model_infos, task_type)
    ensemble_metrics = compute_metrics(y_test, ensemble_preds, task_type)

    best_metrics = {}
    best_name = "N/A"
    best_score = float("inf")
    for info in model_infos:
        model_name = info["model"]
        preds = preds_by_model.get(model_name)
        if preds is None:
            continue
        metrics = compute_metrics(y_test, preds, task_type)
        score = sort_key(metrics, task_type)
        if score < best_score:
            best_score, best_metrics, best_name = score, metrics, model_name

    return {"ensemble": ensemble_metrics, "best_single": best_metrics, "best_single_name": best_name}


def run_A_real_system(our_result, X_train, y_train, X_val, y_val, X_fit, y_fit, X_test, y_test, task_type):
    print("  [A] Full System (real stored agent result)...")
    summary = our_result.get("experiment_summary", {}) if our_result else {}
    stored_metrics = _extract_test_metrics(our_result)
    selected = summary.get("selected_models", []) or []

    if stored_metrics.get("ensemble"):
        ensemble_metrics = stored_metrics.get("ensemble", {})
        best_name = "N/A"
        best_metrics = {}
        best_score = float("inf")
        for model_name in selected:
            metrics = stored_metrics.get(model_name, {})
            if not metrics:
                continue
            score = sort_key(metrics, task_type)
            if score < best_score:
                best_score, best_metrics, best_name = score, metrics, model_name
        print(f"    using stored test metrics; selected={selected}")
        return {
            "ensemble": ensemble_metrics,
            "best_single": best_metrics,
            "best_single_name": best_name,
            "selected": selected,
        }

    model_infos = _build_selected_model_infos(summary)
    if model_infos:
        print("    stored ensemble metrics missing, replaying selected models from result JSON.")
        replayed = _run_selected_models(model_infos, X_fit, y_fit, X_test, y_test, task_type)
        replayed["selected"] = [info["model"] for info in model_infos]
        return replayed

    print("    missing stored system metadata, fallback to surrogate full-system run.")
    return run_A_full_system(X_train, y_train, X_val, y_val, X_test, y_test, task_type, k=3, final_training_scope="train_val")


ABLATION_LABELS = {
    "A": "A: Full System",
    "B": "B: w/o Analysis Agent\n(random selection)",
    "C": "C: w/o Model Agent (HPO)\n(random params)",
    "D": "D: w/o Preprocess Agent",
}

ABLATION_COLORS = {
    "A": "#2E86AB",  # blue
    "B": "#F18F01",  # orange
    "C": "#C73E1D",  # red
    "D": "#44BBA4",  # green
}


def _get_val(result_dict, metric):
    ens = result_dict.get("ensemble", {})
    if ens and metric in ens:
        return ens[metric]
    return result_dict.get("best_single", {}).get(metric, float("nan"))


def plot_ablation(dataset_name, ablation_results, task_type, output_dir):
    metrics = metric_names(task_type)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = [group for group in ["A", "B", "C", "D"] if group in ablation_results]
    labels = [ABLATION_LABELS[group] for group in groups]
    colors = [ABLATION_COLORS[group] for group in groups]

    fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]
    for ax, metric in zip(axes, metrics):
        vals = [_get_val(ablation_results[group], metric) for group in groups]
        bars = ax.bar(range(len(groups)), vals, color=colors, alpha=0.85, edgecolor="black", width=0.55)
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.01,
                    f"{val:.4f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
        direction = "lower is better" if lower_is_better(metric) else "higher is better"
        ax.set_title(f"{metric.upper()} ({direction})", fontweight="bold")
        valid = [(i, v) for i, v in enumerate(vals) if not np.isnan(v)]
        if valid:
            best_i = min(valid, key=lambda item: item[1] if lower_is_better(metric) else -item[1])[0]
            bars[best_i].set_edgecolor("gold")
            bars[best_i].set_linewidth(2.5)
    fig.suptitle(f"Ablation Study - {dataset_name}", fontweight="bold", fontsize=13)
    plt.tight_layout()
    p = output_dir / "ablation_metrics.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {p}")

    pm = primary_metric(task_type)
    base_val = _get_val(ablation_results.get("A", {}), pm)
    if not np.isnan(base_val) and base_val != 0:
        comp_groups = [group for group in groups if group != "A"]
        comp_labels = [ABLATION_LABELS[group] for group in comp_groups]
        deltas = []
        for group in comp_groups:
            value = _get_val(ablation_results[group], pm)
            if np.isnan(value):
                deltas.append(float("nan"))
            elif lower_is_better(pm):
                deltas.append((value - base_val) / abs(base_val) * 100)
            else:
                deltas.append((base_val - value) / abs(base_val) * 100)

        bar_colors = ["#2ca02c" if (not np.isnan(delta) and delta > 0) else "#d62728" for delta in deltas]
        fig, ax = plt.subplots(figsize=(7, 5))
        bars = ax.bar(range(len(comp_groups)), deltas, color=bar_colors, alpha=0.82, edgecolor="black", width=0.5)
        ax.axhline(0, color="black", linewidth=1.2)
        max_abs = max((abs(delta) for delta in deltas if not np.isnan(delta)), default=1)
        for bar, val in zip(bars, deltas):
            if not np.isnan(val):
                offset = max_abs * 0.05
                ypos = bar.get_height() + offset if val >= 0 else bar.get_height() - offset * 3
                ax.text(bar.get_x() + bar.get_width() / 2, ypos, f"{val:+.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_xticks(range(len(comp_groups)))
        ax.set_xticklabels(comp_labels, fontsize=10)
        ax.set_ylabel(f"Performance Change vs Full System (%) [{pm.upper()}]")
        ax.set_title("Contribution of Each Component", fontweight="bold")
        plt.tight_layout()
        p = output_dir / "ablation_degradation.png"
        fig.savefig(p, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {p}")

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(groups))
    width = 0.35
    ens_vals = [_get_val(ablation_results[group], pm) for group in groups]
    single_vals = [ablation_results[group].get("best_single", {}).get(pm, float("nan")) for group in groups]
    b1 = ax.bar(x - width / 2, ens_vals, width, label="Ensemble", color="#5B9BD5", alpha=0.85, edgecolor="black")
    b2 = ax.bar(x + width / 2, single_vals, width, label="Best Single", color="#ED7D31", alpha=0.85, edgecolor="black")
    for bar, val in zip(list(b1) + list(b2), ens_vals + single_vals):
        if not np.isnan(val):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01, f"{val:.4f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9, rotation=15, ha="right")
    direction = "lower is better" if lower_is_better(pm) else "higher is better"
    ax.set_ylabel(f"{pm.upper()} ({direction})")
    ax.set_title("Ensemble vs Best Single", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    p = output_dir / "ablation_ensemble_vs_single.png"
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {p}")


def print_table(dataset_name, ablation_results, task_type):
    metrics = metric_names(task_type)
    pm = primary_metric(task_type)
    col_w, name_w = 10, 30
    sep = "=" * (name_w + (col_w + 2) * len(metrics))
    print(f"\nDataset: {dataset_name}")
    print(sep)
    print("ABLATION STUDY RESULTS")
    print(sep)
    header = f"{'Experiment':<{name_w}}"
    for metric in metrics:
        header += f"  {metric.upper():>{col_w}}"
    print(header)
    print("-" * len(sep))
    best_score = float("inf") if lower_is_better(pm) else -float("inf")
    best_group = None
    for group in ["A", "B", "C", "D"]:
        if group not in ablation_results:
            continue
        label = ABLATION_LABELS[group]
        row = f"{label:<{name_w}}"
        for metric in metrics:
            value = _get_val(ablation_results[group], metric)
            row += f"  {value:>{col_w}.4f}" if not np.isnan(value) else f"  {'---':>{col_w}}"
        print(row)
        primary_value = _get_val(ablation_results[group], pm)
        if not np.isnan(primary_value):
            if (lower_is_better(pm) and primary_value < best_score) or (not lower_is_better(pm) and primary_value > best_score):
                best_score, best_group = primary_value, group
    print(sep)
    if best_group:
        print(f"Best: {ABLATION_LABELS[best_group]} ({pm.upper()}={best_score:.4f})")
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


def build_run_specs(result_files, data_args=None, train_args=None, val_args=None, test_args=None, target_args=None):
    data_args = data_args or []
    train_args = train_args or []
    val_args = val_args or []
    test_args = test_args or []
    target_args = target_args or []
    specs = []
    used_names = set()

    # Determine mode: pre-split or single-file
    is_pre_split = bool(train_args and val_args and test_args)

    if result_files:
        metadata_list = [load_result_metadata(path) for path in result_files]

        if is_pre_split:
            # Pre-split mode
            train_paths = expand_values(train_args, len(metadata_list))
            val_paths = expand_values(val_args, len(metadata_list))
            test_paths = expand_values(test_args, len(metadata_list))
            target_overrides = expand_values(target_args if target_args else None, len(metadata_list))

            for meta, train_path, val_path, test_path, target_override in zip(
                metadata_list, train_paths, val_paths, test_paths, target_overrides
            ):
                dataset_name = make_unique_name(meta.get("dataset_name") or Path(train_path).stem, used_names)
                specs.append({
                    "dataset_name": dataset_name,
                    "mode": "pre_split",
                    "train_path": str(train_path),
                    "val_path": str(val_path),
                    "test_path": str(test_path),
                    "data_path": str(train_path),  # For compatibility
                    "target_column": target_override or meta.get("target_column"),
                    "task_type": meta.get("task_type"),
                    "config": meta.get("config", {}),
                    "result_path": meta.get("result_path"),
                    "result_payload": meta.get("payload", {}),
                    "selected_models": meta.get("selected_models", []),
                })
        else:
            # Single-file mode
            if data_args:
                data_paths = expand_values(data_args, len(metadata_list))
            else:
                data_paths = [meta.get("data_path") for meta in metadata_list]
            target_overrides = expand_values(target_args if target_args else None, len(metadata_list))

            for meta, data_path, target_override in zip(metadata_list, data_paths, target_overrides):
                if not data_path:
                    raise ValueError(f"Missing data path for result: {meta.get('result_path')}")
                dataset_name = make_unique_name(meta.get("dataset_name") or Path(data_path).stem, used_names)
                specs.append({
                    "dataset_name": dataset_name,
                    "mode": "single_file",
                    "data_path": str(data_path),
                    "target_column": target_override or meta.get("target_column"),
                    "task_type": meta.get("task_type"),
                    "config": meta.get("config", {}),
                    "result_path": meta.get("result_path"),
                    "result_payload": meta.get("payload", {}),
                    "selected_models": meta.get("selected_models", []),
                })
        return specs

    # No result files, build specs from data args
    if is_pre_split:
        if len(train_args) != len(val_args) or len(train_args) != len(test_args):
            raise ValueError("--train, --val, and --test must have the same number of arguments")
        target_overrides = expand_values(target_args if target_args else None, len(train_args))

        for train_path, val_path, test_path, target_override in zip(train_args, val_args, test_args, target_overrides):
            dataset_name = make_unique_name(Path(train_path).stem, used_names)
            specs.append({
                "dataset_name": dataset_name,
                "mode": "pre_split",
                "train_path": str(train_path),
                "val_path": str(val_path),
                "test_path": str(test_path),
                "data_path": str(train_path),  # For compatibility
                "target_column": target_override,
                "task_type": None,
                "config": {},
                "result_path": None,
                "result_payload": {},
                "selected_models": [],
            })
    elif data_args:
        target_overrides = expand_values(target_args if target_args else None, len(data_args))
        for data_path, target_override in zip(data_args, target_overrides):
            dataset_name = make_unique_name(Path(data_path).stem, used_names)
            specs.append({
                "dataset_name": dataset_name,
                "mode": "single_file",
                "data_path": str(data_path),
                "target_column": target_override,
                "task_type": None,
                "config": {},
                "result_path": None,
                "result_payload": {},
                "selected_models": [],
            })
    else:
        raise ValueError("No datasets found. Provide --data or --train/--val/--test, or --result.")
    return specs


def save_single_dataset_json(record, output_dir):
    path = Path(output_dir) / f"ablation_results_{record['timestamp']}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    print(f"JSON saved: {path}")


def summarize_records(records, output_dir):
    if len(records) <= 1:
        return

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    rows = []
    for record in records:
        for group in ["A", "B", "C", "D"]:
            if group not in record["results"]:
                continue
            row = {
                "dataset": record["dataset_name"],
                "data_path": record["data_path"],
                "result_path": record["result_path"],
                "task_type": record["task_type"],
                "group": group,
                "best_single_name": record["results"][group].get("best_single_name"),
            }
            row.update(record["results"][group].get("ensemble", {}))
            rows.append(row)

    df = pd.DataFrame(rows)
    csv_path = output_dir / f"ablation_all_datasets_{ts}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"Combined CSV saved: {csv_path}")

    avg_metric_cols = [col for col in ["mae", "rmse", "r2", "accuracy", "f1"] if col in df.columns]
    averages = df.groupby(["task_type", "group"], dropna=False)[avg_metric_cols].mean(numeric_only=True).reset_index()
    avg_csv_path = output_dir / f"ablation_average_by_task_{ts}.csv"
    averages.to_csv(avg_csv_path, index=False, encoding="utf-8-sig")
    print(f"Average CSV saved: {avg_csv_path}")

    summary_payload = {"timestamp": ts, "dataset_count": len(records), "results": records}
    json_path = output_dir / f"ablation_all_datasets_{ts}.json"
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2, ensure_ascii=False)
    print(f"Combined JSON saved: {json_path}")

    for task_type in sorted(df["task_type"].dropna().unique()):
        task_df = df[df["task_type"] == task_type].copy()
        if task_df.empty:
            continue
        metrics = metric_names(task_type)
        groups = ["A", "B", "C", "D"]
        datasets = list(dict.fromkeys(task_df["dataset"].tolist()))

        fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), max(5, 0.45 * len(datasets) + 3)))
        if len(metrics) == 1:
            axes = [axes]

        x = np.arange(len(datasets))
        width = 0.18

        for ax, metric in zip(axes, metrics):
            pivot = task_df.pivot_table(index="dataset", columns="group", values=metric, aggfunc="first").reindex(
                index=datasets, columns=groups
            )
            bars_by_group = []
            for idx, group in enumerate(groups):
                vals = pivot[group].to_numpy(dtype=float)
                offsets = x + (idx - (len(groups) - 1) / 2) * width
                bars = ax.bar(
                    offsets,
                    vals,
                    width,
                    label=ABLATION_LABELS[group],
                    color=ABLATION_COLORS[group],
                    alpha=0.85,
                    edgecolor="black",
                )
                bars_by_group.append(bars)
                for bar, val in zip(bars, vals):
                    if not np.isnan(val):
                        ax.text(
                            bar.get_x() + bar.get_width() / 2,
                            bar.get_height() * 1.01,
                            f"{val:.4f}",
                            ha="center",
                            va="bottom",
                            fontsize=8,
                        )

            valid = []
            for bars, group in zip(bars_by_group, groups):
                vals = pivot[group].to_numpy(dtype=float)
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

        fig.suptitle(f"Ablation Study Across Datasets - {task_type}", fontweight="bold", fontsize=14)
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))
        plt.tight_layout()
        fig_path = output_dir / f"ablation_by_dataset_{task_type}_{ts}.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Cross-dataset plot saved: {fig_path}")

        averages_by_group = task_df.groupby("group")[metrics].mean(numeric_only=True).reindex(groups)
        fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))
        if len(metrics) == 1:
            axes = [axes]
        for ax, metric in zip(axes, metrics):
            vals = averages_by_group[metric].to_numpy(dtype=float)
            bars = ax.bar(
                range(len(groups)),
                vals,
                color=[ABLATION_COLORS[group] for group in groups],
                alpha=0.85,
                edgecolor="black",
                width=0.55,
            )
            for bar, val in zip(bars, vals):
                if not np.isnan(val):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01, f"{val:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
            valid = [(i, v) for i, v in enumerate(vals) if not np.isnan(v)]
            if valid:
                best_i = min(valid, key=lambda item: item[1] if lower_is_better(metric) else -item[1])[0]
                bars[best_i].set_edgecolor("gold")
                bars[best_i].set_linewidth(2.5)
            ax.set_xticks(range(len(groups)))
            ax.set_xticklabels([ABLATION_LABELS[group] for group in groups], rotation=15, ha="right", fontsize=9)
            direction = "lower is better" if lower_is_better(metric) else "higher is better"
            ax.set_title(f"{metric.upper()} ({direction})", fontweight="bold")

        fig.suptitle(f"Average Ablation Study - {task_type}", fontweight="bold", fontsize=13)
        plt.tight_layout()
        fig_path = output_dir / f"ablation_average_{task_type}_{ts}.png"
        fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"Average plot saved: {fig_path}")


def evaluate_dataset(spec, args, output_dir, skip_groups):
    dataset_name = spec["dataset_name"]
    cfg = spec.get("config", {})
    our_result = spec.get("result_payload", {})
    mode = spec.get("mode", "single_file")

    print("\n" + "=" * 80)
    print(f"Dataset: {dataset_name}")
    if mode == "pre_split":
        print(f"Train: {spec['train_path']}")
        print(f"Val:   {spec['val_path']}")
        print(f"Test:  {spec['test_path']}")
    else:
        print(f"Data path: {spec['data_path']}")
    if spec.get("result_path"):
        print(f"Result JSON: {spec['result_path']}")
    print("=" * 80)

    target = spec.get("target_column")

    if mode == "pre_split":
        # Load pre-split data
        df_train, target = TabularDataLoader.load(spec["train_path"], target)
        df_val, _ = TabularDataLoader.load(spec["val_path"], target)
        df_test, _ = TabularDataLoader.load(spec["test_path"], target)

        task_type = spec.get("task_type")
        if not task_type or task_type == "auto":
            task_type = TabularDataLoader.infer_task_type(df_train, target)

        X_train = df_train.drop(columns=[target])
        y_train = df_train[target]
        X_val = df_val.drop(columns=[target])
        y_val = df_val[target]
        X_test = df_test.drop(columns=[target])
        y_test = df_test[target]

        raw_df = df_train  # For D group

        print(f"Data (pre-split): target={target}  task={task_type}")
        print(f"  Train: {df_train.shape}")
        print(f"  Val:   {df_val.shape}")
        print(f"  Test:  {df_test.shape}")
    else:
        # Single-file mode (auto-split)
        raw_df, target = TabularDataLoader.load(spec["data_path"], target)
        task_type = spec.get("task_type")
        if not task_type or task_type == "auto":
            task_type = TabularDataLoader.infer_task_type(raw_df, target)

        print(f"Data: {raw_df.shape}  target={target}  task={task_type}")
        X_train, X_val, X_test, y_train, y_val, y_test = TabularDataSplitter.split(
            raw_df,
            target,
            task_type,
            train_ratio=cfg.get("train_ratio", 0.6),
            val_ratio=cfg.get("val_ratio", 0.2),
            test_ratio=cfg.get("test_ratio", 0.2),
            random_seed=cfg.get("random_seed", 42),
        )

    final_training_scope = _extract_final_training_scope(our_result)
    if final_training_scope == "train_val":
        X_fit = pd.concat([X_train, X_val], ignore_index=True)
        y_fit = pd.concat([y_train, y_val], ignore_index=True)
    else:
        X_fit, y_fit = X_train, y_train

    ablation_results = {}
    k = len(spec.get("selected_models", [])) or 3

    if "A" not in skip_groups:
        print("\n[A] Full System")
        ablation_results["A"] = run_A_real_system(our_result, X_train, y_train, X_val, y_val, X_fit, y_fit, X_test, y_test, task_type)
    if "B" not in skip_groups:
        print("\n[B] w/o Data Analysis")
        ablation_results["B"] = run_B_no_analysis(
            X_train, y_train, X_val, y_val, X_test, y_test, task_type, k=k, seed=args.seed,
            final_training_scope=final_training_scope
        )
    if "C" not in skip_groups:
        print("\n[C] w/o Parameter Optimization")
        ablation_results["C"] = run_C_no_hpo(
            our_result, X_train, y_train, X_val, y_val, X_test, y_test, task_type,
            final_training_scope=final_training_scope
        )
    if "D" not in skip_groups:
        print("\n[D] w/o Data Preprocessing")
        ablation_results["D"] = run_D_no_preprocess(raw_df, target, our_result, task_type, cfg, final_training_scope=final_training_scope)

    print_table(dataset_name, ablation_results, task_type)
    plot_ablation(dataset_name, ablation_results, task_type, output_dir)

    record = {
        "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "dataset_name": dataset_name,
        "data_path": spec["data_path"],
        "result_path": spec.get("result_path"),
        "task_type": task_type,
        "results": ablation_results,
    }
    save_single_dataset_json(record, output_dir)
    return record


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        action="append",
        default=None,
        help="CSV data path (single file, will be auto-split). Repeat for multiple datasets.",
    )
    parser.add_argument(
        "--train",
        action="append",
        default=None,
        help="Training CSV path (pre-split mode). Repeat for multiple datasets.",
    )
    parser.add_argument(
        "--val",
        action="append",
        default=None,
        help="Validation CSV path (pre-split mode). Repeat for multiple datasets.",
    )
    parser.add_argument(
        "--test",
        action="append",
        default=None,
        help="Test CSV path (pre-split mode). Repeat for multiple datasets.",
    )
    parser.add_argument(
        "--result",
        action="append",
        default=None,
        help="Result JSON path or glob pattern. Repeat for multiple datasets.",
    )
    parser.add_argument(
        "--target",
        action="append",
        default=None,
        help="Target column override. Repeat to align with multiple datasets.",
    )
    parser.add_argument("--output", default="results_ablation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip", default="", help="Comma-separated groups to skip, e.g. B,D")
    return parser.parse_args()


def main():
    args = parse_args()
    skip_groups = {item.strip().upper() for item in args.skip.split(",") if item.strip()}
    result_files = resolve_result_files(args.result, "results_tabular")
    specs = build_run_specs(result_files, args.data, args.train, args.val, args.test, args.target)
    multi_dataset = len(specs) > 1

    print(f"Discovered {len(specs)} dataset(s) for ablation study.")
    records = []
    for spec in specs:
        dataset_output = Path(args.output) / spec["dataset_name"] if multi_dataset else Path(args.output)
        dataset_output.mkdir(parents=True, exist_ok=True)
        record = evaluate_dataset(spec, args, dataset_output, skip_groups)
        records.append(record)

    summarize_records(records, args.output)
    print("\nDone!")


if __name__ == "__main__":
    main()
