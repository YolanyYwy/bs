#!/usr/bin/env python3
"""
Quick test script to verify improvements.
Compares old vs new system on a single dataset.
Uses CV-based HPO to avoid validation set overfitting.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.tabular_data_utils import TabularDataLoader, TabularDataSplitter
from utils.tabular_model_library import get_tabular_model_function
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')


def compute_metrics(y_true, y_pred, task_type='regression'):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {'mae': mae, 'rmse': rmse, 'r2': r2}


def cv_score(X, y, model_name, params, cv=5):
    """Cross-validated MAE score (lower is better)."""
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    try:
        if model_name == 'RandomForest':
            m = RandomForestRegressor(random_state=42, **{k: v for k, v in params.items()
                                                          if k in ['n_estimators','max_depth','min_samples_split','min_samples_leaf','max_features']})
        elif model_name == 'GradientBoosting':
            m = GradientBoostingRegressor(random_state=42, **{k: v for k, v in params.items()
                                                               if k in ['n_estimators','learning_rate','max_depth','subsample','min_samples_split']})
        elif model_name == 'XGBoost':
            from xgboost import XGBRegressor
            m = XGBRegressor(random_state=42, verbosity=0, **{k: v for k, v in params.items()
                                                               if k in ['n_estimators','learning_rate','max_depth','subsample','colsample_bytree','reg_alpha','reg_lambda']})
        else:
            return float('inf')
        scores = cross_val_score(m, X, y, cv=cv, scoring='neg_mean_absolute_error', n_jobs=-1)
        return -scores.mean()
    except Exception:
        return float('inf')


def test_old_system(X_train, y_train, X_val, y_val, X_test, y_test):
    """Old system: simple average ensemble, default params, train on train+val."""
    print("\n=== OLD SYSTEM (default params, simple avg) ===")
    models = ['RandomForest', 'GradientBoosting', 'XGBoost']
    X_tv = pd.concat([X_train, X_val], ignore_index=True)
    y_tv = pd.concat([y_train, y_val], ignore_index=True)
    predictions = []
    for model_name in models:
        fn = get_tabular_model_function(model_name, 'regression')
        preds = fn(X_tv, y_tv, X_test, {})
        predictions.append(np.array(preds))
        m = compute_metrics(y_test, preds)
        print(f"  {model_name}: MAE={m['mae']:.4f}")
    ensemble_preds = np.mean(np.stack(predictions), axis=0)
    metrics = compute_metrics(y_test, ensemble_preds)
    print(f"  Ensemble: MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  R²={metrics['r2']:.4f}")
    return metrics


def test_new_system(X_train, y_train, X_val, y_val, X_test, y_test, feature_types):
    """New system: feature engineering + CV-based HPO + weighted ensemble."""
    print("\n=== NEW SYSTEM (feature eng + CV-HPO + weighted) ===")

    # 1. Feature engineering (fit on train only)
    print("  [1/3] Feature engineering...")
    try:
        from utils.feature_engineering import engineer_features
        X_train_eng, X_val_eng, X_test_eng = engineer_features(
            X_train, y_train, X_val, X_test, feature_types, 'regression',
            config={'enable_polynomial': False,   # disable poly — too many features
                    'enable_scaling': True,
                    'enable_selection': True}
        )
        print(f"    Features: {X_train.shape[1]} → {X_train_eng.shape[1]}")
    except Exception as e:
        print(f"    Feature engineering failed: {e}")
        X_train_eng, X_val_eng, X_test_eng = X_train, X_val, X_test

    # 2. CV-based HPO on train+val (avoids val overfitting)
    print("  [2/3] CV-based HPO (5-fold on train+val)...")
    from utils.enhanced_hp_search import ENHANCED_HP_SPACE
    from itertools import product as iproduct
    import random

    X_tv = pd.concat([X_train_eng, X_val_eng], ignore_index=True)
    y_tv = pd.concat([y_train, y_val], ignore_index=True)

    models = ['RandomForest', 'GradientBoosting', 'XGBoost']
    model_infos = []

    for model_name in models:
        space = ENHANCED_HP_SPACE['regression'].get(model_name, {})
        if space:
            param_names = list(space.keys())
            param_vals = [v if isinstance(v, list) else [v] for v in space.values()]
            all_combos = list(iproduct(*param_vals))
            rng = random.Random(42)
            combos = rng.sample(all_combos, min(30, len(all_combos)))  # 30 combos with CV
        else:
            combos = [()]
            param_names = []

        best_params, best_score = {}, float('inf')
        for combo in combos:
            params = dict(zip(param_names, combo)) if param_names else {}
            score = cv_score(X_tv, y_tv, model_name, params, cv=5)
            if score < best_score:
                best_score, best_params = score, params

        model_infos.append({'model': model_name, 'hyperparameters': best_params, 'cv_mae': best_score})
        print(f"    {model_name}: cv_MAE={best_score:.4f}  params={best_params}")

    # 3. Train on train+val, weighted ensemble on test
    print("  [3/3] Weighted ensemble (inverse-error)...")
    predictions = {}
    for info in model_infos:
        fn = get_tabular_model_function(info['model'], 'regression')
        preds = fn(X_tv, y_tv, X_test_eng, info['hyperparameters'])
        predictions[info['model']] = np.array(preds)

    # Weight by CV score (more reliable than single val)
    cv_errors = [info['cv_mae'] for info in model_infos]
    inv = [1.0 / max(e, 1e-9) for e in cv_errors]
    weights = [ie / sum(inv) for ie in inv]
    print(f"    Weights: {dict(zip(predictions.keys(), [round(w,3) for w in weights]))}")

    preds_matrix = np.stack(list(predictions.values()), axis=0)
    ensemble_preds = np.average(preds_matrix, axis=0, weights=weights)
    metrics = compute_metrics(y_test, ensemble_preds)
    print(f"  Ensemble: MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  R²={metrics['r2']:.4f}")
    return metrics


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else 'dataset/PHM2016_4A_train.csv'
    print(f"Loading data: {data_path}")
    df, target_col = TabularDataLoader.load(data_path, target_column=None)
    print(f"  Shape: {df.shape}, Target: {target_col}")

    feature_types = TabularDataLoader.infer_feature_types(df, target_col)
    X_train, X_val, X_test, y_train, y_val, y_test = TabularDataSplitter.split(
        df, target_col, 'regression',
        train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_seed=42
    )
    print(f"  Split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    old = test_old_system(X_train, y_train, X_val, y_val, X_test, y_test)
    new = test_new_system(X_train, y_train, X_val, y_val, X_test, y_test, feature_types)

    print("\n=== COMPARISON ===")
    for metric in ['mae', 'rmse', 'r2']:
        delta = (old[metric] - new[metric]) / abs(old[metric]) * 100
        if metric == 'r2':
            delta = -delta  # higher is better
        arrow = '↑' if delta > 0 else '↓'
        print(f"  {metric.upper():4s}: {old[metric]:.4f} → {new[metric]:.4f}  {arrow}{abs(delta):.1f}%")

    mae_imp = (old['mae'] - new['mae']) / old['mae'] * 100
    if mae_imp > 3:
        print("\n✓ Significant improvement!")
    elif mae_imp > 0:
        print("\n✓ Modest improvement.")
    else:
        print(f"\n✗ Still no improvement ({mae_imp:.1f}%). The dataset may already be well-suited to tree models with default params.")


if __name__ == '__main__':
    main()
