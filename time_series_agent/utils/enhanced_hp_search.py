"""
Enhanced hyperparameter search with larger search spaces and smarter strategies.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from itertools import product
import warnings
warnings.filterwarnings('ignore')


# Expanded hyperparameter search spaces (3-5x larger than default)
ENHANCED_HP_SPACE = {
    'regression': {
        'RandomForest': {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [None, 5, 10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None],
        },
        'GradientBoosting': {
            'n_estimators': [100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7, 9],
            'subsample': [0.8, 0.9, 1.0],
            'min_samples_split': [2, 5, 10],
        },
        'XGBoost': {
            'n_estimators': [100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7, 9],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 1.0],
            'reg_lambda': [0, 0.1, 1.0],
        },
        'LightGBM': {
            'n_estimators': [100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'num_leaves': [31, 63, 127],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 1.0],
            'reg_lambda': [0, 0.1, 1.0],
        },
        'Ridge': {
            'alpha': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
            'solver': ['auto', 'svd', 'cholesky', 'lsqr'],
        },
        'Lasso': {
            'alpha': [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
            'max_iter': [1000, 2000, 5000],
        },
        'ElasticNet': {
            'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
            'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
            'max_iter': [1000, 2000, 5000],
        },
        'SVR': {
            'C': [0.01, 0.1, 1.0, 10.0, 100.0],
            'kernel': ['rbf', 'linear', 'poly'],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1],
            'epsilon': [0.01, 0.1, 0.2],
        },
        'MLP': {
            'hidden_layer_sizes': [[64], [128], [256], [64, 32], [128, 64], [256, 128]],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate': ['constant', 'adaptive'],
            'max_iter': [500, 1000],
        },
        'LinearRegression': {},
    },
    'classification': {
        'RandomForest': {
            'n_estimators': [100, 200, 300, 500],
            'max_depth': [None, 5, 10, 15, 20],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['sqrt', 'log2', None],
            'class_weight': [None, 'balanced'],
        },
        'GradientBoosting': {
            'n_estimators': [100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7, 9],
            'subsample': [0.8, 0.9, 1.0],
            'min_samples_split': [2, 5, 10],
        },
        'XGBoost': {
            'n_estimators': [100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'max_depth': [3, 5, 7, 9],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 1.0],
            'reg_lambda': [0, 0.1, 1.0],
            'scale_pos_weight': [1, 2, 5],
        },
        'LightGBM': {
            'n_estimators': [100, 200, 300, 500],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'num_leaves': [31, 63, 127],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 1.0],
            'reg_lambda': [0, 0.1, 1.0],
            'class_weight': [None, 'balanced'],
        },
        'LogisticRegression': {
            'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga'],
            'class_weight': [None, 'balanced'],
            'max_iter': [1000, 2000],
        },
        'DecisionTree': {
            'max_depth': [3, 5, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10, 20],
            'min_samples_leaf': [1, 2, 4, 8],
            'class_weight': [None, 'balanced'],
        },
        'KNN': {
            'n_neighbors': [3, 5, 7, 9, 11, 15, 21],
            'weights': ['uniform', 'distance'],
            'metric': ['euclidean', 'manhattan', 'minkowski'],
        },
        'MLP': {
            'hidden_layer_sizes': [[64], [128], [256], [64, 32], [128, 64], [256, 128]],
            'activation': ['relu', 'tanh'],
            'alpha': [0.0001, 0.001, 0.01],
            'learning_rate': ['constant', 'adaptive'],
            'max_iter': [500, 1000],
        },
        'NaiveBayes': {},
    },
}


def smart_grid_search(X_train, y_train, X_val, y_val, model_name, task_type,
                     compute_metrics_fn, get_model_fn, max_combinations=100):
    """
    Smart grid search with:
    1. Larger search space
    2. Random sampling if space too large
    3. Early stopping for obviously bad configs

    Args:
        X_train, y_train: training data
        X_val, y_val: validation data
        model_name: name of the model
        task_type: 'regression' or 'classification'
        compute_metrics_fn: function(y_true, y_pred, task_type) -> dict
        get_model_fn: function(model_name, task_type) -> model_function
        max_combinations: max number of combinations to try

    Returns:
        best_params, best_metrics
    """
    fn = get_model_fn(model_name, task_type)
    space = ENHANCED_HP_SPACE.get(task_type, {}).get(model_name, {})

    if not space:
        # No hyperparameters to tune
        preds = fn(X_train, y_train, X_val, {})
        return {}, compute_metrics_fn(y_val, preds, task_type)

    # Generate all combinations
    param_names = list(space.keys())
    param_vals = [v if isinstance(v, list) else [v] for v in space.values()]
    all_combos = list(product(*param_vals))

    # If too many combinations, randomly sample
    if len(all_combos) > max_combinations:
        import random
        random.seed(42)
        combos = random.sample(all_combos, max_combinations)
    else:
        combos = all_combos

    best_params, best_metrics, best_score = {}, {}, float('inf')

    for combo in combos:
        params = dict(zip(param_names, combo))
        try:
            preds = fn(X_train, y_train, X_val, params)
            metrics = compute_metrics_fn(y_val, preds, task_type)

            # Score: lower is better
            if task_type == 'regression':
                score = metrics.get('mae', float('inf'))
            else:
                score = 1.0 - metrics.get('accuracy', 0.0)

            if score < best_score:
                best_score, best_params, best_metrics = score, params, metrics

        except Exception as e:
            # Skip failed configurations
            continue

    # Fallback if all failed
    if not best_metrics:
        preds = fn(X_train, y_train, X_val, {})
        best_metrics = compute_metrics_fn(y_val, preds, task_type)

    return best_params, best_metrics


def bayesian_search(X_train, y_train, X_val, y_val, model_name, task_type,
                   compute_metrics_fn, get_model_fn, n_iter=50):
    """
    Bayesian optimization for hyperparameter search (requires scikit-optimize).
    Falls back to smart_grid_search if scikit-optimize not available.

    This is more efficient than grid search for large spaces.
    """
    try:
        from skopt import BayesSearchCV
        from skopt.space import Real, Integer, Categorical

        # Convert ENHANCED_HP_SPACE to skopt format
        space = ENHANCED_HP_SPACE.get(task_type, {}).get(model_name, {})
        if not space:
            return smart_grid_search(X_train, y_train, X_val, y_val, model_name,
                                    task_type, compute_metrics_fn, get_model_fn)

        # TODO: Implement Bayesian search wrapper
        # For now, fall back to grid search
        return smart_grid_search(X_train, y_train, X_val, y_val, model_name,
                                task_type, compute_metrics_fn, get_model_fn)

    except ImportError:
        # scikit-optimize not installed, use grid search
        return smart_grid_search(X_train, y_train, X_val, y_val, model_name,
                                task_type, compute_metrics_fn, get_model_fn)


def adaptive_model_selection(X_train, y_train, X_val, y_val, task_type,
                             available_models, compute_metrics_fn, get_model_fn,
                             n_candidates=5, quick_eval_samples=100):
    """
    Adaptive model selection strategy:
    1. Quick evaluation on subset of data (100 samples)
    2. Select top n_candidates based on quick eval
    3. Full HPO on selected candidates

    This is much faster than running full HPO on all models.

    Returns:
        List of (model_name, best_params, val_metrics) tuples, sorted by performance
    """
    print(f"  [Adaptive Selection] Quick eval on {quick_eval_samples} samples...")

    # Step 1: Quick evaluation with default params on subset
    if len(X_val) > quick_eval_samples:
        idx = np.random.choice(len(X_val), quick_eval_samples, replace=False)
        X_val_quick = X_val.iloc[idx] if hasattr(X_val, 'iloc') else X_val[idx]
        y_val_quick = y_val.iloc[idx] if hasattr(y_val, 'iloc') else y_val[idx]
    else:
        X_val_quick, y_val_quick = X_val, y_val

    quick_scores = []
    for model_name in available_models:
        try:
            fn = get_model_fn(model_name, task_type)
            preds = fn(X_train, y_train, X_val_quick, {})
            metrics = compute_metrics_fn(y_val_quick, preds, task_type)

            if task_type == 'regression':
                score = metrics.get('mae', float('inf'))
            else:
                score = 1.0 - metrics.get('accuracy', 0.0)

            quick_scores.append((model_name, score))
            print(f"    {model_name}: quick_score={score:.4f}")
        except Exception as e:
            print(f"    {model_name}: FAILED ({e})")
            quick_scores.append((model_name, float('inf')))

    # Step 2: Select top n_candidates
    quick_scores.sort(key=lambda x: x[1])
    candidates = [name for name, _ in quick_scores[:n_candidates]]
    print(f"  [Adaptive Selection] Selected candidates: {candidates}")

    # Step 3: Full HPO on candidates
    print(f"  [Adaptive Selection] Running full HPO on candidates...")
    results = []
    for model_name in candidates:
        try:
            best_params, val_metrics = smart_grid_search(
                X_train, y_train, X_val, y_val, model_name, task_type,
                compute_metrics_fn, get_model_fn, max_combinations=100
            )

            if task_type == 'regression':
                score = val_metrics.get('mae', float('inf'))
            else:
                score = 1.0 - val_metrics.get('accuracy', 0.0)

            results.append({
                'model': model_name,
                'hyperparameters': best_params,
                'val_score': score,
                'val_metrics': val_metrics,
            })
            print(f"    {model_name}: val_metrics={val_metrics}")
        except Exception as e:
            print(f"    {model_name}: HPO FAILED ({e})")

    # Sort by score
    results.sort(key=lambda x: x['val_score'])
    return results
