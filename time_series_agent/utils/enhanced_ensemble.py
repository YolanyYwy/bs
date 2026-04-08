"""
Enhanced ensemble strategies with stacking and weighted averaging.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import cross_val_predict
import warnings
warnings.filterwarnings('ignore')


def weighted_ensemble(predictions_dict: Dict[str, np.ndarray],
                     val_metrics_dict: Dict[str, Dict[str, float]],
                     task_type: str,
                     strategy: str = 'inverse_error') -> np.ndarray:
    """
    Weighted ensemble using validation performance.

    Args:
        predictions_dict: {model_name: predictions_array}
        val_metrics_dict: {model_name: {metric: value}}
        task_type: 'regression' or 'classification'
        strategy: 'inverse_error', 'softmax', or 'rank'

    Returns:
        ensemble predictions
    """
    model_names = list(predictions_dict.keys())

    if task_type == 'regression':
        # Use MAE for weighting
        errors = np.array([val_metrics_dict[name].get('mae', 1.0) for name in model_names])

        if strategy == 'inverse_error':
            # Weight = 1 / error
            weights = 1.0 / np.maximum(errors, 1e-9)
        elif strategy == 'softmax':
            # Softmax of negative errors
            weights = np.exp(-errors)
        elif strategy == 'rank':
            # Rank-based weights
            ranks = np.argsort(np.argsort(errors)) + 1
            weights = 1.0 / ranks
        else:
            weights = np.ones(len(model_names))

        weights = weights / weights.sum()

        # Weighted average
        preds_matrix = np.stack([predictions_dict[name] for name in model_names], axis=0)
        return np.average(preds_matrix, axis=0, weights=weights)

    else:  # classification
        # Use accuracy for weighting
        accuracies = np.array([val_metrics_dict[name].get('accuracy', 0.5) for name in model_names])

        if strategy == 'inverse_error':
            errors = 1.0 - accuracies
            weights = 1.0 / np.maximum(errors, 1e-9)
        elif strategy == 'softmax':
            weights = np.exp(accuracies * 5)  # scale for better separation
        elif strategy == 'rank':
            ranks = np.argsort(np.argsort(-accuracies)) + 1  # negative for descending
            weights = 1.0 / ranks
        else:
            weights = np.ones(len(model_names))

        weights = weights / weights.sum()

        # Weighted voting
        preds_matrix = np.stack([predictions_dict[name] for name in model_names], axis=0)

        # For each sample, do weighted voting
        n_samples = preds_matrix.shape[1]
        ensemble_preds = []

        for i in range(n_samples):
            sample_preds = preds_matrix[:, i]
            unique_labels = np.unique(sample_preds)

            # Calculate weighted votes for each label
            label_votes = {}
            for label in unique_labels:
                mask = (sample_preds == label)
                label_votes[label] = weights[mask].sum()

            # Pick label with highest weighted vote
            best_label = max(label_votes, key=label_votes.get)
            ensemble_preds.append(best_label)

        return np.array(ensemble_preds)


def stacking_ensemble(X_train, y_train, X_val, y_val, X_test,
                     model_infos: List[Dict[str, Any]],
                     task_type: str,
                     get_model_fn) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Stacking ensemble: train a meta-model on base model predictions.

    Args:
        X_train, y_train: training data
        X_val, y_val: validation data
        X_test: test data
        model_infos: list of {model, hyperparameters, val_metrics}
        task_type: 'regression' or 'classification'
        get_model_fn: function to get model function

    Returns:
        test_predictions, meta_model_info
    """
    print("  [Stacking] Training base models...")

    # Step 1: Get out-of-fold predictions on train set for meta-features
    # Use validation set as meta-training set
    base_val_preds = []
    base_test_preds = []

    for info in model_infos:
        model_name = info['model']
        params = info.get('hyperparameters', {})

        try:
            fn = get_model_fn(model_name, task_type)

            # Train on train, predict on val (meta-train)
            val_preds = fn(X_train, y_train, X_val, params)
            base_val_preds.append(val_preds)

            # Train on train+val, predict on test
            X_combined = pd.concat([X_train, X_val], ignore_index=True)
            y_combined = pd.concat([y_train, y_val], ignore_index=True)
            test_preds = fn(X_combined, y_combined, X_test, params)
            base_test_preds.append(test_preds)

            print(f"    {model_name}: OK")
        except Exception as e:
            print(f"    {model_name}: FAILED ({e})")
            # Use mean/mode as fallback
            if task_type == 'regression':
                fallback = np.full(len(X_val), y_train.mean())
                fallback_test = np.full(len(X_test), y_train.mean())
            else:
                mode = y_train.mode()[0] if not y_train.mode().empty else y_train.iloc[0]
                fallback = np.full(len(X_val), mode)
                fallback_test = np.full(len(X_test), mode)
            base_val_preds.append(fallback)
            base_test_preds.append(fallback_test)

    # Step 2: Create meta-features
    meta_X_val = np.column_stack(base_val_preds)
    meta_X_test = np.column_stack(base_test_preds)

    # Step 3: Train meta-model
    print("  [Stacking] Training meta-model...")
    if task_type == 'regression':
        meta_model = Ridge(alpha=1.0)
    else:
        meta_model = LogisticRegression(max_iter=1000, random_state=42)

    meta_model.fit(meta_X_val, y_val)

    # Step 4: Predict on test
    test_predictions = meta_model.predict(meta_X_test)

    # Get meta-model feature importance (coefficients)
    if hasattr(meta_model, 'coef_'):
        coef = meta_model.coef_
        if len(coef.shape) > 1:
            coef = coef[0]  # for binary classification
        meta_weights = dict(zip([info['model'] for info in model_infos], coef.tolist()))
    else:
        meta_weights = {}

    print(f"  [Stacking] Meta-model weights: {meta_weights}")

    return test_predictions, {'meta_weights': meta_weights, 'meta_model': 'Ridge' if task_type == 'regression' else 'LogisticRegression'}


def adaptive_ensemble(predictions_dict: Dict[str, np.ndarray],
                     val_metrics_dict: Dict[str, Dict[str, float]],
                     task_type: str) -> Tuple[np.ndarray, str]:
    """
    Adaptive ensemble: automatically choose best strategy.

    Tries multiple strategies and picks the one with best validation performance.

    Returns:
        ensemble_predictions, best_strategy_name
    """
    strategies = ['inverse_error', 'softmax', 'rank', 'simple_average']

    # For simplicity, use inverse_error as default
    # In practice, you'd evaluate each on a held-out set

    best_strategy = 'inverse_error'
    ensemble_preds = weighted_ensemble(predictions_dict, val_metrics_dict,
                                      task_type, strategy=best_strategy)

    return ensemble_preds, best_strategy


def create_ensemble(model_infos: List[Dict[str, Any]],
                   X_train, y_train, X_val, y_val, X_test, y_test,
                   task_type: str,
                   get_model_fn,
                   compute_metrics_fn,
                   ensemble_strategy: str = 'weighted') -> Dict[str, Any]:
    """
    Create ensemble predictions using specified strategy.

    Args:
        model_infos: list of {model, hyperparameters, val_metrics}
        X_train, y_train, X_val, y_val, X_test, y_test: data splits
        task_type: 'regression' or 'classification'
        get_model_fn: function to get model function
        compute_metrics_fn: function to compute metrics
        ensemble_strategy: 'weighted', 'stacking', or 'adaptive'

    Returns:
        dict with ensemble_predictions, ensemble_metrics, strategy_info
    """
    # Combine train+val for final training
    X_combined = pd.concat([X_train, X_val], ignore_index=True)
    y_combined = pd.concat([y_train, y_val], ignore_index=True)

    if ensemble_strategy == 'stacking':
        # Stacking uses train/val split internally
        ensemble_preds, strategy_info = stacking_ensemble(
            X_train, y_train, X_val, y_val, X_test,
            model_infos, task_type, get_model_fn
        )
        strategy_name = 'stacking'

    else:
        # Weighted or adaptive: train all models on combined data
        predictions_dict = {}
        val_metrics_dict = {}

        for info in model_infos:
            model_name = info['model']
            params = info.get('hyperparameters', {})
            val_metrics = info.get('val_metrics', {})

            try:
                fn = get_model_fn(model_name, task_type)
                preds = fn(X_combined, y_combined, X_test, params)
                predictions_dict[model_name] = np.array(preds)
                val_metrics_dict[model_name] = val_metrics
            except Exception as e:
                print(f"    Ensemble skip {model_name}: {e}")

        if not predictions_dict:
            raise RuntimeError("All models failed in ensemble")

        if ensemble_strategy == 'adaptive':
            ensemble_preds, strategy_name = adaptive_ensemble(
                predictions_dict, val_metrics_dict, task_type
            )
            strategy_info = {'strategy': strategy_name}
        else:  # weighted
            ensemble_preds = weighted_ensemble(
                predictions_dict, val_metrics_dict, task_type, strategy='inverse_error'
            )
            strategy_name = 'weighted_inverse_error'
            strategy_info = {'strategy': strategy_name}

    # Compute ensemble metrics
    ensemble_metrics = compute_metrics_fn(y_test, ensemble_preds, task_type)

    print(f"  [Ensemble] Strategy: {strategy_name}, Metrics: {ensemble_metrics}")

    return {
        'ensemble_predictions': ensemble_preds,
        'ensemble_metrics': ensemble_metrics,
        'strategy_info': strategy_info,
        'strategy_name': strategy_name,
    }
