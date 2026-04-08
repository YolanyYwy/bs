"""
Tabular Model Agent — Model selection + hyperparameter optimization for tabular data.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple
from itertools import product
import logging
import json
import warnings
warnings.filterwarnings('ignore')

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_factory import get_llm

logger = logging.getLogger(__name__)

MODEL_SELECT_SYSTEM_PROMPT = """
You are a machine learning model selection expert.
Select candidate models and propose compact hyperparameter search spaces.

Return ONLY a JSON object, no other text:
{
  "selected_models": [
    {"model": "<name>", "hyperparameters": {"param": [v1, v2]}, "reason": "<short>"},
    {"model": "<name>", "hyperparameters": {"param": [v1, v2]}, "reason": "<short>"}
  ]
}

Keep each reason under 10 words. Use at most 2 hyperparameters per model with 2 values each.
"""


class TabularModelAgent:
    """
    Model selector + validator for tabular data.
    Uses LLM to pick candidates, then grid-searches hyperparameters on val set.
    """

    def __init__(self, model: str = "gpt-4o", config: dict = None):
        self.llm = get_llm(config=config, model=model)
        self.config = config or {}
        self.n_candidates = config.get('n_candidates', 5)
        self.k_models = config.get('k_models', 3)

    def run(self, analysis_result: Dict[str, Any],
            X_train: pd.DataFrame, y_train: pd.Series,
            X_val: pd.DataFrame, y_val: pd.Series,
            task_type: str) -> List[Dict[str, Any]]:
        """
        Returns list of top k_models dicts:
          {model, hyperparameters, val_score, val_metrics}
        """
        import time
        time.sleep(0.3)

        logger.info("TabularModelAgent: starting model selection...")

        if task_type == 'regression':
            available = self.config.get('available_regression_models',
                ['LinearRegression', 'Ridge', 'Lasso', 'ElasticNet',
                 'SVR', 'RandomForest', 'GradientBoosting', 'XGBoost', 'LightGBM', 'MLP'])
        else:
            available = self.config.get('available_classification_models',
                ['LogisticRegression', 'DecisionTree', 'RandomForest',
                 'GradientBoosting', 'XGBoost', 'LightGBM', 'KNN', 'NaiveBayes', 'MLP'])

        # LLM selects candidates
        candidates = self._select_candidates(analysis_result, available, task_type)

        # Grid search on val set
        tested = []
        for cand in candidates:
            model_name = cand['model']
            hp_space = cand.get('hyperparameters', {})
            try:
                best_params, best_metrics = self._optimize(
                    X_train, y_train, X_val, y_val, model_name, hp_space, task_type
                )
                # For regression: lower mae = better (sort ascending)
                # For classification: lower error_rate = better (sort ascending)
                if task_type == 'regression':
                    primary = best_metrics.get('mae', float('inf'))
                else:
                    primary = best_metrics.get('error_rate', 1.0 - best_metrics.get('accuracy', 0.0))
                tested.append({
                    'model': model_name,
                    'hyperparameters': best_params,
                    'val_score': primary,
                    'val_metrics': best_metrics,
                })
                logger.info(f"  {model_name}: {best_metrics}")
            except Exception as e:
                logger.warning(f"  {model_name} failed: {e}")
                tested.append({
                    'model': model_name,
                    'hyperparameters': {},
                    'val_score': float('inf'),
                    'val_metrics': {},
                })

        # Sort and return top k
        tested.sort(key=lambda x: x['val_score'])
        best = tested[:self.k_models]
        logger.info(f"TabularModelAgent: selected {[m['model'] for m in best]}")
        return best

    # ─────────────────────────────────────────────────────────────────────

    def _select_candidates(self, analysis_result: Dict[str, Any],
                           available: List[str], task_type: str) -> List[Dict[str, Any]]:
        """Ask LLM to select n_candidates models with hyperparameter spaces."""

        # Smart fallback: use Analysis Agent's recommendations if available
        recommendations = analysis_result.get('recommendations', [])
        if recommendations:
            # Use Analysis Agent's recommendations as fallback
            # Ensure at least one tree model is included
            fallback_models = [m for m in recommendations if m in available][:self.n_candidates]
            tree_models = ['XGBoost', 'LightGBM', 'RandomForest', 'GradientBoosting']
            has_tree = any(m in tree_models for m in fallback_models)
            if not has_tree and task_type == 'regression':
                # Force add a tree model if none present
                for tm in tree_models:
                    if tm in available and tm not in fallback_models:
                        fallback_models = [tm] + fallback_models[:-1]
                        break
        else:
            # If no recommendations, use best-performing models for tabular data
            if task_type == 'regression':
                fallback_models = ['XGBoost', 'LightGBM', 'RandomForest', 'GradientBoosting', 'Ridge']
            else:
                fallback_models = ['XGBoost', 'LightGBM', 'RandomForest', 'GradientBoosting', 'LogisticRegression']
            fallback_models = [m for m in fallback_models if m in available][:self.n_candidates]

        fallback = [{'model': m, 'hyperparameters': {}, 'reason': 'fallback'}
                    for m in fallback_models]

        try:
            # Trim analysis_result to only structured fields (no free text to avoid JSON corruption)
            slim = {
                'task_type':       analysis_result.get('task_type', task_type),
                'n_samples':       analysis_result.get('stats', {}).get('n_samples'),
                'n_features':      analysis_result.get('stats', {}).get('n_features'),
                'recommendations': analysis_result.get('recommendations', []),
                'reasoning':       analysis_result.get('reasoning', ''),
            }
            prompt = (
                f"Data: {json.dumps(slim, ensure_ascii=False)}\n"
                f"Available: {available}\n"
                f"Select {self.n_candidates} models. "
                "Return ONLY the JSON object, no extra text."
            )
            response = self.llm.invoke([
                SystemMessage(content=MODEL_SELECT_SYSTEM_PROMPT),
                HumanMessage(content=prompt)
            ])
            content = response.content.strip()
            logger.info(f"LLM raw response (first 500 chars): {content[:500]}")
            # Scan for first valid JSON object
            decoder = json.JSONDecoder()
            for i in range(len(content)):
                if content[i] == '{':
                    try:
                        data, _ = decoder.raw_decode(content, i)
                        candidates = data.get('selected_models', [])
                        valid = [c for c in candidates if c.get('model') in available]
                        if valid:
                            logger.info(f"LLM selected: {[c['model'] for c in valid]}")
                            return valid[:self.n_candidates]
                        break
                    except json.JSONDecodeError:
                        continue
        except Exception as e:
            logger.warning(f"LLM model selection failed: {e}, using fallback")
        return fallback

    def _optimize(self, X_train, y_train, X_val, y_val,
                  model_name: str, hp_space: Dict[str, Any],
                  task_type: str) -> Tuple[Dict, Dict]:
        """Grid search over hp_space (max 100 combos with random sampling), evaluate on val set."""
        from utils.tabular_model_library import get_tabular_model_function
        import random
        fit_predict = get_tabular_model_function(model_name, task_type)

        # For very small datasets (<1000 samples), skip HPO and use default params
        # HPO on small val sets leads to overfitting
        n_samples = len(X_train)
        if n_samples < 1000:
            logger.info(f"  {model_name}: skipping HPO (small data), using default params")
            preds = fit_predict(X_train, y_train, X_val, {})
            metrics = self._compute_metrics(y_val, preds, task_type)
            return {}, metrics

        # Use enhanced search space if LLM-provided space is empty or too small
        if not hp_space or sum(len(v) if isinstance(v, list) else 1 for v in hp_space.values()) < 4:
            from utils.enhanced_hp_search import ENHANCED_HP_SPACE
            hp_space = ENHANCED_HP_SPACE.get(task_type, {}).get(model_name, hp_space)

        if not hp_space:
            preds = fit_predict(X_train, y_train, X_val, {})
            metrics = self._compute_metrics(y_val, preds, task_type)
            return {}, metrics

        param_names = list(hp_space.keys())
        param_values = [v if isinstance(v, list) else [v] for v in hp_space.values()]
        all_combos = list(product(*param_values))

        # Random sample if too many combinations
        if n_samples > 5000:
            max_combos = 10  # Fast HPO for large data
        elif n_samples > 1000:
            max_combos = 20  # Medium HPO
        else:
            max_combos = 30  # Should not reach here (small data skips HPO above)

        if len(all_combos) > max_combos:
            rng = random.Random(42)
            combos = [dict(zip(param_names, c)) for c in rng.sample(all_combos, max_combos)]
        else:
            combos = [dict(zip(param_names, c)) for c in all_combos]

        best_params, best_metrics, best_score = {}, {}, float('inf')
        for params in combos:
            try:
                preds = fit_predict(X_train, y_train, X_val, params)
                metrics = self._compute_metrics(y_val, preds, task_type)
                score = metrics.get('mae', 1.0 - metrics.get('accuracy', 0.0))
                if score < best_score:
                    best_score = score
                    best_params = params
                    best_metrics = metrics
            except Exception as e:
                logger.debug(f"Combo {params} failed: {e}")

        if not best_metrics:
            preds = fit_predict(X_train, y_train, X_val, {})
            best_metrics = self._compute_metrics(y_val, preds, task_type)

        return best_params, best_metrics

    def _compute_metrics(self, y_true, y_pred, task_type: str) -> Dict[str, float]:
        from sklearn.metrics import (
            mean_absolute_error, mean_squared_error,
            accuracy_score, f1_score
        )
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        if task_type == 'regression':
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            rmse = float(np.sqrt(mse))
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
            return {'mae': float(mae), 'mse': float(mse), 'rmse': rmse, 'r2': r2}
        else:
            acc = accuracy_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
            error_rate = 1.0 - acc
            try:
                from sklearn.preprocessing import LabelBinarizer
                from sklearn.metrics import roc_auc_score
                lb = LabelBinarizer()
                y_bin = lb.fit_transform(y_true)
                y_pred_bin = lb.transform(y_pred)
                if y_bin.shape[1] == 1:
                    auc = roc_auc_score(y_bin, y_pred_bin)
                else:
                    auc = roc_auc_score(y_bin, y_pred_bin, multi_class='ovr', average='weighted')
            except Exception:
                auc = 0.0
            return {
                'accuracy': float(acc),
                'f1': float(f1),
                'auc': float(auc),
                'error_rate': float(error_rate),
                'mae': float(error_rate),  # unified sort key
            }
