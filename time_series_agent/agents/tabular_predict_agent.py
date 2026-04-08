"""
Tabular Predict Agent — Ensemble prediction for tabular data.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List
from pathlib import Path
import logging
import json
import warnings
warnings.filterwarnings('ignore')

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_factory import get_llm

logger = logging.getLogger(__name__)

ENSEMBLE_SYSTEM_PROMPT = """
You are an ensemble learning expert.
Given validation metrics for several models, assign ensemble weights.
Models with lower error (MAE / error_rate) should get higher weights.
Weights must sum to 1.0.
Return ONLY a JSON object:
{"weights": {"model_name": float, ...}, "reasoning": "..."}
"""


class TabularPredictAgent:
    """
    Ensemble prediction agent for tabular data.
    Trains each selected model on full train set, predicts on test set,
    builds ensemble, computes metrics, generates visualizations.
    """

    def __init__(self, model: str = "gpt-4o", config: dict = None):
        self.llm = get_llm(config=config, model=model)
        self.config = config or {}

    def run(self, selected_models: List[Dict[str, Any]],
            X_train: pd.DataFrame, y_train: pd.Series,
            X_test: pd.DataFrame, y_test: pd.Series,
            task_type: str,
            output_dir: str = None) -> Dict[str, Any]:
        """
        Returns dict with:
          individual_predictions, ensemble_predictions, test_metrics,
          confidence_intervals, visualizations
        """
        import time
        time.sleep(0.3)

        logger.info("TabularPredictAgent: generating predictions...")

        from utils.tabular_model_library import get_tabular_model_function

        # ── 1. Individual predictions ─────────────────────────────────────
        individual_predictions: Dict[str, np.ndarray] = {}
        for m_info in selected_models:
            model_name = m_info['model']
            params = m_info.get('hyperparameters', {})
            try:
                fit_predict = get_tabular_model_function(model_name, task_type)
                preds = fit_predict(X_train, y_train, X_test, params)
                individual_predictions[model_name] = np.array(preds)
                logger.info(f"  {model_name}: {len(preds)} predictions")
            except Exception as e:
                logger.warning(f"  {model_name} prediction failed: {e}")
                # Fallback: majority class / mean
                if task_type == 'classification':
                    fallback = np.array([y_train.mode().iloc[0]] * len(X_test))
                else:
                    fallback = np.full(len(X_test), float(y_train.mean()))
                individual_predictions[model_name] = fallback

        # ── 2. Ensemble ───────────────────────────────────────────────────
        val_metrics = {m['model']: m.get('val_metrics', ) for m in selected_models}
        ensemble_predictions = self._build_ensemble(
            individual_predictions, val_metrics, task_type
        )

        # ── 3. Test metrics ───────────────────────────────────────────────
        test_metrics = self._compute_all_metrics(
            individual_predictions, ensemble_predictions, y_test, task_type
        )

        # ── 4. Confidence intervals ───────────────────────────────────────
        confidence_intervals = self._confidence_intervals(
            individual_predictions, task_type
        )

        # ── 5. Visualizations ─────────────────────────────────────────────
        visualizations = {}
        if output_dir:
            visualizations = self._generate_visualizations(
                individual_predictions, ensemble_predictions,
                test_metrics, task_type, output_dir
            )

        logger.info("TabularPredictAgent: predictions complete.")
        return {
            'individual_predictions': {k: v.tolist() for k, v in individual_predictions.items()},
            'ensemble_predictions': ensemble_predictions,
            'test_metrics': test_metrics,
            'confidence_intervals': confidence_intervals,
            'visualizations': visualizations,
        }

    # ─────────────────────────────────────────────────────────────────────

    def _build_ensemble(self, individual_predictions: Dict[str, np.ndarray],
                        val_metrics: Dict[str, Dict], task_type: str) -> Dict[str, Any]:
        """Build weighted ensemble using validation-based inverse-error weights."""
        model_names = list(individual_predictions.keys())
        weights = self._get_weights(model_names, val_metrics, task_type)

        if task_type == 'regression':
            preds_matrix = np.stack(list(individual_predictions.values()), axis=0)
            simple_avg = np.mean(preds_matrix, axis=0)
            weighted_avg = np.average(preds_matrix, axis=0, weights=weights)
            return {
                'predictions': weighted_avg.tolist(),
                'simple_average': simple_avg.tolist(),
                'method_used': 'weighted_average_inverse_error',
                'weights': dict(zip(model_names, weights)),
            }
        else:
            # Weighted voting for classification
            preds_matrix = np.stack(list(individual_predictions.values()), axis=0)
            n_samples = preds_matrix.shape[1]
            voted = []
            for i in range(n_samples):
                sample_preds = preds_matrix[:, i]
                label_votes = {}
                for label in np.unique(sample_preds):
                    mask = (sample_preds == label)
                    label_votes[label] = sum(w for w, m in zip(weights, mask) if m)
                voted.append(max(label_votes, key=label_votes.get))
            return {
                'predictions': voted,
                'method_used': 'weighted_voting',
                'weights': dict(zip(model_names, weights)),
            }

    def _get_weights(self, model_names: List[str],
                     val_metrics: Dict[str, Dict], task_type: str) -> List[float]:
        """Compute inverse-error weights from validation metrics (no LLM needed)."""
        n = len(model_names)
        if n == 0:
            return []
        errors = []
        for name in model_names:
            m = val_metrics.get(name, {})
            if task_type == 'regression':
                err = m.get('mae', 1.0)
            else:
                err = 1.0 - m.get('accuracy', 0.5)
            errors.append(max(float(err), 1e-9))
        inv = [1.0 / e for e in errors]
        total = sum(inv)
        weights = [ie / total for ie in inv]
        logger.info(f"Ensemble weights: {dict(zip(model_names, [round(w,3) for w in weights]))}")
        return weights

    def _compute_all_metrics(self, individual_predictions: Dict[str, np.ndarray],
                             ensemble_predictions: Dict[str, Any],
                             y_test: pd.Series, task_type: str) -> Dict[str, Dict]:
        metrics = {}
        y_true = np.array(y_test)
        all_preds = dict(individual_predictions)
        ens_preds = np.array(ensemble_predictions.get('predictions', []))
        if len(ens_preds) > 0:
            all_preds['ensemble'] = ens_preds

        for name, preds in all_preds.items():
            preds = np.array(preds)
            min_len = min(len(preds), len(y_true))
            metrics[name] = self._single_metrics(y_true[:min_len], preds[:min_len], task_type)

        return metrics

    def _single_metrics(self, y_true, y_pred, task_type: str) -> Dict[str, float]:
        from sklearn.metrics import mean_absolute_error, mean_squared_error, accuracy_score, f1_score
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
            return {'accuracy': float(acc), 'f1': float(f1)}

    def _confidence_intervals(self, individual_predictions: Dict[str, np.ndarray],
                               task_type: str) -> Dict[str, Any]:
        if task_type != 'regression' or len(individual_predictions) < 2:
            return {}
        preds_matrix = np.stack(list(individual_predictions.values()), axis=0)
        ci = {}
        for level in [0.80, 0.90, 0.95]:
            lo = (1 - level) / 2 * 100
            hi = (1 + level) / 2 * 100
            ci[f'{int(level*100)}%'] = {
                'lower': np.percentile(preds_matrix, lo, axis=0).tolist(),
                'upper': np.percentile(preds_matrix, hi, axis=0).tolist(),
            }
        return ci

    def _generate_visualizations(self, individual_predictions: Dict[str, np.ndarray],
                                  ensemble_predictions: Dict[str, Any],
                                  test_metrics: Dict[str, Dict],
                                  task_type: str, output_dir: str) -> Dict[str, str]:
        from utils.tabular_visualization_utils import plot_model_comparison
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        viz = {}
        primary = 'mae' if task_type == 'regression' else 'accuracy'
        viz['model_comparison'] = plot_model_comparison(test_metrics, primary, output_dir)
        return {k: v for k, v in viz.items() if v}
