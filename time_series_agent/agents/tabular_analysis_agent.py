"""
Tabular Analysis Agent — Model selector based on Preprocess Agent's analysis.
"""

import json
import logging
import warnings
warnings.filterwarnings('ignore')

from typing import Dict, Any
import pandas as pd

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_factory import get_llm

logger = logging.getLogger(__name__)

ANALYSIS_SYSTEM_PROMPT = """
You are a machine learning model selection expert.
Given a structured data analysis summary and statistics, select the most suitable model families.

Return ONLY a JSON object with these keys:
{
  "recommendations": ["ModelA", "ModelB", "ModelC", ...],
  "reasoning": "brief explanation of why these models suit this data",
  "task_summary": "one-sentence description of the ML problem"
}

Available models for regression: LinearRegression, Ridge, Lasso, ElasticNet, SVR, RandomForest, GradientBoosting, XGBoost, LightGBM, MLP
Available models for classification: LogisticRegression, DecisionTree, RandomForest, GradientBoosting, XGBoost, LightGBM, KNN, MLP, NaiveBayes

Selection guidelines:
- Small data (n < 1000): prefer RandomForest, Ridge, ElasticNet to avoid overfitting
- Large data (n > 10000): XGBoost, LightGBM, GradientBoosting work well
- High collinearity: prefer Ridge, Lasso, ElasticNet over tree models
- Many features: tree models with built-in feature selection (XGBoost, LightGBM)
- Highly skewed target: GradientBoosting, XGBoost handle it better
- Imbalanced classes: RandomForest, GradientBoosting with class_weight
"""


class TabularAnalysisAgent:
    """
    Selects suitable model families based on Preprocess Agent's data analysis.
    Input:  analysis_stats + data_summary from PreprocessAgent
    Output: recommendations list for ModelAgent
    """

    def __init__(self, model: str = "gpt-4o", config: dict = None):
        self.llm = get_llm(config=config, model=model)
        self.config = config or {}

    def run(self, cleaned_data: pd.DataFrame, feature_types: Dict[str, str],
            task_type: str, target_col: str,
            analysis_stats: Dict[str, Any] = None,
            data_summary: str = None) -> Dict[str, Any]:
        """
        Select models based on preprocess analysis results.
        Falls back to rule-based selection if LLM fails.
        """
        import time
        time.sleep(0.3)

        logger.info("TabularAnalysisAgent: selecting models based on data analysis...")

        if analysis_stats is None:
            analysis_stats = self._compute_basic_stats(cleaned_data, feature_types, task_type, target_col)

        result = self._ask_llm(analysis_stats, data_summary, task_type)
        logger.info(f"TabularAnalysisAgent: recommendations = {result.get('recommendations', [])}")
        return result

    # ─────────────────────────────────────────────────────────────────────

    def _compute_basic_stats(self, df: pd.DataFrame, feature_types: Dict[str, str],
                              task_type: str, target_col: str) -> Dict[str, Any]:
        """Minimal stats fallback if PreprocessAgent didn't provide analysis_stats."""
        numeric_cols = [c for c, t in feature_types.items() if t == 'numeric' and c in df.columns]
        stats: Dict[str, Any] = {
            'n_samples': len(df),
            'n_features': len(feature_types),
            'n_numeric': len(numeric_cols),
            'n_categorical': len(feature_types) - len(numeric_cols),
            'task_type': task_type,
            'target_column': target_col,
            'total_missing': int(df.isnull().sum().sum()),
        }
        if numeric_cols and target_col in df.columns and task_type == 'regression':
            try:
                corr = df[numeric_cols + [target_col]].corr()[target_col].drop(target_col)
                top = corr.abs().sort_values(ascending=False).head(5)
                stats['top_correlated_features'] = {k: round(float(v), 4) for k, v in top.items()}
            except Exception:
                stats['top_correlated_features'] = {}
        return stats

    def _ask_llm(self, analysis_stats: Dict[str, Any],
                 data_summary: str, task_type: str) -> Dict[str, Any]:
        """Ask LLM to select models. Falls back to rule-based selection."""
        fallback = self._fallback_selection(analysis_stats, task_type)
        try:
            summary_section = f"\nData analysis summary:\n{data_summary}\n" if data_summary else ""
            prompt = (
                f"Analysis statistics:\n{json.dumps(analysis_stats, indent=2, ensure_ascii=False)}"
                f"{summary_section}\n"
                f"Task type: {task_type}\n\n"
                "Select the most suitable models for this dataset."
            )
            response = self.llm.invoke([
                SystemMessage(content=ANALYSIS_SYSTEM_PROMPT),
                HumanMessage(content=prompt)
            ])
            import re
            content = response.content.strip()
            start = content.find('{')
            end = content.rfind('}')
            if start != -1 and end != -1 and end > start:
                result = json.loads(content[start:end + 1])
                if 'recommendations' in result and result['recommendations']:
                    result['stats'] = analysis_stats
                    return result
        except Exception as e:
            logger.warning(f"LLM model selection failed: {e}, using fallback")
        fallback['stats'] = analysis_stats
        return fallback

    def _fallback_selection(self, stats: Dict[str, Any], task_type: str) -> Dict[str, Any]:
        n = stats.get('n_samples', 0)
        collinear = stats.get('high_collinearity_pairs', 0)
        n_features = stats.get('n_features', 0)

        if task_type == 'regression':
            if n < 1000:
                recs = ["RandomForest", "XGBoost", "LightGBM", "Ridge", "ElasticNet"]
                reason = "Small dataset: tree ensembles + regularized linear models to avoid overfitting."
            elif collinear > 10:
                recs = ["XGBoost", "LightGBM", "Ridge", "ElasticNet", "RandomForest"]
                reason = "High collinearity: regularized models + tree models with built-in feature selection."
            else:
                recs = ["XGBoost", "LightGBM", "RandomForest", "GradientBoosting", "Ridge"]
                reason = "Large dataset: gradient boosting models typically perform best."
        else:
            imbalance = stats.get('target_stats', {}).get('imbalance_ratio', 1) or 1
            if n < 1000:
                recs = ["RandomForest", "XGBoost", "LightGBM", "LogisticRegression", "GradientBoosting"]
                reason = "Small dataset: ensemble methods + logistic regression."
            elif imbalance > 5:
                recs = ["RandomForest", "XGBoost", "GradientBoosting", "LightGBM", "LogisticRegression"]
                reason = "Class imbalance detected: ensemble methods handle imbalance better."
            else:
                recs = ["XGBoost", "LightGBM", "RandomForest", "GradientBoosting", "LogisticRegression"]
                reason = "Large balanced dataset: gradient boosting models recommended."

        return {
            'recommendations': recs,
            'reasoning': reason,
            'task_summary': f"A {task_type} task with {n} samples and {n_features} features.",
        }
