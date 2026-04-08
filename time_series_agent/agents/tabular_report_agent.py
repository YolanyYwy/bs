"""
Tabular Report Agent — Report generation for tabular data.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any
from datetime import datetime
import logging
import json
import warnings
warnings.filterwarnings('ignore')

from langchain_core.messages import HumanMessage, SystemMessage
from utils.llm_factory import get_llm

logger = logging.getLogger(__name__)

REPORT_SYSTEM_PROMPT = """
You are a machine learning experiment reporting expert.
Given an experiment summary for a tabular ML task, write a concise markdown report covering:
1. Data characteristics and preprocessing decisions
2. Model selection rationale
3. Performance comparison table
4. Ensemble results
5. Limitations and recommendations

Return ONLY the markdown string.
"""


def _to_serializable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, pd.DataFrame):
        return obj.to_dict('records')
    if isinstance(obj, pd.Series):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _to_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_serializable(i) for i in obj]
    return obj


class TabularReportAgent:
    """
    Report generator for tabular ML experiments.
    """

    def __init__(self, model: str = "gpt-4o", config: dict = None):
        self.llm = get_llm(config=config, model=model)
        self.config = config or {}

    def run(self, experiment_summary: Dict[str, Any]) -> str:
        """Generate markdown report. Falls back to template if LLM fails."""
        import time
        time.sleep(0.3)

        logger.info("TabularReportAgent: generating report...")

        max_retries = 3
        delay = 1
        for attempt in range(max_retries):
            try:
                serializable = _to_serializable(experiment_summary)
                prompt = (
                    f"Experiment summary:\n{json.dumps(serializable, indent=2)}\n\n"
                    "Write the markdown report."
                )
                response = self.llm.invoke([
                    SystemMessage(content=REPORT_SYSTEM_PROMPT),
                    HumanMessage(content=prompt)
                ])
                if response and response.content:
                    logger.info("TabularReportAgent: report generated.")
                    return response.content
            except Exception as e:
                if "rate_limit" in str(e).lower() or "429" in str(e):
                    if attempt < max_retries - 1:
                        import time as t
                        t.sleep(delay)
                        delay *= 2
                        continue
                logger.warning(f"LLM report failed (attempt {attempt+1}): {e}")
                break

        return self._fallback_report(experiment_summary)

    # ─────────────────────────────────────────────────────────────────────

    def _fallback_report(self, summary: Dict[str, Any]) -> str:
        task_type = summary.get('task_type', 'unknown')
        test_metrics = summary.get('test_metrics', {})
        selected_models = summary.get('selected_models', [])
        quality_report = summary.get('quality_report', {})

        lines = [
            "# Tabular ML Experiment Report",
            "",
            "## Executive Summary",
            f"Task type: **{task_type}**  ",
            f"Dataset: {quality_report.get('n_rows', '?')} rows × {quality_report.get('n_cols', '?')} columns  ",
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Model Performance",
            "",
            "| Model | " + (" MAE | MSE | RMSE | R² |" if task_type == 'regression' else " Accuracy | F1 |"),
            "|-------|" + ("------|-----|------|-----|" if task_type == 'regression' else "----------|-----|"),
        ]

        for model_name, metrics in test_metrics.items():
            if task_type == 'regression':
                row = (f"| {model_name} | {metrics.get('mae', 'N/A'):.4f} | "
                       f"{metrics.get('mse', 'N/A'):.4f} | "
                       f"{metrics.get('rmse', 'N/A'):.4f} | "
                       f"{metrics.get('r2', 'N/A'):.4f} |")
            else:
                row = (f"| {model_name} | {metrics.get('accuracy', 'N/A'):.4f} | "
                       f"{metrics.get('f1', 'N/A'):.4f} |")
            lines.append(row)

        ensemble_metrics = test_metrics.get('ensemble', {})
        if ensemble_metrics:
            lines += [
                "",
                "## Ensemble Results",
                f"Ensemble method: weighted average / majority vote",
            ]
            for k, v in ensemble_metrics.items():
                lines.append(f"- **{k.upper()}**: {v:.4f}")

        lines += [
            "",
            "## Recommendations",
            "1. Consider feature engineering to improve model performance.",
            "2. Collect more data if class imbalance is present.",
            "3. Tune hyperparameters further with a larger search space.",
            "",
            "## Limitations",
            "- This is a fallback report (LLM unavailable).",
            "- Results may vary with different random seeds.",
        ]

        return "\n".join(lines)
