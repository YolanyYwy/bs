"""
Tabular Visualization Utilities
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


def _save_fig(fig, path: str) -> str:
    try:
        import matplotlib.pyplot as plt
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return path
    except Exception as e:
        logger.error(f"Failed to save figure to {path}: {e}")
        return ""


def plot_feature_distributions(df: pd.DataFrame, output_dir: str) -> str:
    """Histograms + boxplots for numeric features."""
    try:
        import matplotlib.pyplot as plt
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            return ""
        n = len(numeric_cols)
        fig, axes = plt.subplots(2, n, figsize=(max(4 * n, 8), 8))
        if n == 1:
            axes = [[axes[0]], [axes[1]]]
        for i, col in enumerate(numeric_cols):
            col_data = df[col].dropna()
            n_unique = col_data.nunique()
            bins = min(30, max(5, n_unique))
            axes[0][i].hist(col_data, bins=bins, edgecolor='black', alpha=0.7)
            axes[0][i].set_title(f'{col} - Histogram')
            axes[0][i].set_xlabel(col)
            axes[1][i].boxplot(df[col].dropna())
            axes[1][i].set_title(f'{col} - Boxplot')
        fig.suptitle('Feature Distributions', fontweight='bold')
        plt.tight_layout()
        path = str(Path(output_dir) / "feature_distributions.png")
        return _save_fig(fig, path)
    except Exception as e:
        logger.error(f"plot_feature_distributions failed: {e}")
        return ""


def plot_categorical_bars(df: pd.DataFrame, output_dir: str) -> str:
    """Bar charts for categorical features."""
    try:
        import matplotlib.pyplot as plt
        cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
        if not cat_cols:
            return ""
        n = len(cat_cols)
        fig, axes = plt.subplots(1, n, figsize=(max(5 * n, 6), 5))
        if n == 1:
            axes = [axes]
        for i, col in enumerate(cat_cols):
            counts = df[col].value_counts().head(20)
            axes[i].bar(counts.index.astype(str), counts.values, alpha=0.7)
            axes[i].set_title(f'{col}')
            axes[i].tick_params(axis='x', rotation=45)
        fig.suptitle('Categorical Feature Distributions', fontweight='bold')
        plt.tight_layout()
        path = str(Path(output_dir) / "categorical_bars.png")
        return _save_fig(fig, path)
    except Exception as e:
        logger.error(f"plot_categorical_bars failed: {e}")
        return ""


def plot_correlation_heatmap(df: pd.DataFrame, output_dir: str) -> str:
    """Pearson correlation matrix heatmap for numeric features (max 30 cols)."""
    try:
        import matplotlib.pyplot as plt
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2:
            return ""
        # Limit to top 30 columns by variance to keep the plot readable
        if numeric_df.shape[1] > 30:
            top_cols = numeric_df.var().nlargest(30).index
            numeric_df = numeric_df[top_cols]
        corr = numeric_df.corr()
        fig, ax = plt.subplots(figsize=(max(8, len(corr) * 0.8), max(6, len(corr) * 0.7)))
        im = ax.imshow(corr.values, cmap='coolwarm', vmin=-1, vmax=1, aspect='auto')
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.columns)))
        ax.set_xticklabels(corr.columns, rotation=45, ha='right')
        ax.set_yticklabels(corr.columns)
        for i in range(len(corr)):
            for j in range(len(corr.columns)):
                ax.text(j, i, f'{corr.values[i, j]:.2f}', ha='center', va='center', fontsize=7)
        ax.set_title('Correlation Heatmap', fontweight='bold')
        plt.tight_layout()
        path = str(Path(output_dir) / "correlation_heatmap.png")
        return _save_fig(fig, path)
    except Exception as e:
        logger.error(f"plot_correlation_heatmap failed: {e}")
        return ""


def plot_missing_heatmap(df: pd.DataFrame, output_dir: str) -> str:
    """Missing value heatmap."""
    try:
        import matplotlib.pyplot as plt
        missing = df.isnull()
        if not missing.any().any():
            return ""
        fig, ax = plt.subplots(figsize=(max(8, len(df.columns) * 0.5), 5))
        ax.imshow(missing.values.T, cmap='Reds', aspect='auto', interpolation='none')
        ax.set_yticks(range(len(df.columns)))
        ax.set_yticklabels(df.columns)
        ax.set_xlabel('Row index')
        ax.set_title('Missing Value Heatmap (red = missing)', fontweight='bold')
        plt.tight_layout()
        path = str(Path(output_dir) / "missing_heatmap.png")
        return _save_fig(fig, path)
    except Exception as e:
        logger.error(f"plot_missing_heatmap failed: {e}")
        return ""


def plot_target_distribution(y: pd.Series, task_type: str, output_dir: str) -> str:
    """Histogram for regression target; bar chart for classification target."""
    try:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 5))
        if task_type == 'regression':
            ax.hist(y.dropna(), bins=40, edgecolor='black', alpha=0.7, color='steelblue')
            ax.set_xlabel('Target Value')
            ax.set_ylabel('Frequency')
            ax.set_title('Target Distribution (Regression)', fontweight='bold')
        else:
            counts = y.value_counts()
            ax.bar(counts.index.astype(str), counts.values, alpha=0.7, color='steelblue')
            ax.set_xlabel('Class')
            ax.set_ylabel('Count')
            ax.set_title('Class Distribution (Classification)', fontweight='bold')
            ax.tick_params(axis='x', rotation=45)
        plt.tight_layout()
        path = str(Path(output_dir) / "target_distribution.png")
        return _save_fig(fig, path)
    except Exception as e:
        logger.error(f"plot_target_distribution failed: {e}")
        return ""


def plot_model_comparison(metrics_dict: Dict[str, Dict[str, float]], primary_metric: str, output_dir: str) -> str:
    """Bar chart comparing model performance on a primary metric."""
    try:
        import matplotlib.pyplot as plt
        models = list(metrics_dict.keys())
        values = [metrics_dict[m].get(primary_metric, 0) for m in models]
        fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.2), 5))
        bars = ax.bar(models, values, alpha=0.8, color='steelblue', edgecolor='black')
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(values) * 0.01,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=9)
        ax.set_xlabel('Model')
        ax.set_ylabel(primary_metric.upper())
        ax.set_title(f'Model Comparison — {primary_metric.upper()}', fontweight='bold')
        ax.tick_params(axis='x', rotation=30)
        plt.tight_layout()
        path = str(Path(output_dir) / "model_comparison.png")
        return _save_fig(fig, path)
    except Exception as e:
        logger.error(f"plot_model_comparison failed: {e}")
        return ""
