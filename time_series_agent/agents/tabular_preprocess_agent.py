"""
Tabular Preprocess Agent — Curator for tabular data.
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

PREPROCESS_SYSTEM_PROMPT = """
You are a data quality expert for tabular machine learning datasets.
Given a quality report of a dataset, recommend:
1. fill_strategy: how to handle missing values (mean / median / mode / drop)
2. outlier_strategy: how to handle outliers (clip / replace / drop / none)
Justify your choices briefly.
Return ONLY a JSON object:
{"fill_strategy": "...", "outlier_strategy": "...", "reasoning": "..."}
"""

SUMMARY_SYSTEM_PROMPT = """
You are a data scientist writing a concise data analysis summary.
Given dataset statistics and quality information, write a structured summary in Chinese that covers:
1. Dataset overview (size, features, task type)
2. Data quality (missing values, outliers)
3. Feature characteristics (distribution, correlation with target)
4. Key findings and potential challenges for modeling

Write 3-5 paragraphs. Be specific with numbers. Output plain text, no JSON.
"""


class TabularPreprocessAgent:
    """
    Curator for tabular data.
    Cleans data, infers feature types and task type, generates quality report.
    """

    def __init__(self, model: str = "gpt-4o", config: dict = None):
        self.llm = get_llm(config=config, model=model)
        self.config = config or {}

    def run(self, df: pd.DataFrame, target_col: str, output_dir: str = None) -> Dict[str, Any]:
        import time
        time.sleep(0.3)
        logger.info("TabularPreprocessAgent: starting preprocessing...")

        # ── 1. Infer feature types and task type ──────────────────────────
        from utils.tabular_data_utils import TabularDataLoader
        feature_types = TabularDataLoader.infer_feature_types(df, target_col)
        task_type_cfg = self.config.get('task_type', 'auto')
        if task_type_cfg == 'auto':
            task_type = TabularDataLoader.infer_task_type(df, target_col)
        else:
            task_type = task_type_cfg
        logger.info(f"Task type: {task_type}")

        # ── 2. Quality report ─────────────────────────────────────────────
        quality_report = self._build_quality_report(df, target_col, task_type)

        # ── 3. Ask LLM for strategies ─────────────────────────────────────
        fill_strategy, outlier_strategy = self._ask_llm_strategies(quality_report)

        # ── 4. Clean data ─────────────────────────────────────────────────
        cleaned_data = self._clean_data(df, target_col, feature_types, fill_strategy, outlier_strategy)

        # ── 5. Compute detailed data analysis stats ───────────────────────
        analysis_stats = self._compute_analysis_stats(cleaned_data, target_col, feature_types, task_type)

        # ── 6. Visualizations ─────────────────────────────────────────────
        visualizations = {}
        if output_dir:
            visualizations = self._generate_visualizations(cleaned_data, target_col, task_type, output_dir)

        # ── 7. LLM-generated text summary ────────────────────────────────
        data_summary = self._generate_summary(quality_report, analysis_stats, task_type)

        preprocess_config = {
            'fill_strategy': fill_strategy,
            'outlier_strategy': outlier_strategy,
            'task_type': task_type,
            'feature_types': feature_types,
        }

        logger.info("TabularPreprocessAgent: preprocessing complete.")
        return {
            'cleaned_data': cleaned_data,
            'feature_types': feature_types,
            'task_type': task_type,
            'quality_report': quality_report,
            'analysis_stats': analysis_stats,
            'data_summary': data_summary,
            'visualizations': visualizations,
            'preprocess_config': preprocess_config,
        }

    # ─────────────────────────────────────────────────────────────────────

    def _build_quality_report(self, df: pd.DataFrame, target_col: str, task_type: str) -> Dict[str, Any]:
        missing_counts = df.isnull().sum().to_dict()
        missing_pct = (df.isnull().mean() * 100).round(2).to_dict()

        # Outlier counts via IQR for numeric columns
        outlier_counts = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            n_out = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
            outlier_counts[col] = n_out

        # Class balance for classification
        class_balance = {}
        if task_type == 'classification':
            class_balance = df[target_col].value_counts().to_dict()

        return {
            'n_rows': len(df),
            'n_cols': len(df.columns),
            'missing_counts': {k: int(v) for k, v in missing_counts.items()},
            'missing_pct': missing_pct,
            'outlier_counts': outlier_counts,
            'class_balance': {str(k): int(v) for k, v in class_balance.items()},
            'target_column': target_col,
            'task_type': task_type,
        }

    def _ask_llm_strategies(self, quality_report: Dict[str, Any]) -> tuple:
        """Ask LLM for fill and outlier strategies. Falls back to config defaults."""
        default_fill = self.config.get('missing_value_strategy', 'mean')
        default_outlier = self.config.get('outlier_strategy', 'clip')
        try:
            prompt = (
                f"Dataset quality report:\n{json.dumps(quality_report, indent=2)}\n\n"
                "Recommend fill_strategy and outlier_strategy."
            )
            response = self.llm.invoke([
                SystemMessage(content=PREPROCESS_SYSTEM_PROMPT),
                HumanMessage(content=prompt)
            ])
            import re
            m = re.search(r'\{.*\}', response.content, re.DOTALL)
            if m:
                data = json.loads(m.group())
                fill = data.get('fill_strategy', default_fill)
                outlier = data.get('outlier_strategy', default_outlier)
                logger.info(f"LLM strategies — fill: {fill}, outlier: {outlier}")
                return fill, outlier
        except Exception as e:
            logger.warning(f"LLM strategy selection failed: {e}, using defaults")
        return default_fill, default_outlier

    def _clean_data(self, df: pd.DataFrame, target_col: str,
                    feature_types: Dict[str, str],
                    fill_strategy: str, outlier_strategy: str) -> pd.DataFrame:
        cleaned = df.copy()

        # Fill missing values
        for col in cleaned.columns:
            if cleaned[col].isnull().sum() == 0:
                continue
            if col == target_col or feature_types.get(col) == 'categorical':
                cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0] if not cleaned[col].mode().empty else 'unknown')
            else:
                if fill_strategy == 'mean':
                    cleaned[col] = cleaned[col].fillna(cleaned[col].mean())
                elif fill_strategy == 'median':
                    cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                elif fill_strategy == 'mode':
                    cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0] if not cleaned[col].mode().empty else 0)
                elif fill_strategy == 'drop':
                    cleaned = cleaned.dropna(subset=[col])
                else:
                    cleaned[col] = cleaned[col].fillna(cleaned[col].mean())

        # Handle outliers for numeric feature columns only
        if outlier_strategy != 'none':
            for col, ftype in feature_types.items():
                if ftype != 'numeric' or col not in cleaned.columns:
                    continue
                q1, q3 = cleaned[col].quantile(0.25), cleaned[col].quantile(0.75)
                iqr = q3 - q1
                lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
                if outlier_strategy == 'clip':
                    cleaned[col] = cleaned[col].clip(lower, upper)
                elif outlier_strategy == 'replace':
                    mask = (cleaned[col] < lower) | (cleaned[col] > upper)
                    cleaned.loc[mask, col] = cleaned[col].median()
                elif outlier_strategy == 'drop':
                    mask = (cleaned[col] >= lower) & (cleaned[col] <= upper)
                    cleaned = cleaned[mask]

        cleaned = cleaned.reset_index(drop=True)
        logger.info(f"Cleaned data shape: {cleaned.shape}")
        return cleaned

    def _generate_visualizations(self, df: pd.DataFrame, target_col: str,
                                  task_type: str, output_dir: str) -> Dict[str, str]:
        from utils.tabular_visualization_utils import (
            plot_feature_distributions, plot_categorical_bars,
            plot_correlation_heatmap, plot_missing_heatmap, plot_target_distribution
        )
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        viz = {}
        viz['feature_distributions'] = plot_feature_distributions(df.drop(columns=[target_col]), output_dir)
        viz['categorical_bars'] = plot_categorical_bars(df.drop(columns=[target_col]), output_dir)
        viz['correlation_heatmap'] = plot_correlation_heatmap(df, output_dir)
        viz['missing_heatmap'] = plot_missing_heatmap(df, output_dir)
        viz['target_distribution'] = plot_target_distribution(df[target_col], task_type, output_dir)
        return {k: v for k, v in viz.items() if v}

    def _compute_analysis_stats(self, df: pd.DataFrame, target_col: str,
                                 feature_types: Dict[str, str], task_type: str) -> Dict[str, Any]:
        """Compute rich statistics for Analysis Agent to use for model selection."""
        numeric_cols = [c for c, t in feature_types.items() if t == 'numeric' and c in df.columns]
        cat_cols = [c for c, t in feature_types.items() if t == 'categorical' and c in df.columns]

        stats: Dict[str, Any] = {
            'n_samples': len(df),
            'n_features': len(feature_types),
            'n_numeric': len(numeric_cols),
            'n_categorical': len(cat_cols),
            'task_type': task_type,
            'target_column': target_col,
        }

        # Target statistics
        if task_type == 'regression':
            t = df[target_col]
            stats['target_stats'] = {
                'mean': round(float(t.mean()), 4),
                'std': round(float(t.std()), 4),
                'min': round(float(t.min()), 4),
                'max': round(float(t.max()), 4),
                'skewness': round(float(t.skew()), 4),
            }
        else:
            vc = df[target_col].value_counts()
            stats['target_stats'] = {
                'n_classes': int(df[target_col].nunique()),
                'class_counts': {str(k): int(v) for k, v in vc.items()},
                'imbalance_ratio': round(float(vc.max() / vc.min()), 4) if vc.min() > 0 else None,
            }

        # Top correlated features with target
        if numeric_cols:
            try:
                if task_type == 'regression':
                    corr = df[numeric_cols + [target_col]].corr()[target_col].drop(target_col)
                    top_corr = corr.abs().sort_values(ascending=False).head(10)
                    stats['top_correlated_features'] = {k: round(float(v), 4) for k, v in top_corr.items()}
                    stats['high_corr_count'] = int((top_corr > 0.3).sum())
                else:
                    from sklearn.feature_selection import mutual_info_classif
                    from sklearn.preprocessing import LabelEncoder
                    X_num = df[numeric_cols].fillna(0)
                    y = df[target_col]
                    if y.dtype == object:
                        y = LabelEncoder().fit_transform(y.astype(str))
                    mi = mutual_info_classif(X_num, y, random_state=42)
                    mi_dict = dict(sorted(zip(numeric_cols, mi.tolist()), key=lambda x: x[1], reverse=True)[:10])
                    stats['top_correlated_features'] = {k: round(float(v), 4) for k, v in mi_dict.items()}
                    stats['high_corr_count'] = int(sum(v > 0.1 for v in mi_dict.values()))
            except Exception as e:
                logger.warning(f"Correlation computation failed: {e}")
                stats['top_correlated_features'] = {}

        # Feature collinearity (avg pairwise correlation among numeric features)
        if len(numeric_cols) > 1:
            try:
                corr_matrix = df[numeric_cols].corr().abs()
                upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
                stats['avg_feature_collinearity'] = round(float(upper.stack().mean()), 4)
                stats['high_collinearity_pairs'] = int((upper > 0.8).sum().sum())
            except Exception:
                pass

        # Numeric feature skewness summary
        if numeric_cols:
            try:
                skews = df[numeric_cols].skew().abs()
                stats['highly_skewed_features'] = int((skews > 1.0).sum())
                stats['avg_skewness'] = round(float(skews.mean()), 4)
            except Exception:
                pass

        # Missing value summary
        missing = df.isnull().sum()
        stats['total_missing'] = int(missing.sum())
        stats['features_with_missing'] = int((missing > 0).sum())

        # Outlier summary (IQR)
        outlier_total = 0
        for col in numeric_cols:
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            outlier_total += int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
        stats['total_outliers'] = outlier_total

        return stats

    def _generate_summary(self, quality_report: Dict[str, Any],
                           analysis_stats: Dict[str, Any], task_type: str) -> str:
        """Ask LLM to generate a Chinese text summary of the data analysis."""
        fallback = self._fallback_summary(quality_report, analysis_stats, task_type)
        try:
            prompt = (
                f"Data quality report:\n{json.dumps(quality_report, indent=2, ensure_ascii=False)}\n\n"
                f"Analysis statistics:\n{json.dumps(analysis_stats, indent=2, ensure_ascii=False)}\n\n"
                "Please write a structured data analysis summary in Chinese."
            )
            response = self.llm.invoke([
                SystemMessage(content=SUMMARY_SYSTEM_PROMPT),
                HumanMessage(content=prompt)
            ])
            text = response.content.strip()
            if len(text) > 100:
                return text
        except Exception as e:
            logger.warning(f"LLM summary generation failed: {e}, using fallback")
        return fallback

    def _fallback_summary(self, quality_report: Dict[str, Any],
                           analysis_stats: Dict[str, Any], task_type: str) -> str:
        n = analysis_stats.get('n_samples', 0)
        f = analysis_stats.get('n_features', 0)
        n_num = analysis_stats.get('n_numeric', 0)
        n_cat = analysis_stats.get('n_categorical', 0)
        missing = analysis_stats.get('total_missing', 0)
        outliers = analysis_stats.get('total_outliers', 0)
        target = analysis_stats.get('target_column', '')
        top_feats = list(analysis_stats.get('top_correlated_features', {}).keys())[:5]
        skewed = analysis_stats.get('highly_skewed_features', 0)
        collinear = analysis_stats.get('high_collinearity_pairs', 0)

        task_cn = '回归' if task_type == 'regression' else '分类'
        t_stats = analysis_stats.get('target_stats', {})

        lines = [
            f"【数据集概览】",
            f"本数据集共包含 {n} 个样本、{f} 个特征（其中数值型 {n_num} 个，类别型 {n_cat} 个），"
            f"目标变量为 '{target}'，任务类型为{task_cn}任务。",
            "",
            f"【数据质量】",
            f"缺失值：共 {missing} 个缺失值，涉及 {analysis_stats.get('features_with_missing', 0)} 个特征。"
            f"异常值：基于 IQR 方法检测到 {outliers} 个异常值。",
        ]

        if task_type == 'regression' and t_stats:
            lines += [
                "",
                f"【目标变量分析】",
                f"目标变量 '{target}' 的均值为 {t_stats.get('mean', 'N/A')}，"
                f"标准差为 {t_stats.get('std', 'N/A')}，"
                f"范围为 [{t_stats.get('min', 'N/A')}, {t_stats.get('max', 'N/A')}]，"
                f"偏度为 {t_stats.get('skewness', 'N/A')}。",
            ]
        elif task_type == 'classification' and t_stats:
            lines += [
                "",
                f"【目标变量分析】",
                f"目标变量共 {t_stats.get('n_classes', 'N/A')} 个类别，"
                f"类别不平衡比例为 {t_stats.get('imbalance_ratio', 'N/A')}。",
            ]

        lines += [
            "",
            f"【特征分析】",
            f"与目标变量相关性最高的特征为：{', '.join(top_feats) if top_feats else '暂无'}。"
            f"共有 {skewed} 个特征存在高偏度（|skew| > 1），"
            f"{collinear} 对特征间存在高共线性（相关系数 > 0.8）。",
            "",
            f"【建模建议】",
        ]

        if n < 1000:
            lines.append("样本量较小，建议使用正则化模型或集成方法以避免过拟合。")
        else:
            lines.append("样本量充足，可以尝试复杂模型如梯度提升树或神经网络。")

        if collinear > 10:
            lines.append("特征间共线性较高，建议进行特征选择或降维处理。")
        if skewed > f // 3:
            lines.append("多个特征存在高偏度，建议进行对数变换或分位数归一化。")

        return "\n".join(lines)
