"""
Alternative improvement strategies when HPO doesn't help.
Focus on model diversity and better LLM guidance.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from pathlib import Path


def analyze_model_diversity(predictions_dict: Dict[str, np.ndarray], y_true: np.ndarray) -> Dict[str, Any]:
    """
    Analyze diversity of model predictions.
    High diversity → ensemble helps. Low diversity → ensemble doesn't help.
    """
    model_names = list(predictions_dict.keys())
    n_models = len(model_names)

    if n_models < 2:
        return {'diversity_score': 0, 'recommendation': 'Need at least 2 models'}

    # Pairwise correlation of predictions
    preds_matrix = np.stack([predictions_dict[name] for name in model_names], axis=0)
    correlations = []
    for i in range(n_models):
        for j in range(i+1, n_models):
            corr = np.corrcoef(preds_matrix[i], preds_matrix[j])[0, 1]
            correlations.append(corr)

    avg_corr = np.mean(correlations)
    diversity_score = 1 - avg_corr  # higher is better

    # Pairwise disagreement rate
    disagreements = []
    for i in range(n_models):
        for j in range(i+1, n_models):
            diff = np.abs(preds_matrix[i] - preds_matrix[j])
            disagreements.append(diff.mean())

    avg_disagreement = np.mean(disagreements)

    # Individual errors
    from sklearn.metrics import mean_absolute_error
    errors = {name: mean_absolute_error(y_true, predictions_dict[name])
              for name in model_names}

    # Recommendation
    if diversity_score < 0.1:
        rec = "Models are too similar (correlation > 0.9). Try different model families."
    elif diversity_score < 0.3:
        rec = "Models are somewhat similar. Ensemble may help slightly."
    else:
        rec = "Models are diverse. Ensemble should help significantly."

    return {
        'diversity_score': diversity_score,
        'avg_correlation': avg_corr,
        'avg_disagreement': avg_disagreement,
        'individual_errors': errors,
        'recommendation': rec,
    }


def suggest_complementary_models(current_models: List[str], task_type: str) -> List[str]:
    """
    Suggest models that are complementary to current selection.

    Model families:
    - Tree-based: RandomForest, GradientBoosting, XGBoost, LightGBM
    - Linear: Ridge, Lasso, ElasticNet, LogisticRegression
    - Distance-based: KNN, SVR
    - Neural: MLP
    """
    if task_type == 'regression':
        all_models = {
            'tree': ['RandomForest', 'GradientBoosting', 'XGBoost', 'LightGBM'],
            'linear': ['Ridge', 'Lasso', 'ElasticNet', 'LinearRegression'],
            'distance': ['KNN', 'SVR'],
            'neural': ['MLP'],
        }
    else:
        all_models = {
            'tree': ['RandomForest', 'GradientBoosting', 'XGBoost', 'LightGBM'],
            'linear': ['LogisticRegression'],
            'distance': ['KNN'],
            'neural': ['MLP'],
            'probabilistic': ['NaiveBayes'],
        }

    # Count current models by family
    current_families = {}
    for model in current_models:
        for family, members in all_models.items():
            if model in members:
                current_families[family] = current_families.get(family, 0) + 1

    # Suggest models from underrepresented families
    suggestions = []
    for family, members in all_models.items():
        if current_families.get(family, 0) == 0:
            # No models from this family yet
            suggestions.extend(members[:1])  # add one from this family

    # Remove already selected models
    suggestions = [m for m in suggestions if m not in current_models]

    return suggestions[:3]  # return top 3 suggestions


def adaptive_ensemble_size(n_samples: int, n_features: int) -> int:
    """
    Recommend ensemble size based on data characteristics.

    Small data → fewer models (avoid overfitting)
    Large data → more models (capture more patterns)
    """
    # Rule of thumb: need at least 100 samples per model in ensemble
    max_models_by_samples = max(2, n_samples // 100)

    # Rule of thumb: need at least 10 samples per feature
    max_models_by_features = max(2, (n_samples // n_features) // 10)

    recommended = min(max_models_by_samples, max_models_by_features, 5)

    return max(2, recommended)


def detect_data_issues(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """
    Detect common data issues that prevent improvement.
    """
    issues = []

    # 1. Check feature/sample ratio
    n_samples, n_features = X.shape
    ratio = n_features / n_samples
    if ratio > 0.5:
        issues.append(f"High feature/sample ratio ({ratio:.2f}). Consider feature selection or more data.")

    # 2. Check for constant features
    constant_features = [col for col in X.columns if X[col].nunique() <= 1]
    if constant_features:
        issues.append(f"{len(constant_features)} constant features found. Remove them.")

    # 3. Check for high correlation features
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        corr_matrix = X[numeric_cols].corr().abs()
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if corr_matrix.iloc[i, j] > 0.95:
                    high_corr_pairs.append((corr_matrix.columns[i], corr_matrix.columns[j]))
        if high_corr_pairs:
            issues.append(f"{len(high_corr_pairs)} highly correlated feature pairs (>0.95). Consider removing duplicates.")

    # 4. Check target distribution
    if y.dtype in [np.float32, np.float64]:
        # Regression
        skewness = y.skew()
        if abs(skewness) > 2:
            issues.append(f"Target is highly skewed ({skewness:.2f}). Consider log transform.")
    else:
        # Classification
        class_counts = y.value_counts()
        imbalance_ratio = class_counts.max() / class_counts.min()
        if imbalance_ratio > 10:
            issues.append(f"Severe class imbalance (ratio {imbalance_ratio:.1f}). Consider resampling.")

    # 5. Check for outliers
    if len(numeric_cols) > 0:
        outlier_counts = {}
        for col in numeric_cols:
            q1, q3 = X[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            outliers = ((X[col] < q1 - 3*iqr) | (X[col] > q3 + 3*iqr)).sum()
            if outliers > 0:
                outlier_counts[col] = outliers
        if outlier_counts:
            total_outliers = sum(outlier_counts.values())
            issues.append(f"{total_outliers} outliers detected across {len(outlier_counts)} features.")

    return {
        'n_issues': len(issues),
        'issues': issues,
        'feature_sample_ratio': ratio,
        'n_constant_features': len(constant_features),
        'recommended_actions': _recommend_actions(issues),
    }


def _recommend_actions(issues: List[str]) -> List[str]:
    """Generate actionable recommendations based on detected issues."""
    actions = []

    for issue in issues:
        if 'feature/sample ratio' in issue:
            actions.append("1. Use feature selection (SelectKBest, LASSO) to reduce features")
            actions.append("2. Collect more data if possible")
            actions.append("3. Use regularized models (Ridge, Lasso, ElasticNet)")

        elif 'constant features' in issue:
            actions.append("Remove constant features before training")

        elif 'correlated feature pairs' in issue:
            actions.append("Remove one feature from each highly correlated pair")

        elif 'skewed' in issue:
            actions.append("Apply log transform: y_transformed = np.log1p(y)")

        elif 'class imbalance' in issue:
            actions.append("Use SMOTE for oversampling minority class")
            actions.append("Or use class_weight='balanced' in models")

        elif 'outliers' in issue:
            actions.append("Use RobustScaler instead of StandardScaler")
            actions.append("Or clip outliers to [Q1-3*IQR, Q3+3*IQR]")

    return list(set(actions))  # remove duplicates


def generate_improvement_report(X_train, y_train, X_val, y_val, X_test, y_test,
                               predictions_dict, task_type='regression'):
    """
    Generate comprehensive report on why system isn't improving and what to do.
    """
    from sklearn.metrics import mean_absolute_error

    print("\n" + "="*70)
    print("IMPROVEMENT ANALYSIS REPORT")
    print("="*70)

    # 1. Data characteristics
    print("\n[1] DATA CHARACTERISTICS")
    print(f"  Train: {len(X_train)} samples, {X_train.shape[1]} features")
    print(f"  Val:   {len(X_val)} samples")
    print(f"  Test:  {len(X_test)} samples")
    print(f"  Feature/Sample ratio: {X_train.shape[1]/len(X_train):.3f}")

    # 2. Data issues
    print("\n[2] DATA QUALITY ISSUES")
    issues = detect_data_issues(X_train, y_train)
    if issues['n_issues'] == 0:
        print("  ✓ No major data quality issues detected")
    else:
        for issue in issues['issues']:
            print(f"  ✗ {issue}")
        print("\n  Recommended actions:")
        for action in issues['recommended_actions']:
            print(f"    - {action}")

    # 3. Model diversity
    print("\n[3] MODEL DIVERSITY ANALYSIS")
    diversity = analyze_model_diversity(predictions_dict, np.array(y_test))
    print(f"  Diversity score: {diversity['diversity_score']:.3f} (0=identical, 1=completely different)")
    print(f"  Avg correlation: {diversity['avg_correlation']:.3f}")
    print(f"  Avg disagreement: {diversity['avg_disagreement']:.3f}")
    print(f"  → {diversity['recommendation']}")

    print("\n  Individual model errors:")
    for name, error in diversity['individual_errors'].items():
        print(f"    {name}: MAE={error:.4f}")

    # 4. Ensemble size recommendation
    print("\n[4] ENSEMBLE SIZE RECOMMENDATION")
    recommended_size = adaptive_ensemble_size(len(X_train), X_train.shape[1])
    current_size = len(predictions_dict)
    print(f"  Current ensemble size: {current_size}")
    print(f"  Recommended size: {recommended_size}")
    if current_size > recommended_size:
        print(f"  → Consider reducing to {recommended_size} models to avoid overfitting")
    elif current_size < recommended_size:
        print(f"  → Consider adding {recommended_size - current_size} more diverse models")

    # 5. Model family suggestions
    print("\n[5] MODEL FAMILY SUGGESTIONS")
    current_models = list(predictions_dict.keys())
    suggestions = suggest_complementary_models(current_models, task_type)
    if suggestions:
        print(f"  Current models: {current_models}")
        print(f"  Suggested additions: {suggestions}")
        print(f"  → Adding models from different families increases diversity")
    else:
        print(f"  ✓ Good model family coverage")

    # 6. Overall recommendation
    print("\n[6] OVERALL RECOMMENDATION")
    if issues['feature_sample_ratio'] > 0.3:
        print("  PRIMARY ISSUE: Too many features for available samples")
        print("  → Focus on feature selection and regularization, not HPO")
    elif diversity['diversity_score'] < 0.2:
        print("  PRIMARY ISSUE: Models are too similar")
        print("  → Add models from different families (linear, neural, distance-based)")
    elif len(X_train) < 500:
        print("  PRIMARY ISSUE: Insufficient training data")
        print("  → Collect more data or use simpler models with default params")
    else:
        print("  ✓ Data and models look reasonable")
        print("  → HPO with cross-validation should help")

    print("\n" + "="*70)


if __name__ == '__main__':
    # Example usage
    print("This module provides diagnostic tools for ML systems.")
    print("Import and use generate_improvement_report() in your test scripts.")
