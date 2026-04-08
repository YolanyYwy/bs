#!/usr/bin/env python3
"""
Full diagnostic script: runs all tests and generates comprehensive report.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from utils.tabular_data_utils import TabularDataLoader, TabularDataSplitter
from utils.tabular_model_library import get_tabular_model_function
from utils.improvement_diagnostics import generate_improvement_report
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')


def run_baseline_models(X_train, y_train, X_val, y_val, X_test, y_test):
    """Run all available models with default params."""
    models = ['RandomForest', 'GradientBoosting', 'XGBoost', 'Ridge', 'Lasso', 'SVR', 'MLP']
    X_tv = pd.concat([X_train, X_val], ignore_index=True)
    y_tv = pd.concat([y_train, y_val], ignore_index=True)

    predictions = {}
    for model_name in models:
        try:
            fn = get_tabular_model_function(model_name, 'regression')
            preds = fn(X_tv, y_tv, X_test, {})
            predictions[model_name] = np.array(preds)
            mae = mean_absolute_error(y_test, preds)
            print(f"  {model_name:20s} MAE={mae:.4f}")
        except Exception as e:
            print(f"  {model_name:20s} FAILED: {e}")

    return predictions


def main():
    if len(sys.argv) < 2:
        print("Usage: python run_full_diagnosis.py <data.csv>")
        return

    data_path = sys.argv[1]
    print(f"\n{'='*70}")
    print(f"FULL DIAGNOSTIC REPORT")
    print(f"Dataset: {data_path}")
    print(f"{'='*70}\n")

    # Load data
    df, target_col = TabularDataLoader.load(data_path, target_column=None)
    print(f"Loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Target: {target_col}\n")

    # Split
    feature_types = TabularDataLoader.infer_feature_types(df, target_col)
    X_train, X_val, X_test, y_train, y_val, y_test = TabularDataSplitter.split(
        df, target_col, 'regression',
        train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, random_seed=42
    )

    # Run baseline models
    print("\nRunning baseline models (default params)...")
    predictions = run_baseline_models(X_train, y_train, X_val, y_val, X_test, y_test)

    # Generate diagnostic report
    generate_improvement_report(
        X_train, y_train, X_val, y_val, X_test, y_test,
        predictions, task_type='regression'
    )

    # Summary recommendations
    print("\n" + "="*70)
    print("ACTIONABLE RECOMMENDATIONS")
    print("="*70)

    n_samples = len(X_train)
    n_features = X_train.shape[1]
    ratio = n_features / n_samples

    if ratio > 0.3:
        print("\n🔴 HIGH PRIORITY: Feature/sample ratio too high")
        print("   Actions:")
        print("   1. Use feature selection to reduce to <50 features")
        print("   2. Or collect more data (target: >1000 samples)")
        print("   3. Use regularized models (Ridge, Lasso)")
        print("   → HPO will NOT help until this is fixed")

    elif n_samples < 500:
        print("\n🟡 MEDIUM PRIORITY: Small dataset")
        print("   Actions:")
        print("   1. Use cross-validation instead of single val split")
        print("   2. Reduce HPO search space (max 20 combinations)")
        print("   3. Or collect more data")
        print("   → HPO may help slightly with CV")

    else:
        print("\n🟢 LOW PRIORITY: Dataset size looks OK")
        print("   Actions:")
        print("   1. Use CV-based HPO (5-fold)")
        print("   2. Expand search space to 50-100 combinations")
        print("   3. Add diverse models (linear, neural, distance-based)")
        print("   → HPO should help 3-10%")

    # Model diversity check
    from utils.improvement_diagnostics import analyze_model_diversity
    diversity = analyze_model_diversity(predictions, np.array(y_test))

    if diversity['diversity_score'] < 0.2:
        print("\n🔴 HIGH PRIORITY: Models too similar")
        print("   Current models are all tree-based (correlation > 0.8)")
        print("   Actions:")
        print("   1. Add Ridge or Lasso (linear models)")
        print("   2. Add SVR (distance-based)")
        print("   3. Add MLP (neural network)")
        print("   → This will improve ensemble more than HPO")

    print("\n" + "="*70)
    print("Next steps:")
    print("  1. Address high-priority issues first")
    print("  2. Re-run this script to verify improvements")
    print("  3. Then try test_improvements_v2.py for CV-based HPO")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
