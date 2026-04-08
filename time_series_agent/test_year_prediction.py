#!/usr/bin/env python3
"""
Quick test: Verify YearPredictionMSD.csv works with the tabular system.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

import pandas as pd
from utils.tabular_data_utils import TabularDataLoader, TabularDataSplitter
from utils.tabular_model_library import get_tabular_model_function
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


def compute_metrics(y_true, y_pred):
    """Compute regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    return {'mae': mae, 'mse': mse, 'rmse': rmse, 'r2': r2}


def test_year_prediction_dataset(csv_path):
    """Test if the dataset works with our system."""
    print(f"Testing: {csv_path}")

    # Load data
    df, target_col = TabularDataLoader.load(csv_path, target_column='year')
    print(f"  Shape: {df.shape}")
    print(f"  Columns: {list(df.columns[:5])} ... {list(df.columns[-3:])}")
    print(f"  Target: {target_col} (range: {df[target_col].min()} - {df[target_col].max()})")

    # Check for missing values
    missing = df.isnull().sum().sum()
    print(f"  Missing values: {missing}")

    # Infer task type
    task_type = TabularDataLoader.infer_task_type(df, target_col)
    print(f"  Task type: {task_type}")

    # Split data (train:val:test = 0.7:0.15:0.15)
    print("\nSplitting data...")
    X_train, X_val, X_test, y_train, y_val, y_test = TabularDataSplitter.split(
        df, target_column=target_col, task_type=task_type,
        train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, random_seed=42
    )
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    print(f"  X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"  X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

    # Quick model test
    print("\nTesting models...")
    models = ['RandomForest', 'XGBoost', 'Ridge']
    results = {}

    for model_name in models:
        try:
            fn = get_tabular_model_function(model_name, task_type)
            preds = fn(X_train, y_train, X_test, {})
            metrics = compute_metrics(y_test, preds)
            results[model_name] = metrics
            print(f"  {model_name:20s} MAE={metrics['mae']:.4f}  RMSE={metrics['rmse']:.4f}  R²={metrics['r2']:.4f}")
        except Exception as e:
            print(f"  {model_name:20s} FAILED: {e}")

    # Summary
    print("\n" + "="*70)
    if results:
        best = min(results, key=lambda k: results[k]['mae'])
        print(f"OK Dataset is compatible!")
        print(f"  Best model: {best} (MAE={results[best]['mae']:.4f})")
        print(f"\nYou can now run the full pipeline:")
        print(f"  python main_tabular.py --data {csv_path} --target year")
    else:
        print("ERR All models failed. Check data format.")
    print("="*70)


if __name__ == '__main__':
    csv_path = sys.argv[1] if len(sys.argv) > 1 else '../dataset/YearPredictionMSD_sample.csv'
    test_year_prediction_dataset(csv_path)
