"""
Default Configuration for Tabular Data Prediction Agent
"""

import os
from typing import Dict, Any, List

TABULAR_DEFAULT_CONFIG = {
    # Required
    "data_path": None,
    "target_column": None,

    # Task type: "auto" | "regression" | "classification"
    "task_type": "auto",

    # Output
    "output_dir": "results_tabular",

    # Split ratios
    "train_ratio": 0.6,
    "val_ratio": 0.2,
    "test_ratio": 0.2,

    # Model selection
    "n_candidates": 5,
    "k_models": 3,

    # Available models
    "available_regression_models": [
        "LinearRegression", "Ridge", "Lasso", "ElasticNet",
        "SVR", "RandomForest", "GradientBoosting", "XGBoost", "LightGBM", "MLP"
    ],
    "available_classification_models": [
        "LogisticRegression", "DecisionTree", "RandomForest",
        "GradientBoosting", "XGBoost", "LightGBM", "KNN", "NaiveBayes", "MLP"
    ],

    # Preprocessing
    "missing_value_strategy": "mean",   # mean | median | mode | drop
    "outlier_strategy": "clip",         # clip | replace | drop | none

    # LLM
    # Set llm_provider to "local_qwen" and llm_model_path to use local Qwen model
    "llm_provider": "openai",
    "llm_model": "gpt-4o",
    "llm_temperature": 0.1,
    "llm_model_path": None,       # path to local model dir (required for local_qwen)
    "llm_load_in_4bit": True,     # 4-bit quantization (saves VRAM, recommended for 6 GB GPU)

    # Misc
    "random_seed": 42,
    "debug": False,
    "verbose": False,
}
