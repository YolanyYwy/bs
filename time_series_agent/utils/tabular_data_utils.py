"""
Tabular Data Utilities — TabularDataLoader and TabularDataSplitter
Added to data_utils.py as separate classes (existing code untouched).
"""

import pandas as pd
import numpy as np
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class TabularDataLoader:
    """Load CSV tabular data and infer feature types / target column."""

    @staticmethod
    def load(filepath: str, target_column: str = None) -> Tuple[pd.DataFrame, str]:
        """
        Load CSV file.
        Returns (df, target_column).
        If target_column is None, uses the last column.
        """
        df = pd.read_csv(filepath)
        logger.info(f"Loaded tabular data: {df.shape} from {filepath}")
        if target_column is None:
            target_column = df.columns[-1]
            logger.info(f"No target column specified, using last column: '{target_column}'")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found. Available: {list(df.columns)}")
        return df, target_column

    @staticmethod
    def infer_feature_types(df: pd.DataFrame, target_column: str) -> Dict[str, str]:
        """
        Infer feature types for all non-target columns.
        Returns dict: {col: 'numeric' | 'categorical'}
        """
        feature_types = {}
        for col in df.columns:
            if col == target_column:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                feature_types[col] = 'numeric'
            else:
                feature_types[col] = 'categorical'
        return feature_types

    @staticmethod
    def infer_task_type(df: pd.DataFrame, target_column: str, max_classes: int = 20) -> str:
        """
        Infer task type from target column.
        Returns 'classification' or 'regression'.
        """
        target = df[target_column]
        if target.dtype == object or target.dtype.name == 'bool' or target.dtype.name == 'category':
            return 'classification'
        n_unique = target.nunique()
        if n_unique <= max_classes:
            return 'classification'
        return 'regression'


class TabularDataSplitter:
    """Train / val / test split for tabular data."""

    @staticmethod
    def split(
        df: pd.DataFrame,
        target_column: str,
        task_type: str,
        train_ratio: float = 0.6,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        random_seed: int = 42,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
               pd.Series, pd.Series, pd.Series]:
        """
        Split df into train/val/test sets.
        Uses stratified split for classification, random for regression.
        Returns: X_train, X_val, X_test, y_train, y_val, y_test
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
            "Ratios must sum to 1.0"

        X = df.drop(columns=[target_column])
        y = df[target_column]

        if task_type == 'classification':
            from sklearn.model_selection import train_test_split
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y,
                test_size=(val_ratio + test_ratio),
                random_state=random_seed,
                stratify=y
            )
            val_frac = val_ratio / (val_ratio + test_ratio)
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp,
                test_size=(1 - val_frac),
                random_state=random_seed,
                stratify=y_temp
            )
        else:
            from sklearn.model_selection import train_test_split
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y,
                test_size=(val_ratio + test_ratio),
                random_state=random_seed
            )
            val_frac = val_ratio / (val_ratio + test_ratio)
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp,
                test_size=(1 - val_frac),
                random_state=random_seed
            )

        logger.info(
            f"Split sizes — train: {len(X_train)}, val: {len(X_val)}, test: {len(X_test)}"
        )
        return X_train, X_val, X_test, y_train, y_val, y_test
