"""
Feature engineering utilities for tabular data.
Adds advanced transformations to improve model performance.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any
from sklearn.preprocessing import StandardScaler, RobustScaler, PolynomialFeatures
from sklearn.feature_selection import SelectKBest, f_regression, f_classif, mutual_info_regression, mutual_info_classif
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Advanced feature engineering pipeline.
    Applies transformations that typically improve ML performance.
    """

    def __init__(self, task_type: str = 'regression', config: dict = None):
        self.task_type = task_type
        self.config = config or {}
        self.scaler = None
        self.poly = None
        self.poly_top_cols = []       # remember which cols were used at fit time
        self.selector = None
        self.selector_cols = []       # remember input cols at fit time
        self.selected_cols = []       # remember output cols after selection
        self.pca = None
        self.cat_encoders = {}
        self.feature_names = []

    def fit_transform(self, X_train: pd.DataFrame, y_train: pd.Series,
                      feature_types: Dict[str, str]) -> pd.DataFrame:
        """
        Fit and transform training data.
        Returns engineered feature DataFrame.
        """
        X = X_train.copy()

        # 1. Categorical encoding (target encoding for high-cardinality)
        X = self._encode_categoricals(X, y_train, feature_types, fit=True)

        # 2. Feature interactions (polynomial for top features)
        if self.config.get('enable_polynomial', True):
            X = self._add_polynomial_features(X, feature_types, fit=True)

        # 3. Feature scaling
        if self.config.get('enable_scaling', True):
            X = self._scale_features(X, fit=True)

        # 4. Feature selection (remove low-variance and redundant features)
        if self.config.get('enable_selection', True):
            X = self._select_features(X, y_train, fit=True)

        # 5. Dimensionality reduction (optional, for high-dim data)
        if self.config.get('enable_pca', False) and X.shape[1] > 50:
            X = self._apply_pca(X, fit=True)

        self.feature_names = list(X.columns)
        return X

    def transform(self, X: pd.DataFrame, feature_types: Dict[str, str]) -> pd.DataFrame:
        """Transform new data using fitted transformers."""
        X = X.copy()
        X = self._encode_categoricals(X, None, feature_types, fit=False)

        if self.poly is not None:
            X = self._add_polynomial_features(X, feature_types, fit=False)

        if self.scaler is not None:
            X = self._scale_features(X, fit=False)

        if self.selector is not None:
            X = self._select_features(X, None, fit=False)

        if self.pca is not None:
            X = self._apply_pca(X, fit=False)

        # Ensure same columns as training
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]

        return X

    # ─────────────────────────────────────────────────────────────────────

    def _encode_categoricals(self, X: pd.DataFrame, y: pd.Series,
                             feature_types: Dict[str, str], fit: bool) -> pd.DataFrame:
        """
        Encode categorical features.
        - Low cardinality (<10): one-hot encoding
        - High cardinality (>=10): target encoding (mean of target per category)
        """
        cat_cols = [c for c, t in feature_types.items() if t == 'categorical' and c in X.columns]

        for col in cat_cols:
            cardinality = X[col].nunique()

            if cardinality >= 10:
                # Target encoding for high-cardinality
                if fit:
                    if y is not None:
                        means = X[[col]].join(y.to_frame('_target')).groupby(col)['_target'].mean()
                        global_mean = y.mean() if self.task_type == 'regression' else 0.5
                        self.cat_encoders[col] = {'means': means, 'global_mean': global_mean}
                    else:
                        self.cat_encoders[col] = {'means': {}, 'global_mean': 0}

                encoder = self.cat_encoders.get(col, {})
                means = encoder.get('means', {})
                global_mean = encoder.get('global_mean', 0)
                X[col] = X[col].map(means).fillna(global_mean)

            else:
                # One-hot encoding for low-cardinality
                if fit:
                    dummies = pd.get_dummies(X[col], prefix=col, drop_first=True)
                    self.cat_encoders[col] = {'columns': list(dummies.columns)}
                    X = pd.concat([X.drop(columns=[col]), dummies], axis=1)
                else:
                    encoder = self.cat_encoders.get(col, {})
                    dummy_cols = encoder.get('columns', [])
                    dummies = pd.get_dummies(X[col], prefix=col, drop_first=True)
                    for dc in dummy_cols:
                        if dc not in dummies.columns:
                            dummies[dc] = 0
                    dummies = dummies[dummy_cols]
                    X = pd.concat([X.drop(columns=[col]), dummies], axis=1)

        return X

    def _add_polynomial_features(self, X: pd.DataFrame, feature_types: Dict[str, str],
                                  fit: bool) -> pd.DataFrame:
        numeric_cols = [c for c, t in feature_types.items()
                       if t == 'numeric' and c in X.columns]
        if len(numeric_cols) < 2:
            return X

        if fit:
            variances = X[numeric_cols].var().sort_values(ascending=False)
            self.poly_top_cols = list(variances.head(5).index)
            self.poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
            poly_features = self.poly.fit_transform(X[self.poly_top_cols])
            poly_names = [f'poly_{i}' for i in range(poly_features.shape[1])]
            poly_df = pd.DataFrame(poly_features, columns=poly_names, index=X.index)
            X = pd.concat([X, poly_df], axis=1)
        else:
            if self.poly is not None and self.poly_top_cols:
                # Use exactly the same columns as fit time
                available = [c for c in self.poly_top_cols if c in X.columns]
                if len(available) == len(self.poly_top_cols):
                    poly_features = self.poly.transform(X[self.poly_top_cols])
                    poly_names = [f'poly_{i}' for i in range(poly_features.shape[1])]
                    poly_df = pd.DataFrame(poly_features, columns=poly_names, index=X.index)
                    X = pd.concat([X, poly_df], axis=1)
        return X

    def _scale_features(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        if fit:
            self.scaler = RobustScaler()
            self.scaler_cols = list(X.columns)
            X_scaled = self.scaler.fit_transform(X)
            return pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        else:
            if self.scaler is not None:
                # Align columns to what scaler saw at fit time
                for c in self.scaler_cols:
                    if c not in X.columns:
                        X[c] = 0
                X_scaled = self.scaler.transform(X[self.scaler_cols])
                return pd.DataFrame(X_scaled, columns=self.scaler_cols, index=X.index)
            return X

    def _select_features(self, X: pd.DataFrame, y: pd.Series, fit: bool) -> pd.DataFrame:
        if fit:
            k = min(int(X.shape[1] * 0.8), 50, X.shape[1])
            if k >= X.shape[1]:
                self.selector = None
                return X
            score_func = f_regression if self.task_type == 'regression' else f_classif
            self.selector = SelectKBest(score_func=score_func, k=k)
            self.selector_cols = list(X.columns)   # remember input columns
            X_selected = self.selector.fit_transform(X, y)
            self.selected_cols = [self.selector_cols[i]
                                  for i in range(len(self.selector_cols))
                                  if self.selector.get_support()[i]]
            return pd.DataFrame(X_selected, columns=self.selected_cols, index=X.index)
        else:
            if self.selector is not None and self.selector_cols:
                # Align to fit-time input columns
                for c in self.selector_cols:
                    if c not in X.columns:
                        X[c] = 0
                X_aligned = X[self.selector_cols]
                X_selected = self.selector.transform(X_aligned)
                return pd.DataFrame(X_selected, columns=self.selected_cols, index=X.index)
            return X

    def _apply_pca(self, X: pd.DataFrame, fit: bool) -> pd.DataFrame:
        """
        Apply PCA to reduce dimensionality (keep 95% variance).
        Only used for very high-dimensional data.
        """
        if fit:
            self.pca = PCA(n_components=0.95, random_state=42)
            X_pca = self.pca.fit_transform(X)
            pca_cols = [f'pca_{i}' for i in range(X_pca.shape[1])]
            return pd.DataFrame(X_pca, columns=pca_cols, index=X.index)
        else:
            if self.pca is not None:
                X_pca = self.pca.transform(X)
                pca_cols = [f'pca_{i}' for i in range(X_pca.shape[1])]
                return pd.DataFrame(X_pca, columns=pca_cols, index=X.index)
            return X


def engineer_features(X_train: pd.DataFrame, y_train: pd.Series,
                     X_val: pd.DataFrame, X_test: pd.DataFrame,
                     feature_types: Dict[str, str],
                     task_type: str,
                     config: dict = None) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function to engineer features for train/val/test splits.

    Returns:
        X_train_eng, X_val_eng, X_test_eng
    """
    engineer = FeatureEngineer(task_type=task_type, config=config)
    X_train_eng = engineer.fit_transform(X_train, y_train, feature_types)
    X_val_eng = engineer.transform(X_val, feature_types)
    X_test_eng = engineer.transform(X_test, feature_types)
    return X_train_eng, X_val_eng, X_test_eng
