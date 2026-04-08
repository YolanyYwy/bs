"""
Tabular Model Library
Unified fit_predict interface for regression and classification models.
Each function signature: fit_predict(X_train, y_train, X_test, params) -> predictions
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger(__name__)


def _encode_features(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Label-encode categorical columns in place, return numpy arrays."""
    from sklearn.preprocessing import LabelEncoder
    X_tr = X_train.copy()
    X_te = X_test.copy()
    for col in X_tr.columns:
        if X_tr[col].dtype == object or str(X_tr[col].dtype) == 'category':
            le = LabelEncoder()
            combined = pd.concat([X_tr[col], X_te[col]], axis=0).astype(str)
            le.fit(combined)
            X_tr[col] = le.transform(X_tr[col].astype(str))
            X_te[col] = le.transform(X_te[col].astype(str))
    return X_tr.values.astype(float), X_te.values.astype(float)


# ─────────────────────────── REGRESSION ────────────────────────────

def fit_predict_linear_regression(X_train, y_train, X_test, params):
    from sklearn.linear_model import LinearRegression
    Xtr, Xte = _encode_features(X_train, X_test)
    m = LinearRegression()
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_ridge(X_train, y_train, X_test, params):
    from sklearn.linear_model import Ridge
    Xtr, Xte = _encode_features(X_train, X_test)
    m = Ridge(alpha=params.get('alpha', 1.0), random_state=params.get('random_state', 42))
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_lasso(X_train, y_train, X_test, params):
    from sklearn.linear_model import Lasso
    Xtr, Xte = _encode_features(X_train, X_test)
    m = Lasso(alpha=params.get('alpha', 1.0), random_state=params.get('random_state', 42), max_iter=5000)
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_elasticnet(X_train, y_train, X_test, params):
    from sklearn.linear_model import ElasticNet
    Xtr, Xte = _encode_features(X_train, X_test)
    m = ElasticNet(
        alpha=params.get('alpha', 1.0),
        l1_ratio=params.get('l1_ratio', 0.5),
        random_state=params.get('random_state', 42),
        max_iter=5000
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_svr(X_train, y_train, X_test, params):
    from sklearn.svm import SVR
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte = _encode_features(X_train, X_test)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    m = SVR(C=params.get('C', 1.0), kernel=params.get('kernel', 'rbf'), gamma=params.get('gamma', 'scale'))
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_random_forest_reg(X_train, y_train, X_test, params):
    from sklearn.ensemble import RandomForestRegressor
    Xtr, Xte = _encode_features(X_train, X_test)
    m = RandomForestRegressor(
        n_estimators=params.get('n_estimators', 100),
        max_depth=params.get('max_depth', None),
        random_state=params.get('random_state', 42),
        n_jobs=-1
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_gradient_boosting_reg(X_train, y_train, X_test, params):
    from sklearn.ensemble import GradientBoostingRegressor
    Xtr, Xte = _encode_features(X_train, X_test)
    m = GradientBoostingRegressor(
        n_estimators=params.get('n_estimators', 100),
        learning_rate=params.get('learning_rate', 0.1),
        max_depth=params.get('max_depth', 3),
        random_state=params.get('random_state', 42)
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_xgboost_reg(X_train, y_train, X_test, params):
    try:
        from xgboost import XGBRegressor
        Xtr, Xte = _encode_features(X_train, X_test)
        m = XGBRegressor(
            n_estimators=params.get('n_estimators', 100),
            learning_rate=params.get('learning_rate', 0.1),
            max_depth=params.get('max_depth', 3),
            random_state=params.get('random_state', 42),
            verbosity=0
        )
        m.fit(Xtr, y_train)
        return m.predict(Xte)
    except ImportError:
        logger.warning("XGBoost not available, falling back to GradientBoosting")
        return fit_predict_gradient_boosting_reg(X_train, y_train, X_test, params)


def fit_predict_lightgbm_reg(X_train, y_train, X_test, params):
    try:
        import lightgbm as lgb
        Xtr, Xte = _encode_features(X_train, X_test)
        m = lgb.LGBMRegressor(
            n_estimators=params.get('n_estimators', 100),
            learning_rate=params.get('learning_rate', 0.1),
            max_depth=params.get('max_depth', -1),
            random_state=params.get('random_state', 42),
            verbose=-1
        )
        m.fit(Xtr, y_train)
        return m.predict(Xte)
    except ImportError:
        logger.warning("LightGBM not available, falling back to GradientBoosting")
        return fit_predict_gradient_boosting_reg(X_train, y_train, X_test, params)


def fit_predict_mlp_reg(X_train, y_train, X_test, params):
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte = _encode_features(X_train, X_test)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    hidden = params.get('hidden_layer_sizes', (100,))
    if isinstance(hidden, list):
        hidden = tuple(hidden)
    m = MLPRegressor(
        hidden_layer_sizes=hidden,
        max_iter=params.get('max_iter', 500),
        random_state=params.get('random_state', 42)
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


# ─────────────────────────── CLASSIFICATION ────────────────────────────

def fit_predict_logistic_regression(X_train, y_train, X_test, params):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte = _encode_features(X_train, X_test)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    m = LogisticRegression(
        C=params.get('C', 1.0),
        max_iter=params.get('max_iter', 1000),
        random_state=params.get('random_state', 42)
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_decision_tree(X_train, y_train, X_test, params):
    from sklearn.tree import DecisionTreeClassifier
    Xtr, Xte = _encode_features(X_train, X_test)
    m = DecisionTreeClassifier(
        max_depth=params.get('max_depth', None),
        random_state=params.get('random_state', 42)
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_random_forest_clf(X_train, y_train, X_test, params):
    from sklearn.ensemble import RandomForestClassifier
    Xtr, Xte = _encode_features(X_train, X_test)
    m = RandomForestClassifier(
        n_estimators=params.get('n_estimators', 100),
        max_depth=params.get('max_depth', None),
        random_state=params.get('random_state', 42),
        n_jobs=-1
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_gradient_boosting_clf(X_train, y_train, X_test, params):
    from sklearn.ensemble import GradientBoostingClassifier
    Xtr, Xte = _encode_features(X_train, X_test)
    m = GradientBoostingClassifier(
        n_estimators=params.get('n_estimators', 100),
        learning_rate=params.get('learning_rate', 0.1),
        max_depth=params.get('max_depth', 3),
        random_state=params.get('random_state', 42)
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_xgboost_clf(X_train, y_train, X_test, params):
    try:
        from xgboost import XGBClassifier
        from sklearn.preprocessing import LabelEncoder
        Xtr, Xte = _encode_features(X_train, X_test)
        le = LabelEncoder()
        y_enc = le.fit_transform(y_train)
        m = XGBClassifier(
            n_estimators=params.get('n_estimators', 100),
            learning_rate=params.get('learning_rate', 0.1),
            max_depth=params.get('max_depth', 3),
            random_state=params.get('random_state', 42),
            verbosity=0,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        m.fit(Xtr, y_enc)
        return le.inverse_transform(m.predict(Xte))
    except ImportError:
        logger.warning("XGBoost not available, falling back to GradientBoosting")
        return fit_predict_gradient_boosting_clf(X_train, y_train, X_test, params)


def fit_predict_lightgbm_clf(X_train, y_train, X_test, params):
    try:
        import lightgbm as lgb
        Xtr, Xte = _encode_features(X_train, X_test)
        m = lgb.LGBMClassifier(
            n_estimators=params.get('n_estimators', 100),
            learning_rate=params.get('learning_rate', 0.1),
            max_depth=params.get('max_depth', -1),
            random_state=params.get('random_state', 42),
            verbose=-1
        )
        m.fit(Xtr, y_train)
        return m.predict(Xte)
    except ImportError:
        logger.warning("LightGBM not available, falling back to GradientBoosting")
        return fit_predict_gradient_boosting_clf(X_train, y_train, X_test, params)


def fit_predict_knn(X_train, y_train, X_test, params):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte = _encode_features(X_train, X_test)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    m = KNeighborsClassifier(n_neighbors=params.get('n_neighbors', 5))
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_naive_bayes(X_train, y_train, X_test, params):
    from sklearn.naive_bayes import GaussianNB
    Xtr, Xte = _encode_features(X_train, X_test)
    m = GaussianNB()
    m.fit(Xtr, y_train)
    return m.predict(Xte)


def fit_predict_mlp_clf(X_train, y_train, X_test, params):
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte = _encode_features(X_train, X_test)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    hidden = params.get('hidden_layer_sizes', (100,))
    if isinstance(hidden, list):
        hidden = tuple(hidden)
    m = MLPClassifier(
        hidden_layer_sizes=hidden,
        max_iter=params.get('max_iter', 500),
        random_state=params.get('random_state', 42)
    )
    m.fit(Xtr, y_train)
    return m.predict(Xte)


# ─────────────────────────── REGISTRY ────────────────────────────

REGRESSION_MODEL_FUNCTIONS = {
    "LinearRegression": fit_predict_linear_regression,
    "Ridge": fit_predict_ridge,
    "Lasso": fit_predict_lasso,
    "ElasticNet": fit_predict_elasticnet,
    "SVR": fit_predict_svr,
    "RandomForest": fit_predict_random_forest_reg,
    "GradientBoosting": fit_predict_gradient_boosting_reg,
    "XGBoost": fit_predict_xgboost_reg,
    "LightGBM": fit_predict_lightgbm_reg,
    "MLP": fit_predict_mlp_reg,
}

CLASSIFICATION_MODEL_FUNCTIONS = {
    "LogisticRegression": fit_predict_logistic_regression,
    "DecisionTree": fit_predict_decision_tree,
    "RandomForest": fit_predict_random_forest_clf,
    "GradientBoosting": fit_predict_gradient_boosting_clf,
    "XGBoost": fit_predict_xgboost_clf,
    "LightGBM": fit_predict_lightgbm_clf,
    "KNN": fit_predict_knn,
    "NaiveBayes": fit_predict_naive_bayes,
    "MLP": fit_predict_mlp_clf,
}


def get_tabular_model_function(model_name: str, task_type: str):
    """Return the fit_predict function for the given model and task type."""
    if task_type == 'regression':
        fn = REGRESSION_MODEL_FUNCTIONS.get(model_name)
    else:
        fn = CLASSIFICATION_MODEL_FUNCTIONS.get(model_name)
    if fn is None:
        raise ValueError(f"Unknown model '{model_name}' for task_type='{task_type}'")
    return fn
