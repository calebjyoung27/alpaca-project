"""
Trains a Gradient Boosting classifier to predict next-day price direction,
using the PCA components from pca_transform.py as input features, and
converts its predicted probabilities into a long/flat trading signal.
"""

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier


def create_binary_target(close: pd.Series) -> pd.Series:
    """
    Binary target: 1 if the *next* day's return is positive, else 0.
    """
    next_day_return = close.shift(-1) / close - 1
    target = (next_day_return > 0).astype(float).where(next_day_return.notna())
    return target.rename("target")


def time_based_split(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2):
    split_idx = int(len(X) * (1 - test_size))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    return X_train, X_test, y_train, y_test


def train_gradient_boosting(X_train: pd.DataFrame, y_train: pd.Series, **kwargs) -> GradientBoostingClassifier:
    model = GradientBoostingClassifier(random_state=42, **kwargs)
    model.fit(X_train, y_train)
    return model


def generate_signal(model: GradientBoostingClassifier, X: pd.DataFrame, threshold: float = 0.6) -> pd.DataFrame:
    prob_up = model.predict_proba(X)[:, 1]
    signal = (prob_up > threshold).astype(int)
    return pd.DataFrame({"prob_up": prob_up, "signal": signal}, index=X.index)