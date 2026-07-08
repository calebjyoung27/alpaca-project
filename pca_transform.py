"""
Applies PCA to the technical-indicator feature matrix from features.py,
keeping only as many components as needed to explain >= 80% of the total
variance.
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def apply_pca(X: pd.DataFrame, variance_threshold: float = 0.80) -> dict:
    if X.isna().any().any():
        raise ValueError(
            "X contains NaN values. Call X.dropna() before passing it to apply_pca() "
            "-- PCA cannot handle missing values."
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    max_components = min(X_scaled.shape[0], X_scaled.shape[1])
    pca_full = PCA(n_components=max_components)
    components_full = pca_full.fit_transform(X_scaled)

    cumulative = np.cumsum(pca_full.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative, variance_threshold) + 1)
    n_components = min(n_components, max_components)  # safety clamp

    components_df = pd.DataFrame(
        components_full[:, :n_components],
        index=X.index,
        columns=[f"PC{i + 1}" for i in range(n_components)],
    )

    return {
        "components": components_df,
        "n_components": n_components,
        "explained_variance_ratio": pca_full.explained_variance_ratio_[:n_components],
        "cumulative_variance": cumulative[:n_components],
        "scaler": scaler,
        "pca": pca_full,
    }


def print_pca_summary(pca_result: dict) -> None:
    n = pca_result["n_components"]
    ratios = pca_result["explained_variance_ratio"]
    cumulative = pca_result["cumulative_variance"]

    print(f"Kept {n} component(s) to reach >= 80% cumulative explained variance:\n")
    for i in range(n):
        print(f"  PC{i + 1}: {ratios[i]:.2%} of variance  (cumulative: {cumulative[i]:.2%})")