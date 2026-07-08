import os

import joblib

from features import build_features
from pca_transform import apply_pca, print_pca_summary
from model import create_binary_target, time_based_split, train_gradient_boosting
from ml_backtest_demo import fetch_data, get_symbol, LOOKBACK_DAYS

MODELS_DIR = "models"

if __name__ == "__main__":
    symbol = get_symbol()

    print(f"\nFetching {LOOKBACK_DAYS} days of daily bars for {symbol}...")
    df = fetch_data(symbol, LOOKBACK_DAYS)
    print(f"Got {len(df)} bars.")

    feats = build_features(df).dropna()
    print(f"Feature matrix shape: {feats.shape}")

    pca_result = apply_pca(feats, variance_threshold=0.80)
    print()
    print_pca_summary(pca_result)
    X = pca_result["components"]

    target = create_binary_target(df["close"]).reindex(X.index)
    valid_idx = target.dropna().index
    X = X.loc[valid_idx]
    y = target.loc[valid_idx]

    X_train, X_test, y_train, y_test = time_based_split(X, y, test_size=0.2)
    model = train_gradient_boosting(X_train, y_train)

    from sklearn.metrics import accuracy_score
    print(f"\nTrain accuracy: {accuracy_score(y_train, model.predict(X_train)):.4f}")
    print(f"Test accuracy:  {accuracy_score(y_test, model.predict(X_test)):.4f}")

    os.makedirs(MODELS_DIR, exist_ok=True)
    pipeline_path = os.path.join(MODELS_DIR, f"{symbol}_pipeline.joblib")
    joblib.dump(
        {
            "model": model,
            "scaler": pca_result["scaler"],
            "pca": pca_result["pca"],
            "n_components": pca_result["n_components"],
            "feature_columns": list(feats.columns),
            "symbol": symbol,
        },
        pipeline_path,
    )
    print(f"\nSaved trained pipeline to {pipeline_path}")
    print("Run paper_trading_demo.py next to generate today's live signal and submit a paper order.")