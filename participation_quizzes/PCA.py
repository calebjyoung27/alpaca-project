import pandas as pd
import yfinance as yf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

goog = yf.download("GOOG", start="2008-01-01", end="2018-01-01")

returns = goog["Close"].pct_change()

X = pd.DataFrame(index=goog.index)
X["returns"] = returns
X["roll_mean_10"] = goog["Close"].rolling(window=10).mean()
X["roll_std_10"] = goog["Close"].rolling(window=10).std()
X["roll_mean_20"] = goog["Close"].rolling(window=20).mean()
X["roll_std_20"] = goog["Close"].rolling(window=20).std()

X = X.dropna()

X_scaled = StandardScaler().fit_transform(X)

pca = PCA(n_components=2)
principal_components = pca.fit_transform(X_scaled)

goog = goog.loc[X.index]
goog[["PC1", "PC2"]] = principal_components

print("Explained variance ratio:", pca.explained_variance_ratio_)
print(f"PC1 explains {pca.explained_variance_ratio_[0]:.2%} of the variance")
print(f"PC2 explains {pca.explained_variance_ratio_[1]:.2%} of the variance")
print(f"Together, PC1 + PC2 explain {pca.explained_variance_ratio_.sum():.2%} of the variance")

print("\nFirst few rows of the reduced dataset:")
print(goog[["PC1", "PC2"]].head())