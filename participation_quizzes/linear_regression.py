import yfinance as yf
from sklearn.linear_model import LinearRegression
goog = yf.download("GOOG", "2008-01-01", "2018-01-01")
