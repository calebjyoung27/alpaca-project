Homework 1:

alpaca_connector.py pulls OHLCV data and streams bid/ask quotes.
UI.py opens a UI which allows the user to type in a ticker and
displays live bid, ask, and last trade.
requirements.txt contains the packages required to run the files.
UI_screenshot.png is, in fact, a screenshot of the UI.

To use, run python -m pip install -r requirements.txt. Then,
you can just run alpaca_connector.py to pull the data. To use the
UI, run python -m streamlit run UI.py.



Homework 2:

backtester.py dictates the rules of the backtesting engine and
allows it to be run.
indicators.py contains functions to calculate each of the
indicators used between the three strategies.
metrics.py calculates the evaluation statistics of the strategies.
strategies.py contains the rules of how the three strategies each
operate.
backtest_demo.py brings it all together and runs each of the
three strategies on the backtesting engine, calculates the results
of each, and prints the required charts.

To use, run python -m pip install -r requirements.txt and then
simply run backtest_demo.py.



Homework 3:

Added some indicators to indicators so satisfy requirements and
P&L tracking to backtester.py.

features.py takes OHLCV data for a ticker and creates a dataframe
with indicators, log returns, and rolling statistics.
pca_transform.py takes the feature matrix and determines which
features cumulatively explain >80% of the variance.
model.py creates the actual model.
ml_backtest_demo.py runs the backtest on the ML model.
train_and_save_model.py trains and saves the model for use in
Alpaca paper trading.
paper_trading_demo.py runs the paper trading functionality.

To use, run python -m pip install -r requirements.txt, and then
run train_and_save_model.py, ml_backtest_demo.py, and
paper_trading_demo.py, all with the same chosen ticker.

The demo video is also included in the repository under
Homework 3 Demo Video.mkv.