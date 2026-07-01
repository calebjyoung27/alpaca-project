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