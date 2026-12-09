"""
Step 1: Fetch historical stock data and save it locally as a CSV file.
Run this once per stock (or re-run whenever you want fresher data).

By default this downloads the last 30 years of daily data. Stocks that
have not existed that long (or that Yahoo Finance holds less history for)
simply return everything available.
"""

import os

from datetime import date

import yfinance as yf

YEARS = 30  # default amount of history to download


def years_ago(n, today=None):
    """Date n years before today (handles Feb 29)."""
    today = today or date.today()
    try:
        return today.replace(year=today.year - n)
    except ValueError:                      # Feb 29 -> Feb 28
        return today.replace(year=today.year - n, day=28)


def fetch_and_save(ticker, start=None, end=None, years=YEARS, save_dir="data"):
    """Download daily OHLCV data and save to data/<ticker>.csv.

    start : explicit start date (YYYY-MM-DD). If None, uses `years` back from today.
    end   : explicit end date. If None, uses today.
    """
    if start is None:
        start = years_ago(years).isoformat()
    if end is None:
        end = date.today().isoformat()

    os.makedirs(save_dir, exist_ok=True)

    df = yf.download(ticker, start=start, end=end, progress=True)
    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Check the symbol.")

    filepath = os.path.join(save_dir, f"{ticker}.csv")
    df.to_csv(filepath)
    first = str(df.index.min())[:10]
    print(f"Saved {len(df)} rows for {ticker} ({first} to {end}) -> {filepath}")
    if first > start[:4] + "-12-31":
        print(f"Note: {ticker} has data only from {first}; less than {years} years available.")
    return filepath


if __name__ == "__main__":
    fetch_and_save("MSFT")   # last 30 years
