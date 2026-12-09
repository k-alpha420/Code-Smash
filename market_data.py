"""
Market context: fetch broad-market series (index, volatility index, interest rates,
currency) and turn them into features that sit next to the stock's own features.

    python market_data.py MSFT          # saves data/market/US_context.csv
    python market_data.py RELIANCE.NS   # saves data/market/IN_context.csv

The context file is shared by every ticker in the same region, so it is fetched once.

TIMING (why this does not leak): every row is a daily CLOSE. The model predicts
"is the close after date t higher than the close on date t?", i.e. it is used after
all of date t's markets have closed and before the stock's next open. Everything
dated <= t is known by then (including a US close that happens after an Indian or
European close). Series are aligned to the stock's own trading calendar by carrying
the last known value forward, never by looking ahead. Run the live prediction after
the US close if you use a non-US stock with US context.
"""

import os
import sys
from datetime import date

import numpy as np
import pandas as pd
import yfinance as yf

from data_fetch import YEARS, years_ago

# role -> Yahoo symbol. Roles not available for a region are simply left out.
REGIONS = {
    "US": {"Index": "^GSPC", "VIX": "^VIX", "Rates": "^TNX"},
    "IN": {"Index": "^NSEI", "VIX": "^INDIAVIX", "FX": "USDINR=X", "Global": "^GSPC"},
    "GLOBAL": {"Index": "^GSPC", "VIX": "^VIX", "Rates": "^TNX"},   # any other exchange
}

CONTEXT_INFO = {
    "Mkt_Ret_1d": "Market index % change today",
    "Mkt_Ret_5d": "Market index % change over 5 days",
    "Mkt_Ret_20d": "Market index % change over 20 days",
    "Mkt_Dist_MA50": "How far the market index is from its 50-day average (%)",
    "Rel_Ret_5d": "Stock's 5-day % change minus the market's (relative strength)",
    "Beta_60d": "Sensitivity of the stock to the market over the last 60 days",
    "Glb_Ret_1d": "S&P 500 % change today (global risk mood, for non-US stocks)",
    "Glb_Ret_5d": "S&P 500 % change over 5 days",
    "VIX_Level": "Volatility ('fear') index level",
    "VIX_Chg_5d": "% change in the volatility index over 5 days",
    "VIX_vs_MA20": "Volatility index vs its 20-day average (%)",
    "Rate_Chg_5d": "Change in the 10-year US yield over 5 days (percentage points)",
    "FX_Ret_5d": "USD/INR % change over 5 days",
    "FX_Ret_20d": "USD/INR % change over 20 days",
}
CONTEXT_FEATURES = list(CONTEXT_INFO)


def region_for(ticker):
    t = ticker.upper()
    if t.endswith((".NS", ".BO")):
        return "IN"
    if "." in t:                            # other exchange suffix, e.g. .L, .T, .TO
        return "GLOBAL"
    return "US"


def context_path(ticker, data_dir="data"):
    return os.path.join(data_dir, "market", f"{region_for(ticker)}_context.csv")


def _close_series(df):
    close = df["Close"]
    return close.iloc[:, 0] if isinstance(close, pd.DataFrame) else close


def fetch_market_context(ticker, start=None, end=None, years=YEARS, data_dir="data"):
    """Download the context series for the ticker's region -> data/market/<REGION>_context.csv."""
    start = start or years_ago(years).isoformat()
    end = end or date.today().isoformat()
    region = region_for(ticker)
    cols = {}
    for role, symbol in REGIONS[region].items():
        df = yf.download(symbol, start=start, end=end, progress=False)
        if df.empty:
            print(f"Warning: no data for {role} ({symbol}); that feature group will be skipped.")
            continue
        cols[role] = _close_series(df)
    if not cols:
        raise ValueError(f"No market context data could be downloaded for region {region}.")
    ctx = pd.DataFrame(cols).sort_index().dropna(how="all")
    ctx.index = pd.to_datetime(ctx.index).tz_localize(None)
    ctx.index.name = "Date"
    os.makedirs(os.path.join(data_dir, "market"), exist_ok=True)
    path = context_path(ticker, data_dir)
    ctx.to_csv(path)
    print(f"Saved market context ({', '.join(ctx.columns)}) {len(ctx)} rows -> {path}")
    return path


def load_context(ticker, data_dir="data"):
    path = context_path(ticker, data_dir)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"No market context data for {ticker} (region {region_for(ticker)}). "
            f"Run:  python market_data.py {ticker}")
    ctx = pd.read_csv(path, index_col=0, parse_dates=True)
    ctx = ctx.apply(pd.to_numeric, errors="coerce")
    return ctx[~ctx.index.duplicated(keep="last")].sort_index()


def build_context(close, ticker, data_dir="data", raw=None):
    """Context features on the stock's own trading days.

    close : the stock's Close series (DatetimeIndex)
    raw   : optional pre-loaded context DataFrame (used by tests); default reads the file.
    Every feature at date t uses only data dated <= t.
    """
    raw = load_context(ticker, data_dir) if raw is None else raw
    # last known value as of each stock trading day (forward fill only, never backward)
    al = raw.reindex(raw.index.union(close.index)).ffill().reindex(close.index)
    ret = close.pct_change()
    out = pd.DataFrame(index=close.index)

    if "Index" in al:
        m = al["Index"]
        mret = m.pct_change()
        out["Mkt_Ret_1d"], out["Mkt_Ret_5d"], out["Mkt_Ret_20d"] = mret, m.pct_change(5), m.pct_change(20)
        out["Mkt_Dist_MA50"] = m / m.rolling(50).mean() - 1
        out["Rel_Ret_5d"] = close.pct_change(5) - m.pct_change(5)
        out["Beta_60d"] = ret.rolling(60).cov(mret) / mret.rolling(60).var()
    if "Global" in al:
        g = al["Global"]
        out["Glb_Ret_1d"], out["Glb_Ret_5d"] = g.pct_change(), g.pct_change(5)
    if "VIX" in al:
        v = al["VIX"]
        out["VIX_Level"], out["VIX_Chg_5d"] = v, v.pct_change(5)
        out["VIX_vs_MA20"] = v / v.rolling(20).mean() - 1
    if "Rates" in al:
        out["Rate_Chg_5d"] = al["Rates"].diff(5)
    if "FX" in al:
        out["FX_Ret_5d"], out["FX_Ret_20d"] = al["FX"].pct_change(5), al["FX"].pct_change(20)

    out = out.replace([np.inf, -np.inf], np.nan)
    return out.dropna(axis=1, how="all")           # skip groups with no usable data


if __name__ == "__main__":
    fetch_market_context(sys.argv[1].upper() if len(sys.argv) > 1 else "AAPL")
