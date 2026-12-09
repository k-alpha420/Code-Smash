"""
Data preprocessing: cleans raw OHLCV data, SAVES the cleaned file to disk,
and produces a report of exactly what was checked and what was changed.

Outputs (per ticker) in data/processed/:
    <TICKER>_cleaned.csv           cleaned price data
    <TICKER>_cleaning_report.txt   human-readable change report
"""

import os
import pandas as pd

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]
PROCESSED_DIR = os.path.join("data", "processed")
EXTREME_MOVE = 0.40  # daily moves above 40% are flagged (kept, not deleted)


def flatten_columns(df):
    """yfinance can return MultiIndex columns like ('Close', 'AAPL') even
    for a single ticker. Flatten to plain 'Close'."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = df.columns.get_level_values(0)
        df.columns.name = None
    return df


def read_price_csv(path):
    """Read a saved price CSV. Tolerates the extra 'Ticker'/'Date' header rows that
    some yfinance versions write, so the index is always real dates and prices numeric."""
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, format="ISO8601", errors="coerce")
    df = df[df.index.notna()]                  # drops the junk header rows
    df.index.name = "Date"
    for col in df.columns:                     # strings -> numbers where possible
        try:
            df[col] = pd.to_numeric(df[col])
        except (ValueError, TypeError):
            pass                               # genuinely bad values: reported by cleaning
    return df


def clean_data_with_report(df):
    """Clean raw OHLCV data. Returns (cleaned_df, report_dict)."""
    steps = []
    notes = []
    rows_before = len(df)

    if isinstance(df.columns, pd.MultiIndex):
        notes.append("Flattened MultiIndex column headers (e.g. ('Close','AAPL') -> 'Close').")
    df = flatten_columns(df).copy()

    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing expected columns: {missing_cols}")

    # 1. Convert to numeric
    coerced = 0
    for col in REQUIRED:
        before = int(df[col].notna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        coerced += before - int(df[col].notna().sum())
    steps.append({"step": "Convert columns to numeric", "rows_removed": 0,
                  "detail": f"{coerced} non-numeric values turned into missing values"})

    # 2. Missing values
    missing_by_col = {c: int(df[c].isna().sum()) for c in REQUIRED}
    n = len(df)
    df = df.dropna(subset=REQUIRED)
    steps.append({"step": "Drop rows with missing values", "rows_removed": n - len(df),
                  "detail": "missing per column: " + ", ".join(f"{c}={v}" for c, v in missing_by_col.items())})

    # 3. Non-positive prices
    n = len(df)
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    steps.append({"step": "Drop rows with zero/negative prices", "rows_removed": n - len(df),
                  "detail": "Open/High/Low/Close must be > 0"})

    # 4. Negative volume
    n = len(df)
    df = df[df["Volume"] >= 0]
    steps.append({"step": "Drop rows with negative volume", "rows_removed": n - len(df),
                  "detail": "Volume must be >= 0"})

    # 5. High < Low
    n = len(df)
    df = df[df["High"] >= df["Low"]]
    steps.append({"step": "Drop rows where High < Low", "rows_removed": n - len(df),
                  "detail": "Invalid candles"})

    # 6. Duplicate dates
    n = len(df)
    df = df[~df.index.duplicated(keep="last")]
    steps.append({"step": "Drop duplicate dates", "rows_removed": n - len(df),
                  "detail": "kept the last entry per date"})

    # 7. Sort by date
    if not df.index.is_monotonic_increasing:
        notes.append("Rows were out of order and have been sorted by date.")
    df = df.sort_index()
    steps.append({"step": "Sort by date", "rows_removed": 0,
                  "detail": "oldest -> newest"})

    # 8. Flag (but keep) extreme daily moves, e.g. stock splits
    moves = df["Close"].pct_change().abs()
    flagged = moves[moves > EXTREME_MOVE]
    dates = [d.strftime("%Y-%m-%d") if hasattr(d, "strftime") else str(d)
             for d in flagged.index[:5]]
    steps.append({"step": f"Flag daily moves > {int(EXTREME_MOVE*100)}%", "rows_removed": 0,
                  "detail": (f"{len(flagged)} flagged, kept (dates: {', '.join(dates)})"
                             if len(flagged) else "none found")})

    report = {
        "rows_before": int(rows_before),
        "rows_after": int(len(df)),
        "date_start": str(df.index.min())[:10] if len(df) else "n/a",
        "date_end": str(df.index.max())[:10] if len(df) else "n/a",
        "steps": steps,
        "notes": notes,
    }
    return df, report


def clean_data(df):
    """Convenience wrapper: cleaned DataFrame only."""
    return clean_data_with_report(df)[0]


def format_report(report, ticker=""):
    lines = [f"DATA CLEANING REPORT {ticker}".strip(), "=" * 50,
             f"Rows before : {report['rows_before']}",
             f"Rows after  : {report['rows_after']}",
             f"Rows removed: {report['rows_before'] - report['rows_after']}",
             f"Date range  : {report['date_start']} to {report['date_end']}",
             "", "Steps:"]
    for s in report["steps"]:
        lines.append(f"  - {s['step']}: removed {s['rows_removed']} | {s['detail']}")
    if report["notes"]:
        lines += ["", "Other changes:"] + [f"  - {n}" for n in report["notes"]]
    return "\n".join(lines)


def save_processed(df, ticker, report, processed_dir=PROCESSED_DIR):
    """Write the cleaned CSV and the text report. Returns (csv_path, report_path)."""
    os.makedirs(processed_dir, exist_ok=True)
    csv_path = os.path.join(processed_dir, f"{ticker}_cleaned.csv")
    report_path = os.path.join(processed_dir, f"{ticker}_cleaning_report.txt")
    df.to_csv(csv_path)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(format_report(report, ticker))
    return csv_path, report_path


def preprocess_and_save(ticker, data_dir="data", processed_dir=PROCESSED_DIR):
    """Load raw data/<ticker>.csv, clean it, save outputs, print the report."""
    raw_path = os.path.join(data_dir, f"{ticker}.csv")
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"No local data found for {ticker}. Run data_fetch.py first.")
    raw = read_price_csv(raw_path)
    df, report = clean_data_with_report(raw)
    csv_path, report_path = save_processed(df, ticker, report, processed_dir)
    print(format_report(report, ticker))
    print(f"\nCleaned data saved   -> {csv_path}")
    print(f"Cleaning report saved -> {report_path}")
    return df, report


if __name__ == "__main__":
    preprocess_and_save("AAPL")
