"""
Step 2-4: Load stored data, clean it, engineer features, COMPARE several ML
models, pick the best one, and save it for fast prediction later.

Usage:
    python train_model.py              # next-day direction for AAPL
    python train_model.py MSFT         # any ticker you already fetched
    python train_model.py MSFT 5       # 5-days-ahead direction instead of next day
    python train_model.py MSFT 1 --context   # add market context (run market_data.py first)
"""

import argparse
import os
import sys
import json
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone

from data_preprocessing import preprocess_and_save, PROCESSED_DIR
from market_data import CONTEXT_FEATURES, build_context, region_for
from model_comparison import (BASELINE, cross_validate_models, holdout_scores,
                              select_best, get_candidates, evaluate_fit, generate_report)

HORIZON = 1          # predict whether the close is higher this many trading days ahead
# Scale-free features: they mean the same thing in 2016 and 2025, unlike raw price levels.
FEATURES = ["Ret_1d", "Ret_lag1", "Ret_lag2", "Ret_5d", "Ret_20d", "Dist_MA10", "Dist_MA50",
            "Vol_10d", "Vol_ratio", "Volume_ratio", "Range", "RSI14"]


def feature_columns(df):
    """Price features, plus whichever market-context features are present in df."""
    return FEATURES + [c for c in CONTEXT_FEATURES if c in df.columns]


def file_tag(ticker, horizon=HORIZON, context=False):
    """Name used for saved files; the default next-day price-only setup keeps the plain ticker."""
    base = ticker if horizon == 1 else f"{ticker}_{horizon}d"
    return base + "_ctx" if context else base


def load_data(ticker, data_dir="data"):
    """Load previously saved raw CSV data for a ticker."""
    filepath = os.path.join(data_dir, f"{ticker}.csv")
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"No local data found for {ticker}. Run data_fetch.py first.")
    return pd.read_csv(filepath, index_col=0, parse_dates=True)


def engineer_features(df, training=True, horizon=HORIZON, context=None):
    """Build features from past/current data only, plus the Up/Down label.

    Target = 1 if the close `horizon` days from now is higher than today's close.
    training=True  -> drop the last `horizon` rows (their future is unknown).
    training=False -> keep the latest day so it can be used for prediction.
    context        -> optional DataFrame from market_data.build_context (same dates);
                      its columns become extra features.
    """
    df = df.copy()
    c = df["Close"]
    ret = c.pct_change()
    df["MA10"], df["MA50"] = c.rolling(10).mean(), c.rolling(50).mean()     # kept for charts
    df["Ret_1d"], df["Ret_lag1"], df["Ret_lag2"] = ret, ret.shift(1), ret.shift(2)
    df["Ret_5d"], df["Ret_20d"] = c.pct_change(5), c.pct_change(20)
    df["Dist_MA10"] = c / df["MA10"] - 1                       # how far price is from its averages
    df["Dist_MA50"] = c / df["MA50"] - 1
    df["Vol_10d"] = ret.rolling(10).std()                      # volatility of returns, not of prices
    df["Vol_ratio"] = ret.rolling(5).std() / ret.rolling(20).std()      # is volatility rising?
    df["Volume_ratio"] = df["Volume"] / df["Volume"].rolling(20).mean()  # volume vs its recent norm
    df["Range"] = (df["High"] - df["Low"]) / c                 # intraday range
    gain = c.diff().clip(lower=0).rolling(14).mean()
    loss = (-c.diff().clip(upper=0)).rolling(14).mean()
    df["RSI14"] = 100 - 100 / (1 + gain / loss)
    if context is not None:
        new = [c for c in context.columns if c not in df.columns]
        df = df.join(context.reindex(df.index)[new])
    cols = feature_columns(df)
    df[cols] = df[cols].replace([np.inf, -np.inf], np.nan)           # e.g. zero-volume days

    future = c.shift(-horizon)
    df["Target"] = (future > c).astype(float).where(future.notna())

    df = df.dropna(subset=cols)
    if training:
        df = df.dropna(subset=["Target"])
        df = df.assign(Target=df["Target"].astype(int))
    return df


def _paths(tag, model_dir):
    return (os.path.join(model_dir, f"{tag}_best_model.pkl"),
            os.path.join(model_dir, f"{tag}_best_model.json"),
            os.path.join(PROCESSED_DIR, f"{tag}_model_comparison.csv"))


def load_best_model(ticker, model_dir="models", horizon=HORIZON, use_context=False):
    """Return (model, metadata) for the saved best model."""
    model_path, meta_path, _ = _paths(file_tag(ticker, horizon, use_context), model_dir)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No trained model found for {ticker}. Run train_model.py first.")
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    return joblib.load(model_path), meta


def train_and_save(ticker, data_dir="data", model_dir="models", horizon=HORIZON, use_context=False):
    """Compare all candidate models, pick the best, save it + the comparison.

    use_context=True adds market-context features (index, VIX, ...) from
    data/market/<REGION>_context.csv; files are saved with a '_ctx' tag so the
    price-only results are kept side by side for comparison.
    """
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    tag, purge = file_tag(ticker, horizon, use_context), horizon - 1

    # Cleans raw data, saves data/processed/<ticker>_cleaned.csv + report, prints changes
    df, _ = preprocess_and_save(ticker, data_dir)

    rows_clean = len(df)
    context = build_context(df["Close"], ticker, data_dir) if use_context else None
    df = engineer_features(df, training=True, horizon=horizon, context=context)
    feats = feature_columns(df)
    features_path = os.path.join(PROCESSED_DIR, f"{tag}_features.csv")
    df.to_csv(features_path)
    print("\nFEATURE ENGINEERING")
    print(f"  Target         : is the close {horizon} trading day(s) ahead higher than today's?")
    print(f"  Features added : {', '.join(feats)} (+ Target label)")
    if use_context:
        print(f"  Market context : {region_for(ticker)} region, {len(feats) - len(FEATURES)} extra features")
    print(f"  Rows           : {rows_clean} -> {len(df)} "
          f"({rows_clean - len(df)} dropped: rolling-window warm-up + last {horizon} day(s) have no label)")
    print(f"  Saved          -> {features_path}\n")

    if len(df) < 200:
        raise ValueError(f"Only {len(df)} usable rows for {ticker} -- need at least 200 "
                         "to compare models reliably. Fetch more history.")

    X, y = df[feats], df["Target"]

    # Chronological split: oldest 80% for model selection, newest 20% untouched holdout.
    # For multi-day targets, `purge` rows before the cut are not trained on: their labels
    # look into the test period and would leak.
    split = int(len(df) * 0.8)
    X_dev, X_test = X.iloc[:split], X.iloc[split:]
    y_dev, y_test = y.iloc[:split], y.iloc[split:]
    fit_n = len(X_dev) - purge

    print("MODEL COMPARISON (walk-forward cross-validation on older 80%, "
          "then scored on newest 20%)...")
    cv = cross_validate_models(X_dev, y_dev, n_splits=5, gap=purge)
    test = holdout_scores(X_dev.iloc[:fit_n], y_dev.iloc[:fit_n], X_test, y_test)
    results = cv.merge(test, on="Model")

    baseline_cv = results.loc[results["Model"] == BASELINE, "CV Accuracy"].iloc[0]
    results["Edge vs Baseline (pp)"] = (results["CV Accuracy"] - baseline_cv) * 100

    best_name = select_best(results)
    results["Selected"] = results["Model"].eq(best_name).map({True: "BEST", False: ""})
    fits = evaluate_fit(results)
    results["Verdict"] = results["Model"].map(lambda m: fits[m]["verdict"] if m in fits else "BASELINE")
    results = results.sort_values("CV Accuracy", ascending=False).reset_index(drop=True)

    comp_path = _paths(tag, model_dir)[2]
    results.round(4).to_csv(comp_path, index=False)

    show = results[["Model", "CV Accuracy", "CV F1", "CV ROC-AUC", "Test Accuracy",
                    "Test F1", "Test ROC-AUC", "Edge vs Baseline (pp)", "Verdict", "Selected"]].copy()
    for c in ["CV Accuracy", "CV F1", "Test Accuracy", "Test F1"]:
        show[c] = (show[c] * 100).round(2)
    print(show.round(3).to_string(index=False))
    print(f"\n  Comparison saved -> {comp_path}")

    # Written explanation of which models fit well and why
    report_text = generate_report(results, best_name, tag, len(df), len(X_test))
    report_path = os.path.join(PROCESSED_DIR, f"{tag}_model_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print("\n" + report_text)
    print(f"\n  Report saved     -> {report_path}")

    best = results[results["Model"] == best_name].iloc[0]
    beats = bool(best["CV Accuracy"] > baseline_cv)
    print(f"\n  BEST MODEL: {best_name}  "
          f"(CV accuracy {best['CV Accuracy']*100:.2f}%, "
          f"unseen test accuracy {best['Test Accuracy']*100:.2f}%, "
          f"baseline {baseline_cv*100:.2f}%)")
    if not beats:
        print("  WARNING: no model beat the always-majority baseline on cross-validation. "
              "Treat predictions as weak signals.")

    # Refit the winner on ALL data so it has seen the most recent days
    final_model = clone(get_candidates()[best_name]).fit(X, y)
    model_path, meta_path, _ = _paths(tag, model_dir)
    joblib.dump(final_model, model_path)
    meta = {
        "ticker": ticker,
        "horizon": horizon,
        "best_model": best_name,
        "cv_accuracy": round(float(best["CV Accuracy"]), 4),
        "test_accuracy": round(float(best["Test Accuracy"]), 4),
        "baseline_cv_accuracy": round(float(baseline_cv), 4),
        "beats_baseline": beats,
        "trained_rows": int(len(df)),
        "use_context": bool(use_context),
        "features": feats,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  Best model saved -> {model_path}")

    return model_path, best_name, results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ticker", nargs="?", default="AAPL")
    ap.add_argument("horizon", nargs="?", type=int, default=HORIZON)
    ap.add_argument("--context", action="store_true", help="add market-context features")
    a = ap.parse_args()
    train_and_save(a.ticker.upper(), horizon=a.horizon, use_context=a.context)
