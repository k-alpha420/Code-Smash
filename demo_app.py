"""Demo: data collection, preprocessing, feature engineering, model comparison, prediction.
Run:  streamlit run demo_app.py"""

import contextlib
import io
import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.base import clone
from data_fetch import fetch_and_save
from data_preprocessing import (read_price_csv, clean_data_with_report, save_processed,
                                REQUIRED, PROCESSED_DIR)
from market_data import CONTEXT_INFO, build_context, context_path, fetch_market_context, region_for
from model_comparison import BASELINE, evaluate_fit, get_candidates, get_importances
from train_model import (FEATURES, engineer_features, feature_columns, file_tag, load_best_model,
                         train_and_save)

st.set_page_config(page_title="Stock Trend Demo", layout="wide")
st.title("Stock Trend Prediction - Data to Prediction")

ticker = st.text_input("Stock ticker (e.g. AAPL, MSFT, RELIANCE.NS)", "AAPL").upper().strip()
horizon = {"Next trading day": 1, "5 trading days ahead": 5}[
    st.radio("What should the model predict?", ["Next trading day", "5 trading days ahead"], horizontal=True)]
use_ctx = st.checkbox("Add market context (index, volatility index, rates / currency)", value=True)
raw_path = os.path.join("data", f"{ticker}.csv")

if st.button("Fetch latest data"):
    with st.spinner("Downloading from Yahoo Finance..."):
        try:
            fetch_and_save(ticker)
        except Exception as e:
            st.error(f"Fetch failed: {e}")
        if use_ctx:
            try:
                fetch_market_context(ticker)
            except Exception as e:
                st.error(f"Market context fetch failed: {e}")

if not os.path.exists(raw_path):
    st.info("No data for this ticker yet - click 'Fetch latest data'.")
    st.stop()

if use_ctx and not os.path.exists(context_path(ticker)):
    st.warning(f"No market context data for the {region_for(ticker)} region yet - click 'Fetch latest data'. "
               "Using price-only features for now.")
    use_ctx = False

raw = read_price_csv(raw_path)
df, rep = clean_data_with_report(raw)                 # clean + record every change
csv_path, report_path = save_processed(df, ticker, rep)   # save cleaned file + report
context = build_context(df["Close"], ticker) if use_ctx else None   # market features, same dates

FEATURE_INFO = {
    "Ret_1d": "Today's % change in the close",
    "Ret_lag1": "Yesterday's % change",
    "Ret_lag2": "The % change two days ago",
    "Ret_5d": "% change over the last 5 days",
    "Ret_20d": "% change over the last 20 days",
    "Dist_MA10": "How far the close is from its 10-day average (%)",
    "Dist_MA50": "How far the close is from its 50-day average (%)",
    "Vol_10d": "Volatility: spread of the last 10 daily returns",
    "Vol_ratio": "Recent (5-day) volatility vs 20-day volatility - is it rising?",
    "Volume_ratio": "Today's volume vs its 20-day average",
    "Range": "Today's high-low range as a share of the close",
    "RSI14": "14-day Relative Strength Index (0-100; high = recent gains dominate)",
    **CONTEXT_INFO,
    "Target": f"What the model learns: 1 if the close {horizon} trading day(s) ahead is higher, else 0",
}
BANNER = {"GOOD": st.success, "WEAK": st.warning, "POOR": st.error}
UD = {1: "Up", 0: "Down"}
tag = file_tag(ticker, horizon, use_ctx)                     # files for 5-day mode do not overwrite next-day ones
proc = lambda name: os.path.join(PROCESSED_DIR, f"{tag}_{name}")
stamp = max(os.path.getmtime(raw_path),     # changes when data is re-fetched -> models retrain
            os.path.getmtime(context_path(ticker)) if use_ctx else 0)


@st.cache_data(show_spinner=False)
def run_comparison(ticker, horizon, use_ctx, stamp):
    """train_model.train_and_save: clean -> features -> compare 6 models -> save best."""
    with contextlib.redirect_stdout(io.StringIO()):          # hide its terminal printouts
        _, best, results = train_and_save(ticker, horizon=horizon, use_context=use_ctx)
    return best, results


@st.cache_data(show_spinner=False)
def unseen_predictions(ticker, best, horizon, use_ctx, stamp):
    """Refit the winner on the older 80% and predict the newest 20% (the unseen test period)."""
    feats = pd.read_csv(os.path.join(PROCESSED_DIR, f"{file_tag(ticker, horizon, use_ctx)}_features.csv"),
                        index_col=0, parse_dates=True)
    cut = int(len(feats) * 0.8)
    fit_n = cut - (horizon - 1)                  # purge rows whose labels look into the test period
    dev, test = feats.iloc[:fit_n], feats.iloc[cut:]
    cols = feature_columns(feats)
    m = clone(get_candidates()[best]).fit(dev[cols], dev["Target"])
    pred = m.predict(test[cols])
    proba = m.predict_proba(test[cols])
    p_up = proba[:, list(m.classes_).index(1)] if 1 in m.classes_ else np.zeros(len(test))
    out = pd.DataFrame({"Actual": test["Target"].map(UD).values,
                        "Predicted": pd.Series(pred).map(UD).values,
                        "P(Up)": p_up.round(3)}, index=test.index)
    out["Correct"] = out["Actual"] == out["Predicted"]
    return out


t1, t2, t3, t4, t5, t6 = st.tabs(["1. Raw data", "2. Cleaning steps", "3. Cleaned data",
                                  "4. Features", "5. Model comparison", "6. Prediction"])

with t1:
    st.caption(f"{len(raw)} rows, {raw.index.min():%Y-%m-%d} to {raw.index.max():%Y-%m-%d}  |  saved at {raw_path}")
    st.line_chart(raw["Close"])
    st.dataframe(raw.head(10))
    st.write("Summary statistics:")
    st.dataframe(raw.describe())

with t2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows before", rep["rows_before"])
    c2.metric("Rows after", rep["rows_after"])
    c3.metric("Rows removed", rep["rows_before"] - rep["rows_after"])
    st.write("What was checked / changed:")
    st.table(pd.DataFrame(rep["steps"]).rename(
        columns={"step": "Step", "rows_removed": "Rows removed", "detail": "Details"}))
    for note in rep["notes"]:
        st.info(note)
    st.write("Missing values per column:")
    st.dataframe(pd.DataFrame({"Before": raw[REQUIRED].isna().sum(), "After": df[REQUIRED].isna().sum()}))

with t3:
    st.success(f"Cleaned data saved to {csv_path}")
    st.caption(f"Report saved to {report_path}")
    st.dataframe(df.head(10))
    st.download_button("Download cleaned CSV", df.to_csv().encode("utf-8"),
                       file_name=f"{ticker}_cleaned.csv", mime="text/csv")

# ── Machine-learning tabs (train_model.py + model_comparison.py) ─────────────
with t4:
    ok = True
    try:
        with st.spinner("Building features and comparing 6 models (about a minute the first time)..."):
            best, results = run_comparison(ticker, horizon, use_ctx, stamp)
    except Exception as e:
        ok = False
        st.error(f"Could not build features / train models: {e}")
    if ok:
        feats = pd.read_csv(proc("features.csv"), index_col=0, parse_dates=True)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Cleaned rows", len(df))
        c2.metric("Rows with features", len(feats))
        c3.metric("Dropped", len(df) - len(feats), f"50-day warm-up + last {horizon} day(s) (no label)", delta_color="off")
        c4.metric("Up days", f"{feats['Target'].mean()*100:.1f}%", "what 'always guess Up' scores", delta_color="off")
        cols = feature_columns(feats)
        info = {k: v for k, v in FEATURE_INFO.items() if k in cols or k == "Target"}
        st.write(f"What each feature means ({len(cols)} features"
                 f"{', incl. ' + str(len(cols) - len(FEATURES)) + ' market-context' if use_ctx else ''}):")
        st.table(pd.DataFrame({"Feature": list(info), "Meaning": list(info.values())}))
        st.write("Close price with the moving averages behind the Dist_MA features:")
        st.line_chart(feats[["Close", "MA10", "MA50"]])
        st.write("Latest rows of the feature table:")
        st.dataframe(feats[cols + ["Target"]].tail(10))
        st.download_button("Download features CSV", feats.to_csv().encode("utf-8"),
                           file_name=f"{ticker}_features.csv", mime="text/csv")

with t5:
    if ok:
        fits = evaluate_fit(results)
        BANNER[fits[best]["verdict"]](f"Best model: {best} - {fits[best]['verdict']} fit.  "
                                      f"{fits[best]['info']}")
        cols = ["Model", "CV Accuracy", "CV F1", "CV ROC-AUC", "Test Accuracy", "Test F1",
                "Test ROC-AUC", "Edge vs Baseline (pp)", "Verdict", "Selected"]
        table = results[cols].copy()
        for c in ["CV Accuracy", "CV F1", "Test Accuracy", "Test F1"]:
            table[c] = (table[c] * 100).round(2)
        for c in ["CV ROC-AUC", "Test ROC-AUC", "Edge vs Baseline (pp)"]:
            table[c] = table[c].round(3)
        st.write("Every model on the same data (accuracy / F1 in %; baseline = always guess the common outcome):")
        st.dataframe(table, hide_index=True)
        st.write("Accuracy: cross-validation vs unseen test (%)")
        st.bar_chart((results.set_index("Model")[["CV Accuracy", "Test Accuracy"]] * 100).round(2))

        options = [m for m in results["Model"] if m != BASELINE]
        pick = st.selectbox("Inspect a model", options, index=options.index(best))
        f = fits[pick]
        BANNER[f["verdict"]](f"{pick}: {f['verdict']}")
        st.write(f["info"])
        for flag in f["flags"]:
            st.write(f"- {flag}")
        with st.expander("Full comparison report"):
            st.text(open(proc("model_report.txt"), encoding="utf-8").read())

with t6:
    if ok:
        model, meta = load_best_model(ticker, horizon=horizon, use_context=use_ctx)
        latest = engineer_features(df, training=False, horizon=horizon,
                                   context=context)[meta["features"]].iloc[[-1]]
        proba = model.predict_proba(latest)[0]
        p_up = float(proba[list(model.classes_).index(1)]) if 1 in model.classes_ else 0.0
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Next trading day" if horizon == 1 else f"In {horizon} trading days",
                  "📈 Up" if model.predict(latest)[0] == 1 else "📉 Down")
        c2.metric("Probability of Up", f"{p_up*100:.1f}%")
        c3.metric("Model used", meta["best_model"])
        c4.metric("Fit with this stock", fits[best]["verdict"])
        BANNER[fits[best]["verdict"]](
            f"Cross-validated accuracy {meta['cv_accuracy']*100:.1f}% vs baseline "
            f"{meta['baseline_cv_accuracy']*100:.1f}%; unseen test {meta['test_accuracy']*100:.1f}%.")
        if not meta["beats_baseline"]:
            st.warning("No model beat the always-guess baseline - treat this prediction as a weak signal.")
        st.caption(f"Based on data up to {latest.index[0]:%Y-%m-%d}. Educational project - not investment advice.")
        imp = get_importances(model, meta["features"])
        if imp is not None:
            st.write("Which features the model relied on:")
            st.bar_chart(imp)
        else:
            st.caption(f"{meta['best_model']} has no built-in feature importances.")
        recent = unseen_predictions(ticker, best, horizon, use_ctx, stamp)
        shown = recent.tail(15).copy()
        shown["Correct"] = shown["Correct"].map({True: "✅", False: "❌"})
        st.write("Last 15 days the model had never seen - predicted vs actual:")
        st.dataframe(shown)
        st.caption(f"Hit rate over the whole unseen period ({len(recent)} days): "
                   f"{recent['Correct'].mean()*100:.1f}%")

        st.write("**When the model is more confident, is it more accurate?**")
        thr = st.slider("Only count days where the model's confidence is at least", 0.50, 0.70, 0.58, 0.01)
        conf = np.maximum(recent["P(Up)"], 1 - recent["P(Up)"])
        sel = recent[conf >= thr]
        s1, s2, s3 = st.columns(3)
        s1.metric("Days it is that confident", f"{len(sel)} of {len(recent)}")
        s2.metric("Accuracy on those days", f"{sel['Correct'].mean()*100:.1f}%" if len(sel) else "n/a",
                  f"{(sel['Correct'].mean() - recent['Correct'].mean())*100:+.1f} pts vs all days" if len(sel) else None)
        s3.metric("Accuracy on all unseen days", f"{recent['Correct'].mean()*100:.1f}%")
        st.caption("Always quote this with the number of days: with few days the figure is mostly luck.")
