"""Tests for market-context features. Run:  pytest -q"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from market_data import CONTEXT_FEATURES, build_context, region_for
from model_comparison import BASELINE, cross_validate_models
from train_model import FEATURES, engineer_features, feature_columns, load_best_model, train_and_save


def make_prices(n=600, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01))
    idx = pd.bdate_range("2018-01-01", periods=n, name="Date")
    return pd.DataFrame({"Open": c * 1.001, "High": c * 1.01, "Low": c * 0.99, "Close": c,
                         "Volume": rng.integers(1_000_000, 5_000_000, n)}, index=idx)


def make_raw_context(n=700, seed=1, start="2017-10-01", roles=("Index", "VIX", "Rates")):
    """Random market series on a slightly different calendar (extra days) than the stock."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n, name="Date")
    levels = {"Index": 3000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.008)),
              "VIX": 18 + np.abs(np.cumsum(rng.standard_normal(n) * 0.3)) % 25 + 5,
              "Rates": 3 + np.cumsum(rng.standard_normal(n) * 0.02),
              "FX": 70 * np.exp(np.cumsum(rng.standard_normal(n) * 0.002)),
              "Global": 3000 * np.exp(np.cumsum(rng.standard_normal(n) * 0.008))}
    return pd.DataFrame({r: levels[r] for r in roles}, index=idx)


def test_region_detection():
    assert region_for("AAPL") == "US" and region_for("BRK-B") == "US"
    assert region_for("RELIANCE.NS") == "IN" and region_for("TCS.BO") == "IN"
    assert region_for("VOD.L") == "GLOBAL"


def test_context_features_use_no_future_data():
    """Context for old days must not change when later stock days OR later market days are removed."""
    df, raw = make_prices(), make_raw_context()
    full = build_context(df["Close"], "AAPL", raw=raw)
    cut = df.index[400]
    part = build_context(df["Close"].loc[:cut], "AAPL", raw=raw.loc[:cut])
    pd.testing.assert_frame_equal(full.loc[part.index], part)


def test_market_data_is_carried_forward_not_backward():
    df = make_prices(100)
    raw = make_raw_context(100, start="2018-01-01", roles=("Index",))
    raw = raw.drop(df.index[50])                           # market closed on a day the stock traded
    ctx = build_context(df["Close"], "AAPL", raw=raw)
    d = df.index[50]
    assert ctx.loc[d, "Mkt_Ret_1d"] == 0                   # stale value, not tomorrow's


def test_only_available_groups_become_features():
    df = make_prices(300)
    raw = make_raw_context(400, roles=("Index", "FX", "Global"))
    cols = set(build_context(df["Close"], "RELIANCE.NS", raw=raw).columns)
    assert {"Mkt_Ret_1d", "FX_Ret_5d", "Glb_Ret_1d"} <= cols
    assert not {"VIX_Level", "Rate_Chg_5d"} & cols


def test_engineer_features_with_context_keeps_labels_and_adds_columns():
    df, raw = make_prices(), make_raw_context()
    ctx = build_context(df["Close"], "AAPL", raw=raw)
    base = engineer_features(df, training=True)
    both = engineer_features(df, training=True, context=ctx)
    assert set(feature_columns(both)) == set(FEATURES) | set(ctx.columns)
    assert np.isfinite(both[feature_columns(both)].values).all()
    # same labels on the rows both versions share
    assert (base.loc[both.index, "Target"] == both["Target"]).all()
    # price-only path is unchanged
    assert feature_columns(base) == FEATURES


def test_no_leakage_on_random_walk_with_context():
    """Random context + random stock: no model may score well, or something leaked."""
    df, raw = make_prices(800, seed=3), make_raw_context(900)
    feats = engineer_features(df, training=True, context=build_context(df["Close"], "AAPL", raw=raw))
    cv = cross_validate_models(feats[feature_columns(feats)], feats["Target"], n_splits=5)
    assert cv.loc[cv["Model"] != BASELINE, "CV Accuracy"].max() < 0.62


@pytest.mark.parametrize("h", [1, 5])
def test_pipeline_end_to_end_with_context(tmp_path, monkeypatch, h):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data/market")
    make_prices(600).to_csv("data/TEST.csv")
    make_raw_context().to_csv("data/market/US_context.csv")
    _, best, results = train_and_save("TEST", horizon=h, use_context=True)
    model, meta = load_best_model("TEST", horizon=h, use_context=True)
    assert meta["use_context"] and "VIX_Level" in meta["features"]
    df = pd.read_csv("data/TEST.csv", index_col=0, parse_dates=True)
    ctx = build_context(df["Close"], "TEST")
    latest = engineer_features(df, training=False, horizon=h, context=ctx)[meta["features"]].iloc[[-1]]
    assert model.predict(latest)[0] in (0, 1)


def test_price_only_and_context_models_do_not_overwrite_each_other(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data/market")
    make_prices(500).to_csv("data/TEST.csv")
    make_raw_context().to_csv("data/market/US_context.csv")
    train_and_save("TEST")
    train_and_save("TEST", use_context=True)
    assert load_best_model("TEST")[1]["use_context"] is False
    assert load_best_model("TEST", use_context=True)[1]["use_context"] is True


def test_missing_context_file_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data")
    make_prices(400).to_csv("data/TEST.csv")
    with pytest.raises(FileNotFoundError, match="market_data.py"):
        train_and_save("TEST", use_context=True)
