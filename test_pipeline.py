"""Automated tests. Run from the project folder:  pytest -q"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_preprocessing import clean_data_with_report, read_price_csv
from model_comparison import BASELINE, cross_validate_models, get_candidates
from train_model import FEATURES, engineer_features, load_best_model, train_and_save


def make_prices(n=600, seed=0):
    """Random-walk OHLCV data: there is NO real pattern in it."""
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01))
    idx = pd.bdate_range("2018-01-01", periods=n, name="Date")
    return pd.DataFrame({"Open": c * 1.001, "High": c * 1.01, "Low": c * 0.99, "Close": c,
                         "Volume": rng.integers(1_000_000, 5_000_000, n)}, index=idx)


# ---------- features & labels ----------
def test_features_use_no_future_data():
    """Features for old days must not change when later days are removed."""
    df = make_prices()
    full = engineer_features(df, training=False)[FEATURES]
    part = engineer_features(df.iloc[:400], training=False)[FEATURES]
    assert np.allclose(full.loc[part.index].values, part.values)


@pytest.mark.parametrize("h", [1, 5])
def test_target_is_future_direction(h):
    df = make_prices()
    feats = engineer_features(df, training=True, horizon=h)
    expected = (df["Close"].shift(-h) > df["Close"]).loc[feats.index].astype(int)
    assert (feats["Target"] == expected).all()


@pytest.mark.parametrize("h", [1, 5])
def test_training_drops_unlabelled_tail_but_prediction_keeps_latest_day(h):
    df = make_prices()
    assert engineer_features(df, training=True, horizon=h).index[-1] == df.index[-1 - h]
    assert engineer_features(df, training=False, horizon=h).index[-1] == df.index[-1]


def test_zero_volume_days_do_not_create_infinite_features():
    df = make_prices()
    df.iloc[[100, 101, 300], df.columns.get_loc("Volume")] = 0
    feats = engineer_features(df, training=True)
    assert np.isfinite(feats[FEATURES].values).all()


# ---------- cleaning ----------
def test_cleaning_removes_each_kind_of_bad_row():
    df = make_prices(100)
    df.iloc[5, df.columns.get_loc("Close")] = -5                      # negative price
    df.iloc[10] = np.nan                                              # missing values
    df.iloc[20, df.columns.get_loc("High")] = df.iloc[20]["Low"] - 1  # High < Low
    df = pd.concat([df, df.iloc[[30]]])                               # duplicate date
    clean, rep = clean_data_with_report(df)
    assert rep["rows_before"] == 101 and rep["rows_after"] == 97
    assert clean.index.is_unique and clean.index.is_monotonic_increasing


def test_read_price_csv_handles_yfinance_multiheader_files(tmp_path):
    df = make_prices(50)
    path = tmp_path / "X.csv"
    with open(path, "w") as f:
        f.write("Price,Close,High,Low,Open,Volume\nTicker,X,X,X,X,X\nDate,,,,,\n")
        df[["Close", "High", "Low", "Open", "Volume"]].to_csv(f, header=False)
    out = read_price_csv(path)
    assert isinstance(out.index, pd.DatetimeIndex) and len(out) == 50
    assert pd.api.types.is_float_dtype(out["Close"])


# ---------- models & evaluation ----------
def test_no_leakage_on_random_walk():
    """On data with no pattern, no model may score well. A big jump would mean future info leaked in."""
    feats = engineer_features(make_prices(800, seed=3), training=True)
    cv = cross_validate_models(feats[FEATURES], feats["Target"], n_splits=5)
    assert cv.loc[cv["Model"] != BASELINE, "CV Accuracy"].max() < 0.62


def test_all_candidates_are_scored():
    feats = engineer_features(make_prices(500), training=True)
    cv = cross_validate_models(feats[FEATURES], feats["Target"], n_splits=5)
    assert set(cv["Model"]) == set(get_candidates())


# ---------- whole pipeline ----------
@pytest.mark.parametrize("h", [1, 5])
def test_pipeline_end_to_end(tmp_path, monkeypatch, h):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data")
    make_prices(600).to_csv("data/TEST.csv")
    _, best, results = train_and_save("TEST", horizon=h)
    model, meta = load_best_model("TEST", horizon=h)
    assert best != BASELINE and meta["horizon"] == h and len(results) == len(get_candidates())
    latest = engineer_features(make_prices(600), training=False, horizon=h)[FEATURES].iloc[[-1]]
    assert model.predict(latest)[0] in (0, 1)


@pytest.mark.parametrize("n", [262, 300])
def test_smallest_allowed_history_still_works(tmp_path, monkeypatch, n):
    """Regression test: a model whose settings need more rows than the smallest CV fold once crashed."""
    monkeypatch.chdir(tmp_path)
    os.makedirs("data")
    make_prices(n).to_csv("data/MINI.csv")
    for h in (1, 5):
        train_and_save("MINI", horizon=h)


def test_too_little_history_gives_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs("data")
    make_prices(120).to_csv("data/TINY.csv")
    with pytest.raises(ValueError, match="at least 200"):
        train_and_save("TINY")
