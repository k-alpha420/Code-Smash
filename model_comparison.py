"""Compare ML models with walk-forward CV, pick the best, explain why."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASELINE = "Baseline (always majority class)"


def get_candidates():
    """Baseline + models. Settings are deliberately regularised (shallow trees, big leaves,
    strong shrinkage) because daily stock data is mostly noise; chosen up front, not tuned on test."""
    scaled = lambda m: make_pipeline(StandardScaler(), m)
    lr = scaled(LogisticRegression(C=0.1, max_iter=1000))
    rf = RandomForestClassifier(n_estimators=300, max_depth=4, min_samples_leaf=30,
                                max_features="sqrt", random_state=42)
    gb = GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.03,
                                    subsample=0.7, min_samples_leaf=20, random_state=42)
    return {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": lr,
        "Random Forest": rf,
        "Gradient Boosting": gb,
        "SVM (RBF)": scaled(CalibratedClassifierCV(SVC(C=0.5, random_state=42), cv=3, ensemble=False)),  # gives probabilities
        "K-Nearest Neighbors": scaled(KNeighborsClassifier(n_neighbors=21)),   # must stay below the smallest CV training fold (~26 rows at 200 days)
        "Ensemble (soft vote)": VotingClassifier(
            [("lr", clone(lr)), ("rf", clone(rf)), ("gb", clone(gb))], voting="soft"),
    }


def _score(model, X, y):
    cls, pred = list(model.classes_), model.predict(X)
    prob = model.predict_proba(X)[:, cls.index(1)] if 1 in cls else np.zeros(len(X))
    try:
        auc = roc_auc_score(y, prob)
    except ValueError:
        auc = np.nan
    return {"acc": accuracy_score(y, pred), "rec": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0), "auc": auc}


def cross_validate_models(X, y, n_splits=5, gap=0):
    """Walk-forward CV: always train on the past, validate on the future.
    gap = rows purged between train and validation (horizon - 1) so multi-day labels cannot overlap."""
    rows = []
    for name, m in get_candidates().items():
        f = pd.DataFrame([_score(clone(m).fit(X.iloc[a], y.iloc[a]), X.iloc[b], y.iloc[b])
                          for a, b in TimeSeriesSplit(n_splits, gap=gap).split(X)])
        rows.append({"Model": name, "CV Accuracy": f["acc"].mean(), "CV Accuracy Std": f["acc"].std(),
                     "CV Recall": f["rec"].mean(), "CV F1": f["f1"].mean(), "CV ROC-AUC": f["auc"].mean()})
    return pd.DataFrame(rows)


def holdout_scores(X_train, y_train, X_test, y_test):
    """Fit on older data, score on the newest unseen data."""
    rows = []
    for name, m in get_candidates().items():
        s = _score(clone(m).fit(X_train, y_train), X_test, y_test)
        rows.append({"Model": name, "Test Accuracy": s["acc"], "Test F1": s["f1"], "Test ROC-AUC": s["auc"]})
    return pd.DataFrame(rows)


def select_best(results):
    """Winner = highest CV accuracy (ties: ROC-AUC). The test set is never used to choose."""
    real = results[results["Model"] != BASELINE]
    return real.sort_values(["CV Accuracy", "CV ROC-AUC"], ascending=False).iloc[0]["Model"]


def get_importances(model, features):
    """Feature importances for tree/linear models; None for SVM and KNN."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "feature_importances_"):
        imp = np.asarray(est.feature_importances_)
    elif hasattr(est, "coef_"):
        imp = np.abs(est.coef_).ravel()
        imp = imp / (imp.sum() or 1)
    else:
        return None
    return pd.Series(imp, index=features).sort_values(ascending=False)


def evaluate_fit(results):
    """GOOD: +2 pts over baseline in CV, AUC >= 0.55, beats baseline on unseen test, no big
    CV->test drop. WEAK: beats baseline in CV only. POOR: otherwise."""
    b = results[results["Model"] == BASELINE].iloc[0]
    out = {}
    for _, r in results[results["Model"] != BASELINE].iterrows():
        edge = r["Edge vs Baseline (pp)"]
        auc = 0.5 if pd.isna(r["CV ROC-AUC"]) else r["CV ROC-AUC"]
        te = (r["Test Accuracy"] - b["Test Accuracy"]) * 100
        gap = (r["CV Accuracy"] - r["Test Accuracy"]) * 100
        info = (f"CV {r['CV Accuracy']*100:.1f}% vs baseline {b['CV Accuracy']*100:.1f}% ({edge:+.1f} pts), "
                f"AUC {auc:.2f}, unseen test {r['Test Accuracy']*100:.1f}% ({te:+.1f} pts)")
        flags = [msg for cond, msg in [
            ((edge > 0) != (te > 0), "CV and test disagree (unreliable)"),
            (gap > 5, "overfits (CV well above test)"),
            (r["CV Accuracy Std"] > 0.05, "unstable over time"),
            (r["CV Recall"] > 0.9, "just predicts 'Up' almost always")] if cond]
        verdict = ("GOOD" if edge >= 2 and auc >= 0.55 and te > 0 and gap <= 5
                   else "WEAK" if edge > 0 else "POOR")
        out[r["Model"]] = {"verdict": verdict, "info": info, "flags": flags}
    return out


def generate_report(results, best_name, ticker, n_rows, n_test_rows):
    """Short ASCII report: ranking, verdict + reason per model, recommendation."""
    fits = evaluate_fit(results)
    b = results[results["Model"] == BASELINE].iloc[0]
    real = results[results["Model"] != BASELINE].sort_values("CV Accuracy", ascending=False)
    L = ["=" * 70, f"MODEL COMPARISON REPORT - {ticker} ({n_rows} rows, newest {n_test_rows} unseen test)",
         "=" * 70, f"{'Model':<22}{'CV Acc':>8}{'AUC':>8}{'Test Acc':>10}  Verdict"]
    L += [f"{r['Model']:<22}{r['CV Accuracy']*100:>7.2f}%{r['CV ROC-AUC']:>8.3f}"
          f"{r['Test Accuracy']*100:>9.2f}%  {fits[r['Model']]['verdict']}" for _, r in real.iterrows()]
    L += [f"{'Baseline (guess)':<22}{b['CV Accuracy']*100:>7.2f}%{0.5:>8.3f}{b['Test Accuracy']*100:>9.2f}%  reference",
          "", "WHY (* = chosen)"]
    for _, r in real.iterrows():
        f = fits[r["Model"]]
        L.append(f"{'*' if r['Model'] == best_name else '-'} {r['Model']} [{f['verdict']}]: {f['info']}"
                 + (f"; {'; '.join(f['flags'])}" if f["flags"] else ""))
    good = [m for m, f in fits.items() if f["verdict"] == "GOOD"]
    tie = len(real) > 1 and real["CV Accuracy"].iloc[0] - real["CV Accuracy"].iloc[1] < 0.01
    L += ["", f"RECOMMENDED: {best_name} (highest cross-validated accuracy)"
          + (" - nearly tied with the runner-up." if tie else "."),
          f"Good fit: {', '.join(good)}." if good else "No model is a clearly good fit; treat predictions as weak.",
          "Daily stock moves are noisy; this is not investment advice.", "=" * 70]
    return "\n".join(L)


if __name__ == "__main__":      # python model_comparison.py [TICKER]
    import sys
    from train_model import train_and_save
    try:
        train_and_save(sys.argv[1].upper() if len(sys.argv) > 1 else "NVDA")
    except FileNotFoundError as e:
        print(f"{e}\nFetch the data first:  python data_fetch.py")
