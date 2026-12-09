"""Does market context help? Same data, same models, with and without it.

    python context_ablation.py MSFT        # next day
    python context_ablation.py MSFT 5      # 5 trading days ahead

Needs data/<TICKER>.csv (data_fetch.py) and the region's context file (market_data.py).
"""

import contextlib
import io
import sys

import pandas as pd

from model_comparison import BASELINE
from train_model import train_and_save


def compare(ticker, horizon=1):
    runs = {}
    for use in (False, True):
        with contextlib.redirect_stdout(io.StringIO()):
            _, best, res = train_and_save(ticker, horizon=horizon, use_context=use)
        runs[use] = (best, res.set_index("Model"))
    (b0, r0), (b1, r1) = runs[False], runs[True]
    t = pd.DataFrame({
        "CV acc price-only %": r0["CV Accuracy"] * 100, "CV acc +context %": r1["CV Accuracy"] * 100,
        "CV AUC price-only": r0["CV ROC-AUC"], "CV AUC +context": r1["CV ROC-AUC"],
        "Test acc price-only %": r0["Test Accuracy"] * 100, "Test acc +context %": r1["Test Accuracy"] * 100,
    })
    t["CV change (pts)"] = t["CV acc +context %"] - t["CV acc price-only %"]
    t = t.drop(index=BASELINE).round(3)
    print(f"\n{ticker}, horizon {horizon} day(s)\n")
    print(t.to_string())
    print(f"\nBest price-only : {b0}  (CV {r0.loc[b0, 'CV Accuracy']*100:.2f}%)")
    print(f"Best + context  : {b1}  (CV {r1.loc[b1, 'CV Accuracy']*100:.2f}%)")
    print("\nA change of 1-3 points is within noise (std. error of an accuracy on ~200 days is about "
          "3.5 points). Trust ROC-AUC moving up together with CV accuracy, and the same direction on the test set.")
    return t


if __name__ == "__main__":
    compare(sys.argv[1].upper() if len(sys.argv) > 1 else "AAPL",
            int(sys.argv[2]) if len(sys.argv) > 2 else 1)
