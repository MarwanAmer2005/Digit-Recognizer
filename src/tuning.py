"""Hyper-parameter search (cross-validated, TRAIN set only). Works for any registered model."""
import itertools

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .data import subsample


def grid_search(entry, X, y, grid=None, cv=3, max_samples=2000, seed=42):
    """Try every combination of the grid. Returns a table sorted by accuracy."""
    grid = grid or entry["grid"]
    X, y = subsample(X, y, max_samples, seed)
    names, rows = list(grid), []
    folds = list(StratifiedKFold(cv, shuffle=True, random_state=seed).split(X, y))
    for values in itertools.product(*grid.values()):
        params = dict(zip(names, values))
        scores = []
        for tr, va in folds:
            model = entry["train"](X[tr], y[tr], **params)
            scores.append((model.predict(X[va]) == y[va]).mean())
        rows.append({**params, "cv_accuracy": float(pd.Series(scores).mean()),
                     "std": float(pd.Series(scores).std())})
    return pd.DataFrame(rows).sort_values("cv_accuracy", ascending=False).reset_index(drop=True)
