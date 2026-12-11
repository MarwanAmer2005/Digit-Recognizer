"""Evaluation: accuracy, precision, recall, F1, confusion matrix, cross-validation."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                             confusion_matrix, f1_score, normalized_mutual_info_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold

from .data import subsample


def metrics_dict(y_true, y_pred):
    """Accuracy + macro Precision / Recall / F1 (all digits count the same)."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "F1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def confusion(y_true, y_pred):
    return confusion_matrix(y_true, y_pred, labels=list(range(10)))


def per_class_report(y_true, y_pred):
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    df = pd.DataFrame(rep).T.drop(index=["accuracy"], errors="ignore")
    return df.rename(columns={"f1-score": "f1"})


def evaluate(name, y_true, y_pred, verbose=True):
    """Print a full report (terminal use). Returns the accuracy."""
    acc = accuracy_score(y_true, y_pred)
    if verbose:
        print("=====", name, "=====")
        print("Accuracy:", acc)
        print(classification_report(y_true, y_pred, zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(y_true, y_pred))
        print()
    return acc


def cross_validate(train_fn, params, X, y, cv=5, max_samples=3000, seed=42):
    """k-fold cross-validation on the TRAIN set (a sample of it, to stay fast)."""
    X, y = subsample(X, y, max_samples, seed)
    scores = []
    for tr, va in StratifiedKFold(cv, shuffle=True, random_state=seed).split(X, y):
        model = train_fn(X[tr], y[tr], **params)
        scores.append(float((model.predict(X[va]) == y[va]).mean()))
    return np.array(scores)


def clustering_scores(labels, y_true):
    """Compare clusters with the real digits (1 = perfect, 0 = random)."""
    return {"ARI": adjusted_rand_score(y_true, labels),
            "NMI": normalized_mutual_info_score(y_true, labels)}
