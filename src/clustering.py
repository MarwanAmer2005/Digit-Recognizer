"""Clustering tools: choosing k (Elbow / Silhouette) and describing the clusters."""
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from .data import subsample


def sweep_k(F, train_fn, k_values=range(2, 16), max_samples=5000):
    """Run the clustering for several k. Returns inertia and silhouette per k."""
    F = np.asarray(F)
    if len(F) > max_samples:
        F = F[np.random.default_rng(0).choice(len(F), max_samples, replace=False)]
    rows = []
    for k in k_values:
        model = train_fn(F, k=k)
        labels = model.labels_
        rows.append({"k": k, "inertia": float(model.inertia_),
                     "silhouette": float(silhouette_score(F, labels, sample_size=min(3000, len(F)),
                                                          random_state=0))})
    return pd.DataFrame(rows)


def cluster_summary(labels, y):
    """For each cluster: its main digit, purity (share of that digit) and size."""
    y = np.asarray(y)
    rows = []
    for c in np.unique(labels):
        members = labels == c
        counts = np.bincount(y[members], minlength=10)
        rows.append({"cluster": int(c), "main_digit": int(counts.argmax()),
                     "purity": float(counts.max() / members.sum()), "size": int(members.sum())})
    return pd.DataFrame(rows)


def cluster_mean_images(labels, X_raw):
    """Average image of every cluster (what the cluster 'looks like')."""
    X_raw = np.asarray(X_raw)
    return [X_raw[labels == c].mean(axis=0).reshape(28, 28) for c in np.unique(labels)]


def cluster_digit_table(labels, y):
    return pd.crosstab(pd.Series(labels, name="cluster"), pd.Series(np.asarray(y), name="digit"))
