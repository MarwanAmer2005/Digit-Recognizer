"""Models. One function per algorithm + one line in a registry = a new model.

To add an algorithm taught later (e.g. Naive Bayes):
  1) write  def train_nb(X_train, y_train, ...):  ->  returns the fitted model
  2) add an entry to CLASSIFIERS (or CLUSTERERS) below.
The dashboard builds its menus, sliders, tables and charts from the registry.
"""
import warnings
from functools import partial

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

# new scikit-learn versions warn about SVC(probability=True); it still works
warnings.filterwarnings("ignore", message=".*probability.*", category=FutureWarning)


# ------------------------------------------------------------ classifiers
def train_knn(X_train, y_train, k=5):
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    return model


def train_svm(X_train, y_train, C=10, kernel="rbf", gamma="scale", probability=False):
    model = SVC(kernel=kernel, C=C, gamma=gamma, probability=probability, random_state=0)
    model.fit(X_train, y_train)
    return model


# ------------------------------------------------------------- clustering
def train_kmeans(X_train, k=10):
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    model.fit(X_train)                    # no y_train: unsupervised
    return model


def cluster_to_digit_map(model_or_labels, y_train, labels=None):
    """Name each cluster after the most frequent true digit inside it."""
    labels = model_or_labels.labels_ if labels is None else labels
    mapping = {}
    for c in np.unique(labels):
        mapping[int(c)] = int(np.bincount(np.asarray(y_train)[labels == c]).argmax())
    return mapping


# --------------------------------------------------------------- registry
# "params": what the dashboard shows as widgets.  "grid": values for the search.
CLASSIFIERS = {
    "KNN": {
        "train": train_knn,
        "params": {"k": {"type": "slider", "min": 1, "max": 25, "default": 3}},
        "grid": {"k": [1, 3, 5, 7, 9, 11]},
    },
    "SVM": {
        # probability=True -> the dashboard can show the confidence of a prediction
        "train": partial(train_svm, probability=True),
        "params": {
            "kernel": {"type": "select", "options": ["rbf", "linear", "poly"], "default": "rbf"},
            "C": {"type": "select", "options": [0.1, 1, 10, 100], "default": 10},
        },
        "grid": {"C": [1, 10, 100], "kernel": ["linear", "rbf", "poly"]},
    },
}

CLUSTERERS = {
    "K-means": {
        "train": train_kmeans,
        "params": {"k": {"type": "slider", "min": 2, "max": 20, "default": 10}},
    },
}


def default_params(entry):
    return {name: spec["default"] for name, spec in entry["params"].items()}
