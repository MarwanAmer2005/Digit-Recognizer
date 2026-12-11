"""Data: loading, splitting, sub-sampling and a missing-value demo helper."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SOURCE = "Kaggle - Digit Recognizer (MNIST handwritten digits)"
SOURCE_URL = "https://www.kaggle.com/c/digit-recognizer"
IMG_SIDE = 28          # every image is 28 x 28 = 784 pixels


def load_data(path="data/train.csv"):
    """Read the CSV. Returns the pixels (X) and the labels (y)."""
    df = pd.read_csv(path, dtype="uint8")     # uint8 = small memory (values 0-255)
    y = df["label"]                           # the real digit
    X = df.drop(columns="label")              # 784 pixel columns
    return X, y


def split_data(X, y, test_size=0.2, seed=42):
    """Split into train / test, keeping the same digit proportions (stratify)."""
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def subsample(X, y, n, seed=42):
    """Take n random images keeping the digit proportions (faster training)."""
    if n is None or n >= len(y):
        return X, y
    X_s, _, y_s, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X_s, y_s


def inject_missing(X, fraction=0.1, seed=42):
    """Randomly blank out pixels (NaN). Only used to DEMO the imputation step."""
    rng = np.random.default_rng(seed)
    X_missing = np.asarray(X, dtype=float).copy()
    X_missing[rng.random(X_missing.shape) < fraction] = np.nan
    return X_missing
