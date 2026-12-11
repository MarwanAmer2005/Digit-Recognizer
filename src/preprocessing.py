"""Preprocessing. It is STATIC: the dashboard does not let the user change it.

    raw pixels (0-255)
      -> impute missing values (median, learned on TRAIN only)
      -> scale to 0-1 (divide by 255, a fixed range: nothing is learned)
      -> PCA keeping 95% of the information (learned on TRAIN only)
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import hog
from skimage.transform import resize
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer

PCA_VARIANCE = 0.95


def count_missing(X):
    """Number of missing values in the data."""
    return int(pd.DataFrame(X).isnull().sum().sum())


def scale_pixels(X):
    """0-255 -> 0-1."""
    return X / 255.0


class Preprocessor:
    """impute -> scale -> PCA. fit() sees the TRAINING images only (no leakage)."""

    def __init__(self, variance=PCA_VARIANCE):
        self.variance = variance

    def fit(self, X_raw):
        X = np.asarray(X_raw, dtype=np.float32)
        self.imputer_ = SimpleImputer(strategy="median").fit(X)
        scaled = scale_pixels(self.imputer_.transform(X))
        self.pca_ = PCA(n_components=self.variance, random_state=0).fit(scaled)
        return self

    def stages(self, X_raw):
        """Every intermediate result (used by the before/after view)."""
        raw = np.asarray(X_raw, dtype=np.float32)
        imputed = self.imputer_.transform(raw)
        scaled = scale_pixels(imputed)
        return {"raw": raw, "imputed": imputed, "scaled": scaled,
                "pca": self.pca_.transform(scaled)}

    def transform(self, X_raw):
        return self.stages(X_raw)["pca"]

    @property
    def n_components(self):
        return int(self.pca_.n_components_)


# ---------------------------------------------------------------- HOG (explored)
def extract_hog(X):
    """HOG features (edge directions). We tested them: see the Preprocessing page."""
    out = []
    for row in np.asarray(X):
        out.append(hog(row.reshape(28, 28), orientations=9,
                       pixels_per_cell=(7, 7), cells_per_block=(2, 2)))
    return np.array(out)


def hog_image(image28):
    """Picture of what HOG 'sees' (for the Preprocessing page)."""
    _, img = hog(np.asarray(image28).reshape(28, 28), orientations=9,
                 pixels_per_cell=(7, 7), cells_per_block=(2, 2), visualize=True)
    return img


# ------------------------------------------------ user image -> dataset format
def image_to_digit(img, invert="auto"):
    """Turn a drawn / uploaded picture into a 28x28 image like the dataset's.

    grayscale -> ink must be bright on dark -> crop the digit -> resize its longest
    side to 20 px -> paste in a 28x28 canvas -> centre by centre of mass (MNIST style).
    Returns (image28 with values 0-255, flat vector of 784).
    """
    a = np.asarray(img, dtype=float)
    if a.ndim == 3:                                  # colour / RGBA -> gray
        if a.shape[2] == 4:
            alpha = a[..., 3:4] / 255.0
            a = a[..., :3] * alpha + 255.0 * (1 - alpha)
        a = a[..., :3].mean(axis=2)
    if a.max() > 1.0:
        a = a / 255.0
    if invert == "auto":                             # bright border = dark ink on paper
        border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean()
        invert = border > 0.5
    if invert:
        a = 1.0 - a
    a = (a - a.min()) / (a.max() - a.min() + 1e-9)   # stretch contrast
    mask = a > 0.25
    if not mask.any():
        return np.zeros((28, 28)), np.zeros(784)
    rows, cols = np.where(mask)
    crop = a[rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    small = resize(crop, (new_h, new_w), anti_aliasing=True, order=1)
    canvas = np.zeros((28, 28))
    r0, c0 = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[r0: r0 + new_h, c0: c0 + new_w] = small
    cy, cx = ndi.center_of_mass(canvas)              # centre of mass -> middle
    canvas = ndi.shift(canvas, (13.5 - cy, 13.5 - cx), order=1)
    canvas = np.clip(canvas / (canvas.max() + 1e-9), 0, 1) * 255.0
    return canvas, canvas.ravel()
