"""Extras (our own additions): nearest examples and a 2D map of the data."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors


def nearest_examples(F_train, y_train, f, k=5):
    """The k training images closest to the input (in the preprocessed space)."""
    nn = NearestNeighbors(n_neighbors=k).fit(F_train)
    dist, idx = nn.kneighbors(np.asarray(f).reshape(1, -1))
    return idx[0], dist[0], np.asarray(y_train)[idx[0]]


def pca_2d(F_train, seed=0):
    """Project the data to 2 dimensions (for the scatter plot)."""
    pca = PCA(n_components=2, random_state=seed).fit(F_train)
    return pca, pca.transform(F_train)
