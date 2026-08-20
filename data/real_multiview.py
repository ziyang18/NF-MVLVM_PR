"""
Load MULTILINGUAL, MOVIES, CORA from .npz for Table 1 / new_mv_data experiments.
Data path is configurable via env NEW_MV_DATA or argument.
"""
import os
import numpy as np


def get_data_dir(default=None):
    """Data root for new multi-view data (e.g. Multilingual.npz, cora.npz, movie_data.npz)."""
    if default is not None:
        return default
    return os.environ.get("NEW_MV_DATA", "/mnt/NEW_mv_data")


def load_multilingual(data_dir=None):
    """Load Multilingual: 5 views (EN, FR, GR, IT, SP), labels."""
    data_dir = get_data_dir(data_dir)
    path = os.path.join(data_dir, "Multilingual.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Multilingual data not found: {path}")
    data = np.load(path)
    Y = [data["EN"], data["FR"], data["GR"], data["IT"], data["SP"]]
    labels = data["labels"]
    return Y, labels


def load_cora(data_dir=None):
    """Load Cora: 2 views (content, cites), labels."""
    data_dir = get_data_dir(data_dir)
    path = os.path.join(data_dir, "cora.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Cora data not found: {path}")
    data = np.load(path)
    Y = [data["content"], data["cites"]]
    labels = data["labels"]
    return Y, labels


def load_movies(data_dir=None):
    """Load Movies: 2 views (keywords, actors), labels."""
    data_dir = get_data_dir(data_dir)
    path = os.path.join(data_dir, "movie_data.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Movies data not found: {path}")
    data = np.load(path)
    Y = [data["keywords"], data["actors"]]
    labels = data["labels"]
    return Y, labels


def load_dataset(name, data_dir=None):
    """
    Load one of: 'multilingual', 'cora', 'movies'.
    Returns (Y, labels) where Y is list of (N, D_v) arrays, labels is (N,).
    """
    name = name.lower()
    if name == "multilingual":
        return load_multilingual(data_dir)
    if name == "cora":
        return load_cora(data_dir)
    if name == "movies":
        return load_movies(data_dir)
    raise ValueError(f"Unknown dataset: {name}. Use one of: multilingual, cora, movies.")
