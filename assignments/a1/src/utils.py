"""
Contain utility functions such as plotting or data I/O.
"""

import numpy as np
from typing import Tuple
import os
import logging


def load_perceptron_data(
    x_path: str = "perceptrondata.txt",
    y_path: str = "perceptrontarget2.txt",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load features X (n_samples, n_features) and integer labels y (n_samples).

    Args:
        x_path (str, optional): Defaults to "perceptrondata.txt".
        y_path (str, optional): Defaults to "perceptrontarget2.txt".

    Returns:
        Tuple[np.ndarray, np.ndarray]: X, y.
    """
    if not os.path.exists(x_path) or not os.path.exists(y_path):
        raise FileNotFoundError(f"Could not find '{x_path}' and/or '{y_path}'.")

    X = np.loadtxt(x_path)
    y = np.loadtxt(y_path)

    # check shapes
    if y.ndim > 1:
        logging.warning("Labels have dimensions > 1. Squeezing to 1.")
        y = y.squeeze()

    # convert labels to int
    if np.allclose(y, np.round(y)):
        y = y.astype(int)

    return X, y


def split_dataset_to_train_test(
    X: np.ndarray,
    y: np.ndarray,
    training_set_ratio: float = 2 / 3,
    rng: np.random.Generator = np.random.default_rng(0),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits data into trainin X_train, y_train and test X_test, y_test set using the training set ratio.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            - [0]: Training features, X_train.
            - [1]: Test features, X_test.
            - [0]: Training labels, y_train.
            - [1]: Test labels, y_test.
    """
    n = X.shape[0]

    # shuffle indices
    idx = np.arange(n)
    rng.shuffle(idx)

    # assign to training/test set according to ratio
    n_train = int(round(training_set_ratio * n))
    training_idx = idx[:n_train]
    test_idx = idx[n_train:]
    return X[training_idx], X[test_idx], y[training_idx], y[test_idx]


def pairwise_sqr_euclidean_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Computes pairwise squared Euclidean distances between the rows of A and B.

    Args:
        A (np.ndarray): Shape (N_a, d).
        B (np.ndarray): Shape (N_b, d).

    Returns:
        np.ndarray: Matrix where D[i, j] = ||A[i] - B[j]||^2 with shape (N_a, N_b).
    """
    # square A and B, reshape to (N_a, 1) and (1, N_b)
    a2 = np.sum(A * A, axis=1)[:, None]
    b2 = np.sum(B * B, axis=1)[None, :]

    ab = A @ B.T
    return a2 - 2.0 * ab + b2


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Given predictions and ground truth provides the accuracy metric."""
    return float(np.mean(y_true == y_pred))


def missclassification_rate(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Given predictions and ground truth provides the missclasification rate (i.e., 1 - accuracy)."""
    return 1.0 - accuracy(y_true, y_pred)


