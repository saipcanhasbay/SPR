"""
Contain utility functions such as plotting or data I/O.
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from typing import Sequence, Tuple
import os
import logging


"""
Utility functions from Task 1 BEGINS.
"""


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


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """
    Given predictions and ground truth provide the confusion matrix, where rows are ground truth and columns are
    predicitons.
    """
    classes = np.unique(np.concatenate([y_true, y_pred]))
    n_classes = len(classes)

    mapping = {c: i for i, c in enumerate(classes)}

    # rows = true, cols = pred
    result = np.zeros((n_classes, n_classes), dtype=int)
    for yt, yp in zip(y_true, y_pred):
        result[mapping[yt], mapping[yp]] += 1

    return result


def plot_validation_curves_all_repeats(plots_dir: Path, ks, all_val_details):
    ks_arr = np.array(ks)

    def best_grid(n: int) -> tuple[int, int]:
        import math

        if n <= 0:
            return (1, 1)
        rows = int(math.floor(math.sqrt(n)))
        columns = int(math.ceil(n / rows))

        # ensure row*columns covers n
        while rows * columns < n:
            rows += 1

        # prefer rows <= colums visually
        if rows > columns:
            rows, columns = columns, rows

        return rows, columns

    # grid/rows modes: multiple subplots
    R, C = best_grid(len(all_val_details))
    fig, axes = plt.subplots(R, C, figsize=(3.8 * C, 2.8 * R), sharex=True, sharey=True)

    # 2D array for uniform indexing
    if R == 1 and C == 1:
        axes = np.array([[axes]])
    elif R == 1:
        axes = np.array([axes])
    elif C == 1:
        axes = np.array([[ax] for ax in axes])

    # plot each repeat
    for idx, rep in enumerate(all_val_details):
        r, c = divmod(idx, C)
        ax = axes[r, c]
        mean_err = np.array(rep["mean_err"])
        std_err = np.array(rep["std_err"])
        ax.errorbar(ks_arr, mean_err, yerr=std_err, fmt="o-", capsize=3, linewidth=1)
        ax.axvline(rep["k_star"], linestyle="--", linewidth=1)
        ax.set_title(
            f"Repeat {rep['repeat']}  k*={rep['k_star']}  Test Err.={rep['test_error']:.3f}",
            fontsize=9,
        )
        ax.set_ylabel("Val. err")

    # hide unused axes
    total_slots = R * C
    for idx in range(len(all_val_details), total_slots):
        r, c = divmod(idx, C)
        axes[r, c].axis("off")

    # common labels
    for ax in axes[-1]:
        ax.set_xlabel("k")

    su = "Validation error vs k — grid of repeats"
    fig.suptitle(su, y=0.995, fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    plt.savefig(plots_dir / "fig_val_curves_grid.png", dpi=150)
    plt.close()


def most_common_k(best_ks: Sequence[int]) -> tuple[int, int]:
    """
    Return (k_mode, count) where k_mode is the most frequent k.
    If multiple ks tie for max frequency, return the smallest k.
    """
    ks = np.asarray(best_ks, dtype=int)
    uniq, counts = np.unique(ks, return_counts=True)
    max_count = counts.max()
    # tie-break to smaller k
    k_mode = int(uniq[counts == max_count].min())
    return k_mode, int(max_count)


def best_test_error_with_k(best_ks, test_errors):
    """
    Returns (min_err, k_at_min_err, repeat_index).
    Tie-break: smallest k among minima; if still tied, earliest repeat index.
    """
    te = np.asarray(test_errors, dtype=float)
    ks = np.asarray(best_ks, dtype=int)
    min_err = float(te.min())
    idxs = np.flatnonzero(te == min_err)

    # among ties, choose smallest k
    k_ties = ks[idxs]
    j = int(np.argmin(k_ties))
    chosen_idx = int(idxs[j])
    return min_err, int(k_ties[j]), chosen_idx


def plot_variability_across_random_splits(plots_dir, best_ks, test_errors):
    best_ks = np.array(best_ks)
    test_errors = np.array(test_errors)

    # Selected k* vs Distribution of selected k across random splits
    k_mode, k_mode_count = most_common_k(best_ks)
    plt.figure()
    bins = np.arange(best_ks.min(), best_ks.max() + 2) - 0.5
    plt.hist(best_ks, bins=bins, edgecolor="black", label="k* counts")
    plt.axvline(k_mode, linestyle="--", linewidth=1.5, label=f"mode k* = {k_mode}")
    plt.xlabel("Selected k*")
    plt.ylabel("Count across repeats")
    plt.title(
        f"Distribution of selected k across random splits\n(mode={k_mode}, count={k_mode_count})"
    )
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "fig_variability_k.png", dpi=150)
    plt.close()

    # test errors vs Distribution of test errors
    best_err, best_err_k, best_idx = best_test_error_with_k(best_ks, test_errors)
    plt.figure()
    plt.hist(test_errors, bins=10, edgecolor="black")
    plt.axvline(
        best_err,
        linestyle="--",
        linewidth=1.5,
        label=f"best test err = {best_err:.4f} (k*={best_err_k}, rep={best_idx})",
    )
    plt.xlabel("Test error")
    plt.ylabel("Count across repeats")
    plt.title("Distribution of test error across random splits")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plots_dir / "fig_variability_test_error.png", dpi=150)
    plt.close()


def save_task1_results(
    n_repeats,
    training_set_ratio,
    ks,
    output_dir,
    best_ks,
    test_errors,
):
    # compact per-repeat summary for quick glance
    per_repeat_summary = [
        {"repeat": i, "best_k": int(k), "test_error": float(e)}
        for i, (k, e) in enumerate(zip(best_ks, test_errors))
    ]

    # compute mode of k*
    k_mode, k_mode_count = most_common_k(best_ks)
    k_mode_fraction = float(k_mode_count) / float(n_repeats) if n_repeats else 0.0

    # compute best test error and its k*
    best_err, best_err_k, best_idx = best_test_error_with_k(best_ks, test_errors)
    print(f"Best test error: {best_err:.4f} with k*={best_err_k} (repeat {best_idx})")

    summary = {
        "n_repeats": int(n_repeats),
        "train_ratio": float(training_set_ratio),
        "k_candidates": ks,
        "best_k_mean": float(np.mean(best_ks)),
        "best_k_std": float(np.std(best_ks, ddof=1) if n_repeats > 1 else 0.0),
        "test_error_mean": float(np.mean(test_errors)),
        "test_error_std": float(np.std(test_errors, ddof=1) if n_repeats > 1 else 0.0),
        "best_k_mode": int(k_mode),
        "best_k_mode_count": int(k_mode_count),
        "best_k_mode_fraction": float(k_mode_fraction),
        "best_test_error": float(best_err),
        "best_test_error_k": int(best_err_k),
        "best_test_error_repeat": int(best_idx),
        "per_repeat_summary": per_repeat_summary,
    }

    print("Summary:")
    print(json.dumps(summary, indent=2))
    with open(output_dir / "results_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


"""
Utility functions from Task 1 ENDS.
"""
