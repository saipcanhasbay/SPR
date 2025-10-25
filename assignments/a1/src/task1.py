"""
Implements the bullet points from 1 UE-I.1, ex1_eng.pdf.
"""

from typing import Sequence, Tuple
from pathlib import Path
import numpy as np
from tqdm import tqdm
import src.utils as utils
import logging

from src.utils import save_task1_results


def knn_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_eval: np.ndarray,
    k: int,
) -> np.ndarray:
    """
    Predict labels for `X_eval` using k-nearest-neighbor on (X_train, y_train).

    On tie: pick the smallest label among ties.

    Assumes labels are 0..C-1 (asserted below).

    Args:
        X_train (np.ndarray): Training features X (n_samples, n_features).
        y_train (np.ndarray): Training labels y (n_samples).
        X_eval (np.ndarray): Test/Evaluation features X (n_samples, n_features)
        k (int): Number of neighbors.

    Returns:
        np.ndarray: Predicted labels y (n_samples).
    """
    n_samples_train = X_train.shape[0]
    if k < 1 or k > n_samples_train:
        raise ValueError("k must be in [1, n_samples_train]")

    # label sanity checks so we can use np.bincount safely
    if not np.issubdtype(y_train.dtype, np.integer):
        # allow float labels that are ints in value
        if np.allclose(y_train, np.round(y_train)):
            y_train = y_train.astype(int)
        else:
            raise TypeError("y_train must be integer labels (or float integers).")
    uniq = np.unique(y_train)
    C = int(uniq[-1]) + 1
    assert uniq[0] == 0 and np.array_equal(
        uniq, np.arange(C)
    ), "Labels must be non-negative and contiguous starting at 0 (0..C-1)."

    # compute squared euclidean distance between X_eval/X_train
    D = utils.pairwise_sqr_euclidean_dist(X_eval, X_train)

    # get indices of k nearest neighbors, shape: (n_eval, k)
    nn_idx = np.argpartition(D, kth=k - 1, axis=1)[:, :k]

    n_samples_eval = X_eval.shape[0]
    preds = np.empty(n_samples_eval, dtype=y_train.dtype)
    for i in range(n_samples_eval):
        # get neigboring labels
        neighbor_labels = y_train[nn_idx[i]]

        # count occurances for each class
        counts = np.bincount(neighbor_labels, minlength=C)

        # find which labels have max count, incase of ties pick smaller label
        preds[i] = int(np.argmax(counts))

    return preds


def kfold_indices(n: int, n_folds: int, rng: np.random.Generator) -> list:
    """Return shuffled indices splitted inside a list"""
    idx = np.arange(n)
    rng.shuffle(idx)
    return np.array_split(idx, n_folds)


def cross_validation_k(
    X_train: np.ndarray,
    y_train: np.ndarray,
    ks: Sequence[int],
    n_folds: int = 5,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    n-fold cross-validation over k values.

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]:
            - [0]: Mean errors, shape: (len(ks), ).
            - [1]: Standard deviation of errors, shape: (len(ks), ).
            - [2]: Errors per fold, shape: (len(ks), n_folds).
    """
    rng = np.random.default_rng(seed)
    N_y = len(y_train)
    folds = kfold_indices(N_y, n_folds, rng)

    per_fold = np.zeros((len(ks), n_folds), dtype=float)
    for fold, validation_idx in enumerate(folds):
        # get X_validation, y_validation per fold
        X_validation_fold, y_validation_fold = (
            X_train[validation_idx],
            y_train[validation_idx],
        )

        # get train idx by set difference between two arrays
        train_idx = np.setdiff1d(np.arange(N_y), validation_idx, assume_unique=False)

        # get X_train, y_train per fold
        X_train_fold, y_train_fold = X_train[train_idx], y_train[train_idx]

        for j, k in enumerate(ks):
            y_pred = knn_predict(
                X_train_fold,
                y_train_fold,
                X_validation_fold,
                min(k, X_train_fold.shape[0]),
            )
            per_fold[j, fold] = utils.missclassification_rate(y_validation_fold, y_pred)

    # compute errors
    mean_errors = per_fold.mean(axis=1)
    std_errors = (
        per_fold.std(axis=1, ddof=1) if n_folds > 1 else np.zeros_like(mean_errors)
    )

    return mean_errors, std_errors, per_fold


def choose_k(ks: Sequence[int], mean_errors: np.ndarray) -> int:
    """Pick the k with minimal error. Ties are broken by choosen the smallest k."""
    best_idx = np.flatnonzero(mean_errors == np.min(mean_errors))
    return int(ks[np.min(best_idx)])


def main():
    # logging related
    logger = logging.getLogger()
    logger.setLevel(logging.WARN)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARN)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    logging.info("Setup logger.")

    # configuration
    base_seed = 2025
    n_repeats = 5000
    training_set_ratio = 2 / 3
    ks = list(range(1, 51))
    n_folds = 5
    x_path = "data/perceptrondata.txt"
    y_path = "data/perceptrontarget2.txt"

    # create output directories
    output_dir = Path("output/task1")
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    logging.info("Setup output folders.")

    # load data
    try:
        X, y = utils.load_perceptron_data(x_path, y_path)
        logging.info("Successfully read the features and labels.")
    except FileNotFoundError as e:
        print(str(e))
        return

    best_ks = []
    test_errors = []
    all_val_details = []

    for r in tqdm(
        range(n_repeats),
        total=n_repeats,
    ):
        rng = np.random.default_rng(base_seed + r)

        # split dataset
        logging.info(f"r={r}: Split dataset.")
        X_train, X_test, y_train, y_test = utils.split_dataset_to_train_test(
            X, y, training_set_ratio=training_set_ratio, rng=rng
        )

        # n-fold cross-validation on training set
        logging.info(f"r={r}: {n_folds}-cross-validation.")
        mean_err, std_err, per_fold = cross_validation_k(
            X_train, y_train, ks, n_folds, seed=base_seed + r
        )

        # find the optimal k
        k_star = choose_k(ks, mean_err)
        logging.info(f"r={r}: Optimal k*={k_star}")

        # train on full training set with optimal k
        logging.info(f"r={r}: Train on full training set and evaluate on test.")
        y_pred = knn_predict(X_train, y_train, X_test, k_star)

        # evaluate on the test set
        err_test = utils.missclassification_rate(y_test, y_pred)

        # record best k and errors
        best_ks.append(k_star)
        test_errors.append(err_test)

        # save details for plotting later
        all_val_details.append(
            {
                "repeat": r,
                "ks": ks,
                "mean_err": mean_err.tolist(),
                "std_err": std_err.tolist(),
                "k_star": int(k_star),
                "test_error": float(err_test),
            }
        )

    # plot validation curves
    if n_repeats <= 20:
        utils.plot_validation_curves_all_repeats(plots_dir, ks, all_val_details)

    # plot variability
    utils.plot_variability_across_random_splits(plots_dir, best_ks, test_errors)

    # print and save results
    save_task1_results(
        n_repeats,
        training_set_ratio,
        ks,
        output_dir,
        best_ks,
        test_errors,
    )

    print(f"Results are in: `{output_dir.absolute()}`.")


if __name__ == "__main__":
    main()
