import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Constants
TRAIN_DATA_FILENAME_STR = "ldaTrain.txt"
TEST_DATA_FILENAME_STR = "ldaTest.txt"
CLASS_COUNTS = [200, 200, 100]  # N1, N2, N3
TOTAL_N = sum(CLASS_COUNTS)
CLASSES = [0, 1, 2]


def load_data(filename):
    """
    Load data from text file.
    """
    path = Path("data") / filename
    if not path.exists():
        raise ValueError(f"Path `{filename}` does not exist.")

    return np.loadtxt(path)


def estimate_parameters(X):
    """
    Estimate priors (N_j / N), means (arithmetic mean) and the pooled covariance matrix (Eq. given in ex3_eng.pdf).
    """
    N, D = X.shape
    c = len(CLASS_COUNTS)

    priors = []
    means = []

    # split X into class-specific subsets
    start_idx = 0
    X_classes = []

    for count in CLASS_COUNTS:
        end_idx = start_idx + count
        X_c = X[start_idx:end_idx]
        X_classes.append(X_c)

        # estimate prior: N_j / N
        priors.append(count / N)

        # estimate mean: arithmetic mean
        m_hat = np.mean(X_c, axis=0)
        means.append(m_hat)

        start_idx = end_idx

    """
    Estimate Pooled Covariance Matrix:
        C_hat = 1/((Sum N_j) - c) * Sum_{j=1}^c Sum_{i=1}^{N_j} (x_i^(j) - m_{hat_i}^(j))(x_i^(j) - m_{hat_i}^(j))^T
    """
    scatter_matrix_sum = np.zeros((D, D))
    for j in range(c):
        X_c = X_classes[j]
        m_c = means[j]

        # center the data for class j: x_i^(j) - m_{hat_i}^(j)
        centered = X_c - m_c

        # compute the outer product for class j: (x-m)(x-m)^T
        scatter_j = centered.T @ centered

        # accumulate
        scatter_matrix_sum += scatter_j

    # apply the normalization factor: (Sum N_j) - c = N - c
    denom = N - c
    pooled_cov = scatter_matrix_sum / denom

    return np.array(priors), np.array(means), pooled_cov


def discriminant_function(x, mean_j, cov_inv, prior_j):
    """
    Computes the LDA discriminant score for a single class j by (Eq. 293, lecture notes):
        g_j(x) = -0.5 (x - mu_j)^T Sigma^{-1} (x - mu_j) + ln P(w_j)
    """
    diff = x - mean_j

    # evaluate the mahalonobis distance: (x - mu_j)^T Sigma^{-1} (x - mu_j)
    if x.ndim == 1:
        dist_sq = diff.T @ cov_inv @ diff
    else:
        dist_sq = np.einsum("ij,jk,ik->i", diff, cov_inv, diff)

    score = -0.5 * dist_sq + np.log(prior_j)

    return score


def predict(X, means, cov, priors):
    """Apply LDA to data X. Returns estimated class labels 0, 1, 2."""
    N = X.shape[0]
    num_classes = len(means)
    cov_inv = np.linalg.inv(cov)

    scores = np.zeros((N, num_classes))
    for j in range(num_classes):
        scores[:, j] = discriminant_function(X, means[j], cov_inv, priors[j])

    # select class with maximum score (Eq. 278, lecture notes)
    return np.argmax(scores, axis=1)


def compute_error(y_true, y_pred):
    """Compute misclassification error rate."""
    return np.mean(y_true != y_pred)


def plot_results(X, y_true, means, cov, priors, title="LDA Decision Boundaries"):
    """Plots data and decision boundaries."""

    # Setup grid for decision boundaries
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))

    # Flatten grid to (N, 2)
    grid_points = np.c_[xx.ravel(), yy.ravel()]

    # predict for grid
    Z = predict(grid_points, means, cov, priors).reshape(xx.shape)

    plt.figure(figsize=(10, 8))

    # Plot contours (decision regions)
    plt.contourf(xx, yy, Z, alpha=0.2, cmap=plt.cm.coolwarm)
    plt.contour(xx, yy, Z, colors="k", linewidths=0.5)

    # Scatter plot for each class
    colors = ["blue", "red", "green"]
    labels_class = ["$\\omega_1$", "$\\omega_2$", "$\\omega_3$"]
    labels_means = ["$\\hat{m}^{(1)}$", "$\\hat{m}^{(2)}$", "$\\hat{m}^{(3)}$"]

    start_idx = 0
    for i, count in enumerate(CLASS_COUNTS):
        end_idx = start_idx + count
        plt.scatter(
            X[start_idx:end_idx, 0],
            X[start_idx:end_idx, 1],
            c=colors[i],
            label=labels_class[i],
            edgecolor="k",
            s=20,
            alpha=0.7,
        )

        # Plot mean
        plt.scatter(
            means[i][0],
            means[i][1],
            c=colors[i],
            marker="X",
            s=200,
            edgecolor="white",
            label=labels_means[i],
        )
        start_idx = end_idx

    plt.title(title)
    plt.xlabel("$x_1$")
    plt.ylabel("$x_2$")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)

    # Save plot
    output_dir = Path("output/task3")
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / "task3_lda_boundaries.png", dpi=150)
    print(f"Plot saved to {output_dir / 'task3_lda_boundaries.png'}")
    plt.show()


def save_results_to_json(
    priors, means, cov, train_err, test_err, filename="results.json"
):
    # Helper to convert numpy arrays to lists for JSON serialization
    results = {
        "priors": priors.tolist() if isinstance(priors, np.ndarray) else priors,
        "class_means": means.tolist() if isinstance(means, np.ndarray) else means,
        "pooled_covariance_matrix": (
            cov.tolist() if isinstance(cov, np.ndarray) else cov
        ),
        "training_error": float(train_err),
        "test_error": float(test_err),
    }

    output_path = Path("output/task3")
    output_path.mkdir(parents=True, exist_ok=True)
    file_path = output_path / filename

    with open(file_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Results saved to {file_path}")


def main():
    # load training and test data
    try:
        X_train = load_data(TRAIN_DATA_FILENAME_STR)
        X_test = load_data(TEST_DATA_FILENAME_STR)
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # create ground truth labels
    y_true_train = np.concatenate(
        [
            np.full(CLASS_COUNTS[0], 0),
            np.full(CLASS_COUNTS[1], 1),
            np.full(CLASS_COUNTS[2], 2),
        ]
    )
    y_true_test = np.concatenate(
        [
            np.full(CLASS_COUNTS[0], 0),
            np.full(CLASS_COUNTS[1], 1),
            np.full(CLASS_COUNTS[2], 2),
        ]
    )

    # estimate parameters
    priors_hat, means_hat, cov_hat = estimate_parameters(X_train)

    # generate plots
    plot_results(X_train, y_true_train, means_hat, cov_hat, priors_hat)

    # compute training errors
    y_pred_train = predict(X_train, means_hat, cov_hat, priors_hat)
    train_error = compute_error(y_true_train, y_pred_train)

    # compute test errors
    y_pred_test = predict(X_test, means_hat, cov_hat, priors_hat)
    test_error = compute_error(y_true_test, y_pred_test)

    # output to everything Json
    save_results_to_json(priors_hat, means_hat, cov_hat, train_error, test_error)


if __name__ == "__main__":
    main()
