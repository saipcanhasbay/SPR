import json
from pathlib import Path
from matplotlib import pyplot as plt
import numpy as np
import math

# Constants
MU = np.array([4, 7])
VAR_11 = 12
VAR_22 = 2
RHO_12 = -0.5  # correlation coefficient
N = 300


def eval_covariance_matrix(var11, var22, rho):
    """
    Compute the covariance matrix from given variances and correlation.

    Correlation coefficient (Eq.233, lecture notes):

        sigma_xy = rho * sigma_x * sigma_y
    """
    sigma_x, sigma_y = math.sqrt(var11), math.sqrt(var22)

    # covariance is calculated by Eq. 233, lecture notes
    sigma_xy = rho * sigma_x * sigma_y

    return np.array([[var11, sigma_xy], [sigma_xy, var22]])


def estimate_mean(data):
    """
    Compute estimator for the mean vector (Eq. 202, lecture notes):
        m^hat = 1/N Sum_{i=1}^N x_i
    """
    N = data.shape[1]
    return np.sum(data, axis=1) / N


def estimate_covariance(data, estimated_mean):
    """
    Compute the unbiased estimator forr the covariance matrix (Eq. 203, lecture
    notes):
        Sigma^hat = 1/(N-1) Sum_{i=1}^N (X_i - mu^hat)(X_i - mu^hat)^T
    """
    N = data.shape[1]

    # center the data (Eq. 204, lecture notes)
    centered_data = data - estimated_mean.reshape(-1, 1)

    # compute the outer product XX^T (i.e., Eq.203/205 in lecture notes)
    scatter_matrix = centered_data @ centered_data.T

    return scatter_matrix / (N - 1)


def estimate_correlation(estimated_cov):
    """
    Compute the estimator for the correlation coefficient (Eq. 238 in lecture
    notes):
        r^hat = sigma^hat_xy / sigma^hat_x sigma^hat_y

    Recall also estimated_cov = Sigma_hat = ([var_hat_x, sigma_hat_xy],
    [sigma_hat_yx, var_hat_y]).
    """
    var_hat_x = estimated_cov[0, 0]
    var_hat_y = estimated_cov[1, 1]
    sigma_hat_xy = estimated_cov[0, 1]

    return sigma_hat_xy / (math.sqrt(var_hat_x) * math.sqrt(var_hat_y))


def task_a(mu, var_11, var_22, rho, N):
    Sigma = eval_covariance_matrix(var_11, var_22, rho)

    # eigenvalue decomposition, see Eq. 247 in lecture notes: A = E Lambda E^T
    eigenvalues, eigenvectors = np.linalg.eigh(Sigma)

    """
    Construct the transformation matrix for coloring. Whitening transform is
    defined as (Eq.261, lecture notes):
        Y^w = Lambda^(-1/2) E^T (X - mu_x).
    To generate we need inverse whitening transform (E Lambda^(-1/2)). See also
    page 323 in lecture notes regarding generation.
    """
    eigenvalues_sqrt = np.diag(np.sqrt(eigenvalues))
    inverse_coloring = eigenvectors @ eigenvalues_sqrt

    # generate a sample of 600 iid realisations from N(0, 1) arranged in 2x300
    X_white = np.random.standard_normal((2, N))

    """
    Apply the inverse transform: X = T X_white + mu.
    
    Recall the original transform Y^w = Lambda^(-1/2) E^T (X - mu_x). Here the
    term (X - mu_x) leads to 0 mean. In other words, to turn the data x with
    mean mu into white noise y with mean 0, we subtract: (x - mu). Therefore in
    the inverse we have to add back mu:
        Lambda^(1/2) y = E^T (x - mu) # recall E is orthogonal, so EE^T = I
        E Lambda^(1/2) y = x - mu
        x = E Lambda^(1/2) y + mu,
    where E Lambda^(1/2) is the `inverse_coloring` transform.
    """
    X_colored = (inverse_coloring @ X_white) + mu.reshape(-1, 1)

    return X_white, X_colored


def task_b(X_colored):
    """
    Implements estimators for the mean, the covariance and correlation matrix and apply them to the sample.
    """
    mean_hat = estimate_mean(X_colored)
    cov_hat = estimate_covariance(X_colored, mean_hat)
    rho_hat = estimate_correlation(cov_hat)
    return mean_hat, cov_hat, rho_hat


def task_c(X_colored):
    """
    Numpy implementations for comparison
    """
    np_mean = np.mean(X_colored, axis=1)
    np_cov = np.cov(X_colored)
    np_rho = np.corrcoef(X_colored)[0, 1]

    return np_mean, np_cov, np_rho


def save_results_to_json(
    output_dir, np_mean, np_cov, np_rho, mean_hat, cov_hat, rho_hat
):
    true_sigma = eval_covariance_matrix(VAR_11, VAR_22, RHO_12)

    # Structure the data
    results = {
        "parameters": {
            "mu": MU.tolist(),
            "var_11": VAR_11,
            "var_22": VAR_22,
            "rho": RHO_12,
            "N": N,
        },
        "manual_implementation": {
            "mean": mean_hat.tolist(),
            "covariance_matrix": cov_hat.tolist(),
            "correlation": float(rho_hat),
        },
        "numpy_implementation": {
            "mean": np_mean.tolist(),
            "covariance_matrix": np_cov.tolist(),
            "correlation": float(np_rho),
        },
        # 2. Comparison 1: Implementation Correctness (Manual vs Numpy)
        # Expected: 0
        "sanity_check_vs_numpy": {
            "mean_diff": np.abs(mean_hat - np_mean).tolist(),
            "cov_diff": np.abs(cov_hat - np_cov).tolist(),
            "rho_diff": float(np.abs(rho_hat - np_rho)),
        },
        # 3. Comparison 2: Statistical Estimation Error (Manual vs Truth)
        # Expected: little sampling error
        "estimation_error_vs_truth": {
            "mean_error": np.abs(mean_hat - MU).tolist(),
            "covariance_error": np.abs(cov_hat - true_sigma).tolist(),
            "correlation_error": float(np.abs(rho_hat - RHO_12)),
        },
    }

    # Write to file
    output_path = output_dir / "task1_results.json"
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Results successfully saved to {output_path}")


def visualize_results(output_dir, X_white, X_colored, X_true, mu, true_sigma):
    """
    Plots the three stages of data:
    1. White Noise (Source)
    2. Manually Colored (Result)
    3. Numpy Generated (Reference/Ground Truth)
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Helper to format subtitle
    def get_stats_str(data):
        m = np.mean(data, axis=1)
        c = np.cov(data)
        return f"Mean: [{m[0]:.1f}, {m[1]:.1f}]\nVar: [{c[0,0]:.1f}, {c[1,1]:.1f}]\nCov: {c[0,1]:.1f}"

    # 1. White Noise
    axes[0].scatter(X_white[0, :], X_white[1, :], alpha=0.5, c="gray")
    axes[0].set_title("1. Source: White Noise\n$N(0, I)$")
    axes[0].set_xlabel("$x_1$")
    axes[0].set_ylabel("$x_2$")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].text(
        0.05,
        0.95,
        get_stats_str(X_white),
        transform=axes[0].transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )
    axes[0].axis("equal")

    # 2. Colored (Manual)
    axes[1].scatter(X_colored[0, :], X_colored[1, :], alpha=0.5, c="blue")
    axes[1].set_title(
        "2. Transformed: Colored (Manual)\n$X = E\\Lambda^{1/2}X_{white} + \\mu$"
    )
    axes[1].set_xlabel("$x_1$")
    axes[1].grid(True, linestyle="--", alpha=0.6)
    axes[1].text(
        0.05,
        0.95,
        get_stats_str(X_colored),
        transform=axes[1].transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )
    axes[1].axis("equal")

    # 3. Ground Truth (Numpy)
    axes[2].scatter(X_true[0, :], X_true[1, :], alpha=0.5, c="green")
    axes[2].set_title("3. Reference: Numpy Built-in\n`random.multivariate_normal`")
    axes[2].set_xlabel("$x_1$")
    axes[2].grid(True, linestyle="--", alpha=0.6)
    axes[2].text(
        0.05,
        0.95,
        get_stats_str(X_true),
        transform=axes[2].transAxes,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )
    axes[2].axis("equal")

    plt.tight_layout()

    plot_path = output_dir / "task1_visualization.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot successfully saved to {plot_path}")


if __name__ == "__main__":
    # create output directories
    output_dir = Path("output/task1")
    output_dir.mkdir(parents=True, exist_ok=True)

    X_white, X_colored = task_a(MU, VAR_11, VAR_22, RHO_12, N)
    mean_hat, cov_hat, rho_hat = task_b(X_colored)
    np_mean, np_cov, np_rho = task_c(X_colored)

    save_results_to_json(
        output_dir, np_mean, np_cov, np_rho, mean_hat, cov_hat, rho_hat
    )

    # visualize samples
    true_sigma = eval_covariance_matrix(VAR_11, VAR_22, RHO_12)
    X_true = np.random.multivariate_normal(MU, true_sigma, N).T
    visualize_results(output_dir, X_white, X_colored, X_true, MU, true_sigma)
