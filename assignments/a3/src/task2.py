import json
from pathlib import Path
from matplotlib import pyplot as plt
import numpy as np
import math

# Constants
VAR_11 = 12
VAR_22 = 2
RHO_12 = -0.5  # correlation coefficient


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


def eval_correlation_matrix(rho):
    """
    Constructs the correlation matrix with given rho, which is the covariace matrix of Z-standardized variables.
    """
    return np.array(
        [
            [1.0, rho],
            [rho, 1.0],
        ]
    )


def rayleigh_quotient(A, w):
    """
    Compute the Rayleigh quotient (Eq. 250, lecture notes)
        r(w) = ((w^T) A w) / (w^T w).
    """
    numerator = w.T @ A @ w
    denom = w.T @ w
    return numerator / denom


def compute_parametric_curve(mat, n_steps=360):
    """
    Generate points for the parametric curve `r(w) w`.

    Returns:
        curve_coors: X and Y coordinates of the curve, shape: (2, N).
        eigenvalues: Eigenvalues of the matrix `mat`.
        eigenvectors: Eigenvectors of the matrix `mat`.
    """
    angles = np.linspace(0, 2 * np.pi, n_steps)
    curve_points = []

    for theta in angles:
        # unit vector w rotation from 0 to 360 degrees
        w = np.array([np.cos(theta), np.sin(theta)])

        # calculate Rayleigh quotient r(w)
        r = rayleigh_quotient(mat, w)

        # scale the vector by r(w): p = r(w) * w
        curve_points.append(r * w)

    curve_coords = np.array(curve_points).T

    """
    Calculate eigenvectors/values for superimposition. Eigenvalue decomposition,
    see Eq. 247 in lecture notes: A = E Lambda E^T.
    """
    eigenvals, eigenvecs = np.linalg.eigh(mat)

    return curve_coords, eigenvals, eigenvecs


def plot_rayleigh_curve(ax, mat, title, color_curve):
    """Plots the Rayleigh curve and eigenvectors on a given axis `ax`."""
    # compute the curve coordinates and eigenvalues/vectors
    curve_coords, eigenvals, eigenvecs = compute_parametric_curve(mat)

    # plot the parametrix curve
    ax.plot(
        curve_coords[0, :],
        curve_coords[1, :],
        label="$r(w) \\cdot w$",
        color=color_curve,
        linewidth=2,
    )

    """
    Superimpose scaled eigenvectors. See also Lemma 3 (lecture notes, p. 310):
    Extremal values of Rayleigh quotient (Eq. 250), are the eigenvectors of mat.
    """
    origin = np.zeros(2)

    colors = ["red", "blue"]
    for i in range(2):
        # scale eigenvector by its eigenvalue
        scaled_eigenvec = eigenvals[i] * eigenvecs[:, i]

        # plot arrwo
        ax.quiver(
            *origin,
            *scaled_eigenvec,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=colors[i],
            width=0.005,
            label=f"Eigenvector {i+1}\n($\\lambda_{i+1}={eigenvals[i]:.2f}$)",
        )

        # optionally plot the negative direction for symmetry
        ax.quiver(
            *origin,
            *-scaled_eigenvec,
            angles="xy",
            scale_units="xy",
            scale=1,
            color=colors[i],
            width=0.005,
            alpha=0.5,
        )

    ax.set_title(title)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend(loc="best", fontsize="small")
    ax.axis("equal")


def main():
    # create output directories
    output_dir = Path("output/task2")
    output_dir.mkdir(parents=True, exist_ok=True)

    # define matrices
    cov_mat = eval_covariance_matrix(VAR_11, VAR_22, RHO_12)
    corr_mat = eval_correlation_matrix(RHO_12)

    # setup plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # plot for covariance matrix
    plot_rayleigh_curve(
        axes[0],
        cov_mat,
        title="Rayleigh Quotient: Covariance Matrix\n(Eq. 220, Lec. Notes)",
        color_curve="darkorange",
    )

    # plot for correlation matrix
    plot_rayleigh_curve(
        axes[1],
        corr_mat,
        title="Rayleigh Quotient: Correlation Matrix",
        color_curve="purple",
    )

    print(
        "The Rayleigh quotient r(w) represents the variance of the data projected onto direction w."
    )
    print("For the Covariance Matrix:")
    print(
        f"  Eigenvalues (Variances along principal axes): {np.linalg.eigvalsh(cov_mat)}"
    )
    print("For the Correlation Matrix:")
    print(f"  Eigenvalues: {np.linalg.eigvalsh(corr_mat)}")

    # Save result
    plt.tight_layout()
    plot_path = output_dir / "task2_rayleigh.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Plot successfully saved to {plot_path}")


if __name__ == "__main__":
    main()
