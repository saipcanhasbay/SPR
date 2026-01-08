"""
Implements the bullet points from 3 UE-I.3, ex3_eng.pdf.
"""

import json
from pathlib import Path
from typing import Tuple

import math
import numpy as np
import matplotlib.pyplot as plt

"""Constants"""
MU_H0 = 4.0
SIGMA2_H0 = 1.0

MU_H1 = 5.0
SIGMA2_H1 = 1.0

# Two prior pairs: (P(H0), P(H1))
PREVALENCE_PAIRS: Tuple[Tuple[float, float], ...] = (
    (0.90, 0.10),
    (0.99, 0.01),
)

# Threshold (decision boundary) range for x*
X_MIN = 0.0
X_MAX = 10.0
N_GRID = 500  # number of threshold points

"""Helpers"""


def normal_pdf(x, mean, var):
    """
    PDF of the Normal Distribution for a given mean and variance

        f(x) = 1 / sqrt(2pi sigma^2) exp(-0.5 * (x - mean)^2 / sigma^2))

    See also https://en.wikipedia.org/wiki/Normal_distribution.
    """
    x = np.asarray(x)
    std = math.sqrt(var)
    return (1.0 / (std * math.sqrt(2.0 * math.pi))) * np.exp(
        -0.5 * ((x - mean) / std) ** 2
    )


def class_conditional_pdfs(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    The marginal PDF p(x) is defined as (Eq.133):

        p(x) = \\sum_j p(x | H_j) P(H_j),

    where P(H_j) is the prior and p(x | H_j) is the class conditional PDFs.

    Therefore each p(x | H_j) is just the Gaussian PDF with mu_i and sigma_i^2:

        p(x | H_j) = 1 / sqrt(2pi sigma_i^2) exp(-0.5 * (x - mu_i)^2 / sigma_i^2)).

    Equivalent implementation to task2.py.
    """
    p_x_given_H0 = normal_pdf(x, MU_H0, SIGMA2_H0)
    p_x_given_H1 = normal_pdf(x, MU_H1, SIGMA2_H1)
    return p_x_given_H0, p_x_given_H1


def marginal_pdf(x: np.ndarray, p_H0: float, p_H1: float) -> np.ndarray:
    """
    The marginal PDF p(x) is defined as (Eq.133):

        p(x) = \\sum_j p(x | H_j) P(H_j),

    where P(H_j) is the prior and p(x | H_j) is the class conditional PDFs. Here j=1, 2.

    Equivalent implementation to task2.py.
    """
    p_x_given_H0, p_x_given_H1 = class_conditional_pdfs(x)
    return p_H0 * p_x_given_H0 + p_H1 * p_x_given_H1


def posteriors(
    x: np.ndarray, p_H0: float, p_H1: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Posteriors via Bayess rule state (Eq. 134):

        P(H_j | x) = p(x | H_j) P(H_j) / p(x),

    where p(x | H_j) is the class conditional PDFs, P(H_j) is the prior and p(x) is the marginal PDF (Eq. 133).

    Equivalent implementation to task2.py.
    """
    p_x_given_H0, p_x_given_H1 = class_conditional_pdfs(x)

    # numerator p(x | H_j) P(H_j) for j=1,2
    num0 = p_x_given_H0 * p_H0
    num1 = p_x_given_H1 * p_H1

    # denominator: p(x) = \\sum_j p(x | H_j) P(H_j), for j=1,2 (Eq. 133)
    denom = num0 + num1  # p(x)

    # safe divison
    eps = 1e-12
    denom_safe = np.maximum(denom, eps)

    # compute posteriors P(H_j | x) (Eq. 134)
    post_H0 = num0 / denom_safe
    post_H1 = num1 / denom_safe

    return post_H0, post_H1


def normal_cdf(x, mean: float, var: float):
    """
    CDF of the Normal distribution N(mean, var).

    Let Z ~ N(0, 1) with standard normal CDF Phi(z). For a general Normall variable X ~ N(mean, var), with
    sigma = sqrt(var),

        F_X(x; mean, var) = P(X <= x) = Phi((x - mean) / sigma).

    The standard Normal CDF can be expressed via the error function:

        Phi(z) = 0.5 * (1 + erf(z / sqrt(2))).

    See also:
        - Normal distribution, cumulative distribution function:
        https://en.wikipedia.org/wiki/Normal_distribution#Cumulative_distribution_function
        - Error function: https://en.wikipedia.org/wiki/Error_function
    """
    x = np.asarray(x, dtype=float)
    sigma = math.sqrt(var)

    # standardise and apply error function
    z = (x - mean) / (sigma * math.sqrt(2.0))

    erf_vectorized = np.vectorize(math.erf)
    return 0.5 * (1.0 + erf_vectorized(z))


def normal_right_tail(x, mean: float, var: float):
    """
    Right tail probability P(X >= x) for X ~ N(mean, var).

    Fr a continuous distribution with CDF F_X:

        P(X >= x) = 1 - F_X(x).

    See also `normal_cdf()`.
    """
    cdf_vals = normal_cdf(x, mean, var)
    return 1.0 - cdf_vals


def ppv_for_thresholds(x_star: np.ndarray, p_H0: float, p_H1: float) -> np.ndarray:
    """
    Compute positive predictive value (i.e., PPV(x*) = P(H1 | +)) for an array of `x_star` given priors `p_H0` and `p_H1`.

    For a fixed deciison boundary x*, the decision rule is:

        - Decide H1 ("test positive") if X >= x*,
        - Decide H0 ("test negative") if X < x*.

    The conditional probabilities of a positive test is (Eq. 1, sheet):

        P(+ | H1) = \\int_{x*}^{inf} p(x | H1) dx,

    which is the right tail probability of a normal distribution starting at x*:

        P(+ | H1) = \\int_{x*}^{inf} N(x; mu=5, sigma^2=1) dx = 1 - F_N (x*)

        P(+ | H0) = \\int_{x*}^{inf} N(x; mu=4, sigma^2=1) dx = 1 - F_N (x*)

    where F_N is the normal CDF.

    Using Bayes theorem (Eq. 2 exercise sheet) we can compute the posterior probability of H1 given a positive test

        PPV(x*) = P(H1 | +) = \\frac{P(+ | H1) P(H1)}{P(+ | H1) P(H1) + P(+ | H0) P(H0)}
    """
    x_star = np.asarray(x_star, dtype=float)

    # true positive rate at x*
    p_plus_given_H1 = normal_right_tail(x_star, MU_H1, SIGMA2_H1)

    # false positive rate at x*
    p_plus_given_h0 = normal_right_tail(x_star, MU_H0, SIGMA2_H0)

    # compute numerator and denominator of PPV
    numerator = p_plus_given_H1 * p_H1
    denom = numerator + p_plus_given_h0 * p_H0

    # avoid div by zero
    eps = 1e-15
    denom_safe = np.maximum(denom, eps)

    return numerator / denom_safe


def task3_a(output_dir: Path) -> None:
    """
    Solve task 3 A-III.3 (a) from ex2_eng.pdf.

    For each prevalence pair, computes and visualises the positive predictive value

        PPV(x*) = P(H1 | +)

    as a function of the decision boundary x*.
    """
    # threshold grid
    x_star = np.linspace(X_MIN, X_MAX, N_GRID)

    # compute PPV curves
    (pH0_1, pH1_1), (pH0_2, pH1_2) = PREVALENCE_PAIRS

    ppv_1 = ppv_for_thresholds(x_star, pH0_1, pH1_1)
    ppv_2 = ppv_for_thresholds(x_star, pH0_2, pH1_2)

    # plot
    plt.figure(figsize=(8, 5))
    plt.plot(
        x_star,
        ppv_1,
        label=f"PPV(x*), P(H0)={pH0_1:.2f}, P(H1)={pH1_1:.2f}",
    )
    plt.plot(
        x_star,
        ppv_2,
        label=f"PPV(x*), P(H0)={pH0_2:.2f}, P(H1)={pH1_2:.2f}",
        linestyle="--",
    )

    plt.xlabel("Decision boundary $x^*$")
    plt.ylabel("Positive predictive value  PPV = P(H1 | +)")
    plt.title("PPV as function of decision boundary $x^*$ for two prevalences")
    plt.ylim(-0.05, 1.05)
    plt.grid(True, alpha=0.3)
    plt.legend()

    out_path = output_dir / "task_3_a_ppv_vs_threshold.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Task 3 (a): PPV vs. threshold plot saved to: {out_path}")
    plt.close()


def bayes_classification(
    x: np.ndarray, p_H0: float, p_H1: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Classify points x by the Bayes decision rule (Eq. 135):

        k = arg max_j P(H_j | X = x).

    1. Compute posteriors for each class, P(H_0 | x), P(H_1 | x).
    2. Assign class to H_0 if P(H_0 | x) >= P(H_1 | x) else H0.

    Returns:
        labels, post_H0, post_H1
        - labels: 0 for H0, 1 for H1.

    Equivalent implementation to task2.py.
    """
    post_H0, post_H1 = posteriors(x, p_H0, p_H1)
    labels = np.where(post_H1 >= post_H0, 1, 0)
    return labels, post_H0, post_H1


def bayes_error_rate(x_star: float, p_H0: float, p_H1: float) -> float:
    """
    For given priors P(H0) and P(H1) and threshold x* compute the bayes error rate.

    For the decision rule "decide H1 if X >= x*"  the conditional error probabilities are:

        P(error | H0) = P(decide H1 | H0) = P(X >= x* | H0),
        P(error | H1) = P(decide H0 | H1) = P(X < x* | H1).

    The overall error rate is the expectation over priosr (Eq. 140):

        P(error) = P(H0) P(error | H0) + P(H1) P(error | H1).

    We use Normal CDF and tail probabilities to evaluate.
    """
    # false positives under H0
    p_error_given_H0 = normal_right_tail(x_star, MU_H0, SIGMA2_H0)
    # false negatives under H1
    p_error_given_H1 = normal_cdf(x_star, MU_H1, SIGMA2_H1)

    return float(p_H0 * p_error_given_H0 + p_H1 * p_error_given_H1)


def task3_b(output_dir: Path) -> None:
    """
    Solve task 3 A-II.3 (b) from ex2_eng.pdf.

    For each prevalence pair we Compute the Bayes-optimal decision boundary x* and compute the corresponding Bayes
    error rate and finally visualize results.
    """
    x = np.linspace(X_MIN, X_MAX, 1000)

    results = []

    # (1) Figure: class-conditional PDFs and marginal p(x)
    fig_pdfs, axes_pdfs = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    # (2) Figure: posteriors and decision boundary
    fig_post, axes_post = plt.subplots(1, 2, figsize=(12, 4), sharey=True)

    for idx, (p_H0, p_H1) in enumerate(PREVALENCE_PAIRS):
        # Bayes classification on grid
        labels, post_H0, post_H1 = bayes_classification(x, p_H0, p_H1)

        # decision boundary ~ first point where classifier switches from
        #  H0 (0) to H1 (1)
        change_idx = np.where(np.diff(labels) != 0)[0]
        if len(change_idx) == 0:
            x_star = np.nan
        else:
            i = change_idx[0]
            # mid-point between the two grid points where it changes label
            x_star = 0.5 * (x[i] + x[i + 1])

        # Bayes error using that threshold
        error = bayes_error_rate(x_star, p_H0, p_H1)

        results.append(
            {
                "P_H0": p_H0,
                "P_H1": p_H1,
                "x_star": x_star,
                "bayes_error": error,
            }
        )

        # Figure 1: class-conditional PDFs and marginal p(x)
        ax_pdfs = axes_pdfs[idx]

        p_x_given_H0, p_x_given_H1 = class_conditional_pdfs(x)
        p_x = marginal_pdf(x, p_H0, p_H1)

        ax_pdfs.plot(x, p_x_given_H0, label=r"$p(x \mid H_0)$")
        ax_pdfs.plot(x, p_x_given_H1, label=r"$p(x \mid H_1)$")
        ax_pdfs.plot(x, p_x, label=r"$p(x)$")

        ax_pdfs.set_xlabel("x")
        if idx == 0:
            ax_pdfs.set_ylabel("Density / pdf")
        ax_pdfs.set_title(rf"$P(H_0)={p_H0:.2f},\ P(H_1)={p_H1:.2f}$")
        ax_pdfs.grid(True, alpha=0.3)
        ax_pdfs.legend()

        # Figure 2: posteriors and decision boundary
        ax_post = axes_post[idx]

        ax_post.plot(x, post_H0, label=r"$P(H_0 \mid x)$")
        ax_post.plot(x, post_H1, label=r"$P(H_1 \mid x)$")
        ax_post.axhline(0.5, linestyle=":", alpha=0.5, label="$0.5$")
        ax_post.axvline(
            x_star,
            linestyle="--",
            label=rf"$x^* \approx {x_star:.2f}$",
        )

        ax_post.set_xlabel("x")
        if idx == 0:
            ax_post.set_ylabel(r"Posterior probability $P(H_i \mid x)$")
        ax_post.set_ylim(-0.05, 1.05)
        ax_post.set_title(
            rf"$P(H_0)={p_H0:.2f},\ P(H_1)={p_H1:.2f}$" f"\nBayes error ≈ {error:.3f}"
        )
        ax_post.grid(True, alpha=0.3)
        ax_post.legend()

    # Save figure 1
    fig_pdfs.tight_layout()
    out_plot_pdfs = output_dir / "task_3_b_class_conditional_and_marginal.png"
    fig_pdfs.savefig(out_plot_pdfs, dpi=150)
    print(f"Task 3 (b): class conditional + marginal plot saved to: {out_plot_pdfs}")
    plt.close(fig_pdfs)

    # Save figure 2
    fig_post.tight_layout()
    out_plot_post = output_dir / "task_3_b_posteriors_and_boundaries.png"
    fig_post.savefig(out_plot_post, dpi=150)
    print(
        f"Task 3 (b): posteriors + decision boundaries plot saved to: {out_plot_post}"
    )
    plt.close(fig_post)

    # Save numeric results to JSON
    json_obj = {
        "MU_H0": MU_H0,
        "SIGMA2_H0": SIGMA2_H0,
        "MU_H1": MU_H1,
        "SIGMA2_H1": SIGMA2_H1,
        "results": results,
    }
    out_json = output_dir / "task_3_b_decision_boundary_and_bayes_error.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(json_obj, f, indent=2)
    print(f"Task 3 (b): numeric results saved to: {out_json}")


def roc_curve(x_star: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes the receiver operating characteristic curve (ROC) curve false-positive rate (FPR) and true-positive rate
    (TPR) from a grid of thresholds x*.

    For each x* we define "decide H1 if X >= x*, else H0". Therefore:

        TPR(x*) = P(X >= x* | H1),
        FPR(x*) = P(X >= x* | H0).

    We use Normal right-tail probabilities for the corresponding class-conditionals.

    For increasing thresholds, (FPR, TPR) moves from (1,1) to (0,0), we reverse.
    """
    x_star = np.asarray(x_star, dtype=float)

    fpr = normal_right_tail(x_star, MU_H0, SIGMA2_H0)
    tpr = normal_right_tail(x_star, MU_H1, SIGMA2_H1)

    return fpr[::-1], tpr[::-1]


def auc_from_roc(fpr: np.ndarray, tpr_arr: np.ndarray) -> float:
    """
    We compute the area under the receiver operating characteristic curve (ROC) curve (AUC) using the trapezoid rule.
    """
    fpr_arr = np.asarray(fpr, dtype=float)
    tpr_arr = np.asarray(tpr_arr, dtype=float)

    # sort by fpr to be safe
    order = np.argsort(fpr_arr)
    fpr_sorted = fpr_arr[order]
    tpr_sorted = tpr_arr[order]

    return float(np.trapezoid(tpr_sorted, fpr_sorted))


def task3_c(output_dir: Path) -> None:
    """
    Solve task 3 A-II.3 (c) from ex2_eng.pdf.

      1. Compute the ROC curve for the antibody test by sweeping the
         decision boundary x* over a grid and computing

             FPR(x*) = P(X >= x* | H0),
             TPR(x*) = P(X >= x* | H1).

      2. Approxximate the area under the ROC curve (AUC).

      3. Mark the Bayess-optimal operating points (one for each prevalence
         pair) on the ROC curve. These are the points corresponding to the
         decision boundaries found in part (b).
    """
    # grid values
    x_star_grid = np.linspace(X_MIN, X_MAX, N_GRID)

    # compute ROC and area under the curve
    fpr, tpr = roc_curve(x_star_grid)
    auc = auc_from_roc(fpr, tpr)

    # Bayes-optimal operatin points for each priors
    operating_points = []

    for p_H0, p_H1 in PREVALENCE_PAIRS:
        # Bayes threshold from posteriors - as in task3_b
        labels, post_H0, post_H1 = bayes_classification(x_star_grid, p_H0, p_H1)

        change_idx = np.where(np.diff(labels) != 0)[0]
        if len(change_idx) == 0:
            x_star = np.nan
            fpr_star = np.nan
            tpr_star = np.nan
        else:
            i = change_idx[0]
            x_star = 0.5 * (x_star_grid[i] + x_star_grid[i + 1])

            # FPR/TPR at that x*
            fpr_star = normal_right_tail(x_star, MU_H0, SIGMA2_H0)
            tpr_star = normal_right_tail(x_star, MU_H1, SIGMA2_H1)

        operating_points.append(
            {
                "P_H0": p_H0,
                "P_H1": p_H1,
                "x_star": x_star,
                "FPR": fpr_star,
                "TPR": tpr_star,
            }
        )

    # Plot ROC
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC ≈ {auc:.3f})")

    # random classifier line
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")

    # plot Bayes-optimal operating points
    for op in operating_points:
        label = (
            rf"$P(H_0)={op['P_H0']:.2f}, P(H_1)={op['P_H1']:.2f}$"
            + rf" $x^* \approx {op['x_star']:.2f}$"
        )
        plt.scatter(op["FPR"], op["TPR"], marker="o", label=label)

    plt.xlabel("False positive rate  FPR = P(+ | H0)")
    plt.ylabel("True positive rate  TPR = P(+ | H1)")
    plt.title("ROC curve for antibody test")
    plt.xlim(-0.01, 1.01)
    plt.ylim(-0.01, 1.01)
    plt.grid(True, alpha=0.3)
    plt.legend()

    out_plot = output_dir / "task_3_c_roc_curve.png"
    plt.tight_layout()
    plt.savefig(out_plot, dpi=150)
    print(f"Task 3 (c): ROC curve plot saved to: {out_plot}")
    plt.close()

    json_obj = {
        "MU_H0": MU_H0,
        "SIGMA2_H0": SIGMA2_H0,
        "MU_H1": MU_H1,
        "SIGMA2_H1": SIGMA2_H1,
        "auc": auc,
        "operating_points": operating_points,
    }
    out_json = output_dir / "task_3_c_roc_summary.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(json_obj, f, indent=2)
    print(f"Task 3 (c): ROC summary saved to: {out_json}")


if __name__ == "__main__":
    output_dir = Path("output/task3")
    output_dir.mkdir(parents=True, exist_ok=True)

    task3_a(output_dir)
    task3_b(output_dir)
    task3_c(output_dir)
