"""
Implements the bullet points from 2 UE-I.2, ex2_eng.pdf.
"""

from pathlib import Path
from typing import Tuple

import math
import numpy as np
import matplotlib.pyplot as plt
import json


"""Constants"""

# Priors
P_W1 = 0.3
P_W2 = 0.7

# Class-conditional Normal parameters
MU1 = -7.0
SIGMA2_1 = 30.0
MU2 = 4.0
SIGMA2_2 = 13.0

# Plotting range for x
X_MIN = -25.0
X_MAX = 25.0

# NNumber of points on x-grid
N_GRID = 1000

# Test poiunts for classification in part b
TEST_POINTS = np.array([-15.0, -10.0, -5.0, 0.0, 5.0, 10.0])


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

        p(x) = \\sum_j p(x | w_j) P(w_j),

    where P(w_j) is the prior and p(x | w_j) is the class conditional PDFs.

    Assignment mentions that each class distributed according to Xi~N (mu_i,sigma_i^2) with:
        - (mu_1=-7, sigma_1^2 = 30),
        - (mu_2=4, sigma_2^2 = 13).

    Therefore each p(x | w_j) is just the Gaussian PDF with mu_i and sigma_i^2:

        p(x | w_j) = 1 / sqrt(2pi sigma_i^2) exp(-0.5 * (x - mu_i)^2 / sigma_i^2)).
    """
    p_x_given_w1 = normal_pdf(x, MU1, SIGMA2_1)
    p_x_given_w2 = normal_pdf(x, MU2, SIGMA2_2)
    return p_x_given_w1, p_x_given_w2


def marginal_pdf(x: np.ndarray) -> np.ndarray:
    """
    The marginal PDF p(x) is defined as (Eq.133):

        p(x) = \\sum_j p(x | w_j) P(w_j),

    where P(w_j) is the prior and p(x | w_j) is the class conditional PDFs. Here j=1, 2.
    """
    p_x_given_w1, p_x_given_w2 = class_conditional_pdfs(x)
    return P_W1 * p_x_given_w1 + P_W2 * p_x_given_w2


def posteriors(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Posteriors via Bayess rule state (Eq. 134):

        P(w_j | x) = p(x | w_j) P(w_j) / p(x),

    where p(x | w_j) is the class conditional PDFs, P(w_j) is the prior and p(x) is the marginal PDF (Eq. 133).
    """
    p_x_given_w1, p_x_given_w2 = class_conditional_pdfs(x)

    # numerator p(x | w_j) P(w_j) for j=1,2
    num1 = p_x_given_w1 * P_W1
    num2 = p_x_given_w2 * P_W2

    # denominator: p(x) = \\sum_j p(x | w_j) P(w_j), for j=1,2 (Eq. 133)
    denom = num1 + num2

    # safe divison
    eps = 1e-12
    denom_safe = np.maximum(denom, eps)

    # compute posteriors P(w_j | x) (Eq. 134)
    post_w1 = num1 / denom_safe
    post_w2 = num2 / denom_safe

    return post_w1, post_w2


def task2_a(output_dir: Path) -> None:
    """
    Solve task 2 A-II.2 (a):

    - Compute and plot the marginal pdf p(x) (Eq. 133)
    - Compute and plot the potseriors P(w_1 | x), P(w_1 | x) (Eq. 144)
    """
    # x-grid
    x = np.linspace(X_MIN, X_MAX, N_GRID)

    # Compute class conditional PDFs and marginal PDF
    p_x_given_w1, p_x_given_w2 = class_conditional_pdfs(x)
    p_x = marginal_pdf(x)

    # (1) class conditional PDFs and marginal PDF
    plt.figure(figsize=(8, 5))
    plt.plot(x, p_x_given_w1, label="p(x | $\\omega_1$)")
    plt.plot(x, p_x_given_w2, label="p(x | $\\omega_2$)")
    plt.plot(x, p_x, label="p(x) (marginal)", linewidth=2.0)
    plt.xlabel("x")
    plt.ylabel("Density")
    plt.title("Class-conditional PDFs p(x | $\\omega_i$) and marginal pdf p(x)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    out_path_pdfs = output_dir / "task_2_marginal_class_conditional_pdfs.png"
    plt.tight_layout()
    plt.savefig(out_path_pdfs, dpi=150)
    print(f"Saved class conditional PDFs and marginal PDF plot to: {out_path_pdfs}")
    plt.close()

    # (2) Posteriors
    post_w1, post_w2 = posteriors(x)

    plt.figure(figsize=(8, 5))
    plt.plot(x, post_w1, label="P($\\omega_1$ | x)")
    plt.plot(x, post_w2, label="P($\\omega_2$ | x)")
    plt.xlabel("x")
    plt.ylabel("Posterior Probability")
    plt.title("Posterior probabilities P($\\omega_i$ | x)")
    plt.ylim(-0.05, 1.05)
    plt.legend()
    plt.grid(True, alpha=0.3)

    out_path_post = output_dir / "task_2_a_posteriors.png"
    plt.tight_layout()
    plt.savefig(out_path_post, dpi=150)
    print(f"Saved posterior plot to: {out_path_post}")
    plt.close()


def bayes_classification(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
        Classify points x by the Bayes decision rule (Eq. 135):

        k = arg max_j P(w_j | X = x).

    1. Compute posteriors for each class, P(w_1 | x), P(w_2 | x).
    2. Assign class to w_1 if P(w_1 | x) >= P(w_2 | x).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]:
            - labels: Class labels 1 or 2 for w_1 and w_2.
            - post_w1: P(w_1 | x).
            - post_w2: P(w_2 | x).
    """
    post_w1, post_w2 = posteriors(x)
    labels = np.where(post_w1 >= post_w2, 1, 2)
    return labels, post_w1, post_w2


def task2_b(output_dir: Path):
    """
    Solve task 2 A-II.2 (b):

    Classify observations x = TEST_POINTS using Bayes decision rule (Eq. 105).
    """
    x = TEST_POINTS
    labels, post_w1, post_w2 = bayes_classification(x)

    results = []
    for xi, lbl, p1, p2 in zip(x, labels, post_w1, post_w2):
        cls_name = f"w{lbl}"
        results.append(
            {
                "x": float(xi),
                "class_index": int(lbl),
                "class_label": cls_name,
                "posterior_w1": float(p1),
                "posterior_w2": float(p2),
            }
        )

    out_path = output_dir / "task_2_b_classification.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(
        f"Bayes classification results for task 2 A-II.2 (b) are saved JSON results to: {out_path}."
    )


if __name__ == "__main__":
    # create output directories
    output_dir = Path("output/task2")
    output_dir.mkdir(parents=True, exist_ok=True)

    task2_a(output_dir)
    task2_b(output_dir)
