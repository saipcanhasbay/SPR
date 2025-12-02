"""
Implements the bullet points from 3 UE-I.3, ex3_eng.pdf.
"""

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


if __name__ == "__main__":
    output_dir = Path("output/task3")
    output_dir.mkdir(parents=True, exist_ok=True)

    task3_a(output_dir)
