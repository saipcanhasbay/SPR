"""
Implements the bullet points from 1 UE-I.1, ex1_eng.pdf.
"""

import json
from typing import Sequence, Tuple
from pathlib import Path
import logging
import math
import numpy as np
import matplotlib.pyplot as plt


# Constants
MU = 4.0
SIGMA2 = 3.0
SIGMA = math.sqrt(3.0)
SAMPLE_SIZES = [5, 30, 100, 500]
N_EMP = 1000  # number of MC replications
RANDOM_SEED = 0

"""
Size of the seed sample for the non-parametricc bootstrap. See lecture slides
page ~166.
"""
N_SEED = 500


# Helpers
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


def chisq_pdf(x, k):
    """
    Chi-suqare PDF with k degrees of freedom at x:

       f(x; k) = x^{k/2 - 1} * exp(-x/2) / (2^{k/2} Gamma(k/2)) for x > 0

    See also: https://en.wikipedia.org/wiki/Chi-squared_distribution#Probability_density_function.
    """
    x = np.asarray(x)
    pdf = np.zeros_like(x, dtype=float)

    positive = x > 0
    if not np.any(positive):
        return pdf

    # get valid x
    x_pos = x[positive]

    # compute log PDF since it is more stable
    # log coefficient: - (k/2) * log(2) - log(Gamma(k/2)) +
    # rest: (0.5 * k - 1.0) * log(x_pos) - 0.5 * x_pos
    log_coeff = -0.5 * k * math.log(2.0) - math.lgamma(0.5 * k)
    log_pdf = log_coeff + (0.5 * k - 1.0) * np.log(x_pos) - 0.5 * x_pos

    # exp log pdf
    pdf[positive] = np.exp(log_pdf)

    return pdf


def sample_variance_pdf(t, n, sigma2):
    """
    PDF of the unbiased sample variance s^2 for a normal population with variance sigma2.

    From Eq. 107 in lecture notes, we have for X_i ~ N(mu, sigma^2) and known mu:

        (1 / sigma^2) * \\sum_{i=1}^N (X_i - mu)^2 ~ Chi^2(N).

    and from Eq. 108, we have

        s^2 = 1/N \\sum (X_i - mu)^2 ~ sigma^2/N Chi^2(N).

    For N-1 this becomes:

        s^2 = 1/(N-1) \\sum (X_i - mu)^2 ~ sigma^2/(N-1) Chi^2(N-1).

    Multiplying both sides by (N-1)/sigma^2 we get

        (N-1)s^2/sigma^2 ~ Chi^2(N-1).
    """
    k = n - 1  # degrees of freedom for unbiased variance
    t = np.asarray(t)
    pdf = np.zeros_like(t, dtype=float)

    positive = t > 0
    if not np.any(positive):
        return pdf

    """
    Transform to chi-squared variable.
    Recall (n-1)s^2/sigma^2 ~ Y, where Y = Chi^2(k) and k = n - 1. See docstring
    above. Then for t > 0, we have y = (n-1)t/sigma^2.
    """
    t_pos = t[positive]
    y = (n - 1) * t_pos / sigma2

    # evaluate chi-square PDF
    pdf_y = chisq_pdf(y, k)

    """
    Tranform density (Eq.46/47), change of variables.
     
    If Y has density f_Y(y), and T = g(Y) is a one to one transform with
    y = g^{-1}(t). Then, 
        f_T(t) = f_Y(g^{-1}(t)) |dy/dt|.
    
    We have
        s^2 = (sigma^2 / (n - 1)) * Y, where Y = Chi^2(k) and k = n - 1, and
        y = (n-1)t/sigma^2.
    See  docstring above. Then
        t = y sigma^2 / (n-1).
    Then 
        dy/dt = (n-1)/sigma^2.

    Therefore:
        f_{s^2}(t) = f_Y((n-1)/sigma^2 t) (n-1)/sigma^2
    """
    dydt = (n - 1) / sigma2
    pdf[positive] = pdf_y * dydt

    return pdf


def simulate_estimates(n, n_emp, mu, sigma):
    """
    Generate iid n_emp samples of size n from N(mu, sigma^2). So for each n we get a matrix of shape (1000, n). Then
    compute sample mean (Eq. 94), variance (Eq. 106), and median (mentioned as robust estimator in lecture notes) for
    each sample.
    """
    samples = np.random.normal(loc=mu, scale=sigma, size=(n_emp, n))

    # for each 1000 sample compute sample mean, (unbiased) variance and median
    means = samples.mean(axis=1)  # shape: (n_emp, )

    # ddof=Delta Degrees of Freedom: the divisor used in the calculation is
    # N - ddof, where N represents the number of elements. By default ddof is
    # zero
    variances = samples.var(axis=1, ddof=1)  # shape: (n_emp, )

    medians = np.median(samples, axis=1)  # shape: (n_emp, )

    return means, variances, medians


def task1_a(output_dir: Path):
    np.random.seed(RANDOM_SEED)

    n_rows = len(SAMPLE_SIZES)
    n_cols = 3  # mean, variance, median

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 10), sharex=False)
    fig.suptitle(
        "Sampling Distributions of Mean, Variance, and Median (X ~ N(4, 3))",
        fontsize=14,
    )

    for row_idx, n in enumerate(SAMPLE_SIZES):
        means, variances, medians = simulate_estimates(n, N_EMP, MU, SIGMA)

        # theoretical PDF for sample mean (Eq. 98): N(mu, sigma^2/n)
        var_mean = SIGMA2 / n
        x_min, x_max = means.min(), means.max()
        x_pad = 0.1 * (x_max - x_min)
        n_grid = 400
        x = np.linspace(x_min - x_pad, x_max + x_pad, n_grid)
        sampling_distr = normal_pdf(x, MU, var_mean)

        # theoretical PDF for sample variance for known mu (Eq. 107)
        t_min, t_max = variances.min(), variances.max()
        t_pad = 0.1 * (t_max - t_min)
        t = np.linspace(max(1e-6, t_min - t_pad), t_max + t_pad, n_grid)
        sampling_variance = sample_variance_pdf(t, n, SIGMA2)

        # approximate Normal sampling distribution for median, we use:
        # Var(median) \\aprox pi/2 * sigma^2
        """
        Approximate Normal sampling distribution for median.

        For a density f(x) and median m, the sample median from a sample of size
        n is asymptotically normal with

            Var(sample median) \\aprox 1/4*n*f(m)^2. (1)
        
        If X ~ N(mu, sigma^2) then median m = mu, and the density at m is

            f(m) = f(mu) = 1/ sqrt(2*pi)*sigma.
        
        Plugging this to (1):

            Var(sample median) \\aprox 1/4n * (sqrt(2*pi)*sigma)^2 
                               = pi/2 * sigma^2/n.

        See also https://en.wikipedia.org/wiki/Median?#Sampling_distribution.
        """
        var_median_approx = (math.pi / 2.0) * SIGMA2 / n
        m_min, m_max = medians.min(), medians.max()
        m_pad = 0.1 * (m_max - m_min)
        m = np.linspace(m_min - m_pad, m_max + m_pad, n_grid)
        samplign_median = normal_pdf(m, MU, var_median_approx)

        # Column 1: Sample mean
        ax_mean = axes[row_idx, 0]
        ax_mean.hist(means, bins=30, density=True, alpha=0.6, edgecolor="white")
        ax_mean.set_xlabel("Sample mean")
        ax_mean.set_ylabel("Density" if row_idx == 0 else "")
        ax_mean.set_title(f"Mean, n = {n}")
        ax_mean.plot(x, sampling_distr, lw=2)

        # Column 2: Sample variance
        ax_var = axes[row_idx, 1]
        ax_var.hist(variances, bins=30, density=True, alpha=0.6, edgecolor="white")
        ax_var.set_xlabel("Sample variance")
        ax_var.set_ylabel("Density" if row_idx == 0 else "")
        ax_var.set_title(f"Variance, n = {n}")
        ax_var.plot(t, sampling_variance, lw=2)

        # Column 3: Sample median
        ax_med = axes[row_idx, 2]
        ax_med.hist(medians, bins=30, density=True, alpha=0.6, edgecolor="white")
        ax_med.set_xlabel("Sample median")
        ax_med.set_ylabel("Density" if row_idx == 0 else "")
        ax_med.set_title(f"Median, n = {n}")
        ax_med.plot(m, samplign_median, lw=2)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])

    plt.savefig(output_dir / "task_1_a.png", dpi=150)
    print(f"Task 1 (a): Results are in: `{output_dir.absolute()}`.")
    plt.show()


def theoretical_mean_std_for_estimators(n: int):
    """
    Part of Task 1.b.

    Return theoretical (mean, std) for the sampling distributions of:
        - sample mean,
        - unbiased sample varianc
        - smplae median (approximate)

    for a normal population N (MU, SIGMA2).
    """

    # sample mean X_i ~ N(mu, sigma^2/n) (Eq. 98)
    mean_mean = MU
    std_mean = SIGMA / math.sqrt(n)

    """
    Unbiased sample variance (Eq. 109, 110):

        E[s^2] = sigma^2 and Var(s^2) = 2 * sigma^4 / (n-1)
    """
    mean_var = SIGMA2
    std_var = math.sqrt(2.0 * (SIGMA2**2) / (n - 1))

    """
    Sample mediand:

    We reuse task 1.a (see also `task1_a()`):

    If X ~ N(mu, sigma^2) then median m = mu ...

    Var(sample median) \\aprox 1/4n * (sqrt(2*pi)*sigma)^2 
                           = pi/2 * sigma^2/n.
    """
    mean_med = MU
    std_med = math.sqrt((math.pi / 2.0) * SIGMA2 / n)

    return (mean_mean, std_mean), (mean_var, std_var), (mean_med, std_med)


def summarize_empirical(estimates: np.ndarray):
    """
    Compute empirical mean and std of an estimator for MC replications.

    Returns essentially E[estimor] and sd(estimator), the mean and std of its
    sampling distr.
    """
    emp_mean = float(np.mean(estimates))
    emp_std = float(np.std(estimates, ddof=1))
    return emp_mean, emp_std


def task1_b(output_dir: Path):
    """
    For each estimator (mean, variance, median) and each sample size n in
    SAMPLE_SIZES, estimate the mean and standard deviation of its sampling
    distribution from the 1000 Monte Carlo replications. Then and compare those
    empirical values with the theoretical ones derived from Eq. 98 for the mean,
    Eqs. 107,108,109, 110 (chi-square) for the variance, the asymptotic median
    variance formula (1) used in task1_a.

    We output the results into "task_1_b_summary.json" in the output directory.
    """
    np.random.seed(RANDOM_SEED)

    results = []

    for n in SAMPLE_SIZES:
        # simulate 1000 samples for this n
        means, variances, medians = simulate_estimates(n, N_EMP, MU, SIGMA)

        # empirical summaries (MC estimates)
        emp_mean_mean, emp_std_mean = summarize_empirical(means)
        emp_mean_var, emp_std_var = summarize_empirical(variances)
        emp_mean_med, emp_std_med = summarize_empirical(medians)

        # theoretical values from the lecture-note formulas
        (
            (theo_mean_mean, theo_std_mean),
            (theo_mean_var, theo_std_var),
            (theo_mean_med, theo_std_med),
        ) = theoretical_mean_std_for_estimators(n)

        # append sample mean
        results.append(
            {
                "estimator": "mean",
                "n": n,
                "emp_mean": emp_mean_mean,
                "theo_mean": theo_mean_mean,
                "emp_std": emp_std_mean,
                "theo_std": theo_std_mean,
            }
        )

        # append sample variance
        results.append(
            {
                "estimator": "variance",
                "n": n,
                "emp_mean": emp_mean_var,
                "theo_mean": theo_mean_var,
                "emp_std": emp_std_var,
                "theo_std": theo_std_var,
            }
        )

        #  append sample median
        results.append(
            {
                "estimator": "median",
                "n": n,
                "emp_mean": emp_mean_med,
                "theo_mean": theo_mean_med,
                "emp_std": emp_std_med,
                "theo_std": theo_std_med,
            }
        )

    json_obj = {
        "mu": MU,
        "sigma2": SIGMA2,
        "n_emp": N_EMP,
        "sample_sizes": list(SAMPLE_SIZES),
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "task_1_b_summary.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(json_obj, f, indent=2)

    print(
        f"Task 1 (b): empirical vs theoretical mean / std of sampling distributions. JSON summary saved to: {out_file.absolute()}"
    )


def task1_c(output_dir: Path):
    np.random.seed(RANDOM_SEED)

    # 0.975-quantile of standard normal (for 95% two-sided CI); Eq. 115-119
    # see also https://en.wikipedia.org/wiki/97.5th_percentile_point
    z_0_975 = 1.959963984540054
    # for `scipy.stats.norm.ppf(0.975)` scipy package installation necessary

    # approx 0.975 quantiles of Student-t for df = n-1
    # see also student-t table: https://www.sjsu.edu/faculty/gerstman/StatPrimer/t-table.pdf
    t_0_975 = {
        5: 2.776,  # df = 4
        30: 2.045,  # df = 29
        100: 1.984,  # df = 99
        500: 1.965,  # df = 499
    }

    results = []

    for n in SAMPLE_SIZES:
        # simulate sample means and unbiased variances
        means, variances, _ = simulate_estimates(n, N_EMP, MU, SIGMA)

        # CI w/ known sigma^2, Eq.98 / Eq.118
        se_true = SIGMA / math.sqrt(n)
        lower_true = means - z_0_975 * se_true
        upper_true = means + z_0_975 * se_true

        covered_true = np.logical_and(lower_true <= MU, MU <= upper_true)
        coverage_true = float(np.mean(covered_true))

        # CI w/ sample variance (Student-t quantile p. 165)
        se_hat = np.sqrt(variances / n)
        lower_hat = means - t_0_975[n] * se_hat
        upper_hat = means + t_0_975[n] * se_hat

        covered_hat = np.logical_and(lower_hat <= MU, MU <= upper_hat)
        coverage_hat = float(np.mean(covered_hat))

        results.append(
            {
                "n": n,
                "coverage_true_sigma": coverage_true,
                "coverage_sample_variance": coverage_hat,
                "z_0_975": z_0_975,
                "t_0_975": t_0_975[n],
                "n_emp": N_EMP,
                "comment": f"n = {n}: coverage (known sigma) = {coverage_true:.3f}, coverage (sample variance, t) = {coverage_hat:.3f}",
            }
        )

    json_obj = {
        "mu": MU,
        "sigma2": SIGMA2,
        "n_emp": N_EMP,
        "sample_sizes": list(SAMPLE_SIZES),
        "z_0_975": z_0_975,
        "t_0_975_by_n": {str(n): t_0_975[n] for n in SAMPLE_SIZES},
        "results": results,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    out_file = output_dir / "task_1_c_coverage.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(json_obj, f, indent=2)

    print(f"Task 1 (c): CI coverage summary saved to: {out_file.absolute()}")


def bootstrap_estimates(n: int, n_emp: int, seed_sample: np.ndarray):
    """
    Non parametric bootstrap for mean, variance and median.

    Given a seed sample D = [x_1, ..., x_N_SEED], which is traeted as finite proxy for the unknown poppulation, we draw
    n_emp bootstrap samples D*_b of size n with replacement from D and compute:
        - sample mean (Eq. 94),
        - unbiased sample variance (Eq. 106),
        - sample median ("robust estimator").

    The emprical distribution of these bootstrap replicas approximates the unknown sampling distribution of each
    estimator. We use them to estimate their standard errors (standard deviations).

    See also lecture notes about Bootstrap (p. ~106).

    Returns:
        _type_: _description_
    """
    seed_sample = np.asarray(seed_sample)
    n_seed = seed_sample.shape[0]

    # indices, where each row is one bootstrap sample
    indices = np.random.choice(n_seed, size=(n_emp, n), replace=True)

    # take samples (n_emp, n)
    samples = seed_sample[indices]

    # compute means, variances and medians
    means = samples.mean(axis=1)
    variances = samples.var(axis=1, ddof=1)  # ddof for unbiased (n-1)
    medians = np.median(samples, axis=1)

    return means, variances, medians


def task1_d(output_dir: Path):
    """
    Task 1.d. non parametric bootstrap.

    We repeat task 1.b. but instead of drawing 1000 samples directly from the known population N(MU, SIGMA2), we
    approximate the sampling distributiojns by a non-parametric bootstrap:

        1. Draw a single seed sample D = [x_1, ..., x_{N_SEED}] of the N_SEED from N(MU, SIGMA2) and treat it as a
        finite proxy for the population.
        2. For each sample size n in SAMPLE_SIZES and each estimator (mean, unbiased variance, median), we draw N_EMP
        bootstrap samples of size n with replacement from D.
        3. For each estimator and n, we compute the empirical mean and standard deviation (error) of the N_EMP bootstrap
        replicas.
        4. Compare bootstrap-based estimates with
            - theoretical sampling distribution Eq. 98 for the mean, Eqs. 107-110 for the variance, and the asymptotic
            Normal approximation for the median)
            - and MC results from task 1.b.
    """
    np.random.seed(RANDOM_SEED)

    # 1. Seed sample from the true popoulation (used only as proxy). Normally
    # this would be the actualy observed data.
    seed_sample = np.random.normal(loc=MU, scale=SIGMA, size=N_SEED)

    # load MC results from task 1.b
    mc_results_by_key = {}
    mc_file = output_dir / "task_1_b_summary.json"
    if mc_file.exists():
        with mc_file.open("r", encoding="utf-8") as f:
            mc_json = json.load(f)
        for r in mc_json.get("results", []):
            key = (r["estimator"], r["n"])
            mc_results_by_key[key] = r

    # Helper to fetch MC results from part 1.b.
    def get_mc(estimator_name: str):
        key = (estimator_name, n)
        mc = mc_results_by_key.get(key)
        if mc is None:
            return None, None
        return mc.get("emp_mean"), mc.get("emp_std")

    results = []
    for n in SAMPLE_SIZES:
        # bootstrap estimate for n
        boot_means, boot_vars, boot_meds = bootstrap_estimates(
            n=n, n_emp=N_EMP, seed_sample=seed_sample
        )

        # empirical summaries for bootstrap
        b_emp_mean_mean, b_emp_std_mean = summarize_empirical(boot_means)
        b_emp_mean_var, b_emp_std_var = summarize_empirical(boot_vars)
        b_emp_mean_med, b_emp_std_med = summarize_empirical(boot_meds)

        # theoretical values as in task 1.b.
        (
            (theo_mean_mean, theo_std_mean),
            (theo_mean_var, theo_std_var),
            (theo_mean_med, theo_std_med),
        ) = theoretical_mean_std_for_estimators(n)

        # if available, get results from task 1.b.
        mc_mean_mean, mc_std_mean = get_mc("mean")
        mc_mean_var, mc_std_var = get_mc("variance")
        mc_mean_med, mc_std_med = get_mc("median")

        # append results
        # sample mean
        results.append(
            {
                "estimator": "mean",
                "n": n,
                "bootstrap_emp_mean": b_emp_mean_mean,
                "bootstrap_emp_std": b_emp_std_mean,
                "theo_mean": theo_mean_mean,
                "theo_std": theo_std_mean,
                "mc_emp_mean": mc_mean_mean,
                "mc_emp_std": mc_std_mean,
            }
        )

        # sample variance
        results.append(
            {
                "estimator": "variance",
                "n": n,
                "bootstrap_emp_mean": b_emp_mean_var,
                "bootstrap_emp_std": b_emp_std_var,
                "theo_mean": theo_mean_var,
                "theo_std": theo_std_var,
                "mc_emp_mean": mc_mean_var,
                "mc_emp_std": mc_std_var,
            }
        )

        # sample median
        results.append(
            {
                "estimator": "median",
                "n": n,
                "bootstrap_emp_mean": b_emp_mean_med,
                "bootstrap_emp_std": b_emp_std_med,
                "theo_mean": theo_mean_med,
                "theo_std": theo_std_med,
                "mc_emp_mean": mc_mean_med,
                "mc_emp_std": mc_std_med,
            }
        )

    # JSON summary
    json_obj = {
        "mu": MU,
        "sigma2": SIGMA2,
        "n_emp": N_EMP,
        "n_seed": N_SEED,
        "sample_sizes": list(SAMPLE_SIZES),
        "results": results,
    }

    out_file = output_dir / "task_1_d_bootstrap_summary.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(json_obj, f, indent=2)

    print(
        f"Task 1 (d): bootstrap-based empirical mean / std written to: {out_file.absolute()}"
    )


if __name__ == "__main__":
    # create output directories
    output_dir = Path("output/task1")
    output_dir.mkdir(parents=True, exist_ok=True)

    task1_a(output_dir)
    task1_b(output_dir)
    task1_c(output_dir)
    task1_d(output_dir)
