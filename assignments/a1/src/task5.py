from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def pareto_pdf(x, alpha, x_min=1.0):
    """
    PDF of the Pareto distribution given in the assignment definition.
    """
    x = np.asarray(x, dtype=float)

    result = np.zeros_like(x)
    mask = x >= x_min

    result[mask] = alpha * (x_min**alpha) / (x[mask] ** (alpha + 1))

    return result


def cumulative_trapezoid(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)

    if y.size != x.size:
        raise ValueError("x and y must have the same length.")

    if y.size < 2:
        return np.zeros_like(y)

    dx = np.diff(x)
    avg = 0.5 * (y[:-1] + y[1:])

    result = np.empty_like(y)
    result[0] = 0.0
    result[1:] = np.cumsum(dx * avg)

    return result


def running_expectation_numeric(x, alpha, x_min=1.0):
    """
    Numerically integrate the provided integral using trapezoid rule
    """
    x = np.asarray(x, dtype=float)

    if np.any(x < x_min):
        raise ValueError(f"x must be >= x_min={x_min}")

    pdf = pareto_pdf(x, alpha, x_min)
    return cumulative_trapezoid(x * pdf, x)


def lorenz_pareto_grid(
    alpha,
    x_min=1.0,
    n_grid=20000,
    mass_tol=1e-9,
    max_expansions=8,
    use_analytic_first_moment=False,
):
    """
    Lorenz curve L(q) for Pareto distribution given in the assignment definition.

    1. Build an x-grid expanding x_max until total PDF mass is approximately 1.
    2. Compute F(x) numerically via trapezoid rule.
    3. Compute R(x) numerically via trapezoid rule.
    4  Compute E = \\int_{x_min}^{x_max} x p(x) dx; we take x_max large enogh, in that case E approx R(x_max)
    5. Compute L(q)=R(x)/E.

    Returns: X, F (in [0,1]), L (in [0,1]).
    """
    if alpha <= 1.0:
        raise ValueError("Lorenz curve undefined for alpha <= 1.")

    # expand x_max until the captured CDF mass is approximately 1
    exp_power = 3
    for _ in range(max_expansions):
        x_max = x_min * (10**exp_power)

        # X in logspace
        X = x_min * np.logspace(0.0, np.log10(x_max / x_min), n_grid)

        pdf = pareto_pdf(X, alpha, x_min)
        F = cumulative_trapezoid(pdf, X)
        total_mass = F[-1]

        if total_mass >= 1.0 - mass_tol:
            break

        # increase domain and try again
        exp_power += 1

    # normalize F to [0, 1]
    F /= F[-1]

    # eval running expectation and mean
    R = running_expectation_numeric(X, alpha, x_min)

    if use_analytic_first_moment:
        E = pareto_mean(alpha, x_min)
    else:
        # if we take x = x_max large enough then E approx R(x_max)
        E = R[-1]

    L = R / E

    # exact endpoints
    F[0], F[-1] = 0.0, 1.0
    L[0], L[-1] = 0.0, 1.0

    return X, F, L


def lorenz_pareto_at_q(q, alpha, x_min=1.0, use_analytic_first_moment=False):
    """
    Return L(q) by interpolating over (F, L) computed on a grid. See als `lorenz_pareto_grid()`.
    """
    q = np.asarray(q, dtype=float)
    if np.any((q < 0) | (q > 1)):
        raise ValueError("q must be in [0,1].")

    _, F, L = lorenz_pareto_grid(
        alpha, x_min=x_min, use_analytic_first_moment=use_analytic_first_moment
    )
    Lq = np.interp(q, F, L)

    return Lq


def pareto_mean(alpha, xmin=1.0):
    """
    E[X] = alpha * xmin / (alpha - 1) for alpha > 1, else infinity. See also
    https://en.wikipedia.org/wiki/Pareto_distribution#Moments_and_characteristic_function
    for the first moment of the Pareto distribution.
    """
    if alpha <= 1.0:
        return np.inf
    return alpha * xmin / (alpha - 1.0)


def plot_lorenz_curves(output_dir: Path, alphas=(1.16, 2.2, 4.0, 10.0)):
    plt.figure(figsize=(6.2, 4.8))

    # line of equality (F on x-axis)
    plt.plot([0, 1], [0, 1], "--", linewidth=1.0, label="Line of equality")

    for a in alphas:
        if a <= 1:
            # mean infinite; Lorenz undefined
            continue

        _, F, L = lorenz_pareto_grid(a)
        plt.plot(F, L, label=rf"$\alpha={a}$")

    # highlight Pareto 80/20 for alpha=1.16
    a_star = 1.16
    if a_star in alphas:
        q_star = 0.8
        L_star = lorenz_pareto_at_q(q_star, a_star)
        L_star_analytic = lorenz_pareto_at_q(
            q_star, a_star, use_analytic_first_moment=True
        )
        plt.scatter(
            [q_star],
            [L_star],
            s=45,
            zorder=5,
            label="(0.8, $\\approx$0.2) for $\\alpha=1.16$ (numeric)",
            alpha=0.5
        )
        plt.scatter(
            [q_star],
            [L_star_analytic],
            s=45,
            zorder=5,
            label="(0.8, 0.2) for $\\alpha=1.16$ (analytic)",
            alpha=0.5,
        )
        plt.axvline(q_star, color="k", linewidth=0.8, alpha=0.5)
        plt.axhline(L_star, color="k", linewidth=0.8, alpha=0.5)

    plt.xlabel("q")
    plt.ylabel("L(q)")
    plt.title("Lorenz curves for Pareto ($x_{min}$=1)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "ue_5_lorenz_curves.png", dpi=150)
    print(f"Results are in: `{output_dir.absolute()}`.")
    plt.show()


if __name__ == "__main__":
    # create output directories
    output_dir = Path("output/task5")
    output_dir.mkdir(parents=True, exist_ok=True)

    # use alpha defined in lecture slides - page 106
    alphas = (1.16, 2.2, 4.0, 10.0)
    plot_lorenz_curves(output_dir, alphas=alphas)
