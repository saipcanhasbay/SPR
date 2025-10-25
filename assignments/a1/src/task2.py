from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def main():
    """
    For each degree d in [0, 1, 3, 9]:
        - generate R = 10 datasets with N = 10 equispaces x in [0, 1] and additive Gaussian noise N(mu=0, var=0.3^2).
        - fit a degree-d polynomial with `numpy.polyfit`
        - plot 10 fitted curves (thin lines) and mean curve (thick line) and the ground truth (dotted line).
        - report bias^2= E_x[(y_hat(x) - f(x)^2)] and var = E_x[Var(y_hat(x))] by averaging over the grid
    """
    # create output directories
    output_dir = Path("output/task2")
    output_dir.mkdir(parents=True, exist_ok=True)

    # configuration
    R, N = 10, 10
    noise_std = 0.3
    degrees = [0, 1, 3, 8]
    rng = np.random.default_rng(123)

    def f(x):
        return np.sin(2 * np.pi * x)

    x_eval = np.linspace(0, 1, 200)
    y_true = f(x_eval)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
    axes = axes.ravel()

    for ax, d in zip(axes, degrees):
        preds = []

        for _ in range(R):
            # create the equidistance grid
            x = np.linspace(0, 1, N)

            # add gaussian noise
            y = f(x) + rng.normal(0, noise_std, size=N)

            # fit the curve for d
            c = np.polyfit(x, y, deg=d)

            # evaluate prediction
            y_hat = np.polyval(c, x_eval)
            preds.append(y_hat)

            # plot prediction
            ax.plot(x_eval, y_hat, linewidth=0.5, alpha=0.8, color="blue")

        # compute mean and variance of the predictions
        preds = np.stack(preds)
        mean_pred = preds.mean(axis=0)
        var_pred = preds.var(axis=0, ddof=1)

        # evaluate bias squared and mean of predicted variance
        bias2 = np.mean((mean_pred - y_true) ** 2)
        var = np.mean(var_pred)

        # plot the true and mean curve
        ax.plot(x_eval, y_true, ":", label="Ground Truth", color="green")
        ax.plot(x_eval, mean_pred, linewidth=2.0, label="Mean", color="red")

        # set titles
        ax.set_title(f"Degree: {d}, Variance: {var:.3f}, $bias^2$: {bias2:.3f}")
        ax.set_ylim([-1.5, 1.5])
        ax.set_xlim([0, 1])

    axes[0].legend(loc="best", fontsize=9)
    fig.suptitle("Polynomial fit to a sine - bias/variance illustration", y=0.98)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    plt.savefig(output_dir / "ue_i2_bias_variance_poly_sine.png", dpi=150)
    print(f"Results are in: `{output_dir.absolute()}`.")
    plt.show()


if __name__ == "__main__":
    main()
