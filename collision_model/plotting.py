"""The notebook's figures."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# shared report style (the Julia scripts set the same values)
plt.style.use(Path(__file__).resolve().parent.parent / "report.mplstyle")


def plot(ns, traj, fixed_exact, eps=1e-3):
    """Distance to the ideal (noiseless) fixed point on a log axis -- a nonzero
    plateau is the noise-induced offset; straight decay is one relaxation mode."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ns_plot = ns[1:]                # drop n=0: "0 collisions" is a degenerate outlier
    for k, y in traj.items():
        y_plot = y[1:]
        line, = ax[0].plot(ns_plot, y_plot, marker=".", label=k)
        ax[0].axhline(fixed_exact[k], ls="--", lw=1, c=line.get_color())
        ax[1].semilogy(ns_plot, np.abs(y_plot - fixed_exact[k]) / np.abs(fixed_exact[k]) + 1e-16,
                       marker=".", label=k)
    ax[0].set(xlabel="collisions n", ylabel=r"$\langle O\rangle_n$")
    ax[1].set(xlabel="collisions n",
              ylabel=r"$|\langle O\rangle_n-\langle O\rangle_\infty|/|\langle O\rangle_\infty|$")
    ax[1].axhline(eps, ls=":", c="k")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    plt.show()


def _beta_label(beta):
    """beta in scientific notation, e.g. $\\beta=2.5\\times10^{-3}$."""
    mant, exp = f"{beta:.1e}".split("e")
    return rf"$\beta={mant}\times10^{{{int(exp)}}}$"


def plot_beta_sweep(model, beta_vals, observables, traj_beta, fixed_beta, decay_beta,
                    n_eps_beta, n_max, eps=1e-3):
    """One plot()-style figure per observable, one line per bath temperature."""
    ns_beta = np.arange(1, n_max + 1)     # drop n=0, as in plot()
    colors = plt.cm.viridis(np.linspace(0, 1, len(beta_vals)))

    for k in observables:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for beta, traj, fixed, c in zip(beta_vals, traj_beta, fixed_beta, colors):
            y = traj[k][1:]
            ax[0].plot(ns_beta, y, marker=".", c=c, label=_beta_label(beta))
            ax[0].axhline(fixed[k], ls="--", lw=1, c=c)
            ax[1].semilogy(ns_beta, np.abs(y - fixed[k]) / np.abs(fixed[k]) + 1e-16,
                           marker=".", c=c, label=_beta_label(beta))
        ax[0].set(xlabel="collisions n", ylabel=r"$\langle O\rangle_n$")
        ax[1].set(xlabel="collisions n",
                  ylabel=r"$|\langle O\rangle_n-\langle O\rangle_\infty|/|\langle O\rangle_\infty|$")
        ax[1].axhline(eps, ls=":", c="k")
        ax[0].legend(fontsize=8)
        fig.suptitle(f"{k}  (noise={model.noise}, collision={model.collision})")
        fig.tight_layout()
        plt.show()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for k in observables:
        ax[0].plot(beta_vals, n_eps_beta[k], marker=".", label=k)
    ax[0].axhline(n_max, ls=":", c="k", lw=1)
    ax[0].set(xlabel=r"$\beta$", ylabel=r"$n_\varepsilon$ (collisions to reach EPS)")
    ax[0].legend(fontsize=8)
    ax[1].plot(beta_vals, decay_beta, marker=".", c="k")
    ax[1].set(xlabel=r"$\beta$", ylabel=r"$|\lambda_2|$")
    fig.tight_layout()
    plt.show()


def plot_offset(noise_vals, offset, title, model):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for k, y in offset.items():
        ax.plot(noise_vals, y, marker=".", label=k)
    ax.axhline(0, ls=":", c="k", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set(xlabel="noise strength", ylabel=r"relative offset of $\langle O\rangle_\infty$",
           title=f"{title}  (random collision qubit = {model.collision.partner == 'random'})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    plt.show()
