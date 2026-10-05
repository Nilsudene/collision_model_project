"""
The notebook's runs (old PART 6 main() and the sweep cells), with the model
passed in explicitly.  Sweeps build a new model per point with
dataclasses.replace instead of overwriting globals.
"""

from dataclasses import replace

import numpy as np

from .analysis import n_eps, print_convergence_table
from .engines.schrodinger_aer import expectation_values, make_estimator
from .engines.schrodinger_dense import (analytic_fixed_points, analytic_trajectories,
                                        system_channel_matrix)


def main(model, observables, n_max=50, eps=1e-3, mode="exact", rng=None):
    """Sweep n, report convergence against the exact ideal fixed point."""
    ns = list(range(n_max + 1))

    phi_ideal = system_channel_matrix(model.noiseless())
    fixed_exact, _ = analytic_fixed_points(model, observables, phi=phi_ideal)

    if mode == "exact":
        # Exact dynamics are what Phi describes, so get the WHOLE sweep from it.
        phi = system_channel_matrix(model)
        traj = analytic_trajectories(model, observables, n_max, phi=phi)
        _, decay_rate = analytic_fixed_points(model, observables, phi=phi)
    else:
        # mode == "shots": genuine per-shot sampling, which Phi cannot stand
        # in for -- this keeps rebuilding a real circuit for every n.  The
        # decay rate is still exact: it's a property of the channel itself.
        estimator = make_estimator(mode)
        traj = {k: [] for k in observables}
        for n in ns:
            for k, v in expectation_values(model, n, observables, estimator, rng).items():
                traj[k].append(v)
        traj = {k: np.array(v) for k, v in traj.items()}
        _, decay_rate = analytic_fixed_points(model, observables)

    print(f"mode={mode}  noise={model.noise}  beta={model.bath.beta}\n"
          f"collision={model.collision}  free={model.free}  "
          f"ancilla_evolution={model.ancilla_evolution}")
    print(f"exact asymptotic per-round decay rate |lambda_2| = {decay_rate:.4f}\n")
    print_convergence_table(traj, fixed_exact, eps, n_max)
    print("\nRead it as: n_eps is how many collisions until <O> stops moving, "
          "and |ratio|\nis the per-collision decay factor that observable "
          "actually sees -- <O>_inf is the IDEAL (noiseless) target, and the "
          "decay rate above is exact, not an n=N_MAX proxy.")
    return ns, traj, fixed_exact


def beta_sweep(model, beta_vals, observables, n_max, eps=1e-3):
    """
    For each bath temperature build Phi once, then get the trajectory, the
    channel's own fixed point and |lambda_2| from it.  Convergence is measured
    (relatively) against the fixed point of the (noisy) channel at that beta,
    so d(n) -> 0.
    """
    traj_beta, fixed_beta = [], []
    decay_beta = np.empty(len(beta_vals))
    n_eps_beta = {k: np.empty(len(beta_vals), dtype=int) for k in observables}
    for i, beta in enumerate(beta_vals):
        m = replace(model, bath=replace(model.bath, beta=beta))
        phi = system_channel_matrix(m)
        fixed, decay_beta[i] = analytic_fixed_points(m, observables, phi=phi)
        traj = analytic_trajectories(m, observables, n_max, phi=phi)
        traj_beta.append(traj)
        fixed_beta.append(fixed)
        for k in observables:
            n_eps_beta[k][i] = n_eps(np.abs(traj[k] - fixed[k]) / np.abs(fixed[k]), eps)
        print(f"beta={beta:6.2f}  |lambda_2|={decay_beta[i]:.4f}  "
              + "  ".join(f"{k}: n_eps={n_eps_beta[k][i]}" for k in observables))
    return traj_beta, fixed_beta, decay_beta, n_eps_beta


def noise_offset_sweep(model, noise_kind, noise_vals, observables):
    """
    Relative offset of the noisy fixed point from the ideal one,
        offset = (<O>_inf(noisy) - <O>_inf(ideal)) / <O>_inf(ideal)
    for noise_kind ("local_dep", "global_dep", ...) at each strength.
    """
    from .noise import from_kind

    phi_ideal = system_channel_matrix(model.noiseless())
    fixed_ideal, _ = analytic_fixed_points(model, observables, phi=phi_ideal)

    offset = {k: np.empty(len(noise_vals)) for k in observables}
    for i, strength in enumerate(noise_vals):
        m = replace(model, noise=from_kind(noise_kind, strength))
        fixed_noisy, _ = analytic_fixed_points(m, observables)
        for k in observables:
            offset[k][i] = (fixed_noisy[k] - fixed_ideal[k]) / fixed_ideal[k]
    return offset
