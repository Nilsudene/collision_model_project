"""
Convergence metrics on trajectories (the bookkeeping that was inline in main()
and the sweep cells).
"""

import numpy as np


def n_eps(d, eps):
    """How many collisions until d stays within eps."""
    far = np.flatnonzero(d > eps)
    return (far[-1] + 1) if far.size else 0


def tail_ratio(d):
    """
    Per-collision decay factor: log-linear fit to the tail of d(n).  Measured
    against the IDEAL fixed point, d(n) settles onto a nonzero plateau with
    noise (the noise-induced offset), so this describes distance to the ideal
    target, not convergence of the noisy dynamics to ITS OWN fixed point.
    """
    idx = np.flatnonzero(d > 1e-6)[-8:]
    return (np.exp(np.polyfit(idx, np.log(d[idx]), 1)[0])
            if len(idx) >= 4 else np.nan)


def print_convergence_table(traj, fixed_exact, eps, n_max):
    print(f"{'observable':<16} {'<O>_0':>9} {'<O>_inf':>9} "
          f"{'n_eps':>6}  {'|ratio|':>8}")
    print("-" * 56)
    for k, y in traj.items():
        fixed = fixed_exact[k]             # ideal (noiseless) stationary-state value
        d = np.abs(y - fixed)
        n = n_eps(d, eps)
        flag = "  <- not converged by N_MAX" if n >= n_max else ""
        print(f"{k:<16} {y[0]:+9.4f} {fixed:+9.4f} "
              f"{n:6d}  {tail_ratio(d):8.4f}{flag}")
