"""
Exact one-round channel and analytic fixed point (old PART 5).

The ancilla is reset and traced out every round, so one round is a FIXED,
n-independent CPTP linear map Phi on the system's density matrix, a
4^n_sys x 4^n_sys matrix -- small enough to build exactly and diagonalize
with dense numpy at n_sys=5.  Once Phi is built (ONCE), we get:
  - the exact <O>_inf, from Phi's eigenvector at eigenvalue 1;
  - the exact asymptotic per-round decay rate, from Phi's next eigenvalue;
  - the entire trajectory <O>_n for n=0..n_max, just by applying Phi to the
    state n_max times (cheap matrix-vector products) instead of rebuilding
    and re-simulating a circuit of growing depth for every n.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix
from qiskit_aer import AerSimulator

from ..circuits import initial_state, round_circuit
from ..ir import Channel


def round_superop(rnd, ops):
    """
    Exact superoperator of one round (system+ancilla), as the
    (2^n_total)^2 x (2^n_total)^2 matrix Aer builds via its 'superop' method.
    This reuses the circuit's own reset/noise instructions rather than
    re-deriving their Kraus operators by hand.
    """
    qc = round_circuit(rnd, ops)
    qc.save_superop()
    backend = AerSimulator(method="superop")
    result = backend.run(qc).result()
    return np.asarray(result.data(0)["superop"])


def _bypass_closed_form(rnd, ops):
    """
    Split off a trailing whole-system channel with a closed form (global_dep):
    simulating it through Aer is far too slow, so it is applied as a matrix
    after the ancilla has been traced out.
    """
    ops = list(ops)
    tail = []
    while (ops and isinstance(ops[-1], Channel)
           and tuple(ops[-1].qubits) == tuple(range(rnd.n_sys))
           and hasattr(ops[-1].kind, "closed_form_superop")):
        tail.insert(0, ops.pop())
    return ops, tail


def branch_channel_matrix(rnd, ops):
    """Phi for one mixture-free op sequence (one fixed collision partner)."""
    head, tail = _bypass_closed_form(rnd, ops)
    S = round_superop(rnd, head)
    D_SYS = 2 ** rnd.n_sys
    full = 2 * D_SYS

    # Columns of E are vec(|0><0|_ANC (x) |a><b|_sys) for every system basis
    # matrix |a><b|; evolving all of them through S in one matmul is far
    # cheaper than looping qiskit objects one basis element at a time.
    E = np.zeros((full * full, D_SYS * D_SYS), dtype=complex)
    for b in range(D_SYS):
        for a in range(D_SYS):
            E[b * full + a, b * D_SYS + a] = 1.0
    out = S @ E

    Phi = np.zeros((D_SYS * D_SYS, D_SYS * D_SYS), dtype=complex)
    for j in range(D_SYS * D_SYS):
        rho_full = out[:, j].reshape(full, full, order="F")
        rho_full = rho_full.reshape(2, D_SYS, 2, D_SYS)
        rho_S = np.einsum("aiaj->ij", rho_full)            # trace out ancilla
        Phi[:, j] = rho_S.reshape(-1, order="F")

    for ch in tail:
        Phi = ch.kind.closed_form_superop() @ Phi
    return Phi


def system_channel_matrix(model):
    """
    Phi of the model's round, with the noise model baked in.  For a random
    collision partner this is the average of the per-partner channels.
    """
    rnd = model.build_round()
    return sum(p * branch_channel_matrix(rnd, ops) for p, ops in rnd.branches())


def analytic_fixed_points(model, obs_dict, phi=None):
    """
    Finds the analytical fixed points by diagonalizing Phi and taking the
    eigenvalue-1 eigenvector.  Should work for smaller qubit spaces.

    Returns (fixed_points: dict[name -> float], decay_rate: float).
    """
    if phi is None:
        phi = system_channel_matrix(model)
    D_SYS = 2 ** model.n_sys
    eigvals, eigvecs = np.linalg.eig(phi)

    k_inf = np.argmin(np.abs(eigvals - 1))
    rho_inf = eigvecs[:, k_inf].reshape(D_SYS, D_SYS, order="F")
    rho_inf = rho_inf / np.trace(rho_inf)

    order = np.argsort(-np.abs(eigvals))
    decay_rate = np.abs(eigvals[order[1]])

    fixed = {k: np.trace(obs.to_matrix() @ rho_inf).real
             for k, obs in obs_dict.items()}
    return fixed, decay_rate


def initial_density_matrix(n_sys):
    """rho_0 simulated from initial_state(), vectorized in the same convention as Phi."""
    qc = QuantumCircuit(n_sys)
    initial_state(qc, n_sys)
    return DensityMatrix(qc).data.reshape(-1, order="F")


def analytic_trajectories(model, obs_dict, n_max, phi=None):
    """
    The exact trajectories <O>_n for n = 0..n_max, computed by repeatedly
    applying the one-round channel Phi to the system state -- Phi is built
    ONCE, and every extra collision is just a matrix-vector product.
    Physically identical to re-simulating an n-collision circuit for every n.
    """
    if phi is None:
        phi = system_channel_matrix(model)
    D_SYS = 2 ** model.n_sys
    obs_matrices = {k: obs.to_matrix() for k, obs in obs_dict.items()}

    traj = {k: np.empty(n_max + 1) for k in obs_dict}
    vec = initial_density_matrix(model.n_sys)
    for n in range(n_max + 1):
        rho_n = vec.reshape(D_SYS, D_SYS, order="F")
        for k, Omat in obs_matrices.items():
            traj[k][n] = np.trace(Omat @ rho_n).real
        vec = phi @ vec
    return traj


def branch_channels(model):
    """
    The per-branch channels that system_channel_matrix() averages: one Phi_b
    for every mixture-free op sequence of the round (for partner=RANDOM,
    branch b is the collision with system qubit b), with its probability.

    Returns (probs, phis).
    """
    rnd = model.build_round()
    probs, phis = zip(*[(p, branch_channel_matrix(rnd, ops)) for p, ops in rnd.branches()])
    return np.array(probs), list(phis)


def sampled_trajectories(model, obs_dict, n_max, rng=None, channels=None):
    """
    <O>_n for n = 0..n_max along ONE run: a branch (e.g. the random collision
    partner) is drawn independently every round, once, and the state is
    stepped through that branch's channel -- so <O>_{n+1} continues the same
    history as <O>_n.  Within a round everything else (the thermal ancilla,
    the noise) is still averaged.  The mean over many runs is
    analytic_trajectories().

    channels : (probs, phis) from branch_channels(model).  Building them is
               the expensive part, so pass them in when doing many runs.

    Returns (traj, branch_seq), branch_seq[n] = the branch used in round n+1.
    """
    rng = np.random.default_rng() if rng is None else rng
    probs, phis = branch_channels(model) if channels is None else channels
    branch_seq = rng.choice(len(phis), size=n_max, p=probs)
    D_SYS = 2 ** model.n_sys
    obs_matrices = {k: obs.to_matrix() for k, obs in obs_dict.items()}

    traj = {k: np.empty(n_max + 1) for k in obs_dict}
    vec = initial_density_matrix(model.n_sys)
    for n in range(n_max + 1):
        rho_n = vec.reshape(D_SYS, D_SYS, order="F")
        for k, Omat in obs_matrices.items():
            traj[k][n] = np.trace(Omat @ rho_n).real
        if n < n_max:
            vec = phis[branch_seq[n]] @ vec
    return traj, branch_seq
