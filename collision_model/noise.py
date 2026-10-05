"""
Noise on the system: channel kinds (what acts) and noise models (where it
acts each round).

Appended as explicit channels inside the round (not via a NoiseModel), so
you can see exactly where it acts, and the exact and shot-based backends see
the identical model.  Strengths are matched so all kinds give weight-1 Z
fidelity 1 - s.
"""

from dataclasses import dataclass

import numpy as np
from qiskit_aer.noise import amplitude_damping_error, depolarizing_error

from .ir import Channel


# --- channel kinds ----------------------------------------------------------

@dataclass(frozen=True)
class Depolarizing:
    """rho -> (1 - p) rho + p Tr(rho) I / D on num_qubits qubits."""
    p: float
    num_qubits: int = 1

    def qiskit_error(self):
        return depolarizing_error(self.p, self.num_qubits)

    def closed_form_superop(self):
        """
        The same channel built directly as a matrix instead of simulated:

            Lambda(rho) = (1 - p) * rho  +  p * Tr(rho) * I / D

        An N-qubit depolarizing channel has 4**N Pauli terms in Aer -- at N=5
        not even one round finished in 60 s.  This is quicker.
        """
        D = 2 ** self.num_qubits
        dim = D * D
        M = (1 - self.p) * np.eye(dim, dtype=complex)
        vec_identity = np.zeros(dim, dtype=complex)
        for k in range(D):
            vec_identity[k * D + k] = 1.0        # vec(I_D)
        for a in range(D):
            diag_col = a * D + a                 # column for input |a><a|
            M[:, diag_col] += (self.p / D) * vec_identity
        return M


@dataclass(frozen=True)
class AmplitudeDamping:
    """Not Pauli-diagonal, so it also MOVES the fixed point."""
    gamma: float

    def qiskit_error(self):
        return amplitude_damping_error(self.gamma)


# --- noise models -----------------------------------------------------------

@dataclass(frozen=True)
class NoNoise:
    def ops(self, n_sys):
        return ()


@dataclass(frozen=True)
class LocalNoise:
    """
    The same single-qubit channel independently on every system qubit.
    local_dep : a weight-k Pauli decays like (1-s)^k -> weight DOES matter.
    """
    channel: object

    def ops(self, n_sys):
        return tuple(Channel(self.channel, (q,)) for q in range(n_sys))


@dataclass(frozen=True)
class GlobalDepolarizing:
    """
    One n_sys-qubit depolarizing channel.  Scales EVERY non-identity Pauli by
    the same factor -> observable weight does NOT matter.  This is the null
    model for the support study.
    """
    p: float

    def ops(self, n_sys):
        return (Channel(Depolarizing(self.p, n_sys), tuple(range(n_sys))),)


def from_kind(kind, strength):
    """kind: "none" | "global_dep" | "local_dep" | "local_damp" (the old NOISE_KIND)."""
    if kind == "none" or strength == 0:
        return NoNoise()
    if kind == "global_dep":
        return GlobalDepolarizing(strength)
    if kind == "local_dep":
        return LocalNoise(Depolarizing(strength))
    if kind == "local_damp":
        return LocalNoise(AmplitudeDamping(strength))
    raise ValueError(kind)
