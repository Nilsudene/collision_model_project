"""
The model parameters, as frozen dataclasses instead of notebook globals.

One "collision" = fresh environment qubit  ->  (optionally) ancilla evolution
                  ->  system-environment unitary  ->  free system evolution
                  ->  (optionally) noise on the system.

Each step is either a built-in gate model (ExchangeCollision, IsingChain) or a
unitary you supply (UnitaryCollision, UnitaryEvolution, AncillaUnitary).
Unitaries are given in Qiskit qubit ordering -- qubit 0 is the RIGHTMOST
tensor factor, as in SparsePauliOp labels -- and may be anything
qiskit.quantum_info.Operator accepts: a numpy array, an Operator, a gate or a
QuantumCircuit.

A sweep builds a new model per point instead of overwriting a global, e.g.
    replace(model, bath=replace(model.bath, beta=4.0))
"""

from dataclasses import dataclass, field, replace

import numpy as np
from qiskit.quantum_info import Operator

from .ir import Gate, Mixture, PrepareAncilla, Round, Unitary
from .noise import NoNoise

RANDOM = "random"
CASCADE = "cascade"


def as_unitary(u, num_qubits=None):
    """u as a checked unitary matrix (optionally on exactly num_qubits qubits)."""
    m = Operator(u).data
    n = int(np.log2(m.shape[0]))
    if m.shape != (2 ** n, 2 ** n):
        raise ValueError(f"not a qubit operator: shape {m.shape}")
    if num_qubits is not None and n != num_qubits:
        raise ValueError(f"unitary acts on {n} qubits, expected {num_qubits}")
    if not np.allclose(m.conj().T @ m, np.eye(2 ** n), atol=1e-10):
        raise ValueError("matrix is not unitary")
    return m


def with_partner(partner, n_sys, exchange):
    """
    The collision ops for a fixed partner, a Mixture over all n_sys partners
    for RANDOM, or for CASCADE the SAME ancilla colliding with qubit 0, 1, ...,
    n_sys-1 in turn (it carries what it picked up along the chain, so this
    couples the system qubits).  exchange(q) -> ops of a collision with qubit q.
    """
    if partner == CASCADE:
        return tuple(op for q in range(n_sys) for op in exchange(q))
    if partner == RANDOM:
        branches = tuple(exchange(q) for q in range(n_sys))
        return (Mixture(branches, (1.0 / n_sys,) * n_sys),)
    if not 0 <= partner < n_sys:
        raise ValueError(f"partner {partner} is not one of the {n_sys} system qubits")
    return exchange(partner)


# --- fresh environment qubit ------------------------------------------------

def thermal_excited_population(beta, omega=1.0):
    """
    Boltzmann population of the excited state for a two-level ancilla with
    energy gap omega, i.e. the diagonal of the Gibbs state
    rho_E = exp(-beta H) / Z with H = omega |1><1|:

        p_e(beta) = 1 / (1 + exp(beta * omega))

    beta -> 0   (T -> inf) : p_e -> 0.5  (maximally mixed bath)
    beta -> inf (T -> 0)   : p_e -> 0    (ground-state bath)
    """
    if np.isinf(beta):
        return 0.0
    return 1.0 / (1.0 + np.exp(beta * omega))


@dataclass(frozen=True)
class ThermalBath:
    beta: float = 3.0          # inverse temperature of the ancilla bath
    omega: float = 1.0         # ancilla energy gap (sets the Boltzmann weight with beta)

    @property
    def p_excited(self):
        return thermal_excited_population(self.beta, self.omega)


# --- system-environment interaction -----------------------------------------

@dataclass(frozen=True)
class ExchangeCollision:
    """
    Partial excitation exchange between the ancilla and one system qubit:
        exp(-i theta/2 (XX + YY)) = RXX(theta) . RYY(theta)
    (XX and YY commute, so the product is exact -- no Trotter error.)
    Written with rxx/ryy rather than XXPlusYYGate because Aer's EstimatorV2
    does not transpile, and executes these two natively.

    theta   : 0 = no collision, pi/2 = full excitation exchange
    partner : system qubit the ancilla collides with, or RANDOM for a partner
              drawn uniformly from the n_sys system qubits, independently
              every round (the old RANDOM_COLLISION_QUBIT=True), or CASCADE
              for one ancilla colliding with every system qubit in turn.
    """
    theta: float = 0.45 * np.pi
    partner: object = 0

    def ops(self, n_sys, anc):
        return with_partner(self.partner, n_sys, lambda q: (
            Gate("rxx", (q, anc), (self.theta,)),
            Gate("ryy", (q, anc), (self.theta,))))


@dataclass(frozen=True, eq=False)
class UnitaryCollision:
    """
    Any two-qubit system-ancilla unitary, on (partner, ancilla) in Qiskit
    ordering: the partner is qubit 0 (RIGHTMOST factor), the ancilla qubit 1,
    i.e. the matrix acts on H_anc (x) H_partner -- a Hamiltonian built as
    SparsePauliOp(["XZ"]) means X on the ancilla, Z on the partner.

    partner : as for ExchangeCollision (an index, RANDOM or CASCADE).
    """
    unitary: object = field(repr=False)
    partner: object = 0

    def __post_init__(self):
        object.__setattr__(self, "unitary", as_unitary(self.unitary, 2))

    def ops(self, n_sys, anc):
        return with_partner(self.partner, n_sys, lambda q: (Unitary(self.unitary, (q, anc)),))


# --- free system evolution between collisions -------------------------------

@dataclass(frozen=True)
class IsingChain:
    J: float = 0.35            # nearest-neighbour ZZ strength; 0 = no spreading
    h: float = 0.25            # transverse field
    symmetric: bool = False    # True: rzz(J/2) . rx(h) . rzz(J/2), a symmetric Trotter step

    def ops(self, n_sys):
        x = tuple(Gate("rx", (q,), (2 * self.h,)) for q in range(n_sys))
        if self.symmetric:
            half_zz = tuple(Gate("rzz", (q, q + 1), (self.J,)) for q in range(n_sys - 1))
            return half_zz + x + half_zz
        zz = tuple(Gate("rzz", (q, q + 1), (2 * self.J,)) for q in range(n_sys - 1))
        return zz + x


@dataclass(frozen=True, eq=False)
class UnitaryEvolution:
    """
    Free system evolution between collisions as one 2^n_sys x 2^n_sys
    unitary, in Qiskit ordering (system qubit 0 is the RIGHTMOST factor).
    """
    unitary: object = field(repr=False)

    def __post_init__(self):
        object.__setattr__(self, "unitary", as_unitary(self.unitary))

    def ops(self, n_sys):
        if self.unitary.shape[0] != 2 ** n_sys:
            raise ValueError(f"system evolution is {self.unitary.shape[0]}-dimensional, "
                             f"model has n_sys={n_sys}")
        return (Unitary(self.unitary, tuple(range(n_sys))),)


# --- ancilla evolution ------------------------------------------------------

@dataclass(frozen=True, eq=False)
class AncillaUnitary:
    """
    A single-qubit unitary on the fresh ancilla, applied after it is prepared
    and BEFORE the collision.  (After the collision the ancilla is traced out
    and reset, so evolving it there could not affect the system.)  Note that
    exp(-i t omega |1><1|) commutes with the thermal state and so changes
    nothing; only unitaries that rotate the populations matter.
    """
    unitary: object = field(repr=False)

    def __post_init__(self):
        object.__setattr__(self, "unitary", as_unitary(self.unitary, 1))

    def ops(self, anc):
        return (Unitary(self.unitary, (anc,)),)


# --- the model --------------------------------------------------------------

@dataclass(frozen=True)
class CollisionModel:
    n_sys: int = 5
    bath: ThermalBath = ThermalBath()
    collision: object = ExchangeCollision()     # or UnitaryCollision
    free: object = IsingChain()                # or UnitaryEvolution
    noise: object = NoNoise()
    ancilla_evolution: object = None       # None, or an AncillaUnitary

    def build_round(self):
        anc = self.n_sys
        ancilla_ops = () if self.ancilla_evolution is None else self.ancilla_evolution.ops(anc)
        ops = ((PrepareAncilla(anc, self.bath.p_excited),)
               + ancilla_ops
               + self.collision.ops(self.n_sys, anc)
               + self.free.ops(self.n_sys)
               + self.noise.ops(self.n_sys))
        return Round(n_sys=self.n_sys, ops=ops)

    def noiseless(self):
        """The same model without the noise step (the old include_noise=False)."""
        return replace(self, noise=NoNoise())
