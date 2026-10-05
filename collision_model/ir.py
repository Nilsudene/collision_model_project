"""
One collision round as plain data.

model.py builds a Round; the circuit builder (circuits.py) and the engines
(engines/) only read it, so the round is defined in exactly one place.

Qubit layout: system qubits 0 .. n_sys-1, the single ancilla is qubit n_sys.
"""

import itertools
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Gate:
    """
    A unitary gate, named after the QuantumCircuit method that applies it
    ("rxx", "ryy", "rzz", "rx"), so circuits.py can call
    getattr(qc, name)(*params, *qubits).
    """
    name: str
    qubits: tuple
    params: tuple = ()


@dataclass(frozen=True, eq=False)
class Unitary:
    """
    An arbitrary unitary matrix on `qubits`, in Qiskit ordering: qubits[0] is
    qubit 0 of the matrix, i.e. the RIGHTMOST tensor factor.
    """
    matrix: np.ndarray
    qubits: tuple


@dataclass(frozen=True)
class PrepareAncilla:
    """Reset `qubit` into the thermal state diag(1 - p_excited, p_excited)."""
    qubit: int
    p_excited: float


@dataclass(frozen=True)
class Channel:
    """A noise channel (a kind from noise.py) acting on `qubits`."""
    kind: object
    qubits: tuple


@dataclass(frozen=True)
class Mixture:
    """
    Branch i is applied with probability probs[i] -- used for the random
    collision partner.  The exact path averages the branches' channels, the
    circuit path draws one branch per round.
    """
    branches: tuple
    probs: tuple


@dataclass(frozen=True)
class Round:
    n_sys: int
    ops: tuple

    @property
    def ancilla(self):
        return self.n_sys

    @property
    def n_total(self):
        return self.n_sys + 1

    def branches(self):
        """Every mixture-free op sequence of the round, as a list of (prob, ops)."""
        choices = []
        for op in self.ops:
            if isinstance(op, Mixture):
                choices.append(list(zip(op.probs, op.branches)))
            else:
                choices.append([(1.0, (op,))])
        return [(float(np.prod([p for p, _ in combo])),
                 tuple(o for _, sub in combo for o in sub))
                for combo in itertools.product(*choices)]

    def sample(self, rng):
        """One mixture-free op sequence, every Mixture drawn with `rng`."""
        out = []
        for op in self.ops:
            if isinstance(op, Mixture):
                out.extend(op.branches[rng.choice(len(op.branches), p=op.probs)])
            else:
                out.append(op)
        return tuple(out)
