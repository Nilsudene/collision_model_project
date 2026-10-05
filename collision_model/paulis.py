"""
Pauli strings and observables on an explicit number of qubits.

Qiskit convention throughout: in a Pauli label the LEFTMOST character is the
HIGHEST qubit index.  pauli_on() takes physical qubit indices so callers never
have to think about the reversal.
"""

import numpy as np
from qiskit.quantum_info import SparsePauliOp


def pauli_on(qubits, letters="Z", *, n):
    """
    Build a Pauli string with given single-qubit letters on given qubit indices,
    identity elsewhere, on n qubits.  pauli_on([0, 2], "Z", n=3) -> "ZIZ".

    The Pauli weight is simply len(qubits).
    """
    if isinstance(letters, str) and len(letters) == 1:
        letters = letters * len(qubits)
    chars = ["I"] * n
    for q, L in zip(qubits, letters):
        chars[q] = L
    return "".join(reversed(chars))


def observable(strings, weights):
    """
    strings : list of Pauli strings (Qiskit convention: leftmost character is
              the HIGHEST qubit index), e.g. ["IIIIZ", "IIIZZ"].
              Use pauli_on(qubits, letters, n=...) to build these from physical
              qubit indices without having to think about the reversal yourself.
    weights : list or array of coefficients, one per string.

    e.g. observable([pauli_on([0], "Z", n=5), pauli_on([0, 1], "ZZ", n=5)], [1.0, 0.5])
         -> 1.0 * Z_0  +  0.5 * Z_0 Z_1
    """
    return SparsePauliOp.from_list(list(zip(strings, np.asarray(weights)))).simplify()


def pad_for_ancilla(obs):
    """Observable acts on the system; the circuit has one more qubit.  Pad with I."""
    return SparsePauliOp("I").tensor(obs)
