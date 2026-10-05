"""
Round -> QuantumCircuit.

Width stays constant (the ancilla is reset and reused); depth grows linearly
in the number of collisions.  No measurements: the estimator adds those.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit_aer.noise import pauli_error

from .ir import Channel, Gate, Mixture, PrepareAncilla, Unitary


def initial_state(qc, n_sys):
    """|+> on every system qubit.  This is rho_0."""
    for q in range(n_sys):
        qc.h(q)


def append_op(qc, op):
    if isinstance(op, Gate):
        getattr(qc, op.name)(*op.params, *op.qubits)
    elif isinstance(op, Unitary):
        qc.unitary(op.matrix, list(op.qubits))
    elif isinstance(op, PrepareAncilla):
        # Reset the ancilla to |0>, then flip it with the Boltzmann probability
        # p_e so it arrives in the Gibbs state diag(1 - p_e, p_e) without
        # needing a purifying qubit.  Under shot-based simulation each shot
        # genuinely draws its own environment state.
        qc.reset(op.qubit)
        if op.p_excited > 0:
            flip = pauli_error([("X", op.p_excited), ("I", 1 - op.p_excited)])
            qc.append(flip.to_instruction(), [op.qubit])
    elif isinstance(op, Channel):
        qc.append(op.kind.qiskit_error().to_instruction(), list(op.qubits))
    elif isinstance(op, Mixture):
        raise ValueError("resolve mixtures first (Round.branches() or Round.sample())")
    else:
        raise TypeError(op)


def round_circuit(rnd, ops):
    """One round in isolation, for one mixture-free op sequence of it."""
    qc = QuantumCircuit(rnd.n_total)
    for op in ops:
        append_op(qc, op)
    return qc


def collision_circuit(model, n_collisions, rng=None):
    """
    rho_0 followed by n_collisions rounds.  Each round's collision partner
    (if random) is drawn independently by `rng` -- a real per-shot draw,
    matching how the shot path draws a fresh ancilla state every round.
    """
    rng = np.random.default_rng() if rng is None else rng
    rnd = model.build_round()
    qc = QuantumCircuit(rnd.n_total)
    initial_state(qc, model.n_sys)
    for _ in range(n_collisions):
        for op in rnd.sample(rng):
            append_op(qc, op)
    return qc
