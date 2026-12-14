"""
Heisenberg-picture Pauli propagation.

Instead of evolving rho_0 through the dense 4^n_sys x 4^n_sys channel Phi
(schrodinger_dense.py), every observable is evolved backwards through the
round,
    O_{n+1} = Phi^dagger(O_n),        <O>_n = Tr(rho_0 O_n),
kept as a sparse sum of Pauli strings {label: coeff}.  Each op of the round
acts on a few qubits, so it maps a Pauli string to a handful of strings that
differ only on those qubits -- no 4^n object is ever built (except for a
UnitaryEvolution, which is itself a dense n_sys-qubit matrix).

The round is read backwards: noise^dagger, free^dagger, collision^dagger,
ancilla-evolution^dagger, and finally the ancilla preparation, which traces
the ancilla factor of every string against the thermal state
diag(1 - p_e, p_e):  I -> 1,  Z -> 1 - 2 p_e,  X, Y -> 0.

Truncation: after every op, strings with |coeff| < atol are dropped, and
(optionally) strings of Pauli weight > max_weight on the system qubits.
With the defaults this is exact up to round-off and matches
analytic_trajectories().

Labels are in Qiskit order (leftmost character = highest qubit index), on
n_sys + 1 qubits inside a round; the ancilla is qubit n_sys, the leftmost.
"""

from collections import defaultdict

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Kraus, Operator, Pauli, SparsePauliOp

from ..ir import Channel, Gate, Mixture, PrepareAncilla, Unitary
from ..noise import Depolarizing


def _local_label(label, qubits):
    """The characters of `label` on `qubits`, as a label on len(qubits) qubits."""
    n = len(label)
    return "".join(label[n - 1 - q] for q in reversed(qubits))


def _set_local(label, qubits, local):
    n, k = len(label), len(qubits)
    chars = list(label)
    for j, q in enumerate(qubits):
        chars[n - 1 - q] = local[k - 1 - j]
    return "".join(chars)


def _decompose(M):
    """Hermitian matrix -> [(label, real coeff)]."""
    # from_operator cuts at max(atol, rtol), default 1e-5 -- far too coarse here
    spo = SparsePauliOp.from_operator(M, atol=0, rtol=0)
    return [(l, c.real) for l, c in zip(spo.paulis.to_labels(), spo.coeffs)
            if abs(c) > 1e-14]


def _gate_matrix(op):
    if isinstance(op, Unitary):
        return op.matrix
    qc = QuantumCircuit(len(op.qubits))
    getattr(qc, op.name)(*op.params, *range(len(op.qubits)))
    return Operator(qc).data


def _local_map(op, local):
    """Phi_op^dagger of one local Pauli string, as [(local label, coeff)]."""
    P = Pauli(local).to_matrix()
    if isinstance(op, (Gate, Unitary)):
        U = _gate_matrix(op)
        return _decompose(U.conj().T @ P @ U)
    # Channel
    if isinstance(op.kind, Depolarizing):
        # Pauli-diagonal: identity is kept, every other string scales by 1 - p
        return [(local, 1.0 if set(local) == {"I"} else 1.0 - op.kind.p)]
    kraus = Kraus(op.kind.qiskit_error().to_quantumchannel()).data
    return _decompose(sum(K.conj().T @ P @ K for K in kraus))


def _apply_local(terms, op, cache):
    out = defaultdict(float)
    for label, c in terms.items():
        local = _local_label(label, op.qubits)
        key = (op, local)
        if key not in cache:
            cache[key] = _local_map(op, local)
        for new_local, w in cache[key]:
            out[_set_local(label, op.qubits, new_local)] += c * w
    return out


def _trace_ancilla(terms, op):
    """Contract the ancilla factor (leftmost character) with the thermal state."""
    weight = {"I": 1.0, "Z": 1.0 - 2.0 * op.p_excited, "X": 0.0, "Y": 0.0}
    out = defaultdict(float)
    for label, c in terms.items():
        w = weight[label[0]]
        if w != 0.0:
            out[label[1:]] += c * w
    return out


def _truncate(terms, atol, max_weight, n_sys):
    """Weight counts system qubits only (the rightmost n_sys characters)."""
    return {l: c for l, c in terms.items()
            if abs(c) >= atol
            and (max_weight is None or n_sys - l[-n_sys:].count("I") <= max_weight)}


def _adjoint_ops(terms, ops, cache, atol, max_weight, n_sys):
    """The adjoint of an op sequence, i.e. its ops' adjoints in reverse order."""
    for op in reversed(ops):
        if isinstance(op, Mixture):
            acc = defaultdict(float)
            for p, branch in zip(op.probs, op.branches):
                for l, c in _adjoint_ops(terms, branch, cache, atol, max_weight, n_sys).items():
                    acc[l] += p * c
            terms = acc
        elif isinstance(op, PrepareAncilla):
            terms = _trace_ancilla(terms, op)
        elif isinstance(op, (Gate, Unitary, Channel)):
            terms = _apply_local(terms, op, cache)
        else:
            raise TypeError(op)
        terms = _truncate(terms, atol, max_weight, n_sys)
    return terms


def _plus_expectation(terms):
    """Tr(rho_0 O) for rho_0 = |+><+|^n (circuits.initial_state): <X> = 1, <Y> = <Z> = 0."""
    return sum(c for l, c in terms.items() if set(l) <= {"I", "X"})


def _to_op(terms, n_sys):
    if not terms:
        return SparsePauliOp("I" * n_sys, 0.0)
    return SparsePauliOp.from_list(list(terms.items()))


def heis_evo(model, obs_dict, n_max, atol=1e-12, max_weight=None, keep_all=False):
    """
    Propagate each observable n_max rounds in the Heisenberg picture as a
    truncated Pauli sum (see the module docstring).

    Returns (traj, evolved):
      traj    : {name: <O>_n for n = 0..n_max}, as analytic_trajectories()
      evolved : {name: O_{n_max} = (Phi^dagger)^n_max (O)} as a SparsePauliOp
                on the n_sys system qubits; with keep_all=True instead the
                list [O_0, O_1, ..., O_{n_max}]
    """
    rnd = model.build_round()
    cache = {}
    traj = {k: np.empty(n_max + 1) for k in obs_dict}
    evolved = {}
    for k, obs in obs_dict.items():
        terms = {l: c.real for l, c in zip(obs.paulis.to_labels(), obs.coeffs)}
        history = []
        for n in range(n_max + 1):
            traj[k][n] = _plus_expectation(terms)
            if keep_all:
                history.append(_to_op(terms, model.n_sys))
            if n < n_max:
                padded = {"I" + l: c for l, c in terms.items()}   # add the fresh ancilla
                terms = _adjoint_ops(padded, rnd.ops, cache, atol, max_weight, rnd.n_sys)
        evolved[k] = history if keep_all else _to_op(terms, model.n_sys)
    return traj, evolved
