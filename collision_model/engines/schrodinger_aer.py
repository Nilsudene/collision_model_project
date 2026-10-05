"""
Run the n-collision circuit on Aer (old PART 4).

mode = "exact" -> density-matrix simulation, i.e. the AVERAGED dynamics.
                  Noise channels are applied analytically, no sampling.
mode = "shots" -> statevector simulation; each shot samples its own error
                  realisation and its own measurement outcome.
"""

import numpy as np

from ..circuits import collision_circuit
from ..paulis import pad_for_ancilla


def make_estimator(mode="exact"):
    if mode == "exact":
        from qiskit_aer.primitives import EstimatorV2 as AerEstimator
        # precision=0 -> Aer returns the exact expectation value with no
        # artificial Gaussian "shot noise" added on top.
        return AerEstimator(options={
            "backend_options": {"method": "density_matrix"},
            "default_precision": 0.0,
        })
    elif mode == "shots":
        # to be implemented
        raise NotImplementedError("shots mode not implemented yet")
    raise ValueError(mode)


def expectation_values(model, n_collisions, obs_dict, estimator, rng=None):
    """One circuit, all observables evaluated on it."""
    circ = collision_circuit(model, n_collisions, rng)
    names = list(obs_dict)
    obs = [pad_for_ancilla(obs_dict[k]) for k in names]
    result = estimator.run([(circ, obs)]).result()
    vals = np.atleast_1d(result[0].data.evs)
    return dict(zip(names, vals))
