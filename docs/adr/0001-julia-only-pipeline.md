# Julia-only simulation pipeline

The main simulation pipeline is written in Julia, with PauliPropagation.jl as the Pauli propagation engine. The scope asks for runtime and memory comparisons of truncation strategies, so the measured engine must be fast; the dict-based Python engine would mostly measure its own overhead, and a split Julia/Python pipeline would need a file exchange and two qubit-ordering conventions kept consistent forever. Dense simulation is used only for the **Exact reference** at small system size, never for propagation, and every error estimate states which errors (**Truncation**, **Splitting error**) the comparison measures.

## Considered Options

- **Julia Pauli propagation, Python dense reference**: rejected for the cross-language conversion step, where index errors creep in.
- **All Python**: rejected; the existing `collision_model/` package is frozen (including the shot-based `schrodinger_aer.py`) and kept only for one-off cross-checks.

## Consequences

- Inside a **Collision**, the **System Hamiltonian** is split into Pauli rotations within each splitting step; the dense `exp(-i H_S τ)` gate of `cm_thermal_bath.jl` survives only in the **Exact reference**.
- The **Exact reference** is built from the same circuits as the engine, so it checks propagation and **Truncation** but not the physics. The **Gibbs reference** is the separate physics check, where it is available.
- The package is one Julia module, `CollisionModel`, whose files are organised in folders and pulled in with `include`, with no submodules.
