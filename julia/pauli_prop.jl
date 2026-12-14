import Pkg
Pkg.activate(@__DIR__)
using Yao, PauliPropagation
# Create a noisy circuit with rotation gates and depolarizing noise
n = 5
circuit = chain(n,
    put(n, 1=>H),
    put(n, 2=>Rx(0.3)),
    control(n, 1, 2=>X),
    put(n, 1=>quantum_channel(DepolarizingError(1, 0.01)))
)

# Define an observable (e.g., measure Z on first qubit)
observable = put(n, 1=>Z)

# Convert to PauliPropagation representation
pc = yao2paulipropagation(circuit; observable=observable)

# Propagate the observable through the circuit
psum = propagate(pc)

# Get the expectation value
exp_pauli = real(overlapwithzero(psum))
println("PauliPropagation result: ", exp_pauli)

# Compare with exact density matrix simulation
reg = zero_state(n) |> density_matrix
reg_final = apply!(reg, circuit)
exp_exact = real(expect(observable, reg_final))
println("Exact simulation result: ", exp_exact)
println("Difference: ", abs(exp_pauli - exp_exact))
# Multi-term observable
hamiltonian = put(n, 1=>X) + 2.0 * kron(n, 1=>Z, 2=>Z)
pc2 = yao2paulipropagation(circuit; observable=hamiltonian)
exp_val = real(overlapwithzero(propagate(pc2)))
println("Hamiltonian expectation: ", exp_val)