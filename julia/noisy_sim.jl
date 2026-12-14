import Pkg
Pkg.activate(@__DIR__)
using Yao
using YaoBlocks.Optimise: replace_block
using CairoMakie
n_qubits = 4
circ = chain(
    put(n_qubits, 1 => H),
    [control(n_qubits, i, i+1 => X) for i in 1:n_qubits-1]...,
)
# vizcircuit(circ)
reg = zero_state(n_qubits) |> circ
#hist(map(x -> x.buf, samples))
circ_noisy = Optimise.replace_block(circ) do x
    if x isa PutBlock && length(x.locs) == 1
        chain(x, put(nqubits(x), x.locs => quantum_channel(BitFlipError(0.01))))
    elseif x isa ControlBlock && length(x.ctrl_locs) == 1 && length(x.locs) == 1
        chain(x, put(nqubits(x), (x.ctrl_locs..., x.locs...) => kron(quantum_channel(BitFlipError(0.01)), quantum_channel(BitFlipError(0.01)))))
    else
        x
    end
end

push!(circ_noisy, repeat(quantum_channel(BitFlipError(0.01)), n_qubits)) # add measurement noise
rho = apply(density_matrix(reg), circ_noisy)
samples = measure(rho, nshots=1000);
hist(map(x -> x.buf, samples))