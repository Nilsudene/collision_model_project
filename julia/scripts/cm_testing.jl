import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using PauliPropagation
using Random
using Plots
using LaTeXStrings
beta = 1
n_sys = 5
theta = 0.1
J = 1.0
h = 0.2
n_col = 20
trunc = (; max_weight = 5, min_abs_coeff = 1e-8)
# Define an observable (e.g., measure Z on first qubit)
observable = PauliString(n_sys + 1, :Z, 1)
function anc_reset(beta, n)
    mat = zeros(4,4)
    mat[1,1] = 1.0
    mat[1,4] = tanh(beta / 2)
    return TransferMapGate(mat, n)
end

# collision
function partial_swap(theta, target, ancilla)
    gates  = [PauliRotation([P, P], [target, ancilla]) for P in (:X, :Y, :Z)]
    thetas = fill(theta, 3)
    return freeze.(gates, thetas)
end

function tfim_layer(J, h, n_sys)
    zz = [freeze(PauliRotation([:Z, :Z], [q, q + 1]), 2J) for q in 1:n_sys-1]
    x  = [freeze(PauliRotation(:X, q), 2h) for q in 1:n_sys]
    return Gate[zz; x]
end

# schedule: ncoll × nlayers matrix, column l = collisions of layer l in order.
# Entries are a target index (ancilla given to collision_model) or a (target, ancilla) tuple.
#   :cascade -> targets in order, wrapping around if ncoll > length(targets)
#   :random  -> uniformly random target per collision (with replacement)
#   :shuffle -> random permutation of targets per layer (no repeats within a layer)
#   :fixed   -> every collision hits the same partner, pass a single qubit as `targets`
#   f        -> custom, S[i, l] = f(i, l)
make_schedule(f::Function, ncoll, nlayers) = [f(i, l) for i in 1:ncoll, l in 1:nlayers]

function make_schedule(kind::Symbol, targets, ncoll, nlayers; rng=Random.default_rng())
    kind == :fixed && return fill(only(targets), ncoll, nlayers)
    targets = collect(targets)
    if kind == :cascade
        return make_schedule((i, l) -> targets[mod1(i, length(targets))], ncoll, nlayers)
    elseif kind == :random
        return rand(rng, targets, ncoll, nlayers)
    elseif kind == :shuffle
        ncoll <= length(targets) || throw(ArgumentError(":shuffle needs ncoll ≤ length(targets)"))
        return reduce(hcat, [shuffle(rng, targets)[1:ncoll] for _ in 1:nlayers])
    else
        throw(ArgumentError("unknown schedule kind :$kind"))
    end
end

collision_pair(c::Integer, ancilla::Integer) = (c, ancilla)
collision_pair(c::Integer, ::Nothing) = throw(ArgumentError("integer schedule entries need `ancilla`"))
collision_pair(c::Tuple, _) = c

system_gates(::Nothing, l) = Gate[]
system_gates(system::AbstractVector, l) = system
system_gates(system, l) = vcat(system(l))

# reset(ancilla) and interaction(target, ancilla) return a gate or a vector of gates.
# system: qubit-qubit interaction applied at the start of each layer, either
#   nothing, a fixed vector of gates, or a function of the layer index l (time dependence).
# Each layer: system interaction, reset every ancilla it uses, then its collisions in order.
function collision_model(reset, interaction, layers; ancilla=nothing, system=nothing)
    circuit = Gate[]
    for (l, layer) in enumerate(layers)
        append!(circuit, system_gates(system, l))
        pairs = [collision_pair(c, ancilla) for c in layer]
        for a in unique(last.(pairs))
            append!(circuit, vcat(reset(a)))
        end
        for (t, a) in pairs
            append!(circuit, vcat(interaction(t, a)))
        end
    end
    return circuit
end

collision_model(reset, interaction, S::AbstractMatrix; kwargs...) =
    collision_model(reset, interaction, eachcol(S); kwargs...)

reset       = anc -> anc_reset(beta, anc)
interaction = (t, anc) -> partial_swap(theta, t, anc)
system      = tfim_layer(J, h, n_sys)

expvals = Float64[]
w_total = Float64[]   # Σ c² over all Pauli strings
w_ident = Float64[]   # c² of the identity on the entire system
identity_str = fill(:I, n_sys + 1)
checkpoints = round.(Int, range(n_col / 10, n_col, length = 10))
for nlayers in 1:n_col
    S = make_schedule(:fixed, 1, n_sys, nlayers)
    circuit = collision_model(reset, interaction, S; ancilla=n_sys+1, system)
    psum = propagate(circuit, observable; trunc...)
    push!(expvals, overlapwithzero(psum))
    push!(w_total, sum(abs2, coefficients(psum); init = 0.0))
    push!(w_ident, abs2(getcoeff(psum, identity_str)))
    if nlayers in checkpoints
        println("layers = $nlayers: identity weight = $(w_ident[end]), total weight = $(w_total[end]), fraction = $(w_ident[end] / w_total[end])")
    end
end

p = plot(1:n_col, expvals,
    xlabel = "collisions",
    ylabel = L"\langle O \rangle",
    legend = false)
savefig(p, joinpath(@__DIR__, "..", "..", "testing", "figures", "fixed_tfim_expval.png"))
display(p)

pw1 = plot(1:n_col, [w_total w_ident],
    label = ["total" "identity"],
    ylabel = L"\sum c^2")
pw2 = plot(1:n_col, w_ident ./ w_total,
    xlabel = "collisions",
    ylabel = "identity fraction",
    legend = false)
pw = plot(pw1, pw2, layout = (2, 1))
savefig(pw, joinpath(@__DIR__, "..", "..", "testing", "figures", "fixed_tfim_identity_weight.png"))
display(pw)
