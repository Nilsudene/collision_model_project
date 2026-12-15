import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using PauliPropagation
using LinearAlgebra
using Plots

Threads.nthreads() == 1 && @warn "Running on 1 thread. Start Julia with `julia -t auto` " *
    "(VS Code: set `julia.NumThreads` to \"auto\" and restart the REPL)."

# Collision channel of Slezak, Scandi, Alhambra, Stilck França, Rouzé, arXiv:2601.16154v1,
# Eqs. (1)-(2), (26)-(27), for 3 system qubits, compared against local depolarizing noise.
#
#   Phi(rho) = E_{A, omega} Tr_B[ U (rho ⊗ rho_B) U^dagger ],   U = T exp(-i ∫_{-T}^{T} H(s) ds)
#   H(t)     = H_S + alpha f(t) A ⊗ X_B + H_B,    H_B = -(omega/2) Z_B,   rho_B = exp(-beta H_B)/Z
#   f(t)     = exp(-t^2/(kappa beta)^2) / ((pi/2)^(1/4) (kappa beta)^(1/2))
#   A        uniform over the single-site Paulis (±A give the same channel, so only +A is run)
#   omega    ~ Gaussian, mean -1/beta, variance (2 - 1/kappa^2)/beta^2
#
# Numerics: Strang splitting with n_t steps over [-T, T], with the free part exp(-i H_S dt) exact
# (one transfer-map gate) and only the weak coupling split off; Gauss-Hermite over omega with
# n_omega nodes. Heisenberg picture: Phi^dagger(O) = sum_s w_s Phi_s^dagger(O), one circuit per
# sample (A, omega), with the thermal bath reset as its first gate (Schrödinger order).
# Qubits 1..n_sys are the system, qubit n_sys + 1 is the bath. PauliRotation(P, θ) = exp(-iθP/2).
#
# Depolarizing comparison: Eq. (28) gives Phi ≈ U_S(T) ∘ exp(alpha^2 L) ∘ U_S(T). The comparison
# channel replaces the dissipative middle by local depolarizing noise, U_S(T) ∘ D_p ∘ U_S(T), with p
# chosen so that D_p has the same process fidelity as U_S(-T) ∘ Phi ∘ U_S(-T).

# ---------------------------------------------------------------- parameters (paper)
const n_sys = 3
betas = [0.01, 0.03, 0.1, 0.3, 1.0]   # inverse temperatures to sweep
kappa = 2.0       # switching width in units of beta (kappa > 1/sqrt(2))
alpha = 0.3       # system-bath coupling
T(beta) = 3 * kappa * beta   # interaction window [-T, T]; the paper needs T ≳ kappa beta

# system Hamiltonian (any local H_S in the paper): open transverse-field Ising chain
J, h = 1.0, 0.5
H_S = PauliSum(n_sys)
for q in 1:n_sys-1
    add!(H_S, [:Z, :Z], [q, q + 1], J)
end
for q in 1:n_sys
    add!(H_S, :X, q, h)
end

# jump operators A^a: (Pauli, system qubit)
jumps = [(P, q) for q in 1:n_sys for P in (:X, :Y, :Z)]

# ---------------------------------------------------------------- numerics and output
n_t      = 30     # Strang steps over [-T, T] (error ~ dt^2; 30 -> ~2e-3 in the PTM at beta = 1)
n_omega  = 16     # Gauss-Hermite nodes (16 -> ~6e-4 in the PTM)
n_rounds = 60     # collisions in the trajectory

# observables to track (PauliSums on the system); initial state |+>^n_sys
observables = [
    "X₁"    => PauliSum(PauliString(n_sys, :X, 1)),
    "X₂"    => PauliSum(PauliString(n_sys, :X, 2)),
    "Z₁Z₂"  => PauliSum(PauliString(n_sys, [:Z, :Z], [1, 2])),
]

params(beta) = (; beta, kappa, alpha, T = T(beta), n_t, n_omega)

# ---------------------------------------------------------------- Pauli basis
# index k <-> Pauli string with integer encoding k - 1 (qubit 1 in the lowest bits = leftmost kron factor)
pauli_symbols(k) = inttosymbol(getinttype(n_sys)(k - 1), n_sys)
const PAULI_MAT = Dict(:I => ComplexF64[1 0; 0 1], :X => ComplexF64[0 1; 1 0],
                       :Y => ComplexF64[0 -im; im 0], :Z => ComplexF64[1 0; 0 -1])
const basis = [reduce(kron, [PAULI_MAT[s] for s in pauli_symbols(k)]) for k in 1:4^n_sys]
dense(H::PauliSum) = sum(real(c) * basis[Int(pstr)+1] for (pstr, c) in H)

# ---------------------------------------------------------------- circuits
switching(t, p) = exp(-(t / (p.kappa * p.beta))^2) / ((π / 2)^(1 / 4) * sqrt(p.kappa * p.beta))

# omega nodes/weights: probabilists' Gauss-Hermite (Golub-Welsch)
function omega_quadrature(p)
    @assert p.kappa > 1 / sqrt(2) "g(omega) needs kappa > 1/sqrt(2)"
    x, V = eigen(SymTridiagonal(zeros(p.n_omega), sqrt.(1.0:p.n_omega-1)))
    return (-1 .+ sqrt(2 - 1 / p.kappa^2) .* x) ./ p.beta, V[1, :] .^ 2
end

# exact free evolution exp(-i H_S tau) as one transfer-map gate on the system qubits
system_step(H, tau) = TransferMapGate(exp(-im * tau * dense(H)), 1:n_sys)

# type-stable application of transfer-map gates (the package's default `apply` returns a
# variable-length tuple; overloading `applyandadd!` is the documented fix for such gates)
function PauliPropagation.applyandadd!(gate::TransferMapGate, pstr, coeff, _, output_psum; kwargs...)
    for (new_paulis, factor) in gate.transfer_map[getpauli(pstr, gate.qinds)+1]
        add!(output_psum, setpauli(pstr, new_paulis, gate.qinds), coeff * factor)
    end
end

# Heisenberg thermal reset of the bath: I -> I, Z -> tanh(beta omega/2) I, X, Y -> 0
function bath_reset(beta, omega, b)
    mat = zeros(4, 4)
    mat[1, 1] = 1.0
    mat[1, 4] = tanh(beta * omega / 2)
    return TransferMapGate(mat, b)
end

# one sample (A, omega), Strang splitting of the coupling from the exact free part H_S + H_B:
#   F(dt/2) C_1 F(dt) C_2 ... F(dt) C_n F(dt/2),   F(tau) = exp(-i (H_S + H_B) tau)
function collision_circuit(S_half, S_full, jump, omega, p)
    b = n_sys + 1
    dt = 2p.T / p.n_t
    bath(tau) = freeze(PauliRotation(:Z, b), -omega * tau)  # exp(-i H_B tau), H_B = -(omega/2) Z_B
    gates = Gate[bath_reset(p.beta, omega, b), S_half, bath(dt / 2)]
    for k in 1:p.n_t
        t = -p.T + (k - 0.5) * dt
        push!(gates, freeze(PauliRotation([jump[1], :X], [jump[2], b]), 2p.alpha * switching(t, p) * dt))
        k < p.n_t ? push!(gates, S_full, bath(dt)) : push!(gates, S_half, bath(dt / 2))
    end
    return gates
end

function collision_samples(H, jumps, p)
    omegas, w_omega = omega_quadrature(p)
    dt = 2p.T / p.n_t
    S_half, S_full = system_step(H, dt / 2), system_step(H, dt)
    circuits = [collision_circuit(S_half, S_full, jump, om, p) for jump in jumps for om in omegas]
    weights = [w / length(jumps) for _ in jumps for w in w_omega]
    return circuits, weights
end

# ---------------------------------------------------------------- Pauli transfer matrices
# R[P, Q] = Tr(P Phi(Q))/d = coefficient of Q in Phi^dagger(P)
function ptm(circuits, weights)
    D = 4^n_sys
    R = zeros(D, D)
    Threads.@threads for i in 1:D
        P = PauliSum(PauliString(n_sys + 1, pauli_symbols(i), 1:n_sys))
        for (circ, w) in zip(circuits, weights)
            for (pstr, c) in propagate(circ, P)
                R[i, Int(pstr)+1] += w * real(c)  # bath part is I after the reset
            end
        end
    end
    return R
end

# ---------------------------------------------------------------- dense helpers (8x8)
density(r) = sum(r[k] * basis[k] for k in eachindex(r)) / 2^n_sys   # r_P = Tr(P rho)
trace_distance(a, b) = 0.5 * sum(abs, eigvals(Hermitian(a - b)))

# normalized Choi state J = (1/d^2) sum_{P,Q} R[Q,P] P^T ⊗ Q
choi(R) = sum(R[Q, P] * kron(transpose(basis[P]), basis[Q]) for P in axes(R, 2), Q in axes(R, 1) if R[Q, P] != 0) / 4^n_sys

# ---------------------------------------------------------------- comparison for one beta
# trajectories rho_k = Phi^k(rho_0) in the Pauli basis
r0 = [overlapwithplus(PauliString(n_sys, pauli_symbols(k), 1:n_sys)) for k in 1:4^n_sys]
function trajectory(R)
    rs = [r0]
    for _ in 1:n_rounds
        push!(rs, R * rs[end])
    end
    return rs
end

expval(O, r) = sum(real(c) * r[Int(pstr)+1] for (pstr, c) in O)

function compare(p)
    circuits, weights = collision_samples(H_S, jumps, p)
    R_phi = ptm(circuits, weights)
    R_U = ptm([[system_step(H_S, p.T)]], [1.0])           # U_S(T); U_S(-T) has PTM R_U'
    F_pro = tr(R_U' * R_phi * R_U') / 4^n_sys             # process fidelity of U_S(-T) ∘ Phi ∘ U_S(-T)
    p_dep = max(0.0, 4 * (1 - F_pro^(1 / n_sys)) / 3)     # ((1 + 3(1-p))/4)^n = F_pro
    R_dep = R_U * ptm([[DepolarizingNoise(q, p_dep) for q in 1:n_sys]], [1.0]) * R_U  # U_S(T) ∘ D_p ∘ U_S(T)
    traj_phi, traj_dep = trajectory(R_phi), trajectory(R_dep)
    # one collision of each channel from the same state rho_k (on the Phi trajectory), averaged over k
    step_diff = sum(trace_distance(density(R_phi * r), density(R_dep * r)) for r in traj_phi[1:end-1]) / n_rounds
    d_choi = trace_distance(choi(R_phi), choi(R_dep))
    return (; p_dep, d_choi, step_diff, traj_phi, traj_dep)
end

# ---------------------------------------------------------------- run
println("threads: $(Threads.nthreads())")
results = map(betas) do beta
    t = @elapsed (res = compare(params(beta)))
    println("β = $beta:  p_dep = $(round(res.p_dep; sigdigits = 4)),  ⟨½‖Φ(ρ_k) - Φ_dep(ρ_k)‖₁⟩ = $(round(res.step_diff; sigdigits = 4)),  " *
            "Choi distance = $(round(res.d_choi; sigdigits = 4))  ($(round(t; digits = 1)) s)")
    res
end

ks = 0:n_rounds
blabels = permutedims(["β = $b" for b in betas])
panels = [plot(ks, [[expval(O, a) - expval(O, b) for (a, b) in zip(r.traj_phi, r.traj_dep)] for r in results];
               label = i == 1 ? blabels : "", xlabel = "collisions", title = "⟨$name⟩_Φ - ⟨$name⟩_dep")
          for (i, (name, O)) in enumerate(observables)]
push!(panels, plot(betas, [[r.step_diff for r in results], [r.d_choi for r in results]];
                   xscale = :log10, yscale = :log10, marker = :circle, xlabel = "β", title = "single-collision difference",
                   label = ["⟨½‖Φ(ρ_k) - Φ_dep(ρ_k)‖₁⟩_k" "½‖J(Φ) - J(Φ_dep)‖₁"], legend = :topleft))
display(plot(panels...; layout = (1, length(panels)), size = (360 * length(panels), 340)))
