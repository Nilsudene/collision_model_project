import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))
using PauliPropagation
using Plots
using LaTeXStrings

# shared report style: the same values as ../report.mplstyle (size in px = 100 x inches)
default(
    fontfamily = "Computer Modern",
    titlefontsize = 11, guidefontsize = 11, tickfontsize = 9, legendfontsize = 8, plot_titlefontsize = 12,
    palette = :tab10, linewidth = 1.5, markersize = 2,
    grid = true, gridalpha = 0.1, gridlinewidth = 0.5,
    framestyle = :box, tick_direction = :out,
    legend_background_color = RGBA(1, 1, 1, 0.8),
    dpi = 300,
)

# Heisenberg-picture Pauli propagation of the collision model, with the same
# model parameters as the partner comparison in testing/imports.ipynb, for the
# fixed collision partner (qubit 1):
#   one round = reset ancilla to the thermal state -> exchange collision
#               rxx(theta) ryy(theta) with qubit 1 -> symmetric Ising step
#               rzz(J) on bonds 1..n-1, rx(2h), rzz(J) on bonds n-1..1
#   rho_0 = |+><+|^n_sys, so <O>_n = overlapwithplus(O_n).
# Python qubit q is Julia qubit q + 1; the ancilla is qubit n_sys + 1.
# PauliRotation(P, theta) = exp(-i theta P / 2), the same convention as Qiskit.

beta  = 1.0
n_sys = 5
theta = 0.2π
J     = 0.35
h     = 0.25
n_max = 80
n_identity = 40             # rounds shown in the identity figure
partner = 1
tols  = [1e-4, 1e-5, 1e-6]     # min_abs_coeff of the truncated runs

anc = n_sys + 1
obs_name = "X1Z2"
observable = PauliString(n_sys + 1, [:X, :Z], [1, 2])
identity_str = fill(:I, n_sys + 1)

# Heisenberg map of the thermal reset: I -> I, Z -> tanh(beta/2) I, X, Y -> 0
function anc_reset(beta, n)
    mat = zeros(4, 4)
    mat[1, 1] = 1.0
    mat[1, 4] = tanh(beta / 2)
    return TransferMapGate(mat, n)
end

exchange(theta, target, ancilla) =
    [freeze(PauliRotation([P, P], [target, ancilla]), theta) for P in (:X, :Y)]

function symmetric_tfim_layer(J, h, n_sys)
    half_zz = [freeze(PauliRotation([:Z, :Z], [q, q + 1]), J) for q in 1:n_sys-1]
    x       = [freeze(PauliRotation(:X, q), 2h) for q in 1:n_sys]
    return Gate[half_zz; x; reverse(half_zz)]
end

collision_round = Gate[anc_reset(beta, anc); exchange(theta, partner, anc); symmetric_tfim_layer(J, h, n_sys)]

# O_{n+1} = Phi^dagger(O_n).  Records for n = 0..n_max:
#   expval  : <O>_n
#   w_total : sum of c^2 over all Pauli strings of O_n
#   w_ident : c^2 of the identity
#   nterms  : number of Pauli strings in O_n
function heisenberg_run(obs; min_abs_coeff)
    psum = PauliSum(obs)
    expval, w_total, w_ident = zeros(n_max + 1), zeros(n_max + 1), zeros(n_max + 1)
    nterms = zeros(Int, n_max + 1)
    for n in 0:n_max
        expval[n+1] = overlapwithplus(psum)
        w_total[n+1] = sum(abs2, coefficients(psum); init = 0.0)
        w_ident[n+1] = abs2(getcoeff(psum, identity_str))
        nterms[n+1] = length(psum)
        n < n_max && (psum = propagate(collision_round, psum; min_abs_coeff))
    end
    return (; expval, w_total, w_ident, nterms)
end

exact = heisenberg_run(observable; min_abs_coeff = 0.0)
trunc = [heisenberg_run(observable; min_abs_coeff = tol) for tol in tols]

println("$obs_name, collisions on qubit $partner:  <O>_$n_max exact = $(exact.expval[end]),  max $(maximum(exact.nterms)) Pauli strings")
for (tol, t) in zip(tols, trunc)
    rel = abs(t.expval[end] - exact.expval[end]) / abs(exact.expval[end])
    println("  |c| ≥ $tol:  <O>_$n_max = $(t.expval[end]),  relative error $rel,  max $(maximum(t.nterms)) Pauli strings")
end

# --- figures ------------------------------------------------------------------
figdir = joinpath(@__DIR__, "..", "..", "testing", "figures")
ns = 0:n_max

# convergence to the identity (as fixed_tfim_identity_weight.png)
shown = 1:n_identity+1
pw1 = plot(ns[shown], [exact.w_total[shown] exact.w_ident[shown]],
    label = ["total" "identity"],
    ylabel = L"\sum c^2")
pw2 = plot(ns[shown], exact.w_ident[shown] ./ exact.w_total[shown],
    xlabel = "rounds n",
    ylabel = "identity fraction",
    legend = false)
pw = plot(pw1, pw2, layout = (2, 1), size = (640, 480), left_margin = 3Plots.mm,
          plot_title = "$obs_name, collisions on qubit $partner")
savefig(pw, joinpath(figdir, "identity_weight_$obs_name.png"))
display(pw)

# truncation: number of Pauli strings and relative error of <O>_n
pc = plot(ns, exact.nterms, ls = :dash, c = :black, label = "exact",
          xlabel = "rounds n", ylabel = L"\mathrm{Pauli\ strings\ in}\ O_n")
pe = plot(xlabel = "rounds n", yscale = :log10, legend = false,
          ylabel = L"|\langle O\rangle_n^{\mathrm{trunc}} - \langle O\rangle_n| / |\langle O\rangle_n|")
for (i, (tol, t)) in enumerate(zip(tols, trunc))
    plot!(pc, ns, t.nterms, c = i, label = latexstring("|c| \\geq 10^{$(round(Int, log10(tol)))}"))
    rel = abs.(t.expval .- exact.expval) ./ abs.(exact.expval)
    plot!(pe, ns, max.(rel, eps()), c = i, marker = :circle, ms = 2)    # exact zeros sit at machine precision
end
hline!(pe, [eps()], ls = :dot, c = :gray)
annotate!(pe, n_max, eps(), text("machine precision", 8, :gray, :right, :bottom, "Computer Modern"))
pt = plot(pc, pe, layout = (1, 2), size = (1100, 400), left_margin = 5Plots.mm, bottom_margin = 5Plots.mm,
          plot_title = "$obs_name, collisions on qubit $partner")
savefig(pt, joinpath(figdir, "truncation_$obs_name.png"))
display(pt)
