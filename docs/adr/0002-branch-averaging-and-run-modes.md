# Exact branch averaging first, sampled runs later

The pipeline first computes **Trajectories** by averaging over all **Branches** exactly in every **Round**, Φ†(O) = Σ_b p_b Φ_b†(O), with continuous random variables (the **Bath** frequency) discretised into quadrature nodes that count as **Branches**. This keeps **Truncation** (and **Splitting error**) as the only error sources, which the accuracy comparisons need. Observables are propagated one **Round** at a time, O_{n+1} = Φ†(O_n), so a **Trajectory** to n_max costs n_max **Rounds**, not O(n_max²).

The incremental step O_n → O_{n+1} is valid only for time-homogeneous **Rounds** (the same **Branch** distribution every **Round**); time-dependent models are out of scope.

## Deferred: sampled runs

Two modes for **Runs**, to add after exact averaging, so that statistical noise can be studied:

- **Marginal mode**: the same incremental step with a freshly drawn **Branch** each **Round**. In the Heisenberg picture the new **Round** lands at the earliest time, so each ⟨O⟩_n is a correctly distributed sample and means and error bars are right, but one **Run**'s values at different n do not come from one history. Never plot a single marginal-mode **Run** as if it were one.
- **History mode**: one fixed **Branch** sequence, propagated from scratch to each checkpoint n_k, at a cost of Σ_k n_k **Rounds**. This gives true single-history **Runs**, and checkpoints are what makes it affordable.

## Considered Options

- **Monte Carlo only**: rejected as the default because it adds statistical error on top of the **Truncation** error being studied.
- **Rebuilding the whole circuit for each n** (as `cm_testing.jl` did): rejected, O(n²) cost.
