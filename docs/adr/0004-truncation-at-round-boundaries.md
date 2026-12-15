# Truncation rules act at round boundaries, with a logged memory guard inside the round

The **Truncation** rule under study is applied to O_n once per **Round**, after the **Ancilla** reset and trace-out. This matches the analysis of degree-truncated propagation for open systems (Facelli et al., arXiv:2610.06769), where truncation follows a full step that includes the dissipation: unitary gates inside a **Round** can raise the **Weight**, and only the **Dissipation** contracts the weighted norm that bounds the truncation error, so cutting strings mid-**Round** falls outside those bounds. Inside the **Round** a loose **Memory guard** (coefficient size and a generous **Weight** cap) runs after every gate to bound peak memory; the squared-coefficient mass it drops is logged in the cost record each **Round**, so its error is not mistaken for the rule's.

**Weight** always counts system qubits only. PauliPropagation.jl's `max_weight` counts every qubit, including the **Ancilla**, so the guard uses `customtruncfunc` and the rules are a filter on O_n. Truncation parameters are always passed explicitly (the package defaults to `min_abs_coeff = 1e-10`); the **Exact reference** uses `min_abs_coeff = 0`.

Rules to compare: a hard **Weight** cutoff (the paper's 𝖳_ℓ) and coefficient size.

## Considered Options

- **Truncation after every gate only** (`max_weight`/`min_abs_coeff` inside `propagate`): cheapest peak memory, but not covered by the round-wise error analysis. Kept as a strategy to compare, where the **Memory guard** is the rule.
- **Round boundaries without a guard**: matches the analysis exactly, but peak memory inside a long **Collision** (e.g. 30 splitting steps in the thermal-bath model) is unbounded.
- **`max_weight + 1`**: only approximately the system-only **Weight**.
