## Scope
Numerical half of a thesis on classically simulating repeated-interaction
(collision) models with Pauli propagation. In scope: Pauli propagation for
representative models, benchmarked against exact density-matrix simulation at
small n; truncation by Pauli weight vs coefficient size, measured by accuracy,
runtime and memory across system size, number of rounds and parameters;
thermalization / Gibbs-state preparation as test cases. Full text:
docs/scope.md. Flag work that doesn't serve this.

## Working agreement
- I own this code. You propose; I decide. Never pick a physics or numerics
  choice silently (picture, truncation, ancilla state, step size, observable,
  data layout). Ask first, give 2–3 options with trade-offs, then record my
  choice in docs/adr/.
- The main 
- Grill me using grill-me-with-docs before any new module, and whenever a choice comes up that isn't
  covered by an existing ADR.
- Small diffs only. After each one, explain what changed and why in a few
  lines, and point to the ADR it follows.
- Every result must have a check: an exact dense benchmark at small n, a
  known limit, or a truncation-convergence sweep.
- Use the terms in GLOSSARY.md. If a new term shows up, ask me to define it.