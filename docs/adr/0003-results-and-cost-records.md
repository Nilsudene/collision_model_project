# Results: trajectories, cost records, JLD2, no stored observables

Each **Run** or exact computation writes one JLD2 file to `results/` (git-ignored), holding the **Trajectory** (expectation values only), a separate cost record, all model, **Truncation** and splitting parameters, and the git commit hash. The cost record holds, every **Round**, the number of Pauli strings, the **Weight distribution** and the **Support profile** (the light cone), and at checkpoints the wall time and peak memory: the efficiency measures the scope asks for, kept apart from the physics.

The propagated observable O_n is held in memory once, replaced each **Round**, and never saved: it is the expensive object, and everything wanted from it is extracted as it passes. Exact **Trajectories** cover every **Round**, since ⟨O⟩_n is almost free once O_n exists; checkpoints are the **Rounds** written to disk and the **Rounds** evaluated in history mode (see 0002).

A JLD2 dataset can be written only once and cannot grow, so each checkpoint is written as its own new datasets (e.g. `checkpoint_0400/expval`, covering the **Rounds** since the previous checkpoint), added to the open run file. Everything is stored as plain arrays, numbers and strings, never custom structs, so the files stay readable from h5py and survive changes to the Julia types.

## Considered Options

- **Plain HDF5 (HDF5.jl)**: would allow one extendible dataset that grows during a run; not needed, since per-checkpoint datasets give the same on-disk progress. JLD2 is HDF5 underneath and stays readable from other tools.
- **Write once at the end of a run**: simplest, but a run killed before the end (e.g. by a cluster job's wall-time limit) leaves nothing.
- **CSV plus a parameter file**: rejected; awkward for the per-**Round** matrices (**Weight distribution**, **Support profile**).
