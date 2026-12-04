# Decision log

Short, dated entries: the choice, why, and what would reverse it. The main
design decisions are D1–D10 in `PLAN.md`; this file records changes and
findings along the way, newest last.

## 2026-11-03: Python 3.11–3.12 only
`sinter` (needed by the Tesseract and Relay-BP integrations) does not build on
Python 3.13 yet, so `pyproject.toml` requires `>=3.11,<3.13` and the setup
instructions use 3.12. Reverse when sinter ships 3.13 wheels.

## 2026-11-03: Circuits from tesseract-decoder, noise applied by us
All circuits come from the public tesseract-decoder testdata and are stored
noiseless; our noise models are applied on top. This keeps the circuit fixed
across noise models (uniform vs SI1000), so only the noise changes.
Reverse if: a circuit family we need isn't there (then generate it with Stim
and document the difference).

## 2026-11-03: SI1000 conventions differ between the reference circuit families
The tesseract-decoder surface-code circuits add `DEPOLARIZE1(p)` after every
measurement; the BB-code circuits don't, and they apply the data qubits' idle
noise before the final data readout. `noise.si1000(p, post_measure_depol=...)`
plus in-order noise insertion reproduces both families exactly;
`circuits.library.noise_model` picks the convention by code family.
Reverse if: we switch to a single SI1000 convention for all codes (then
results are no longer on the published circuits).

## 2026-11-03: Tesseract settings
The tutorial configuration (`pqlimit=10000`, 1 detector order) truncates the
search on BB codes: LER/shot 0.47 on [[72,12,6]], SI1000 p = 0.3%, versus 0.07
for Relay-BP. The wrapper therefore uses the paper's `tesseract-long-beam`
(default) and `tesseract-short-beam` presets.

## 2026-11-03: Tesseract anchors, Relay-BP sweeps
Measured single-threaded on [[72,12,6]], SI1000: Tesseract short-beam takes
~0.4 s/shot at p = 0.1% and ~18 s/shot at p = 0.3%; Relay-BP takes 0.02–0.1
s/shot. Running Tesseract on every BB cell is therefore out of reach, so
Relay-BP is the reference on every cell and Tesseract (long-beam) anchors a few
cells per BB code (`configs/grid.toml`). On the surface and color codes
Tesseract is fast enough to run everywhere.
Reverse if: we get enough CPU time (e.g. a cluster allocation) to run
Tesseract on every cell.

## 2026-11-03: BB circuit is translation-invariant
Every CZ layer of the BB circuits applies whole polynomial terms uniformly
around the torus (gate offsets constant modulo the lattice), so the noisy
circuit is invariant under torus translations and Cascade's weight sharing fits it.
To be turned into a unit test in Phase 4.

## 2026-11-03: Plan revised after critique
The first draft of `PLAN.md` was reviewed and revised (its section 8 lists the
changes): pilots moved to where the models exist, G1 loosened to 2× of
Tesseract, fairness and transfer metric made precise, reproducibility rule
(D10) added, buffer added to the timeline.

## 2026-11-04: Color code added to the core grid
Re-reading the advisor's notes: he suggested taking Cascade to other public
circuits (the color code) to test how it generalizes, since it has only been
shown on surface and BB codes. Added the triangular color code (superdense
cycle, d = 3, 5, 7) from the same tesseract-decoder testdata. SI1000 reproduces
its references exactly with either measurement convention; we use the
surface-code convention. The color code sits ahead of the Gross code in the
cut order. Early timing (d = 5, SI1000, p = 0.2%): Tesseract ~0.1 s/shot and
clearly more accurate than Relay-BP (3 vs 10 failures in 300 shots), so
Tesseract is the meaningful reference on this code.
Reverse if: adapting Cascade to the hexagonal lattice turns out to need a
redesign rather than the D8 neighbour-table convolution.

## 2026-11-06: Cascade ablations added as an optional extension
The advisor said that with more time he would study which parts of Cascade
matter. Added as optional extension 2 in `PLAN.md` (after the small
transformer), not in the core grid, because the core grid already uses the
budget.

## 2026-11-06: README rewritten as a plain-language overview
The README now explains the project, scope, repo contents and next steps in
plain language, plus setup instructions. Technical detail lives in `PLAN.md`.

## 2026-11-20: Repo cleanup
The `.gitignore` was lost when the project folder was copied, so build junk
(`__pycache__/`, `ndbench.egg-info/`) had been committed. Restored the
`.gitignore` and removed the junk from git.

## 2026-11-20: Cascade (surface code) built; design choices
- **Optimizer: AdamW for every neural decoder**, not the paper's Muon + Lion.
  Same optimizer for every model is part of the fairness rules (D6). Reverse
  if: Cascade lands far from the paper's accuracy and Muon is a plausible
  cause (then test Muon for *all* models).
- **Check-type input channels.** A convolution applies the same rule
  everywhere, so it can't tell X checks from Z checks unless told. Two fixed
  input channels mark them.
- **Readout:** 2 x 2 convolution from check pixels to data qubits, average over
  time, then average over the logical observable's data qubits, then a 2-layer
  MLP, following the paper's description.
- **EMA warm-up:** the averaged weights start from the random initial weights;
  with a fixed decay they dominate short runs (found in the first test run:
  validation error stuck at the starting value). The decay now ramps up as
  (1 + n) / (10 + n), the standard fix.
- **Not yet added (needed for GPU runs):** sampling in worker processes, bf16,
  the paper's short low-p curriculum.

## 2026-11-20: Training made GPU-ready
Rented GPUs (especially cheap "spot" ones) can stop mid-run, so training saves
its full state to `latest.pt` every 1,000 steps and rerunning the same command
continues from it. Training shots come in seeded blocks, so a resumed run sees
exactly the shots an uninterrupted run would have (tested: identical weights).
Shots are generated by CPU worker processes, started with `spawn` (fork can
freeze under PyTorch's threads); the order is the same for any number of
workers (tested). bf16 on CUDA; the paper's low-p curriculum is available as
`--curriculum 0.02`.

## 2026-11-20: Tesseract on surface d = 7 deferred to a bigger CPU machine
Tesseract long-beam on surface d = 5 takes 2–50 ms per shot depending on p; on
d = 7 the first timing didn't finish in 10 minutes on the 2-core container.
d = 5 reference results are done; d = 7 Tesseract runs when a many-core
machine (cluster or rented CPU box) is available. PyMatching covers d = 7 now.

## 2026-11-20: Training noise level must be calibrated for uniform noise too
Reference results (`docs/results/2026-11-20_reference_surface.md`): under our
uniform noise, PyMatching gets *worse* from d = 5 to d = 7 at p = 0.5%, i.e.
0.5% is above threshold. Our uniform model is harsher than the paper's, so the
paper's p_train = 0.7% likely sits above threshold. The first GPU session
calibrates p_train ∈ {0.3%, 0.5%, 0.7%} on d = 5 (scored on identical test
shots) before the learning-rate runs. Tuning budget stays at 5–6 short runs.

## 2026-11-20: Never use Apple's GPU (MPS) automatically
On a MacBook, `device="auto"` picked Apple's GPU and training crashed the whole
process (`NSInvalidArgumentException ... MPSNDArray arrayViewWithShape`), a
PyTorch/macOS incompatibility in 3D convolutions that Python can't catch.
"auto" now means: NVIDIA GPU if present, else CPU. Small laptop runs are fine
on the CPU, and real training runs on rented NVIDIA GPUs. `--device mps` still
works for anyone who wants to try it.

## 2026-12-04: Train at p = 0.5% (uniform noise, surface code)
Three short d = 5 runs trained at 0.3%, 0.5% and 0.7%, scored on the same
200,000 test shots at p = 0.3%: 0.5% wins (5,082 vs 5,220 and 5,297 errors).
See `docs/results/2026-12-04_cascade_d5_training_noise.md`. Used for all long
uniform-noise surface runs. Reverse if: the learning-rate step changes the
ranking (unlikely; then rerun this comparison at the new learning rate).

## 2026-12-04: Training loop sped up
The first GPU runs trained at ~7,200 shots/s, half the 13,800/s of the speed
test. Causes: reading the loss every step (`loss.item()`) made the CPU wait
for the GPU, so batch preparation and training never overlapped; the weight
average was updated one tensor at a time (~100 small GPU operations per
step); batches were copied from non-pinned memory. Fixed: loss summed on the
GPU and read only when logging, batched (`foreach`) EMA update (tested equal
to the old one), pinned memory, cuDNN autotuning. Not measurable here (no
GPU); check `samples_per_s` in the next run's log.

## 2026-12-04: One script runs the rest of Phase 2
`scripts/run_surface_phase2.sh` runs the learning-rate step, picks the best
rate on identical test shots (`scripts/pick_best.py`), runs the four long
uniform-noise runs (d5 seeds 0–2, d7 seed 0) and scores them against
PyMatching, unattended. Rerunning skips finished runs and resumes interrupted
ones. Dry-run end to end on a CPU with tiny settings before use.

## 2026-12-04: Idle GPU time is the main budget risk
The first session left the L4 running idle overnight (~$20 of $188). Training
itself is cheap (~$2 per d = 5 run, ~$6 per d = 7 run). The runbook and the
queue script now end with an explicit "stop the machine" step.
