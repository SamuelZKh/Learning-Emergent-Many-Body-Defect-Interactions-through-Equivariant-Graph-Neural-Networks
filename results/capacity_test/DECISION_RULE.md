# Capacity vs many-body test — pre-registered decision rule

Written 2026-10-29, BEFORE any training, scoring or simulation for this test.
This file is not edited after it is hashed. Its sha256 is stored next to it in
`DECISION_RULE.sha256` and repeated in REPORT.md and verdict.json. Departures
are listed in `DEVIATIONS.md`, never written back here.

Continues `results/pairwise_test/` (rule sha256 `b9c725e8…`). Every convention
of that test not changed below is reused exactly: data split, loss, optimiser and
schedule, shared mobility p̄, ReactiveC, re-simulation rules (its §1), metrics (§3),
paired seed bootstrap (§4) and the per-metric outcome rule (§5).

## 0. Question

The full MACE-2D (c) beats the two-body MACE-2D (b) on species composition and
g(r) in re-simulation. Is that because c has many-body terms, or because it has
more capacity?

## 1. Variants

C = channels, n_r = Bessel radial functions, H = hidden width of the radial MLP
(new flag `radial_hidden`; H = C is the existing architecture). "Params" counts
every trainable GNN parameter (the 3 frozen mobility exponents excluded);
"effective" counts only parameters that can receive a gradient (reported, not
used by the rule).

| ID | family | layers | correlation | readout | C | n_r | H | params | effective |
|---|---|---|---|---|---|---|---|---|---|
| TB-3.6k | two-body | 1 | 1 | receiver-only (`--two_body`) | 16 | 8 | 16 | 3,552 | 1,664 |
| TB-8k | two-body | 1 | 1 | receiver-only | 24 | 12 | 32 | 8,040 | 3,864 |
| TB-16k | two-body | 1 | 1 | receiver-only | 32 | 16 | 80 | 15,952 | 8,592 |
| TB-32k | two-body | 1 | 1 | receiver-only | 48 | 16 | 88 | 32,152 | 15,736 |
| 1L-3B | many-body | 1 | 2 | gated (LayerNorm) | 16 | 8 | 16 | 4,352 | 2,768 |
| 2L-2B | many-body | 2 | 1 | gated | 16 | 8 | 16 | 6,528 | 4,944 |
| c-small | many-body | 2 | 2 | gated | 10 | 8 | 10 | 3,360 | 2,630 |
| c | many-body | 2 | 2 | gated | 16 | 8 | 16 | 8,064 | 6,224 |
| D-8k | two-body, distilled | as TB-8k | | | | | | 8,040 | 3,864 |
| D-32k | two-body, distilled | as TB-32k | | | | | | 32,152 | 15,736 |

- Every variant has 3 copies, k = 0, 1, 2, with train seed 8000 + 10·v + k, where
  v = 1…10 in the table order (TB-3.6k = 1 … D-32k = 10).
- The gated readout sees the LayerNorm'd neighbour sum, so it is itself many-body:
  1L-3B and 2L-2B are many-body even apart from correlation 2 / the second layer.
- **Two-body family** (for §6) = TB-3.6k, TB-8k, TB-16k, TB-32k (trained on data).
  **Distilled** = D-8k, D-32k. **Many-body** = 1L-3B, 2L-2B, c-small, c.
- **Reference (not in the verdict):** the pairwise-test models, b0/b1
  (`results/pairwise_test/active/models/twobody/replica_{0,1}`) and c0/c1
  (`scratch/conc_dx01/joint_v19_sign/none/replica_{0,1}`). They were warm-started
  from `pretrained_gnn2_conc_v2.pkl`, and c0/c1 learned their own mobility.

## 2. Training recipe R (identical for every new copy)

- The exact command line of the pairwise-test b (`submit_pairwise_train.slurm`,
  MODE=active), with:
  - `--pretrained_model` removed: every copy starts from random weights (the
    warm-start file only fits C = 16, n_r = 8 shapes). `--zero_readout` stays, so
    every copy starts at F ≡ 0, as before.
  - the architecture flags of §1 (`--hidden_channels --n_radial --radial_hidden
    --n_interactions --correlation`, `--two_body` for TB/D), and the seed of §1.
- Unchanged: 12 training ζ (ζ = 17 never seen), seeds 1–4 train / seed_5 validation
  and checkpoint selection, species-balanced Huber δ = 10, 40 epochs, AdamW
  warmup-cosine, EMA, batch 8, cutoff 20, k = 48, frozen p̄ via
  `--init_baseline_from results/pairwise_test/active/shared_mobility_init.pkl`.
- Training precision: the trainer's default (TF32 on GPU), as for b0/b1/c0/c1.
- **Distilled (D) only:** `--distill_from` the three c copies. On every frame
  (train and validation) the target becomes
  v_teach = μ̄_{s_i}(t) · mean_k F_{c,k}(log_t = None), i.e. the c copies' mean at
  μ = 1 times the frozen shared mobility. Frames, weights (deaths, > 1 cell jumps:
  weight 0 as for data) and normalisation are unchanged.
- A copy whose best validation loss is NaN or above the zero-velocity loss (1.134)
  is retrained once with seed + 100 (logged). No copy is dropped or replaced for any
  other reason.

**Numerics.** Every evaluation, T2 computation, additivity check and simulation
runs with `JAX_DEFAULT_MATMUL_PRECISION=highest` (full float32).

## 3. One-step held-out loss (T1, T3, T4)

- **Frames:** all held-out frames of the trainer (seed_5, the 12 training ζ,
  `train_start_index` to the end), with the trainer's targets and weights (as in
  `results/pairwise_test/active/kernels/samples/zeta*_seed5.npz`).
- **Frame loss:** the training metric: per frame, the mean over the 3 species of
  Σ_i w_i·Huber_10(|v̂_i − y_i| / f_std) / max(Σ_i w_i, 1), with f_std the
  checkpoints' single force scale.
- **Model loss:** the mean frame loss over all held-out frames. Each model uses its
  own mobility (new copies: p̄; c0/c1: learned). **Variant loss:** the mean over its
  copies.
- **Scorer check:** before use, the scorer must reproduce the per-frame losses of
  the trainer's `--eval_from` for c0 to ≤ 1e-5 absolute.
- **Paired block bootstrap:** within each ζ, contiguous blocks of 30 frames (the
  last block may be shorter); ⌈n/30⌉ blocks are drawn with replacement per ζ;
  B = 2000; `numpy.random.default_rng(20261029)`. The same block draws are used for
  every model. 95% CI = 2.5/97.5 percentiles. Block lengths 10 and 100 are reported
  as a sensitivity check only.
- These intervals cover frame sampling, not training variance; per-copy values are
  always shown next to the copy mean.

**T1 (pairwise ceiling, descriptive).** The a-data kernels
(`results/pairwise_test/active/kernels/data_kernels.npz`, sha256 `ef2f69f7…`):
v_i = μ̄_{s_i}(t) Σ_j F[a(i)←b(j)](r_ij) ê_ij, scored as above on the held-out
frames, and also on their own training frames (seeds 1–4). Compared with b0/b1,
c0/c1 and the §1 variants: losses and paired differences with CIs.

## 4. Many-body content (T2, descriptive)

- **Models:** c0, c1 first; after training, the c copies, c-small, 1L-3B, 2L-2B.
  b0 is the negative control: its value is the numerical floor.
- **Frames:** every 10th held-out frame (seed_5, 12 training ζ).
- **Receivers:** every live defect i. Neighbours N(i) = live defects within the
  cutoff, r_ij < 20 cells (minimum image).
- Removing a defect masks the node (`node_mask`). All other positions, species, c
  and ζ are unchanged. The velocity is evaluated at μ = 1 (the ratio does not depend
  on μ).
- **Main quantity:**
  - S_i = Σ_{j<k ∈ N(i)} Δ_ijk, with
    Δ_ijk = v_i(all) − v_i(all\j) − v_i(all\k) + v_i(all\{j,k});
  - M_i = |S_i| / |v_i(all)|.
- **Second quantity:** the full non-pairwise remainder
  R_i = v_i(all) − Σ_{j∈N(i)} v_i({i, j}). It also catches two-hop and higher terms.
- **Copy mean:** vectors are averaged over copies before taking norms; per-copy
  values are reported as well.
- **Bins:**
  - species;
  - nearest-neighbour distance [0, 2, 3, 4, 6, 8, 12, ∞) cells;
  - |N(i)|: 2, 3–5, 6–10, 11–20, > 20;
  - t: [0, 35), [35, 60), [60, 100), [100, 170), [170, 300] (windows start at t ≥ 17.1);
  - ζ.
- **Per bin:**
  - median and interquartile range of M_i over receivers with |N(i)| ≥ 2;
  - pooled Σ|S_i| / Σ|v_i| over all receivers;
  - the same two statistics for |R_i|.
- Also reported: |Δ_ijk| aggregated by max(r_ij, r_ik), and b0's one-step loss
  excess over c0/c1 in the same species × nearest-neighbour bins.
- **Cost control:** if the measured cost exceeds 3 GPU-h per model, every 20th frame
  is used instead (logged).

## 5. Re-simulation (T3, T4)

- Pairwise-test rule §1, unchanged:
  - 13 ζ × seeds 1–5, from frame 116 to 997, explicit Euler with h = 1 frame;
  - annihilation and merge radii as before;
  - mobility μ̄ (every model evaluated at μ = 1 and multiplied by μ̄);
  - ReactiveC;
  - noise ON and OFF with the existing diffusivity file.
- **Each copy is simulated alone.** The noise generator is seeded as before by crc32
  of (ζ, seed, label), with label `cap_<ID>_copy<k>`.
- **Metrics:** pairwise-test §3, unchanged: E_end, E_end per species, E_early,
  E_rate, E_α, E_g,opp, E_g,like, each the median over 13 ζ.
- **Copy metric:** E_{X,k} is the metric of copy k of variant X. **Variant metric:**
  E_X = mean_k E_{X,k}.
- **Bootstrap:** the pairwise-test §4 draws (B = 2000,
  `default_rng(20261029)`, seeds resampled per ζ). The same draws are used for every
  copy, variant and noise setting. In each replicate E_X is the mean over copies;
  95% CI = percentiles.
- **Outcome of X against a reference Y** (pairwise-test §5):
  - floors: 0.05 for E_end-type metrics, 0.03 for E_α, 0.02 for E_g;
  - T = max(2 E_Y, E_Y + floor);
  - PASS if E_X ≤ T;
  - FAIL if E_X > T and CI_lo(E_X) > CI_hi(E_Y);
  - otherwise AMBIGUOUS. NaN → n/a.
  - Unless stated otherwise, Y = c (the copy mean of §1's c).
- **Decisive metrics:** m ∈ {E_end,out (E_end_s0), E_g,opp, E_g,like}, noise ON.

## 6. Verdict

The verdict is evaluated at variant level (copy means).

**MANY-BODY** if all three hold:

1. **Plateau and gap.**
   - Δ = L(TB-16k) − L(TB-32k) is smaller than the width of Δ's own 95% paired
     interval. Δ ≤ 0 counts as a plateau.
   - Let TB* be the two-body variant with the lowest held-out loss. The 95%
     intervals of L(TB*) and L(c), from the same draws, do not overlap, and L(c) is
     lower.
2. **Capacity-matched win.** For each decisive metric m:
   - X*_m = the two-body variant with the lowest E_m;
   - the outcome of X*_m against Y = c-small is FAIL.

   All three metrics are required.
3. **Distillation fails.** D-8k and D-32k are each FAIL (against c) on all three
   decisive metrics. AMBIGUOUS is not a fail.

**CAPACITY** if any of TB-8k, TB-16k, TB-32k, D-8k, D-32k is PASS (against c) on all
three decisive metrics. The report states whether the passing variant was trained
on data or distilled. A distilled-only pass means that a pair law can express c's
dynamics but training on the data did not find it.

**Order:**
- If both MANY-BODY and CAPACITY hold → **AMBIGUOUS (conflict)**.
- Else MANY-BODY → **MANY-BODY**.
- Else CAPACITY → **CAPACITY**.
- Else → **AMBIGUOUS**, listing which conditions failed.

**Qualifiers** (they never change the verdict):
- The same verdict with noise OFF; if it differs → "noise-dependent".
- "reference does not reproduce coarsening" if E_end(c, noise ON) > 0.15.
- Any check of §7 that fails.

## 7. Checks

- **Pair additivity** of every TB and D copy, on the rollout initial frames of
  ζ = 10/30/50, seed_5, all receivers:
  max_i |F_i − Σ_j F_i({i,j})| / Σ_j |F_i({i,j})| < 1e-5 in full float32.
  - A failure is rechecked on CPU.
  - If it still fails, the copy is reported and its variant is excluded from the
    two-body family.
- **Parameter counts:** the §1 counts are confirmed from the built models.
- **Scorer:** reproduces `--eval_from` (§3).
- **Unit tests:** the new flags' defaults leave b0, c0 and the existing tests
  bit-identical.

## 8. Reported but not used for the verdict

- Per-copy losses and rollout metrics; per-ζ values.
- One-step losses and per-copy rollouts of b0/b1/c0/c1 (the warm-start / learned-μ
  recipe effect).
- T1, T2 and the T4 fit to c on held-out frames:
  - Huber loss against v_teach;
  - relative L2 error per species;
  - loss on the real targets;
  - the same fit statistics for the data-trained TB-8k and TB-32k.
- Block-length sensitivity.
- Effective parameter counts.
