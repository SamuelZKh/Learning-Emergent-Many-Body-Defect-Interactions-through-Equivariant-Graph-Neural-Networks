# Yurke XY: pair forces + mean-field mobility vs many-body. Pre-registered decision rule

Written 2026-10-29, BEFORE any training, kernel fit or simulation of this test. This file is
not edited after it is hashed. Its sha256 is in `DECISION_RULE.sha256` and is repeated in
REPORT.md. Departures are logged in `DEVIATIONS.md`, never written back here.

This is the passive control for the active-fluid test (`results/pairwise_test/`). Thresholds,
outcome logic and the bootstrap follow that test unless stated otherwise.

## 0. Question and variants

Yurke et al. (PRE 47, 1525, 1993) attribute the logarithmic correction to coarsening to a
mean-field mobility μ ∝ 1/ln(R/R_c), with R set by the vortex spacing. The hypothesis under
test: **a central pair force plus a density- or time-dependent mobility reproduces Yurke
coarsening.**

| label | velocity law v_i | copies |
|---|---|---|
| **c** | full MACE-2D (existing Yurke recipe: k = 64 soft-k-NN graph, 2 layers, correlation 2), retrained on v2 targets (§2) | 3 |
| **b0** | two-body MACE-2D (`two_body=True`, 1 layer, correlation 1), full neighbour sum to r_c = 480, μ ≡ 1 | 2 |
| **b-t** | b0 form × μ(t), learned jointly | 2 |
| **b-ρ** | b0 form × μ(ρ), ρ = N_frame/L², learned jointly | 2 |
| **a-data** | central piecewise-linear kernels per spacing band, fitted to measured velocities | – |
| **a-GNN** | same form, fitted to c's copy-mean predictions | – |
| a-data-z, a-GNN-z | as a, with like-charge kernels set to 0 below the first node with ≥ 50 pairs (sensitivity only, outside the verdict) | – |
| ref-pairtable, ref-coulomb | existing laws (summed isolated-pair table of the v1 network; Coulomb A/r, A = 0.0537) on the existing soft-k-NN graph, re-simulated unchanged so they get the same metrics (reference only, outside the verdict) | – |

Notes:
- b0, b-t and b-ρ are strictly pair-additive and central: F_i = Σ_j φ_{q_i q_j}(r_ij) r̂_ij,
  with any tangential part kept if present. (c)'s soft-k-NN graph is rank-dependent, so it is
  not pair-additive and cannot be used for b.
- The reference arms' range follows the local spacing (soft k-NN), so they are not strict pair
  laws. They are reported as references only.
- For noise-off runs, a global μ(t) or μ(ρ) only re-times b0-type dynamics. Count and Fig. 4
  metrics then test the clock; g(r) at matched N tests the configurations.

## 1. Shared simulation rules (identical for every variant)

| item | rule |
|---|---|
| system | L = 1024, periodic, lattice units, time in iterations |
| initial conditions | held-out seeds 100–129: detections (positions, charges) of `scratch/xy_yurke/data/coarsen_L1024/seed_<s>/frames.npz` at the frame k0 = argmin_k \|t_k − 100\| |
| records | at the field's frame times t_k, k ≥ k0, t_k ≤ 1e5 |
| step | x ← x + h v + √(2 D_d h) ξ, per component |
| h | h = max(0.25, min(0.01 t, 0.1 · min_i d_nn,i/\|v_i\|)), then h ≤ max(0.25, t_next_record − t) |
| D_d | 5.0762e-4 l.u.²/iteration (`scratch/xy_yurke/sims/prep.json`), noise ON; 0 for noise OFF |
| RNG | default_rng(1000 + seed), the same stream for every arm |
| annihilation | after each step, opposite-charge pairs with r < r_a = 1.0 are removed, closest first, each vortex at most once |
| saved | counts at every record; positions at every record with t ≥ 1e4, and at t = 1e3 |
| precision | float32 with full-precision matmuls (`JAX_DEFAULT_MATMUL_PRECISION=highest`, no TF32) for all training and simulation |
| copies | the verdict uses the copy-mean law (velocities averaged over copies); each copy is also simulated alone and reported |
| noise | every variant and copy is run with noise ON and noise OFF on all 30 seeds |

**Isolated-pair diagnostic (outside the verdict):**
- L = 512. +1 at (L/2 + 50, L/2) and −1 at (L/2 − 50, L/2), i.e. D0 = 100.
- h = clip(0.1 D / max_i |v_i|, 0.05, 50).
- Stop at D < r_a or t = 2e6.
- 20 noise-ON runs (default_rng(5000 + i)) and 1 noise-OFF run per variant.
- Inputs outside a variant's range are clamped:
  - b-t uses the sim clock (t from 0), held at its end knots;
  - b-ρ uses ρ = 2/512², held at its end knot;
  - a uses a = 512/√2, i.e. the outermost band.
- Compared with the field pair runs 200–219 (`scratch/xy_yurke/data/pair_L512`).

## 2. Training data, models and kernels

**Data (v2 targets, removing the v1 survivorship bias, xy_test/yurke/README.md "v2").**
- Seeds 0–35 regenerated with `generate_yurke_data.py --lag_ladder` (lag_a 0.25, lag_min 2;
  same model, schedule and detection as v1) into `scratch/xy_yurke/data/coarsen_L1024_pw`.
- Split: seeds 0–31 train, 32–35 validation. Test seeds 100–129 and pair seeds 200–219 are
  unchanged and never trained on.
- The trainer weights each target by lag/δ_ref. For v1 data this reduces exactly to the v1
  weighting.

**c.** `xy_test/yurke/train_yurke_gnn.py --data_dir <v2> --steps 60000`, seeds 0, 1, 2. All
other settings are the existing defaults:
- k = 64 with knn_soft_start 0.6; cutoff 480 with envelope from 360; logrbf on [ln 0.5, ln 480];
  l_max 2, C 16, 2 interactions, correlation 2, edge_lowr 1.0.
- Huber δ = 10, species-balanced, lag/δ_ref weights.
- Charge-swap augmentation and 0.1 l.u. position noise.
- AdamW, lr 3e-4, warmup-cosine, wd 1e-3, clip 2.
- Node budget 4096, cap 2048 with interior crops, best validation checkpoint.

**b0, b-t, b-ρ.** The identical data split, sampling (buckets, crops, interior loss masks),
loss, weights, augmentation, optimiser, schedule, steps (60000) and validation as c. The
differences are:
- The model is `two_body=True`, `n_interactions=1`, `correlation=1`, no k-NN
  (`max_neighbors=None`, `knn_soft_start=None`). Other hyperparameters are as c.
- Forces on the loss receivers are summed over **all** vortices of the full frame within
  r_c = 480, not only the crop.
- Evaluation is exact by pair-additivity: per step, the network is evaluated on 2-vortex
  configurations at G = 4096 radii, log-spaced on [0.25, 480], for the 4 charge classes. That
  gives the radial and tangential coefficients A, B(r).
- Each pair contributes A u_ij + B u⊥_ij, by linear interpolation in ln r (r < 0.25 clamped).
  Here u_ij is the unit vector from i to j and u⊥ is u rotated by +90°.
- Copy seeds are 0 and 1.

**Mobility (b-t, b-ρ).**
- Eight knots: t_k = exp(linspace(ln 80, ln 1e5, 8)); ρ_k = exp(linspace(ln 1.335e-5, ln 1.1932e-2, 8)).
  The ρ range is N = 14…12512 in L².
- Values μ_k = exp(m_k − mean_k m_k). For μ(t): m_0 = 0 and m_k = m_{k−1} − θ_k², so μ is
  non-increasing in t. For μ(ρ), over ascending ρ: m_k = m_{k−1} + θ_k², so μ is non-decreasing
  in ρ.
- Initial θ_k = 0.1. θ is part of the network parameters (same optimiser, including weight decay).
- μ(x) is piecewise-linear in ln x between knots and held at the end values outside.
- For b-t, x is the frame time t_k; for b-ρ, x is N_frame/L² of the full frame.

**Two-body checks (before any b simulation).**
- Additivity: |F_i − Σ_j F_ij| / Σ_j |F_ij| < 1e-5 for every receiver, for each b copy.
  - F_i is the full-graph network output on real configurations: full validation frames with
    N ≤ 1500, and for earlier frames all vortices within a disc of radius chosen so N ≤ 1500.
  - F_ij is the network on the isolated pair (i, j).
  - Frames are from validation seeds 32–35 at t ≈ 100, 300, 1e3, 1e4, 1e5.
- Grid accuracy: the grid sum vs the full-graph output, max relative error < 1e-4.
- A copy that fails is not simulated until fixed, and the fix is logged in DEVIATIONS.md.

**Kernels (a-data, a-GNN).**
- Form: v_i = Σ_{j: r_ij < 480} F_{s_i←s_j}(r_ij; a) ê_ij, where ê_ij is the unit vector from
  j to i and F > 0 means repulsion.
- 4 directed classes (+←+, +←−, −←+, −←−). Hats on nodes 0.5, 1.0, …, 480 (960 nodes),
  with r clipped to [0.5, 480].
- Six spacing bands, equal in ln a = ln(L/√N_frame) between a = 9.15 and 273.7. Edges are about
  9.15, 16.1, 28.3, 50.0, 88.3, 155.5, 273.7. Frames outside go to the nearest band.
- Fitted separately per band and per receiver charge, by weighted least squares on pooled
  normal equations.
  - Ridge: 1e-6 × the mean diagonal.
  - Columns with diagonal < 1e-9 × the max diagonal are unfitted (NaN).
  - NaN nodes are filled as in the active test (`scripts/pairwise_test/common.py:fill_kernel`):
    linear interpolation inside, constant below the first valid node, 0 beyond the last.
- **a-data:** training seeds 0–31, frames t ∈ [80, 1e5], receivers with w > 0, v2 targets,
  row weight = lag.
- **a-GNN:** validation seeds 32–35, frames t ∈ [80, 1e5], all vortices, target = c's
  copy-mean prediction, weight 1.
- In simulation the kernel is interpolated linearly in ln a between band centres
  √(edge_lo · edge_hi) at the current a = L/√N, and held outside.
- **Sensitivity (z):** in each band, the ++ and −− kernels are set to 0 for nodes below the
  first node with n_k ≥ 50. Here n_k is the number of like-charge receiver–sender pairs in that
  band's fit data with |r − r_k| < 0.25.

## 3. Metrics (noise ON and OFF, per variant and per copy)

N̄_X(t) is the mean count over the seeds of a bootstrap sample, at the record times. The
field's N̄ uses the same seeds (`count_cool` of the field frames).

| metric | definition |
|---|---|
| **E_N** (PRIMARY) | median over records with t ∈ [1e2, 1e5] of \|ln N̄_X(t)/N̄_field(t)\| |
| E_ν,mid, E_ν,late | \|ν_X − ν_field\|, with ν = −slope of ln N̄ vs ln t (least squares) over records in [1e3, 1e4] and [1e4, 1e5] |
| K, R_c | Eq. (13) fit, free ρ_c and K (`analyse_yurke_scaling.fit_eq13`) on N̄ over records t ∈ [t_k0, 1e5] with N̄ ≤ 1e4; R_c = √(L²/ρ_c) |
| S4 (Fig. 4 slope) | log–log least-squares slope of y = −(dN̄/dt)/N̄² against N̄. The derivative is the 5-point local regression (`eq14_points`), same records and N̄ ≤ 1e4 |
| E_g,opp, E_g,like | mean over bins of \|g_X − g_field\| |

E_g details:
- g is computed over x = r√N/L in 0.1-wide bins on [0, 2.5). It is pooled over records with
  t ∈ [1e4, 1e5] and over the seeds of the sample, as histograms over ideal-gas expectations
  (npairs × π(x_hi² − x_lo²)/N).
- In each frame only bins with x_hi · L/√N ≤ L/2 count.
- Opposite = +−; like = ++ and −− pooled.
- Bins where either g is undefined are skipped.

## 4. Uncertainty

- Paired seed bootstrap, B = 2000, numpy default_rng(20261030). Each replicate resamples the 30
  test seeds with replacement.
- The same indices are used for the field and every variant, copy and noise setting. Each
  metric is recomputed in every replicate.
- Point estimate: the full sample. 95% interval: the 2.5 and 97.5 percentiles.

## 5. Per-metric outcome of X against c (same noise setting)

- For E_N, E_ν,mid, E_ν,late, E_g,opp and E_g,like: T = max(2 E_c, E_c + floor). Floors are
  0.05 (E_N), 0.03 (E_ν), 0.02 (E_g).

  | outcome | condition |
  |---|---|
  | **PASS** | E_X ≤ T |
  | **FAIL** | E_X > T and CI_lo(E_X) > CI_hi(E_c) (the intervals do not overlap) |
  | **AMBIGUOUS** | otherwise |

- For K and S4: **PASS** if X's point estimate is inside the field's 95% interval, or
  |X − field| ≤ 2 |c − field|. Otherwise **FAIL**.
- R_c is reported without an outcome.
- A NaN metric is "n/a" and does not enter the verdict.

## 6. Precondition

P0: E_N(c, noise ON) ≤ 0.15. If it fails, the verdict is **UNINFORMATIVE**.

## 7. Verdict (noise ON, copy-mean laws, b variants only)

Let PB(X) mean "E_N PASS and S4 PASS", and FA(X) mean "E_N FAIL or S4 FAIL". Applied in
order; the first match decides:

1. P0 fails → **UNINFORMATIVE**.
2. PB(b0) → **"Pair forces alone suffice."**
3. PB(b-t) or PB(b-ρ), and FA(b0) → **"Pair forces + mean-field mobility suffice."** Name the
   passing variant(s).
4. FA(b0) and FA(b-t) and FA(b-ρ) → **"Many-body beyond mean field needed."**
5. Otherwise → **AMBIGUOUS** (for example b-t passes but b0 is only AMBIGUOUS, not FAIL). List
   the outcomes.

Qualifiers (appended, never changing the verdict):
- **"count level only"**: for verdicts 2 and 3, if every variant that decides it fails
  (FAIL) a secondary metric (E_ν,mid, E_ν,late, K, E_g,opp, E_g,like). The failed metrics are
  listed.
- **"noise-dependent"**: the same procedure with noise OFF gives a different verdict. P0 is
  checked on the noise-OFF c.
- For verdict 4, the secondary metrics that also FAIL are listed.

Kernel variants (a-data, a-GNN, and their z sensitivity) get the same per-metric outcomes and
are reported separately. Their outcome informs but does not decide the verdict.

## 8. Reported, not used for the verdict

- Per-copy metrics for c, b0, b-t and b-ρ.
- The reference arms, and the existing v1/TF32 c numbers (`scratch/xy_yurke/analysis/SUMMARY.md`).
- Validation losses per copy and per decade, against the zero-prediction loss.
- Learned μ(t) and μ(ρ), with Yurke's μ ∝ 1/ln(ρ_c/ρ) overlaid (amplitude fitted only).
  - ρ_c is from the field's Eq. (13) fit, and t is mapped to N̄_field(t).
  - Here ρ is the vortex number in L², so ρ_c/ρ = a²/R_c².
- Isolated-pair D(t) against the field, aligned on the annihilation time.
- dt check: h_frac 0.0025 vs 0.01 on seeds 100–102, noise OFF, for c, b0 and a-data. Report
  max |ΔN|/N; flag > 10%.
- Inputs (data, models, kernels) are hashed into `SETTINGS.json` before the first comparison
  simulation.
