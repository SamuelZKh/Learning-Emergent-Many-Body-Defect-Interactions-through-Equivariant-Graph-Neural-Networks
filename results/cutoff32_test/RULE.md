# Cutoff 32 test: rules (written 2026-11-05, before any run)

## Question

Does a GNN cutoff of 32 cells (16 PDE units) instead of 20 cells (10 PDE units)
change these results by a substantial amount, a minor amount or no amount?

1. The force fit: the one-step held-out loss, and the agreement of the force law with
   the model-free velocity fit.
2. The rollouts: N(t) per species and g(r).

The user asked for a smoke-scale test. Thus each arm has one copy and a short recipe.

## Arms

| arm | variant | cutoff (cells) | k (neighbours) | envelope start | probe_rmax |
|---|---|---|---|---|---|
| TB-8k_rc20 | TB-8k (two-body) | 20 | 48 | 16 | 20 |
| TB-8k_rc32 | TB-8k (two-body) | 32 | 96 | 25.6 | 32 |
| c_rc20 | c (many-body) | 20 | 48 | 16 | 20 |
| c_rc32 | c (many-body) | 32 | 96 | 25.6 | 32 |

- The architecture flags come from `scripts/capacity_test/ct_common.py` (`arch_flags`).
  The number of radial functions does not change. Thus the radial spacing is 1.6 times
  larger at 32 cells. This is a known difference between the arms (see "Limits").
- The envelope start is 0.8 × cutoff and k is 96, as in the hp check (2026-10-31).
- All other flags come from `scripts/capacity_test/recipe.sh` (the capacity-test recipe).
- Every arm drops `--strict_baseline_init`, because that check pins the cutoff and k to
  the mobility init file. The trainer still copies every `base_*` table with a matching
  shape. The smoke log must show the frozen p̄ (out 0.183, in 0.072, sad 0.265) and no
  "WARNING ... keeping its init" line.
- The training seed of each arm is the seed of capacity-test copy 0 of its variant
  (8020 for TB-8k, 8080 for c). Thus the rc20 and rc32 arms of one variant differ only
  in the cutoff flags.
- Short recipe R10: all 12 training ζ, seeds 1-4, held-out seed 5,
  `--epochs 10 --lr_decay_epochs 5 --lr_warmup_epochs 1 --param_ema_epochs 2 --patience 10`.
- Rollouts: the capacity-test rollout code (`pairwise_test/resim.py` `run_active`,
  13 ζ × 5 seeds, noise on and off). The rc20 and rc32 arms of one variant use the same
  noise label (`cut32_<variant>`), so they see the same noise.

## Read-outs

For each variant, the effect is Δ = M(rc32) − M(rc20) for a metric M.

1. **One-step loss l:** the mean held-out frame loss on the capacity-test frames
   (`results/capacity_test/onestep/frames.npz`), with the paired block bootstrap
   (blocks of 30 frames, 2000 draws).
2. **Force-law gap G (all arms):** the pairwise-additive inversion on the held-out frames.
   The targets are the data y/μ̄ and the model prediction/μ̄. The channels are the four
   opposite-charge channels (in-aster bins as the a-data kernels). The nodes are r = 3-16
   cells where the data kernel is determined (|F| > 3 SE; SE from a bootstrap over blocks
   of 30 frames).
   G = median |F_model − F_data| / |F_data| over those nodes and all ζ.
3. **Table ratio (TB arms only):** the median of table / a-data fit (seeds 1-4) over the
   determined nodes at r = 3-16 cells, for each opposite-charge channel. This is the
   quantity of `tb_table_vs_fits.py`. It also reports r = 16-24 cells.
4. **Rollout metrics (noise on is primary):** E_end, E_end per species, E_alpha, E_g_opp
   and E_g_like of `pairwise_test/metrics.py` (median over ζ).

## Classification

The noise scale s of a metric is the SD over the three full-recipe rc20 copies of the
same variant (capacity test; for G, the same estimator on their stored predictions).

- **Substantial:** |Δ| > max(2 s, 0.2 |M(rc20)|). The sign of Δ gives better or worse.
  For the one-step loss only: |Δ| > max(3 s, 0.02 × (L0 − L_c)), with L0 the zero-velocity
  loss and L_c the full c copy mean.
- **Minor:** |Δ| > s (for l: the 95% CI of Δ excludes 0), but not substantial.
- **No detectable change:** all other cases.

## Calibration of the short recipe

Each rc20 arm is compared with the three full rc20 copies. If an rc20 arm is outside
their range by more than 2 s on a metric, the report says that the short recipe is not
representative for that metric. The Δ stays valid as a matched comparison.

## Limits

- One copy for each arm. A copy-to-copy difference can look like an effect. The noise
  scale s comes from the full-recipe copies, and these can differ from short-recipe copies.
- The radial spacing changes with the cutoff (see "Arms").
- A smoke run (`SMOKE=1`: ζ 20 and 50, 1 epoch) comes first. It checks the training, the
  base tables, the epoch time and one rollout. Smoke models enter no result.
