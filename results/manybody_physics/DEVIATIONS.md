# DEVIATIONS from PREREG.md

PREREG.md sha256 ed54ffe5… (hashed 2026-11-02). Each item gives the date, the change and
the reason.

1. **2026-11-02, E0 "seed means".** PREREG §3 E0 says "seed means" and also
   "β_end = β_form + β_S1 + β_S2 + β_S3". The sum holds exactly only for means in log
   space. Thus the seed means are geometric means (the mean of ln X over the seeds).
   This is the only reading that satisfies both sentences. The written rule did not
   change.

2. **2026-11-02, post hoc descriptive analysis (not a rule).** E1/E2 show that the ζ
   input of the force law carries the slowdown at matched count, and that the pair law
   carries all of it. The PREREG does not show which part of the law changes with ζ.
   Thus `law_response.py` evaluates each copy on the matched-count IC frames of E1 with
   the ζ input set to 20, 30 and 50. It reports the approach speed toward the nearest
   opposite charge by r_1 bin. For the pair-law copies, it also reports the pair kernels
   f_ss'(r; ζ), which are exactly the in-crowd law of a two-body model. This analysis is
   descriptive only. It gives no rule outcome, and it was added after the E2 result was
   known.

3. **2026-11-02, post hoc descriptive analysis (not a rule).** With LAG = 3 frames
   (PREREG §7 D3), the partner was the nearest opposite charge in 99-100% of the data
   events, and P(partner = out | out-aster nearest) = 1.00. Three frames before an
   annihilation, the two defects already touch, so the statistic carries no information
   about the choice of partner. Thus `partners.py lag30` repeats the D3 partner statistics
   with the positions about 30 frames (9 time) before the event. For data and rollouts
   alike, the frame is k0 + 10 floor((t − k0 − 30)/10), where k0 = 116, which is the 10-frame
   grid of the rollout snapshots. This is descriptive only and was added after the
   lag-3 result was known. The lag-3 D3 outcome is reported as "uninformative".

4. **2026-11-02, post hoc descriptive analysis (not a rule).** In test B (c copy 0, E3
   rows), for out-asters at r_1 = 2-4 cells, the sum U of the single-removal responses
   points away from the partner (U·ê = −0.037), and the remainder M = v − U carries the
   approach (M·ê = +0.090). The B files do not store the separate terms. Thus
   `partner_split.py` repeats the B evaluation on every 3rd T2 frame and splits U·ê into
   the partner term u_p, the like-charge neighbours and the other opposite-charge
   neighbours. It also evaluates the bare two-body pull v_pair (only i and its partner
   present). Code check: for TB-8k copy 0, |u_p − v_pair| ≤ 3e-8 and |M| ≤ 2e-7. This is
   descriptive only and was added after the B result was known.

5. **2026-11-02, code fix in a descriptive table.** The "by ζ" table of B and the E3 model
   rows used `np.median`. Receivers whose neighbours are all outside the model reach have
   Σ|u| = 0, so Φ and α are NaN for them. The fix uses `np.nanmedian` / `np.nanmean`. The rule
   statistics (block-bootstrap medians) already dropped these receivers, so no rule outcome
   changes.

6. **2026-11-03, post hoc descriptive analysis (not a rule).** `partner_split.py` found that
   the bare two-body pull of an out-aster toward its partner saddle at r_1 = 2-4 cells is
   3-5× its in-crowd motion in every many-body model. `crowd_check.py` tests this in the
   data. It bins the B receivers at r_1 = 2-4 by k6, the number of other defects within 6
   cells without the partner. It compares the ζ-standardised approach speed (data
   y·ê / μ̄_s(t); models at μ = 1). The first version uses the bins 0, 1, 2, ≥ 3 and only
   ζ 45-50 qualify (≥ 10 rows per bin and ζ). The `--merge` version uses 0, 1, ≥ 2 and
   qualifies 7-9 ζ values. Both versions are reported. This is descriptive only and was
   added after the split result was known.

7. **2026-11-03, code fixes in test C (no rule change).** The first C runs hung, because a
   lazy npz file was indexed once per frame. `environment.py` now reads each array once and
   uses its own `fast_load_seed_frames` (a test proves that it equals
   `ct_common.load_seed_frames`). `bin_edges` failed for the constant descriptor, and now
   gives one bin for it. C1 needs sklearn, which celadro_env does not have. Thus C2 runs
   in celadro_env (`--part c2`) and C1 runs with the anaconda base python (`--part c1`).
   The C rules, descriptors, bins and the GAP did not change.

8. **2026-11-04, post hoc descriptive analysis (not a rule).** The user asked how the
   isolated-pair table of the two-body GNN compares with the model-free velocity fits.
   `tb_table_vs_fits.py` evaluates TB-8k (copies 0-2) on a lone pair at μ = 1 for the 12
   training ζ. It puts the in-aster c at the mean c of each fit bin. It compares the table
   with the a-data kernels of the pairwise test (the same targets, seeds 1-4, the same p̄).
   The fit error is a leave-one-seed-out jackknife over seeds 1-4. The comparison window is
   r = 3-16 cells. Outputs: `contractility/tb_table/` and `figures/mbp_tb_table_vs_fits`.
   This is descriptive only. It changes no rule outcome.

9. **2026-11-05, post hoc descriptive analysis (not a rule).** The user asked why the
   two-body GNN table and the pair-kernel fit do not agree. `kernel_weighting_test.py`
   refits the a-data kernels (seeds 1-4) with the trainer's receiver weights: μ², 1/n_s,
   and μ²/n_s (each frame and each species with the same weight). Result: the weighting
   moves the fit by 1-2% (median fit/OLS 1.01). The table/fit ratio stays at 0.66. Thus the
   weighting does not cause the gap. Outputs: `contractility/kernel_weighting/` and
   `figures/mbp_kernel_weighting`.

10. **2026-11-05, post hoc descriptive analysis (not a rule).** `tb_capacity_tables.py`
    makes the lone-pair tables of TB-3.6k, TB-16k and D-8k (3 copies each) and compares
    each with the same fit. It tests whether the capacity or the targets set the gap.
    Output: `contractility/tb_table/capacity.{json,md}`.

11. **2026-11-06, post hoc descriptive analysis (not a rule).** The user asked if the ζ
    exponents of the two-body table and of the pair-kernel fit agree. `tb_exponent_ci.py`
    adds errors to the exponents of `tb_vs_fit.md`. The fit error is the leave-one-seed-out
    jackknife of the exponent (4 seeds, 3 dof). The TB error is the SD over 3 copies. It
    also gives the exponents at r0 = 3, 4, 6, 8 and 12 cells and for the mean over 3-8
    cells. It adds the tables of TB-3.6k, TB-16k, D-8k and the 10-epoch TB of the cutoff
    test. Output: `contractility/tb_table/exponents.{json,md}`.

12. **2026-11-06, post hoc descriptive analysis (not a rule).** The user asked to scale the
    two-body GNN forces to the fit. `tb_scale_fit.py` fits one factor s per channel
    (W_fit = s · F_TB) over r = 3-16 cells and the 12 training ζ. The weights are
    1/(SE² + SD²). It also fits s for each ζ and for the r bands 3-8 and 8-16 cells.
    Output: `contractility/tb_table/scale_fit.{json,md}` and the paper figure
    `mb_tb_insad_outsad_scaled`.

13. **2026-11-06, post hoc descriptive analysis (not a rule).** The user asked if the
    non-reciprocal aster-saddle forces are physical. `reciprocity_check.py` calculates the
    closing share q = F_{aster<-sad} / (F_{aster<-sad} + F_{sad<-aster}) from three sources:
    the model-free kernels (ζ = 0-50, by density band), the a-data pair-kernel fit (seed
    jackknife) and the TB-8k table. Output: `contractility/reciprocity/reciprocity.{json,md}`
    and `figures/mbp_reciprocity`.
