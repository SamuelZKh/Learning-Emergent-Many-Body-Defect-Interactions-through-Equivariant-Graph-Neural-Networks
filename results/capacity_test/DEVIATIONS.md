# Deviations from the plan and the pre-registered rule

DECISION_RULE.md was written and hashed at 2026-10-29 19:13:48
(sha256 f1f329c1013e207c0774496e4c90b9e6e49cee9e709ad485a3a3893685c28282), before any
training, scoring or simulation of this test, and made read-only. It is not edited
afterwards. Every procedural or reporting difference is listed here.

Approved plan: Plan A (all grid copies from random weights, 3 copies each; ~115 GPU-h
total; single jobs up to 5 GPU-h; new flags `radial_hidden` / `--distill_from` with
unchanged defaults; training in the trainer's default TF32, every evaluation and
simulation in full float32).

1. **Extra descriptive T2 statistics (no verdict role).** The 6-frame T2 smoke run gave
   c0 a median |S_i|/|v_i| of 2.0 (b0 control: 1e-5, the float32 floor). Because |v_i| can
   be small while the individual neighbour contributions are large and cancel, the full
   T2 runs also store, per receiver, G_i = Σ_j |v_i(all) − v_i(all\j)| (the gross
   single-removal response) and Σ_{j<k} |Δ_ijk| (triplet terms before cancellation), and
   the tables add the pooled ratios ΣG/Σ|v|, Σ|S|/ΣG and ΣΣ|Δ|/ΣG. For copy-mean sets these
   two scalars are copy averages, not the mean model's values. The §4 quantities are
   unchanged. Smoke outputs are `t2/smoke_*.npz` and are not used.
2. **Noise generator label.** §5 says the generator is seeded "as before by crc32 of
   (ζ, seed, label), with label cap_<ID>_copy<k>". The pairwise construction appends
   "_noise" to the variant label (`noise_for(ζ, seed, f"{variant}_noise", ...)`), so the
   string hashed is `cap_<ID>_copy<k>_noise`. Stated here so it is unambiguous.
3. **Frame set of the in-sample kernel loss (T1, descriptive).** The held-out losses use
   the trainer's frame list (11,099 frames, taken from the `--eval_from` dump; the last
   frame of each run has weight 0 and enters with loss 0). The kernels' in-sample loss
   on seeds 1–4 is averaged over the frames of the sample files (44,045), which omit
   those zero-weight last frames (4 per ζ). The effect on a mean is ~0.01%.
4. **§7 additivity failures and how they are applied (written 2026-10-31 02:00, before any
   rollout metric was computed).** On GPU (full float32) two of 12 TB/D copies exceeded
   1e-5: TB-3.6k copy 2 (1.5e-5) and D-8k copy 2 (2.6e-5); the other ten were 0.6–7.8e-6.
   The §7 CPU recheck gives TB-3.6k copy 2 4.1e-6 (PASS: GPU rounding) and D-8k copy 2
   3.3e-5 (FAIL again; D-8k copies 0/1 1.9e-6 on CPU). All lines are in `checks.txt`.
   §7 says a copy that still fails is reported and "its variant is excluded from the
   two-body family". D-8k is not in the two-body family (TB-*) but in the distilled set, so
   this is read as: D-8k is reported in every table, but it cannot decide the verdict — it
   counts neither as a passing pair law for CAPACITY nor as a distillation failure for §6.3.
   `metrics_ct.py` does not apply this exclusion itself; it is applied by hand in the report,
   and the verdict is stated both as computed by the script and with the exclusion.
