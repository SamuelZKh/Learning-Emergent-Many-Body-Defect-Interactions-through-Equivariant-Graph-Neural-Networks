# Deviations from the plan and the pre-registered rule

DECISION_RULE.md sha256 6d4092bf959e, written 2026-10-29 19:34. Not edited after hashing.
Everything below is a procedural or reporting difference, listed so nothing is silent.

## Interpretations (where the rule left a choice open)

1. **dt check (§8), "max |ΔN|/N".** Computed as the maximum over records t ∈ [1e2, 1e5] of
   |N̄_dt − N̄|/N̄, with N̄ the mean count over seeds 100–102. This quantity is flagged at > 10%.
   The per-seed maxima are reported next to it but not flagged, because at late times N ≈ 20
   per seed and a single shifted annihilation is already 5%. Written 2026-10-29, before any
   comparison simulation (`scripts/yurke_pairwise/metrics.py:dt_check`).
2. **Smoke tests.** End-to-end smoke runs of the pipeline used the v1 c checkpoints, 400–1500
   training steps and seeds 100–101. They ran in `scratch/xy_yurke/ypw_smoke/` and wrote
   nothing under `results/yurke_pairwise/`. They only measured timings and caught bugs; no
   smoke number is reported as a result.
3. **Isolated-pair runs for a-data-z and a-GNN-z are not run.** These variants differ from
   a-data and a-GNN only in the like-charge kernels. A lone +/− pair never uses those, so its
   trajectories are identical to the un-zeroed variant's (same RNG stream).
4. **Job layout (no effect on any result).** Another session of the same user holds GPUs on
   node1 and node3. Every job of this test therefore requests one GPU and excludes all other
   nodes, so the user never occupies more than 2 nodes. Training is `--array=0-8%2`, one
   training per task. The time limits are 3 h for training, with a `--max_seconds 9000` safety
   stop that is not expected to trigger, and 4 h for sims. If the safety stop triggers, it is
   logged here.
