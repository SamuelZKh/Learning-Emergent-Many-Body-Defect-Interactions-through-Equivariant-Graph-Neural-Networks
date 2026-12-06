# =============================================================================
# src/metrics.py
#
# Pipeline stage : 0 Library
# Paper use      : Shared metrics of the defect simulations
# Run by         : slurm/submit_ypw_t2e5.slurm
# Imported by    : scripts/capacity_test/metrics_ct.py,
#                  scripts/cutoff32_test/evaluate.py,
#                  scripts/simulate_joint_defects.py,
#                  scripts/simulate_joint_v4_counts.py,
#                  scripts/simulate_v15_dx01_defects.py,
#                  scripts/tb_fit_gap/range_test.py, scripts/train_GNN2_conc.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Quantitative defect-count agreement metrics.

Shared by the standalone validator (scripts/validate_force_field.py) and the
training-side verification (scripts/train_GNN2_conc.py verify_simulation), so
"how well does the learned force reproduce the real defect dynamics" is a
number, not just a plot.
"""

import json
import numpy as np

SPECIES_LABELS = ["out_aster", "in_aster", "saddle"]


def _time_to_half(total_counts):
    """Frames until the total count first drops to <= half its initial value.

    Returns None when the trajectory never reaches half (count decay too slow
    or window too short).
    """
    total_counts = np.asarray(total_counts, dtype=float)
    if len(total_counts) == 0 or total_counts[0] <= 0:
        return None
    half = 0.5 * total_counts[0]
    below = np.where(total_counts <= half)[0]
    return int(below[0]) if len(below) > 0 else None


def coarsening_exponent(total_counts, t0=1):
    """Fit n(t) ~ t^-alpha on frames [t0:], returning (alpha, r2) or (None, None).

    The canonical 2D defect-coarsening benchmark; requires a decaying count
    trajectory with at least a decade-ish of frames to be meaningful.
    """
    total_counts = np.asarray(total_counts, dtype=float)
    t = np.arange(len(total_counts), dtype=float)
    mask = (t >= t0) & (total_counts > 0)
    if mask.sum() < 5:
        return None, None
    logt = np.log(t[mask])
    logn = np.log(total_counts[mask])
    if np.allclose(logn, logn[0]):
        return 0.0, 1.0
    coeffs = np.polyfit(logt, logn, 1)
    pred = np.polyval(coeffs, logt)
    ss_res = np.sum((logn - pred) ** 2)
    ss_tot = np.sum((logn - logn.mean()) ** 2)
    r2 = 1.0 - ss_res / (ss_tot + 1e-12)
    return float(-coeffs[0]), float(r2)


def count_match_metrics(gt_counts, sim_counts, n_sim_annihilations=None,
                        n_gt_annihilations=None):
    """Scalar agreement metrics between ground-truth and simulated counts.

    Parameters
    ----------
    gt_counts, sim_counts : array (T, S)
        Per-frame per-species defect counts over the same window.
    n_sim_annihilations, n_gt_annihilations : int, optional
        Total pair-annihilation events in the window, for rate comparison.

    Returns a JSON-serializable dict.
    """
    gt = np.asarray(gt_counts, dtype=float)
    sim = np.asarray(sim_counts, dtype=float)
    T = min(gt.shape[0], sim.shape[0])
    gt, sim = gt[:T], sim[:T]
    S = gt.shape[1]

    metrics = {"n_frames": int(T)}

    per_species = {}
    for s in range(S):
        label = SPECIES_LABELS[s] if s < len(SPECIES_LABELS) else f"species_{s}"
        err = sim[:, s] - gt[:, s]
        per_species[label] = {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
            "final_gt": float(gt[-1, s]),
            "final_sim": float(sim[-1, s]),
            "final_rel_error": float(
                (sim[-1, s] - gt[-1, s]) / max(gt[-1, s], 1.0)),
        }
    metrics["per_species"] = per_species

    gt_total = gt.sum(axis=1)
    sim_total = sim.sum(axis=1)
    err_total = sim_total - gt_total
    metrics["total"] = {
        "mae": float(np.mean(np.abs(err_total))),
        "rmse": float(np.sqrt(np.mean(err_total ** 2))),
        "mae_frac_of_mean_gt": float(
            np.mean(np.abs(err_total)) / max(gt_total.mean(), 1e-12)),
        "final_gt": float(gt_total[-1]),
        "final_sim": float(sim_total[-1]),
        "final_rel_error": float(
            (sim_total[-1] - gt_total[-1]) / max(gt_total[-1], 1.0)),
    }

    t_half_gt = _time_to_half(gt_total)
    t_half_sim = _time_to_half(sim_total)
    metrics["time_to_half"] = {
        "gt": t_half_gt,
        "sim": t_half_sim,
        "ratio": (float(t_half_sim) / float(t_half_gt)
                  if (t_half_gt not in (None, 0) and t_half_sim is not None)
                  else None),
    }

    alpha_gt, r2_gt = coarsening_exponent(gt_total)
    alpha_sim, r2_sim = coarsening_exponent(sim_total)
    metrics["coarsening"] = {
        "alpha_gt": alpha_gt, "alpha_gt_fit_r2": r2_gt,
        "alpha_sim": alpha_sim, "alpha_sim_fit_r2": r2_sim,
    }

    if n_gt_annihilations is None:
        # Infer GT annihilation events from the decrease of the total count
        # (each +1/-1 pair annihilation removes 2 defects).
        drops = np.diff(gt_total)
        n_gt_annihilations = int(np.sum(np.clip(-drops, 0, None)) / 2.0)
    metrics["annihilation"] = {
        "gt_events": int(n_gt_annihilations),
        "sim_events": (int(n_sim_annihilations)
                       if n_sim_annihilations is not None else None),
        "gt_rate_per_frame": float(n_gt_annihilations) / max(T, 1),
        "sim_rate_per_frame": (float(n_sim_annihilations) / max(T, 1)
                               if n_sim_annihilations is not None else None),
    }

    # Soft pass/warn flags (thresholds: total-count MAE < 10% of mean GT
    # count; final-count relative error < 20%; half-life ratio in [0.5, 2])
    checks = {
        "total_mae_below_10pct": metrics["total"]["mae_frac_of_mean_gt"] < 0.10,
        "final_rel_error_below_20pct":
            abs(metrics["total"]["final_rel_error"]) < 0.20,
        # N/A (pass) when the GT count never reaches half within the window
        "half_life_ratio_in_range": (
            t_half_gt is None
            or (metrics["time_to_half"]["ratio"] is not None
                and 0.5 <= metrics["time_to_half"]["ratio"] <= 2.0)),
    }
    metrics["checks"] = checks
    metrics["pass"] = all(checks.values())
    return metrics


def print_count_metrics(metrics, header="Defect-count agreement"):
    print(f"\n── {header} ────────────────────────────────")
    for label, m in metrics["per_species"].items():
        print(f"  {label:10s}: MAE={m['mae']:.2f}  RMSE={m['rmse']:.2f}  "
              f"final GT/sim: {m['final_gt']:.0f}/{m['final_sim']:.0f} "
              f"(rel err {m['final_rel_error']:+.1%})")
    tot = metrics["total"]
    print(f"  {'TOTAL':10s}: MAE={tot['mae']:.2f} "
          f"({tot['mae_frac_of_mean_gt']:.1%} of mean GT count)  "
          f"final GT/sim: {tot['final_gt']:.0f}/{tot['final_sim']:.0f} "
          f"(rel err {tot['final_rel_error']:+.1%})")
    th = metrics["time_to_half"]
    print(f"  time-to-half: GT={th['gt']}  sim={th['sim']}  ratio={th['ratio']}")
    co = metrics["coarsening"]
    if co["alpha_gt"] is not None:
        print(f"  coarsening alpha: GT={co['alpha_gt']:.3f} "
              f"(fit R2={co['alpha_gt_fit_r2']:.2f})  "
              f"sim={co['alpha_sim'] if co['alpha_sim'] is None else round(co['alpha_sim'], 3)}")
    an = metrics["annihilation"]
    print(f"  annihilations/frame: GT={an['gt_rate_per_frame']:.3f}  "
          f"sim={an['sim_rate_per_frame']}")
    status = "PASS" if metrics["pass"] else "WARN"
    failed = [k for k, v in metrics["checks"].items() if not v]
    print(f"  => {status}" + (f" (failed: {', '.join(failed)})" if failed else ""))


def save_count_metrics(metrics, path):
    with open(path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved count metrics to {path}")
