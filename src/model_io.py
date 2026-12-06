# =============================================================================
# src/model_io.py
#
# Pipeline stage : 0 Library
# Paper use      : Build a MACE-2D network from saved hyper-parameters
# Imported by    : scripts/capacity_test/ct_common.py,
#                  scripts/compare_v19_sign_tables.py,
#                  scripts/review_model_diagnostics.py,
#                  scripts/simulate_v15_dx01_defects.py,
#                  scripts/train_GNN2_conc.py,
#                  scripts/yurke_pairwise/check_b.py,
#                  scripts/yurke_pairwise/train_b.py,
#                  xy_test/yurke/simulate_yurke_particles.py,
#                  xy_test/yurke/train_yurke_gnn.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Rebuild a MACE2D exactly as a checkpoint was trained.

Every consumer that loads a trained pkl has to reconstruct the module with
the same architecture flags the training run used.  Doing that by hand at
each call site is how `zeta_kappa` (v9) came to be silently dropped by
`reprobe_conc_force_table.py`, `validate_force_field.py` and friends — the
model rebuilt fine, it just had no activity-dependent screening, so the
probed forces were not the forces the checkpoint represents.

`mace2d_from_hp` forwards every architecture flag that exists, defaulting
each to the value that reproduces pre-flag checkpoints, so an old pkl whose
hyperparameters dict predates a flag still rebuilds bit-for-bit.
"""
from src.mace2d import MACE2D

# -----------------------------------------------------------------------------
# Architecture flags and their legacy defaults
# Each default gives the network that a checkpoint without that flag used.
# -----------------------------------------------------------------------------
# flag name -> default that reproduces checkpoints saved before the flag
# existed.  Add new architecture flags here and every consumer picks them up.
_ARCH_DEFAULTS = {
    "l_max": 2,
    "hidden_channels": 16,
    "n_radial": 8,
    "correlation": 2,
    "n_interactions": 2,
    "n_species": 3,
    "max_neighbors": None,
    "physics_baseline": False,
    "residual_lowr": 0.0,
    "edge_lowr": 0.0,          # v5
    "bounded_baseline": False,  # v5
    "zeta_kappa": False,        # v9
    "tie_baseline": "none",     # v10
    "baseline_form": "yukawa3d",  # v11 (elastic_screened = B/r + A k K1(kr))
    "conc_ref": 0.0,              # v11 (normalized placeholder-c offset)
    "kzexp_init": None,           # v12 (q init; None = the 1/2 anchor)
    "conc_kappa": False,           # v12 (concentration-dependent screening)
    "kcexp_init": None,            # v12 (p_c init; None = the 1/2 anchor)
    "kappa_init": None,            # v13 (kappa0 init; None = KAPPA_ANCHOR 0.21)
    # v12: statistics of the training run's log1p + z-score concentration
    # transform, needed by conc_kappa to recover physical c. (0, 1) is the
    # identity on the log1p scale and reproduces pre-v12 checkpoints. These
    # are also stored at the checkpoint top level as c_mean / c_std, but
    # mace2d_kwargs_from_hp reads only from `hp`, so they must be here too.
    "conc_log_mean": 0.0,
    "conc_log_std": 1.0,
    # v15 identifiability options (defaults reproduce every earlier pkl)
    "kappa_param": "sigmoid",      # "log" = base_log_kappa + soft walls
    "tie_kappa": "none",           # "all" = one kappa0/q/p_c for every pair
    "elastic_fixed": None,         # pinned B for elastic_screened
    "no_conc_gain": False,         # amplitude c-factor frozen at 1
    "residual_lowr_start": 0.0,    # two-sided GNN ramp start
    "residual_scale": 1.0,         # 0 = baseline-only (Stage A) model
    "baseline_env_start": None,    # None = legacy envelope over [0, cutoff]
    "mobility_time": False,        # v17: base_mob_exp, mu_s(t) = (t/t_ref)^-p_s
    "gnn_env_start": None,         # v18: envelope on the GNN radial weights
    "zexp_bounds": None,           # v18: None = MACE2D.ZEXP_BOUNDS (0, 2)
    "mobility_level": False,       # v18: base_mob_lvl, per-species level a_s
    "mobility_zeta": False,        # v18: base_mob_zexp, per-species zeta power m_s
    "sign_amp": None,              # v19: amplitude of the parameter-free "sign" baseline
    "kzexp_bounds": None,          # 2026-10-23: None = MACE2D.KZEXP_BOUNDS (0, 1)
    # v20 length rescaling (joint_v20_lscale); defaults = every earlier pkl
    "radial_basis": "bessel",
    "logrbf_range": None,
    "zeta_node_input": True,
    "lscale": None,
    "lscale_zetas": None,
    "lscale_ref": 20.0,
    "lscale_logbound": 1.3862943611198906,   # ln 4
    "lscale_init_q": 0.0,
    "lscale_density": False,
    "lscale_a_ref": 10.0,
    "amp_zeta": False,
    "lscale_gauge": "ref",          # v20b: "mean" = no pinned zeta_ref entry
    "knn_soft_start": None,         # 2026-10-28 xy_test/yurke: soft k-NN range
    "two_body": False,              # 2026-10-29 results/pairwise_test
    "radial_hidden": None,          # 2026-10-29 results/capacity_test (None = hidden_channels)
    "charge_sign_beta": None,       # 2026-11-17 results/tb_fit_gap/sign_test (None = off)
}


# -----------------------------------------------------------------------------
# Network construction
# Merge the saved `hp` dict with the defaults above, then build MACE2D.
# -----------------------------------------------------------------------------
def mace2d_kwargs_from_hp(hp, box_size, cutoff=None, **overrides):
    """Architecture kwargs for MACE2D, taken from a checkpoint's `hp` dict."""
    hp = hp or {}
    kwargs = {k: hp.get(k, d) for k, d in _ARCH_DEFAULTS.items()}
    kwargs["box_size"] = box_size
    kwargs["cutoff"] = (cutoff if cutoff is not None
                        else hp.get("cutoff", min(box_size / 4, 30.0)))
    kwargs.update(overrides)
    return kwargs


def mace2d_from_hp(hp, box_size, cutoff=None, **overrides):
    """Instantiate MACE2D inside an hk.transform, matching the checkpoint."""
    return MACE2D(**mace2d_kwargs_from_hp(hp, box_size, cutoff, **overrides))
