# =============================================================================
# src/provenance.py
#
# Pipeline stage : 0 Library
# Paper use      : Provenance stamps (git-free record of inputs and arguments)
# Imported by    : scripts/active_force_theory_dx01.py,
#                  scripts/analyse_pinned_pair_force.py,
#                  scripts/aster_saddle_angle_analysis.py,
#                  scripts/lowzeta_screening_test.py,
#                  scripts/manybody_physics/mbp_common.py,
#                  scripts/t2_modelfree_lens.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Stamp analysis output directories with what produced them.

Deliberately free of jax/haiku imports: the analysis layer is pure
pandas/matplotlib, and routing this through model_io would make every plotting
script depend on the model stack (and fail wherever jax does not import).
"""


def write_provenance(out_dir, root, replicas, **fields):
    """Stamp an analysis output directory with what produced it.

    joint_v12's `analysis/` holds subdirectories generated on three different
    days from three different replica sets, and nothing on disk records which.
    `screened_theory/` and `yukawa_insad/` were written from 2 replicas, before
    replica_2 and replica_3 had finished training; the top-level figures used 4;
    the lambda fits used 4; replicas 4 and 5 are in none of them.  Two of those
    directories also disagree by ~4x on lambda because one gated on training
    support and the other did not, with no note saying so.

    Every analysis script should call this so a reader can tell what a number
    was computed from without reconstructing it from file mtimes.
    """
    import datetime
    import json
    import os
    import sys

    main = sys.modules.get("__main__")
    script = getattr(main, "__file__", None)
    stamp = {
        "written_utc": datetime.datetime.now(datetime.timezone.utc)
                               .strftime("%Y-%m-%dT%H:%M:%SZ"),
        "script": os.path.abspath(script) if script else None,
        "script_mtime": (datetime.datetime.utcfromtimestamp(
            os.path.getmtime(script)).strftime("%Y-%m-%dT%H:%M:%SZ")
            if script and os.path.exists(script) else None),
        "argv": sys.argv[1:],
        "model_root": os.path.abspath(root) if root else None,
        "replicas": sorted(int(r) for r in replicas),
        "n_replicas": len(list(replicas)),
    }
    stamp.update(fields)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "PROVENANCE.json"), "w") as fh:
        json.dump(stamp, fh, indent=2, default=str)
    return stamp
