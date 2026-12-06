#!/bin/bash
#SBATCH --job-name=gr_t1e4_post
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=results/capacity_test/logs/slurm-gr_t10000_post-%j.out
#SBATCH --error=results/capacity_test/logs/slurm-gr_t10000_post-%j.err
#
# Post step of the t = 10^4 runs at all 13 zeta (2026-11-26). Submit with
# --dependency=afterok:<PDE array>:<rollout job>.
#   1. PDE g(r) + counts: scripts/capacity_test/pde_gr_t10000.py
#      (also the check of t <= 2000 against scratch/conc_dx01_t2000 at zeta 15)
#   2. Check: model counts_sim at zeta 10/30/50, seeds 1-3 = sims_long (noiseon_trained)
#   3. Figures: paper/pairwise_figures/make_active_pairwise_extrap_t10000.py
# CPU only. Safe limits: 4 CPUs, 8 GB, 1 h.
set -uo pipefail
module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
export PYTHONPATH=$(pwd)/src:$(pwd)
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
export JAX_PLATFORMS=cpu
echo "gr_t10000_post on $(hostname) $(date)"

python3 -u scripts/capacity_test/pde_gr_t10000.py || exit 1

python3 -u - <<'EOF' || exit 1
import os, numpy as np
CT = "results/capacity_test"
n_ok = n_bad = 0
for v in ("c", "TB-8k"):
    for k in range(3):
        for z in (10, 30, 50):
            for s in (1, 2, 3):
                a = np.load(f"{CT}/sims_gr_t10000/{v}/copy_{k}/zeta{z}_seed_{s}.npz")
                b = np.load(f"{CT}/sims_long/{v}/copy_{k}/noiseon_trained/zeta{z}_seed_{s}.npz")
                same = np.array_equal(a["fids"], b["fids"]) and np.array_equal(a["counts_sim"], b["counts_sim"])
                n_ok += same
                n_bad += not same
                if not same:
                    print(f"[check_sims_long] DIFFERENT: {v} copy {k} zeta {z} seed {s}")
print(f"[check_sims_long] identical {n_ok}, different {n_bad}")
EOF

python3 -u paper/pairwise_figures/make_active_pairwise_extrap_t10000.py || exit 1
echo "gr_t10000_post done $(date)"
