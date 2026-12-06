#!/bin/bash
#SBATCH --job-name=gnn_v19_post
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=scratch/conc_dx01/joint_v19_sign/slurm-post-%j.out
#SBATCH --error=scratch/conc_dx01/joint_v19_sign/slurm-post-%j.err
#
# joint_v19_sign post-analysis (2026-10-13). For each arm (sign, none):
#   - force-table grids
#   - learned time mobility (p_s only)
#   - the pair-table sim (conc_model)
#   - the arm's own defect diffusivity
#   - the GNN-driven sims (gnn, gnn_noise)
#   - N(t) comparison against v18
# Then across arms:
#   - force-table reproducibility (r <= 20)
#   - review diagnostics vs v18
#   - compare_v19_sign_tables.py: tables vs v18, held-out losses, real-frame R^2
#
#   sbatch --dependency=afterok:<TRAIN_JOBID> slurm/submit_job_joint_v19_sign_post_dx01.slurm
#
# One GPU node: the GNN arms and the diffusivity need the GPU (in-process);
# the table arm uses the CPU Pool.

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
nvidia-smi -L >/dev/null 2>&1 || { echo "ERROR: no working GPU on $(hostname)"; exit 1; }
unset XLA_FLAGS   # no --xla_gpu_deterministic_ops (300x slower GNN)
export PYTHONPATH=$(pwd)/src:$(pwd) MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

V=scratch/conc_dx01/joint_v19_sign
V18=scratch/conc_dx01/joint_v18/stageB
SUP=scratch/conc_dx01/pair_support/pair_support_hist.npz
S=scripts/simulate_v15_dx01_defects.py

for ARM in sign none; do
    B=$V/$ARM
    n=$(ls $B/replica_*/trained_model_joint.pkl 2>/dev/null | wc -l)
    echo "=== arm $ARM on $(hostname): $n replica checkpoints"
    [ "$n" -ge 1 ] || { echo "ERROR: no finished replica under $B"; continue; }

    python3 -u scripts/analyse_joint_zeta_forces.py \
        --input_csvs $B/replica_*/learned_forces_joint.csv \
        --support_npz $SUP --require_support --output_dir $B/analysis \
        || echo "zeta-force grids failed (non-fatal)"

    # learned time mobility per replica (p_s; no a_s / m_s in v19)
    python3 - "$B" <<'PY'
import glob, json, os, pickle, sys
import numpy as np
from src.mace2d import MACE2D
root = sys.argv[1]
reps = []
for f in sorted(glob.glob(os.path.join(root, "replica_*", "trained_model_joint.pkl"))):
    d = pickle.load(open(f, "rb"))
    mob = MACE2D.decode_mobility(d["params"])
    if not mob["has"]["p"]:
        sys.exit(f"{f}: not a --mobility_time model")
    reps.append(dict(path=f, p=mob["p"], a=mob["a"], m=mob["m"]))
    t_ref = float(d["hyperparameters"]["mobility_t_ref"])
P = np.array([r["p"] for r in reps])
out = dict(p=P.mean(0).tolist(), t_ref=t_ref, zeta_ref=float(MACE2D.ZETA_SCALE),
           replicas=reps, n_replicas=len(reps),
           max_replica_spread={k: float(np.ptp([r[k] for r in reps], 0).max()) for k in "pam"},
           species=["out-aster", "in-aster", "saddle"],
           formula="mu_s = mean_r exp(a_rs + m_rs ln(zeta/zeta_ref) - p_rs ln(t/t_ref))")
json.dump(out, open(os.path.join(root, "mobility_learned.json"), "w"), indent=1)
print(json.dumps({k: out[k] for k in ("p", "max_replica_spread")}))
PY

    export PSIM_STAGE=$B
    unset PSIM_OUT
    python3 -u $S tables || { echo "tables FAILED for $ARM"; continue; }
    python3 -u $S run --arm conc_model --workers 32
    python3 -u scripts/measure_defect_diffusivity_dx01.py \
        --models "$B/replica_*/trained_model_joint.pkl" \
        --out $B/analysis/particle_sim/diffusivity \
        || echo "diffusivity FAILED: noise arm will be skipped"
    python3 -u $S smoke --arm gnn --n_steps 20 || echo "smoke (gnn) failed (non-fatal)"
    python3 -u $S run --arm gnn
    if [ -f $B/analysis/particle_sim/diffusivity/diffusivity.json ]; then
        python3 -u $S run --arm gnn_noise
    fi
    python3 -u $S plot || echo "plot failed (non-fatal)"
    python3 -u $S species || echo "species failed (non-fatal)"
    python3 -u $S compare --other $V18/analysis/particle_sim --other_label v18 \
        --label v19$ARM || echo "compare failed (non-fatal)"
done

python3 -u scripts/report_force_table_reproducibility.py \
    --roots v18=$V18 v19sign=$V/sign v19none=$V/none \
    --support_npz $SUP --r_max 20 --out_dir $V/analysis/reproducibility \
    || echo "reproducibility report failed (non-fatal)"
python3 -u scripts/review_model_diagnostics.py \
    --models "v18=$V18/replica_*/trained_model_joint.pkl" \
             "sign=$V/sign/replica_*/trained_model_joint.pkl" \
             "none=$V/none/replica_*/trained_model_joint.pkl" \
    --out_dir $V/analysis/review || echo "review diagnostics failed (non-fatal)"
python3 -u scripts/compare_v19_sign_tables.py \
    --set v18=$V18 --set sign=$V/sign --set none=$V/none \
    --out_dir $V/analysis
echo V19_POST_DONE
