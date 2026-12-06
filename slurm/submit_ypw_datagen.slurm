#!/bin/bash
#SBATCH --job-name=ypw_datagen
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/yurke_pairwise/logs/slurm-datagen-%j.out
#SBATCH --error=results/yurke_pairwise/logs/slurm-datagen-%j.err

# v2 training data for results/yurke_pairwise (DECISION_RULE.md §2; README "v2"): train/val seeds 0-35
# regenerated with --lag_ladder (per-defect lag chosen from the configuration,
# short-lag detections, contact targets -> no survivorship bias at short
# range). Test seeds 100-129 stay in the v1 directory (read directly).
#
#   sbatch slurm/submit_ypw_datagen.slurm

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$(pwd)/src:$(pwd)"
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest   # full float32, no TF32 (DECISION_RULE 1)

G=xy_test/yurke/generate_yurke_data.py
V1=scratch/xy_yurke/data/coarsen_L1024
C=scratch/xy_yurke/data/coarsen_L1024_pw
AD=results/yurke_pairwise/data_check
LOG=results/yurke_pairwise/logs/datagen-${SLURM_JOB_ID}
mkdir -p $C $AD
echo "Node: $(hostname)   Job: ${SLURM_JOB_ID}   Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

CUDA_VISIBLE_DEVICES=0 python3 -u $G --mode coarsen --L 1024 --lag_ladder --out_dir $C \
    --seeds 32 33 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 > ${LOG}-gpu0.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 python3 -u $G --mode coarsen --L 1024 --lag_ladder --out_dir $C \
    --seeds 34 35 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 > ${LOG}-gpu1.log 2>&1 &
wait
n=$(ls $C/seed_*/frames.npz 2>/dev/null | wc -l)
echo "v2 seeds written: $n / 36"
[ "$n" -eq 36 ] || exit 1


# pre-training check: close-pair closing speed, v1 (survivors) vs v2 targets
python3 -u xy_test/yurke/diag_close_pairs.py targets --data_dir $C --seeds 32 33 34 35 \
    --out $AD/close_pairs_targets.json
echo "Finished: $(date)"
