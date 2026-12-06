#!/bin/bash
#SBATCH --job-name=cap_run
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=04:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/capacity_test/logs/slurm-run-%j.out
#SBATCH --error=results/capacity_test/logs/slurm-run-%j.err

# Capacity test (results/capacity_test): scoring, T1, T2, checks, sims, metrics.
# Every line of $STEPS is one shell command, run in order; the job stops at the
# first failure. Full float32 (JAX_DEFAULT_MATMUL_PRECISION=highest) for every
# evaluation (DECISION_RULE.md §2 numerics). Special step EVALFROM_C0 runs the
# trainer's --eval_from on c0 with its own (joint_v19_sign/none) flags.
#   STEPS=$'python3 scripts/capacity_test/score.py ...\n...' sbatch slurm/submit_capacity_run.slurm

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
export PYTHONPATH=$(pwd)/src:$(pwd)
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8
export JAX_DEFAULT_MATMUL_PRECISION=highest
[ "${CPU_JAX:-0}" = 1 ] && export JAX_PLATFORMS=cpu
echo "cap_run on $(hostname) $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null

evalfrom_c0() {
    source scripts/capacity_test/recipe.sh
    local OUT=results/capacity_test/onestep/evalfrom_c0
    mkdir -p "$OUT"
    python3 -u scripts/train_GNN2_conc.py \
        --data_dirs "${DATA_DIRS[@]}" --val_data_dirs "${VAL_DIRS[@]}" \
        "${RECIPE_FLAGS[@]}" --trainable gnn --train_mobility_params exp \
        --hidden_channels 16 --n_radial 8 \
        --output_csv "$OUT/unused.csv" --output_model "$OUT/unused.pkl" \
        --eval_from scratch/conc_dx01/joint_v19_sign/none/replica_0/trained_model_joint.pkl \
        --eval_dump "$OUT/dump.npz" > "$OUT/eval.log" 2>&1
    local S=$?; tail -4 "$OUT/eval.log"; return $S
}

while IFS= read -r line; do
    [ -z "$line" ] && continue
    echo ">>> $line   ($(date +%T))"
    if [ "$line" = EVALFROM_C0 ]; then
        evalfrom_c0 || { echo "FAILED: $line"; exit 1; }
    else
        bash -c "$line" || { echo "FAILED: $line"; exit 1; }
    fi
done <<< "$STEPS"
echo "cap_run done $(date)"
