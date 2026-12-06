#!/bin/bash
#SBATCH --job-name=cap_train
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=105G
#SBATCH --time=24:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/capacity_test/logs/slurm-train-%A_%a.out
#SBATCH --error=results/capacity_test/logs/slurm-train-%A_%a.err

# Capacity test (results/capacity_test), training: one copy per array task.
# Array index i -> (variant, copy k, seed 8000 + 10 v + k, architecture) from
# scripts/capacity_test/ct_common.py (python3 ct_common.py job i); recipe R of
# DECISION_RULE.md §2 = scripts/capacity_test/recipe.sh. Distilled variants (D-*)
# add --distill_from the three c copies (they must exist).
#   IDX=$(python3 scripts/capacity_test/ct_common.py jobs TB-8k TB-16k)   # on a compute node
#   sbatch --array=$IDX%2 --nodelist=node3 submit_capacity_train.slurm
# Two arrays pinned to two nodes (%2 each) = at most 4 GPUs on 2 nodes (session cap).
# Training precision: the trainer's default (TF32 on GPU), as for b0/b1/c0/c1.
# SMOKE=1: zetas 20 and 50, 1 epoch -> results/capacity_test/smoke/<variant>/copy_<k>
#   (timing; distilled smoke uses the reference c0/c1 as teachers).

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -lt 1 ]; then
    echo "ERROR: no working GPU on $(hostname)"; exit 1
fi
export PYTHONPATH=$(pwd)/src:$(pwd)
IDX=${SLURM_ARRAY_TASK_ID:-${1:?array index}}
JOB=$(python3 scripts/capacity_test/ct_common.py job "$IDX") || { echo "ERROR: no job for index $IDX"; exit 1; }
set -- $JOB
VID=$1; K=$2; SEED=$3; RDIR=$4; shift 4; ARCH="$*"
source scripts/capacity_test/recipe.sh
EXTRA=()
if [ "${SMOKE:-0}" = 1 ]; then
    RDIR=results/capacity_test/smoke/$VID/copy_$K
    DATA_DIRS=($(printf '%s\n' "${DATA_DIRS[@]}" | grep -E '=(20|50)\.0='))
    VAL_DIRS=($(printf '%s\n' "${VAL_DIRS[@]}" | grep -E '=(20|50)\.0='))
    EPOCH_FLAGS=(--epochs 1 --lr_decay_epochs 1 --lr_warmup_epochs 0 --param_ema_epochs 0 --patience 1)
fi
case "$VID" in
    D-*)
        if [ "${SMOKE:-0}" = 1 ]; then
            TEACH=(scratch/conc_dx01/joint_v19_sign/none/replica_{0,1}/trained_model_joint.pkl)
        else
            TEACH=(results/capacity_test/models/c/copy_{0,1,2}/trained_model_joint.pkl)
        fi
        for t in "${TEACH[@]}"; do [ -f "$t" ] || { echo "ERROR: teacher $t missing"; exit 1; }; done
        EXTRA=(--distill_from "${TEACH[@]}") ;;
esac
echo "cap_train $VID copy $K seed $SEED on $(hostname) $(date): $ARCH ${EXTRA[*]}"
echo "Training on ${#DATA_DIRS[@]} datasets, validating on ${#VAL_DIRS[@]}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -e "$RDIR/trained_model_joint.pkl" ] && [ "${SMOKE:-0}" != 1 ]; then
    echo "DONE: $RDIR/trained_model_joint.pkl exists; nothing to do"; exit 0
fi
mkdir -p "$RDIR"
# t2000 safe limits (2026-11-24): jobs <= 24 h, an epoch checkpoint after each epoch;
# a chained job (--dependency=afterany) continues from <model>_resume.pkl. Log is appended.
export GNN_EPOCH_CKPT=1
export GNN_SKIP_PRED=1   # 2026-11-26: the all-frame prediction pass hit the 105 GB limit; not used for multi-zeta
echo "=== start $(date) on $(hostname), job ${SLURM_JOB_ID:-}" >> "$RDIR/train.log"
OMP_NUM_THREADS=16 python3 -u scripts/train_GNN2_conc.py \
    --data_dirs "${DATA_DIRS[@]}" \
    --val_data_dirs "${VAL_DIRS[@]}" \
    --zero_readout --trainable gnn \
    --init_baseline_from "$MOB_INIT" --strict_baseline_init \
    $ARCH "${EXTRA[@]}" \
    --output_csv "$RDIR/learned_forces_joint.csv" \
    --output_model "$RDIR/trained_model_joint.pkl" \
    "${RECIPE_FLAGS[@]}" "${EPOCH_FLAGS[@]}" \
    --train_seed "$SEED" \
    >> "$RDIR/train.log" 2>&1
S=$?
tail -5 "$RDIR/train.log"
grep -m1 "Model initialized" "$RDIR/train.log"
echo "$VID copy $K exit $S $(date)"
exit $S
