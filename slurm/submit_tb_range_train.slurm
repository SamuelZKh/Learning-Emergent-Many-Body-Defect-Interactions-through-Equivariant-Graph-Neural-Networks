#!/bin/bash
#SBATCH --job-name=tbr_train
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=20:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/tb_fit_gap/range_test/logs/slurm-train-%A_%a.out
#SBATCH --error=results/tb_fit_gap/range_test/logs/slurm-train-%A_%a.err

# tb_fit_gap range test (results/tb_fit_gap DEVIATIONS 15): the two-body GNN TB-8k retrained
# with a longer pair range, so that its range class equals that of the pair-kernel fit.
# One arm per array task:
#   0 TB-8k_rc36   cutoff 36 cells, k 128, envelope 28.8-36 (the fit has kernels to 36 cells)
#   1 TB-8k_rc28   cutoff 28 cells, k  96, envelope 22.4-28 (near the CV optimum of the fit)
# Full recipe R of the capacity test (scripts/capacity_test/recipe.sh, 40 epochs), the TB-8k
# architecture and seed (capacity copy 0). Only the cutoff flags change (--cutoff,
# --max_neighbors, --baseline_env_start, --gnn_env_start, --probe_rmax), and
# --strict_baseline_init is dropped (it pins cutoff and k), as in slurm/submit_cutoff32_train.slurm.
#   mkdir -p results/tb_fit_gap/range_test/logs
#   sbatch --array=0-1%2 --nodelist=node3 slurm/submit_tb_range_train.slurm

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -lt 1 ]; then
    echo "ERROR: no working GPU on $(hostname)"; exit 1
fi
export PYTHONPATH=$(pwd)/src:$(pwd)
IDX=${SLURM_ARRAY_TASK_ID:-${1:?array index}}
case "$IDX" in
    0) ARM=TB-8k_rc36; RC=36; K=128; ENV=28.8 ;;
    1) ARM=TB-8k_rc28; RC=28; K=96;  ENV=22.4 ;;
    *) echo "ERROR: index $IDX"; exit 1 ;;
esac
VID=TB-8k
SEED=$(cd scripts/capacity_test && python3 -c "import ct_common as C; print(C.train_seed('$VID', 0))")
ARCH=$(python3 scripts/cutoff32_test/c32_common.py arch "$VID")
source scripts/capacity_test/recipe.sh

# replace the cutoff flags of the recipe; each must occur exactly once
NEW=(); i=0; n_sub=0
while [ $i -lt ${#RECIPE_FLAGS[@]} ]; do
    f=${RECIPE_FLAGS[$i]}
    case "$f" in
        --cutoff) NEW+=(--cutoff "$RC"); i=$((i + 2)); n_sub=$((n_sub + 1)); continue ;;
        --max_neighbors) NEW+=(--max_neighbors "$K"); i=$((i + 2)); n_sub=$((n_sub + 1)); continue ;;
        --baseline_env_start|--gnn_env_start) NEW+=("$f" "$ENV"); i=$((i + 2)); n_sub=$((n_sub + 1)); continue ;;
        --probe_rmax) NEW+=(--probe_rmax "$RC"); i=$((i + 2)); n_sub=$((n_sub + 1)); continue ;;
    esac
    NEW+=("$f"); i=$((i + 1))
done
[ "$n_sub" = 5 ] || { echo "ERROR: replaced $n_sub cutoff flags, expected 5"; exit 1; }
RECIPE_FLAGS=("${NEW[@]}")

RDIR=results/tb_fit_gap/range_test/models/$ARM
echo "tbr_train $ARM ($VID, cutoff $RC, k $K, env $ENV) seed $SEED on $(hostname) $(date): $ARCH"
echo "Training on ${#DATA_DIRS[@]} datasets, validating on ${#VAL_DIRS[@]}"
echo "recipe flags: ${RECIPE_FLAGS[*]}"
echo "epoch flags: ${EPOCH_FLAGS[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
if [ -e "$RDIR/trained_model_joint.pkl" ]; then
    echo "ERROR: $RDIR/trained_model_joint.pkl exists; refusing to overwrite"; exit 1
fi
mkdir -p "$RDIR"
OMP_NUM_THREADS=16 python3 -u scripts/train_GNN2_conc.py \
    --data_dirs "${DATA_DIRS[@]}" \
    --val_data_dirs "${VAL_DIRS[@]}" \
    --zero_readout --trainable gnn \
    --init_baseline_from "$MOB_INIT" \
    $ARCH \
    --output_csv "$RDIR/learned_forces_joint.csv" \
    --output_model "$RDIR/trained_model_joint.pkl" \
    "${RECIPE_FLAGS[@]}" "${EPOCH_FLAGS[@]}" \
    --train_seed "$SEED" \
    > "$RDIR/train.log" 2>&1
S=$?
tail -5 "$RDIR/train.log"
grep -m2 "k-NN" "$RDIR/train.log"
echo "$ARM exit $S $(date)"
exit $S
