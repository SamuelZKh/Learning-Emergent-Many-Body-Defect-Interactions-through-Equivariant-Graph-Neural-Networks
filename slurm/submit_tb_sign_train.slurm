#!/bin/bash
#SBATCH --job-name=tbs_train
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=20:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/tb_fit_gap/sign_test/logs/slurm-train-%j.out
#SBATCH --error=results/tb_fit_gap/sign_test/logs/slurm-train-%j.err

# tb_fit_gap sign test (2026-11-17): TB-8k_rc36 (submit_tb_range_train.slurm arm 0) retrained with the
# charge sign law enforced on every pair term (--charge_sign_beta 100, src/mace2d.py): like charges
# (out, in = +1; saddle = -1) only repel, opposite charges only attract. Everything else is the same as
# arm 0 (recipe, seed, TB-8k architecture, cutoff 36, k 128, envelope 28.8). Then the lone-pair table
# (scripts/tb_fit_gap/sign_test_make_table.py). One job, 1 node, 1 GPU.
# Full recipe R of the capacity test (scripts/capacity_test/recipe.sh, 40 epochs), the TB-8k
# architecture and seed (capacity copy 0). Only the cutoff flags change (--cutoff,
# --max_neighbors, --baseline_env_start, --gnn_env_start, --probe_rmax), and
# --strict_baseline_init is dropped (it pins cutoff and k), as in slurm/submit_cutoff32_train.slurm.
#   mkdir -p results/tb_fit_gap/sign_test/logs
#   sbatch slurm/submit_tb_sign_train.slurm

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -lt 1 ]; then
    echo "ERROR: no working GPU on $(hostname)"; exit 1
fi
export PYTHONPATH=$(pwd)/src:$(pwd)
ARM=TB-8k_rc36_sign; RC=36; K=128; ENV=28.8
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

RDIR=results/tb_fit_gap/sign_test/models/$ARM
echo "tbs_train $ARM ($VID, cutoff $RC, k $K, env $ENV) seed $SEED on $(hostname) $(date): $ARCH"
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
    --charge_sign_beta 100 \
    --train_seed "$SEED" \
    > "$RDIR/train.log" 2>&1
S=$?
tail -5 "$RDIR/train.log"
grep -m2 "k-NN" "$RDIR/train.log"
echo "$ARM exit $S $(date)"
[ "$S" = 0 ] || exit $S
JAX_DEFAULT_MATMUL_PRECISION=highest python3 -u scripts/tb_fit_gap/sign_test_make_table.py
echo "table exit $? $(date)"
