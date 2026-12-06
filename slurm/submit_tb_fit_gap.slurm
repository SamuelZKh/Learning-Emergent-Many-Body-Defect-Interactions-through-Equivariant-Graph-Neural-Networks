#!/bin/bash
#SBATCH --job-name=tfg
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60G
#SBATCH --time=05:30:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/tb_fit_gap/logs/slurm-%x-%A_%a.out
#SBATCH --error=results/tb_fit_gap/logs/slurm-%x-%A_%a.err

# tb_fit_gap (results/tb_fit_gap/RULE.md): why the TB-8k lone-pair table and the
# a-data pair-kernel fit disagree. STAGE=train, array index = run 1..4 (C1..C4):
#   C1 kernel teacher, no noise, zero readout      C2 kernel teacher + permuted real residual
#   C3 real data, start = C1 student                C4 real data, start = TB-8k copy 0, decay 40
# Wave 1: sbatch --array=1-2%2 --nodelist=node3 slurm/submit_tb_fit_gap.slurm
# Wave 2: sbatch --array=3-4%2 --nodelist=node3 --dependency=afterok:<wave1 job> slurm/submit_tb_fit_gap.slurm
# Recipe R = scripts/capacity_test/recipe.sh (as the TB-8k copies), frozen mobility p̄.

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -lt 1 ]; then
    echo "ERROR: no working GPU on $(hostname)"; exit 1
fi
export PYTHONPATH=$(pwd)/src:$(pwd)
STAGE=${STAGE:-train}
# Analysis stages (one GPU, run on another node than the training wave; <= 2 nodes):
#   STAGE=ymeasure  Yurke a-data normal equations on 4 seed groups (8 seeds each, jackknife) + g4 = seeds 32-35 (held out);
#                   seed jackknife -> scratch/xy_yurke/tb_fit_gap/g<k>/normal_data.npz
#   STAGE=lens      active lens of the TB-8k copies on seeds 1-5 (scripts/tb_fit_gap/active_lens.py)
#   STAGE=eval      lens of all present models + spectral test + mb_tb_fit_gap figure
#   STAGE=py        python3 $PYARGS (any tb_fit_gap script)
case "$STAGE" in
    ymeasure)
        for g in 0 1 2 3 4; do      # g4 = the held-out seeds 32-35
            if [ $g = 4 ]; then S="32 33 34 35"; else S=$(seq $((8 * g)) $((8 * g + 7)) | tr '\n' ' '); fi
            export YPW_MDIR=scratch/xy_yurke/tb_fit_gap/g$g
            if [ -f "$YPW_MDIR/normal_data.npz" ]; then echo "group $g done"; continue; fi
            mkdir -p "$YPW_MDIR"
            echo "group $g seeds $S $(date)"
            python3 -u scripts/yurke_pairwise/fit_kernels.py measure --which data --seeds $S || exit 1
        done
        exit 0 ;;
    lens) exec python3 -u scripts/tb_fit_gap/active_lens.py ${PYARGS:-} ;;
    eval)   # lens of every model present (only missing predictions run), spectral test, figure
        python3 -u scripts/tb_fit_gap/active_lens.py predict measure solve report --workers 16 || exit 1
        python3 -u scripts/tb_fit_gap/spectral.py || exit 1
        python3 -u scripts/tb_fit_gap/range_class.py || exit 1
        python3 -u paper/pairwise_figures/make_tb_fit_gap_figure.py || exit 1
        exit 0 ;;
    py) exec python3 -u $PYARGS ;;
    train) ;;
    *) echo "ERROR: STAGE $STAGE"; exit 1 ;;
esac

RUN=${SLURM_ARRAY_TASK_ID:-${1:?run index 1..4}}
ARCH=(--hidden_channels 24 --n_radial 12 --radial_hidden 32 --n_interactions 1 --correlation 1 --two_body)
TEACH=results/tb_fit_gap/active/teacher_kernels.npz
TB0=results/capacity_test/models/TB-8k/copy_0/trained_model_joint.pkl
source scripts/capacity_test/recipe.sh
case "$RUN" in
    1) NAME=C1; SEED=9101; START=(--zero_readout)
       EXTRA=(--teacher_kernels "$TEACH" --teacher_noise none) ;;
    2) NAME=C2; SEED=9102; START=(--zero_readout)
       EXTRA=(--teacher_kernels "$TEACH" --teacher_noise permute --teacher_noise_from "$TB0") ;;
    3) NAME=C3; SEED=9103; START=(--pretrained_model results/tb_fit_gap/models/C1/trained_model_joint.pkl)
       EXTRA=() ;;
    4) NAME=C4; SEED=9104; START=(--pretrained_model "$TB0")
       EXTRA=(); EPOCH_FLAGS=(--epochs 40 --lr_decay_epochs 40 --lr_warmup_epochs 1 --param_ema_epochs 5 --patience 20) ;;
    *) echo "ERROR: run $RUN"; exit 1 ;;
esac
RDIR=results/tb_fit_gap/models/$NAME
for f in "$TEACH" "$TB0" "$MOB_INIT"; do [ -f "$f" ] || { echo "ERROR: $f missing"; exit 1; }; done
if [ "${START[0]}" = --pretrained_model ] && [ ! -f "${START[1]}" ]; then
    echo "ERROR: start model ${START[1]} missing"; exit 1
fi
if [ -e "$RDIR/trained_model_joint.pkl" ]; then
    echo "ERROR: $RDIR/trained_model_joint.pkl exists; refusing to overwrite"; exit 1
fi
mkdir -p "$RDIR"
echo "tfg $NAME seed $SEED on $(hostname) $(date): ${START[*]} ${EXTRA[*]} ${EPOCH_FLAGS[*]}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
OMP_NUM_THREADS=16 python3 -u scripts/train_GNN2_conc.py \
    --data_dirs "${DATA_DIRS[@]}" \
    --val_data_dirs "${VAL_DIRS[@]}" \
    "${START[@]}" --trainable gnn \
    --init_baseline_from "$MOB_INIT" --strict_baseline_init \
    "${ARCH[@]}" "${EXTRA[@]}" \
    --output_csv "$RDIR/learned_forces_joint.csv" \
    --output_model "$RDIR/trained_model_joint.pkl" \
    "${RECIPE_FLAGS[@]}" "${EPOCH_FLAGS[@]}" \
    --train_seed "$SEED" \
    > "$RDIR/train.log" 2>&1
S=$?
tail -5 "$RDIR/train.log"
grep -m3 "teacher\|Loaded and adapted" "$RDIR/train.log"
echo "$NAME exit $S $(date)"
exit $S
