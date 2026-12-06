#!/bin/bash
#SBATCH --job-name=pw_train
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=05:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/pairwise_test/logs/slurm-train-%A_%a.out
#SBATCH --error=results/pairwise_test/logs/slurm-train-%A_%a.err

# Pairwise vs many-body test (2026-10-29), training stage. Plan:
# ~/.claude/plans/trajectory-data-13-zetas-dynamic-goblet.md; rules:
# results/pairwise_test/DECISION_RULE.md.
#
# MODE=active (array task k = replica k, one GPU each):
#   variant (b) = the joint_v19_sign/none command line (submit_job_joint_v19_sign.slurm,
#   arm none) + --n_interactions 1 --correlation 1 --two_body, seed 7000+k, with
#   p_s frozen at the shared p̄: --init_baseline_from shared_mobility_init.pkl and
#   no --train_mobility_params exp (the only deviation).
#     MODE=active sbatch --array=0-1%2 --nodelist=node3 slurm/submit_pairwise_train.slurm
#   (--nodelist keeps both 1-GPU tasks on one 2-GPU node: 2-node session cap.)
# MODE=xy (one GPU): XY (b) replicas 0, 1 (seeds 42, 43) and XY (c) replica 1
#   (seed 43), the xy_test recipe (run_xy_test.py stage 3); (c) replica 0 is
#   the existing xy_test/xy_results/xy_gnn.pkl (symlinked, never rewritten).
# SMOKE=1: active = zetas 20 and 50, 1 epoch -> active/smoke; xy = 300 steps -> xy/smoke.

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
if [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -lt 1 ]; then
    echo "ERROR: no working GPU on $(hostname)"; exit 1
fi
export PYTHONPATH=$(pwd)/src:$(pwd)
MODE=${MODE:-active}
TASK=${SLURM_ARRAY_TASK_ID:-${1:-0}}
PW=results/pairwise_test
echo "pw_train MODE=$MODE task $TASK on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "$MODE" = active ]; then
    MOB_INIT=$PW/active/shared_mobility_init.pkl
    [ -f "$MOB_INIT" ] || { echo "ERROR: $MOB_INIT missing (make_shared_mobility.py)"; exit 1; }
    INPUT_ROOT=scratch/conc_dx01_raw
    HELD=seed_5
    if [ "${SMOKE:-0}" = 1 ]; then
        OUT_ROOT=$PW/active/smoke/twobody
        TRAIN_ZETAS="20.0 50.0"
        EPOCH_FLAGS="--epochs 1 --lr_decay_epochs 1 --lr_warmup_epochs 0 --param_ema_epochs 0 --patience 1"
    else
        OUT_ROOT=$PW/active/models/twobody
        TRAIN_ZETAS="10.0 15.0 20.0 25.0 27.0 30.0 32.0 35.0 40.0 45.0 47.0 50.0"
        EPOCH_FLAGS="--epochs 40 --lr_decay_epochs 20 --lr_warmup_epochs 1 --param_ema_epochs 5 --patience 20"
    fi
    DATA_DIRS=(); VAL_DIRS=()
    for Z in $TRAIN_ZETAS; do
        [ -d "$INPUT_ROOT/job_$Z" ] || { echo "ERROR: $INPUT_ROOT/job_$Z missing"; exit 1; }
        for sd in "$INPUT_ROOT"/job_"$Z"/workflow_outputs/seed_*; do
            [ -f "$sd/defect_trajectories_out_aster.npy" ] || continue
            [ -f "$sd/train_start_index.txt" ] || { echo "WARNING: $sd has no train_start_index.txt — skipping" >&2; continue; }
            SPEC="$sd=$Z=$(tr -dc '0-9' < "$sd/train_start_index.txt")"
            if [ "$(basename "$sd")" = "$HELD" ]; then VAL_DIRS+=("$SPEC"); else DATA_DIRS+=("$SPEC"); fi
        done
    done
    echo "Training on ${#DATA_DIRS[@]} datasets, validating on ${#VAL_DIRS[@]}"
    [ ${#VAL_DIRS[@]} -gt 0 ] || { echo "ERROR: no validation datasets"; exit 1; }
    RDIR="$OUT_ROOT/replica_${TASK}"
    if [ -e "$RDIR/trained_model_joint.pkl" ] && [ "${SMOKE:-0}" != 1 ]; then
        echo "ERROR: $RDIR/trained_model_joint.pkl exists; refusing to overwrite"; exit 1
    fi
    mkdir -p "$RDIR"
    OMP_NUM_THREADS=16 python3 -u scripts/train_GNN2_conc.py \
        --data_dirs "${DATA_DIRS[@]}" \
        --val_data_dirs "${VAL_DIRS[@]}" \
        --pretrained_model pretrained_gnn2_conc_v2.pkl --zero_readout \
        --trainable gnn \
        --init_baseline_from "$MOB_INIT" --strict_baseline_init \
        --n_interactions 1 --correlation 1 --two_body \
        --output_csv "$RDIR/learned_forces_joint.csv" \
        --output_model "$RDIR/trained_model_joint.pkl" \
        --box_size 200 --max_neighbors 48 --cutoff 20 --hidden_channels 16 --n_radial 8 \
        --physics_baseline --baseline_form sign --sign_amp 0 \
        --conc_ref_center --conc_inward_only \
        --edge_lowr 1.0 --baseline_env_start 16 \
        --mobility_time --mobility_t_ref 100 --frame_t0 0.6 --frame_dt 0.3 \
        --gnn_env_start 16 --probe_rmax 20 \
        --target_clip none --huber_delta 10 --gross_jump 1.0 \
        --smoothing_mode symmetric --death_targets drop --isotropic_force_norm \
        --residual_l2_weight 0 \
        --batch_size 8 $EPOCH_FLAGS --lr_alpha 0.02 \
        --val_on both --es_ema_alpha 1.0 \
        --probe_mask_isolation --probe_c_vals 2.0 3.5 5 8 12 \
        --train_seed $((7000 + TASK)) \
        > "$RDIR/train.log" 2>&1
    S=$?
    tail -5 "$RDIR/train.log"
    echo "active twobody replica $TASK exit $S $(date)"
    exit $S
fi

if [ "$MODE" = xy ]; then
    if [ "${SMOKE:-0}" = 1 ]; then
        ROOT=$PW/xy/smoke; STEPS=300
    else
        ROOT=$PW/xy/models; STEPS=40000
    fi
    mkdir -p "$ROOT/full/replica_0"
    ln -sfn "$(pwd)/xy_test/xy_results/xy_gnn.pkl" "$ROOT/full/replica_0/xy_gnn.pkl"
    train_xy() {   # <out_dir> <seed> [extra flags]
        local OUT=$1 SEED=$2; shift 2
        if [ -e "$OUT/xy_gnn.pkl" ] && [ "${SMOKE:-0}" != 1 ]; then
            echo "ERROR: $OUT/xy_gnn.pkl exists; refusing to overwrite"; return 1
        fi
        mkdir -p "$OUT"
        python3 -u xy_test/train_xy_gnn.py --data_dir xy_test/xy_data --out_dir "$OUT" \
            --steps $STEPS --batch_size 32 --cutoff 32 --max_neighbors 32 \
            --seed "$SEED" "$@" > "$OUT/train.log" 2>&1
        local S=$?
        tail -3 "$OUT/train.log"; echo "$OUT exit $S"
        return $S
    }
    train_xy "$ROOT/twobody/replica_0" 42 --two_body --n_interactions 1 --correlation 1 || exit 1
    train_xy "$ROOT/twobody/replica_1" 43 --two_body --n_interactions 1 --correlation 1 || exit 1
    train_xy "$ROOT/full/replica_1" 43 || exit 1
    echo "xy training done $(date)"
    exit 0
fi
echo "unknown MODE=$MODE"; exit 1
