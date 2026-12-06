#!/bin/bash
#SBATCH --job-name=gnn_v19_sign
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --array=0-1%2
#SBATCH --time=12:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=scratch/conc_dx01/joint_v19_sign/slurm-%A_%a.out
#SBATCH --error=scratch/conc_dx01/joint_v19_sign/slurm-%A_%a.err

# joint_v19_sign (2026-10-13) -- TEST: can the GNN learn the conc_dx01 forces
# without the learned physics baseline?
#
# The baseline is replaced by the parameter-free sign term
#     F_b = s_ab * A0 / sqrt(r^2 + 0.01) * E(r)        (--baseline_form sign)
# s_ab = charge-product sign (in-sad, out-sad attract; like charges repel),
# E = quintic envelope on [16, 20]. Nothing in it is learned. Two arms:
#     sign : A0 = V19_A0 (default 0.5 normalised units = 2.4e-3 cells/frame at r=4)
#     none : A0 = 0, no baseline at all
# Everything else is the v18 Stage-B recipe (submit_job_joint_v18_stageB.slurm),
# EXCEPT what would stop the GNN from holding the pair law itself:
#     no --init_baseline_from (nothing to fit: single stage, no Stage A)
#     no pair-residual penalty (--pair_residual_*)
#     no low-r residual ramp (--residual_lowr_start 3 --residual_lowr 6): the GNN
#       sees every edge down to the edge_lowr = 1 floor
#     no per-species mobility level / zeta power (a_s, m_s): the GNN sees species
#       and zeta. The time mobility mu_s(t) = (t/100)^-p_s stays and trains
#       (--train_mobility_params exp), since the GNN has no time input.
#
# Each array task takes one node (2 GPUs) and runs replica k of BOTH arms, one
# per GPU, with the same seed (paired): task 0 -> replica_0, task 1 -> replica_1.
# Two tasks at once = 2 nodes (the session cap).
#
# SMOKE=1: zetas 20 and 50 only, 1 epoch, -> joint_v19_sign/smoke. Submit with
#   SMOKE=1 sbatch --array=0 --time=01:00:00 submit_job_joint_v19_sign.slurm

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
if [ "${REQUIRE_GPU:-1}" = 1 ] && [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -lt 2 ]; then
    echo "ERROR: need 2 working GPUs on $(hostname)"; nvidia-smi -L; exit 1
fi
export PYTHONPATH=$(pwd)/src:$(pwd)

V19_A0=${V19_A0:-0.5}
V19_GJ=${V19_GJ:-1.0}
V19_K=${V19_K:-48}
INPUT_ROOT=scratch/conc_dx01_raw
HELD=seed_5
TASK=${SLURM_ARRAY_TASK_ID:-${1:-0}}
if [ "${SMOKE:-0}" = 1 ]; then
    OUT_ROOT=scratch/conc_dx01/joint_v19_sign/smoke
    TRAIN_ZETAS="20.0 50.0"
    EPOCH_FLAGS="--epochs 1 --lr_decay_epochs 1 --lr_warmup_epochs 0 --param_ema_epochs 0 --patience 1"
else
    OUT_ROOT=scratch/conc_dx01/joint_v19_sign
    TRAIN_ZETAS="10.0 15.0 20.0 25.0 27.0 30.0 32.0 35.0 40.0 45.0 47.0 50.0"
    EPOCH_FLAGS="--epochs 6 --lr_decay_epochs 3 --lr_warmup_epochs 1 --param_ema_epochs 1 --patience 3"  # t2000: equal gradient steps
fi
echo "v19_sign task $TASK on $(hostname): A0=$V19_A0 -> $OUT_ROOT/{sign,none}/replica_$TASK"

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

run_arm() {
    local ARM=$1 A0=$2 GPU=$3 REP=${4:-$TASK}
    local RDIR="$OUT_ROOT/$ARM/replica_${REP}"
    mkdir -p "$RDIR"
    CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=16 python3 -u scripts/train_GNN2_conc.py \
        --data_dirs "${DATA_DIRS[@]}" \
        --val_data_dirs "${VAL_DIRS[@]}" \
        --pretrained_model pretrained_gnn2_conc_v2.pkl --zero_readout \
        --trainable gnn --train_mobility_params exp \
        --output_csv "$RDIR/learned_forces_joint.csv" \
        --output_model "$RDIR/trained_model_joint.pkl" \
        --box_size 200 --max_neighbors "$V19_K" --cutoff 20 --hidden_channels 16 --n_radial 8 \
        --physics_baseline --baseline_form sign --sign_amp "$A0" \
        --conc_ref_center --conc_inward_only \
        --edge_lowr 1.0 --baseline_env_start 16 \
        --mobility_time --mobility_t_ref 100 --frame_t0 0.6 --frame_dt 0.3 \
        --gnn_env_start 16 --probe_rmax 20 \
        --target_clip none --huber_delta 10 --gross_jump "$V19_GJ" \
        --smoothing_mode symmetric --death_targets drop --isotropic_force_norm \
        --residual_l2_weight 0 \
        --batch_size 8 $EPOCH_FLAGS --lr_alpha 0.02 \
        --val_on both --es_ema_alpha 1.0 \
        --probe_mask_isolation --probe_c_vals 2.0 3.5 5 8 12 \
        --train_seed $((5000 + REP)) \
        > "$RDIR/train.log" 2>&1
}

# t2000 (2026-11-20): V19_ONLY_NONE=1 trains only the "none" arm (the input of
# make_shared_mobility.py), replicas 0 and 1 side by side on one node.
if [ "${V19_ONLY_NONE:-0}" = 1 ]; then
    run_arm none 0 0 0 & P0=$!
    sleep 60
    run_arm none 0 1 1 & P1=$!
    wait $P0; S0=$?; wait $P1; S1=$?
    echo "none replica_0 exit $S0, none replica_1 exit $S1"
    [ $S0 -eq 0 ] && [ $S1 -eq 0 ] || { echo "v19 none FAILED"; exit 1; }
    echo "v19 none done"; exit 0
fi
run_arm sign "$V19_A0" 0 & P0=$!
sleep 60            # stagger the two data loads (host memory peak)
run_arm none 0 1 & P1=$!
wait $P0; S0=$?
wait $P1; S1=$?
echo "sign exit $S0, none exit $S1"
tail -3 "$OUT_ROOT/sign/replica_$TASK/train.log" "$OUT_ROOT/none/replica_$TASK/train.log"
[ $S0 -eq 0 ] && [ $S1 -eq 0 ] || { echo "v19_sign task $TASK FAILED"; exit 1; }
echo "v19_sign task $TASK done"
