# Training recipe R of results/capacity_test/DECISION_RULE.md §2, sourced by the
# capacity-test launchers. = the pairwise-test b command line
# (submit_pairwise_train.slurm, MODE=active) without --pretrained_model; the
# architecture flags and the seed come from ct_common.py.
INPUT_ROOT=scratch/conc_dx01_raw
HELD=seed_5
TRAIN_ZETAS="10.0 15.0 20.0 25.0 27.0 30.0 32.0 35.0 40.0 45.0 47.0 50.0"
MOB_INIT=results/pairwise_test/active/shared_mobility_init.pkl
DATA_DIRS=(); VAL_DIRS=()
for Z in $TRAIN_ZETAS; do
    [ -d "$INPUT_ROOT/job_$Z" ] || { echo "ERROR: $INPUT_ROOT/job_$Z missing"; exit 1; }
    for sd in "$INPUT_ROOT"/job_"$Z"/workflow_outputs/seed_*; do
        [ -f "$sd/defect_trajectories_out_aster.npy" ] || continue
        [ -f "$sd/train_start_index.txt" ] || { echo "WARNING: $sd has no train_start_index.txt" >&2; continue; }
        SPEC="$sd=$Z=$(tr -dc '0-9' < "$sd/train_start_index.txt")"
        if [ "$(basename "$sd")" = "$HELD" ]; then VAL_DIRS+=("$SPEC"); else DATA_DIRS+=("$SPEC"); fi
    done
done
RECIPE_FLAGS=(--box_size 200 --max_neighbors 48 --cutoff 20
    --physics_baseline --baseline_form sign --sign_amp 0
    --conc_ref_center --conc_inward_only
    --edge_lowr 1.0 --baseline_env_start 16
    --mobility_time --mobility_t_ref 100 --frame_t0 0.6 --frame_dt 0.3
    --gnn_env_start 16 --probe_rmax 20
    --target_clip none --huber_delta 10 --gross_jump 1.0
    --smoothing_mode symmetric --death_targets drop --isotropic_force_norm
    --residual_l2_weight 0
    --batch_size 8 --lr_alpha 0.02
    --val_on both --es_ema_alpha 1.0
    --probe_mask_isolation --probe_c_vals 2.0 3.5 5 8 12)
# t2000 (2026-11-20): equal gradient steps. The data has 7.4x the frames of t=300,
# so 6 epochs = the old 40. lr decay, EMA and patience scale by the same factor.
EPOCH_FLAGS=(--epochs 6 --lr_decay_epochs 3 --lr_warmup_epochs 1 --param_ema_epochs 1 --patience 3)
