#!/bin/bash
#SBATCH --job-name=gnn_v20_ls
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=220G
#SBATCH --time=12:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=scratch/joint_v20_lscale_logs/slurm-%A_%a.out
#SBATCH --error=scratch/joint_v20_lscale_logs/slurm-%A_%a.err

# joint_v20_lscale (2026-10-26) -- lambda(zeta) as a length rescaling of the GNN.
# Plan: ~/.claude/plans/is-there-a-way-majestic-flask.md
#
#     F_i = mu_s(t) A_s(zeta) Phi({ r_ij / ell_eff, r_hat, species, c }),
#     ell_eff = ell(zeta) (a / a_ref)^sigma,   a = box / sqrt(N_alive)
#
# Phi is ONE GNN for every activity and does not see zeta; zeta acts only
# through the length ell(zeta) (free per training zeta, ell(zeta_ref) = 1) and
# the amplitude A_s(zeta). ell(zeta)/ell(zeta_ref) is then the length by which
# the learned dynamics rescales with activity -- no form assumed for the shape.
# sigma separates a length that is just the defect spacing (sigma ~ 1).
# Recipe = joint_v19 "none" (sign baseline with A0 = 0, no pair penalty, no low-r
# ramp, raw tracks, cutoff 20 / env 16, k 48, Huber 10, no clip, mobility p_s)
# with a log-RBF radial basis and NO pretrained warm start (its radial MLP is
# a physical-unit Yukawa that would pull ell toward 1). --zero_readout starts
# every arm at F = 0: from a random init the smoke's ctrl began at val loss 492
# (ls_i1 3.6), an unequal and unstable start.
#
# Arms (LS_ARMS, two per array task, one per GPU: task k runs arms 2k, 2k+1):
#   ctrl       ell = 1, zeta as a node input: the unconstrained reference
#   ls_i1      table ell, init ell = 1               (main)
#   ls_ith     table ell, init (zeta/zeta_ref)^-1/2  (init-independence)
#   ls_i1s     ls_i1 with another seed               (seed noise of ell)
#   ls_noconc  ls_i1 with --no_conc                  (c-leak control)
#   ls_sig0    ls_i1 without the spacing term        (density control)
#   s_T1       SYNTHETIC: teacher ctrl, ell_true = (zeta/20)^-0.5, init 1
#   s_T2       SYNTHETIC: teacher ctrl, ell_true = 1 (null), init (zeta/20)^-0.5
#   s_T3a/b    SYNTHETIC: parameter-free s_ab/r teacher (scale-free), init 1 / theory
#   qp_<Q>     power-mode ell = (zeta/zeta_ref)^-Q pinned at Q (profile point)
# Synthetic arms use LS_SYN_ZETAS and LS_SYN_EPOCHS; their noise is the ctrl's
# real residual, shuffled within (zeta, species, split). Teacher pkl: LS_CTRL
# (default <out root>/ctrl/trained_model_joint.pkl).
#
# Every arm then scores itself on every frame (eval_dump.npz, for the paired
# bootstrap in scripts/lscale_report.py); on dx01 also on the held-back
# zeta = 17 (eval17_dump.npz).
#
# NODE BUDGET (CLAUDE.md): <= 2 nodes in total. Use %1 while another job of
# mine holds a node.
#
# Examples:
#   mkdir -p scratch/joint_v20_lscale_logs
#   LS_DATA=lowzeta LS_ARMS="ctrl ls_i1 ls_ith ls_sig0" sbatch --array=0-1%1 slurm/submit_job_lscale.slurm
#   LS_DATA=dx01 LS_ARMS="ctrl ls_i1" sbatch --array=0 slurm/submit_job_lscale.slurm
#   LS_DATA=dx01 LS_ARMS="s_T1 s_T2 s_T3a s_T3b" sbatch --array=0-1%2 slurm/submit_job_lscale.slurm
#   LS_DATA=dx01 LS_ARMS="qp-0.5 qp-0.25 qp0 qp0.25 qp0.5 qp0.75 qp1" ... (Gate 4 only)
# SMOKE=1: two zetas, 1 epoch, -> <out root>/smoke.

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
if [ "${REQUIRE_GPU:-1}" = 1 ] && [ "$(nvidia-smi -L 2>/dev/null | wc -l)" -lt 2 ]; then
    echo "ERROR: need 2 working GPUs on $(hostname)"; nvidia-smi -L; exit 1
fi
export PYTHONPATH=$(pwd)/src:$(pwd)

LS_DATA=${LS_DATA:?set LS_DATA=dx01 or lowzeta}
read -r -a ARMS <<< "${LS_ARMS:?set LS_ARMS}"
# zeta gauge of the ell / amplitude tables: ref (v20, zeta_ref entry pinned) or
# mean (v20b, 2026-10-27: mean over zeta > 0 fixed; the v20 pin trapped the
# theory-init run). mean writes to joint_v20b_lscale; reuse ctrl by symlink.
LS_GAUGE=${LS_GAUGE:-ref}
VTAG=$([ "$LS_GAUGE" = mean ] && echo joint_v20b_lscale || echo joint_v20_lscale)
TASK=${SLURM_ARRAY_TASK_ID:-${1:-0}}
HELD=seed_5

case "$LS_DATA" in
    dx01)
        INPUT_ROOT=scratch/conc_dx01_raw
        OUT_ROOT=${LS_ROOT:-scratch/conc_dx01/$VTAG}
        ZETAS="10.0 15.0 20.0 25.0 27.0 30.0 32.0 35.0 40.0 45.0 47.0 50.0"
        ZREF=20.0; A_REF=10.0
        LOGB=1.3862944            # ln 4: ell in [1/4, 4]
        LRBF="-3.1 5.4"; NRAD=20  # ln s window: ln 0.5 - (ln 4 + 1) .. ln 20 + (ln 4 + 1)
        MOB="--mobility_time --mobility_t_ref 100 --frame_t0 0.6 --frame_dt 0.3"
        EPOCHS=${LS_EPOCHS:-50}; DECAY=${LS_DECAY:-30}; PAT=${LS_PATIENCE:-20}
        SYN_ZETAS=${LS_SYN_ZETAS:-"10.0 20.0 30.0 50.0"}
        SYN_EPOCHS=${LS_SYN_EPOCHS:-20}
        HOLD_ZETA=17.0 ;;
    lowzeta)
        INPUT_ROOT=scratch/conc_dx01_lowzeta_raw
        OUT_ROOT=${LS_ROOT:-scratch/conc_dx01_lowzeta/$VTAG}
        ZETAS="0.0 0.25 0.5 1.0 2.0 5.0"
        ZREF=1.0; A_REF=20.0
        LOGB=2.0794415            # ln 8: zeta = 0 (Coulomb) may want a long ell
        LRBF="-3.8 6.1"; NRAD=24
        # frames 0.06 time apart, c quasi-static from t = 10 (submit_job_lowzeta_stageA.slurm)
        MOB="--mobility_time --mobility_t_ref 10 --frame_t0 0.54 --frame_dt 0.06"
        EPOCHS=${LS_EPOCHS:-60}; DECAY=${LS_DECAY:-40}; PAT=${LS_PATIENCE:-15}
        SYN_ZETAS=${LS_SYN_ZETAS:-"0.25 1.0 5.0"}
        SYN_EPOCHS=${LS_SYN_EPOCHS:-30}
        HOLD_ZETA="" ;;
    *) echo "ERROR: LS_DATA $LS_DATA"; exit 1 ;;
esac
if [ "${SMOKE:-0}" = 1 ]; then
    OUT_ROOT=$OUT_ROOT/smoke
    # lowzeta smoke includes zeta = 0 (its table entry has no ln zeta)
    ZETAS=$([ "$LS_DATA" = dx01 ] && echo "20.0 50.0" || echo "0.0 1.0")
    SYN_ZETAS=$ZETAS
    EPOCHS=1; DECAY=1; PAT=1; SYN_EPOCHS=1
fi
# warmup must be < the decay horizon; the 5-epoch weight EMA needs > 1 epoch
WARM=$([ "${SMOKE:-0}" = 1 ] && echo 0 || echo 1)
EMA=$([ "${SMOKE:-0}" = 1 ] && echo 0 || echo 5)
CTRL_PKL=${LS_CTRL:-$OUT_ROOT/ctrl/trained_model_joint.pkl}
mkdir -p "$OUT_ROOT"

specs() {   # specs <zetas...>: fills DATA_DIRS / VAL_DIRS (held-out seed_5)
    DATA_DIRS=(); VAL_DIRS=()
    for Z in "$@"; do
        [ -d "$INPUT_ROOT/job_$Z" ] || { echo "ERROR: $INPUT_ROOT/job_$Z missing"; return 1; }
        for sd in "$INPUT_ROOT"/job_"$Z"/workflow_outputs/seed_*; do
            [ -f "$sd/defect_trajectories_out_aster.npy" ] || continue
            [ -f "$sd/train_start_index.txt" ] || { echo "WARNING: $sd has no train_start_index.txt" >&2; continue; }
            SPEC="$sd=$Z=$(tr -dc '0-9' < "$sd/train_start_index.txt")"
            if [ "$(basename "$sd")" = "$HELD" ]; then VAL_DIRS+=("$SPEC"); continue; fi
            # KEEP (set by run_arm for the split-half arms): regex of TRAINING seeds
            if [ -n "${KEEP:-}" ] && ! [[ "$(basename "$sd")" =~ ^($KEEP)$ ]]; then continue; fi
            DATA_DIRS+=("$SPEC")
        done
    done
    [ ${#VAL_DIRS[@]} -gt 0 ] || { echo "ERROR: no validation datasets for $*"; return 1; }
}

run_arm() {
    local ARM=$1 GPU=$2
    local RDIR="$OUT_ROOT/$ARM"
    local LS="--no_zeta_node_input --lscale table --lscale_ref $ZREF --lscale_logbound $LOGB
              --amp_zeta_table --lscale_density --lscale_a_ref $A_REF --lscale_gauge $LS_GAUGE"
    local CONC="--conc_ref_center --conc_inward_only"
    local Z_ARM=$ZETAS EP=$EPOCHS DC=$DECAY PT=$PAT EXTRA="" SEED KEEP=""
    case "$ARM" in
        ctrl)      EXTRA="";                                   SEED=6000 ;;
        ls_i1)     EXTRA="$LS";                                SEED=6001 ;;
        ls_ith)    EXTRA="$LS --lscale_init_q 0.5";            SEED=6002 ;;
        ls_i1s)    EXTRA="$LS";                                SEED=6005 ;;   # seed replicate of ls_i1
        ls_noconc) EXTRA="$LS"; CONC="--no_conc";              SEED=6003 ;;
        ls_sig0)   EXTRA="${LS/--lscale_density/}";            SEED=6004 ;;
        # v20c observability arms (2026-10-27): architecture and data-split checks
        ls_cut24)  EXTRA="$LS --cutoff 24 --gnn_env_start 20 --baseline_env_start 20
                         --probe_rmax 24 --max_neighbors 64 --logrbf_range -3.1 5.6"
                   SEED=6006 ;;
        # cutoff 32 check (2026-11-11, hp_check/rollout/RULE_cut32.md): env at
        # 0.8 rc as in the 20-cell runs, log-RBF top = ln 32 + ln 4 + 1, k 96
        # (max 68 live neighbours inside 32 cells); seeds = ls_i1 / ls_i1s
        ls_cut32|ls_cut32s)
                   EXTRA="$LS --cutoff 32 --gnn_env_start 25.6 --baseline_env_start 25.6
                         --probe_rmax 32 --max_neighbors 96 --logrbf_range -3.1 5.85"
                   SEED=$([ "$ARM" = ls_cut32 ] && echo 6001 || echo 6005) ;;
        ls_h12)    EXTRA="$LS"; KEEP="seed_1|seed_2";          SEED=6007 ;;   # split half A
        ls_h34)    EXTRA="$LS"; KEEP="seed_3|seed_4";          SEED=6008 ;;   # split half B
        # full-length synthetic (all zetas, real epochs): recovery and the NULL
        # that calibrates what the method produces when there is no trend
        n_T1)  EXTRA="$LS --teacher_model $CTRL_PKL --teacher_lscale_q 0.5";  SEED=6301 ;;
        n_T2a) EXTRA="$LS --teacher_model $CTRL_PKL --teacher_lscale_q 0";    SEED=6302 ;;
        n_T2b) EXTRA="$LS --lscale_init_q 0.5 --teacher_model $CTRL_PKL --teacher_lscale_q 0"; SEED=6303 ;;
        s_T1)  EXTRA="$LS --teacher_model $CTRL_PKL --teacher_lscale_q 0.5";  SEED=6101 ;;
        s_T2)  EXTRA="$LS --lscale_init_q 0.5 --teacher_model $CTRL_PKL --teacher_lscale_q 0"; SEED=6102 ;;
        s_T3a) EXTRA="$LS --teacher_model sign --teacher_noise_from $CTRL_PKL";               SEED=6103 ;;
        s_T3b) EXTRA="$LS --lscale_init_q 0.5 --teacher_model sign --teacher_noise_from $CTRL_PKL"; SEED=6104 ;;
        qp*)   local Q=${ARM#qp}
               EXTRA="${LS/--lscale table/--lscale power} --lscale_init_q $Q --freeze_lscale_q $Q"
               Z_ARM=$(echo $ZETAS | tr ' ' '\n' | awk '$1 > 0' | tr '\n' ' ')
               SEED=6200 ;;
        *) echo "ERROR: unknown arm $ARM"; return 1 ;;
    esac
    case "$ARM" in s_*)
        Z_ARM=$SYN_ZETAS; EP=$SYN_EPOCHS; DC=$(( (SYN_EPOCHS * 3 + 3) / 4 )); PT=$SYN_EPOCHS ;;
    esac
    case "$ARM" in s_*|n_*)
        [ -f "$CTRL_PKL" ] || { echo "ERROR: teacher $CTRL_PKL missing (run ctrl first)"; return 1; } ;;
    esac
    mkdir -p "$RDIR"
    specs $Z_ARM || return 1
    local COMMON=(--data_dirs "${DATA_DIRS[@]}" --val_data_dirs "${VAL_DIRS[@]}"
        --box_size 200 --max_neighbors 48 --cutoff 20 --hidden_channels 16
        --radial_basis logrbf --logrbf_range $LRBF --n_radial $NRAD
        --physics_baseline --baseline_form sign --sign_amp 0 $CONC
        --edge_lowr 1.0 --baseline_env_start 16 $MOB --gnn_env_start 16 --probe_rmax 20
        --target_clip none --huber_delta 10 --gross_jump 1.0
        --smoothing_mode symmetric --death_targets drop --isotropic_force_norm
        --residual_l2_weight 0 --trainable all --baseline_lr_mult 3 --zero_readout
        --batch_size 8 --epochs "$EP" --lr_decay_epochs "$DC" --lr_warmup_epochs "$WARM"
        --lr_alpha 0.02 --param_ema_epochs "$EMA" --val_on both --es_ema_alpha 1.0 --patience "$PT"
        --probe_mask_isolation --probe_c_vals 2.0 3.5 5 8 12
        --train_seed "$SEED" $EXTRA)
    echo "arm $ARM on GPU $GPU ($(hostname)): zetas [$Z_ARM], ${#DATA_DIRS[@]} train + ${#VAL_DIRS[@]} val datasets -> $RDIR"
    export CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=16
    if [ "${EVAL_ONLY:-0}" != 1 ]; then
        python3 -u scripts/train_GNN2_conc.py "${COMMON[@]}" \
            --output_csv "$RDIR/learned_forces_joint.csv" \
            --output_model "$RDIR/trained_model_joint.pkl" > "$RDIR/train.log" 2>&1 \
            || { echo "arm $ARM training FAILED (see $RDIR/train.log)"; return 1; }
    fi
    # per-frame loss on every frame, same data and metric (paired bootstrap)
    python3 -u scripts/train_GNN2_conc.py "${COMMON[@]}" \
        --output_csv "$RDIR/eval_unused.csv" --output_model "$RDIR/eval_unused.pkl" \
        --eval_from "$RDIR/trained_model_joint.pkl" --eval_dump "$RDIR/eval_dump.npz" \
        > "$RDIR/eval.log" 2>&1 || { echo "arm $ARM eval FAILED"; return 1; }
    # held-back activity (never trained on): ell / ctrl interpolate to it
    case "$ARM" in s_*|qp*|n_*) rm -f "$RDIR"/eval_unused*; return 0 ;; esac
    if [ -n "$HOLD_ZETA" ] && [ "${SMOKE:-0}" != 1 ]; then
        local GRIDF=""
        [ "$ARM" != ctrl ] && GRIDF="--lscale_zetas $Z_ARM"
        KEEP=""     # zeta = 17 is scored on all its seeds, split-half arms included
        specs $HOLD_ZETA || return 1
        # the later --data_dirs / --val_data_dirs override COMMON's (argparse
        # keeps the last occurrence); the grid must be the checkpoint's
        python3 -u scripts/train_GNN2_conc.py "${COMMON[@]}" \
            --data_dirs "${DATA_DIRS[@]}" --val_data_dirs "${VAL_DIRS[@]}" $GRIDF \
            --output_csv "$RDIR/eval17_unused.csv" --output_model "$RDIR/eval17_unused.pkl" \
            --eval_from "$RDIR/trained_model_joint.pkl" --eval_dump "$RDIR/eval17_dump.npz" \
            > "$RDIR/eval17.log" 2>&1 || { echo "arm $ARM zeta-17 eval FAILED"; return 1; }
    fi
    rm -f "$RDIR"/eval_unused* "$RDIR"/eval17_unused*
    echo "arm $ARM done"
}

A0=${ARMS[$((2 * TASK))]:-}
A1=${ARMS[$((2 * TASK + 1))]:-}
[ -n "$A0" ] || { echo "ERROR: no arm for task $TASK"; exit 1; }
echo "v20 lscale task $TASK on $(hostname): data $LS_DATA, arms [$A0] [$A1] -> $OUT_ROOT"
run_arm "$A0" 0 & P0=$!
S1=0
if [ -n "$A1" ]; then
    sleep 60            # stagger the two data loads (host memory peak)
    run_arm "$A1" 1 & P1=$!
    wait $P1; S1=$?
fi
wait $P0; S0=$?
echo "exit $A0 $S0, $A1 $S1"
[ $S0 -eq 0 ] && [ $S1 -eq 0 ] || { echo "v20 lscale task $TASK FAILED"; exit 1; }
echo "v20 lscale task $TASK done"
