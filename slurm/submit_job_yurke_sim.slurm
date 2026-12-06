#!/bin/bash
#SBATCH --job-name=yurke_sim
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=30:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=scratch/xy_yurke/logs/slurm-sim-%j.out
#SBATCH --error=scratch/xy_yurke/logs/slurm-sim-%j.err

# GNN-driven particle simulations + controls + the Fig. 3/4/6/7 analysis.
# Plan: ~/.claude/plans/as-a-verification-of-idempotent-pearl.md
#
#   sbatch --dependency=afterok:<TRAIN_ARRAY_JOBID> slurm/submit_job_yurke_sim.slurm
#   sbatch slurm/submit_job_yurke_sim.slurm --analyse_only
#   SIM_DIR=scratch/xy_yurke/sims_v2 TRAIN_ROOT=scratch/xy_yurke/train_v2 \
#   DATA_DIR=scratch/xy_yurke/data/coarsen_L1024_v2 ANALYSIS_DIR=scratch/xy_yurke/analysis_v2 \
#       sbatch --dependency=afterok:<JOBID> slurm/submit_job_yurke_sim.slurm     # v2 (README)
#
# Held-out test seeds 100-109 (never trained on) give the initial
# configurations at t = 100; prep uses the validation seeds 32-35 only.

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$(pwd)/src:$(pwd)"
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false

SIM=xy_test/yurke/simulate_yurke_particles.py
SD=${SIM_DIR:-scratch/xy_yurke/sims}
TRR=${TRAIN_ROOT:-scratch/xy_yurke/train}
DD=${DATA_DIR:-scratch/xy_yurke/data/coarsen_L1024}
AD=${ANALYSIS_DIR:-scratch/xy_yurke/analysis}
LOG=scratch/xy_yurke/logs/sim-${SLURM_JOB_ID}
echo "Node: $(hostname)   Job: ${SLURM_JOB_ID}   Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

# Held-out test seeds: 100-109 from the datagen job, plus 110-129 generated
# here (after training, so the 2-node cap holds) for a tighter late-decade nu.
TEST_SEEDS=${TEST_SEEDS:-$(seq -s ' ' 100 129)}
G=xy_test/yurke/generate_yurke_data.py
C=scratch/xy_yurke/data/coarsen_L1024
MISSING0=""; MISSING1=""; i=0
for s in $TEST_SEEDS; do
    if [ ! -f $C/seed_$s/frames.npz ]; then
        if [ $((i % 2)) -eq 0 ]; then MISSING0="$MISSING0 $s"; else MISSING1="$MISSING1 $s"; fi
        i=$((i + 1))
    fi
done
if [ -n "$MISSING0$MISSING1" ] && [ "$1" != "--analyse_only" ]; then
    echo "generating missing test seeds:$MISSING0$MISSING1"
    [ -n "$MISSING0" ] && CUDA_VISIBLE_DEVICES=0 python3 -u $G --mode coarsen --L 1024 \
        --out_dir $C --seeds $MISSING0 > ${LOG}-datagen0.log 2>&1 &
    [ -n "$MISSING1" ] && CUDA_VISIBLE_DEVICES=1 python3 -u $G --mode coarsen --L 1024 \
        --out_dir $C --seeds $MISSING1 > ${LOG}-datagen1.log 2>&1 &
    wait
fi

if [ "$1" != "--analyse_only" ]; then
    CUDA_VISIBLE_DEVICES=0 python3 -u $SIM prep --sim_dir $SD --train_root $TRR --data_dir $DD || exit 1
    (
      CUDA_VISIBLE_DEVICES=0 python3 -u $SIM coarsen --arm gnn --seeds $TEST_SEEDS --sim_dir $SD --train_root $TRR --data_dir $DD &&
      CUDA_VISIBLE_DEVICES=0 python3 -u $SIM coarsen --arm gnn_pairtable --seeds $TEST_SEEDS --sim_dir $SD --train_root $TRR --data_dir $DD &&
      CUDA_VISIBLE_DEVICES=0 python3 -u $SIM coarsen --arm coulomb_const --seeds $TEST_SEEDS --sim_dir $SD --train_root $TRR --data_dir $DD &&
      CUDA_VISIBLE_DEVICES=0 python3 -u $SIM pair --arm gnn --L 512 --D0 100 --n_runs 20 --sim_dir $SD --train_root $TRR --data_dir $DD &&
      CUDA_VISIBLE_DEVICES=0 python3 -u $SIM pair --arm gnn_nonoise --L 512 --D0 100 --sim_dir $SD --train_root $TRR --data_dir $DD &&
      for ra in 0.67 1.5; do
        CUDA_VISIBLE_DEVICES=0 python3 -u $SIM coarsen --arm gnn --r_a_scale $ra \
            --seeds 100 101 102 --sim_dir $SD --train_root $TRR --data_dir $DD || exit 1
      done
    ) > ${LOG}-gpu0.log 2>&1 &
    (
      # sensitivity arms on the first 10 test seeds / 3 seeds
      CUDA_VISIBLE_DEVICES=1 python3 -u $SIM coarsen --arm gnn_nonoise \
          --seeds 100 101 102 103 104 105 106 107 108 109 --sim_dir $SD --train_root $TRR --data_dir $DD &&
      for r in 0 1 2; do
        CUDA_VISIBLE_DEVICES=1 python3 -u $SIM coarsen --arm gnn --replica $r \
            --seeds 100 101 102 --sim_dir $SD --train_root $TRR --data_dir $DD || exit 1
      done
    ) > ${LOG}-gpu1.log 2>&1 &
    wait
fi
python3 -u xy_test/yurke/analyse_yurke_scaling.py --sim_dir $SD --seeds $TEST_SEEDS \
    --out_dir $AD
# close +- pairs: in-context GNN closing speed vs its isolated-pair law
python3 -u xy_test/yurke/diag_close_pairs.py gnn --train_root $TRR --sim_dir $SD \
    --out $AD/close_pairs_gnn.json
echo "Finished: $(date)"
