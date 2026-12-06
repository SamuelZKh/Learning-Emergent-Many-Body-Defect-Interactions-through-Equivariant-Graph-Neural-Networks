#!/bin/bash
#SBATCH --job-name=ypw_train
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --exclude=node2,node4,node5,node6
#SBATCH --output=results/yurke_pairwise/logs/slurm-train-%A_%a.out
#SBATCH --error=results/yurke_pairwise/logs/slurm-train-%A_%a.err

# Learned variants of results/yurke_pairwise (DECISION_RULE.md §2), one
# training per array task (one GPU):
#   c      xy_test/yurke/train_yurke_gnn.py on the v2 data, seeds 0-2
#   b0/bt/brho  scripts/yurke_pairwise/train_b.py, copies 0-1
#
#   sbatch --array=0-8%2 slurm/submit_ypw_train.slurm
# (node1/node3 only: this user never occupies more than 2 nodes, shared with other sessions.)

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$(pwd)/src:$(pwd)"
export MPLBACKEND=Agg
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_DEFAULT_MATMUL_PRECISION=highest     # full float32, no TF32 (rule 1)

DATA=scratch/xy_yurke/data/coarsen_L1024_pw
M=results/yurke_pairwise/models
LOGD=results/yurke_pairwise/logs
HP=scratch/xy_yurke/train/replica_0/yurke_gnn.pkl
TASKS=("c:0" "c:1" "c:2" "b0:0" "b0:1" "bt:0" "bt:1" "brho:0" "brho:1")
ID=${SLURM_ARRAY_TASK_ID:-0}
echo "Node: $(hostname)   Job: ${SLURM_JOB_ID} task ${ID} (${TASKS[$ID]})   Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null

run() {
    local v=${1%%:*} s=${1##*:} gpu=$2
    if [ "$v" == "c" ]; then
        CUDA_VISIBLE_DEVICES=$gpu python3 -u xy_test/yurke/train_yurke_gnn.py --data_dir $DATA \
            --out_dir $M/c/replica_$s --seed $s --steps ${STEPS:-60000} --max_seconds 9000
    else
        CUDA_VISIBLE_DEVICES=$gpu python3 -u scripts/yurke_pairwise/train_b.py --variant $v \
            --data_dir $DATA --out_dir $M/$v/copy_$s --seed $s --hp_from $HP \
            --steps ${STEPS:-60000} --max_seconds 9000
    fi > $LOGD/train-${v}-${s}.log 2>&1
}

g=0
for task in ${TASKS[$ID]}; do
    run $task $g &
    g=$((g + 1))
done
wait
echo "Finished: $(date)"
ls -la $M/*/*/ 2>/dev/null
