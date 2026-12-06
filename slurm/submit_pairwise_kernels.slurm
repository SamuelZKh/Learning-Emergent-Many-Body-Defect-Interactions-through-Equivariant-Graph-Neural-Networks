#!/bin/bash
#SBATCH --job-name=pw_kernels
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/pairwise_test/logs/slurm-kernels-%j.out
#SBATCH --error=results/pairwise_test/logs/slurm-kernels-%j.err

# Pairwise test (2026-10-29): effective pair kernels (variants a-data, a-gnn).
# Rules: results/pairwise_test/DECISION_RULE.md §2.
#   SYSTEM=active sbatch --nodelist=node3 slurm/submit_pairwise_kernels.slurm
#   SYSTEM=xy     sbatch --nodelist=node3 slurm/submit_pairwise_kernels.slurm
#   STAGES="regress" SYSTEM=active sbatch ...       (any subset of stages)
# CPU only (JAX on CPU for c's predictions): it shares a node with GPU jobs.

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
export PYTHONPATH=$(pwd)/src:$(pwd)
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS=4
SYSTEM=${SYSTEM:-active}
if [ "$SYSTEM" = active ]; then
    STAGES=${STAGES:-"samples measure solve regress"}
else
    STAGES=${STAGES:-"samples measure solve"}
fi
echo "pw_kernels $SYSTEM [$STAGES] on $(hostname) $(date)"
python3 -u scripts/pairwise_test/fit_kernels.py $STAGES --system "$SYSTEM" \
    --workers ${SLURM_CPUS_PER_TASK:-16} ${EXTRA:-}
echo "exit $? $(date)"
