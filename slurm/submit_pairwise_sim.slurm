#!/bin/bash
#SBATCH --job-name=pw_sim
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/pairwise_test/logs/slurm-sim-%j.out
#SBATCH --error=results/pairwise_test/logs/slurm-sim-%j.err

# Pairwise test (2026-10-29): re-simulations, checks, metrics.
# Rules: results/pairwise_test/DECISION_RULE.md. Every line of $STEPS is one
# command (python3 is prepended), run in order; the job stops at the first failure.
#   STEPS="scripts/pairwise_test/resim.py run --system xy --variant a-data a-gnn" \
#       sbatch --nodelist=node3 slurm/submit_pairwise_sim.slurm
# GNN arms (b, c): add --gres=gpu:1 at submission; without a GPU JAX runs on CPU
# (CPU_JAX=1 sets JAX_PLATFORMS=cpu explicitly).

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
export PYTHONPATH=$(pwd)/src:$(pwd)
export MPLBACKEND=Agg
export OMP_NUM_THREADS=4
# Full float32 matmuls on GPU: the RTX 3080 default is TF32 (~1e-3 relative), which
# showed up as a 1e-3 "non-additivity" of the two-body model (DEVIATIONS.md 10);
# CPU runs are float32 anyway.
export JAX_DEFAULT_MATMUL_PRECISION=highest
[ "${CPU_JAX:-0}" = 1 ] && export JAX_PLATFORMS=cpu
echo "pw_sim on $(hostname) $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null
while IFS= read -r line; do
    [ -z "$line" ] && continue
    echo ">>> python3 -u $line   ($(date +%T))"
    python3 -u $line --workers ${SLURM_CPUS_PER_TASK:-16} || { echo "FAILED: $line"; exit 1; }
done <<< "$STEPS"
echo "pw_sim done $(date)"
