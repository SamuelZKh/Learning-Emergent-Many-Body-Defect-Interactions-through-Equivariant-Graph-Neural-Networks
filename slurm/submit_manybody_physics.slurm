#!/bin/bash
#SBATCH --job-name=mbp
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=110G
#SBATCH --time=06:00:00
#SBATCH --exclude=node5,node6
#SBATCH --output=results/manybody_physics/logs/slurm-%j.out
#SBATCH --error=results/manybody_physics/logs/slurm-%j.err

# Many-body physics study (results/manybody_physics, PREREG.md). One node only.
# Each line of $STEPS is one shell command, in order; the job stops at the first
# failure. A line "PAR2: cmdA ;; cmdB" runs cmdA on GPU 0 and cmdB on GPU 1 at the
# same time and waits for both. Full float32 for every evaluation.
#   STEPS=$'python3 scripts/manybody_physics/resim_swap.py check --vid c\n...' \
#     sbatch slurm/submit_manybody_physics.slurm

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
unset XLA_FLAGS   # never --xla_gpu_deterministic_ops (300x slower GNN)
export PYTHONPATH=$(pwd)/src:$(pwd)
export MPLBACKEND=Agg
export OMP_NUM_THREADS=8
export JAX_DEFAULT_MATMUL_PRECISION=highest
export XLA_PYTHON_CLIENT_PREALLOCATE=false
echo "mbp on $(hostname) $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null

while IFS= read -r line; do
    [ -z "$line" ] && continue
    echo ">>> $line   ($(date +%T))"
    if [[ "$line" == PAR2:* ]]; then
        body="${line#PAR2:}"
        a="${body%%;;*}"
        b="${body#*;;}"
        CUDA_VISIBLE_DEVICES=0 bash -c "$a" > >(sed -u 's/^/[gpu0] /') 2>&1 &
        pa=$!
        CUDA_VISIBLE_DEVICES=1 bash -c "$b" > >(sed -u 's/^/[gpu1] /') 2>&1 &
        pb=$!
        wait $pa; sa=$?
        wait $pb; sb=$?
        [ $sa -eq 0 ] && [ $sb -eq 0 ] || { echo "FAILED: $line ($sa, $sb)"; exit 1; }
    else
        bash -c "$line" || { echo "FAILED: $line"; exit 1; }
    fi
done <<< "$STEPS"
echo "mbp done $(date)"
