#!/bin/bash
#SBATCH --job-name=fn_pinned
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --exclude=node[5-6]
#SBATCH --output=scratch/pinned_pair/force_note/slurm-%j.out
#SBATCH --error=scratch/pinned_pair/force_note/slurm-%j.out
#
# Tests T3 / T4 of the halo-drag / force-law note (2026-10-20): pinned pairs in
# the full p-c equations (scripts/pinned_pair_force.py), lists from
# scripts/force_note_pinned_lists.py.  Two batch workers, one per GPU; finished
# runs are skipped, so resubmitting resumes.  --mem explicit (DefMemPerNode is
# UNLIMITED); node5/node6 GPUs are broken.
#
#   sbatch slurm/submit_force_note_pinned.slurm

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
export PYTHONPATH=$(pwd)/src:$(pwd)
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda

LIST=${LIST:-"scratch/pinned_pair/force_note/lists/all.txt"}
echo "fn_pinned on $(hostname): $LIST"; date; nvidia-smi -L
python3 scripts/force_note_pinned_lists.py
for w in 0 1; do
  CUDA_VISIBLE_DEVICES=$w python3 scripts/pinned_pair_force.py batch --list "$LIST" \
      --worker $w --n_workers 2 > "scratch/pinned_pair/force_note/worker_${SLURM_JOB_ID}_$w.log" 2>&1 &
done
wait
date
if [ -f scripts/analyse_force_note_pinned.py ]; then
  JAX_PLATFORMS=cpu python3 -W ignore scripts/analyse_force_note_pinned.py || echo "analysis failed"
fi
date
