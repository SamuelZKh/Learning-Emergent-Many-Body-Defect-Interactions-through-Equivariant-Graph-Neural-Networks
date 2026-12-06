#!/bin/bash
#SBATCH --job-name=pinned_pair
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=08:00:00
#SBATCH --exclude=node6
#SBATCH --output=scratch/pinned_pair/slurm-%x-%j.out
#SBATCH --error=scratch/pinned_pair/slurm-%x-%j.err

# Pinned in-aster/saddle force experiment (screened vs topological in-sad
# interaction), scripts/pinned_pair_force.py.  One node, two GPUs: two
# `batch` workers split the run list; finished runs (result.json) are skipped,
# so re-submitting resumes.
#
# Usage:  sbatch [--dependency=afterany:<job>] slurm/submit_pinned_pair_force.slurm <run_list> [post]
#   <run_list>  e.g. configs/pinned_pair/stage1.txt (one `run` arg line per run)
#   post        optional: after the runs, kick every converged zeta>0 run in the
#               list's out_root(s) and release every dx=0.1 converged run.
# Node budget (CLAUDE.md): this is 1 node; check `squeue -u $USER` first.

set -u
LIST=${1:?usage: slurm/submit_pinned_pair_force.slurm <run_list> [post]}
POST=${2:-}

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env

cd "${SLURM_SUBMIT_DIR:-.}"   # run from the repository root
export PYTHONPATH=$(pwd)/src:$(pwd)
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

nvidia-smi -L
echo "run list: $LIST ($(grep -cv '^#' "$LIST") runs)"

for W in 0 1; do
  CUDA_VISIBLE_DEVICES=$W python3 -u scripts/pinned_pair_force.py batch \
      --list "$LIST" --worker $W --n_workers 2 &
done
wait

if [ "$POST" = "post" ]; then
  # out_roots named in the list
  ROOTS=$(grep -o -- '--out_root [^ ]*' "$LIST" | awk '{print $2}' | sort -u)
  [ -z "$ROOTS" ] && ROOTS=scratch/pinned_pair/runs
  i=0
  for R in $ROOTS; do
    for D in "$R"/*/; do
      [ -f "$D/result.json" ] || continue
      # prints "kick" (converged, zeta>0, Ta=0) and/or "release" (converged, dx<0.2)
      JOBS=$(python3 - "$D" <<'PY'
import json, sys
d = sys.argv[1]
r = json.load(open(d + "/result.json")); c = json.load(open(d + "/config.json"))
conv = r["status"] == "converged" and c["Ta"] == 0
out = []
if conv and c["zeta"] > 0: out.append("kick")
if conv and c["dx"] < 0.2: out.append("release")
print(" ".join(out))
PY
)
      for J in $JOBS; do
        W=$((i % 2)); i=$((i + 1))
        echo "$W|python3 -u scripts/pinned_pair_force.py $J --run_dir $D" >> /tmp/pinned_post_$SLURM_JOB_ID.txt
      done
    done
  done
  for W in 0 1; do
    ( grep "^$W|" /tmp/pinned_post_$SLURM_JOB_ID.txt 2>/dev/null | cut -d'|' -f2- | \
      while read -r CMD; do CUDA_VISIBLE_DEVICES=$W $CMD; done ) &
  done
  wait
fi
echo "done $(date)"
