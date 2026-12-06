#!/bin/bash
#SBATCH --job-name=aster_angle
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=scratch/conc_dx01/analysis/aster_saddle_angle/slurm-%j.out
#SBATCH --error=scratch/conc_dx01/analysis/aster_saddle_angle/slurm-%j.out
#SBATCH --exclude=node[2-3,5-6]
#
# Aster phase-locking test (note Sec. 7 / Eq. 7.1) on scratch/conc_dx01:
# angle(p, radial) round asters with a nearby saddle vs r, against the bare
# pair and the screened harmonics of G's operator (scripts/aster_saddle_angle.py).
#
#   sbatch slurm/submit_aster_saddle_angle.slurm
#   STRIDE=4 OUT=... sbatch slurm/submit_aster_saddle_angle.slurm
#
# --exclude keeps this on node1/node4, the only nodes the pending v15 jobs can
# use, so the session never exceeds 2 nodes. CPU only; --mem is explicit
# because DefMemPerNode is UNLIMITED (a bare request asks for the whole node).
#
#   1. tests + the fixed halo self-test (axis-0 = x)
#   2. collect: 13 zeta x 5 seeds, every STRIDE-th frame, 16 workers
#   3. pinned-pair control (deterministic, Ta = 0, dx = 0.1)
#   4. analyse: figures, tables, NOTE.md, PROVENANCE.json

module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
export PYTHONPATH=$(pwd)/src:$(pwd)

OUT=${OUT:-"scratch/conc_dx01/analysis/aster_saddle_angle"}
STRIDE=${STRIDE:-"2"}
echo "aster_saddle_angle on $(hostname), stride $STRIDE -> $OUT"; date

python3 tests/test_polarization_locking.py || { echo "tests failed"; exit 1; }
python3 scripts/measure_conc_halo_length.py --selftest || { echo "halo selftest failed"; exit 1; }

python3 scripts/aster_saddle_angle.py collect --stride "$STRIDE" --n_workers 16 --out_dir "$OUT" \
    || { echo "collect failed"; exit 1; }
date
python3 scripts/aster_saddle_angle.py pinned --out_dir "$OUT" > "$OUT/pinned.log" 2>&1 \
    || echo "WARNING: pinned control failed"
python3 -W ignore scripts/aster_saddle_angle.py analyse --out_dir "$OUT" || { echo "analyse failed"; exit 1; }
date
