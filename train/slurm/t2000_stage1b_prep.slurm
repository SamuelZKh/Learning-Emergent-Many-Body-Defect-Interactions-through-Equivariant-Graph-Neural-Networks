#!/bin/bash
#SBATCH --job-name=t2000_prep
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --exclude=node6
#SBATCH --output=scratch/conc_dx01/slurm-prep-%j.out
#SBATCH --error=scratch/conc_dx01/slurm-prep-%j.err
#
# t2000 Stage 1b (2026-11-20). Submit from runs_t2000/ after datagen job 17201.
#   Part A (repo root): checks of the new PDE data scratch/conc_dx01_t2000.
#   Part B (runs_t2000): start frames, raw tracks and the c model for training.
# CPU only.
set -uo pipefail
module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
export JAX_PLATFORMS=cpu
RUN_DIR=$(pwd)
REPO=$(cd .. && pwd)
ALLZ="10.0 15.0 17.0 20.0 25.0 27.0 30.0 32.0 35.0 40.0 45.0 47.0 50.0"

echo "== Part A: data checks (in $REPO)"
(
    cd "$REPO" || exit 1
    export PYTHONPATH=$REPO/src:$REPO
    NEW=scratch/conc_dx01_t2000
    python3 scripts/plot_defect_count_vs_time.py --root $NEW --label "dx=0.1, N=1000, t=2000"
    # statistical check against the explicit-step t=500 sweep
    python3 scripts/compare_rerun_defect_counts.py --new_root $NEW --old_root scratch/conc_dx01_t500 \
        --windows 30,300 100,500 100,2000 500,2000 1000,2000 --out_dir $NEW/analysis/rerun_check
    # bitwise check: t10000 uses the same cubic_implicit step (zeta 10/30/50)
    python3 scripts/compare_rerun_defect_counts.py --new_root $NEW --old_root scratch/conc_dx01_t10000 \
        --windows 30,300 100,2000 1000,2000 --out_dir $NEW/analysis/rerun_check_vs_conc_dx01_t10000
    python3 scripts/defect_birth_death_rates.py --root $NEW --r_pair 4 --workers 30 \
        --windows 0.6,10 10,30 30,100 100,300 300,1000 1000,2000 \
        --out_dir $NEW/analysis/plateau_check/r4
    python3 scripts/diag_nan_blowup_dx01.py --root $NEW --zetas $ALLZ --stride 1 \
        --out_dir $NEW/analysis/nan_diag || echo "WARNING: nan diag failed"
) 2>&1
echo "Part A exit $?"

echo "== Part B: training inputs (in $RUN_DIR)"
export PYTHONPATH=$RUN_DIR/src:$RUN_DIR
set -e
python3 scripts/compute_training_start_frames.py --input_root scratch/conc_dx01
# The start rule uses a peak window of 25 % of the run length. Keep the old
# start index of each seed when the new one differs, and record the change.
OLDR=$REPO/scratch/conc_dx01
NOTE=scratch/conc_dx01/START_INDEX_NOTE.txt
: > "$NOTE"
for f in scratch/conc_dx01/job_*/workflow_outputs/seed_*/train_start_index.txt; do
    rel=${f#scratch/conc_dx01/}
    new=$(tr -dc '0-9' < "$f"); old=$(tr -dc '0-9' < "$OLDR/$rel")
    if [ "$new" != "$old" ]; then
        echo "$rel new=$new old=$old -> old kept" >> "$NOTE"
        echo "$old" > "$f"
    fi
done
echo "start index changes: $(wc -l < "$NOTE") (see $NOTE)"
python3 scripts/build_raw_tracks_dx01.py --src scratch/conc_dx01 --dst scratch/conc_dx01_raw --workers 30
python3 scripts/fit_conc_model_dx01.py --workers 30
echo "t2000 prep done"
