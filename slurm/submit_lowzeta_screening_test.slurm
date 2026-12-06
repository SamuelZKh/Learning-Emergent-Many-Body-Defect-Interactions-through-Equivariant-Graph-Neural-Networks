#!/bin/bash
#SBATCH --job-name=lowzeta_screen_test
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=scratch/conc_dx01_lowzeta/analysis/screening_test/slurm-%j.out
#SBATCH --error=scratch/conc_dx01_lowzeta/analysis/screening_test/slurm-%j.err

# Model-free screening test (scripts/lowzeta_screening_test.py): pair-kernel inversion of the
# low-zeta sweep (scratch/conc_dx01_lowzeta) and the original dx01 sweep, then the comparison
# with Eq. (2.40) and the learned v15 law. CPU only. 1 node -- check `squeue -u $USER` first.
#
#   sbatch --dependency=afterok:<datagen array job> slurm/submit_lowzeta_screening_test.slurm [--band N]

set -eu
module load compilers/anaconda3-latest
source /apps/compilers/anaconda3-latest/etc/profile.d/conda.sh 2>/dev/null || true
conda activate celadro_env
cd "${SLURM_SUBMIT_DIR:-.}"   # run from the repository root
export PYTHONPATH=$(pwd)/src:$(pwd)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python3 -u scripts/lowzeta_screening_test.py all --fresh --workers 8 "$@"
