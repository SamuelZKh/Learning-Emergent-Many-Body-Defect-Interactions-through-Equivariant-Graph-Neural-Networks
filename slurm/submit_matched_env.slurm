#!/bin/bash
#SBATCH --job-name=matched_env
#SBATCH --partition=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=results/manybody_physics/E_trend/matched_env/slurm-%j.out
# Matched-environment test (data only). Rules: results/manybody_physics/E_trend/matched_env/RULES.md
cd "${SLURM_SUBMIT_DIR:-.}"   # run from the repository root
python3 -u scripts/manybody_physics/matched_env.py all --procs 16
