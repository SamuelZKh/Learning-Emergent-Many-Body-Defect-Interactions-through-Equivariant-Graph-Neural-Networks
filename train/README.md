# Training files of the active-fluid networks

All active-fluid networks of the paper are trained on the PDE data to
t = 2000. The training runs in a work copy of the repository (`runs_t2000/`),
with the files of this folder in place of the files with the same path.

See README.md of the repository root, Sec. "Stage 2", for the steps.

| File | Change against the file with the same path in the root |
|---|---|
| `scripts/train_GNN2_conc.py` | Large arrays stay on the host (same float32 values); optional epoch checkpoint `GNN_EPOCH_CKPT=1` (resume from `<model>_resume.pkl`); optional skip of the final prediction pass `GNN_SKIP_PRED=1` |
| `scripts/capacity_test/recipe.sh` | 6 epochs (lr decay 3, EMA 1, patience 3) in place of 40: the same number of gradient steps on 7.4x more frames |
| `scripts/fit_conc_model_dx01.py` | Time window to t = 1999.8 in place of 299.7 |
| `slurm/submit_capacity_train.slurm` | `--mem=105G`, `--time=24:00:00`, `GNN_EPOCH_CKPT=1`, `GNN_SKIP_PRED=1`, the job skips finished copies |
| `slurm/submit_job_joint_v19_sign.slurm` | The same memory, time and checkpoint changes; `V19_ONLY_NONE=1` trains only the arm `none` |
| `slurm/t2000_stage1b_prep.slurm` | Checks of the t = 2000 data, training start frames (the old start indices are kept), raw tracks and the c rule |

The re-simulations of these networks run from the repository root with the
root scripts and `CT_SET=t2000` (see README.md, Sec. "Stage 3").
