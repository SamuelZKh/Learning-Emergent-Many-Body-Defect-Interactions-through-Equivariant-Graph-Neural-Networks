# Learning emergent many-body defect interactions through equivariant graph neural networks

This repository holds the code of the paper
*Learning Emergent Many-Body Defect Interactions through Equivariant Graph Neural Networks*
(S. Z. Khiangte, S. Mondal, S. Sarkar).

The code does these steps:

1. It simulates the PDE of the contractile polar active fluid (field `p`, concentration `c`) on GPUs, and it simulates a passive XY model. The PDE solver is a GPU (JAX) port of the code of S. Mondal et al., *Coarsening dynamics of aster defects in model polar active matter*, Soft Matter (2024): <https://github.com/soumyadeep-mondal/2024_Soft_Matter_Coarsening_dynamics_of_aster_defects_in_model_polar_active_matter>. The model, the finite-difference stencil and the config format are the same as in that code.
2. It finds, classifies and tracks the topological defects.
3. It trains O(2)-equivariant graph neural networks (MACE-2D) on the defect tracks: a many-body network and a two-body (pair-force) network.
4. It re-simulates the defects with each network and compares the result with the PDE data.
5. It extracts effective pair laws and pair kernels, and it analyses why the pair law fails.
6. It makes the figures of the paper.

The repository holds only the code and a small set of inputs. The simulation data and the trained networks are not in it (about 350 GB). The codes below can regerate them if needed

---

## Where to find what

Use this list to find a part of the code quickly. The sections "Contents" and "Pipeline" below give the full details.

**If you want the trained (pretrained) networks:**

- The repository holds only one checkpoint: `pretrained_gnn2_conc_v2.pkl` (35 kB). It is the warm-start file of the training. It is not a final network of the paper.
- The final networks are not in the repository. All active-fluid networks are trained on the PDE data to t = 2000. The training runs in the work copy `runs_t2000/` (see "Stage 2"). The jobs write the networks to these folders:
  - Many-body (`c`) and two-body (`TB-8k`) networks: `runs_t2000/results/capacity_test/models/<variant>/copy_<k>/trained_model_joint.pkl`.
  - Reference network (shared mobility): `scratch/conc_dx01_t2000/joint_v19_sign/none/`.
  - Two-body networks with range 36 cells and with the charge-sign law: `runs_t2000/results/tb_fit_gap/{range_test,sign_test}/`.
  - XY many-body network: `scratch/xy_yurke/train/replica_<k>/`. XY two-body networks: `results/yurke_pairwise/models/`.
- To load a checkpoint, use `src/model_io.py`. It builds the network again with the saved hyper-parameters.

**If you want the GNN code:**

| Item | File |
|---|---|
| Network architecture (MACE-2D, many-body and two-body) | `src/mace2d.py` |
| Load a trained network | `src/model_io.py` |
| Training script, active fluid | `train/scripts/train_GNN2_conc.py` (it replaces `scripts/train_GNN2_conc.py` in the work copy) |
| Training flags of the paper networks | `train/scripts/capacity_test/recipe.sh` and `scripts/capacity_test/ct_common.py` |
| Loss functions | `src/loss.py` |
| Training scripts, XY model | `xy_test/yurke/train_yurke_gnn.py` (many-body), `scripts/yurke_pairwise/train_b.py` (two-body) |

**If you want the PDE simulations and the defect data:**

| Item | File |
|---|---|
| Active-fluid PDE solver (GPU port of the [Mondal et al. code](https://github.com/soumyadeep-mondal/2024_Soft_Matter_Coarsening_dynamics_of_aster_defects_in_model_polar_active_matter)) | `scripts/simulate_field_jax.py` |
| PDE time step (explicit or cubic-implicit); also used by the pinned-defect tests | `scripts/field_kernel_jax.py` |
| PDE run, defect detection and tracking for one zeta | `scripts/run_pde_pipeline.py` |
| Slurm job of all PDE data sets | `slurm/submit_pde_datagen.slurm` |
| Defect detection and classification | `scripts/main_analyse_conc.py` |
| Defect tracking | `scripts/make_trajectories_defect_conc.py`, `scripts/build_raw_tracks_dx01.py` |
| XY lattice model and vortex tracking | `xy_test/yurke/yurke_field.py`, `xy_test/yurke/generate_yurke_data.py`, `xy_test/yurke/yurke_tracks.py` |
| Simulation data | Not in the repository. The jobs write it to `scratch/` (see "Stage 1") |

**If you want the particle re-simulations with a trained network:**

| Item | File |
|---|---|
| Set-up of the active-fluid re-simulations | `scripts/pairwise_test/resim.py` |
| Re-simulation of the trained copies to t = 2000 and t = 10^4 (`CT_SET=t2000`) | `scripts/capacity_test/resim_gr_t2000.py`, `resim_long.py`, `resim_copies.py` |
| Measures (defect density, phi, g(r)) | `scripts/capacity_test/metrics_ct.py`, `scripts/pairwise_test/metrics.py`, `src/metrics.py` |
| XY re-simulations | `xy_test/yurke/simulate_yurke_particles.py`, `scripts/yurke_pairwise/sim.py` |

**If you want the analysis of the results:**

| Item | Folder |
|---|---|
| Pair laws and pair kernels | `scripts/tb_fit_gap/`, `scripts/pairwise_test/fit_kernels.py` |
| Many-body analysis and mechanism | `scripts/manybody_physics/` |
| PDE tests with pinned defects | `scripts/pinned_pair_force.py`, `src/pinned_force.py`, `scripts/mechanism_tests/` |
| Numbers in the text | `scripts/paper_checks/` |
| Pre-registered decision rules | `results/*/DECISION_RULE.md`, `RULE.md`, `PREREG.md` |

**If you want the figures:**

- Figure scripts: `paper/pairwise_figures/make_*.py`. The table in "Stage 8" gives the script of each figure.
- Small plot data: `paper/pairwise_figures/data/`. Numbers shared by the figures: `paper/pairwise_figures/figure_numbers.json`.
- Job that makes all figures: `slurm/make_paper_figures.slurm`.

**If you want the Slurm jobs:** the job files are in `slurm/`. The training jobs of the active-fluid networks and the data preparation are in `train/slurm/`.

---

## Contents

| Folder / file | Contents |
|---|---|
| `src/` | Library: the MACE-2D network (`mace2d.py`), model I/O, metrics, pinned-defect PDE tools |
| `scripts/` | All stage scripts. Each subfolder is one study (see the tables below) |
| `scripts/capacity_test/` | Many-body and two-body networks of the active fluid: training flags, re-simulation, measures |
| `scripts/pairwise_test/` | Shared re-simulation set-up, the measures of Sec. "Re-simulation", the pair-kernel fit |
| `scripts/tb_fit_gap/` | Lone-pair tables of the two-body networks, pair-law fits, XY pair-law comparison |
| `scripts/manybody_physics/` | Analysis of the pair-law failure and of the mechanism (appendices) |
| `scripts/mechanism_tests/` | PDE test with pinned defect pairs from data frames |
| `scripts/yurke_pairwise/` | Two-body networks and re-simulations of the XY model |
| `scripts/paper_checks/` | Small scripts that compute numbers quoted in the text |
| `xy_test/` | XY model: the Yurke lattice model (`xy_test/yurke/`) and the soft-spin XY test bed |
| `paper/pairwise_figures/` | Figure scripts, shared figure numbers (`figure_numbers.json`) and small plot tables (`data/`) |
| `paper/summary_figures/` | Panel functions that the figure scripts share |
| `slurm/` | Slurm job files of all stages |
| `train/` | Training files of the active-fluid networks (data to t = 2000). They replace the files with the same path in the work copy `runs_t2000/` (see "Stage 2") |
| `configs/` | Run list of the pinned-pair PDE runs |
| `results/` | Only the pre-registered decision rules and the task lists that the scripts read. The jobs write their outputs here |
| `pretrained_gnn2_conc_v2.pkl` | Small warm-start checkpoint (35 kB) of the reference network `joint_v19_sign/none` and the XY/active two-body tests |
| `tests/` | Unit test that the halo job runs |

Each source file starts with a header block. The header gives the pipeline stage, the use in the paper, the Slurm jobs that run the file and the modules that import it.

---

## Requirements

- Python 3.12 and the packages in `requirements.txt` (JAX 0.10 with CUDA 12, dm-haiku, optax, NumPy, SciPy, pandas, Matplotlib).
- A Slurm cluster with NVIDIA GPUs for the PDE runs, the training and the re-simulations. The figure scripts and most analyses run on CPUs.

The job files use the partition `standard` and the conda environment `celadro_env`. Change these lines for your cluster. Some comments in the job files give node names of our cluster (`--nodelist`, `--exclude`). Ignore them.

Submit all jobs from the repository root:

```bash
sbatch slurm/<job>.slurm
```

Set `JAX_DEFAULT_MATMUL_PRECISION=highest` for training, tables and re-simulations. Without it, GPU float32 matrix products use TF32, with errors of about 1e-3. The job files set it where it is necessary.

**Caution:** GPU re-simulations are not bit-reproducible. A difference of about 1e-7 in one force call can change N(t) of a single run, because the dynamics are chaotic. Compare ensembles (seeds and copies), not single runs.

---

## Units

The PDE grid has `dx = 0.1` and `L = 100`. The defect positions are stored in grid units of 0.5 PDE length ("cells"): one PDE length unit is 2 cells. Many scripts use cells. The figures use PDE units.

---

## Pipeline

The stages must run in this order. The output folders are relative to the repository root.

### Stage 1. Active-fluid PDE data, defect detection and tracking

| Step | Command | Output |
|---|---|---|
| PDE runs, 13 values of zeta (10-50) x 5 seeds, t <= 2000 (training data, cubic-implicit step), with defect detection and tracking | `sbatch slurm/submit_pde_datagen.slurm` | `scratch/conc_dx01_t2000/job_<zeta>/data1/seed_<s>/` (`nx_<id>.npy`, `ny_<id>.npy`, `c_<id>.npy`, `defects.csv`), `scratch/conc_dx01_t2000/job_<zeta>/workflow_outputs/seed_<s>/` (tracks) |
| (Inside the job) defect detection and classification | `python3 scripts/main_analyse_conc.py seed_<s> --pos_scale <dx/0.5> --png_stride <k>` (from the run folder) | `data1/seed_<s>/defects.csv` |
| (Inside the job) defect tracking | `python3 scripts/make_trajectories_defect_conc.py --seed seed_<s> --box_size <N*dx/0.5> --output_dir <dir>` (from the run folder) | `scratch/conc_dx01_t2000/job_<zeta>/workflow_outputs/seed_<s>/` (tracks) |
| Data checks, training start frames, raw (not smoothed) tracks and the rule for the defect c in the re-simulations | `sbatch train/slurm/t2000_stage1b_prep.slurm` (from `runs_t2000/`, see "Stage 2") | `scratch/conc_dx01_t2000/training_start_frames.csv`, `scratch/conc_dx01_t2000_raw/`, `scratch/conc_dx01_t2000/analysis/conc_model/c_model.json` |
| Long runs to t = 10^4, zeta 10/30/50 (Fig. coarsening (a)) | `slurm/submit_pde_datagen.slurm` with the t = 10^4 settings in its header, then `slurm/submit_job_conc_dx01_t500_post.slurm` | `scratch/conc_dx01_t10000/` |
| Runs to t = 5000 for the rate test (Fig. coarsening (b)) | `slurm/submit_pde_datagen.slurm` with the t = 5000 settings in its header; then `python3 scripts/fig2_yurke_scaling_basestyle.py` | `scratch/conc_dx01_t5000_ci/`, `results/fig2_upsilon_dx01/base_style/` |
| Low-zeta runs (zeta 0, 0.25, 0.5, 1, 2, 5; frame every 0.06) | `slurm/submit_pde_datagen.slurm` with the low-zeta settings in its header; then `python3 scripts/compute_training_start_frames.py --input_root scratch/conc_dx01_lowzeta --min_frame 10000` and `python3 scripts/build_raw_tracks_dx01.py --src scratch/conc_dx01_lowzeta --dst scratch/conc_dx01_lowzeta_raw --zetas 0 0.25 0.5 1 2 5` | `scratch/conc_dx01_lowzeta*/` |

The PDE solver `scripts/simulate_field_jax.py` is a GPU (JAX) port of the PDE code of Mondal et al. (Soft Matter, 2024; <https://github.com/soumyadeep-mondal/2024_Soft_Matter_Coarsening_dynamics_of_aster_defects_in_model_polar_active_matter>). It uses the same model, finite-difference stencil and `.in` config format. These are the changes:

- The time step runs as one fused XLA kernel on the GPU (`scripts/field_kernel_jax.py`).
- The noise comes from `jax.random` with `fold_in(key, step)`. Thus a longer run repeats the frames of a shorter run with the same seed. With noise, the result is statistically equal to the CPU code, but not bit-equal.
- The option `cubic_implicit 1` treats the term -b|p|^2 p implicitly.
- Frame ids are the step index at dt = 1e-3, so an id gives the same physical time for all dt.

The job `slurm/submit_pde_datagen.slurm` runs `scripts/run_pde_pipeline.py` for each (zeta, seed). That script writes the config, runs the PDE, finds the defects and links the tracks. The paper runs use K = 2.5, alpha = 100, v0 = 1, Df = 2.5 and noise Ta = 0.01.

**Caution:** Use the cubic-implicit step for runs past t of about 1000. The explicit step becomes unstable when |p| > 2.65 in c-rich aster cores (dx = 0.1, dt = 5e-4).

### Stage 2. Networks of the active fluid 

All active-fluid networks are trained on the PDE data to t = 2000. The training uses the files in `train/` in place of the files with the same path:

| File | Change against the file in the root |
|---|---|
| `scripts/train_GNN2_conc.py` | Large arrays stay on the host (same float32 values); optional epoch checkpoint (`GNN_EPOCH_CKPT=1`); optional skip of the final prediction pass (`GNN_SKIP_PRED=1`) |
| `scripts/capacity_test/recipe.sh` | 6 epochs (the data has 7.4x more frames than a run to t = 300) |
| `scripts/fit_conc_model_dx01.py` | Time window to t = 1999.8 |
| `slurm/submit_capacity_train.slurm`, `slurm/submit_job_joint_v19_sign.slurm` | More memory and time, checkpoint and skip flags |
| `slurm/t2000_stage1b_prep.slurm` | Checks, start frames, raw tracks and c rule of the t = 2000 data |

Set up the work copy before the training:

1. Make a work copy of the repository at `runs_t2000/` in the repository root.
2. Copy the files of `train/` over the work copy.
3. In the work copy, link `scratch/conc_dx01` to `<repo>/scratch/conc_dx01_t2000`.
4. In the work copy, link `scratch/conc_dx01_raw` to `<repo>/scratch/conc_dx01_t2000_raw`.

Submit these jobs from `runs_t2000/`:

| Step | Command | Output (in `runs_t2000/`) |
|---|---|---|
| Data preparation (Stage 1) | `sbatch slurm/t2000_stage1b_prep.slurm` | `scratch/conc_dx01/` (= `scratch/conc_dx01_t2000/`) |
| Reference network (sets the shared species mobility) | `V19_ONLY_NONE=1 sbatch slurm/submit_job_joint_v19_sign.slurm`, then `slurm/submit_job_joint_v19_sign_post_dx01.slurm` | `scratch/conc_dx01/joint_v19_sign/none/` (incl. the defect diffusivity = noise of the re-simulations) |
| Shared species mobility mu_s(t) | `python3 scripts/pairwise_test/make_shared_mobility.py` | `results/pairwise_test/active/shared_mobility.json` |
| Many-body (`c`) and two-body (`TB-8k`) networks, 3 copies each | `sbatch --array=3-5,21-23%2 slurm/submit_capacity_train.slurm` (indices: `python3 scripts/capacity_test/ct_common.py jobs c TB-8k`; flags in `scripts/capacity_test/recipe.sh`) | `results/capacity_test/models/<variant>/copy_<k>/` |
| Two-body networks with range 36 cells (pair laws) | `sbatch --array=0-1%2 slurm/submit_tb_range_train.slurm`, then `slurm/submit_tb_range_eval.slurm` | `results/tb_fit_gap/range_test/` |
| Two-body network with the charge-sign law | `sbatch slurm/submit_tb_sign_train.slurm` (it also makes the lone-pair table) | `results/tb_fit_gap/sign_test/table/tb_table_TB-8k_rc36_sign.npz` |
| Many-body networks with a zeta length scale (pair-law lens) | `LS_DATA=dx01 LS_GAUGE=mean sbatch slurm/submit_job_lscale.slurm` | `scratch/conc_dx01/joint_v20b_lscale/` |

### Stage 3. Re-simulation and evaluation (Sec. "Re-simulation and evaluation")

Submit the re-simulations from the repository root with `CT_SET=t2000`. With this setting, `scripts/capacity_test/ct_common.py` reads the networks from `runs_t2000/results/capacity_test/models` and writes to folders with the suffix `_t2000`.

| Step | Command | Output |
|---|---|---|
| Re-simulation to t = 2000 with positions (N(t), phi, g(r)) | `CT_SET=t2000 LONG_SCRIPT=scripts/capacity_test/resim_gr_t2000.py LONG_ARGS="--variants c" sbatch slurm/submit_capacity_long.slurm` (also `TB-8k`) | `results/capacity_test/sims_gr_t2000_t2000/` |
| Re-simulation to t = 10^4 (extrapolation past the training range) | `CT_SET=t2000 LONG_ARGS="--variants c --mu_modes trained" sbatch slurm/submit_capacity_long.slurm` (also `TB-8k`) | `results/capacity_test/sims_long_t2000/` |
| PDE g(r) and phi to t = 10^4 | `sbatch slurm/submit_gr_t10000_post.slurm` | `results/capacity_test/pde_gr_t10000/` |
| Channel table (Table tab:si_channels) | `python3 scripts/capacity_test/gr_chi2.py` | `results/many_body_report/gr_chi2.json` |

### Stage 4. Pair laws and pair kernels (Sec. "Effective pair interactions")

Run Stages 4 and 5 from `runs_t2000/`. Then the scripts read the t <= 2000 data and networks.

| Step | Command | Output |
|---|---|---|
| Pair-kernel fit of the data (Eq. kernel_lsq) | `SYSTEM=active sbatch slurm/submit_pairwise_kernels.slurm` | `results/pairwise_test/active/kernels/` |
| Pair-law fits (1/r, screened forms) | `python3 scripts/tb_fit_gap/pairlaw_forms.py` | `results/tb_fit_gap/active/pairlaw_forms/forms.json` |
| Kernels and effective laws in c_in bins | `python3 scripts/t2_modelfree_lens.py predict measure analyse --seeds 5 --set v20b_r0=scratch/conc_dx01/joint_v20b_lscale/pair_laws/lens_sets/r0 ... --c_edges 0 2.75 4.25 6.5 10 inf --workers 16 --n_boot 200` (the exact argv is in the `PROVENANCE.json` of the output) | `scratch/conc_dx01/joint_v20b_lscale/pair_laws/t2_lens/` |
| Low-zeta screening of the pair force | `sbatch slurm/submit_lowzeta_screening_test.slurm`, then `python3 scripts/lowzeta_screening_followup.py` | `scratch/conc_dx01_lowzeta/analysis/screening_test/` |
| Pair attraction against zeta (F4) | `python3 scripts/manybody_physics/contractility_figures.py` | `results/manybody_physics/contractility/numbers.json` |

### Stage 5. Many-body analysis and mechanism (Sec. "A hypothesis", appendices)

`slurm/submit_manybody_physics.slurm` and `slurm/submit_mechanism_tests.slurm` take their commands from the variable `STEPS`. The docstring of each script gives its command.

| Paper item | Script | Output |
|---|---|---|
| Per-copy predictions on data frames (input of the next rows) | `scripts/manybody_physics/balance_maps.py` | `results/manybody_physics/B_balance/` |
| Table tab:crowd | `scripts/manybody_physics/crowd_check.py --merge` | `B_balance/crowd_check_merge.json` |
| App. annihilation partners and rates | `scripts/manybody_physics/partners.py` (`data`, `analyse`, `lag30`, `ks`) | `results/manybody_physics/D_partners/` |
| App. coarsening at a fixed defect density | `scripts/manybody_physics/count_trend.py e0` | `E_trend/E0_summary.json` |
| Shapley split (Fig. mb_mechanism_budget) | `scripts/manybody_physics/resim_swap.py run`, `count_trend.py e2` (calls `e2_decompose.py`) | `E_trend/E2_summary.json` |
| Matched-environment test | `sbatch slurm/submit_matched_env.slurm` | `E_trend/matched_env/` |
| Approach speed against zeta_in | `scripts/manybody_physics/law_response.py`, `law_response_zgrid.py` | `E_trend/zgrid/` |
| Fig. mb_mechanism (b, c) | `scripts/manybody_physics/c_response.py run`, `analyse`, `local` | `E_trend/c_response/` |
| Halo profile c(r) | `sbatch slurm/submit_aster_saddle_angle.slurm` | `scratch/conc_dx01/analysis/aster_saddle_angle/` |
| Text numbers | `scripts/paper_checks/*.py` | printed |

### Stage 6. PDE tests with pinned defects (App. "Pinned defects in the PDE")

| Step | Command | Output |
|---|---|---|
| Isolated pinned pair (Fig. mb_pinned (a)) | `sbatch slurm/submit_pinned_pair_force.slurm configs/pinned_pair/stage1.txt post` | `scratch/pinned_pair/{runs,analysis}/` |
| Pinned pairs from data frames (Fig. mb_pinned (b)) | `STEPS='python3 scripts/mechanism_tests/t1_pde_cin.py run --shard 0/2 --halo bg' sbatch slurm/submit_mechanism_tests.slurm` (and shard 1/2), then `python3 scripts/mechanism_tests/t1_pde_cin.py analyse` | `results/mechanism_tests/T1_pde_cin/` |

### Stage 7. XY model (Sec. "Validation on XY model", App. "XY model controls")

| Step | Command | Output |
|---|---|---|
| Lattice data: quenches 1024^2 (train 0-31, validation 32-35, test 100-129) and isolated pairs | `sbatch slurm/submit_job_yurke_datagen.slurm`; lagged targets: `sbatch slurm/submit_ypw_datagen.slurm` | `scratch/xy_yurke/data/` |
| Many-body network, 3 replicas | `sbatch --array=0-2%2 slurm/submit_job_yurke_train.slurm` | `scratch/xy_yurke/train/` |
| Re-simulation and Yurke analysis | `sbatch slurm/submit_job_yurke_sim.slurm` | `scratch/xy_yurke/{sims,analysis}/` |
| Two-body networks (b0, bt, brho) and many-body copies | `sbatch --array=0-8%2 slurm/submit_ypw_train.slurm` | `results/yurke_pairwise/models/` |
| Checks and pair-kernel fit | `STAGE=prep sbatch slurm/submit_ypw_stage.slurm` | `results/yurke_pairwise/{checks,kernels}/` |
| Re-simulations and measures | `TASKS=results/yurke_pairwise/tasks/sims_01.txt sbatch slurm/submit_ypw_sim.slurm`, then `STAGE=metrics sbatch slurm/submit_ypw_stage.slurm` | `results/yurke_pairwise/{sims,metrics,verdict.json}` |
| Long run to t = 2e5 (Fig. XY control) | `sbatch slurm/submit_ypw_t2e5.slurm` | `results/yurke_pairwise/t2e5/` |
| Pair-law comparison (Fig. mb_yurke_pair_laws) | `STAGE=ymeasure sbatch slurm/submit_tb_fit_gap.slurm`, then `python3 scripts/tb_fit_gap/yurke_compare.py` and `python3 scripts/tb_fit_gap/yurke_weighting.py` | `results/tb_fit_gap/yurke/` |
| Soft-spin XY test bed | `sbatch slurm/submit_job_xy_test.slurm`; two-body copies: `MODE=xy sbatch slurm/submit_pairwise_train.slurm` | `xy_test/xy_results/`, `results/pairwise_test/xy/` |

### Stage 8. Figures

```bash
mkdir -p scratch/paper_figures
sbatch slurm/make_paper_figures.slurm          # PREP=1 also makes the shared numbers again
```

| Figure in the paper | File | Script |
|---|---|---|
| Coarsening | `mb_coarsening_combined` | `paper/pairwise_figures/make_coarsening_combined_figure.py` |
| Pipeline | `fig1_pipeline_rho` | `paper/pairwise_figures/fig1_pipeline.py` (`FIG1_DENSITY=1`) |
| XY control | `mb_yurke_pairwise_t2e5_rho` | `paper/pairwise_figures/make_yurke_pairwise_figure.py` |
| Active fluid | `mb_active_pairwise_2_rho` | `paper/pairwise_figures/make_active_pairwise_retrain.py --new_only --phi_all_zeta --density --win t150-300` |
| Pair laws | `mb_pairlaws_zeta_c` | `paper/pairwise_figures/make_zeta_story_figures.py --only pairlaws_c --pde_units` |
| Mechanism | `mb_mechanism` | `paper/pairwise_figures/make_mechanism_figure.py` |
| MACE-2D schematic | `fig_mace2d_schematic` | `paper/pairwise_figures/fig_mace2d_schematic.py` |
| XY pair laws | `mb_yurke_pair_laws` | `paper/pairwise_figures/make_yurke_pair_laws_figure.py` |
| XY coarsening | `20261029_yurke_rho` | `scripts/pairwise_test/make_report_figures.py --only yurke --density` |
| Species channels | `mb_active_channels` | `paper/pairwise_figures/make_active_pairwise_figure.py` |
| Fixed density | `mb_mechanism_chain_rho` | `paper/pairwise_figures/make_mechanism_figure.py --layout chain --density` |
| Shapley split | `mb_mechanism_budget` | `paper/pairwise_figures/make_mechanism_figure.py --layout budget` |
| Pinned defects | `mb_pinned` | `paper/pairwise_figures/make_pinned_figures.py` |

`paper/pairwise_figures/figure_numbers.json` holds the numbers that the figure scripts compute. Several numbers of the text come from it. Some figure scripts read keys that other scripts write. With `PREP=1`, the job runs these scripts first, in the correct order.

---

## Notes

- **Pre-registered rules.** The re-simulation test, the cutoff test, the XY two-body test and the many-body study used decision rules that were written before the runs (`results/*/DECISION_RULE.md`, `RULE.md`, `PREREG.md`). The deviations from these rules are in `DEVIATIONS.md` in the same folders. `metrics_ct.py` writes the SHA-256 of the rule file into its verdict.
- **Provenance.** Many analysis scripts write a `PROVENANCE.json` (inputs, arguments, time) next to their outputs (`src/provenance.py`).
- **Helper modules.** Some modules in `scripts/` are imported for one or two functions only (stage "8 Helpers" in the file header). They are in the repository so that all imports work.
- **Node budget.** The array jobs use `%2` (at most two tasks at a time). Keep this throttle on a shared cluster.
