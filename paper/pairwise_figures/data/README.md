# Data of the pairwise figures

This folder holds the data for the notebook `../plot_figures.ipynb`. Each file holds the arrays that one figure (or a group of figures) shows. The files do not hold the raw data, because the raw data is too large.

- The scripts in `../export/` make these files from the raw data. Each section below gives the export script and the raw source of each file.
- The `.npz` files load with `np.load(path, allow_pickle=False)`. They hold no Python objects.
- Read the `.csv` files with `pandas.read_csv(path, float_precision="round_trip")`. This option reads each float exactly.
- The notebook makes figures that are pixel-identical to the PNG files in `paper/pairwise_figures` (test of 2026-11-06).

**Do not edit these files by hand.** To change the data, change the export script and run it again (see `../export/export_all.slurm`).

## Data of `fig1_pipeline`, `mb_yurke_pairwise` and `mb_cutoff32_Nt`

- `fig1_pipeline.npz` (0.24 MB). Source: `scratch/conc_dx01/job_30.0`, seed 1, frame 100200 ($\zeta=30$, $t=100.2$). Export script: `export/export_fig1_pipeline.py`. The window is $34\le x<58$, $36\le y<60$ (PDE units). The window coordinates start at 0.
  - `c_win` (240, 240): the concentration c on the dx = 0.1 grid. The rows are y.
  - `quiver_x`, `quiver_y` (15, 15): the positions of the arrows (PDE units).
  - `quiver_px`, `quiver_py` (15, 15): the polarisation p at the arrows.
  - `p_ref`: the 95th percentile of $|p|$ in the window. The arrows show $p/p_{\rm ref}$.
  - `defect_x`, `defect_y`, `defect_kind` (16 values): the defects in the window. The kinds are `in`, `out` and `sad`.
  - `L` (24), `rc` (10, the GNN cutoff of 20 cells), `zeta`, `t`.
- `mb_yurke_pairwise.npz` (0.04 MB). Source: `results/yurke_pairwise/sims/{c,b0,bt}_noiseon` and `scratch/xy_yurke/data/coarsen_L1024` (test seeds 100-129). Export script: `export/export_yurke_pairwise.py` (loaders of `scripts/yurke_pairwise/metrics.py`). Time is in iterations. Lengths are in lattice units.
  - `t` (R): the record times.
  - `N_field_seeds` (30, R): the defect count of each field seed.
  - `N_c`, `N_b0`, `N_bt` (R): the mean defect count of each model (mean over 30 seeds).
  - `eq14_N_<x>`, `eq14_y_<x>`: the points $(N, -\dot N/N^2)$ of the Yurke Eq. 14 plot, for x = `field`, `c`, `b0`, `bt`. The points have $N\le 10^4$.
  - `eq13_K`, `eq13_Nc`: the Eq. 13 fit to the mean field count ($K$ and $N_c = L^2/R_c^2$).
  - `x_centres` (25): the bin centres of $x = r\sqrt{N}/L$.
  - `g_opp_<x>`, `g_like_<x>` (25): $g(x)$ for opposite and like charges, window $t=10^4$ to $10^5$. NaN means that the bin has no pairs.
- `mb_cutoff32_Nt.npz` (0.04 MB). Source: `results/cutoff32_test/sims/<arm>/noiseon`. Export script: `export/export_cutoff32.py` (loader `Runs` of `scripts/pairwise_test/metrics.py`). Time is in PDE units.
  - `zeta` (3): 10, 30, 50.
  - `t` (3, 882): the time for each $\zeta$.
  - `N_data` (3, 882, 3): the PDE data. The last axis is out-asters, in-asters, saddles. Each value is the mean over the seeds 1-5.
  - `N_<arm>` (3, 882, 3): the particle simulation with the GNN `<arm>`, with the same layout. The arms are `TB-8k_rc20`, `TB-8k_rc32` (two-body) and `c_rc20`, `c_rc32` (many-body).

## Active system (`mb_active_pairwise`, `mb_active_channels`)

Source: `results/capacity_test/sims/<model>/copy_<k>/noiseon/zeta<z>_seed_<s>.npz` (the rollouts of the capacity test). The models are `c` (full GNN) and `TB-8k` (pair law). Each model has 3 copies (k = 0, 1, 2) and 5 seeds (s = 1 to 5). The script `export/export_active_pairwise.py` makes the two files. It uses the loaders of `scripts/capacity_test/make_report_figures.py` and the functions of `make_active_pairwise_figure.py`. Lengths and times are in PDE units. In the data keys, `tb8k` is the model `TB-8k`.

- `mb_active_pairwise.npz`:
  - `zeta_main`: the zeta of the main panels (30). `zetas`: the 13 zetas of the insets (10 to 50).
  - `t`: the time of each frame (882 frames, t = 35.4 to 299.7).
  - `counts_data`: the PDE species counts at `zeta_main`, shape (5 seeds, 882, 3). The species order is out-aster, in-aster, saddle.
  - `counts_sim_c`, `counts_sim_tb8k`: the species counts of the model rollouts at `zeta_main`, shape (15, 882, 3). The 15 runs are 3 copies x 5 seeds.
  - `counts_data_end`, `counts_sim_end_c`, `counts_sim_end_tb8k`: the species counts at the last frame for each zeta, shape (13, 5, 3) and (13, 15, 3).
  - `r`: the bin centres of g(r) (40 bins of width 0.5, r < 20). `r_max`: 20.
  - `h_data`, `idl_data`: the PDE pair counts and the ideal-gas pair counts at `zeta_main` for 150 <= t < 300, summed over the 5 seeds, shape (6 channels, 40).
  - `h_c`, `idl_c`, `h_tb8k`, `idl_tb8k`: the same counts for the model rollouts, summed over the 3 copies and the 5 seeds.
  - `ch_opp` (2, 4) and `ch_like` (0, 1, 3, 5): the channels of opposite and like charges. The channel order is out-out, out-in, out-saddle, in-in, in-saddle, saddle-saddle. g(r) of a set of channels = (sum of h) / (sum of idl).
  - `rmse_opp_*`, `rmse_like_*`: the RMSE of g(r) against zeta (13 values) for `c`, `tb8k` and `noise`. `noise` is the noise level of the PDE g(r) (bootstrap of the 5 seeds, 1000 resamples, generator seed 20261104). These values are equal to the key `active_pw_rmse_vs_zeta` of `figure_numbers.json`.
- `mb_active_channels.npz`:
  - `zeta_main`, `r`, `h_data`, `idl_data`, `h_c`, `idl_c`, `h_tb8k`, `idl_tb8k`: the same arrays as in `mb_active_pairwise.npz`.
  - `channel_names`: the name of each of the 6 channels. `ch_order`: the order of the panels (opposite charges first, then like charges).

## Data of `mb_pairforce_contractility` and `mb_screening_length`

The script `export/export_contractility.py` makes these files. It does the calculations of `make_contractility_figures.py` and of `scripts/manybody_physics/contractility_figures.py`. Units: PDE units (length = 0.5 × cells, velocity = (0.5 / 0.3) × cells per frame), if the list does not give a different unit. Read the CSV files with `float_precision="round_trip"` to get each float exactly.

- `mb_pairforce_contractility_kernels.csv`: model-free pair kernels of the data. Columns: `channel` (`in<-sad`, `sad<-in`, `out<-sad`, `sad<-out`), `zeta`, `r` (1 to 10), `attraction` (= −F), `attraction_sd`. Only band 1 (mean defect spacing 10–14 cells), nodes with 30 or more pair samples, and finite F. Source: `scratch/conc_dx01_lowzeta/analysis/screening_test/kernels.csv`.
- `mb_pairforce_contractility_gnn_r0.csv`: effective law of the many-body GNN at r0 = 2, mean of the replicas `v20b_r0`–`v20b_r2`, band 1, all c bins. Columns: `channel`, `zeta`, `attraction`. Source: `scratch/conc_dx01/joint_v20b_lscale/pair_laws/t2_lens/kernels.csv` (held-out seed, tag `lens`).
- `mb_pairforce_contractility_local.csv`: in-aster ← saddle attraction of the data at r0 = 2, band 5, for each bin of the in-aster concentration. Columns: `zeta`, `cbin`, `c_lo`, `c_hi` (bin edges; the last open bin stops at 15), `attraction`, `attraction_sd`. Only points with attraction > 0 and sd < 0.5 × |F|. Source: as the previous file.
- `mb_pairforce_contractility.json`: `zeta_curves` (zeta values of panels a–d), `r0` (2.0), `fit_local` (weighted fit ln(−F) = a + b ln ζ + d ln c_mid of panel f: `b_zeta`, `d_c`, the 95 % bootstrap intervals `b_ci` and `d_ci` of 1000 resamples, `collapse_on_zeta_c`).
- `mb_screening_length_medium.csv`: screening length of the medium. Columns: `arm` (`low`, `full_T10`, `full` (t = 3), `frozen` (c frozen)), `zeta`, `lam`, `lam_lo`, `lam_hi`, `flag` (`ok`, or `gt` if the length is a lower bound). Source: `scratch/conc_dx01/analysis/screening_response/lambda_vs_zeta.csv`.
- `mb_screening_length_pairforce.csv`: screening length of the in-aster ← saddle pair force at low zeta (K1 fit). Columns: `band` (3, 4), `zeta`, `lam`, `lam_lo`, `lam_hi`. Source: `scratch/conc_dx01_lowzeta/analysis/screening_test/followup/ratio_lengths.csv` (cells, multiplied by 0.5).
- `mb_screening_length_charge.csv`: net charge Q(R) around a defect in the data, for each zeta and time window. Columns: `zeta`, `window` (`t35-75`, `t75-150`, `t150-300`), `R_half` (first R with Q ≤ 1/2), `R_min` (first minimum of Q), `Q_min`, `ell` (mean defect spacing). The lengths are in cells. Source: `results/manybody_physics/A_screening/A_arrays.npz` through `charge_lengths()`.
- `mb_screening_length_gnn_ell.csv`: length collapse ℓ(ζ) of the v20b GNN, relative to ζ = 20 (no unit). Columns: `zeta`, `ell_mean`, `ell_min`, `ell_max` over the arms `ls_i1`, `ls_ith`, `ls_i1s`. Source: `scratch/conc_dx01/joint_v20b_lscale/report/ell_table.csv`.
- `mb_screening_length_twist.csv`: twist that the medium keeps (m = 1, response time 10, arms `low` and `full_T10`), mean with weights n. Columns: `zeta` (> 0), `cbin` (1–6), `c_lo`, `c_hi`, `R_loc` (no unit). Source: `scratch/conc_dx01/analysis/screening_response/local_response.csv`.
- `mb_screening_length.json`: `exponents_zeta_10_50` (log-log slopes for ζ = 10–50: `medium`, `c_frozen`, `R_half`, `ell`, `GNN`), `R_loc_zeta0` (R_loc at ζ = 0), `R_loc_slope_zeta_c_ge_5` (log-log slope of R_loc against ζc for ζc ≥ 5, for ζ ≤ 2 and ζ ≥ 10).

## Data of the two-body GNN table figures

The script `export/export_tb_table.py` writes these files. The arrays are in cell units: length in cells, velocity in cells per frame. The mobility is divided out ($\mu = 1$, $t = 100$). The notebook changes them to PDE units (length × 0.5, velocity × 0.5/0.3).

- `tb_table.npz` (0.2 MB). The four figures use it.
  - `channels` (7): `in<-sad`, `sad<-in`, `out<-sad`, `sad<-out`, `out<-out`, `in<-in`, `sad<-sad` ("receiver <- source"). The in-aster uses the bin $c_{\rm in} = 4.25$–$6.5$.
  - `zetas` (12): the training values of $\zeta$, 10 to 50 (not 17).
  - `r` (95): the grid of the GNN table, in cells.
  - `T` (3, 12, 7, 95): the lone-pair table of the two-body GNN (TB-8k), for each copy, $\zeta$, channel and $r$.
  - `nodes` (36): the nodes of the pair-kernel fit, in cells.
  - `W`, `se` (12, 7, 36): the pair-kernel fit of the data (seeds 1–4) and its jackknife error.
  - Source: `results/manybody_physics/contractility/tb_table/tb_table.npz` and `data_err.npz`.
- `mb_tb_table_vs_fits.npz` (3 kB): $F(r_0 = 4$ cells$)$ against $\zeta$ for the 4 opposite-charge channels.
  - `channels` (4); `tb`, `tb_sd` (4, 12): mean and SD of the GNN copies; `fit`, `fit_se` (4, 12): the fit and its error.
  - Source: key `r0` of `results/manybody_physics/contractility/tb_table/tb_vs_fit.json`.
- `mb_tb_insad_outsad.json` (1 kB): the $\zeta$ exponents of $|F(r_0 = 4$ cells$)|$ for the 4 opposite-charge channels.
  - Keys `fit_exp`, `fit_exp_se` (data) and `tb_exp`, `tb_exp_sd` (GNN). The exponents do not depend on the units.
  - Source: `results/manybody_physics/contractility/tb_table/exponents.json` (`scripts/manybody_physics/tb_exponent_ci.py`).
- `mb_tb_insad_outsad_scaled.json` (9 kB): the scale factors $s$ = data / GNN for the 4 opposite-charge channels.
  - For each channel: `s`, `se` (one $s$ for all $\zeta$), `gap_before`, `gap_after` (relative error), `per_zeta` (`s`, `se` at each $\zeta$, $r$ = 3–16 cells) and `per_zeta_bands` (the same for $r$ = 3–8 and 8–16 cells).
  - `window_cells`: the $r$ window of the fit, in cells.
  - Source: `results/manybody_physics/contractility/tb_table/scale_fit.json` (`scripts/manybody_physics/tb_scale_fit.py`).
- `mb_kernel_weighting.npz` (54 kB): the pair-kernel fit with two weightings, for the 4 opposite-charge channels.
  - `channels` (4), `zetas` (12), `nodes` (36).
  - `W_ols`, `SE_ols` (12, 4, 36): equal weights. `W_trainer`, `SE_trainer` (12, 4, 36): the weights of the trainer, $\mu^2/n_s$.
  - Source: `results/manybody_physics/contractility/kernel_weighting/weighting.npz` (`scripts/manybody_physics/kernel_weighting_test.py`).

## Data of `mb_tb_fit_gap`, `mb_tb_yurke` and `mb_yurke_pair_laws`

- `mb_tb_fit_gap.json` (4 KB): panels (a)-(c) of `mb_tb_fit_gap`. Lengths are in cells.
  - `classes_R`, `R_cells`: the range classes R12-R36 and their range R.
  - `rows`: for each class (and `env16`, the TB class): `T_TBmean`, `T_table`, `T_TB10ep`, `T_C4`, `T_C3` (median model / fit) and `cv_rel`, `h5_rel` (relative loss change against the 36-cell fit, as a fraction).
  - `loo_dL_rel`: the relative loss change of a fit with one seed less.
  - `TB_lens_dL_rel`: the held-out loss change of the TB-8k lens.
  - `R_lens_planted`: model / known law of the planted runs C1 and C2.
  - Source: `results/tb_fit_gap/active/range_class/range_class.json`, `spectral/spectral.json`, `lens/lens_report.json`.
- `mb_tb_fit_gap.npz` (9 KB): panels (d)-(f) of `mb_tb_fit_gap`, at $\zeta = 30$, for the 3 channels in `channel`. Lengths are in cells and forces in cells per frame.
  - `r` (36 nodes), `r_table` (95 nodes).
  - `W_data`, `SE_data`: the fit with range 36 cells and its jackknife SE (3, 36).
  - `W_env16`: the fit in the TB class. `W_TB_lens`: the TB-8k lens (mean of 3 copies). `W_TB0cbin`: the TB0 lens with binned in-aster c.
  - `W_clin`, `SE_clin`: the fit in the TB class with a linear c term in each bin, and its SE.
  - `T_table`: the TB-8k lone-pair table (mean of 3 copies) (3, 95).
  - Source: `results/tb_fit_gap/active/{lens/lens.npz, range_class/range_class.npz, c_linear/c_linear.npz}` and `results/manybody_physics/contractility/tb_table/tb_table.npz`.
- `mb_tb_yurke.npz` (180 KB): Yurke XY pair laws for `opp` (mean of + <- - and - <- +) and `like` (mean of + <- + and - <- -). Lengths are in l.u. and forces in l.u. per iteration. Attraction is negative.
  - `r` (960 nodes), `a_centres` (mean spacing of the 6 bands).
  - `F_b0_<k>` (2 copies, 960): the b0 lone-pair table.
  - `W_rows_<k>`, `SE_rows_<k>`: the pooled fit with receiver weights and its 4-group seed-jackknife SE.
  - `W_frames_<k>`, `SE_frames_<k>`: the pooled fit with frame weights and its SE.
  - `W_band_<k>` (6, 960): the fit of each spacing band.
  - `coulomb_A`, `C_eq9`, `R_c`: the constants of the curves $A/r$ and $C/[2r\ln(r/R_c)]$.
  - Source: `results/tb_fit_gap/yurke/yurke_compare.npz` and `results/tb_fit_gap/yurke/weighting/weighting.npz`.
- `mb_tb_yurke.json` (3 KB): panel (d) of `mb_tb_yurke`. For each fit mode (`rows`, `frames`, bands `0`-`5`) and each charge channel: `n_det` (number of determined cells) and `median_ratio` (median b0 / fit for r = 2-64 l.u.). Source: `results/tb_fit_gap/yurke/weighting/weighting.json`.
- `mb_yurke_pair_laws.npz` (47 KB): `r`, `F_b0_<k>`, `W_frames_<k>` and `coulomb_A`, as in `mb_tb_yurke.npz`. Source: the same two npz files.

