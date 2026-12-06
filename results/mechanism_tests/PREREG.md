# Mechanism tests T1-T4: rules (pre-registered)

Written 2026-11-21, before any T1, T2 or T3 run and before any T4 analysis.
The thresholds in this file do not change after a run. Changes go to DEVIATIONS.md.

Status at the time of writing:
- The T4 network data for zeta_in = 30 and 50 exist
  (results/manybody_physics/E_trend/c_response/local_zgrid/). Only the overlap check was read
  (zeta_in = 50 equals local_dense to 7e-8 cells/frame). No T4 result was looked at.
- tests/test_pinned_multi.py passes (patch crop keeps the stored pinned-pair force to 1.4e-5 F0;
  four-defect zeta = 0 force = -dE/dX of the Poisson field to 1.5 %).

## Purpose

The "Possible mechanism" text got two objections:
1. Eq. (push) predicts a push larger than the pull, but the data show attraction. The "partial wall" is
   a free correction.
2. The network c_in test shows network sensitivity, not a physical wall.

## Common definitions

- Pairs: the 517 mutual-nearest in-aster--saddle pairs of c_response.npz (r = 1-4 PDE, 15 frames).
- F_C = 2 pi K / r (Coulomb scale at the pair distance r, PDE units, K = 2.5).
- F_sad = tweezer force on the saddle along the unit vector saddle -> aster (> 0 = attraction).
  F_in = force on the in-aster along in-aster -> saddle (> 0 = attraction).
- s grid: 0.5, 0.71, 0.84, 1, 1.19, 1.41. zeta grid (PDE and network): 10, 20, 50 (T4 also 30).
- Bootstrap: 2000 resamples of the 15 frames (cluster bootstrap), pairs inside each frame kept together.
  sigma = bootstrap standard deviation. RNG seed 20261121.
- Valid pair: setup succeeded, status converged or T_max with last per-chunk change < 1e-2 F_C,
  and no change of the plaquette charge count in any variant. The count of excluded pairs is reported.

## T1: the c_in test in the PDE (517 pairs, frozen c, all defects pinned)

Primary readout, per zeta: the slope b_sad(zeta) of D_sad(s) = [F_sad(zeta, s) - F_sad(zeta, 1)] / F_C
against ln s (least squares over the six s, per pair), then the mean over valid pairs.

- PASS-cause: b_sad < 0 at >= 3 sigma at all three zeta, AND b_sad(10) > b_sad(20) > b_sad(50)
  (the magnitude increases with zeta).
- FAIL: |b_sad| < 2 sigma at all three zeta. Then the network response has no PDE cause in the frozen
  field.
- Otherwise: PARTIAL (report which zeta pass).

Comparison with the network (AGREE): the relative response
  rho_PDE(zeta) = [<F_sad(1.41)> - <F_sad(0.71)>] / (ln 2 <F_sad(1)>)
  rho_NET(zeta) = [<u_sad(1.41)> - <u_sad(0.71)>] / (ln 2 <u_sad(1)>)  (per copy, six full copies)
  AGREE if 0.5 <= rho_PDE / mean_copies(rho_NET) <= 2 at all three zeta. If <F_sad(1)> <= 0 at a zeta,
  the ratio is NOT COMPARABLE there (a repulsive mean static force has no relative response).
  The same readouts for the in-aster side are reported (descriptive).

Side readout (objection 1, descriptive): at s = 1, the fraction of pairs with F_sad(zeta) < 0
(repulsive), and P/L(zeta) = [<F_sad(0)> - <F_sad(zeta)>] / <F_sad(0)>.

Wall readout: phi = (loc - pass)/(1 - pass) on the circle rho = 1.0 PDE round the saddle (rho = 0.6
for r < 1.6). In the r bins [1,2), [2,3), [3,4) PDE and at each zeta (s = 1), compare
  <phi 8K/lambda_h>  with  the measured excess <F_sad(0) - F_sad(zeta)>.
  WALL-MEASURED if the ratio predicted/measured is in [0.5, 2] in every bin with >= 20 pairs, at all zeta.
  Also report phi against s (descriptive; the push prediction is that phi rises with s).

## T2: the correction without a free parameter

Predicted P/L(zeta) = <phi 8K/lambda_h> / <F_sad(0)> (phi, lambda_h from the T1 fields only, s = 1).
Compare with:
  (a) the PDE-measured P/L of T1;
  (b) the network-implied P/L = 2|R| / (1 + 2|R|), R = closing response of each full copy at the zeta;
  (c) the zeta growth P(50)/P(10): sqrt(5) = 2.24 for Eq. (push).
QUANTITATIVE if the prediction is inside the min-max range of (b) over the six copies at all three zeta.
Otherwise QUALITATIVE. (a) and (c) are reported in both cases.

## T3: clean box with extra defects or a background c (frozen c)

Box dx = 0.25, N = 256 (L = 64), drained halo c = A exp(-r/2.5) + c_far, c_local0 = 5, pair d = 10 cells,
zeta = 10 and the zeta = 0 reference, rpin 0.5. Readout per configuration: ratio
F_sad(10)/F_sad(0) (pair alone: about -2.3).
  (a) Two extra neutral dipoles (+1/-1, 4 cells apart, no c), centres at distance D from the saddle,
      D = 24, 16, 12, 9, 7, 5 cells, 6 random placements each.
  (b) A Gaussian random background c (correlation length and standard deviation from the 15 T1 frames,
      sites > 7.5 PDE from any in-aster), amplitude A = 0, 0.25, 0.5, 1, 1.5 x the measured std,
      6 realisations each.
  (c) Both at the data level (D = mean nearest-neighbour spacing of the 15 frames, A = 1).
D* (A*) = the largest D (smallest A) where the mean ratio is > 0 (attraction again).
"Responsible" = the effect whose data level gives a mean ratio > 0. If neither alone: "neither alone";
then (c) decides "together" or "neither".

## T4: zeta*c collapse in the network

Data: the six full copies, the 517 pairs, zeta_in = 10, 20, 30, 50 x the seven dense s (0.5 ... 2).
Closing speed v = u_in + u_sad, pair mean inside c_in terciles (cut at the c_in tertiles of the 517 pairs).
Model: v = f(x), x = alpha ln zeta + ln s + ln c_bar (c_bar = mean c_in of the tercile), f = cubic smoothing
spline in x (one f for all points of a copy). alpha by least squares on a grid 0 ... 2 (step 0.01).
- COLLAPSE (Eq. push form): the copy-bootstrap 95 % interval of alpha contains 1.
- NO-COLLAPSE: otherwise; report alpha and its interval.
The same fit is done on the T1 PDE forces F_sad (descriptive). In the PDE the halo part is exactly
invariant under zeta <-> s inside r = 5; only the background breaks the invariance.
