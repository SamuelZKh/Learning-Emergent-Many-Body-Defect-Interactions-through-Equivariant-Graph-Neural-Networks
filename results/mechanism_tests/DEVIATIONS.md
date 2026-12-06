# Deviations from PREREG.md

1. (2026-11-21, before any T4 result was read) T4 "cubic smoothing spline": a smoothing spline with a
   GCV penalty picks a different penalty at each alpha, so its RSS values are not comparable across
   alpha. T4 uses a least-squares cubic B-spline in x with two interior knots at the x tertiles
   (refitted at each alpha). alpha = argmin RSS. This is a cubic spline with a fixed flexibility.

2. (2026-11-21, after the T1 pilot on pairs 0-9, before the full T1 run) Halo rescale form. The plan
   form c' = c (1 + (s - 1) w) also scales the background c (about 0.18) inside the taper ring
   r = 5-7.5. This puts an extra field zeta (s - 1) c grad w into the ring. For s = 0.5 it points against
   the aster pattern and nucleates defect pairs at zeta = 50 (pilot: 10 of 190 variant rows nucleate;
   with the bg form 2 of 190). The primary T1 run therefore uses the bg form
   c' = c + (s - 1) w (c - c_bg), c_bg = the median c on the annulus 6-8 PDE round the in-aster.
   This changes only the halo excess. c_in' = s c_in + (1 - s) c_bg, about 3 % off s c_in (c_bg ~ 0.2,
   c_in ~ 2.5-5). The mult form is run as a sensitivity check (pilot: the D values differ, median |D|
   0.53 against 0.32; both are reported).
   Pilot checks (also before the full run): float32 = float64 to 3e-4 in D; half-width 12 = 16 to 1e-5 in
   D; t_min = 150 = the short runs to 1e-7 in D. The charge count skips 3 sites inside the band edge (a
   plaquette next to the fixed band changed the count once at zeta = 0).

3. (Same time) Validity rule. The PREREG rule drops a whole pair if any of its 19 variants nucleates.
   Nucleation happens where the push is strongest (zeta = 50, s = 1.41). Dropping whole pairs would remove
   most strong-response pairs and bias the test. New rule: a variant (pair, zeta, s) is valid if it
   converged (or its last chunk change < 1e-2 F_C) and its charge count did not change. The slope of a
   pair at a zeta uses its valid s points; it needs s = 1 and >= 3 other valid s, else the pair is dropped
   at that zeta. The zeta = 0 reference must be valid. The ratio readouts (rho, P/L, wall) use the pairs
   valid at the s values they need. The number of nucleated variants per (zeta, s) is reported as a
   result: in the frozen field, a nucleation means that no static state with these pins exists.
