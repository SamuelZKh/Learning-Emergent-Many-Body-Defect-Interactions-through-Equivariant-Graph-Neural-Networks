#!/usr/bin/env python3
# =============================================================================
# tests/test_polarization_locking.py
#
# Pipeline stage : 7 PDE tests
# Paper use      : Unit test of src/polarization_locking.py (run by
#                  submit_aster_saddle_angle)
# Run by         : slurm/submit_aster_saddle_angle.slurm
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Checks for src/polarization_locking.py (aster phase-locking test).

Run on a compute node:
  srun -p standard -N1 -n1 -c 4 -t 00:20:00 python3 tests/test_polarization_locking.py

Covers:
  1. Riccati regular solution vs the exact constant-mu answer I_m(mu r),
     m = 0..3 (log-derivative and u ratios), and mu = 0 -> r^m.
  2. Riccati vs an independent finite-difference BVP (u(0)=0 / u'(0)=0,
     u(d)=1) on the Eq. 7.1 exponential-halo mass, where P1 spans many decades.
  3. A synthetic bare aster+saddle field on the 1000^2, dx=0.1 grid (arbitrary
     angle, x != y, and a pair straddling the periodic seam, in- and
     out-aster) recovers a_m = (r/d)^m/m; a0 and the cos terms vanish.
     This is the axis/rotation/sign check.
  4. gpar units/sign: on a synthetic zero-flux halo round an in-aster the
     direct mass equals Eq. 7.1 (and an out-aster well gives the same).
  5. Event selection: minimum image across the seam, isolation rule.
  6. p1_over_bare = 1 at mu = 0.
"""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
from scipy.linalg import solve_banded  # noqa: E402
from scipy.special import ive  # noqa: E402

from src import polarization_locking as pl  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    if not ok:
        fails.append(name)


# -- 1. constant mu vs Bessel ---------------------------------------------------
rp = np.array([0.0, 50.0])
for mu in (0.3, 1.0, 3.0):
    for m in range(0, 4):
        rg, y, lnu = pl.regular_logderiv(rp, np.full(2, mu * mu), m, r_end=20.0)
        sel = (rg > 0.5) & (rg < 15)
        z = mu * rg[sel]
        y_ex = mu * 0.5 * (ive(m - 1, z) + ive(m + 1, z)) / ive(m, z)
        err_y = np.max(np.abs(y[sel] / y_ex - 1))
        # ln[I_m(mu r)/I_m(mu r1)] with exponential scaling undone
        r1, r2 = 1.0, 12.0
        ln_ex = (np.log(ive(m, mu * r2)) + mu * r2) - (np.log(ive(m, mu * r1)) + mu * r1)
        ln_num = np.interp(r2, rg, lnu) - np.interp(r1, rg, lnu)
        check(f"Riccati = Bessel  mu={mu} m={m}", err_y < 1e-6 and abs(ln_num - ln_ex) < 1e-5,
              f"max|y/y_ex-1|={err_y:.1e}  dlnu={ln_num - ln_ex:.1e}")
for m in (1, 2, 3):
    rg, y, lnu = pl.regular_logderiv(rp, np.zeros(2), m, r_end=20.0)
    ln_num = np.interp(10.0, rg, lnu) - np.interp(2.0, rg, lnu)
    check(f"mu=0 gives r^m (m={m})", abs(ln_num - m * np.log(5.0)) < 1e-6, f"{ln_num:.8f}")


# -- 2. variable mu vs finite-difference BVP -------------------------------------
def fd_bvp(mu2_fun, m, d, n=40000):
    h = d / n
    r = np.arange(n + 1) * h
    ri = r[1:-1]
    lo = 1 / h ** 2 - 1 / (2 * h * ri)
    di = -2 / h ** 2 - (m * m / ri ** 2 + mu2_fun(ri))
    up = 1 / h ** 2 + 1 / (2 * h * ri)
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = up[:-1]
    ab[1] = di
    ab[2, :-1] = lo[1:]
    b = np.zeros(n - 1)
    b[-1] = -up[-1] * 1.0            # u(d) = 1
    if m == 0:                        # u'(0) = 0: ghost u_{-1}=u_1 folded into row 0
        ab[1, 0] += lo[0]             # u_0 ~ u_1 (first-order, fine at h ~ 2e-4)
    u = solve_banded((1, 1), ab, b)
    return ri, u


for zeta, c0, d in ((10.0, 5.0, 8.0), (30.0, 5.0, 10.0), (50.0, 3.0, 6.0)):
    rpf = np.linspace(0, 30, 3001)
    mu2p = pl.mu2_eq71_literal(zeta, c0, rpf)
    for m in (0, 1, 2, 3):
        rg, y, lnu = pl.regular_logderiv(rpf, mu2p, m, r_end=20.0)
        ri, u = fd_bvp(lambda r: pl.mu2_eq71_literal(zeta, c0, r), m, d)
        rr = np.array([1.0, 2.0, 3.0, 5.0, d - 1.0])
        ln_fd = np.log(np.interp(rr, ri, u))
        ln_ric = np.interp(rr, rg, lnu) - np.interp(d, rg, lnu)
        ok = np.isfinite(ln_fd)
        err = np.max(np.abs(ln_fd[ok] - ln_ric[ok]))
        check(f"Riccati = FD BVP  zeta={zeta:g} c0={c0:g} d={d:g} m={m}", err < 2e-3,
              f"ln u(r)/u(d) at r={rr.tolist()}: {np.round(ln_ric, 2).tolist()}  max|diff|={err:.1e}")


# -- 3. synthetic bare pair -------------------------------------------------------
N, dx = 1000, 0.1
spc = pl.CELL_PHYS / dx
box = N / spc
I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
Xc, Yc = I / spc, J / spc                           # cells, axis 0 = x


def pair_field(xa, ya, d, ang, species):
    xs, ys = (xa + d * np.cos(ang)) % box, (ya + d * np.sin(ang)) % box
    za = pl.min_image(Xc - xa, box) + 1j * pl.min_image(Yc - ya, box)
    zs = pl.min_image(Xc - xs, box) + 1j * pl.min_image(Yc - ys, box)
    th0 = np.pi if species == "in_aster" else 0.0
    th = np.angle(za) + th0 - np.angle(zs) + np.angle(-d * np.exp(1j * ang))
    c = 1.0 + 0.0 * th
    return np.cos(th), np.sin(th), c, xs, ys


r_edges = np.arange(0.0, 20.0 + 1e-9, 0.2)
for xa, ya, d, ang, sp in ((83.37, 121.91, 8.3, 0.7, "in_aster"),
                           (198.6, 3.2, 6.1, 2.5, "in_aster"),
                           (51.13, 140.42, 9.7, -1.9, "out_aster")):
    nx, ny, c, xs, ys = pair_field(xa, ya, d, ang, sp)
    ev = pl.select_events(np.array([xa, xs]), np.array([ya, ys]),
                          np.array([sp, "saddle"]), box)
    check(f"selection finds the pair ({sp}, seam={xa > 190})", len(ev) == 1
          and abs(ev[0]["d"] - d) < 1e-9 and abs(pl.wrap(ev[0]["alpha_s"] - ang)) < 1e-9,
          f"{ev}")
    s = pl.event_sites(nx, ny, c, xa, ya, ev[0]["alpha_s"], sp, spc, 20.0)
    acc = pl.Accum(r_edges, polar=True)
    acc.add(s, ev[0]["d"])
    coef = pl.solve_harmonics(acc.gram, acc.rhs)[:, :, pl.LS_F.index("delta")]
    rm = pl.radial_means(acc.rad)["r"]
    sel = (rm >= 1.0) & (rm <= d - 1.0)
    errs = []
    for m in (1, 2, 3):
        a = coef[sel, pl.BASIS.index(f"s{m}")]
        errs.append(np.max(np.abs(a - pl.bare_harmonic(rm[sel], d, m))))
    rel1 = np.max(np.abs(coef[sel, pl.BASIS.index("s1")] / pl.bare_harmonic(rm[sel], d, 1) - 1))
    # a0 and the cos terms vanish by symmetry; what is left is leakage of the
    # unfitted m > 3 harmonics ((r/d)^4/4 ~ 0.15 at r = d - 1) through the
    # non-uniform alpha sampling of a 0.2-cell ring -- small inside d/2.
    inner = sel & (rm <= d / 2)
    cos_idx = [0] + [pl.BASIS.index(f"c{m}") for m in range(1, pl.M_MAX + 1)]
    junk_in = np.max(np.abs(coef[inner][:, cos_idx]))
    junk = np.max(np.abs(coef[sel][:, cos_idx]))
    check(f"bare pair a_m = (r/d)^m/m  ({sp}, xa={xa}, ang={ang})",
          # 4e-3: with 2*M_MAX+1 = 13 basis functions the ~30-site rings at r ~ 1 cell
          # alias lattice structure into the forbidden terms (0.5% of a1 at r = d/2)
          rel1 < 0.01 and max(errs) < 0.01 and junk_in < 4e-3 and junk < 0.015,
          f"rel err a1 {rel1:.1e}; abs err a1..3 {np.round(errs, 4).tolist()}; "
          f"a0/b_m {junk_in:.1e} (r<=d/2), {junk:.1e} (r<=d-1)")
    check(f"core cos(delta) ~ 1 ({sp})", pl.core_cos(s) > 0.95, f"{pl.core_cos(s):.3f}")


# -- 4. gpar sign and units ------------------------------------------------------
zeta = 20.0
for sp, c0 in (("in_aster", 6.0), ("out_aster", 0.2)):
    xa, ya = 77.7, 33.3
    rr = np.hypot(pl.min_image(Xc - xa, box), pl.min_image(Yc - ya, box))
    sgn = -1.0 if sp == "in_aster" else 1.0
    c = c0 * np.exp(sgn * rr / pl.ELL_C_CELLS)       # zero-flux halo / well
    th = np.arctan2(pl.min_image(Yc - ya, box), pl.min_image(Xc - xa, box)) + (
        np.pi if sp == "in_aster" else 0.0)
    s = pl.event_sites(np.cos(th), np.sin(th), c, xa, ya, 0.0, sp, spc, 12.0)
    acc = pl.Accum(r_edges)
    acc.add(s, 5.0)
    rmn = pl.radial_means(acc.rad)
    sel = (rmn["r"] > 1.0) & (rmn["r"] < 10.0)
    m2d = pl.mu2_direct(zeta, rmn["gpar"][sel], rmn["nmag"][sel])
    m2e = pl.mu2_eq71(zeta, rmn["c"][sel])
    err = np.max(np.abs(m2d / m2e - 1))
    check(f"direct mass = Eq. 7.1 on zero-flux profile ({sp})", err < 0.01 and np.all(m2d > 0),
          f"max rel diff {err:.1e}")


# -- 4b. source sign: uniform grad c = eps y_hat round an ideal in-aster ------------
# p rotates toward +grad c, so at alpha = 0 (p = -x) it turns toward +y: delta < 0.
# gperp = e_theta_ideal . grad c = -eps cos(alpha) -> c1 harmonic of sig = -eps.
eps = 0.05
xa, ya = 101.3, 57.9
th = np.arctan2(pl.min_image(Yc - ya, box), pl.min_image(Xc - xa, box)) + np.pi
s = pl.event_sites(np.cos(th), np.sin(th), 1.0 + eps * Yc * pl.CELL_PHYS, xa, ya, 0.0,
                   "in_aster", spc, 8.0)
acc = pl.Accum(r_edges)
acc.add(s, 5.0)
cs = pl.solve_harmonics(acc.gram, acc.rhs)[:, :, pl.LS_F.index("sig")]
rm = pl.radial_means(acc.rad)["r"]
sel = (rm > 1) & (rm < 7)
c1 = cs[sel, pl.BASIS.index("c1")]
others = np.delete(cs[sel], pl.BASIS.index("c1"), axis=1)
check("source sign: sig c1-harmonic = -eps for grad c = eps y_hat (in-aster)",
      np.max(np.abs(c1 / -eps - 1)) < 1e-3 and np.max(np.abs(others)) < 1e-3 * eps,
      f"c1/(-eps) in [{np.min(c1 / -eps):.5f}, {np.max(c1 / -eps):.5f}]")

# -- 4c. BVP with source vs analytic (mu = 0, m = 1, constant source s) -----------
R, aR, s0 = 6.0, 0.3, 0.02
rb, ab_ = pl.bvp_harmonic(np.array([0.0, 20.0]), np.zeros(2), np.full(2, s0), 1, R, aR)
exact = (aR + s0 * R ** 2 / 3) / R * rb - s0 * rb ** 2 / 3
check("BVP: a'' + a'/r - a/r^2 = -s exact solution", np.max(np.abs(ab_ - exact)) < 1e-6,
      f"max err {np.max(np.abs(ab_ - exact)):.1e}")
# and with a mass, no source: equals the Riccati homogeneous shape
rpf = np.linspace(0, 30, 3001)
mu2p = pl.mu2_eq71_literal(20.0, 4.0, rpf)
rb, ab_ = pl.bvp_harmonic(rpf, mu2p, np.zeros_like(rpf), 2, 7.0, 1.0)
rg, y, lnu = pl.regular_logderiv(rpf, mu2p, 2, r_end=20.0)
rr = np.array([2.0, 4.0, 6.0])
e = np.max(np.abs(np.log(np.interp(rr, rb, ab_)) - (np.interp(rr, rg, lnu) - np.interp(7.0, rg, lnu))))
check("BVP (no source) = Riccati regular solution", e < 2e-3, f"max |d ln| {e:.1e}")


# -- 5. selection rules ------------------------------------------------------------
xs = np.array([199.0, 2.0, 199.0])
ys = np.array([100.0, 100.0, 106.0])
tp = np.array(["in_aster", "saddle", "out_aster"])
ev = pl.select_events(xs, ys, tp, 200.0)
check("isolation rejects a third defect at 6 < max(1.6*3, 3+4)",
      all(e["i"] != 0 for e in ev), f"{ev}")
ys2 = ys.copy()
ys2[2] = 108.0
ev = pl.select_events(xs, ys2, tp, 200.0)
e0 = [e for e in ev if e["i"] == 0]
check("seam pair accepted with d=3, alpha_s=0 once the third is at 8",
      len(e0) == 1 and abs(e0[0]["d"] - 3.0) < 1e-9 and abs(e0[0]["alpha_s"]) < 1e-9, f"{e0}")


# -- 6. p1_over_bare at mu = 0 ------------------------------------------------------
rg, y, lnu = pl.regular_logderiv(rp, np.zeros(2), 1)
q = pl.p1_over_bare(rg, lnu, 1, np.array([1.0, 3.0, 5.0]), np.array([6.0, 8.0]), np.array([1.0, 3.0]))
check("P1/bare = 1 at mu = 0", np.max(np.abs(q - 1)) < 1e-6, f"{q}")

print()
if fails:
    print("FAILED: " + ", ".join(fails))
    sys.exit(1)
print("All checks passed.")
