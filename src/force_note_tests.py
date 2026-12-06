# =============================================================================
# src/force_note_tests.py
#
# Pipeline stage : 0 Library
# Paper use      : Defect-core refinement and force-test helpers
# Imported by    : scripts/mechanism_tests/t1_pde_cin.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Per-snapshot measurements for tests T0-T2 of the halo-drag / force-law note
("Defect force law in the polar active p--c model", 16 Oct 2026) on the
conc_dx01 PDE frames (the joint_v18 training data) and the low-zeta set.

The note's claims tested here (physical units throughout):
  * an inward aster drags its concentration halo C0 = A exp(-r/l_c); for a
    rigidly moving texture the halo lags, C = C0 + V g(r) cos(phi),
    g = -(A/v0)(r/l_c) e^{-r/l_c} (point core), centroid lag 3 l_c V/v0, halo
    friction eta = pi zeta A/v0 (3.29 zeta A/v0 with the real core);
  * so the in-aster mobility is 1/(Gamma0 + eta), 17-130x below the bare one at
    production zeta, while saddles / out-asters stay ~1/Gamma0.

Why forces, not centroids (design review 2026-10-20): the c equation is
deterministic given p, so the halo always lags once it co-moves with its core.
What can be tested is (a) whether the halo co-moves, (b) how large the lag force
is, and (c) whether the velocity follows the dressed mobility.  A windowed
centroid captures only a small fraction of 3 l_c V and is swamped by the m = 1
asymmetry from neighbours, so it is kept only as the note-literal number.

Per defect (all species), on one frame:
  core       sub-grid zero of the bilinear interpolant of p in its plaquette
  annulus    theta - theta_ideal = theta0 + g.(r - X) + core-offset dipole,
             F_PK = 2 pi K q (g x z), the note's T2 estimator, on ANNULI
  disks      Gamma(rho) = int d_a p . d_b p, F_field(<rho) = -zeta int d_a p . grad c,
             P(<rho) = -int d_a p . RHS(p, c)  (= Gamma V for a rigid texture)
Per in-aster (subset):
  V_c        halo velocity: fit dc/dt (= the PDE's own fc, exact for the
             snapshot) = -V_c . grad c + beta c + gamma on r < l_c
  c_qs       quasi-static c: L[p] c_qs = 0 on a disk of radius R_PATCH with
             c_qs = c on its boundary (sparse solve, kernel stencil);
             Delta c = c - c_qs is the non-quasi-static (lag) part
  D1(r)      ring-wise m = 1 harmonics of Delta c and of raw c
  F_lag      -zeta int_{r<rho} d_a p . grad(Delta c); F_qs = F_field - F_lag
The Dirichlet patch removes a known fraction of the near-core lag (Kummer
M(1,3,x) homogeneous solution: 16% at 4 l_c, 4.5% at 6 l_c); the T0 synthetic
comoving solution applies the SAME estimators to a known field, so every data
slope is compared with a forward-modelled prediction, not a closed form.

Grid conventions (scripts/field_kernel_jax.py, scripts/main_analyse_conc.py):
array[i, j] = site at (x, y) = (i dx, j dx), axis 0 = x; defects.csv x, y are
conc cells (0.5 physical) so grid index = 5 x.  dx = 0.1.  Fields are float32
p_x ("nx"), p_y ("ny"), c.
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

K = 2.5
D = 2.5
V0 = 1.0
A_COEF = 100.0
B_COEF = 100.0
XI = float(np.sqrt(K / A_COEF))       # 0.158
ELL_C = D / V0                        # 2.5
CBAR = 1.0505                         # conserved mean c of conc_dx01
DX = 0.1
GRID_PER_CELL = 5
CELL_PHYS = 0.5
TWO_PI = 2.0 * np.pi
CHARGE = {"in_aster": +1, "out_aster": +1, "saddle": -1}
SPECIES = ("in_aster", "out_aster", "saddle")

ANNULI = ((0.5, 1.5), (0.3, 0.8), (1.0, 2.5))     # [0] = the note's T2 annulus
RHOS = (0.5, 1.0, 1.5, 2.5)                       # disk radii (force balance)
RING_EDGES = np.round(np.arange(0.0, 7.5 + 1e-9, 0.25), 6)   # Delta c harmonics
R_PATCH = 6.0 * ELL_C                             # Dirichlet c_qs patch radius
R_VC = ELL_C                                      # halo-velocity fit disk
R_CENTROID = 2.0 * ELL_C                          # note-literal centroid window
R_LOCAL = max(max(a[1] for a in ANNULI), max(RHOS))


def wrap(a):
    return (np.asarray(a) + np.pi) % TWO_PI - np.pi


def circmean(a):
    return float(np.angle(np.mean(np.exp(1j * np.asarray(a)))))


def theta_ideal(phi, species):
    """Phase of the isolated defect: in-aster n = -r_hat, out-aster +r_hat,
    saddle theta = -phi (constants are absorbed by the fit's theta0)."""
    if species == "in_aster":
        return phi + np.pi
    if species == "out_aster":
        return phi
    return -phi


# -- cores ---------------------------------------------------------------------

def plaquette_winding(nx, ny, i, j):
    """Winding of plaquette (i, j)->(i+1, j)->(i+1, j+1)->(i, j+1), periodic
    (the orientation of main_analyse_conc.find_defects: +1 for asters)."""
    N = nx.shape[0]
    ip, jp = (i + 1) % N, (j + 1) % N
    a = [np.arctan2(ny[i, j], nx[i, j]), np.arctan2(ny[ip, j], nx[ip, j]),
         np.arctan2(ny[ip, jp], nx[ip, jp]), np.arctan2(ny[i, jp], nx[i, jp])]
    s = sum(float(wrap(a[(k + 1) % 4] - a[k])) for k in range(4))
    return int(np.rint(s / TWO_PI))


def subpixel_zero(nx, ny, i, j):
    """Zero of the bilinear interpolant of p in plaquette (i, j), as (u, v) in
    [0, 1]^2 (copy of scripts/pinned_pair_force.subpixel_core, numpy only)."""
    N = nx.shape[0]
    ip, jp = (i + 1) % N, (j + 1) % N
    P = np.array([[nx[i, j], ny[i, j]], [nx[ip, j], ny[ip, j]],
                  [nx[i, jp], ny[i, jp]], [nx[ip, jp], ny[ip, jp]]], float)
    u = v = 0.5
    for _ in range(30):
        f = (1 - u) * (1 - v) * P[0] + u * (1 - v) * P[1] + (1 - u) * v * P[2] + u * v * P[3]
        fu = -(1 - v) * P[0] + (1 - v) * P[1] - v * P[2] + v * P[3]
        fv = -(1 - u) * P[0] - u * P[1] + (1 - u) * P[2] + u * P[3]
        J = np.stack([fu, fv], axis=1)
        try:
            step = np.linalg.solve(J, f)
        except np.linalg.LinAlgError:
            break
        u, v = float(np.clip(u - step[0], 0, 1)), float(np.clip(v - step[1], 0, 1))
    return u, v


def refine_core(nx, ny, gi, gj, q):
    """Sub-grid core near grid point (gi, gj): the plaquette of winding q
    among the 3x3 round floor(gi, gj) nearest the detection, refined to the
    bilinear zero.  Returns unwrapped grid coordinates (x, y) or None."""
    N = nx.shape[0]
    i0, j0 = int(np.floor(gi)), int(np.floor(gj))
    best = None
    for di in (0, -1, 1):
        for dj in (0, -1, 1):
            ii, jj = i0 + di, j0 + dj
            if plaquette_winding(nx, ny, ii % N, jj % N) != q:
                continue
            dist = np.hypot(ii + 0.5 - gi, jj + 0.5 - gj)
            if best is None or dist < best[0]:
                best = (dist, ii, jj)
    if best is None:
        return None
    _, ii, jj = best
    u, v = subpixel_zero(nx, ny, ii % N, jj % N)
    return ii + u, jj + v


def bilinear(f, x, y):
    """Bilinear value of a periodic site field at grid coordinates (x, y)."""
    N = f.shape[0]
    i, j = int(np.floor(x)), int(np.floor(y))
    u, v = x - i, y - j
    i0, j0, i1, j1 = i % N, j % N, (i + 1) % N, (j + 1) % N
    return float((1 - u) * (1 - v) * f[i0, j0] + u * (1 - v) * f[i1, j0]
                 + (1 - u) * v * f[i0, j1] + u * v * f[i1, j1])


# -- periodic crop round a sub-grid point --------------------------------------

class Patch:
    """Periodic crop of `fields` round grid point (gx, gy) reaching at least
    r_max (physical) plus a 3-site margin for stencils.  dX, dY, r, phi are
    PHYSICAL offsets of every crop site from (gx, gy).  Derivatives from
    np.roll are wrong only on the crop edge, which no r <= r_max mask uses."""

    def __init__(self, fields, gx, gy, r_max, dx=DX):
        N = fields[0].shape[0]
        h = int(np.ceil(r_max / dx)) + 3
        ci, cj = int(np.floor(gx)), int(np.floor(gy))
        off = np.arange(-h, h + 2)
        ix = np.ix_((ci + off) % N, (cj + off) % N)
        self.f = [np.asarray(f[ix], dtype=np.float64) for f in fields]
        self.dx = dx
        ox = (ci + off - gx) * dx
        oy = (cj + off - gy) * dx
        self.dX = ox[:, None] * np.ones((1, len(off)))
        self.dY = np.ones((len(off), 1)) * oy[None, :]
        self.r = np.hypot(self.dX, self.dY)
        self.phi = np.arctan2(self.dY, self.dX)


def ddx(f, dx=DX):
    return (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / (2 * dx)


def ddy(f, dx=DX):
    return (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * dx)


def lap(f, dx=DX):
    return (np.roll(f, -1, 0) + np.roll(f, 1, 0) + np.roll(f, -1, 1)
            + np.roll(f, 1, 1) - 4.0 * f) / (dx * dx)


def rhs_p(NX, NY, C, zeta, dx=DX):
    """dp/dt of scripts/field_kernel_jax.make_rhs (k2 = l = 0), numpy."""
    n2 = NX * NX + NY * NY
    Rx = K * lap(NX, dx) + zeta * ddx(C, dx) + A_COEF * NX - B_COEF * n2 * NX
    Ry = K * lap(NY, dx) + zeta * ddy(C, dx) + A_COEF * NY - B_COEF * n2 * NY
    return Rx, Ry


def rhs_c(NX, NY, C, v0=V0, dx=DX):
    """dc/dt of scripts/field_kernel_jax.make_rhs, numpy (same stencil)."""
    ip = lambda f: np.roll(f, -1, 0)  # noqa: E731
    im = lambda f: np.roll(f, 1, 0)   # noqa: E731
    jp = lambda f: np.roll(f, -1, 1)  # noqa: E731
    jm = lambda f: np.roll(f, 1, 1)   # noqa: E731
    adv = (ip(C) * ip(NX) - im(C) * im(NX) + jp(C) * jp(NY) - jm(C) * jm(NY))
    return -v0 / (2 * dx) * adv + D * lap(C, dx)


# -- T2: annulus Peach-Koehler fit and disk force balance ----------------------

def annulus_pk(P, species, r1, r2):
    """Fit wrap(theta - theta_ideal - theta0) = g.dX + dipole on r1 < r <= r2.
    Basis [1, dX, dY, dX/r^2, dY/r^2] (pinned_force._basis): the 1/r dipole
    absorbs a residual core offset.  Returns g (2), F_PK (2) = 2 pi K q (g x z),
    se of F_PK (2), rms, npts."""
    NX, NY, _ = P.f
    sel = (P.r > r1 + 1e-9) & (P.r <= r2 + 1e-9)
    npts = int(sel.sum())
    q = CHARGE[species]
    nan2 = np.full(2, np.nan)
    if npts < 12:
        return dict(g=nan2, F=nan2, Fse=nan2, rms=np.nan, npts=npts)
    dX, dY, r = P.dX[sel], P.dY[sel], P.r[sel]
    psi = NX[sel] + 1j * NY[sel]
    th = np.angle(psi * np.exp(-1j * theta_ideal(P.phi[sel], species)))
    y = wrap(th - circmean(th))
    r2s = r * r
    A = np.stack([np.ones_like(dX), dX, dY, dX / r2s, dY / r2s], axis=1)
    coef, res, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    s2 = float(resid @ resid) / max(npts - A.shape[1], 1)
    try:
        cov = s2 * np.linalg.inv(A.T @ A)
        se_g = np.sqrt(np.diag(cov)[1:3])
    except np.linalg.LinAlgError:
        se_g = nan2
    gx, gy = coef[1], coef[2]
    F = TWO_PI * K * q * np.array([gy, -gx])
    Fse = TWO_PI * K * np.array([se_g[1], se_g[0]])
    return dict(g=np.array([gx, gy]), F=F, Fse=Fse, rms=float(np.sqrt(s2)), npts=npts)


def disk_balance(P, zeta, rhos=RHOS):
    """For each disk radius: Gamma (xx, xy, yy), F_field (2), P_tot (2).
    Translation mode dp/dX_a = -d_a p, so F_field = -zeta int d_a p . grad c and
    P_tot = -int d_a p . RHS (= Gamma V for a rigidly moving texture)."""
    NX, NY, C = P.f
    dx = P.dx
    pxx, pxy = ddx(NX, dx), ddy(NX, dx)      # d_x p_x, d_y p_x
    pyx, pyy = ddx(NY, dx), ddy(NY, dx)      # d_x p_y, d_y p_y
    cx, cy = ddx(C, dx), ddy(C, dx)
    Rx, Ry = rhs_p(NX, NY, C, zeta, dx)
    area = dx * dx
    out = {}
    for rho in rhos:
        m = P.r < rho
        out[rho] = dict(
            Gamma=np.array([np.sum((pxx * pxx + pyx * pyx)[m]),
                            np.sum((pxx * pxy + pyx * pyy)[m]),
                            np.sum((pxy * pxy + pyy * pyy)[m])]) * area,
            Ffield=-zeta * np.array([np.sum((pxx * cx + pyx * cy)[m]),
                                     np.sum((pxy * cx + pyy * cy)[m])]) * area,
            Ptot=-np.array([np.sum((pxx * Rx + pyx * Ry)[m]),
                            np.sum((pxy * Rx + pyy * Ry)[m])]) * area)
    return out


# -- T1: halo velocity, quasi-static c, lag dipole, lag force ------------------

def halo_velocity(P, r_fit=R_VC, v0=V0):
    """Fit fc = -V_c . grad c + beta c + gamma on r < r_fit, fc = the kernel's
    dc/dt of the snapshot (exact: the c equation has no noise).  Returns
    V_c (2), se (2), beta, R2."""
    NX, NY, C = P.f
    fc = rhs_c(NX, NY, C, v0, P.dx)
    cx, cy = ddx(C, P.dx), ddy(C, P.dx)
    m = P.r < r_fit
    A = np.stack([-cx[m], -cy[m], C[m], np.ones(int(m.sum()))], axis=1)
    y = fc[m]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ coef
    s2 = float(resid @ resid) / max(len(y) - 4, 1)
    try:
        se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A))[:2])
    except np.linalg.LinAlgError:
        se = np.full(2, np.nan)
    ss = float(np.sum((y - y.mean()) ** 2))
    return dict(Vc=coef[:2].copy(), Vc_se=se, beta=float(coef[2]),
                R2=1.0 - float(resid @ resid) / ss if ss > 0 else np.nan)


def quasi_static_c(NX, NY, C, inside, v0=V0, dx=DX):
    """Solve L[p] c_qs = 0 on the sites `inside` with c_qs = C elsewhere
    (Dirichlet), L = the kernel's c operator
      fc = -v0/(2dx) (c_{i+1} p^x_{i+1} - c_{i-1} p^x_{i-1}
                      + c_{j+1} p^y_{j+1} - c_{j-1} p^y_{j-1}) + D lap c.
    `inside` must not touch the array edge.  Returns c_qs (full array)."""
    n0, n1 = C.shape
    if inside[0, :].any() or inside[-1, :].any() or inside[:, 0].any() or inside[:, -1].any():
        raise ValueError("inside touches the patch edge")
    idx = -np.ones(C.shape, dtype=np.int64)
    I, J = np.nonzero(inside)
    nu = len(I)
    idx[I, J] = np.arange(nu)
    dd = D / (dx * dx)
    h = v0 / (2 * dx)
    rows = [np.arange(nu)]
    cols = [np.arange(nu)]
    vals = [np.full(nu, -4.0 * dd)]
    rhs = np.zeros(nu)
    # neighbour (di, dj) enters with D/dx^2 -/+ v0 p_nb/(2dx)
    for di, dj, comp, sgn in ((1, 0, NX, -1.0), (-1, 0, NX, +1.0),
                              (0, 1, NY, -1.0), (0, -1, NY, +1.0)):
        In, Jn = I + di, J + dj
        coef = dd + sgn * h * comp[In, Jn]
        k = idx[In, Jn]
        unk = k >= 0
        rows.append(np.arange(nu)[unk])
        cols.append(k[unk])
        vals.append(coef[unk])
        rhs[~unk] -= coef[~unk] * C[In[~unk], Jn[~unk]]
    M = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(nu, nu))
    sol = spsolve(M, rhs)
    out = C.copy()
    out[I, J] = sol
    return out


def ring_m1(f, P, edges=RING_EDGES, mask=None):
    """Least-squares m = 1 harmonic (a1 cos phi + b1 sin phi, plus a constant)
    of f on rings [e_k, e_{k+1}).  Returns (n_rings, 2) with NaN where a ring
    has < 8 sites."""
    out = np.full((len(edges) - 1, 2), np.nan)
    for k in range(len(edges) - 1):
        m = (P.r >= edges[k]) & (P.r < edges[k + 1])
        if mask is not None:
            m &= mask
        if m.sum() < 8:
            continue
        ph = P.phi[m]
        A = np.stack([np.ones(int(m.sum())), np.cos(ph), np.sin(ph)], axis=1)
        coef, *_ = np.linalg.lstsq(A, f[m], rcond=None)
        out[k] = coef[1:3]
    return out


def lag_force(P, dc, zeta, rhos=RHOS):
    """F(<rho) = -zeta int d_a p . grad(dc) for each disk radius."""
    NX, NY, _ = P.f
    dx = P.dx
    pxx, pxy = ddx(NX, dx), ddy(NX, dx)
    pyx, pyy = ddx(NY, dx), ddy(NY, dx)
    gx, gy = ddx(dc, dx), ddy(dc, dx)
    area = dx * dx
    return {rho: -zeta * np.array([np.sum((pxx * gx + pyx * gy)[P.r < rho]),
                                   np.sum((pxy * gx + pyy * gy)[P.r < rho])]) * area
            for rho in rhos}


def halo_measures(fields, gx, gy, zeta, r_patch=R_PATCH, v0=V0, dx=DX):
    """All T1 quantities for one in-aster at grid point (gx, gy)."""
    P = Patch(fields, gx, gy, r_patch + 0.5, dx)
    NX, NY, C = P.f
    out = halo_velocity(P, v0=v0)
    inside = P.r < r_patch
    c_qs = quasi_static_c(NX, NY, C, inside, v0, dx)
    dc = np.where(inside, C - c_qs, 0.0)
    out["D1_delta"] = ring_m1(dc, P)
    out["D1_raw"] = ring_m1(C, P)
    Flag = lag_force(P, dc, zeta)
    out["Flag"] = np.stack([Flag[r] for r in RHOS])
    # note-literal centroid within 2 l_c, local ambient from the window's edge ring
    w = P.r < R_CENTROID
    edge = (P.r >= R_CENTROID - 0.25) & (P.r < R_CENTROID)
    c_ref = float(C[edge].mean())
    q_ref = float(c_qs[edge].mean())
    wraw = (C - c_ref)[w]
    out["cent_raw"] = np.array([np.sum(P.dX[w] * wraw), np.sum(P.dY[w] * wraw)]) / np.sum(wraw)
    out["cent_delta"] = (np.array([np.sum(P.dX[w] * dc[w]), np.sum(P.dY[w] * dc[w])])
                         / np.sum((c_qs - q_ref)[w]))
    # halo amplitude: c at the core and an exponential fit on 0.3 < r < l_c
    m = (P.r > 0.3) & (P.r < ELL_C) & (C > 0)
    sl, ic = np.polyfit(P.r[m], np.log(C[m]), 1)
    out["A_fit"] = float(np.exp(ic))
    out["ell_fit"] = float(-1.0 / sl) if sl < 0 else np.nan
    out["dc_rms"] = float(np.sqrt(np.mean(dc[P.r < 2 * ELL_C] ** 2)))
    return out


def local_measures(fields, gx, gy, species, zeta, dx=DX):
    """All T2 quantities for one defect at grid point (gx, gy)."""
    P = Patch(fields, gx, gy, R_LOCAL + 0.2, dx)
    out = {}
    for k, (r1, r2) in enumerate(ANNULI):
        a = annulus_pk(P, species, r1, r2)
        out[f"FPK{k}"] = a["F"]
        out[f"FPKse{k}"] = a["Fse"]
        out[f"g{k}"] = a["g"]
        out[f"rms{k}"] = a["rms"]
    bal = disk_balance(P, zeta)
    out["Gamma"] = np.stack([bal[r]["Gamma"] for r in RHOS])
    out["Ffield"] = np.stack([bal[r]["Ffield"] for r in RHOS])
    out["Ptot"] = np.stack([bal[r]["Ptot"] for r in RHOS])
    return out


# -- T0: theory, reproduced independently --------------------------------------

def core_f(r, xi=XI):
    return r / np.sqrt(r * r + xi * xi)


def halo_C0(r, A=1.0, xi=XI, ell=ELL_C):
    """Static zero-flux halo of p0 = -f(r) r_hat: C0 = A exp[-(sqrt(r^2+xi^2)-xi)/l_c]."""
    return A * np.exp(-(np.sqrt(r * r + xi * xi) - xi) / ell)


def radial_lag_solution(xi=XI, ell=ELL_C, v0=V0, r_max=None, n=40000):
    """O(V) halo response g(r) (per unit V, A = 1) of the note:
      (1/r)[r(D g' + v0 f g)]' - D g/r^2 = -C0'(r),  g(0) = g(r_max) = 0,
    by second-order finite differences.  Returns r, g, eta/(zeta A), lag/V,
    where F_halo = pi zeta V int g s' r dr = -eta V, s = div p0, and
    lag = -pi int g r^2 dr / (2 pi int C0 r dr) (centroid behind the core)."""
    Dloc = ell * v0
    r_max = r_max or 40.0 * ell
    h = r_max / n
    r = h * np.arange(1, n)                       # interior nodes
    f = core_f(r, xi)
    fp = xi * xi / (r * r + xi * xi) ** 1.5
    C0p = -(f / ell) * halo_C0(r, 1.0, xi, ell)
    # D g'' + (D/r + v0 f) g' + (v0 f' + v0 f/r - D/r^2) g = -C0'
    a2 = Dloc / h ** 2
    a1 = (Dloc / r + v0 * f) / (2 * h)
    a0 = v0 * fp + v0 * f / r - Dloc / r ** 2
    lower = a2 - a1
    diag = -2 * a2 + a0
    upper = a2 + a1
    from scipy.linalg import solve_banded
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = upper[:-1]
    ab[1] = diag
    ab[2, :-1] = lower[1:]
    g = solve_banded((1, 1), ab, -C0p)
    # s = div(-f r_hat) = -(f' + f/r);  s' by finite differences
    s = -(fp + f / r)
    sp = np.gradient(s, r)
    F_per = np.pi * np.trapezoid(g * sp * r, r)       # F_halo/(zeta A V)
    lag = -np.pi * np.trapezoid(g * r * r, r) / (TWO_PI * np.trapezoid(halo_C0(r, 1.0, xi, ell) * r, r))
    return r, g, -F_per, lag


def gamma0(L, xi=XI, n=200000):
    """Bare friction of the rigid aster texture inside radius L:
    int |d_x p0|^2 = pi int (f'^2 + f^2/r^2) r dr."""
    r = np.linspace(L / n, L, n)
    f = core_f(r, xi)
    fp = xi * xi / (r * r + xi * xi) ** 1.5
    return float(np.pi * np.trapezoid((fp * fp + f * f / (r * r)) * r, r))


def stability_matrix(kx, ky, zeta, cbar=CBAR, v0=V0):
    """Linearisation about p = x_hat, c = cbar: (delta p_x, delta p_y, delta c)."""
    k2 = kx * kx + ky * ky
    return np.array([[-K * k2 - 2 * A_COEF, 0.0, 1j * zeta * kx],
                     [0.0, -K * k2, 1j * zeta * ky],
                     [-1j * v0 * cbar * kx, -1j * v0 * cbar * ky, -D * k2 - 1j * v0 * kx]])


def stability_table(zetas, cbar=CBAR, v0=V0, n_k=4000, n_ang=73):
    rows = []
    for z in zetas:
        lam = np.sqrt(K * D / (z * v0 * cbar))
        ks = np.linspace(1e-4, 3.0 / lam, n_k)
        grow_perp = np.array([np.linalg.eigvals(stability_matrix(0.0, k, z, cbar, v0)).real.max()
                              for k in ks])
        unstable = ks[grow_perp > 0]
        edge = float(unstable.max()) if len(unstable) else 0.0
        best = -np.inf
        for ang in np.linspace(0, np.pi / 2, n_ang):
            g = max(np.linalg.eigvals(stability_matrix(k * np.cos(ang), k * np.sin(ang), z, cbar, v0)).real.max()
                    for k in ks[::20])
            best = max(best, g)
        par = max(np.linalg.eigvals(stability_matrix(k, 0.0, z, cbar, v0)).real.max() for k in ks[::20])
        rows.append(dict(zeta=z, inv_lambda=1 / lam, band_edge_perp=edge,
                         max_growth=float(best), max_growth_pred=z * v0 * cbar / (4 * K),
                         max_growth_k_par=float(par)))
    return rows


def aster_texture(N, dx, xc, yc, xi=XI):
    """Rigid inward-aster texture p0 = -f(r) r_hat on an N x N periodic grid
    (minimum image), core at physical (xc, yc)."""
    x = np.arange(N) * dx
    X, Y = np.meshgrid(x, x, indexing="ij")
    L = N * dx
    dX = X - xc
    dY = Y - yc
    dX -= L * np.round(dX / L)
    dY -= L * np.round(dY / L)
    r = np.hypot(dX, dY)
    f = core_f(r, xi)
    with np.errstate(invalid="ignore", divide="ignore"):
        nx = np.where(r > 0, -f * dX / r, 0.0)
        ny = np.where(r > 0, -f * dY / r, 0.0)
    return nx, ny


def comoving_halo(nx, ny, V, mass, v0=V0, dx=DX):
    """Exact DISCRETE comoving steady state of the kernel's c equation for a
    texture translating rigidly at V: L_h[p] C + V . grad_h C = 0 (periodic,
    same stencils), with sum(C) dx^2 = mass.  All orders in V."""
    N = nx.shape[0]
    n = N * N
    idx = np.arange(n).reshape(N, N)
    dd = D / (dx * dx)
    h = v0 / (2 * dx)
    rows, cols, vals = [idx.ravel()], [idx.ravel()], [np.full(n, -4.0 * dd)]
    for di, dj, comp, sgn, vcomp in ((1, 0, nx, -1.0, V[0]), (-1, 0, nx, +1.0, -V[0]),
                                     (0, 1, ny, -1.0, V[1]), (0, -1, ny, +1.0, -V[1])):
        nb = np.roll(np.roll(idx, -di, 0), -dj, 1)
        cnb = np.roll(np.roll(comp, -di, 0), -dj, 1)
        rows.append(idx.ravel())
        cols.append(nb.ravel())
        vals.append((dd + sgn * h * cnb + vcomp / (2 * dx)).ravel())
    rows, cols, vals = (np.concatenate(a) for a in (rows, cols, vals))
    keep = rows != 0                              # the mass constraint replaces row 0
    rows = np.concatenate([rows[keep], np.zeros(n, dtype=rows.dtype)])
    cols = np.concatenate([cols[keep], np.arange(n)])
    vals = np.concatenate([vals[keep], np.full(n, dx * dx)])
    M = sparse.csc_matrix((vals, (rows, cols)), shape=(n, n))
    b = np.zeros(n)
    b[0] = mass
    C = spsolve(M, b)
    return C.reshape(N, N)
