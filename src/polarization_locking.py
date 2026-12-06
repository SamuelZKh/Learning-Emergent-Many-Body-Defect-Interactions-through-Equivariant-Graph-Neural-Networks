# =============================================================================
# src/polarization_locking.py
#
# Pipeline stage : 0 Library
# Paper use      : Halo and polarization-locking measures
# Imported by    : scripts/aster_saddle_angle.py,
#                  scripts/aster_saddle_angle_analysis.py,
#                  tests/test_polarization_locking.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Phase locking of p round an aster that has a saddle nearby.

Test of the note's Sec. 7 on the field PDE: the aster's c-halo locks p to the
radial direction, so the saddle's distortion of the aster is SCREENED -- the
deviation should be pinned to ~0 inside ~ell_c and relax outward over the local
screening length lambda(r), with lambda(r) = sqrt(K D / (zeta v0 c(r)))
(assumed Eq. 7.1; = 5/sqrt(zeta c) cells).

Observable
  delta = arg[p exp(-i theta_ideal)],  theta_ideal = phi + pi (in-aster) or phi
  (out-aster) -- the pf.theta_reg convention -- in the aster frame rotated so
  the saddle sits at alpha = 0.  The pair's mirror symmetry makes delta odd in
  alpha; the bare (zeta = 0) superposition is
      delta_bare = -arg(1 - (r/d) e^{i alpha}) = sum_m (r/d)^m sin(m alpha)/m.
  Each event contributes its sites to a pooled per-r-bin least-squares fit of
  delta = a0 + sum_{m<=3} (a_m sin m alpha + b_m cos m alpha), so the fit is
  exact under the non-uniform alpha sampling of small rings.

Theory
  Linearising dt n = ... + zeta grad c (scripts/field_kernel_jax.py) about
  theta_ideal gives the phase mass  mu^2 = zeta (p_ideal . grad c)/(K |n|);
  for the zero-flux halo c' = -c/ell_c this is Eq. 7.1.  Each harmonic obeys
      a'' + a'/r - (m^2/r^2 + mu^2(r)) a = 0   (m = 0 is the note's G),
  solved for the solution regular at 0 by an outward Riccati integration of
  y = u'/u (stable, overflow-free).  P1 (no free parameter): bare sawtooth on
  the saddle circle -> a_m = u_m(r) / (m u_m(d)).

Units: lengths in conc cells (0.5 physical) unless a name says _phys.
"""
import numpy as np
from scipy.special import ive

from src import pinned_force as pf

CELL_PHYS = pf.CONC_CELL                                  # 0.5
ELL_C_CELLS = pf.ELL_C / CELL_PHYS                        # 5
LAMBDA_COEF_CELLS = float(np.sqrt(pf.K1 * pf.DF / pf.V0) / CELL_PHYS)   # 5: lambda = 5/sqrt(zeta c)
K1 = pf.K1

SPECIES = ("in_aster", "out_aster")
WINDOWS = ("late", "early")
D_EDGES = np.array([3.0, 5.0, 7.0, 10.0, 15.0])
D_HIST_EDGES = np.arange(3.0, 15.0 + 1e-9, 0.25)
N_CTERC = 3
M_MAX = 6
BASIS = ["1"] + [f"{t}{m}" for m in range(1, M_MAX + 1) for t in ("s", "c")]
NB = len(BASIS)
RAD_Q = ["n", "r", "delta", "delta2", "absd", "cosd", "c", "nmag", "gpar", "gperp"]
POL_Q = ["n", "delta", "c", "nmag", "sig"]
# fields projected on the harmonic basis: delta itself, the source sig = gperp/|n|
# and the mass density mu = gpar/|n| (physical units; x zeta/K x 0.25 -> cells^-2)
LS_F = ["delta", "sig", "mu"]
N_FLOOR = 1e-3


def min_image(d, box):
    return d - box * np.round(d / box)


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


# -- event selection (defects.csv rows of one frame) ---------------------------

def select_events(x, y, types, box, d_edges=D_EDGES, iso_factor=1.6, iso_add=4.0,
                  species=SPECIES):
    """Asters whose nearest saddle is at d in [d_edges[0], d_edges[-1]) and
    whose next-nearest defect of ANY type is >= max(iso_factor d, d + iso_add).
    Returns a list of dicts (index, saddle index, d, alpha_s, nn_other)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    types = np.asarray(types)
    if len(x) < 2:
        return []
    DX = min_image(x[None, :] - x[:, None], box)
    DY = min_image(y[None, :] - y[:, None], box)
    D = np.hypot(DX, DY)
    np.fill_diagonal(D, np.inf)
    is_sad = types == "saddle"
    out = []
    for i in np.flatnonzero(np.isin(types, species)):
        ds = np.where(is_sad, D[i], np.inf)
        j = int(np.argmin(ds))
        d = float(ds[j])
        if not (d_edges[0] <= d < d_edges[-1]):
            continue
        oth = D[i].copy()
        oth[j] = np.inf
        nn = float(oth.min())
        if nn < max(iso_factor * d, d + iso_add):
            continue
        out.append(dict(i=int(i), j=j, d=d, alpha_s=float(np.arctan2(DY[i, j], DX[i, j])),
                        nn_other=nn))
    return out


# -- per-event field measurement -----------------------------------------------

def event_sites(nx, ny, c, xa, ya, alpha_s, species, sites_per_cell, r_max):
    """Sites within r_max (cells) of the aster at (xa, ya) (cells; grid site
    (i, j) sits at grid coordinate (i, j), axis 0 = x), periodic crop.
    Returns dict of flat arrays: r, alpha (saddle at 0), delta, nmag, c,
    gpar = p_ideal . grad c and gperp = e_theta_ideal . grad c (physical units).

    Linearised steady phase equation about theta_ideal:
        lap delta - mu^2 delta = -sigma,
        mu^2 = zeta gpar/(K|n|),  sigma = zeta gperp/(K|n|),
    i.e. p rotates toward +grad c; gperp is the saddle-induced anisotropy of c."""
    N = nx.shape[0]
    spc = float(sites_per_cell)
    dx_phys = CELL_PHYS / spc
    gi, gj = xa * spc, ya * spc
    ci, cj = int(np.rint(gi)), int(np.rint(gj))
    h = int(np.ceil(r_max * spc)) + 2
    off = np.arange(-h, h + 1)
    ii = (ci + off) % N
    jj = (cj + off) % N
    ix = np.ix_(ii, jj)
    NX, NY, C = (np.asarray(f[ix], float) for f in (nx, ny, c))
    gcx = (C[2:, 1:-1] - C[:-2, 1:-1]) / (2 * dx_phys)
    gcy = (C[1:-1, 2:] - C[1:-1, :-2]) / (2 * dx_phys)
    NX, NY, C = NX[1:-1, 1:-1], NY[1:-1, 1:-1], C[1:-1, 1:-1]
    o = off[1:-1]
    dX = ((ci + o - gi) / spc)[:, None] * np.ones((1, len(o)))
    dY = np.ones((len(o), 1)) * ((cj + o - gj) / spc)[None, :]
    r = np.hypot(dX, dY)
    phi = np.arctan2(dY, dX)
    sgn = -1.0 if species == "in_aster" else 1.0          # p_ideal = sgn * r_hat
    th_ideal = phi + (np.pi if species == "in_aster" else 0.0)
    psi = NX + 1j * NY
    delta = np.angle(psi * np.exp(-1j * th_ideal))
    with np.errstate(invalid="ignore", divide="ignore"):
        gpar = sgn * (dX * gcx + dY * gcy) / r
    gperp = -np.sin(th_ideal) * gcx + np.cos(th_ideal) * gcy
    m = (r < r_max) & (r > 0)
    return dict(r=r[m], alpha=wrap(phi[m] - alpha_s), delta=delta[m], nmag=np.abs(psi[m]),
                c=C[m], gpar=gpar[m], gperp=gperp[m])


def basis(alpha):
    cols = [np.ones_like(alpha)]
    for m in range(1, M_MAX + 1):
        cols += [np.sin(m * alpha), np.cos(m * alpha)]
    return np.stack(cols, axis=1)


def core_cos(s, r_lo=1.0, r_hi=2.0):
    m = (s["r"] >= r_lo) & (s["r"] <= r_hi)
    return float(np.mean(np.cos(s["delta"][m]))) if m.any() else np.nan


class Accum:
    """Pooled sums over events for one stratum: per-r-bin LS normal equations
    (gram, rhs[..., LS_F]), radial sums RAD_Q, optional polar sums POL_Q on (r, alpha)."""

    def __init__(self, r_edges, n_alpha=64, polar=False):
        self.r_edges = np.asarray(r_edges, float)
        self.nr = len(self.r_edges) - 1
        self.n_alpha = n_alpha
        self.gram = np.zeros((self.nr, NB, NB))
        self.rhs = np.zeros((self.nr, NB, len(LS_F)))
        self.rad = np.zeros((self.nr, len(RAD_Q)))
        self.polar = np.zeros((self.nr, n_alpha, len(POL_Q))) if polar else None
        self.d_hist = np.zeros(len(D_HIST_EDGES) - 1)
        self.n_events = 0

    def add(self, s, d):
        ir = np.digitize(s["r"], self.r_edges) - 1
        ok = (ir >= 0) & (ir < self.nr)
        ir = ir[ok]
        B = basis(s["alpha"][ok])
        de = s["delta"][ok]
        nm = np.maximum(s["nmag"][ok], N_FLOOR)
        gp = np.nan_to_num(s["gpar"][ok])
        gq = s["gperp"][ok]
        fld = dict(delta=de, sig=gq / nm, mu=gp / nm)
        nr = self.nr
        for k in range(NB):
            for f, name in enumerate(LS_F):
                self.rhs[:, k, f] += np.bincount(ir, weights=B[:, k] * fld[name], minlength=nr)
            for l in range(k, NB):
                v = np.bincount(ir, weights=B[:, k] * B[:, l], minlength=nr)
                self.gram[:, k, l] += v
                if l != k:
                    self.gram[:, l, k] += v
        qs = dict(n=np.ones_like(de), r=s["r"][ok], delta=de, delta2=de * de, absd=np.abs(de),
                  cosd=np.cos(de), c=s["c"][ok], nmag=s["nmag"][ok], gpar=gp, gperp=gq)
        for q, name in enumerate(RAD_Q):
            self.rad[:, q] += np.bincount(ir, weights=qs[name], minlength=nr)
        if self.polar is not None:
            ia = np.clip(((s["alpha"][ok] + np.pi) / (2 * np.pi) * self.n_alpha).astype(int),
                         0, self.n_alpha - 1)
            flat = ir * self.n_alpha + ia
            pq = dict(n=qs["n"], delta=de, c=qs["c"], nmag=qs["nmag"], sig=fld["sig"])
            for q, name in enumerate(POL_Q):
                self.polar[:, :, q] += np.bincount(flat, weights=pq[name],
                                                   minlength=nr * self.n_alpha).reshape(nr, -1)
        kd = np.digitize(d, D_HIST_EDGES) - 1
        if 0 <= kd < len(self.d_hist):
            self.d_hist[kd] += 1
        self.n_events += 1


def solve_harmonics(gram, rhs, min_count=20):
    """Per-r-bin LS coefficients from pooled normal equations: (nr, NB) for
    rhs (nr, NB), (nr, NB, F) for rhs (nr, NB, F); NaN where the bin is too
    sparse or ill-conditioned."""
    nr = gram.shape[0]
    coef = np.full(rhs.shape, np.nan)
    for k in range(nr):
        G = gram[k]
        if G[0, 0] < min_count:
            continue
        try:
            if np.linalg.cond(G) > 1e8:
                continue
            coef[k] = np.linalg.solve(G, rhs[k])
        except np.linalg.LinAlgError:
            pass
    return coef


def radial_means(rad):
    n = rad[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {q: rad[:, i] / n for i, q in enumerate(RAD_Q) if q != "n"} | {"n": n}


# -- theory: regular solutions of the screened harmonic equation ---------------

def regular_logderiv(r_prof, mu2_prof, m, r0=1e-3, r_end=30.0, n_grid=12000):
    """Batched outward Riccati integration of y = u'/u for
        u'' + u'/r - (m^2/r^2 + mu^2(r)) u = 0,  u regular at 0.
    mu2_prof: (n_prof,) or (n_prof, B) on r_prof (cells^-2), clipped at 0,
    held constant outside r_prof.  Seeded with the constant-mu Bessel ratio
    mu I_m'(mu r0)/I_m(mu r0).  Returns (rg, y, lnu) on the fine grid with
    lnu = int_{r0}^{r} y dr, so u(r)/u(r') = exp(lnu(r) - lnu(r'))."""
    mu2_prof = np.asarray(mu2_prof, float)
    squeeze = mu2_prof.ndim == 1
    if squeeze:
        mu2_prof = mu2_prof[:, None]
    mu2_prof = np.clip(np.nan_to_num(mu2_prof, nan=0.0), 0.0, None)
    rg = np.geomspace(r0, r_end, n_grid)
    rm = 0.5 * (rg[1:] + rg[:-1])
    mug = np.stack([np.interp(rg, r_prof, mu2_prof[:, b]) for b in range(mu2_prof.shape[1])], 1)
    mum = np.stack([np.interp(rm, r_prof, mu2_prof[:, b]) for b in range(mu2_prof.shape[1])], 1)
    z = np.sqrt(mug[0]) * r0
    with np.errstate(invalid="ignore", divide="ignore"):
        y0 = np.where(z > 1e-8,
                      np.sqrt(mug[0]) * 0.5 * (ive(m - 1, z) + ive(m + 1, z)) / ive(m, z),
                      m / r0 + mug[0] * r0 / (2 * m + 2))
    y = np.empty_like(mug)
    y[0] = y0
    m2 = float(m * m)

    def f(r, yy, mu2):
        return m2 / (r * r) + mu2 - yy * yy - yy / r

    for k in range(n_grid - 1):
        r_a, h = rg[k], rg[k + 1] - rg[k]
        ya = y[k]
        k1 = f(r_a, ya, mug[k])
        k2 = f(r_a + h / 2, ya + h / 2 * k1, mum[k])
        k3 = f(r_a + h / 2, ya + h / 2 * k2, mum[k])
        k4 = f(r_a + h, ya + h * k3, mug[k + 1])
        y[k + 1] = ya + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    lnu = np.concatenate([np.zeros((1, y.shape[1])),
                          np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(rg)[:, None], axis=0)])
    if squeeze:
        return rg, y[:, 0], lnu[:, 0]
    return rg, y, lnu


def p1_over_bare(rg, lnu, m, r_eval, d_vals, d_w):
    """<a_m^P1>(r) / <a_m^bare>(r) for an event mix with distances d_vals
    (weights d_w): P1 = u(r)/(m u(d)), bare = (r/d)^m/m.  lnu: (n_grid,) or
    (n_grid, B).  Returns (len(r_eval),) or (len(r_eval), B)."""
    lnu = np.asarray(lnu)
    one = lnu.ndim == 1
    L = lnu[:, None] if one else lnu
    d_vals = np.asarray(d_vals, float)
    w = np.asarray(d_w, float) / np.sum(d_w)
    lr = np.stack([np.interp(r_eval, rg, L[:, b]) for b in range(L.shape[1])], 1)
    ld = np.stack([np.interp(d_vals, rg, L[:, b]) for b in range(L.shape[1])], 1)
    # P1 mix: u(r) <1/u(d)>; bare mix: r^m <d^-m>
    shift = ld.min(axis=0)
    inv_ud = np.einsum("d,db->b", w, np.exp(-(ld - shift)))
    bare = np.sum(w * d_vals ** (-m))
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.exp(lr - shift) * inv_ud / (np.asarray(r_eval)[:, None] ** m * bare)
    return out[:, 0] if one else out


def mu2_eq71(zeta, c):
    """Eq. (7.1): 1/lambda^2 = zeta v0 c/(K D), in cells^-2 (lambda = 5/sqrt(zeta c))."""
    return np.asarray(zeta, float) * np.asarray(c, float) / LAMBDA_COEF_CELLS ** 2


def mu2_eq71_literal(zeta, c0, r, species="in_aster", c_far=None):
    """Eq. (7.1) with the zero-flux halo c0 exp(-/+ r/ell_c) (in/out-aster);
    the out-aster well c0 e^{+r/ell_c} is capped at c_far."""
    r = np.asarray(r, float)
    if species == "in_aster":
        c = c0 * np.exp(-r / ELL_C_CELLS)
    else:
        c = c0 * np.exp(r / ELL_C_CELLS)
        if c_far is not None:
            c = np.minimum(c, c_far)
    return mu2_eq71(zeta, c)


def mu2_direct(zeta, gpar_phys, nmag):
    """Linearised PDE mass zeta (p_ideal . grad c)/(K |n|), converted to cells^-2
    (NOT clipped: negative = anti-locking)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return 0.25 * np.asarray(zeta, float) * np.asarray(gpar_phys) / (K1 * np.asarray(nmag))


def bare_harmonic(r, d, m):
    return (np.asarray(r, float) / d) ** m / m


def sigma_cells(zeta, sig_phys):
    """Source zeta gperp/(K|n|) in cells^-2 (same conversion as the mass)."""
    return 0.25 * np.asarray(zeta, float) * np.asarray(sig_phys) / K1


def bvp_harmonic(r_prof, mu2_prof, src_prof, m, R, aR, n=4000):
    """Finite-difference solve of a'' + a'/r - (m^2/r^2 + mu^2) a = -src on
    [0, R], regular at 0 (a(0)=0 for m>=1, a'(0)=0 for m=0), a(R) = aR.
    Profiles are interpolated from r_prof (cells).  The solution is the
    homogeneous screened harmonic fixed by the boundary value plus the source
    propagated by the Dirichlet G_m of the same operator.  Returns (r, a)."""
    from scipy.linalg import solve_banded
    h = R / n
    r = np.arange(n + 1) * h
    ri = r[1:-1]
    mu2 = np.clip(np.interp(ri, r_prof, np.nan_to_num(mu2_prof, nan=0.0)), 0.0, None)
    sr = np.interp(ri, r_prof, np.nan_to_num(src_prof, nan=0.0))
    lo = 1 / h ** 2 - 1 / (2 * h * ri)
    di = -2 / h ** 2 - (m * m / ri ** 2 + mu2)
    up = 1 / h ** 2 + 1 / (2 * h * ri)
    ab = np.zeros((3, n - 1))
    ab[0, 1:] = up[:-1]
    ab[1] = di
    ab[2, :-1] = lo[1:]
    b = -sr.copy()
    b[-1] -= up[-1] * aR
    if m == 0:
        ab[1, 0] += lo[0]
    a = solve_banded((1, 1), ab, b)
    return r, np.concatenate([[0.0 if m else a[0]], a, [aR]])
