# =============================================================================
# src/pinned_force.py
#
# Pipeline stage : 0 Library
# Paper use      : Pinned-defect PDE: pins, force read-out, K1 fit (App.
#                  Pinned defects)
# Imported by    : scripts/analyse_force_note_pinned.py,
#                  scripts/analyse_pinned_pair_force.py,
#                  scripts/mechanism_tests/t1_pde_cin.py,
#                  scripts/pinned_pair_force.py, src/pinned_multi.py,
#                  src/polarization_locking.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Pinned in-aster / saddle pair in the active polar + concentration PDE.

The decisive test between the two in-sad theories (screened Green's function
vs unscreenable winding): hold an inward aster (+1) and a saddle (-1) a fixed
distance d apart, relax n and c with the full equations, and read off the
force on each core.  The ratio to the passive (zeta = 0) force at the same
geometry cancels box and lattice factors.

Pure numpy (no jax import) so the tests and the analysis layer can use it
anywhere; the runner (scripts/pinned_pair_force.py) supplies the right-hand
side R = dn/dt from scripts/field_kernel_jax.make_rhs.

Conventions (same as the PDE solvers)
-------------------------------------
* Arrays are indexed [i, j] = [x, y]; site (i, j) sits at (i*dx, j*dx), all
  positions and lengths here are PHYSICAL unless a name says `_cells`.
* "cells" = conc grid cells, 0.5 physical (the unit of the note, the GNN force
  tables and the pair-support histograms), independent of the grid used.
* Cores sit at plaquette centres, so no site is ever on a singularity.
* in-aster: +1 with n = -r_hat (theta = phi_a + pi, div n < 0 -- the rule in
  scripts/main_analyse_conc.classify_defect_types); saddle: -1, theta = -phi_s.
  The aster is at -x, the saddle at +x on one row: for that geometry the
  mirror-symmetric, unfrustrated saddle constant is exactly 0.
* F > 0 along +x.  With the aster at -x an attractive force on the saddle is
  F_x < 0 and on the aster F_x > 0.

Two force readouts
------------------
(b) constraint ("tweezer") force -- primary.  With the phase pinned on a disk
    D, the generalised force on the core position X at fixed c is
        F_i = -dE/dX_i = -sum_D |n| (R . e_theta) d_i theta_pin dx^2,
    R = dn/dt (= -dE/dn per area for fixed c; the zeta grad c term is an
    external field).  Free sites drop out once R = 0 there (steady state), so
    this is exact on the lattice; the free-site residual is the error bar.
(a) the note's Peach-Koehler read-out F = 2 pi K q (g x z_hat), g = grad of the
    regular phase at the core, from a harmonic multipole fit of
    theta_reg = arg[psi exp(-i theta_ideal)] in an annulus round the disk.
    Exact for harmonic theta_reg (zeta = 0); ring-dependent at zeta > 0.
"""
import numpy as np

# production PDE constants (run_pipeline_conc.generate_config / .in files)
K1 = 2.5          # polarisation stiffness
DF = 2.5          # c diffusivity
V0 = 1.0          # advection speed
A_COEF = 100.0    # a
B_COEF = 100.0    # b
XI = float(np.sqrt(K1 / A_COEF))   # core size, 0.158 physical
CONC_CELL = 0.5   # 1 "cell" in physical units
ELL_C = DF / V0   # 2.5 physical = 5 cells
C_MEAN_CONC = 1.0505   # conserved mean of c in the conc runs
TWO_PI = 2.0 * np.pi


def wrap(a):
    """Wrap angles to [-pi, pi)."""
    return (np.asarray(a) + np.pi) % TWO_PI - np.pi


def circmean(a):
    return float(np.angle(np.mean(np.exp(1j * np.asarray(a)))))


# -- geometry ------------------------------------------------------------------

class PairGeometry:
    """Box and core positions.  d_phys must be an integer number of dx."""

    def __init__(self, N, dx, d_phys):
        D = d_phys / dx
        Di = int(round(D))
        if abs(D - Di) > 1e-9:
            raise ValueError(f"d_phys={d_phys} is not a multiple of dx={dx}")
        if not (1 <= Di <= N // 2 - 2):
            raise ValueError(f"separation {Di} sites does not fit in N={N}")
        self.N, self.dx, self.L = int(N), float(dx), float(N * dx)
        self.d_phys, self.D = float(d_phys), Di
        self.ia = (self.N - Di) // 2          # aster plaquette (ia, jc)
        self.isd = self.ia + Di               # saddle plaquette (isd, jc)
        self.jc = self.N // 2
        self.xa = (self.ia + 0.5) * dx
        self.xs = (self.isd + 0.5) * dx
        self.ya = self.ys = (self.jc + 0.5) * dx
        x = np.arange(self.N) * dx
        self.X, self.Y = np.meshgrid(x, x, indexing="ij")

    @property
    def d_cells(self):
        return self.d_phys / CONC_CELL

    def rel(self, which):
        """Minimum-image offsets (dX, dY), distance r and angle phi of every
        site from core `which` ('aster' | 'saddle').  Cached; do not modify
        the returned arrays."""
        cache = self.__dict__.setdefault("_rel_cache", {})
        if which not in cache:
            x0, y0 = (self.xa, self.ya) if which == "aster" else (self.xs, self.ys)
            dX = self.X - x0
            dY = self.Y - y0
            dX -= self.L * np.round(dX / self.L)
            dY -= self.L * np.round(dY / self.L)
            cache[which] = (dX, dY, np.hypot(dX, dY), np.arctan2(dY, dX))
        return cache[which]

    def core_plaquettes(self):
        return {"aster": (self.ia, self.jc), "saddle": (self.isd, self.jc)}


# -- phase field with exactly the two defects, periodic, no seam ---------------

def pair_phase(geom, delta=0.0):
    """theta for +1 (in-aster) at the aster plaquette and -1 at the saddle.

    delta (radians) is a global phase added at the end: for a +1/-1 pair it is
    the relative phase of the note (0 inward aster, pi outward, pi/2 spiral;
    src/defect_active_force.aster_saddle uses the same convention).

    Built from the vorticity by lattice Poisson (the construction of
    xy_test/xy_sim.theta_from_defects, here in float64), PLUS the uniform twist
    that makes the windings round both torus cycles integers.  Without it the
    cumsum leaves a 2 pi d/L jump across one box edge; that jump would relax to
    the same twist, but at zeta > 0 it is a strong splay seed.  The minimal
    twist sector is chosen.  A global offset then makes the +1 an in-aster.
    """
    N = geom.N
    omega = np.zeros((N, N))
    omega[geom.ia, geom.jc] += TWO_PI
    omega[geom.isd, geom.jc] -= TWO_PI
    m = TWO_PI * np.arange(N) / N
    lam = 2.0 * (np.cos(m)[:, None] + np.cos(m)[None, :] - 2.0)
    lam[0, 0] = 1.0
    chi = np.real(np.fft.ifft2(np.fft.fft2(omega) / lam))
    x_link = -(chi - np.roll(chi, 1, axis=1))   # theta(i+1,j) - theta(i,j)
    y_link = (chi - np.roll(chi, 1, axis=0))    # theta(i,j+1) - theta(i,j)
    # uniform twist: cycle sums are equal mod 2 pi for every row/column
    # (plaquette windings are exact), so one value per direction fixes all.
    x_link = x_link - wrap(np.sum(x_link[:, 0])) / N
    y_link = y_link - wrap(np.sum(y_link[0, :])) / N
    dx_theta = np.roll(x_link, 1, axis=0)       # theta(i,j) - theta(i-1,j)
    dy_theta = np.roll(y_link, 1, axis=1)       # theta(i,j) - theta(i,j-1)
    theta = np.cumsum(dy_theta[0, :]) - dy_theta[0, 0]
    theta = theta[None, :] + (np.cumsum(dx_theta, axis=0) - dx_theta[0, :][None, :])

    # in-aster: theta - phi_a = pi on a ring round the +1
    _, _, ra, pa = geom.rel("aster")
    ring = (ra > 0.6) & (ra <= 1.5)
    theta = theta - circmean(theta[ring] - pa[ring] - np.pi)
    return theta + delta


def saddle_constant(geom, theta, delta=0.0):
    """Circular mean of theta + phi_s - delta on a ring round the saddle (0 expected)."""
    _, _, rs, ps = geom.rel("saddle")
    ring = (rs > 0.6) & (rs <= 1.5)
    return circmean(theta[ring] + ps[ring] - delta)


def seam_jump(theta):
    """Largest |wrapped| phase step across the periodic box edges (rad)."""
    jx = np.abs(wrap(theta[0, :] - theta[-1, :])).max()
    jy = np.abs(wrap(theta[:, 0] - theta[:, -1])).max()
    return float(max(jx, jy))


def c_far_below_threshold(L, zeta_max=50.0, safety=0.2):
    """Far-field c below which the lowest box mode (k = 2 pi/L) is linearly
    stable at zeta_max:  zeta v0 c < K1 Df k^2  (paper/analytic_anchor.tex).
    c_far * L^2 is then independent of L (~1 in physical units)."""
    return safety * K1 * DF * (TWO_PI / L) ** 2 / (zeta_max * V0)


def build_pair_state(geom, protocol="drained", clocal0=5.0, c_far=None,
                     c_uniform=C_MEAN_CONC, xi=XI, delta=0.0):
    """Initial (nx, ny, c).

    protocol 'drained': c = A exp(-r_a/ell_c) + c_far, far field below the
      instability threshold.  A is set so that, on the conc grid (dx = 0.5),
      the mean over the 4 core-plaquette corners equals clocal0 -- the
      quantity the GNN calls c_local.  The same A (hence the same mass M in
      physical units) is used on every grid.
    protocol 'literal': c uniform = c_uniform (the note's clean box at the
      conc density).
    """
    theta = pair_phase(geom, delta)
    _, _, ra, _ = geom.rel("aster")
    _, _, rs, _ = geom.rel("saddle")
    amp = np.tanh(ra / xi) * np.tanh(rs / xi)
    nx = amp * np.cos(theta)
    ny = amp * np.sin(theta)
    if protocol == "drained":
        if c_far is None:
            c_far = c_far_below_threshold(geom.L)
        r4 = CONC_CELL / np.sqrt(2.0)
        A = (clocal0 - c_far) * np.exp(r4 / ELL_C)
        c = A * np.exp(-ra / ELL_C) + c_far
    elif protocol == "literal":
        c = np.full_like(nx, float(c_uniform))
    else:
        raise ValueError(protocol)
    return nx, ny, c


# -- pins ----------------------------------------------------------------------

class PinSpec:
    """Disks of radius rpin (physical) round both cores.

    mode 'phase': n <- |n| (ux, uy) on the disk (magnitude free) -- primary;
    mode 'full' : n <- tanh-profile * (ux, uy).
    Carries the analytic d_i theta_pin needed by the constraint force.
    """

    def __init__(self, geom, rpin, mode="phase", xi=XI, delta=0.0):
        if mode not in ("phase", "full"):
            raise ValueError(mode)
        self.rpin, self.mode = float(rpin), mode
        eps = 1e-9
        dXa, dYa, ra, pa = geom.rel("aster")
        dXs, dYs, rs, ps = geom.rel("saddle")
        self.mask_a = ra <= rpin + eps
        self.mask_s = rs <= rpin + eps
        if not self.mask_a.any() or not self.mask_s.any():
            raise ValueError("pin disk contains no site")
        if np.any(self.mask_a & self.mask_s):
            raise ValueError("pin disks overlap")
        self.mask = self.mask_a | self.mask_s
        th = np.zeros_like(ra)
        self.delta = float(delta)
        th[self.mask_a] = pa[self.mask_a] + np.pi + self.delta
        th[self.mask_s] = -ps[self.mask_s] + self.delta
        self.theta = th
        # d_i theta_pin: grad(phi) = (-dY, dX)/r^2 ; saddle uses -grad(phi_s)
        dthx = np.zeros_like(ra)
        dthy = np.zeros_like(ra)
        ma, ms = self.mask_a, self.mask_s
        dthx[ma] = -dYa[ma] / ra[ma] ** 2
        dthy[ma] = dXa[ma] / ra[ma] ** 2
        dthx[ms] = dYs[ms] / rs[ms] ** 2
        dthy[ms] = -dXs[ms] / rs[ms] ** 2
        self.dthx, self.dthy = dthx, dthy
        # magnitude profile and its gradient (full pin only)
        fa, fs = np.tanh(ra / xi), np.tanh(rs / xi)
        dfa = (1.0 - fa ** 2) / xi
        dfs = (1.0 - fs ** 2) / xi
        self.f = fa * fs
        rah = np.where(ra > 0, ra, 1.0)
        rsh = np.where(rs > 0, rs, 1.0)
        self.dfx = dfa * (dXa / rah) * fs + fa * dfs * (dXs / rsh)
        self.dfy = dfa * (dYa / rah) * fs + fa * dfs * (dYs / rsh)
        amp = self.f if mode == "full" else 1.0
        self.ux = np.where(self.mask, amp * np.cos(th), 0.0)
        self.uy = np.where(self.mask, amp * np.sin(th), 0.0)

    def kernel_pin(self):
        """Tuple for field_kernel_jax.make_advance(..., pin=...)."""
        return (self.mask, self.ux, self.uy, self.mode)

    def apply(self, nx, ny):
        """numpy version of the kernel's pin step."""
        if self.mode == "phase":
            nm = np.hypot(nx, ny)
            return (np.where(self.mask, nm * self.ux, nx),
                    np.where(self.mask, nm * self.uy, ny))
        return np.where(self.mask, self.ux, nx), np.where(self.mask, self.uy, ny)


# -- (b) constraint force ------------------------------------------------------

def _centred_grad(f, dx):
    gx = (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / (2 * dx)
    gy = (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * dx)
    return gx, gy


def constraint_force(nx, ny, Rx, Ry, pin, geom, which):
    """Force on core `which` from the field, -dE/dX at fixed c, with the
    residual error bar and the disk torque.

    Returns dict Fx, Fy, torque, errx, erry (errors = |sum_free R.d_i n| over
    free sites within d/2 of the core, i.e. what an unconverged R would add).
    """
    dx = geom.dx
    mask = pin.mask_a if which == "aster" else pin.mask_s
    th = pin.theta
    ex, ey = -np.sin(th), np.cos(th)
    if pin.mode == "phase":
        nm = np.hypot(nx, ny)
        proj = nm * (Rx * ex + Ry * ey)
        Fx = -np.sum((proj * pin.dthx)[mask]) * dx * dx
        Fy = -np.sum((proj * pin.dthy)[mask]) * dx * dx
    else:
        ux, uy = np.cos(th), np.sin(th)
        # d_i n_pin = d_i f u + f d_i theta e_theta
        dnx_x = pin.dfx * ux + pin.f * pin.dthx * ex
        dny_x = pin.dfx * uy + pin.f * pin.dthx * ey
        dnx_y = pin.dfy * ux + pin.f * pin.dthy * ex
        dny_y = pin.dfy * uy + pin.f * pin.dthy * ey
        Fx = -np.sum((Rx * dnx_x + Ry * dny_x)[mask]) * dx * dx
        Fy = -np.sum((Rx * dnx_y + Ry * dny_y)[mask]) * dx * dx
        proj = pin.f * (Rx * ex + Ry * ey)
    torque = np.sum(proj[mask]) * dx * dx
    # residual on free sites near the core
    _, _, r, _ = geom.rel(which)
    near = (~pin.mask) & (r <= 0.5 * geom.d_phys)
    gxx, gxy = _centred_grad(nx, dx)
    gyx, gyy = _centred_grad(ny, dx)
    errx = abs(np.sum((Rx * gxx + Ry * gyx)[near])) * dx * dx
    erry = abs(np.sum((Rx * gxy + Ry * gyy)[near])) * dx * dx
    return {"Fx": float(Fx), "Fy": float(Fy), "torque": float(torque),
            "errx": float(errx), "erry": float(erry)}


# -- (a) Peach-Koehler from the regular phase ----------------------------------

CHARGE = {"aster": +1, "saddle": -1}


def theta_reg(nx, ny, geom, which, delta=0.0):
    """Regular phase round core `which`: arg[psi exp(-i theta_ideal)]."""
    _, _, _, p = geom.rel(which)
    th_ideal = (p + np.pi if which == "aster" else -p) + delta
    return np.angle((nx + 1j * ny) * np.exp(-1j * th_ideal))


def _basis(dX, dY, order):
    r2 = dX * dX + dY * dY
    cols = [np.ones_like(dX), dX, dY, dX / r2, dY / r2]
    if order == "quad":
        c2 = (dX * dX - dY * dY) / r2
        s2 = 2 * dX * dY / r2
        cols += [r2 * c2, r2 * s2, c2 / r2, s2 / r2]
    return np.stack(cols, axis=1)


def pk_force(nx, ny, geom, which, rpin, R_fit, order="auto", delta=0.0):
    """F = 2 pi K q (g x z_hat), g from a harmonic multipole fit of theta_reg
    on free sites with rpin < r <= R_fit (needs >= 2 distinct radii).
    Returns dict Fx, Fy, gx, gy, npts, order, rms (fit residual, rad)."""
    th = theta_reg(nx, ny, geom, which, delta)
    dX, dY, r, _ = geom.rel(which)
    sel = (r > rpin + 1e-9) & (r <= R_fit + 1e-9)
    npts = int(sel.sum())
    if order == "auto":
        order = "quad" if npts >= 27 else "dipole"
    nb = 9 if order == "quad" else 5
    # a single ring cannot separate g.x from the Dirichlet dipole g.x/r^2
    n_radii = len(np.unique(np.round(r[sel], 9)))
    if npts < nb + 2 or n_radii < 2:
        return {"Fx": np.nan, "Fy": np.nan, "gx": np.nan, "gy": np.nan,
                "npts": npts, "order": order, "rms": np.nan}
    A = _basis(dX[sel], dY[sel], order)
    y = wrap(th[sel] - circmean(th[sel]))
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rms = float(np.sqrt(np.mean((A @ coef - y) ** 2)))
    gx, gy = float(coef[1]), float(coef[2])
    q = CHARGE[which]
    return {"Fx": TWO_PI * K1 * q * gy, "Fy": -TWO_PI * K1 * q * gx,
            "gx": gx, "gy": gy, "npts": npts, "order": order, "rms": rms}


def pk_ring_profile(nx, ny, geom, which, pin, r_edges):
    """Cross-check: mean of centred-difference grad theta_reg over rings,
    using only sites whose 4 neighbours are free.  Returns list of
    (r_lo, r_hi, n, gx, gy)."""
    th = theta_reg(nx, ny, geom, which)
    dx = geom.dx
    gx = wrap(np.roll(th, -1, 0) - np.roll(th, 1, 0)) / (2 * dx)
    gy = wrap(np.roll(th, -1, 1) - np.roll(th, 1, 1)) / (2 * dx)
    free4 = ~(pin.mask | np.roll(pin.mask, 1, 0) | np.roll(pin.mask, -1, 0)
              | np.roll(pin.mask, 1, 1) | np.roll(pin.mask, -1, 1))
    _, _, r, _ = geom.rel(which)
    out = []
    for lo, hi in zip(r_edges[:-1], r_edges[1:]):
        s = free4 & (r > lo) & (r <= hi)
        n = int(s.sum())
        out.append((float(lo), float(hi), n,
                    float(gx[s].mean()) if n else np.nan,
                    float(gy[s].mean()) if n else np.nan))
    return out


# -- diagnostics ---------------------------------------------------------------

def plaquette_charges(nx, ny):
    """Integer winding of every plaquette, fully periodic (includes the wrap
    row/column that main_analyse_conc.find_defects skips)."""
    phi = np.arctan2(ny, nx)
    p10 = np.roll(phi, -1, 0)
    p11 = np.roll(p10, -1, 1)
    p01 = np.roll(phi, -1, 1)
    s = wrap(p10 - phi) + wrap(p11 - p10) + wrap(p01 - p11) + wrap(phi - p01)
    return np.rint(s / TWO_PI).astype(int)


def extra_defects(nx, ny, geom):
    """Defects other than the two pinned cores: (n_extra, list of (i, j, q),
    charge on the aster plaquette, charge on the saddle plaquette)."""
    q = plaquette_charges(nx, ny)
    cores = geom.core_plaquettes()
    qa = int(q[cores["aster"]])
    qs = int(q[cores["saddle"]])
    q = q.copy()
    q[cores["aster"]] = 0
    q[cores["saddle"]] = 0
    idx = np.argwhere(q != 0)
    extras = [(int(i), int(j), int(q[i, j])) for i, j in idx]
    return len(extras), extras, qa, qs


def corner_divergence(nx, ny, geom, which):
    """div n at the 4 corners of the core plaquette, with the central
    differences of main_analyse_conc.classify_defect_types (no 1/dx)."""
    i0, j0 = geom.core_plaquettes()[which]
    N = geom.N
    out = []
    for di in (0, 1):
        for dj in (0, 1):
            i, j = (i0 + di) % N, (j0 + dj) % N
            dnx = (nx[(i + 1) % N, j] - nx[(i - 1) % N, j]) / 2.0
            dny = (ny[i, (j + 1) % N] - ny[i, (j - 1) % N]) / 2.0
            out.append(float(dnx + dny))
    return out


def c_local(c, geom, which):
    """Mean over the 4 core-plaquette corners (= bilinear c at the core, the
    GNN's c_local)."""
    i0, j0 = geom.core_plaquettes()[which]
    N = geom.N
    return float(np.mean([c[(i0 + a) % N, (j0 + b) % N] for a in (0, 1) for b in (0, 1)]))


def radial_profile(f, geom, which, dr, r_max):
    """Azimuthal mean of f round core `which` in bins of width dr.
    Returns (mean r per bin, mean f per bin, count per bin)."""
    _, _, r, _ = geom.rel(which)
    edges = np.arange(0.0, r_max + dr, dr)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    nb = len(edges) - 1
    s = np.bincount(idx[ok], weights=f.ravel()[ok], minlength=nb)
    n = np.bincount(idx[ok], minlength=nb)
    rs = np.bincount(idx[ok], weights=r.ravel()[ok], minlength=nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        return rs / n, s / n, n


def aligning_mass2(c, nx, ny, geom, zeta, dr=None, r_max=None):
    """m^2(r) = zeta |d cbar/dr| / (K1 |n|bar) round the aster: the local
    phase-locking strength behind Theory A.  Returns r, m2, cbar."""
    dr = dr or max(geom.dx, 0.25)
    r_max = r_max or 0.45 * geom.L
    r, cb, n = radial_profile(c, geom, "aster", dr, r_max)
    _, nb, _ = radial_profile(np.hypot(nx, ny), geom, "aster", dr, r_max)
    ok = n > 0
    r, cb, nb = r[ok], cb[ok], nb[ok]
    dc = np.gradient(cb, r)
    return r, zeta * np.abs(dc) / (K1 * nb), cb


# -- theory curves -------------------------------------------------------------

def lambda_th_cells(zeta, c):
    """sqrt(K D/(zeta v0 c)) in cells (= 5/sqrt(zeta c))."""
    return np.sqrt(K1 * DF / (np.asarray(zeta, float) * V0 * np.asarray(c, float))) / CONC_CELL


def theory_a1_ratio(r_cells, zeta, c0=5.0, l_cells=10.0):
    """Note's Theory A (reconstructed): WKB force of the exponentially
    screened Green's function (lap - 1/L(r)^2) G = -delta, L = L0 e^{r/l},
    relative to bare 1/r.  l = 2 ell_c because lambda ~ c^-1/2 and the halo
    is c0 e^{-r/ell_c}; L0 = lambda_th(zeta, c0).  Reproduces the note's
    ~4e-4 (zeta 10) and ~9e-9 (zeta 50) at r = 10 cells with c0 = 5."""
    r = np.asarray(r_cells, float)
    L0 = lambda_th_cells(zeta, c0)
    k = np.exp(-r / l_cells) / L0
    Phi = (l_cells / L0) * (1.0 - np.exp(-r / l_cells))
    return np.sqrt(np.pi * r * k / 2.0) * np.exp(-Phi) * (1.0 + (0.5 - r / (2 * l_cells)) / (r * k))


def theory_a2_ratio(r_prof, m2_prof, r_eval, lattice_dx=None, r_min=None, n_grid=20000):
    """Theory A on a measured screening profile: bounded radial Green's
    function of (lap - m^2(r)) G = -delta (the plateau solution the note
    uses: G' = 0 at the box edge), normalised to unit flux at r_min.
    Returns F_A/F_0 = r G'(r) / (r_min G'(r_min)) at r_eval.

    Solved as the Riccati equation for y = G'/G,  y' = m^2 - y^2 - y/r,
    integrated INWARD from r_max (y = 0) with fixed-step RK4 on a log grid
    (stable inward; no overflow however strong the screening), then
    F_A/F_0 = [r y(r) / (r_min y(r_min))] exp(int_{r_min}^{r} y dr').
    lattice_dx: replace m^2 by the 5-point-lattice decay rate
    [acosh(1 + m^2 dx^2/2)/dx]^2.  All lengths physical."""
    r_prof = np.asarray(r_prof, float)
    m2 = np.clip(np.asarray(m2_prof, float), 0.0, None)
    if lattice_dx:
        m2 = (np.arccosh(1.0 + 0.5 * m2 * lattice_dx ** 2) / lattice_dx) ** 2
    r_min = float(r_min if r_min is not None else r_prof[0])
    r_max = float(r_prof[-1])
    rg = np.geomspace(r_max, r_min, n_grid)          # inward
    mg = np.interp(rg, r_prof, m2)

    def f(r, y, mm):
        return mm - y * y - y / r

    y = np.zeros_like(rg)
    for k in range(n_grid - 1):
        r0, h = rg[k], rg[k + 1] - rg[k]              # h < 0
        m0, m1 = mg[k], mg[k + 1]
        mh = 0.5 * (m0 + m1)
        k1 = f(r0, y[k], m0)
        k2 = f(r0 + h / 2, y[k] + h / 2 * k1, mh)
        k3 = f(r0 + h / 2, y[k] + h / 2 * k2, mh)
        k4 = f(r0 + h, y[k] + h * k3, m1)
        y[k + 1] = y[k] + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    ro, yo = rg[::-1], y[::-1]                         # outward order
    I = np.concatenate([[0.0], np.cumsum(0.5 * (yo[1:] + yo[:-1]) * np.diff(ro))])
    ymin = yo[0]
    r_eval = np.asarray(r_eval, float)
    if not np.isfinite(ymin) or ymin == 0.0:
        return np.full(r_eval.shape, np.nan)
    ye = np.interp(r_eval, ro, yo)
    Ie = np.interp(r_eval, ro, I)
    return (r_eval * ye) / (r_min * ymin) * np.exp(Ie)


def theory_c_ratio(d, R):
    """Phase-locked cloud of radius R (Dirichlet image charges): an unscreened
    +1 whose phase is frozen inside R.  F/F0 = 2 - 1/(1 - R^2/d^2); weakened,
    not exponentially screened, and repulsive once R > d/sqrt(2)."""
    d = np.asarray(d, float)
    return 2.0 - 1.0 / (1.0 - (R / d) ** 2)


def passive_torus_target(d_phys, L, r_disk):
    """zeta = 0 force magnitude on either core, in units of 2 pi K/d:
    Weierstrass images (1 - pi d^2/L^2) + topological twist (+2 pi d^2/L^2)
    and the locked aster disk (1 - r^2/d^2)."""
    return (1.0 + np.pi * d_phys ** 2 / L ** 2) * (1.0 - (r_disk / d_phys) ** 2)
