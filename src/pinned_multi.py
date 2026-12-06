# =============================================================================
# src/pinned_multi.py
#
# Pipeline stage : 0 Library
# Paper use      : Many pinned defects in one PDE run (App. Pinned defects)
# Imported by    : scripts/mechanism_tests/t1_pde_cin.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""Many pinned defects in the frozen-c polar PDE (mechanism tests T1 and T3, 2026-11-21).

This module extends src/pinned_force.py from one pinned pair to N pinned defects.

* Each defect k gets a phase pin on a disk of radius rpin_k. The pin angle is
  theta_pin = q_k phi_k + delta_k. The offset delta_k comes from a ring
  circular mean of theta - q_k phi_k (fit_offsets). It does not enter the force.
* A patch of a large frame can have a "band": the outer `band` sites hold n
  fixed (full pin) at the frame values. Thus the periodic roll of the kernel
  does not couple the opposite patch edges.
* c is frozen. Then c enters the n equation only as zeta grad c. Thus the
  relaxer uses z = 1 and c_eff = zeta * c'. One jit serves every (zeta, s)
  variant through jax.vmap over c_eff.
* With c frozen and k2 = l = Ta = 0, the n equation is the exact lattice
  gradient flow dn/dt = R = -dE/dn. The force on core k is the constraint
  ("tweezer") force of src/pinned_force.constraint_force:
      F_i = -sum_{disk k} |n| (R . e_theta) d_i theta_pin dx^2,
      d theta_pin = q_k (-dY, dX) / r^2.
  The error bar is |sum_free R . d_i n| dx^2 on the free sites near the core.

Conventions: arrays [i, j] = site at (i dx, j dx); axis 0 = x. Positions here
are in GRID units (site index, sub-grid) unless a name says _phys.
"""
import numpy as np

from pinned_force import K1, A_COEF, B_COEF, TWO_PI, wrap, circmean

DT = 5e-4


# -- pins ----------------------------------------------------------------------

def min_image(d, n):
    """Minimum-image offset on a periodic axis of n sites."""
    return d - n * np.round(d / n)


class MultiPin:
    """Phase pins round N cores on a grid of shape (nxs, nys), plus an optional band.

    gx, gy  : core positions, grid units (any real value; minimum image is used
              when periodic=True, else plain offsets).
    q       : charges (+1 / -1).
    delta   : pin offsets (radians); theta_pin = q phi + delta.
    rpin    : pin radius (physical), scalar or per core.
    band    : width (sites) of the fixed outer band (0 = none, periodic box).
    """

    def __init__(self, shape, dx, gx, gy, q, delta, rpin, band=0, periodic=True):
        self.shape, self.dx = shape, float(dx)
        self.gx, self.gy = np.asarray(gx, float), np.asarray(gy, float)
        self.q = np.asarray(q, int)
        self.n = len(self.q)
        self.rpin = np.broadcast_to(np.asarray(rpin, float), (self.n,)).copy()
        ii = np.arange(shape[0])[:, None] * np.ones((1, shape[1]))
        jj = np.ones((shape[0], 1)) * np.arange(shape[1])[None, :]
        self.ii, self.jj = ii, jj
        self.band = int(band)
        bm = np.zeros(shape, bool)
        if band > 0:
            bm[:band, :] = bm[-band:, :] = True
            bm[:, :band] = bm[:, -band:] = True
        self.band_mask = bm
        self.periodic = periodic
        self.label = -np.ones(shape, int)
        self.theta = np.zeros(shape)
        self.dthx = np.zeros(shape)
        self.dthy = np.zeros(shape)
        self._rel = {}
        self.set_delta(delta)

    def rel(self, k):
        """Physical offsets (dX, dY, r, phi) of every site from core k."""
        if k not in self._rel:
            di, dj = self.ii - self.gx[k], self.jj - self.gy[k]
            if self.periodic:
                di, dj = min_image(di, self.shape[0]), min_image(dj, self.shape[1])
            dX, dY = di * self.dx, dj * self.dx
            self._rel[k] = (dX, dY, np.hypot(dX, dY), np.arctan2(dY, dX))
        return self._rel[k]

    def set_delta(self, delta):
        self.delta = np.broadcast_to(np.asarray(delta, float), (self.n,)).copy()
        self.label[:] = -1
        self.theta[:] = 0.0
        self.dthx[:] = 0.0
        self.dthy[:] = 0.0
        for k in range(self.n):
            dX, dY, r, phi = self.rel(k)
            m = (r <= self.rpin[k] + 1e-9) & (~self.band_mask)
            if np.any(m & (self.label >= 0)):
                raise ValueError(f"pin disk {k} overlaps another disk")
            self.label[m] = k
            self.theta[m] = self.q[k] * phi[m] + self.delta[k]
            rr = np.where(r > 0, r, 1.0)
            self.dthx[m] = self.q[k] * (-dY[m]) / rr[m] ** 2
            self.dthy[m] = self.q[k] * dX[m] / rr[m] ** 2
        self.mask = self.label >= 0
        # q phi on the disk sites (theta_pin without the offset): theta for other offsets
        self.phase0 = np.where(self.mask, self.theta - self.delta[np.maximum(self.label, 0)], 0.0)
        self.ux = np.where(self.mask, np.cos(self.theta), 0.0)
        self.uy = np.where(self.mask, np.sin(self.theta), 0.0)

    def theta_for(self, delta):
        """theta_pin for other offsets (same disks); 0 off the disks."""
        delta = np.asarray(delta, float)
        return np.where(self.mask, self.phase0 + delta[np.maximum(self.label, 0)], 0.0)

    def n_sites(self):
        return np.bincount(self.label[self.mask], minlength=self.n)


def resolve_overlaps(gx, gy, dx, rpin, shape=None, min_r=0.15):
    """Per-core pin radius: shrink both radii of a close pair to (dist - dx)/2.
    A radius below min_r becomes 0 (no pin; the core is then free)."""
    gx, gy = np.asarray(gx, float), np.asarray(gy, float)
    n = len(gx)
    r = np.full(n, float(rpin))
    for a in range(n):
        for b in range(a + 1, n):
            di, dj = gx[a] - gx[b], gy[a] - gy[b]
            if shape is not None:
                di, dj = min_image(di, shape[0]), min_image(dj, shape[1])
            dist = np.hypot(di, dj) * dx
            lim = (dist - dx) / 2.0
            if lim < r[a]:
                r[a] = lim
            if lim < r[b]:
                r[b] = lim
    r[r < min_r] = 0.0
    return r


def fit_offsets(nx, ny, pin, r_lo=None, r_hi=1.0):
    """delta_k = circmean(theta - q_k phi_k) on the ring r_lo < r <= r_hi round each
    core (free sites only; r_lo = rpin_k by default)."""
    th = np.arctan2(ny, nx)
    out = np.zeros(pin.n)
    for k in range(pin.n):
        _, _, r, phi = pin.rel(k)
        lo = pin.rpin[k] if r_lo is None else r_lo
        ring = (r > lo) & (r <= max(r_hi, lo + 2 * pin.dx)) & (~pin.mask) & (~pin.band_mask)
        if not ring.any():
            ring = (r > lo) & (r <= lo + 3 * pin.dx)
        out[k] = circmean(th[ring] - pin.q[k] * phi[ring])
    return out


# -- forces --------------------------------------------------------------------

def _cgrad(f, dx):
    gx = (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / (2 * dx)
    gy = (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2 * dx)
    return gx, gy


def constraint_forces(nx, ny, Rx, Ry, pin, cores, r_err, theta=None):
    """Tweezer force on each core in `cores` (list of indices).

    Returns arrays Fx, Fy, torque, errx, erry (len(cores)). R = dn/dt of the
    FULL rhs (cubic term included) at the state (nx, ny). r_err (physical,
    scalar or per core): free sites within it give the error bar. theta =
    the pin angles actually used (pin.theta_for(delta)); default pin.theta."""
    dx = pin.dx
    nm = np.hypot(nx, ny)
    th = pin.theta if theta is None else theta
    ex, ey = -np.sin(th), np.cos(th)
    proj = nm * (Rx * ex + Ry * ey)
    gxx, gxy = _cgrad(nx, dx)
    gyx, gyy = _cgrad(ny, dx)
    free = (~pin.mask) & (~pin.band_mask)
    r_err = np.broadcast_to(np.asarray(r_err, float), (len(cores),))
    out = {k: np.zeros(len(cores)) for k in ("Fx", "Fy", "torque", "errx", "erry", "nsite")}
    for a, k in enumerate(cores):
        m = pin.label == k
        out["Fx"][a] = -np.sum((proj * pin.dthx)[m]) * dx * dx
        out["Fy"][a] = -np.sum((proj * pin.dthy)[m]) * dx * dx
        out["torque"][a] = np.sum(proj[m]) * dx * dx
        out["nsite"][a] = m.sum()
        _, _, r, _ = pin.rel(k)
        near = free & (r <= r_err[a])
        out["errx"][a] = abs(np.sum((Rx * gxx + Ry * gyx)[near])) * dx * dx
        out["erry"][a] = abs(np.sum((Rx * gxy + Ry * gyy)[near])) * dx * dx
    return out


# -- halo rescale --------------------------------------------------------------

def halo_weight(shape, dx, ga, others, r_in=5.0, r_out=7.5, periodic_n=None):
    """Weight w of the halo of the in-aster at grid point ga = (gx, gy): 1 for
    r < r_in, a cosine taper to 0 at r_out, and 0 on sites whose nearest
    in-aster is not this one. `others` = grid positions (M, 2) of the other
    in-asters (any distance). periodic_n = full-frame size for the minimum
    image of the others (None = plain offsets)."""
    ii = np.arange(shape[0])[:, None] * np.ones((1, shape[1]))
    jj = np.ones((shape[0], 1)) * np.arange(shape[1])[None, :]
    r0 = np.hypot(ii - ga[0], jj - ga[1]) * dx
    w = np.where(r0 < r_in, 1.0,
                 np.where(r0 < r_out, 0.5 * (1 + np.cos(np.pi * (r0 - r_in) / (r_out - r_in))), 0.0))
    for ox, oy in np.asarray(others, float).reshape(-1, 2):
        di, dj = ii - ox, jj - oy
        if periodic_n is not None:
            di, dj = min_image(di, periodic_n), min_image(dj, periodic_n)
        w = np.where(np.hypot(di, dj) * dx < r0, 0.0, w)
    return w


def scale_halo(c, w, s, mode="mult", c_bg=None):
    """mult: c' = c (1 + (s - 1) w)  (keeps c_in' = s c_in, as the network test);
    bg:   c' = c + (s - 1) w (c - c_bg)."""
    if mode == "mult":
        return c * (1.0 + (s - 1.0) * w)
    return c + (s - 1.0) * w * (c - c_bg)


# -- wall fraction -------------------------------------------------------------

def bilinear_many(f, x, y):
    """Bilinear values at grid coordinates (x, y) (arrays), clamped (patch, no wrap)."""
    nx_, ny_ = f.shape
    x = np.clip(x, 0, nx_ - 1.000001)
    y = np.clip(y, 0, ny_ - 1.000001)
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    u, v = x - i, y - j
    return ((1 - u) * (1 - v) * f[i, j] + u * (1 - v) * f[i + 1, j]
            + (1 - u) * v * f[i, j + 1] + u * v * f[i + 1, j + 1])


def wall_fraction(nx, ny, ceff, dx, ga, gs, rho, M=720):
    """Winding of the deviation psi = theta - theta_aster on a circle of radius
    rho (physical) round the saddle at gs; the aster (in-aster) is at ga.

    Returns dict: lam (= sqrt(K/|grad c_eff|) at the saddle; inf at c_eff = 0),
    tension (8K/lam), loc (largest share of the -2 pi winding in a window of
    width max(2 lam/rho, 2pi/36)), pass (window/2pi), phi = (loc-pass)/(1-pass),
    dir (window centre relative to the aster->saddle direction, degrees; 0 = away
    from the aster), q90 (share in the fixed 90-degree sector that faces away
    from the aster; 0.25 = uniform)."""
    gx_, gy_ = _cgrad(ceff, dx)
    g = float(np.hypot(bilinear_many(gx_, np.array([gs[0]]), np.array([gs[1]])),
                       bilinear_many(gy_, np.array([gs[0]]), np.array([gs[1]])))[0])
    lam = np.sqrt(K1 / g) if g > 0 else np.inf
    al = np.linspace(0, TWO_PI, M, endpoint=False)
    x = gs[0] + rho / dx * np.cos(al)
    y = gs[1] + rho / dx * np.sin(al)
    th = np.arctan2(bilinear_many(ny, x, y), bilinear_many(nx, x, y))
    th_rad = np.arctan2(y - ga[1], x - ga[0]) + np.pi
    psi = np.unwrap(wrap(th - th_rad))
    dpsi = np.diff(np.concatenate([psi, [psi[0] - TWO_PI]]))
    axis = np.arctan2(gs[1] - ga[1], gs[0] - ga[0])            # away from the aster
    rel = wrap(al - axis)
    q90 = float(-np.sum(dpsi[np.abs(rel) <= np.pi / 4]) / TWO_PI)
    out = dict(lam=lam, tension=8 * K1 / lam if np.isfinite(lam) else 0.0, q90=q90,
               total=float(np.sum(dpsi) / TWO_PI))
    if not np.isfinite(lam):
        out.update(loc=np.nan, pass_=np.nan, phi=np.nan, dir=np.nan)
        return out
    w = max(2 * lam / rho, TWO_PI / 36)
    nw = min(M, max(1, int(round(w / TWO_PI * M))))
    s = np.convolve(np.concatenate([dpsi, dpsi[:nw]]), np.ones(nw), "valid")[:M]
    j = int(np.argmax(-s))                                    # the share of the -2 pi
    loc = float(-s[j] / TWO_PI)
    pas = nw / M
    centre = al[(j + nw // 2) % M]
    out.update(loc=loc, pass_=pas, phi=(loc - pas) / (1 - pas) if pas < 1 else np.nan,
               dir=float(np.degrees(wrap(centre - axis))))
    return out


# -- winding count -------------------------------------------------------------

def plaquette_charge_map(nx, ny):
    """Plaquette windings (i, j)->(i+1, j)->(i+1, j+1)->(i, j+1), non-periodic
    (shape (n-1, m-1)); +1 for asters."""
    th = np.arctan2(ny, nx)
    a, b = th[:-1, :-1], th[1:, :-1]
    c, d = th[1:, 1:], th[:-1, 1:]
    s = wrap(b - a) + wrap(c - b) + wrap(d - c) + wrap(a - d)
    return np.rint(s / TWO_PI).astype(int)


# -- Poisson phase for N charges (periodic box) ---------------------------------

def poisson_phase_multi(N, pi, pj, q):
    """theta on an N x N periodic grid with charge q_k at plaquette (pi_k, pj_k)
    (the core sits at grid point (pi + 0.5, pj + 0.5)). Generalises
    pinned_force.pair_phase (lattice Poisson + uniform twist, no seam).
    Sum of q must be 0. No global offset is applied."""
    if int(np.sum(q)) != 0:
        raise ValueError("total charge must be 0 on a torus")
    omega = np.zeros((N, N))
    for a, b, qq in zip(pi, pj, q):
        omega[int(a) % N, int(b) % N] += TWO_PI * qq
    m = TWO_PI * np.arange(N) / N
    lam = 2.0 * (np.cos(m)[:, None] + np.cos(m)[None, :] - 2.0)
    lam[0, 0] = 1.0
    chi = np.real(np.fft.ifft2(np.fft.fft2(omega) / lam))
    x_link = -(chi - np.roll(chi, 1, axis=1))
    y_link = (chi - np.roll(chi, 1, axis=0))
    x_link = x_link - wrap(np.sum(x_link[:, 0])) / N
    y_link = y_link - wrap(np.sum(y_link[0, :])) / N
    dx_theta = np.roll(x_link, 1, axis=0)
    dy_theta = np.roll(y_link, 1, axis=1)
    theta = np.cumsum(dy_theta[0, :]) - dy_theta[0, 0]
    theta = theta[None, :] + (np.cumsum(dx_theta, axis=0) - dx_theta[0, :][None, :])
    return theta


# -- JAX relaxer -----------------------------------------------------------------

def make_relaxer(dx, dt=DT, k1=K1, a=A_COEF, b=B_COEF, batched_pins=False):
    """Return (run, rhs_full).

    run(nx, ny, ceff, pin_mask, ux, uy, band_mask, bx, by, nsteps) -> (nx, ny)
      batched over the leading axis of nx, ny, ceff, ux, uy (jax.vmap); masks and
      band values are shared (batched_pins=True: every array but nsteps is batched). Explicit Euler for the linear terms, backward
      Euler for -b|n|^2 n (as make_advance cubic_implicit=True), then the phase
      pins, then the band. z = 1, c frozen (c_eff = zeta c').
    rhs_full(nx, ny, ceff) -> (Rx, Ry): dn/dt with the cubic term (batched)."""
    import jax
    import jax.numpy as jnp
    from field_kernel_jax import make_rhs

    rhs_lin = make_rhs(dx, k1, 0.0, 0.0, 1.0, a, 0.0, 0.0, 0.0, cubic=False)
    rhs_cub = make_rhs(dx, k1, 0.0, 0.0, 1.0, a, b, 0.0, 0.0, cubic=True)
    dtb = dt * b

    def implicit(px, py):
        qq = jnp.sqrt(px * px + py * py)
        m = jnp.minimum(qq, jnp.cbrt(qq / dtb))
        for _ in range(8):
            m = m - (dtb * m * m * m + m - qq) / (3.0 * dtb * m * m + 1.0)
        s = 1.0 / (1.0 + dtb * m * m)
        return px * s, py * s

    def run1(nx, ny, ceff, pm, ux, uy, bm, bx, by, nsteps):
        def body(_, carry):
            nx, ny = carry
            fx, fy, _ = rhs_lin(nx, ny, ceff)
            px, py = implicit(nx + dt * fx, ny + dt * fy)
            mag = jnp.sqrt(px * px + py * py)
            px = jnp.where(pm, mag * ux, px)
            py = jnp.where(pm, mag * uy, py)
            px = jnp.where(bm, bx, px)
            py = jnp.where(bm, by, py)
            return px, py
        return jax.lax.fori_loop(0, nsteps, body, (nx, ny))

    ax = (0, 0, 0, 0, 0, 0, 0, 0, 0, None) if batched_pins else (0, 0, 0, None, 0, 0, None, None, None, None)
    run = jax.jit(jax.vmap(run1, in_axes=ax), static_argnums=(9,))

    def rhs1(nx, ny, ceff):
        fx, fy, _ = rhs_cub(nx, ny, ceff)
        return fx, fy
    rhs_full = jax.jit(jax.vmap(rhs1))
    return run, rhs_full
