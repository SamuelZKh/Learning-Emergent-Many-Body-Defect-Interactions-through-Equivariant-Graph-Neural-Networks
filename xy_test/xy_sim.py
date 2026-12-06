# =============================================================================
# xy_test/xy_sim.py
#
# Pipeline stage : 9 XY model
# Paper use      : Soft-spin XY simulation (App. XY model controls)
# Imported by    : xy_test/generate_xy_data.py, xy_test/yurke/yurke_field.py
# See README.md for the full pipeline and the order of the jobs.
# =============================================================================
"""2D XY model with topological defects — simulation, defect detection, tracking.

Why this file exists
--------------------
The active-nematic pipeline learns a defect force law whose ground truth is
unknown.  The 2D XY model is the same *kind* of problem (point topological
defects moving in a relaxing order-parameter field) but with an *exactly
known* interaction:

    E(r) = -2*pi*J*q_i*q_j*ln(r/a)        =>   F(r) = -2*pi*J*q_i*q_j / r

i.e. a 2D Coulomb law — like charges repel, opposite charges attract, and the
magnitude falls off as 1/r.  Under the relaxational ("model A") dynamics used
here the defects are overdamped, so the measured displacement per frame is
proportional to the force up to a mobility that carries a weak ln(r/a)
correction (Ambegaokar-Halperin-Nelson-Siggia vortex friction).  That makes
the *shape* exponent the sharp test: d(log|F|)/d(log r) ~ -1.

Conventions
-----------
* Field ``theta`` has shape (L, L); site (i, j) sits at position (i, j).
  Axis 0 is x, axis 1 is y.  Periodic boundaries in both directions.
* Plaquette (i, j) has corners (i,j), (i+1,j), (i+1,j+1), (i,j+1) and its
  centre is at (i+0.5, j+0.5).  Defect positions are in these lattice units,
  with box size L.
* Charge q = +1 or -1 (higher windings are recorded but discarded by the
  data generator, which is a two-species test).
"""

import numpy as np

try:  # JAX is used for the field update; numpy fallback keeps the module importable
    import jax
    import jax.numpy as jnp
    _HAS_JAX = True
except Exception:  # pragma: no cover
    _HAS_JAX = False

TWO_PI = 2.0 * np.pi


# ── Field initialisation ────────────────────────────────────────────────────

def random_theta(L, seed):
    """Infinite-temperature initial condition (random phases)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-np.pi, np.pi, size=(L, L)).astype(np.float32)


def theta_from_defects(L, centres, charges, method="fft"):
    """Phase field containing exactly the requested vortices, periodic in both
    directions.

    ``method="atan2"`` is the textbook superposition
    ``theta = sum_k q_k atan2(y - y_k, x - x_k)``.  On a torus it is *wrong*:
    the minimum-image branch cuts do not cancel at the box edge, and the
    resulting seam carries a real extra vortex-antivortex pair (verified
    2026-07-25 — every constructed "2-defect" field actually contained 4).

    ``method="fft"`` (default) builds the field from its vorticity instead.
    Putting winding 2*pi*q_k on the target plaquettes, solving the *lattice*
    Poisson equation lap(chi) = omega by FFT, and integrating the link phases
    theta(i,j) - theta(i-1,j) = chi(i,j) - chi(i-1,j),
    theta(i,j) - theta(i,j-1) = -(chi(i,j) - chi(i,j-1))
    reproduces the plaquette winding exactly, is periodic to machine
    precision, and creates no seam.  Defect centres are snapped to plaquette
    centres (the construction is charge-quantised); callers measure the actual
    separation from the detector afterwards, so this costs nothing.
    """
    if method == "atan2":
        x = np.arange(L, dtype=np.float32)
        X, Y = np.meshgrid(x, x, indexing="ij")
        theta = np.zeros((L, L), dtype=np.float32)
        for (cx, cy), q in zip(centres, charges):
            dx = X - cx
            dy = Y - cy
            dx -= L * np.round(dx / L)
            dy -= L * np.round(dy / L)
            theta += q * np.arctan2(dy, dx)
        return theta.astype(np.float32)

    if int(np.sum(charges)) != 0:
        raise ValueError("periodic construction requires a neutral charge set")

    omega = np.zeros((L, L))
    for (cx, cy), q in zip(centres, charges):
        i = int(np.rint(cx - 0.5)) % L
        j = int(np.rint(cy - 0.5)) % L
        omega[i, j] += TWO_PI * q

    m = TWO_PI * np.arange(L) / L
    lam = 2.0 * (np.cos(m)[:, None] + np.cos(m)[None, :] - 2.0)  # lattice lap
    lam[0, 0] = 1.0                       # neutral source has no k=0 component
    chi = np.real(np.fft.ifft2(np.fft.fft2(omega) / lam))

    # grad(theta) = z_hat x grad(chi):  d_x theta = -d_y chi, d_y theta = +d_x chi.
    # Link phases, staggered so that the plaquette circulation
    # X(i,j) + Y(i+1,j) - X(i,j+1) - Y(i,j) is exactly lap(chi)(i,j) = omega(i,j).
    x_link = -(chi - np.roll(chi, 1, axis=1))    # X(i,j) = theta(i+1,j) - theta(i,j)
    y_link = (chi - np.roll(chi, 1, axis=0))     # Y(i,j) = theta(i,j+1) - theta(i,j)
    dx_theta = np.roll(x_link, 1, axis=0)        # theta(i,j) - theta(i-1,j)
    dy_theta = np.roll(y_link, 1, axis=1)        # theta(i,j) - theta(i,j-1)
    theta = np.cumsum(dy_theta[0, :]) - dy_theta[0, 0]   # column i=0, theta(0,0)=0
    theta = theta[None, :] + (np.cumsum(dx_theta, axis=0)
                              - dx_theta[0, :][None, :])
    return theta.astype(np.float32)


def defect_snap(L, centres):
    """Plaquette centres the FFT construction will actually place cores on."""
    return [np.array([(np.rint(cx - 0.5) % L) + 0.5,
                      (np.rint(cy - 0.5) % L) + 0.5]) for cx, cy in centres]


# ── Dynamics: overdamped relaxational (model A) XY ──────────────────────────
#
# Two variants, both "XY model" in the sense that the order parameter is a
# planar (2-component) unit-ish vector and the topological defects are +-1
# vortices with a 2D Coulomb interaction:
#
#   "rigid"  fixed-length spins on the lattice,
#            dtheta/dt = J sum_nb sin(theta_nb - theta) + noise.
#            Simplest, but a hard-core vortex sitting on a single plaquette
#            feels a large Peierls (lattice) pinning barrier; at T = 0 an
#            isolated pair below ~1/r_pin simply does not move, which
#            destroys the force signal.  Needs finite temperature.
#
#   "soft"   soft-spin / relaxational complex Ginzburg-Landau,
#            dpsi/dt = D lap(psi) + a (1 - |psi|^2) psi + noise.
#            The core is spread over xi = sqrt(D/a) lattice sites, so lattice
#            pinning is exponentially small in xi and defects move smoothly
#            down to tiny forces.  Far-field |psi| -> 1, stiffness D, so the
#            pair force is 2*pi*D*q_i*q_j/r exactly as in the rigid model.

def make_advance_fn(dt=0.1, temp=0.0, J=1.0):
    """Rigid-spin XY update; returns ``advance(theta, key, n_steps)``."""
    return Dynamics(model="rigid", dt=dt, temp=temp, J=J).advance


class Dynamics:
    """Field dynamics + initial conditions for one of the two XY variants.

    The state is ``theta`` (real, rigid) or ``psi`` (complex, soft); use
    :meth:`phase` to get the angle field that the defect detector consumes.
    """

    def __init__(self, model="soft", dt=0.1, temp=0.0, J=1.0, D=1.0, a=0.1):
        if model not in ("rigid", "soft"):
            raise ValueError(f"unknown model {model!r}")
        if not _HAS_JAX:
            raise RuntimeError("JAX is required for the XY field update")
        self.model = model
        self.dt = float(dt)
        self.temp = float(temp)
        self.J = float(J)
        self.D = float(D)
        self.a = float(a)
        self.xi = float(np.sqrt(D / a)) if model == "soft" else 0.5
        self.stiffness = self.J if model == "rigid" else self.D
        self.advance = self._build()

    def _build(self):
        dt, temp = self.dt, self.temp
        noise_amp = float(np.sqrt(2.0 * temp * dt))

        if self.model == "rigid":
            J = self.J

            def body(_, carry):
                th, key = carry
                lap = (jnp.sin(jnp.roll(th, 1, 0) - th)
                       + jnp.sin(jnp.roll(th, -1, 0) - th)
                       + jnp.sin(jnp.roll(th, 1, 1) - th)
                       + jnp.sin(jnp.roll(th, -1, 1) - th))
                th = th + dt * J * lap
                if noise_amp > 0.0:
                    key, sub = jax.random.split(key)
                    th = th + noise_amp * jax.random.normal(sub, th.shape,
                                                            dtype=th.dtype)
                return (th, key)

            @jax.jit
            def advance(theta, key, n_steps):
                theta, key = jax.lax.fori_loop(0, n_steps, body, (theta, key))
                # Keep phases bounded so float32 stays accurate over long runs.
                return jnp.mod(theta + jnp.pi, TWO_PI) - jnp.pi, key

            return advance

        D, a = self.D, self.a

        def body(_, carry):
            psi, key = carry
            lap = (jnp.roll(psi, 1, 0) + jnp.roll(psi, -1, 0)
                   + jnp.roll(psi, 1, 1) + jnp.roll(psi, -1, 1) - 4.0 * psi)
            psi = psi + dt * (D * lap + a * (1.0 - jnp.abs(psi) ** 2) * psi)
            if noise_amp > 0.0:
                key, k1, k2 = jax.random.split(key, 3)
                psi = psi + noise_amp * (jax.random.normal(k1, psi.shape)
                                         + 1j * jax.random.normal(k2, psi.shape))
            return (psi, key)

        @jax.jit
        def advance(psi, key, n_steps):
            return jax.lax.fori_loop(0, n_steps, body, (psi, key))

        return advance

    # ── initial conditions ──────────────────────────────────────────────
    def init_random(self, L, seed):
        """Infinite-temperature quench: random phases, unit amplitude."""
        theta = random_theta(L, seed)
        if self.model == "rigid":
            return jnp.asarray(theta)
        return jnp.asarray(np.exp(1j * theta).astype(np.complex64))

    def init_from_defects(self, L, centres, charges):
        theta = theta_from_defects(L, centres, charges)
        if self.model == "rigid":
            return jnp.asarray(theta)
        # Amplitude relaxes to the correct core profile within ~1/a; the
        # callers all settle for longer than that before measuring. The
        # profile is centred on the snapped (plaquette) positions the phase
        # construction actually used.
        amp = np.ones((L, L), dtype=np.float32)
        x = np.arange(L, dtype=np.float32)
        X, Y = np.meshgrid(x, x, indexing="ij")
        for (cx, cy) in defect_snap(L, centres):
            dx = X - cx
            dy = Y - cy
            dx -= L * np.round(dx / L)
            dy -= L * np.round(dy / L)
            amp *= np.tanh(np.sqrt(dx ** 2 + dy ** 2) / self.xi)
        return jnp.asarray((amp * np.exp(1j * theta)).astype(np.complex64))

    def phase(self, state):
        """Angle field (numpy) for the defect detector."""
        arr = np.asarray(state)
        if self.model == "rigid":
            return arr
        return np.angle(arr).astype(np.float32)


# ── Defect detection ────────────────────────────────────────────────────────

def _wrap(a):
    return a - TWO_PI * np.round(a / TWO_PI)


def plaquette_charges(theta):
    """Winding number of every plaquette; shape (L, L), integer valued."""
    tx = np.roll(theta, -1, axis=0)     # (i+1, j)
    ty = np.roll(theta, -1, axis=1)     # (i,   j+1)
    txy = np.roll(tx, -1, axis=1)       # (i+1, j+1)
    w = (_wrap(tx - theta) + _wrap(txy - tx)
         + _wrap(ty - txy) + _wrap(theta - ty))
    return np.rint(w / TWO_PI).astype(np.int8)


def _cluster_plaquettes(pi, pj, q, L):
    """Group same-sign, 8-connected charged plaquettes (periodic).

    Near an annihilation (or in a strained region) one defect core can light
    up two adjacent plaquettes.  Treating those as two defects creates the
    coincident-duplicate-pair pathology that plagued earlier runs, so they
    are merged here.  Returns a list of index arrays into (pi, pj, q).
    """
    lookup = {}
    for idx, (a, b) in enumerate(zip(pi, pj)):
        lookup[(int(a), int(b))] = idx
    seen = np.zeros(len(pi), dtype=bool)
    clusters = []
    for start in range(len(pi)):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        members = []
        while stack:
            cur = stack.pop()
            members.append(cur)
            a, b = int(pi[cur]), int(pj[cur])
            for da in (-1, 0, 1):
                for db in (-1, 0, 1):
                    if da == 0 and db == 0:
                        continue
                    nb = lookup.get(((a + da) % L, (b + db) % L))
                    if nb is not None and not seen[nb] and q[nb] == q[cur]:
                        seen[nb] = True
                        stack.append(nb)
        clusters.append(np.asarray(members, dtype=int))
    return clusters


def _pbc_mean(vals, L):
    """Circular mean of coordinates on a periodic axis of length L."""
    ang = vals * (TWO_PI / L)
    m = np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang)))
    return (m * L / TWO_PI) % L


def _smooth_psi(theta, n_pass=2):
    """Coarse-grained order parameter psi = <exp(i theta)>, [1 2 1]/4 passes."""
    psi = np.exp(1j * theta.astype(np.float64))
    for _ in range(n_pass):
        for ax in (0, 1):
            psi = 0.25 * (np.roll(psi, 1, ax) + 2.0 * psi + np.roll(psi, -1, ax))
    return psi


# Fixed 4x4 site window (offsets -1, 0, 1, 2 relative to plaquette corner),
# centred on the plaquette centre, with a linear design matrix [1, dx, dy].
_WIN = np.array([-1.0, 0.0, 1.0, 2.0])
_WDX, _WDY = np.meshgrid(_WIN - 0.5, _WIN - 0.5, indexing="ij")
_DESIGN = np.stack([np.ones(16), _WDX.ravel(), _WDY.ravel()], axis=1)   # (16, 3)
_DESIGN_PINV = np.linalg.pinv(_DESIGN)                                  # (3, 16)


def _subpixel_refine(psi, anchor_i, anchor_j, L, max_shift=1.5):
    """Locate cores as the zero of the coarse-grained psi field.

    Plaquette winding gives the position only to +-0.5 lattice units, and that
    quantisation noise (std ~0.29 per axis, per frame) is injected straight
    into the displacement targets.  Near a core the smoothed psi is
    approximately linear and vanishes at the core, so a least-squares linear
    fit of Re/Im over a 4x4 site window and a 2x2 solve for the common zero
    give a sub-lattice estimate.  Vectorised over all defects (the design
    matrix is shared, so only the 2x2 solve is per-defect).

    Returns (shift, ok) with shift shape (M, 2).
    """
    M = len(anchor_i)
    if M == 0:
        return np.zeros((0, 2)), np.zeros(0, dtype=bool)
    ii = (anchor_i[:, None, None] + _WIN.astype(int)[None, :, None]) % L   # (M,4,1)
    jj = (anchor_j[:, None, None] + _WIN.astype(int)[None, None, :]) % L   # (M,1,4)
    win = psi[ii, jj]                                    # (M, 4, 4)
    flat = win.reshape(M, 16)
    coef_re = flat.real @ _DESIGN_PINV.T                 # (M, 3): a, b, c
    coef_im = flat.imag @ _DESIGN_PINV.T                 # (M, 3): d, e, f
    a, b, c = coef_re[:, 0], coef_re[:, 1], coef_re[:, 2]
    d, e, f = coef_im[:, 0], coef_im[:, 1], coef_im[:, 2]
    det = b * f - c * e
    scale = np.maximum(np.abs(b) + np.abs(c) + np.abs(e) + np.abs(f), 1e-12)
    ok = np.abs(det) > 1e-3 * scale ** 2
    det_safe = np.where(ok, det, 1.0)
    dx = (-a * f + c * d) / det_safe
    dy = (-b * d + a * e) / det_safe
    ok &= (np.abs(dx) < max_shift) & (np.abs(dy) < max_shift)
    shift = np.stack([np.where(ok, dx, 0.0), np.where(ok, dy, 0.0)], axis=1)
    return shift, ok


def detect_defects(theta, subpixel=True, keep_unit_charge=True):
    """Detect vortices in a phase field.

    Returns ``(positions (M, 2) float32, charges (M,) int8)`` in lattice
    units, with the box being ``L = theta.shape[0]``.
    """
    L = theta.shape[0]
    q_map = plaquette_charges(theta)
    pi, pj = np.nonzero(q_map)
    if len(pi) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.int8)
    qv = q_map[pi, pj]

    clusters = _cluster_plaquettes(pi, pj, qv, L)
    cen = np.zeros((len(clusters), 2))
    chg = np.zeros(len(clusters), dtype=np.int8)
    anchor_i = np.zeros(len(clusters), dtype=int)
    anchor_j = np.zeros(len(clusters), dtype=int)
    for k, members in enumerate(clusters):
        cen[k, 0] = _pbc_mean(pi[members].astype(float), L) + 0.5
        cen[k, 1] = _pbc_mean(pj[members].astype(float), L) + 0.5
        # Total winding of the cluster (a merged core carries the sum).
        chg[k] = int(np.sum(qv[members]))
        anchor_i[k] = int(np.floor(cen[k, 0] - 0.5 + 0.5)) % L
        anchor_j[k] = int(np.floor(cen[k, 1] - 0.5 + 0.5)) % L

    pos = cen % L
    if subpixel:
        psi = _smooth_psi(theta)
        shift, ok = _subpixel_refine(psi, anchor_i, anchor_j, L)
        anchor_centre = np.stack([anchor_i + 0.5, anchor_j + 0.5], axis=1)
        refined = (anchor_centre + shift) % L
        pos = np.where(ok[:, None], refined, pos)

    if keep_unit_charge:
        keep = np.abs(chg) == 1
        pos, chg = pos[keep], chg[keep]
    return pos.astype(np.float32), chg.astype(np.int8)


# ── Tracking ────────────────────────────────────────────────────────────────

def _pbc_delta(a, b, L):
    d = a - b
    return d - L * np.round(d / L)


def track_defects(frames, L, max_disp=3.0, n_slots_per_charge=400):
    """Link per-frame detections into fixed-slot trajectories.

    ``frames`` is a list of ``(positions, charges)`` from :func:`detect_defects`.

    Slots are split by charge — the first ``n_slots_per_charge`` slots hold
    +1 defects, the rest hold -1 — so the species vector is constant across
    frames and seeds, matching the array layout the trainer expects.

    Matching is per-charge optimal assignment (Hungarian if SciPy is
    available, greedy nearest-neighbour otherwise) with a ``max_disp`` gate.
    Dead slots keep their last known position (forward-fill, as in the main
    pipeline) and are masked out by ``validity``.

    Returns dict with positions (T, N, 2), types (N,), validity (T, N),
    charges (N,) and n_dropped (detections that found no free slot).
    """
    try:
        from scipy.optimize import linear_sum_assignment
        have_scipy = True
    except Exception:  # pragma: no cover
        have_scipy = False

    T = len(frames)
    N = 2 * n_slots_per_charge
    positions = np.zeros((T, N, 2), dtype=np.float32)
    validity = np.zeros((T, N), dtype=np.float32)
    types = np.concatenate([np.zeros(n_slots_per_charge, dtype=np.int32),
                            np.ones(n_slots_per_charge, dtype=np.int32)])
    charges = np.where(types == 0, 1, -1).astype(np.int8)
    slot_range = {1: (0, n_slots_per_charge),
                  -1: (n_slots_per_charge, N)}
    n_dropped = 0
    # Slots active in the previous frame, per charge.
    prev_slots = {1: np.zeros(0, dtype=int), -1: np.zeros(0, dtype=int)}

    for t in range(T):
        pos_t, chg_t = frames[t]
        if t > 0:
            positions[t] = positions[t - 1]
        cur_slots = {1: [], -1: []}
        for q in (1, -1):
            sel = np.where(chg_t == q)[0]
            det = pos_t[sel]
            prev = prev_slots[q]
            assigned_det = np.zeros(len(det), dtype=bool)
            if len(prev) and len(det):
                pp = positions[t - 1][prev]
                dx = _pbc_delta(det[None, :, 0], pp[:, None, 0], L)
                dy = _pbc_delta(det[None, :, 1], pp[:, None, 1], L)
                cost = np.sqrt(dx ** 2 + dy ** 2)            # (n_prev, n_det)
                big = max_disp * 10.0
                gated = np.where(cost <= max_disp, cost, big)
                if have_scipy:
                    ri, ci = linear_sum_assignment(gated)
                    pairs = [(int(r), int(c)) for r, c in zip(ri, ci)
                             if cost[r, c] <= max_disp]
                else:  # greedy fallback
                    pairs = []
                    work = gated.copy()
                    while True:
                        r, c = np.unravel_index(np.argmin(work), work.shape)
                        if work[r, c] >= big:
                            break
                        pairs.append((int(r), int(c)))
                        work[r, :] = big
                        work[:, c] = big
                for r, c in pairs:
                    slot = int(prev[r])
                    positions[t, slot] = det[c]
                    validity[t, slot] = 1.0
                    cur_slots[q].append(slot)
                    assigned_det[c] = True
            # New tracks (births) go into free slots of the right charge.
            lo, hi = slot_range[q]
            busy = set(cur_slots[q])
            free = [s for s in range(lo, hi)
                    if s not in busy and validity[t, s] == 0.0]
            free_iter = iter(free)
            for c in np.where(~assigned_det)[0]:
                slot = next(free_iter, None)
                if slot is None:
                    n_dropped += 1
                    continue
                positions[t, slot] = det[c]
                validity[t, slot] = 1.0
                cur_slots[q].append(slot)
        prev_slots = {q: np.asarray(sorted(cur_slots[q]), dtype=int)
                      for q in (1, -1)}

    return dict(positions=positions, types=types, validity=validity,
                charges=charges, n_dropped=n_dropped)


# ── Displacement targets ────────────────────────────────────────────────────

def displacement_targets(positions, validity, charges, L, pair_radius=4.0):
    """Per-(frame, slot) displacement targets and {0,1} loss weights.

    Mirrors ``calculate_forces`` in the main pipeline, reduced to two
    species: a defect alive at t but gone at t+1 has a forward-filled
    position, so its naive displacement is ~0 and would teach "F = 0 at
    short range" exactly where the interaction is strongest.  Here a dying
    opposite-charge pair within ``pair_radius`` is given the midpoint target
    (+-dr/2); anything else that dies without a partner is dropped from the
    loss (weight 0).
    """
    T, N, _ = positions.shape
    disp = np.zeros_like(positions)
    weights = np.zeros((T, N), dtype=np.float32)
    val_b = validity.astype(bool)
    n_annih = n_drop = 0

    for t in range(T - 1):
        d = _pbc_delta(positions[t + 1], positions[t], L)
        disp[t] = d
        weights[t] = (val_b[t] & val_b[t + 1]).astype(np.float32)

        dying = np.where(val_b[t] & ~val_b[t + 1])[0]
        if len(dying) == 0:
            continue
        unpaired = set(int(x) for x in dying)
        if len(dying) >= 2:
            p = positions[t][dying]
            dx = _pbc_delta(p[:, None, 0], p[None, :, 0], L)
            dy = _pbc_delta(p[:, None, 1], p[None, :, 1], L)
            dmat = np.sqrt(dx ** 2 + dy ** 2)
            opp = charges[dying][:, None] * charges[dying][None, :] < 0
            dmat = np.where(opp, dmat, np.inf)
            np.fill_diagonal(dmat, np.inf)
            while np.isfinite(dmat).any():
                i_, j_ = np.unravel_index(np.argmin(dmat), dmat.shape)
                if dmat[i_, j_] > pair_radius:
                    break
                gi, gj = int(dying[i_]), int(dying[j_])
                step = _pbc_delta(positions[t][gj], positions[t][gi], L)
                disp[t, gi] = 0.5 * step
                disp[t, gj] = -0.5 * step
                weights[t, gi] = 1.0
                weights[t, gj] = 1.0
                unpaired.discard(gi)
                unpaired.discard(gj)
                n_annih += 2
                for k in (i_, j_):
                    dmat[k, :] = np.inf
                    dmat[:, k] = np.inf
        n_drop += len(unpaired)

    disp[-1] = 0.0
    weights[-1] = 0.0
    disp *= (weights > 0)[:, :, None]
    return disp, weights, dict(n_annihilation=n_annih, n_dropped=n_drop)


# ── Analytic reference ──────────────────────────────────────────────────────

def coulomb_force(r, q_i, q_j, J=1.0):
    """XY vortex pair force, F > 0 = repulsion:  F = 2*pi*J*q_i*q_j / r."""
    return TWO_PI * J * q_i * q_j / np.asarray(r, dtype=float)
