import sys, os
import time
import functools
import math
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"

def check_gpu_healthy():
    import subprocess
    try:
        # Check if nvidia-smi can run successfully and within 5 seconds
        res = subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5)
        if res.returncode == 0:
            return True
        else:
            print(f"GPU Health Check: nvidia-smi returned exit code {res.returncode}")
            return False
    except subprocess.TimeoutExpired:
        print("GPU Health Check: nvidia-smi hung (timeout expired). The GPU may have failed.")
        return False
    except FileNotFoundError:
        print("GPU Health Check: nvidia-smi command not found. Assuming no local GPU.")
        return False
    except Exception as e:
        print(f"GPU Health Check: unexpected error: {e}")
        return False

# Determine platform and fallback to CPU if GPU is not healthy
if os.environ.get("JAX_PLATFORMS") != "cpu":
    if not check_gpu_healthy():
        print("GPU appears to be unavailable or in a failed state. Forcing JAX to run on CPU.")
        os.environ["JAX_PLATFORMS"] = "cpu"

script_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, repo_root)

import numpy as np
import matplotlib.pyplot as plt
import jax
import jax.numpy as jnp

# Monkey-patch ShapedArray.update to ignore 'named_shape' keyword argument from older JAX versions
try:
    import jax.core
    orig_update = jax.core.ShapedArray.update
    def patched_update(self, shape=None, dtype=None, weak_type=None, **kwargs):
        kwargs.pop('named_shape', None)
        return orig_update(self, shape, dtype, weak_type, **kwargs)
    jax.core.ShapedArray.update = patched_update
except Exception as e:
    print(f"Warning: Failed to monkey-patch ShapedArray: {e}")

# Robust JAX initialization
try:
    requested_platform = os.environ.get("JAX_PLATFORMS")
    if requested_platform:
        print(f"Respecting environment JAX_PLATFORMS={requested_platform}")
        jax.config.update("jax_platforms", requested_platform)
        if requested_platform == "cpu":
            raise ValueError("CPU platform requested")
    else:
        jax.config.update("jax_platforms", "cuda,cpu")
    devices = jax.devices("gpu")
    print(f"JAX found GPU: {devices}")
except Exception as e:
    if os.environ.get("JAX_PLATFORMS") != "cpu":
        print(f"Initial GPU check failed: {e}. Retrying in 2s...")
        time.sleep(2)
        try:
            devices = jax.devices("gpu")
            print(f"JAX found GPU on retry: {devices}")
        except Exception as e2:
            print(f"Warning: GPU not found/usable on retry ({e2}), falling back to CPU.")
            jax.config.update("jax_platforms", "cpu")
    else:
        print("Falling back to CPU immediately as requested.")
        jax.config.update("jax_platforms", "cpu")
import haiku as hk
import optax
import pandas as pd
from tqdm import tqdm
from scipy.interpolate import interp1d, RegularGridInterpolator

from src.mace2d import MACE2D
from src.model_io import mace2d_from_hp

# ──────────────────────────────────────────────────────────────────────────────
# Data loading — combine 3 species files into one dataset
# ──────────────────────────────────────────────────────────────────────────────

SPECIES_NAMES = {0: "+1 outward", 1: "+1 inward", 2: "-1 saddle"}
PAIR_NAMES = {
    (0,0): "out–out", (0,1): "out–in", (0,2): "out–sad",
    (1,1): "in–in",   (1,2): "in–sad", (2,2): "sad–sad",
}

def load_3species_data(prefix="", box_size=64.0):
    """Load 3 separate species .npy files and merge into one dataset."""
    out_path = os.path.join(prefix, "defect_trajectories_out_aster.npy")
    in_path  = os.path.join(prefix, "defect_trajectories_in_aster.npy")
    sad_path = os.path.join(prefix, "defect_trajectories_saddle.npy")
    
    if not os.path.exists(out_path):
        # Fallback to current directory if not found in prefix
        out_path = "defect_trajectories_out_aster.npy"
        in_path  = "defect_trajectories_in_aster.npy"
        sad_path = "defect_trajectories_saddle.npy"

    print(f"Loading data from: {out_path}, {in_path}, {sad_path}")
    out = np.load(out_path)  # (+1 outward)
    inp = np.load(in_path)   # (+1 inward)
    sad = np.load(sad_path)  # (-1 saddle)

    # Use overlapping frames
    n_frames = min(out.shape[0], inp.shape[0], sad.shape[0])
    n_out, n_in, n_sad = out.shape[1], inp.shape[1], sad.shape[1]
    n_particles = n_out + n_in + n_sad

    print(f"Frames: {n_frames}, Particles: {n_out}(out) + {n_in}(in) + {n_sad}(sad) = {n_particles}")

    # Build combined arrays
    positions = np.full((n_frames, n_particles, 2), np.nan)
    positions[:, :n_out, :] = out[:n_frames, :, :2]
    positions[:, n_out:n_out+n_in, :] = inp[:n_frames, :, :2]
    positions[:, n_out+n_in:, :] = sad[:n_frames, :, :2]

    concentrations = np.zeros((n_frames, n_particles))
    if out.shape[-1] >= 4:
        concentrations[:, :n_out] = out[:n_frames, :, 3]
    if inp.shape[-1] >= 4:
        concentrations[:, n_out:n_out+n_in] = inp[:n_frames, :, 3]
    if sad.shape[-1] >= 4:
        concentrations[:, n_out+n_in:] = sad[:n_frames, :, 3]

    # Species labels (static per particle slot)
    types = np.zeros(n_particles, dtype=int)
    types[:n_out] = 0          # out_aster
    types[n_out:n_out+n_in] = 1  # in_aster
    types[n_out+n_in:] = 2       # saddle

    # Validity mask from NaN pattern
    validity = (~np.isnan(positions[:, :, 0])).astype(np.float32)

    # Forward-fill and backward-fill NaN positions and concentrations for static-shape JAX arrays
    for p in range(n_particles):
        # Clean positions
        pos_p = positions[:, p, :]
        mask = np.isnan(pos_p[:, 0])
        if mask.any():
            idx = np.where(~mask, np.arange(n_frames), 0)
            np.maximum.accumulate(idx, out=idx)
            pos_filled = pos_p[idx]
            mask_remaining = np.isnan(pos_filled[:, 0])
            if mask_remaining.any():
                non_nan_indices = np.where(~mask_remaining)[0]
                if len(non_nan_indices) > 0:
                    pos_filled[:non_nan_indices[0]] = pos_filled[non_nan_indices[0]]
                else:
                    pos_filled[:] = 0.0
            positions[:, p, :] = pos_filled

        # Clean concentrations
        conc_p = concentrations[:, p]
        mask_c = np.isnan(conc_p)
        if mask_c.any():
            idx_c = np.where(~mask_c, np.arange(n_frames), 0)
            np.maximum.accumulate(idx_c, out=idx_c)
            conc_filled = conc_p[idx_c]
            mask_remaining_c = np.isnan(conc_filled)
            if mask_remaining_c.any():
                non_nan_indices_c = np.where(~mask_remaining_c)[0]
                if len(non_nan_indices_c) > 0:
                    conc_filled[:non_nan_indices_c[0]] = conc_filled[non_nan_indices_c[0]]
                else:
                    conc_filled[:] = 1.0
            concentrations[:, p] = conc_filled

    # Print stats
    for s in range(3):
        smask = types == s
        valid_s = validity[:, smask].sum(axis=1)
        print(f"  Species {s} ({SPECIES_NAMES[s]}): {smask.sum()} slots, "
              f"valid/frame: {valid_s.mean():.1f} (range {valid_s.min():.0f}–{valid_s.max():.0f})")

    return positions, types, validity, concentrations, n_frames, n_particles


def load_multi_zeta_data(data_dir_specs, box_size=64.0, smoothing_window=5,
                         smoothing_symmetric=False, return_death_info=False,
                         return_frame_index=False):
    """Load several 'path=zeta[=start_index]' datasets and concatenate along
    the frame axis.

    The optional third field drops the first ``start_index`` stored frames of
    that dataset before smoothing/force computation, so training sees only
    the slow-decay regime (see scripts/compute_training_start_frames.py).

    Enables joint training across activity values, making zeta a genuinely
    varying model input instead of a constant (inert) feature: the trained
    model then represents F(r, c; zeta) with interpolation between the
    simulated zeta values.

    Smoothing and force (displacement) targets are computed *per dataset*
    before concatenation so no spurious displacement spans a dataset
    boundary. Species blocks are padded to the maximum count across datasets
    (padded slots have validity 0 and are excluded from both the loss and,
    via node_mask, the interaction graph).

    Returns positions, forces, types, validity, concentrations,
    force_weights, zetas (per-frame), n_frames, n_particles, ds_index
    (per-frame index into ``data_dir_specs``, so callers can hold whole
    datasets out of training), then death_r if return_death_info, then
    frame_index (each frame's index in its ORIGINAL stored trajectory,
    start_index included, so callers can recover its time) if
    return_frame_index.
    """
    loaded = []
    for spec in data_dir_specs:
        parts = spec.split("=")
        e_str = None
        if len(parts) == 2:
            path, z_str, s_str = parts[0], parts[1], "0"
        elif len(parts) == 3:
            path, z_str, s_str = parts
        elif len(parts) == 4:
            # T3 (2026-10-23): an end index (exclusive, stored frames) selects a
            # time window, e.g. to compare datasets at matched defect density
            path, z_str, s_str, e_str = parts
        else:
            raise ValueError(
                f"--data_dirs entry '{spec}' must have the form "
                "path=zeta, path=zeta=start_index or path=zeta=start_index=end_index")
        zeta_val = float(z_str)
        start_idx = int(s_str)
        pos, ty, val, conc, nf, _ = load_3species_data(path, box_size=box_size)
        if e_str is not None and int(e_str) < nf:
            nf = int(e_str)
            pos, val, conc = pos[:nf], val[:nf], conc[:nf]
        if start_idx > 0:
            if start_idx >= nf - 1:
                raise ValueError(
                    f"start_index {start_idx} leaves <2 frames of {nf} "
                    f"for dataset {path}")
            pos = pos[start_idx:]
            val = val[start_idx:]
            conc = conc[start_idx:]
            nf = pos.shape[0]
        pos = smooth_trajectories(pos, val, window=smoothing_window,
                                  box_size=box_size,
                                  symmetric=smoothing_symmetric)
        frc, fwt, dr_ = calculate_forces(pos, val, nf, box_size, types=ty,
                                         return_death_info=True)
        loaded.append((pos, frc, ty, val, conc, fwt, nf, zeta_val, dr_,
                       start_idx))
        print(f"  Dataset {path}: zeta={zeta_val}, frames={nf}"
              + (f" (dropped first {start_idx} stored frames)"
                 if start_idx else ""))

    # Common per-species slot counts (types are block-ordered: out, in, sad)
    max_counts = [max(int((d[2] == s).sum()) for d in loaded) for s in range(3)]
    n_particles = sum(max_counts)
    types = np.concatenate(
        [np.full(c, s, dtype=int) for s, c in enumerate(max_counts)])

    all_pos, all_frc, all_val, all_conc, all_fwt, all_zeta = [], [], [], [], [], []
    all_ds, all_dr, all_fi = [], [], []
    for pos, frc, ty, val, conc, fwt, nf, zeta_val, dr_, start_idx in loaded:
        P = np.zeros((nf, n_particles, 2), dtype=pos.dtype)
        F = np.zeros((nf, n_particles, 2), dtype=frc.dtype)
        V = np.zeros((nf, n_particles), dtype=np.float32)
        C = np.zeros((nf, n_particles), dtype=np.float32)
        W = np.zeros((nf, n_particles), dtype=np.float32)
        D = np.full((nf, n_particles), np.nan, dtype=np.float32)
        dst = 0
        src = 0
        for s, cmax in enumerate(max_counts):
            n_s = int((ty == s).sum())
            P[:, dst:dst + n_s] = pos[:, src:src + n_s]
            F[:, dst:dst + n_s] = frc[:, src:src + n_s]
            V[:, dst:dst + n_s] = val[:, src:src + n_s]
            C[:, dst:dst + n_s] = conc[:, src:src + n_s]
            W[:, dst:dst + n_s] = fwt[:, src:src + n_s]
            D[:, dst:dst + n_s] = dr_[:, src:src + n_s]
            dst += cmax
            src += n_s
        all_pos.append(P); all_frc.append(F); all_val.append(V); all_conc.append(C)
        all_fwt.append(W)
        all_dr.append(D)
        all_zeta.append(np.full(nf, zeta_val, dtype=np.float32))
        all_ds.append(np.full(nf, len(all_ds), dtype=np.int32))
        all_fi.append(np.arange(start_idx, start_idx + nf, dtype=np.int32))

    positions = np.concatenate(all_pos, axis=0)
    forces = np.concatenate(all_frc, axis=0)
    validity = np.concatenate(all_val, axis=0)
    concentrations = np.concatenate(all_conc, axis=0)
    force_weights = np.concatenate(all_fwt, axis=0)
    zetas = np.concatenate(all_zeta, axis=0)
    ds_index = np.concatenate(all_ds, axis=0)
    n_frames = positions.shape[0]
    print(f"Multi-zeta dataset: {n_frames} frames, {n_particles} particle slots, "
          f"zetas {sorted(set(zetas.tolist()))}")
    out = (positions, forces, types, validity, concentrations, force_weights,
           zetas, n_frames, n_particles, ds_index)
    if return_death_info:
        out = out + (np.concatenate(all_dr, axis=0),)
    if return_frame_index:
        out = out + (np.concatenate(all_fi, axis=0),)
    return out


# ──────────────────────────────────────────────────────────────────────────────
# Force calculation
# ──────────────────────────────────────────────────────────────────────────────

def smooth_trajectories(positions, validity, window=3, box_size=None,
                        symmetric=False):
    """Apply a rolling average to positions to reduce noise before force calculation.

    Periodic-boundary aware: when ``box_size`` is given, trajectories are first
    *unwrapped* (via minimum-image per-step displacements), smoothed in the
    unwrapped frame, then re-wrapped.  Smoothing raw wrapped positions is
    invalid — a particle crossing the box edge (e.g. 63.9 -> 0.1) would be
    averaged across the wrap and land spuriously near the box centre, producing
    enormous fake frame-to-frame displacements (the source of the ~12.8 outlier
    "forces" that previously swamped the normalized MSE loss).

    Vectorized implementation using scipy.ndimage for ~10-50x speedup over
    the per-particle Python loop.

    ``validity`` gates which frames enter each rolling average (2026-08-03,
    v11).  Positions of a dead defect are forward-filled to a frozen value by
    load_3species_data, so an unmasked window straddling a death (or a birth,
    where the fill runs backwards) averages real positions together with that
    constant and biases the displacement toward zero.  Over the 41 joint_v9
    datasets that touches only 0.3% of weight-1 samples, but they are exactly
    the birth/death steps -- including every annihilation event whose
    reconstructed target calculate_forces() depends on, i.e. the entire
    short-range approaching-pair signal.  Masking averages each frame over the
    valid frames in its window only.  Slots are effectively never reused across
    a validity gap (1 of 11579 in the joint_v9 data), so no run-splitting is
    needed on top of the mask.
    """
    from scipy.ndimage import uniform_filter1d
    m = None
    if validity is not None:
        m = np.asarray(validity, dtype=np.float64)[:, :, None]

    def roll_symmetric(x):
        """Centred rolling mean whose half-width shrinks SYMMETRICALLY near a
        validity gap or the array ends (v15, 2026-09-23).

        The masked mean in roll() is one-sided next to a death: with window 5
        the frame just before a death averages t-2..t (centred at t-1) and the
        frame before that t-3..t (centred at t-1.5), so the last two
        displacement targets before every annihilation — the closing-pair
        signal the short-range baseline is fitted to — come out at about half
        the true speed. Here each frame uses the largest h <= window//2 such
        that all of [t-h, t+h] is valid, so the window stays centred on t.
        """
        half = window // 2
        T = x.shape[0]
        if m is None:
            ok = np.ones(x.shape[:2], dtype=bool)
        else:
            ok = m[:, :, 0] > 0.5
        # h_max[t, i] = largest symmetric half-width fully inside a valid run
        h_max = np.zeros(x.shape[:2], dtype=np.int64)
        alive = ok.copy()
        for k in range(1, half + 1):
            prev = np.zeros_like(ok)
            nxt = np.zeros_like(ok)
            prev[k:] = ok[:-k]
            nxt[:-k] = ok[k:]
            alive = alive & prev & nxt
            h_max = np.where(alive, k, h_max)
        out = x.copy()
        csum = np.concatenate([np.zeros_like(x[:1]), np.cumsum(x, axis=0)], axis=0)
        t_idx = np.arange(T)[:, None]
        for h in range(1, half + 1):
            lo = np.clip(t_idx - h, 0, T)
            hi = np.clip(t_idx + h + 1, 0, T)
            mean_h = (csum[hi[:, 0]] - csum[lo[:, 0]]) / (2 * h + 1)
            sel = (h_max == h)[:, :, None]
            out = np.where(sel, mean_h, out)
        return out

    def roll(x):
        """Rolling mean over the time axis, restricted to valid frames."""
        if symmetric:
            return roll_symmetric(x)
        if m is None:
            return uniform_filter1d(x, size=window, axis=0, mode='nearest')
        num = uniform_filter1d(x * m, size=window, axis=0, mode='nearest')
        den = uniform_filter1d(m, size=window, axis=0, mode='nearest')
        # den == 0 only where the whole window is invalid; keep the input there
        # (those samples carry weight 0 in the loss anyway).
        return np.where(den > 1e-12, num / np.maximum(den, 1e-12), x)

    if box_size is not None:
        # Unwrap along the time axis using minimum-image per-step displacements
        disp = np.diff(positions, axis=0)
        disp = disp - np.round(disp / box_size) * box_size
        unwrapped = positions.copy()
        unwrapped[1:] = positions[0][None] + np.cumsum(disp, axis=0)
        smoothed = roll(unwrapped)
        # Re-wrap into [0, box_size)
        return np.mod(smoothed, box_size)
    # Apply uniform filter along the time axis (axis=0) for all particles at once
    return roll(positions)


def calculate_forces(positions, validity, n_frames, box_size, types=None,
                     pair_radius=6.0, return_death_info=False):
    """Displacement targets with annihilation/merge-aware final steps.

    Returns ``(forces, force_weights)`` — weights are per-(frame, particle)
    loss weights in {0, 1}.

    Why this exists: a defect alive at t but gone at t+1 has a
    forward-filled position at t+1, so the naive displacement of its final
    step is ~0 while validity[t]=1 keeps the sample in the loss. Every
    annihilation/merge event therefore used to teach "F≈0 at short range" —
    and since approaching pairs leave the data by annihilating, the
    surviving short-range samples are biased toward separating pairs. Both
    effects together produced the spurious short-range repulsion in the
    learned in-sad / out-sad forces.

    Repair, per dying step (alive at t, dead at t+1), when ``types`` given:
      1. Mutual annihilation — dying opposite-charge partner within
         ``pair_radius``: both move to the pair midpoint (disp = ±Δr/2).
      2. Merge — nearest surviving same-species +1 defect within
         ``pair_radius``: the dying defect moves onto the survivor.
      3. Otherwise (detection dropout): weight 0, sample excluded.

    With ``types=None`` the legacy behaviour is kept (weight = validity[t],
    zero displacement at dying steps).

    ``return_death_info`` (v15) appends a third array ``death_r`` (frame,
    particle): NaN for ordinary samples, and for every reconstructed
    death-step target the separation it was built from (annihilation: the
    pair distance; merge: distance to the survivor). Callers use it to keep
    those one-frame collision jumps out of the outlier clip, or to drop them.
    """
    forces = np.zeros_like(positions)
    weights = np.zeros(validity.shape, dtype=np.float32)
    death_r = np.full(validity.shape, np.nan, dtype=np.float32)
    box = np.array([box_size, box_size])
    val_b = validity.astype(bool)
    charges = None
    if types is not None:
        types = np.asarray(types)
        charges = np.where(types == 2, -1, 1)

    n_annih = n_merge = n_drop = 0
    for t in range(n_frames - 1):
        disp = positions[t + 1] - positions[t]
        disp = disp - np.round(disp / box) * box
        forces[t] = disp

        if charges is None:
            weights[t] = validity[t]
            continue

        weights[t] = (val_b[t] & val_b[t + 1]).astype(np.float32)
        dying = np.where(val_b[t] & ~val_b[t + 1])[0]
        if len(dying) == 0:
            continue

        unpaired = set(dying.tolist())
        # 1) mutual annihilation: greedy closest-first pairing of dying
        #    opposite-charge defects
        if len(dying) >= 2:
            dr = positions[t][dying][:, None, :] - positions[t][dying][None, :, :]
            dr = dr - np.round(dr / box) * box
            dmat = np.linalg.norm(dr, axis=-1)
            opp = charges[dying][:, None] * charges[dying][None, :] < 0
            dmat = np.where(opp, dmat, np.inf)
            np.fill_diagonal(dmat, np.inf)
            while np.isfinite(dmat).any():
                i_, j_ = np.unravel_index(np.argmin(dmat), dmat.shape)
                if dmat[i_, j_] > pair_radius:
                    break
                gi, gj = dying[i_], dying[j_]
                step = positions[t][gj] - positions[t][gi]
                step = step - np.round(step / box) * box
                forces[t, gi] = 0.5 * step
                forces[t, gj] = -0.5 * step
                weights[t, gi] = 1.0
                weights[t, gj] = 1.0
                death_r[t, gi] = death_r[t, gj] = dmat[i_, j_]
                unpaired.discard(int(gi))
                unpaired.discard(int(gj))
                n_annih += 2
                dmat[i_, :] = np.inf
                dmat[:, i_] = np.inf
                dmat[j_, :] = np.inf
                dmat[:, j_] = np.inf
        # 2) merge into the nearest surviving same-species +1 defect
        for gi in sorted(unpaired):
            if charges[gi] < 0:
                n_drop += 1
                continue  # saddles do not merge
            cand = np.where(val_b[t] & val_b[t + 1] & (types == types[gi]))[0]
            if len(cand) == 0:
                n_drop += 1
                continue
            dr = positions[t, cand] - positions[t, gi]
            dr = dr - np.round(dr / box) * box
            dd = np.linalg.norm(dr, axis=1)
            j_ = int(np.argmin(dd))
            if dd[j_] <= pair_radius:
                step = positions[t + 1, cand[j_]] - positions[t, gi]
                step = step - np.round(step / box) * box
                forces[t, gi] = step
                weights[t, gi] = 1.0
                death_r[t, gi] = dd[j_]
                n_merge += 1
            else:
                n_drop += 1

    # Last frame has no forward displacement: exclude from the loss.
    forces[-1] = 0.0
    weights[-1] = 0.0
    forces *= (weights > 0)[:, :, None]
    if charges is not None:
        print(f"  Death-step targets: {n_annih} annihilation, {n_merge} merge, "
              f"{n_drop} dropped (no partner within r={pair_radius})")
    death_r[-1] = np.nan
    if return_death_info:
        return forces, weights, death_r
    return forces, weights

def compute_density(positions, types, validity, box_size, merge_dist=2.5):
    """Compute concentration by tracking merged +1 inward defects.
    
    Vectorized inner loop: nearest-neighbor search uses array operations
    instead of per-particle Python loop.
    """
    n_frames, n_particles, _ = positions.shape
    density = np.zeros((n_frames, n_particles), dtype=np.float32)
    density[0] = validity[0]
    box = np.array([box_size, box_size])
    for t in range(1, n_frames):
        density[t] = density[t-1] * validity[t]
        born = validity[t].astype(bool) & ~validity[t-1].astype(bool)
        density[t, born] = 1.0
        died = validity[t-1].astype(bool) & ~validity[t].astype(bool)
        died_idx = np.where(died)[0]
        alive_idx = np.where(validity[t])[0]
        # Filter to species-1 only
        died_sp1 = died_idx[types[died_idx] == 1]
        if len(died_sp1) == 0:
            continue
        alive_sp1 = alive_idx[types[alive_idx] == 1]
        if len(alive_sp1) == 0:
            continue
        # Vectorized distance computation for all died-sp1 vs alive-sp1 pairs
        for d_idx in died_sp1:
            dr = positions[t, alive_sp1] - positions[t-1, d_idx]
            dr = dr - np.round(dr / box) * box
            dists = np.linalg.norm(dr, axis=1)
            min_idx = np.argmin(dists)
            if dists[min_idx] < merge_dist:
                density[t, alive_sp1[min_idx]] += density[t-1, d_idx]
    
    # Restrict concentration dependence only to +1 inward defects
    density = np.where(types[None, :] == 1, density, 1.0)
    return density



# ──────────────────────────────────────────────────────────────────────────────
# Differentiable forward simulation for count loss
# ──────────────────────────────────────────────────────────────────────────────

def make_differentiable_simulate(force_t, types_jnp, box_size, n_species=3,
                                  annihilation_dist=2.5, tau=0.5,
                                  dd_rhos=None, dd_rs=None, dd_F=None,
                                  f_mean=None, f_std=None):
    """Create a JAX-differentiable overdamped dynamics simulator.

    Uses soft sigmoid-gated annihilation so gradients flow through
    the count trajectory back to model parameters.

    Parameters
    ----------
    force_t : hk.TransformedWithState
        The Haiku-transformed force model, with apply signature
        (pos, types, dens, zeta, node_mask).
    types_jnp : jnp.ndarray
        (N,) integer species labels.
    box_size : float
        Periodic box size.
    n_species : int
        Number of species (default 3).
    annihilation_dist : float
        Distance threshold for annihilation.
    tau : float
        Temperature for the soft-sigmoid annihilation gate.
        Smaller = sharper (closer to hard threshold).
    dd_rhos, dd_rs, dd_F : jnp.ndarray, optional
        Data for density-dependent +1 inward pair forces (physical units,
        interpolated on the *physical* concentration).
    f_mean, f_std : jnp.ndarray, optional
        Target-normalization statistics. The model outputs z-scored forces;
        they must be un-normalized (F * f_std + f_mean) before being used as
        physical displacements, otherwise the rollout runs at ~1/f_std the
        physical velocity and the count loss matches an artifact.
    """
    box = jnp.array([box_size, box_size])
    charges = jnp.where(types_jnp == 2, -1.0, 1.0)  # species 0,1 → +1, species 2 → -1
    # Pre-compute the opposite-charge mask (N, N)
    opp_charge_mask = (charges[:, None] * charges[None, :] < 0).astype(jnp.float32)
    # Self-interaction mask
    N = types_jnp.shape[0]
    not_self = 1.0 - jnp.eye(N)

    # Build JAX-compatible bilinear interpolator for density-dependent inward forces
    if dd_rhos is not None and dd_rs is not None and dd_F is not None:
        rho_min, rho_max = dd_rhos[0], dd_rhos[-1]
        r_min, r_max = dd_rs[0], dd_rs[-1]
        n_rhos, n_rs = dd_rhos.shape[0], dd_rs.shape[0]
        
        # Grid spacings
        d_rho = (rho_max - rho_min) / (n_rhos - 1)
        d_r = (r_max - r_min) / (n_rs - 1)
        
        @jax.jit
        def jax_dd_interpolate(rho, r):
            rho_cl = jnp.clip(rho, rho_min, rho_max)
            r_cl = jnp.clip(r, r_min, r_max)
            
            idx_rho = jnp.floor((rho_cl - rho_min) / d_rho).astype(jnp.int32)
            idx_rho = jnp.clip(idx_rho, 0, n_rhos - 2)
            
            idx_r = jnp.floor((r_cl - r_min) / d_r).astype(jnp.int32)
            idx_r = jnp.clip(idx_r, 0, n_rs - 2)
            
            t = (rho_cl - (rho_min + idx_rho * d_rho)) / d_rho
            u = (r_cl - (r_min + idx_r * d_r)) / d_r
            
            c00 = dd_F[idx_rho, idx_r]
            c10 = dd_F[idx_rho + 1, idx_r]
            c01 = dd_F[idx_rho, idx_r + 1]
            c11 = dd_F[idx_rho + 1, idx_r + 1]
            
            val = (1 - t) * (1 - u) * c00 + t * (1 - u) * c10 + (1 - t) * u * c01 + t * u * c11
            val = jnp.where(r > r_max, 0.0, val)
            return val
    else:
        jax_dd_interpolate = None

    def simulate(params, state, pos0, alive0, dens_norm0, dens_phys0, zeta0,
                 n_steps):
        """Run n_steps of differentiable dynamics.

        Args:
            params, state: model parameters.
            pos0: (N, 2) initial positions.
            alive0: (N,) float initial alive mask (1.0 or 0.0).
            dens_norm0: (N,) normalized concentration (model input).
            dens_phys0: (N,) physical concentration (dd-force interpolation).
            zeta0: scalar zeta for this window.
            n_steps: number of simulation steps.

        Returns:
            counts: (n_steps, n_species) soft defect counts per frame.
        """
        @jax.checkpoint
        def predict_forces_checkpointed(p, s, pos, tp, dens, alive_soft):
            pred_forces, _ = force_t.apply(
                p, s, jax.random.PRNGKey(0), pos, tp, dens, zeta0, alive_soft)
            return pred_forces

        def step_fn(carry, _):
            pos, alive_soft, dens_norm, dens = carry

            # 1. Predict forces using current model (alive mask also removes
            #    messages from soft-dead particles inside the model)
            pred_forces = predict_forces_checkpointed(
                params, state, pos, types_jnp, dens_norm, alive_soft)
            # Un-normalize z-scored model output to physical displacements
            if f_mean is not None and f_std is not None:
                pred_forces = pred_forces * f_std[None, :] + f_mean[None, :]
            # Mask by alive
            pred_forces = pred_forces * alive_soft[:, None]

            # 2. Add JAX density-dependent forces contribution for +1 inward defects
            if jax_dd_interpolate is not None:
                # Compute pairwise distances
                dr = pos[:, None, :] - pos[None, :, :]
                dr = dr - jnp.round(dr / box) * box
                dists = jnp.sqrt(jnp.sum(dr ** 2, axis=-1) + 1e-10)
                units = dr / (dists[:, :, None] + 1e-8)

                # Mask for species 1-1 (inward-inward) interactions
                sp1_mask = (types_jnp[:, None] == 1) & (types_jnp[None, :] == 1)
                sp1_mask = sp1_mask & (1.0 - jnp.eye(N)).astype(jnp.bool_)

                # Compute density-dependent force (physical concentration)
                rho_pair = 0.5 * (dens[:, None] + dens[None, :])
                F_in_in = jax_dd_interpolate(rho_pair, dists)
                
                # Pairwise force vectors
                pairwise_forces = F_in_in[:, :, None] * units * sp1_mask[:, :, None]
                
                # Sum contributions per particle
                dd_forces_contrib = jnp.sum(pairwise_forces, axis=1)
                dd_forces_contrib = dd_forces_contrib * alive_soft[:, None]
                
                # Add to total forces
                pred_forces = pred_forces + dd_forces_contrib

            # 3. Update positions (overdamped: dx = F * dt, dt=1)
            new_pos = pos + pred_forces
            # PBC wrap
            new_pos = new_pos - jnp.floor(new_pos / box_size) * box_size

            # 4. Soft annihilation
            dr = new_pos[:, None, :] - new_pos[None, :, :]
            dr = dr - jnp.round(dr / box) * box
            dists = jnp.sqrt(jnp.sum(dr ** 2, axis=-1) + 1e-10)

            # Sigmoid proximity: high when distance < annihilation_dist
            proximity = jax.nn.sigmoid((annihilation_dist - dists) / tau)
            # Only opposite-charge, non-self pairs can annihilate
            kill_input = proximity * opp_charge_mask * not_self
            # Each particle's kill score = max proximity to any opposite-charge neighbor
            # weighted by that neighbor's alive probability
            kill_score = jnp.max(kill_input * alive_soft[None, :], axis=1)
            new_alive = alive_soft * (1.0 - kill_score)

            # 5. Count defects per species
            counts = jnp.array([jnp.sum(new_alive * (types_jnp == s).astype(jnp.float32))
                                for s in range(n_species)])

            return (new_pos, new_alive, dens_norm, dens), counts

        alive0_f = alive0.astype(jnp.float32)
        dens_norm0_f = dens_norm0.astype(jnp.float32)
        dens_phys0_f = dens_phys0.astype(jnp.float32)
        _, all_counts = jax.lax.scan(
            step_fn, (pos0, alive0_f, dens_norm0_f, dens_phys0_f), None,
            length=n_steps)

        return all_counts  # (n_steps, n_species)

    return simulate


# ──────────────────────────────────────────────────────────────────────────────
# LR schedule + parameter averaging (module level so tests/test_lr_schedule_ema.py
# can import them on CPU with no data and no GPU)
# ──────────────────────────────────────────────────────────────────────────────

def build_lr_schedule(lr, num_epochs, steps_per_epoch, lr_decay_epochs=None,
                      lr_alpha=0.0, lr_warmup_epochs=0.0):
    """Cosine LR with an explicitly sized decay horizon.

    Returns ``(schedule, total_steps, warmup_steps)``.

    ``lr_decay_epochs=None`` reproduces the pre-2026-09 behaviour EXACTLY: the
    cosine reaches its floor at ``num_epochs * steps_per_epoch``.  That sized
    the horizon to --epochs, but joint_v13 (job 15336) early-stopped at epoch
    ~130 of 300, so every saved checkpoint came off a model still running at
    83-99% of peak LR and was never annealed.  Set this to the number of epochs
    you actually expect to run.
    """
    spe = max(1, int(steps_per_epoch))
    decay_epochs = num_epochs if lr_decay_epochs is None else lr_decay_epochs
    total = max(1, int(round(float(decay_epochs) * spe)))
    warm = int(round(float(lr_warmup_epochs) * spe))
    if warm >= total:
        raise ValueError(f"lr_warmup_epochs ({lr_warmup_epochs}) must be < "
                         f"lr_decay_epochs ({decay_epochs})")
    if warm <= 0:
        # NOT warmup_cosine_decay_schedule(warmup_steps=0): optax builds a
        # linear_schedule(transition_steps=0) there, which warns on every run.
        return optax.cosine_decay_schedule(lr, total, alpha=lr_alpha), total, 0
    return (optax.warmup_cosine_decay_schedule(
                init_value=0.0, peak_value=lr, warmup_steps=warm,
                decay_steps=total, end_value=lr * lr_alpha),
            total, warm)


def ema_init(params):
    """Zero-initialised EMA tree.

    Zeros rather than a copy of ``params`` so that the Adam-style bias
    correction in :func:`ema_debias` is exact and there is no warm-up hole.
    """
    return jax.tree_util.tree_map(jnp.zeros_like, params)


def make_ema_update(decay):
    """Return a jitted ``(ema, params) -> ema`` Polyak update.

    Uses ``e + (1-d)*(p - e)`` rather than the algebraically identical
    ``d*e + (1-d)*p``.  As d -> 1 the second form rescales the whole
    accumulator every step and loses float32 precision; the first adds a small
    correction to it.  Measured on a constant input at the v14 setting
    (d = 1 - 1/42245): relative error 4.5e-7 vs 3.4e-5 at one epoch and
    2.8e-7 vs 1.5e-4 at five epochs.  Both random-walk up to ~2e-3 by epoch 60
    -- irrelevant here (four orders below the parameter jitter this average
    exists to remove) but the reason the unit test's late-t tolerance is loose.
    """
    @jax.jit
    def _upd(ema, params):
        return jax.tree_util.tree_map(
            lambda e, p: e + (1.0 - decay) * (p - e), ema, params)
    return _upd


def ema_debias(ema, decay, count):
    """Bias-corrected EMA: ``ema / (1 - decay**count)``.

    The correction is computed in host float64 because ``1 - decay**count``
    cancels catastrophically in float32 for small ``count`` (at count=1 and
    decay=1-2.4e-5 the float32 result carries ~0.25% relative error).
    """
    if count <= 0:
        return None
    bias = 1.0 - float(decay) ** int(count)
    return jax.tree_util.tree_map(lambda e: e / bias, ema)


# ──────────────────────────────────────────────────────────────────────────────
# v20 synthetic-teacher targets (joint_v20_lscale Gate 2)
# ──────────────────────────────────────────────────────────────────────────────

def frame_log_spacing(vmask, box_size, a_ref):
    """ln(a / a_ref), a = box / sqrt(N_alive): the frame's mean defect spacing."""
    return jnp.log(box_size / jnp.sqrt(jnp.maximum(jnp.sum(vmask), 1.0)) / a_ref)


def predict_checkpoint(ck, box_size, positions, types, conc_phys, validity, zetas,
                       log_t, batch_size, zeta_override=None, log_ell=None,
                       module=None):
    """Forces of a model on every frame, in PHYSICAL units (cells/frame).

    ck: a saved checkpoint (its own architecture hp, c transform and f_std),
    or None with `module` = (MACE2D kwargs, scale): a parameter-free model
    whose output is multiplied by `scale` (the sign/Coulomb teacher).
    zeta_override: evaluate every frame at this zeta (the teacher's zeta_ref).
    log_ell: (n_frames,) ln ell imposed on the GNN radial basis.
    """
    if ck is not None:
        hp = ck["hyperparameters"]
        kw = None
        c_mean, c_std = float(ck["c_mean"]), float(ck["c_std"])
        f_std_m = np.asarray(ck["f_std"], dtype=np.float64)
        f_mean_m = np.asarray(ck["f_mean"], dtype=np.float64)
        use_t = bool(hp.get("mobility_time"))
        dens_on = bool(hp.get("lscale_density"))
        a_ref = float(hp.get("lscale_a_ref", 10.0))
    else:
        hp = None
        kw, scale = module
        c_mean, c_std = 0.0, 1.0
        f_std_m, f_mean_m = np.full(2, float(scale)), np.zeros(2)
        use_t = dens_on = False
        a_ref = 1.0
    dens = ((np.log1p(np.maximum(np.asarray(conc_phys, np.float32), 0.0)) - c_mean)
            / c_std).astype(np.float32)
    types_j = jnp.asarray(types)
    has_ll = log_ell is not None

    def fn(pos, dn, z, vm, lt, ll):
        mod = mace2d_from_hp(hp, box_size) if kw is None else MACE2D(**kw)
        la = frame_log_spacing(vm, box_size, a_ref) if dens_on else None
        return mod(pos, types_j, density=dn, zeta=z, node_mask=vm,
                   log_t=lt if use_t else None, log_a=la,
                   log_ell=ll if has_ll else None)
    t = hk.transform_with_state(fn)
    nF = positions.shape[0]
    z_all = (np.full(nF, float(zeta_override), np.float32) if zeta_override is not None
             else np.asarray(zetas, np.float32))
    ll_all = (np.asarray(log_ell, np.float32) if has_ll else np.zeros(nF, np.float32))
    lt_all = np.asarray(log_t, np.float32)
    if ck is not None:
        p, s = ck["params"], ck.get("state", {})
    else:
        p, s = t.init(jax.random.PRNGKey(0), jnp.asarray(positions[0]),
                      jnp.asarray(dens[0]), z_all[0], jnp.asarray(validity[0]),
                      lt_all[0], ll_all[0])
    key = jax.random.PRNGKey(0)
    step = jax.jit(jax.vmap(lambda pos, dn, z, vm, lt, ll: t.apply(
        p, s, key, pos, dn, z, vm, lt, ll)[0], in_axes=(0, 0, 0, 0, 0, 0)))
    out = np.zeros(positions.shape, np.float32)
    for i in range(0, nF, batch_size):
        sl = np.arange(i, min(i + batch_size, nF))
        pad = np.concatenate([sl, np.full(batch_size - len(sl), sl[-1])])
        f = step(jnp.asarray(positions[pad]), jnp.asarray(dens[pad]), z_all[pad],
                 jnp.asarray(validity[pad], dtype=jnp.float32), lt_all[pad], ll_all[pad])
        out[sl] = np.asarray(f)[:len(sl)]
    return out * f_std_m[None, None, :].astype(np.float32) + f_mean_m[None, None, :]


def permute_residuals(resid, weight_mask, zetas, types, is_val, seed):
    """Shuffle residual vectors among the weighted samples of each
    (zeta, species, train/val) group: realistic noise level and tails, no
    information about the frame they came from."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(resid)
    zf = np.asarray(zetas)
    for z in np.unique(zf):
        for v in (False, True):
            fr = np.where((zf == z) & (np.asarray(is_val) == v))[0]
            if len(fr) == 0:
                continue
            for sp in np.unique(types):
                cols = np.where(np.asarray(types) == sp)[0]
                ii, jj = np.nonzero(weight_mask[np.ix_(fr, cols)])
                if len(ii) == 0:
                    continue
                rows, cs = fr[ii], cols[jj]
                perm = rng.permutation(len(ii))
                out[rows, cs] = resid[rows[perm], cs[perm]]
    return out


def kernel_teacher_forces(kern_npz, positions, types, conc_phys, validity, zetas,
                          box_size, cutoff, env_start):
    """Pair-kernel teacher (results/tb_fit_gap, 2026-11-06), mu = 1.

    v_i = sum_j F[a(i), b(j); zeta](r_ij) * env(r_ij) * e_ij, with e_ij from j
    to i and F > 0 = repulsion. a(i) is the effective species of
    scripts/pairwise_test/common.eff_species (out 0, in-aster c bin 1..nbin,
    saddle nbin + 1). F is the hat-basis kernel of the pair-kernel fit
    (file keys F, nodes, zetas, c_edges), linear between nodes, clipped to the
    node range. env = the GNN quintic envelope on [env_start, cutoff], so the
    law is exactly 0 at the GNN cutoff. Returns (forces (F, N, 2) float32,
    fraction of receivers with more than 48 neighbours inside the cutoff).
    """
    from scipy.spatial import cKDTree
    d = np.load(kern_npz)
    Fk = np.asarray(d["F"], np.float64)
    nodes = np.asarray(d["nodes"], np.float64)
    kz = np.asarray(d["zetas"], np.float64)
    c_edges = np.asarray(d["c_edges"], np.float64)
    if not np.all(np.isfinite(Fk)):
        raise ValueError(f"{kern_npz}: F has non-finite entries")
    nbin = len(c_edges) - 1
    K, dn = len(nodes), float(nodes[1] - nodes[0])
    types = np.asarray(types, int)
    out = np.zeros(np.shape(positions), np.float32)
    n_recv = n_crowded = 0
    for f in range(np.shape(positions)[0]):
        idx = np.where(np.asarray(validity[f]) > 0)[0]
        if len(idx) < 2:
            continue
        zi = np.flatnonzero(np.isclose(kz, float(zetas[f])))
        if len(zi) != 1:
            raise ValueError(f"frame {f}: zeta {float(zetas[f]):g} not in the kernel file")
        Fz = Fk[zi[0]]
        P = np.mod(np.asarray(positions[f, idx], np.float64), box_size)
        P[P >= box_size] = 0.0
        sp = types[idx]
        cb = np.clip(np.digitize(np.asarray(conc_phys[f, idx], np.float64), c_edges) - 1,
                     0, nbin - 1)
        eff = np.where(sp == 0, 0, np.where(sp == 2, nbin + 1, 1 + cb))
        pr = cKDTree(P, boxsize=box_size).query_pairs(cutoff, output_type="ndarray")
        n_recv += len(idx)
        if len(pr) == 0:
            continue
        i, j = pr[:, 0], pr[:, 1]
        dv = P[i] - P[j]
        dv -= box_size * np.round(dv / box_size)
        r = np.hypot(dv[:, 0], dv[:, 1])
        keep = (r > 1e-6) & (r < cutoff)
        i, j, dv, r = i[keep], j[keep], dv[keep], r[keep]
        e = dv / r[:, None]
        x = (np.clip(r, nodes[0], nodes[-1]) - nodes[0]) / dn
        k0 = np.minimum(np.floor(x).astype(int), K - 2)
        t = x - k0
        u = np.clip((r - env_start) / (cutoff - env_start), 0.0, 1.0)
        env = 1.0 - 6 * u ** 5 + 15 * u ** 4 - 10 * u ** 3
        f_ij = ((1 - t) * Fz[eff[i], eff[j], k0] + t * Fz[eff[i], eff[j], k0 + 1]) * env
        f_ji = ((1 - t) * Fz[eff[j], eff[i], k0] + t * Fz[eff[j], eff[i], k0 + 1]) * env
        acc = np.zeros((len(idx), 2))
        np.add.at(acc, i, f_ij[:, None] * e)
        np.add.at(acc, j, -f_ji[:, None] * e)
        out[f, idx] = acc.astype(np.float32)
        deg = np.bincount(np.concatenate([i, j]), minlength=len(idx))
        n_crowded += int(np.sum(deg > 48))
    return out, (n_crowded / max(n_recv, 1))


# ──────────────────────────────────────────────────────────────────────────────
# Training — MACE-2D with energy-based force prediction via autograd
# ──────────────────────────────────────────────────────────────────────────────

def train_gnn(positions, forces, types, validity, n_frames, box_size, concentrations,
              pretrained_path=None, count_loss_enabled=False,
              count_loss_interval=50, count_loss_frames=30, num_epochs=1500,
              weight_decay=1e-3, noise_scale=0.05, start_frame=0, prefix="",
              zeta=None, batch_size=8, cutoff=None, max_neighbors=None,
              zetas=None, l_max=2, hidden_channels=16, n_radial=8,
              correlation=2, n_interactions=2, lr=3e-4, huber_delta=5.0,
              count_loss_weight=0.3, train_seed=42, force_weights=None,
              death_mask=None, isotropic_force_norm=False,
              kappa_param="sigmoid", tie_kappa="none", elastic_fixed=None,
              no_conc_gain=False, residual_lowr_start=0.0, residual_scale=1.0,
              baseline_env_start=None, trainable="all", freeze_kappa=None,
              baseline_lr_mult=1.0, init_baseline_from=None,
              zero_readout=False, pair_residual_weight=0.0,
              pair_residual_rmin=2.0, pair_residual_rmax=16.0,
              pair_residual_nr=12, base_anchor_from=None,
              base_anchor_weight=0.0,
              frame_times=None, mobility_time=False, mobility_t_ref=100.0,
              gnn_env_start=None, zexp_bounds=None, mobility_level=False,
              mobility_zeta=False, train_mobility_params=(),
              strict_baseline_init=False, target_clip="global",
              gross_jump=None, sign_amp=None, eval_from=None,
              kzexp_bounds=None, freeze_q=None,
              physics_baseline=False, residual_lowr=0.0,
              conc_inward_only=False, edge_lowr=0.0, bounded_baseline=False,
              kappa_prior_weight=0.0, residual_l2_weight=0.0, no_conc=False,
              zeta_kappa=False, tie_baseline="none", like_sign_weight=0.0,
              like_sign_rmin=2.0, like_sign_rmax=16.0, like_sign_nr=8,
              baseline_form="yukawa3d", conc_ref_center=False,
              val_mask=None, kzexp_init=None, q_prior_weight=None,
              conc_kappa=False, kcexp_init=None, kappa_init=None,
              ckpt_path=None,
              lr_decay_epochs=None, lr_alpha=0.0, lr_warmup_epochs=0.0,
              param_ema_epochs=0.0, val_on="ema",
              es_ema_alpha=0.1, patience=100, min_delta=1e-5,
              radial_basis="bessel", logrbf_range=None, zeta_node_input=True,
              lscale=None, lscale_zetas=None, lscale_ref=20.0,
              lscale_logbound=math.log(4.0), lscale_init_q=0.0,
              lscale_density=False, lscale_a_ref=10.0, amp_zeta=False,
              lscale_gauge="ref", two_body=False, radial_hidden=None, charge_sign_beta=None, distill_from=None,
              freeze_lscale_q=None, teacher_model=None, teacher_noise_from=None,
              teacher_lscale_q=0.0, teacher_noise="permute", teacher_kernels=None):
    N_SPECIES = 3
    # None => the q spring rides kappa_prior_weight, exactly as in v5-v11.
    q_prior_w = (kappa_prior_weight if q_prior_weight is None
                 else float(q_prior_weight))
    CUTOFF = cutoff if cutoff is not None else min(box_size / 4, 30.0)
    L_MAX = l_max          # circular harmonics up to cos(l_max*θ), sin(l_max*θ)
    HIDDEN_C = hidden_channels  # channels per irrep
    N_RADIAL = n_radial    # Bessel basis functions
    CORRELATION = correlation      # 2 → up to 3-body interactions
    N_INTERACTIONS = n_interactions  # MACE layers

    batch_size = batch_size

    # t2000 (2026-11-22): with the count loss off, the large per-frame arrays
    # are made on the host from the start. The t=2000 data (395k frames x 2125
    # slots) does not fit on a 10 GB GPU even for a moment. The values are the
    # same float32 values that the old code pulled back from the GPU below.
    def _host32(a):
        # jnp.asarray with x64 off turns float64 into float32 and int64 into
        # int32; do the same on the host so the dtypes match the old run.
        a = np.asarray(a)
        if a.dtype == np.float64:
            return a.astype(np.float32)
        if a.dtype == np.int64:
            return a.astype(np.int32)
        return a
    _dev = jnp.asarray if count_loss_enabled else _host32
    pos_jnp = _dev(positions)
    forces_jnp = _dev(forces)
    val_jnp = _dev(validity)
    types_jnp = jnp.asarray(types)

    # Per-sample loss weights from calculate_forces (dying steps without a
    # reconstructed annihilation/merge target carry weight 0). Legacy
    # callers without weights fall back to the validity mask.
    if force_weights is None:
        force_weights = np.asarray(validity, dtype=np.float32)
    fw_np = np.asarray(force_weights, dtype=np.float32)
    fw_jnp = _dev(fw_np)

    # ── Held-out validation frames (2026-08-03, v11) ──────────────────────────
    # Through v10 every frame was trained on, the "best" checkpoint was chosen
    # by the TRAINING loss and early stopping watched the TRAINING loss, so
    # nothing in the force regression was ever out of sample.  val_mask marks
    # frames excluded from training and from every normalization statistic;
    # they are scored once per epoch and drive both checkpoint selection and
    # early stopping.  val_mask=None reproduces the old behaviour exactly.
    if val_mask is None:
        val_bool = np.zeros(n_frames, dtype=bool)
    else:
        val_bool = np.asarray(val_mask, dtype=bool)
        if val_bool.shape != (n_frames,):
            raise ValueError(f"val_mask has shape {val_bool.shape}, expected ({n_frames},)")
    train_idx = np.where(~val_bool)[0]
    val_idx = np.where(val_bool)[0]
    n_train, n_val = len(train_idx), len(val_idx)
    if n_train < batch_size:
        raise ValueError(f"only {n_train} training frames for batch_size {batch_size}")
    has_val = n_val >= batch_size
    if n_val and not has_val:
        print(f"Warning: {n_val} validation frames < batch_size {batch_size}; "
              "validation disabled (selection falls back to the training loss).")
    print(f"Frame split: {n_train} train, {n_val} validation "
          f"({'held-out selection ON' if has_val else 'no held-out selection'})")
    # Every normalization statistic is fitted on training frames only.
    stat_frames = (~val_bool)[:, None]

    # Death-step samples (v15, --death_targets noclip) are one-frame collision
    # jumps of up to pair_radius/2; they are excluded from the statistics and
    # from the target clip below, which otherwise cut every one of them down
    # to sigma_clip (5448 clipped vectors in joint_v14).
    if death_mask is None:
        dm_np = np.zeros(fw_np.shape, dtype=bool)
    else:
        dm_np = np.asarray(death_mask, dtype=bool)
    # Normalise target forces with outlier rejection
    valid_f = forces[(fw_np > 0) & validity.astype(bool) & stat_frames & ~dm_np]
    f_mean = valid_f.mean(axis=0)
    f_std = valid_f.std(axis=0) + 1e-8
    # Clip outlier forces before computing normalization stats (>5 sigma)
    f_norms = np.linalg.norm(valid_f, axis=-1)
    sigma_clip = np.mean(f_norms) + 5 * np.std(f_norms)
    outlier_mask = f_norms < sigma_clip
    if outlier_mask.sum() > 10:
        f_mean = valid_f[outlier_mask].mean(axis=0)
        f_std = valid_f[outlier_mask].std(axis=0) + 1e-8
        n_outliers = (~outlier_mask).sum()
        if n_outliers > 0:
            print(f"Force normalization: clipped {n_outliers} outlier samples (>{sigma_clip:.4f})")
    if isotropic_force_norm:
        # One scalar scale, no offset (v15). A per-component std rescales x
        # and y differently (joint_v14: 0.00737 vs 0.00759), which is not a
        # rotation-covariant map, and a constant f_mean is unreachable for an
        # O(2)-equivariant model — a loss floor, not a fit.
        fv = valid_f[outlier_mask] if outlier_mask.sum() > 10 else valid_f
        f_mean = np.zeros(2, dtype=np.float64)
        f_std = np.full(2, np.sqrt(np.mean(np.square(fv))) + 1e-8)
    print(f"Force norm — mean: {f_mean}, std: {f_std}")

    # Clip outlier target forces *in the loss target itself* (physical space),
    # not merely when computing the normalization statistics.  Previously a
    # handful of corrupted samples (e.g. PBC-smoothing artifacts) survived in
    # ``forces_jnp`` and, after dividing by the small ``f_std``, became targets
    # of magnitude ~500 that dominated the MSE and stalled training.
    forces_np = np.asarray(forces, dtype=np.float32)
    all_norms = np.linalg.norm(forces_np, axis=-1, keepdims=True)
    clip_scale = np.minimum(1.0, sigma_clip / (all_norms + 1e-8))
    clip_scale = np.where(dm_np[:, :, None], 1.0, clip_scale)
    n_clipped_targets = int((clip_scale < 1.0).sum())
    print(f"sigma_clip = {sigma_clip:.6f} (f_std {float(f_std[0]):.6f})")
    # v18: legacy-clipped validation copy (v17 targets AND v17 weights), so a
    # run with --target_clip none / --gross_jump can still be compared with
    # the v17 validation loss. Built before either change touches the arrays.
    legacy_val = None
    if (target_clip != "global" or gross_jump is not None) and len(val_idx):
        lf = forces_np[val_idx] * clip_scale[val_idx]
        lf = ((lf - f_mean[None, None, :]) / f_std[None, None, :]).astype(np.float32)
        legacy_val = (lf, fw_np[val_idx].astype(np.float32).copy())
    if target_clip == "global":
        forces_np = forces_np * clip_scale
        if n_clipped_targets > 0:
            print(f"Clipped {n_clipped_targets} outlier target-force vectors to |F|<={sigma_clip:.4f}")
    elif target_clip == "none":
        # v18 (2026-10-09): the global 5-sigma clip took 17% of the mean
        # approach velocity at r_opp 2-3 at zeta=10 but 3% at zeta=50, a
        # zeta-dependent bias in the short-range attraction. The Huber loss
        # (--huber_delta) and the gross-jump drop below handle robustness.
        print(f"Target clip OFF: {n_clipped_targets} vectors above the legacy "
              f"{sigma_clip:.4f} kept unclipped (statistics unchanged)")
    else:
        raise ValueError(f"target_clip {target_clip!r}")
    if gross_jump is not None:
        # Tracking glitches: one-frame jumps no defect makes physically. Weight
        # 0, applied AFTER the normalisation statistics so f_std and
        # sigma_clip stay identical to a run without the drop.
        gj = (all_norms[..., 0] > float(gross_jump)) & (fw_np > 0)
        if zetas is not None:
            zz = np.asarray(zetas)
            per = {f"{z:g}": int(gj[zz == z].sum()) for z in sorted(set(zz.tolist()))}
        else:
            per = {"all": int(gj.sum())}
        print(f"Gross-jump drop |F| > {float(gross_jump):g}: {int(gj.sum())} samples "
              f"of {int((fw_np > 0).sum())} weighted ({per})")
        fw_np = np.where(gj, 0.0, fw_np).astype(np.float32)
        fw_jnp = _dev(fw_np)
    if count_loss_enabled:
        forces_jnp = jnp.asarray(forces_np)
        forces_jnp = (forces_jnp - f_mean[None, None, :]) / f_std[None, None, :]
    else:   # float32 arithmetic, as JAX does it (f_mean, f_std cast to float32)
        forces_jnp = ((forces_np - np.asarray(f_mean, np.float32)[None, None, :])
                      / np.asarray(f_std, np.float32)[None, None, :]).astype(np.float32)

    # ── Haiku transform for direct force prediction ───────────────────────────
    # Store zeta value for use in closures
    zeta_value = zeta

    # Per-frame zeta array: varies across frames in multi-zeta training,
    # constant otherwise. When no zeta was supplied at all the feature is
    # omitted from the model (use_zeta False) and the array is a dummy.
    use_zeta = (zetas is not None) or (zeta_value is not None)
    if zetas is not None:
        zetas_jnp = _dev(np.asarray(zetas, dtype=np.float32))
    else:
        zetas_jnp = (jnp if count_loss_enabled else np).full(
            (n_frames,), float(zeta_value) if zeta_value is not None else 0.0,
            dtype=jnp.float32)

    # v17: per-frame ln(t / t_ref) for the time mobility (zeros = mu 1 when off)
    if mobility_time:
        if frame_times is None:
            raise ValueError("mobility_time needs frame_times")
        logt_jnp = _dev(np.asarray(np.log(np.asarray(frame_times, np.float64)
                                          / float(mobility_t_ref)), dtype=np.float32))
    else:
        logt_jnp = (jnp if count_loss_enabled else np).zeros((n_frames,), dtype=np.float32)

    def _make_model():
        return MACE2D(
            l_max=L_MAX, hidden_channels=HIDDEN_C, n_radial=N_RADIAL,
            correlation=CORRELATION, n_interactions=N_INTERACTIONS,
            n_species=N_SPECIES, cutoff=CUTOFF, box_size=box_size,
            max_neighbors=max_neighbors,
            physics_baseline=physics_baseline, residual_lowr=residual_lowr,
            edge_lowr=edge_lowr, bounded_baseline=bounded_baseline,
            zeta_kappa=zeta_kappa, tie_baseline=tie_baseline,
            baseline_form=baseline_form,
            conc_ref=(c_placeholder if conc_ref_center else 0.0),
            kzexp_init=kzexp_init, kappa_init=kappa_init,
            conc_kappa=conc_kappa, kcexp_init=kcexp_init,
            # Let conc_kappa invert the log1p + z-score transform and apply
            # its exponent to physical concentration. Like c_placeholder,
            # these are read from the enclosing scope when the closure is
            # first called, which is after the transform is fitted below.
            conc_log_mean=c_mean, conc_log_std=c_std,
            kappa_param=kappa_param, tie_kappa=tie_kappa,
            elastic_fixed=elastic_fixed, no_conc_gain=no_conc_gain,
            residual_lowr_start=residual_lowr_start,
            residual_scale=residual_scale,
            baseline_env_start=baseline_env_start,
            mobility_time=mobility_time,
            gnn_env_start=gnn_env_start, zexp_bounds=zexp_bounds,
            mobility_level=mobility_level, mobility_zeta=mobility_zeta,
            sign_amp=sign_amp, kzexp_bounds=kzexp_bounds,
            radial_basis=radial_basis, logrbf_range=logrbf_range,
            zeta_node_input=zeta_node_input, lscale=lscale,
            lscale_zetas=lscale_zetas, lscale_ref=lscale_ref,
            lscale_logbound=lscale_logbound, lscale_init_q=lscale_init_q,
            lscale_density=lscale_density, lscale_a_ref=lscale_a_ref,
            amp_zeta=amp_zeta, lscale_gauge=lscale_gauge, two_body=two_body,
            radial_hidden=radial_hidden, charge_sign_beta=charge_sign_beta)

    def force_fn(pos, tp, dens, zeta_in, vmask):
        model = _make_model()
        return model(pos, tp, density=dens,
                     zeta=zeta_in if use_zeta else None,
                     node_mask=vmask)  # (N, 2) per-atom forces

    def force_parts_fn(pos, tp, dens, zeta_in, vmask, log_t=None, log_a=None):
        # Same module (identical parameter tree) but returns
        # (total, GNN residual) for the residual-L2 regularizer. log_t (v17)
        # applies the time mobility; only the training/validation loss passes it.
        # log_a (v20) is the frame's ln(spacing / a_ref), likewise data frames only.
        model = _make_model()
        return model(pos, tp, density=dens,
                     zeta=zeta_in if use_zeta else None,
                     node_mask=vmask, return_parts=True,
                     log_t=log_t if mobility_time else None,
                     log_a=log_a if lscale_density else None)

    def data_log_a(vmask):
        """v20: ln(a / a_ref) of a DATA frame (None when lscale_density is off).
        Probes and force tables never pass it: they are reported at a = a_ref."""
        return (frame_log_spacing(vmask, box_size, lscale_a_ref)
                if lscale_density else None)
    # what MACE2D.decode_lscale needs (the per-epoch [Lscale] log line)
    lscale_hp = {"lscale": lscale, "lscale_zetas": lscale_zetas,
                 "lscale_ref": lscale_ref, "lscale_logbound": lscale_logbound,
                 "lscale_gauge": lscale_gauge}

    force_t = hk.transform_with_state(force_fn)
    force_parts_t = hk.transform_with_state(force_parts_fn)
    rng = jax.random.PRNGKey(train_seed)
    print(f"Initializing MACE-2D: l_max={L_MAX}, C={HIDDEN_C}, "
          f"corr={CORRELATION}, layers={N_INTERACTIONS}, particles={pos_jnp.shape[1]}")

    # Physical concentration from the trajectory NPYs, transformed for the
    # model input with log1p + z-score (concentration is a positive,
    # right-skewed, count-like variable with unbounded range in real data).
    # Stats are fit on valid entries only and saved with the model so every
    # consumer applies the identical transform.
    conc_np = np.asarray(concentrations, dtype=np.float32)
    c_log = np.log1p(np.maximum(conc_np, 0.0))
    if no_conc:
        # Concentration disabled: every node carries the constant placeholder
        # c=1, which normalizes to exactly 0 with these stats, so the density
        # pathways (node-embed column, edge conditioning, baseline conc gain)
        # are inert and the model reduces to F(r; zeta).
        c_mean, c_std = float(np.log1p(1.0)), 1.0
    else:
        valid_bool = validity.astype(bool) & stat_frames
        stat_mask = valid_bool
        if conc_inward_only:
            # Only inward defects carry a varying c; out/sad are pinned to the
            # placeholder. Fit the transform on inward entries so the pinned
            # constant does not flood the statistics and shrink the std.
            inward_mask = valid_bool & (np.asarray(types)[None, :] == 1)
            if inward_mask.any():
                stat_mask = inward_mask
        if stat_mask.any():
            c_mean = float(c_log[stat_mask].mean())
            c_std = float(c_log[stat_mask].std()) + 1e-8
        else:
            c_mean, c_std = 0.0, 1.0
    # Normalized value of the physical placeholder c=1, i.e. what a node with
    # no varying concentration was fed during training. Used both by the
    # like-charge sign probe and (with conc_ref_center) by the baseline's
    # concentration factor, so that factor is exactly 1 for pairs whose members
    # both carry the placeholder.
    c_placeholder = float((np.log1p(1.0) - c_mean) / c_std)
    print(f"Concentration norm — log1p mean: {c_mean:.4f}, std: {c_std:.4f}, "
          f"placeholder c=1 -> {c_placeholder:+.4f}")
    dens_jnp = _dev(((c_log - c_mean) / c_std).astype(np.float32))      # model input
    dens_phys_jnp = _dev(conc_np)                  # physical units

    # ── v20 synthetic teacher (joint_v20_lscale Gate 2) ───────────────────
    # Targets := teacher + the real residual of --teacher_noise_from (real
    # target - its prediction), shuffled within (zeta, species, split). The
    # frames, weights and normalisation stay the real ones, so the run tests
    # whether ell(zeta) is identifiable from THESE configurations at THIS
    # noise level. Teacher = a checkpoint evaluated at zeta_ref with
    # ell_true = (zeta/zeta_ref)^-Q imposed on its radial basis, or "sign"
    # (parameter-free s_ab/r, scale-free: ell must come out unidentified).
    if teacher_model is not None:
        import pickle

        def _load_ck(pth):
            with open(pth, "rb") as fh:
                return pickle.load(fh)
        logt_np = np.asarray(logt_jnp)
        zf = np.asarray(zetas_jnp)
        wmask = (fw_np > 0) & (np.asarray(validity) > 0)
        ck_t = None if teacher_model == "sign" else _load_ck(teacher_model)
        ck_n = _load_ck(teacher_noise_from) if teacher_noise_from else ck_t
        for ck_x in (ck_t, ck_n):
            hp_x = (ck_x or {}).get("hyperparameters") or {}
            if hp_x.get("mobility_time") and abs(
                    float(hp_x.get("mobility_t_ref", -1)) - float(mobility_t_ref)) > 1e-9:
                raise ValueError("teacher/noise checkpoint has a different mobility_t_ref")
        pc = functools.partial(predict_checkpoint, box_size=box_size,
                               positions=np.asarray(positions), types=np.asarray(types),
                               conc_phys=conc_np, validity=np.asarray(validity),
                               zetas=zf, log_t=logt_np, batch_size=batch_size)
        if teacher_model == "sign":
            if ck_n is None:
                raise ValueError("--teacher_model sign needs --teacher_noise_from")
            f_noise = pc(ck_n)
            kw_sign = dict(n_species=N_SPECIES, cutoff=CUTOFF, box_size=box_size,
                           max_neighbors=max_neighbors, physics_baseline=True,
                           baseline_form="sign", sign_amp=1.0, residual_scale=0.0,
                           edge_lowr=edge_lowr,
                           baseline_env_start=(gnn_env_start if gnn_env_start is not None
                                               else baseline_env_start))
            f_sig = pc(None, module=(kw_sign, 1.0))
            # same rms as the noise model's own prediction: a realistic signal
            amp_t = float(np.sqrt(np.mean(np.sum(f_noise[wmask] ** 2, -1))
                                  / np.mean(np.sum(f_sig[wmask] ** 2, -1))))
            f_teach = amp_t * f_sig
            print(f"[teacher] sign/Coulomb teacher, amplitude {amp_t:.4g} (rms-matched "
                  f"to {teacher_noise_from})")
        else:
            if np.any(zf <= 0) and float(teacher_lscale_q) != 0.0:
                raise ValueError("teacher_lscale_q != 0 needs zeta > 0")
            ln_ell_true = (-float(teacher_lscale_q)
                           * np.log(np.maximum(zf, 1e-6) / float(lscale_ref))).astype(np.float32)
            f_teach = pc(ck_t, zeta_override=float(lscale_ref), log_ell=ln_ell_true)
            f_noise = pc(ck_n)
            print(f"[teacher] {teacher_model} at zeta_ref {lscale_ref:g} with "
                  f"ell_true = (zeta/{lscale_ref:g})^-{float(teacher_lscale_q):g}: "
                  + ", ".join(f"{z:g}->{math.exp(float(ln_ell_true[zf == z][0])):.3f}"
                              for z in np.unique(zf)))
        if teacher_noise == "permute":
            noise = permute_residuals(np.asarray(forces_np) - f_noise, wmask, zf,
                                      np.asarray(types), val_bool,
                                      seed=int(train_seed) + 20261026)
        elif teacher_noise == "none":
            noise = np.zeros_like(f_teach)
        else:
            raise ValueError(f"teacher_noise {teacher_noise!r}")
        synth = f_teach + noise
        rms = lambda a: float(np.sqrt(np.mean(np.sum(a[wmask] ** 2, -1))))
        print(f"[teacher] rms (cells/frame): teacher {rms(f_teach):.4g}, noise "
              f"{rms(noise):.4g}, real targets {rms(np.asarray(forces_np)):.4g}, "
              f"noise-model prediction {rms(f_noise):.4g}")
        forces_jnp = jnp.asarray(((synth - f_mean[None, None, :]) / f_std[None, None, :])
                                 .astype(np.float32))
        legacy_val = None      # the legacy copy holds the REAL targets

    # ── Pair-kernel teacher (results/tb_fit_gap planted-truth test) ───────
    # Targets := mu_s(t) * (known pair law = a pair-kernel fit, cut at the GNN
    # cutoff with the GNN envelope) + optionally the permuted real residual of
    # --teacher_noise_from. mu_s is the FROZEN mobility of --init_baseline_from.
    # Frames, weights and the force normalisation stay those of the real data.
    if teacher_kernels is not None:
        import pickle
        if teacher_model is not None or distill_from:
            raise ValueError("--teacher_kernels excludes --teacher_model and --distill_from")
        if not (mobility_time and init_baseline_from):
            raise ValueError("--teacher_kernels needs --mobility_time and --init_baseline_from")
        if gnn_env_start is None:
            raise ValueError("--teacher_kernels needs --gnn_env_start (the envelope start)")
        with open(init_baseline_from, "rb") as fh:
            p_mob = np.asarray(MACE2D.decode_mobility(pickle.load(fh)["params"])["p"])
        logt_np = np.asarray(logt_jnp, np.float64)
        zf = np.asarray(zetas_jnp)
        wmask = (fw_np > 0) & (np.asarray(validity) > 0)
        t_k = time.time()
        f_teach, crowd = kernel_teacher_forces(
            teacher_kernels, np.asarray(positions), np.asarray(types), conc_np,
            np.asarray(validity), zf, box_size, float(CUTOFF), float(gnn_env_start))
        mu = np.exp(-p_mob[np.asarray(types)][None, :] * logt_np[:, None])   # (F, N)
        f_teach = (f_teach * mu[:, :, None]).astype(np.float32)
        print(f"[teacher_kernels] {teacher_kernels}: frozen p = "
              f"{np.round(p_mob, 5).tolist()}, {time.time() - t_k:.0f}s; receivers with "
              f"> 48 neighbours inside {float(CUTOFF):g}: {100 * crowd:.2f}%")
        if teacher_noise == "permute":
            if not teacher_noise_from:
                raise ValueError("--teacher_kernels with --teacher_noise permute needs "
                                 "--teacher_noise_from")
            ck_n = pickle.load(open(teacher_noise_from, "rb"))
            hp_n = ck_n.get("hyperparameters") or {}
            if hp_n.get("mobility_time") and abs(
                    float(hp_n.get("mobility_t_ref", -1)) - float(mobility_t_ref)) > 1e-9:
                raise ValueError("noise checkpoint has a different mobility_t_ref")
            f_noise = predict_checkpoint(ck_n, box_size=box_size,
                                         positions=np.asarray(positions),
                                         types=np.asarray(types), conc_phys=conc_np,
                                         validity=np.asarray(validity), zetas=zf,
                                         log_t=logt_np.astype(np.float32),
                                         batch_size=batch_size)
            noise = permute_residuals(np.asarray(forces_np) - f_noise, wmask, zf,
                                      np.asarray(types), val_bool,
                                      seed=int(train_seed) + 20261106)
        elif teacher_noise == "none":
            noise = np.zeros_like(f_teach)
        else:
            raise ValueError(f"teacher_noise {teacher_noise!r}")
        synth = f_teach + noise
        rms = lambda a: float(np.sqrt(np.mean(np.sum(a[wmask] ** 2, -1))))
        print(f"[teacher] rms (cells/frame): teacher {rms(f_teach):.4g}, noise "
              f"{rms(noise):.4g}, real targets {rms(np.asarray(forces_np)):.4g}")
        forces_jnp = jnp.asarray(((synth - f_mean[None, None, :]) / f_std[None, None, :])
                                 .astype(np.float32))
        legacy_val = None      # the legacy copy holds the REAL targets

    # ── Distillation (results/capacity_test T4) ───────────────────────────
    # Targets := mu_s(t) * mean_k F_k, F_k = checkpoint k at mu = 1, on every
    # frame (train and validation), with mu_s the FROZEN mobility this run
    # starts from (--init_baseline_from). Frames, weights and the force
    # normalisation stay those of the real data.
    if distill_from:
        import pickle
        if teacher_model is not None:
            raise ValueError("--distill_from excludes --teacher_model")
        if not (mobility_time and init_baseline_from and trainable == "gnn"
                and "exp" not in (train_mobility_params or ())):
            raise ValueError("--distill_from needs --mobility_time, --init_baseline_from, "
                             "--trainable gnn and a frozen exponent (no --train_mobility_params exp)")
        with open(init_baseline_from, "rb") as fh:
            p_mob = np.asarray(MACE2D.decode_mobility(pickle.load(fh)["params"])["p"])
        logt_np = np.asarray(logt_jnp, np.float64)
        pc = functools.partial(predict_checkpoint, box_size=box_size,
                               positions=np.asarray(positions), types=np.asarray(types),
                               conc_phys=conc_np, validity=np.asarray(validity),
                               zetas=np.asarray(zetas_jnp),
                               log_t=np.zeros_like(logt_np, np.float32),
                               batch_size=batch_size)
        with jax.default_matmul_precision("highest"):
            f_teach = np.mean([pc(pickle.load(open(pth, "rb"))) for pth in distill_from],
                              axis=0)
        mu = np.exp(-p_mob[np.asarray(types)][None, :] * logt_np[:, None])   # (F, N)
        f_teach = f_teach * mu[:, :, None]
        wmask = (fw_np > 0) & (np.asarray(validity) > 0)
        rms = lambda a: float(np.sqrt(np.mean(np.sum(a[wmask] ** 2, -1))))
        print(f"[distill] {len(distill_from)} teachers, frozen p = {np.round(p_mob, 5).tolist()}: "
              f"rms teacher {rms(f_teach):.4g}, real targets {rms(np.asarray(forces_np)):.4g} "
              "(cells/frame)")
        forces_jnp = jnp.asarray(((f_teach - f_mean[None, None, :]) / f_std[None, None, :])
                                 .astype(np.float32))
        legacy_val = None

    # Host-resident training data (2026-09-28, conc_dx01). The full dataset
    # used to live on the GPU AND be copied once more per epoch by the
    # permutation below: ~5.7 GB of a 10 GB RTX 3080 at 1750 slots x 54.6k
    # frames. The arrays are already float32, so pulling them back to NumPy
    # and gathering each batch by index feeds train_step bit-identical values;
    # only the per-batch transfer (~400 KB) moves. The count-loss rollout
    # indexes the whole trajectory inside a jit, so it keeps device arrays.
    if not count_loss_enabled:
        pos_jnp, forces_jnp, val_jnp = (np.asarray(pos_jnp), np.asarray(forces_jnp),
                                        np.asarray(val_jnp))
        fw_jnp, dens_jnp, zetas_jnp = (np.asarray(fw_jnp), np.asarray(dens_jnp),
                                       np.asarray(zetas_jnp))
        logt_jnp = np.asarray(logt_jnp)
        dens_phys_jnp = np.asarray(dens_phys_jnp)
        print(f"Training data held on the host: "
              f"{sum(a.nbytes for a in (pos_jnp, forces_jnp, val_jnp, fw_jnp, dens_jnp)) / 1e9:.2f} GB")

    # k-NN truncation diagnostic: how much of the cutoff sphere does
    # --max_neighbors actually keep? Measured on live defects only (the graph
    # excludes dead / padded senders from the selection, see build_graph_2d).
    if max_neighbors is not None:
        k = int(max_neighbors)
        rs = np.random.default_rng(0)
        fr = rs.choice(train_idx, size=min(200, n_train), replace=False)
        n_over, n_recv, kth = 0, 0, []
        vnp = np.asarray(validity)
        # v18: also the 20 densest frames (train and val), where k binds first;
        # 200 random frames almost never sample the early dense regime.
        dense = np.argsort(vnp.sum(axis=1))[-20:]
        fr = np.unique(np.concatenate([fr, dense]))
        n_in_max = 0
        for t in fr:
            live = np.where(vnp[t] > 0)[0]
            if len(live) < 2:
                continue
            P = np.asarray(positions[t, live], dtype=np.float64)
            d = P[None, :, :] - P[:, None, :]
            d -= np.round(d / box_size) * box_size
            d = np.sqrt((d ** 2).sum(-1))
            np.fill_diagonal(d, np.inf)
            n_in = (d < CUTOFF).sum(1)
            n_over += int((n_in > k).sum())
            n_recv += len(live)
            n_in_max = max(n_in_max, int(n_in.max()))
            if len(live) > k:
                kth.append(np.partition(d, k - 1, axis=1)[:, k - 1])
        kth = np.concatenate(kth) if kth else np.array([np.inf])
        print(f"k-NN graph (k={k}, cutoff {CUTOFF:g}) over {len(fr)} sampled training "
              f"frames: {100.0 * n_over / max(n_recv, 1):.1f}% of live receivers have more "
              f"than k live neighbours inside the cutoff; k-th neighbour distance "
              f"median {np.median(kth):.1f}, 5th pct {np.percentile(kth, 5):.1f} "
              f"(edges beyond it are dropped).")
        print(f"k-NN binding check: max live neighbours inside the cutoff = {n_in_max} "
              f"(k = {k}; {n_over} receivers over k, densest 20 frames included)")
    
    # Load density-dependent forces for differentiable JAX simulation
    paths_to_try = []
    if prefix:
        paths_to_try.append(os.path.join(prefix, "density_dependence_data.npz"))
        paths_to_try.append(os.path.join(prefix, "averaged_density_dependence", "averaged_density_dependence_data.npz"))
        parent = os.path.dirname(prefix.rstrip('/'))
        paths_to_try.append(os.path.join(parent, "averaged_density_dependence", "averaged_density_dependence_data.npz"))
    paths_to_try.append("workflow_outputs/averaged_density_dependence/averaged_density_dependence_data.npz")
    
    dd_rhos = None
    dd_rs = None
    dd_F = None
    for path in paths_to_try:
        if os.path.exists(path):
            print(f"Loading differentiable density-dependent forces from {path}...")
            try:
                data = np.load(path)
                dd_rhos = jnp.asarray(data['rhos'])
                dd_rs = jnp.asarray(data['rs'])
                dd_F = jnp.asarray(data['F'])
                break
            except Exception as e:
                print(f"Warning: Failed to load JAX density dependence from {path}: {e}")
    
    params, state = force_t.init(rng, pos_jnp[0], types_jnp, dens_jnp[0],
                                 zetas_jnp[0], val_jnp[0])
    print(f"Zeta value for this model: "
          f"{'per-frame (multi-zeta)' if zetas is not None else zeta_value}")
    if pretrained_path:
        import pickle
        with open(pretrained_path, "rb") as f:
            pretrained_data = pickle.load(f)
        
        pretrained_params = pretrained_data["params"]
        pretrained_state = pretrained_data["state"]
        
        # Adapt params to handle shape mismatch for node_embed (3 species vs 3 species + 1 density feature)
        adapted_params = {}
        for module_name, params_dict in params.items():
            adapted_params[module_name] = {}
            if module_name not in pretrained_params:
                print(f"Module {module_name} not found in pretrained model. Keeping initialized parameters.")
                adapted_params[module_name] = params_dict
                continue
                
            pretrained_module = pretrained_params[module_name]
            for param_name, param_val in params_dict.items():
                if param_name not in pretrained_module:
                    print(f"Parameter {module_name}/{param_name} not found in pretrained model. Keeping initialized value.")
                    adapted_params[module_name][param_name] = param_val
                    continue
                    
                pretrained_val = pretrained_module[param_name]
                if param_val.shape == pretrained_val.shape:
                    adapted_params[module_name][param_name] = pretrained_val
                else:
                    print(f"Shape mismatch for parameter {module_name}/{param_name}: "
                          f"expected {param_val.shape}, got {pretrained_val.shape} in pretrained model. Adapting...")
                    if (param_name == "w" and param_val.ndim == 2
                            and pretrained_val.ndim == 2
                            and param_val.shape[1] == pretrained_val.shape[1]
                            and param_val.shape[0] > pretrained_val.shape[0]):
                        # A Linear whose *input* dimension grew (e.g. new
                        # feature columns added to node_embed or the radial
                        # MLP). Keep pretrained weights and zero the new
                        # input rows, so the adapted model is functionally
                        # identical to the pretrained one at load time.
                        new_val = jnp.zeros_like(param_val)
                        new_val = new_val.at[:pretrained_val.shape[0], :].set(pretrained_val)
                        adapted_params[module_name][param_name] = new_val
                        print(f"  Adapted {module_name}/{param_name}: {pretrained_val.shape} -> {param_val.shape} (zero-padded new input rows)")
                    else:
                        print(f"Warning: Generic fallback for shape mismatch in {module_name}/{param_name}. Keeping initialized.")
                        adapted_params[module_name][param_name] = param_val
        params = adapted_params
        
        # Adapt state to handle shape mismatch if any
        adapted_state = {}
        for module_name, state_dict in state.items():
            adapted_state[module_name] = {}
            if module_name not in pretrained_state:
                print(f"Module {module_name} not found in pretrained state. Keeping initialized state.")
                adapted_state[module_name] = state_dict
                continue
                
            pretrained_module = pretrained_state[module_name]
            for state_name, state_val in state_dict.items():
                if state_name not in pretrained_module:
                    print(f"State {module_name}/{state_name} not found in pretrained state. Keeping initialized value.")
                    adapted_state[module_name][state_name] = state_val
                    continue
                    
                pretrained_val = pretrained_module[state_name]
                if state_val.shape == pretrained_val.shape:
                    adapted_state[module_name][state_name] = pretrained_val
                else:
                    print(f"Shape mismatch for state {module_name}/{state_name}: "
                          f"expected {state_val.shape}, got {pretrained_val.shape}. Keeping initialized.")
                    adapted_state[module_name][state_name] = state_val
        state = adapted_state
        print(f"Loaded and adapted pretrained model from {pretrained_path}")

    # ── v15: staged-fit parameter surgery ─────────────────────────────────
    def _load_params(path):
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)["params"]

    if init_baseline_from:
        # Stage B/C: take the baseline (every base_* parameter) from a Stage-A
        # fit. Shapes must match; anything missing keeps its init and is named.
        src = _load_params(init_baseline_from)
        n_copied = 0
        for mod, pd in params.items():
            for name in list(pd.keys()):
                if not name.startswith("base_"):
                    continue
                if mod in src and name in src[mod] and \
                        src[mod][name].shape == pd[name].shape:
                    params[mod][name] = jnp.asarray(src[mod][name])
                    n_copied += 1
                elif strict_baseline_init:
                    raise SystemExit(
                        f"--strict_baseline_init: {mod}/{name} missing or of a "
                        f"different shape in {init_baseline_from}")
                else:
                    print(f"WARNING: {mod}/{name} not in {init_baseline_from}; "
                          "keeping its init.")
        print(f"Baseline initialised from {init_baseline_from} "
              f"({n_copied} base_* tables copied).")

    if zero_readout:
        # The pretrained GNN was fit WITHOUT a baseline (to a synthetic
        # kappa=0.5 Yukawa law), so warm-starting it puts a full pair law in
        # the residual at step 0. Zeroing the readout vectors makes the
        # residual exactly 0 at the start while keeping the learned features.
        n_zero = 0
        for mod, pd in params.items():
            for name in list(pd.keys()):
                if name.startswith("w_readout_"):
                    params[mod][name] = jnp.zeros_like(pd[name])
                    n_zero += 1
        print(f"Zeroed {n_zero} readout vectors: GNN residual starts at 0.")

    frozen_names = set()
    if freeze_kappa is not None:
        if kappa_param != "log":
            raise ValueError("--freeze_kappa requires --kappa_param log")
        for mod, pd in params.items():
            if "base_log_kappa" in pd:
                params[mod]["base_log_kappa"] = jnp.full_like(
                    pd["base_log_kappa"], math.log(float(freeze_kappa)))
        frozen_names.add("base_log_kappa")
        print(f"kappa0 FROZEN at {float(freeze_kappa):g} (profile-likelihood point).")
    if freeze_q is not None:
        if not zeta_kappa:
            raise ValueError("--freeze_q requires --zeta_kappa")
        q_raw = MACE2D.kzexp_raw_for(freeze_q, kzexp_bounds)
        n_q = 0
        for mod, pd in params.items():
            if "base_kzexp_logit" in pd:
                params[mod]["base_kzexp_logit"] = jnp.full_like(
                    pd["base_kzexp_logit"], q_raw)
                n_q += 1
        if n_q == 0:
            raise ValueError("--freeze_q: the model has no base_kzexp_logit")
        frozen_names.add("base_kzexp_logit")
        print(f"q FROZEN at {float(freeze_q):g} (profile-likelihood point).")
    if freeze_lscale_q is not None:
        if lscale != "power":
            raise ValueError("--freeze_lscale_q requires --lscale power")
        n_q = 0
        for mod, pd in params.items():
            if "base_lscale_q" in pd:
                params[mod]["base_lscale_q"] = jnp.full_like(
                    pd["base_lscale_q"], MACE2D.lscale_q_raw_for(freeze_lscale_q))
                n_q += 1
        if n_q == 0:
            raise ValueError("--freeze_lscale_q: the model has no base_lscale_q")
        frozen_names.add("base_lscale_q")
        print(f"q_ell FROZEN at {float(freeze_lscale_q):g} "
              "(ell = (zeta/zeta_ref)^-q_ell; profile-likelihood point).")

    anchor_params = None
    if base_anchor_from and base_anchor_weight > 0.0:
        anchor_params = _load_params(base_anchor_from)
        print(f"Baseline anchored to {base_anchor_from} "
              f"(weight {base_anchor_weight:g}).")

    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"Model initialized: {n_params:,} parameters")

    # ── Optimiser ─────────────────────────────────────────────────────────
    # Adding weight decay for smoother force fields. The physics-baseline
    # parameters (base_*) are excluded from decay: they are physical
    # constants (amplitudes, screening lengths, zeta exponents), and pulling
    # them toward zero would systematically bias the recovered force law.
    # Partial trailing batches are skipped after epoch 0, so the true step
    # count is floor(n_train/batch_size) per epoch; the old +1 left the cosine
    # schedule short of its floor at the end of training.
    #
    # The decay HORIZON is lr_decay_epochs, defaulting to num_epochs (the
    # pre-2026-09 behaviour).  Sizing it to --epochs and then early-stopping is
    # what left every joint_v13 checkpoint un-annealed at near-peak LR.
    steps_per_epoch = max(1, n_train // batch_size)
    schedule, lr_total_steps, lr_warmup_steps = build_lr_schedule(
        lr, num_epochs, steps_per_epoch, lr_decay_epochs=lr_decay_epochs,
        lr_alpha=lr_alpha, lr_warmup_epochs=lr_warmup_epochs)
    print(f"LR schedule: peak {lr:g}, {steps_per_epoch} steps/epoch, "
          f"warmup {lr_warmup_steps} steps, cosine floor {lr * lr_alpha:g} "
          f"reached at step {lr_total_steps} "
          f"(epoch {lr_total_steps / steps_per_epoch:.1f} of {num_epochs})")
    if trainable not in ("all", "baseline", "gnn"):
        raise ValueError(f"trainable {trainable!r}")
    grouped_opt = (trainable != "all" or frozen_names
                   or float(baseline_lr_mult) != 1.0)
    if not grouped_opt:
        opt = optax.chain(
            optax.zero_nans(),
            optax.clip_by_global_norm(2.0),
            optax.adamw(learning_rate=schedule, weight_decay=weight_decay,
                        mask=lambda ps: hk.data_structures.map(
                            lambda m, n, v: not n.startswith("base_"), ps)),
        )
    else:
        # v15: separate optimizer groups. The baseline gets its own LR and its
        # own gradient clip (a shared global-norm clip lets GNN gradient spikes
        # throttle the ~20 physical parameters), and frozen groups get exactly
        # zero updates.
        # v18: mobility parameters that keep training in a --trainable gnn
        # stage (e.g. "exp" -> base_mob_exp), on the base optimizer group.
        mob_trainable = {f"base_mob_{x}" for x in (train_mobility_params or ())}

        def _label(m, n, v):
            is_base = n.startswith("base_")
            if n in frozen_names:
                return "frozen"
            if trainable == "gnn" and n in mob_trainable:
                return "base"
            if trainable == "baseline" and not is_base:
                return "frozen"
            if trainable == "gnn" and is_base:
                return "frozen"
            return "base" if is_base else "gnn"
        labels = hk.data_structures.map(_label, params)
        base_sched = (lambda step: schedule(step) * float(baseline_lr_mult))
        opt = optax.multi_transform({
            "gnn": optax.chain(optax.zero_nans(),
                               optax.clip_by_global_norm(2.0),
                               optax.adamw(learning_rate=schedule,
                                           weight_decay=weight_decay)),
            "base": optax.chain(optax.zero_nans(),
                                optax.clip_by_global_norm(2.0),
                                optax.adam(learning_rate=base_sched)),
            "frozen": optax.set_to_zero(),
        }, labels)
        counts = {}
        for mod, pd in labels.items():
            for n, lab in pd.items():
                counts[lab] = counts.get(lab, 0) + int(np.size(params[mod][n]))
        print(f"Grouped optimizer (trainable={trainable}, baseline lr x"
              f"{float(baseline_lr_mult):g}, frozen={sorted(frozen_names)}): "
              f"parameter counts {counts}")
    opt_state = opt.init(params)

    # ── Parameter averaging (Polyak/EMA) ──────────────────────────────────
    # Selection on raw end-of-epoch weights is a draw from the single-epoch
    # parameter jitter: joint_v13 (job 15336) saved epochs 13/35/14/10/11/23
    # of ~130 across six otherwise-equivalent replicas, and over the
    # well-supported force-table cells the median |F| equalled the
    # across-replica SD (only 9.9% of cells resolved the force above 2 SD).
    # The EMA is updated in RAW pre-sigmoid/pre-softplus space, which is the
    # space AdamW moves in; sigmoid/softplus are strictly monotone so this
    # can never flip a sign, and the Jensen gap is <=0.035*Var(raw).
    param_ema_on = float(param_ema_epochs) > 0.0
    ema_params, ema_count, ema_update, ema_decay = None, 0, None, 0.0
    if param_ema_on:
        ema_steps = max(1.0, float(param_ema_epochs) * steps_per_epoch)
        ema_decay = 1.0 - 1.0 / ema_steps
        ema_params = ema_init(params)
        ema_update = make_ema_update(ema_decay)
        print(f"Parameter EMA ON: horizon {param_ema_epochs:g} epochs "
              f"({ema_steps:.0f} steps, decay {ema_decay:.8f}). Validation, "
              f"checkpoint selection, both pkls and the force-table pass all "
              f"use the bias-corrected average.")
        if not has_val:
            print("WARNING: --param_ema_epochs with no validation split — "
                  "there is nothing to select on; the FINAL averaged weights "
                  "are saved and the reported best loss is the raw-parameter "
                  "training loss.")

    # ── Loss: species-balanced force MSE ──────────────────────────────────
    # Pre-compute species masks once (outside the loss function) to avoid
    # recomputation inside vmap+grad
    species_indices = jnp.arange(N_SPECIES)  # [0, 1, 2]
    species_masks_base = (types_jnp[None, :] == species_indices[:, None]).astype(jnp.float32)  # (S, N)

    # Huber transition point, in normalized force units.  Set at ~5 sigma so
    # it sits at the same scale as the hard 5-sigma target clip above: the
    # bulk of the (already outlier-clipped) signal — including legitimate
    # large short-range / high-concentration forces — is fit with full
    # quadratic strength, and Huber only softens the extreme tail as a final
    # safety net.  A smaller delta would wrongly down-weight real large forces.
    HUBER_DELTA = huber_delta

    def single_loss(params, state, pos, force_true, vmask, fweight, dens,
                    zeta_in, log_t, key, with_reg=True):
        (pred_forces, resid_forces), new_state = force_parts_t.apply(
            params, state, key, pos, types_jnp, dens, zeta_in, vmask, log_t,
            data_log_a(vmask))
        # Vectorized species-balanced *Huber* loss (no Python for-loop).
        # Huber is robust to any residual outliers: quadratic for small
        # residuals, linear beyond HUBER_DELTA, so a few bad samples cannot
        # dominate the gradient the way squared error does.
        err_norm = jnp.sqrt(jnp.sum(jnp.square(pred_forces - force_true), axis=-1) + 1e-12)  # (N,)
        sq_err = jnp.where(
            err_norm <= HUBER_DELTA,
            0.5 * err_norm ** 2,
            HUBER_DELTA * (err_norm - 0.5 * HUBER_DELTA),
        )  # (N,)
        # vmask gates the graph (node exists); fweight additionally gates the
        # loss (sample has a trustworthy displacement target).
        w = vmask * fweight
        sq_err = sq_err * w
        species_masks = species_masks_base * w[None, :]  # (S, N)
        species_counts = jnp.maximum(jnp.sum(species_masks, axis=1), 1.0)  # (S,)
        species_losses = jnp.sum(sq_err[None, :] * species_masks, axis=1) / species_counts  # (S,)
        loss = jnp.mean(species_losses)
        if residual_l2_weight > 0.0 and with_reg:
            # Among decompositions with the same total force, prefer the one
            # with the smallest GNN residual so the physics baseline carries
            # the load (removes the baseline-residual cancellation freedom).
            res_pen = jnp.sum(jnp.sum(jnp.square(resid_forces), axis=-1)
                              * vmask) / jnp.maximum(jnp.sum(vmask), 1.0)
            loss = loss + residual_l2_weight * res_pen
        return loss, new_state

    def baseline_param_prior(p):
        """Weak springs pulling the baseline screening constants toward their
        analytic anchors — kappa_c ~ 0.21 for the zeta=ZETA_SCALE screening
        constant, and q = 1/2 for the zeta exponent (far-field k* ~
        sqrt(zeta)).

        Returned SEPARATELY (2026-08-04) so the q spring can be switched off
        on its own. In joint_v9 the two shared one weight, and the learned q
        came out 0.50 +/- 0.01 across all pairs and replicas — i.e. it never
        left its init/prior, so the reported sqrt(zeta) screening slope was an
        assumption restated. Zeroing q_prior_weight (and varying the q init)
        is the ablation that tells whether the force data constrains q at all;
        keeping them fused would have confounded it with letting kappa0 flee,
        which is what the v5 bounds were introduced to prevent."""
        reg_k = 0.0
        reg_q = 0.0
        for mod in p.values():
            for name, v in mod.items():
                if name == "base_kappa_logit":
                    reg_k = reg_k + jnp.mean(jnp.square(
                        MACE2D.bounded_kappa(0.5 * (v + v.T)) - MACE2D.KAPPA_ANCHOR))
                elif name == "base_kappa_raw":
                    reg_k = reg_k + jnp.mean(jnp.square(
                        jax.nn.softplus(0.5 * (v + v.T)) - MACE2D.KAPPA_ANCHOR))
                elif name == "base_kzexp_logit":
                    lo_q, hi_q = (MACE2D.KZEXP_BOUNDS if kzexp_bounds is None
                                  else kzexp_bounds)
                    q_v = lo_q + (hi_q - lo_q) * jax.nn.sigmoid(0.5 * (v + v.T))
                    reg_q = reg_q + jnp.mean(jnp.square(q_v - MACE2D.KZEXP_ANCHOR))
        return reg_k, reg_q

    # ── Like-charge sign constraint (2026-07-29, v10) ─────────────────────
    # Tying the BASELINE across charge classes fixes the analytic part, but
    # the GNN residual can still flip the net pair force: v9 reports in-in
    # attraction (-0.037 +/- 0.024) while out-out and out-in — same charge
    # product — are repulsive.  Nothing in the data contradicts a repulsive
    # in-in, because an isolated in-in pair essentially never occurs (2
    # observations at r~4.4 pooled over 6 zeta x 7 seeds); the sign is set by
    # the prior, so make the prior explicit.
    #
    # Each step the model is evaluated on the SAME isolated two-body probe
    # that produces the reported force table (partner present vs moved beyond
    # the cutoff, so the node self-term cancels), and any attraction in a
    # charge-(+1)(+1) channel is penalised.  Repulsive channels contribute
    # exactly zero, so out-out / out-in are untouched and only the
    # unidentified direction is pinned.
    LIKE_PAIRS = ((0, 0), (0, 1), (1, 1))     # out-out, out-in, in-in
    if like_sign_weight > 0.0:
        # Same window as the reported force table (r = 2..16), clipped to the
        # graph cutoff: v9 runs with cutoff=50, where a 0.75*cutoff probe
        # would sit far outside the range any force table covers.
        _r_lo = max(like_sign_rmin, edge_lowr)
        _r_hi = min(like_sign_rmax, 0.9 * CUTOFF)
        if _r_hi <= _r_lo:
            raise ValueError(f"like_sign probe range empty: [{_r_lo}, {_r_hi}]")
        r_probe = jnp.asarray(np.linspace(_r_lo, _r_hi, int(like_sign_nr)),
                              dtype=jnp.float32)
        print(f"Like-charge sign penalty active (weight {like_sign_weight}): "
              f"{len(LIKE_PAIRS)} channels x {int(like_sign_nr)} radii in "
              f"[{_r_lo:.1f}, {_r_hi:.1f}]")
        probe_types = jnp.asarray(np.array(LIKE_PAIRS), dtype=jnp.int32)  # (P,2)
        n_probe = len(LIKE_PAIRS) * int(like_sign_nr)
        probe_ty = jnp.repeat(probe_types, len(r_probe), axis=0)          # (P*R,2)
        probe_r = jnp.tile(r_probe, len(LIKE_PAIRS))                      # (P*R,)
        _c = box_size / 2.0
        pos_with = jnp.stack([
            jnp.broadcast_to(jnp.array([_c, _c]), (n_probe, 2)),
            jnp.stack([_c + probe_r, jnp.full((n_probe,), _c)], axis=-1),
        ], axis=1)                                                        # (P*R,2,2)
        # "Without": partner moved half a box away, beyond the cutoff.
        pos_without = pos_with.at[:, 1, :].set(
            jnp.mod(pos_with[:, 0, :] + box_size / 2.0, box_size))
        probe_mask = jnp.ones((n_probe, 2), dtype=jnp.float32)

    def like_sign_penalty(p, s, key, zeta_scalar):
        """Hinge penalty on attraction in the like-charge channels.

        Zero whenever every charge-(+1)(+1) pair force is repulsive, so it
        only ever removes the sign freedom the data does not constrain.
        """
        if like_sign_weight <= 0.0:
            return 0.0
        # Concentrations drawn from the (normalized) training distribution so
        # the constraint holds across the c range rather than at one value —
        # but only on the nodes that actually carried a varying c during
        # training.  Under --conc_inward_only the out/saddle nodes were
        # pinned to the placeholder c=1, so feeding them a random c probes
        # the model off-distribution and the penalty would chase a
        # meaningless base_conc_gain response instead of the pair force.
        dens = jax.random.normal(key, (n_probe, 2), dtype=jnp.float32)
        if no_conc:
            dens = jnp.full_like(dens, c_placeholder)
        elif conc_inward_only:
            dens = jnp.where(probe_ty == 1, dens, c_placeholder)
        zt = jnp.full((n_probe,), zeta_scalar, dtype=jnp.float32)

        def one(pos, ty, dn, z, m):
            return force_t.apply(p, s, key, pos, ty, dn, z, m)[0]

        f_with = jax.vmap(one)(pos_with, probe_ty, dens, zt, probe_mask)
        f_without = jax.vmap(one)(pos_without, probe_ty, dens, zt, probe_mask)
        # Partner sits at +x of the measured particle 0, so repulsion pushes
        # particle 0 along -x: F_axial > 0 == repulsion (table convention).
        f_axial = -(f_with[:, 0, 0] - f_without[:, 0, 0])
        return jnp.mean(jnp.square(jax.nn.relu(-f_axial)))

    # ── Pair-probe residual penalty (v15) ─────────────────────────────────
    # residual_l2_weight penalises the per-NODE residual sum, so per-edge
    # contributions can cancel for free. This evaluates the GNN residual on
    # isolated two-body configurations — exactly what the force tables
    # probe — for all six channels and penalises it, so the pair law lives in
    # the baseline at every r and the GNN is left with many-body corrections.
    # A lone node has zero residual by equivariance (no edges -> no l=1
    # features), so no "without partner" pass is needed.
    ALL_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    if pair_residual_weight > 0.0:
        _pr_lo = max(pair_residual_rmin, edge_lowr)
        _pr_hi = min(pair_residual_rmax, CUTOFF)   # v18: was 0.9*CUTOFF (no-op for rmax 16)
        _pr_r = np.linspace(_pr_lo, _pr_hi, int(pair_residual_nr))
        pr_ty = jnp.asarray(np.repeat(np.array(ALL_PAIRS), len(_pr_r), axis=0),
                            dtype=jnp.int32)
        pr_r = jnp.asarray(np.tile(_pr_r, len(ALL_PAIRS)), dtype=jnp.float32)
        n_pr = int(pr_ty.shape[0])
        _pc = box_size / 2.0
        pr_pos = jnp.stack([
            jnp.broadcast_to(jnp.array([_pc, _pc]), (n_pr, 2)),
            jnp.stack([_pc + pr_r, jnp.full((n_pr,), _pc)], axis=-1)], axis=1)
        pr_mask = jnp.ones((n_pr, 2), dtype=jnp.float32)
        print(f"Pair-probe residual penalty ON (weight {pair_residual_weight:g}):"
              f" 6 channels x {len(_pr_r)} radii in [{_pr_lo:.1f}, {_pr_hi:.1f}]")

    def pair_residual_penalty(p, s, key, zb):
        k1, k2 = jax.random.split(key)
        dens = jax.random.normal(k1, (n_pr, 2), dtype=jnp.float32)
        if no_conc:
            dens = jnp.full_like(dens, c_placeholder)
        elif conc_inward_only:
            dens = jnp.where(pr_ty == 1, dens, c_placeholder)
        # activities drawn from the current batch, so every trained zeta is hit
        zt = zb[jax.random.randint(k2, (n_pr,), 0, zb.shape[0])]

        def one(pos, ty, dn, z, m):
            (_, resid), _ = force_parts_t.apply(p, s, key, pos, ty, dn, z, m)
            return resid

        res = jax.vmap(one)(pr_pos, pr_ty, dens, zt, pr_mask)   # (P, 2, 2)
        return jnp.mean(jnp.sum(jnp.square(res), axis=-1))

    def base_anchor_penalty(p):
        """Quadratic pull of every base_* parameter (raw space) toward the
        Stage-A fit, so a joint fine-tune (Stage C) cannot trade the baseline
        against the GNN without paying for it."""
        tot = 0.0
        for mod, pd in p.items():
            for name, v in pd.items():
                if name.startswith("base_") and mod in anchor_params \
                        and name in anchor_params[mod]:
                    tot = tot + jnp.mean(jnp.square(
                        v - jnp.asarray(anchor_params[mod][name])))
        return tot

    @jax.jit
    def train_step(params, state, opt_state, rng, pos_batch, force_batch,
                   vmask_batch, fweight_batch, dens_batch, zeta_batch, logt_batch):
        rng, key_noise, key_apply = jax.random.split(rng, 3)

        # Noise injection (denoising) for smoothness
        # Scale noise relative to typical displacements
        noise = jax.random.normal(key_noise, pos_batch.shape) * noise_scale
        pos_batch_noisy = pos_batch + noise

        keys = jax.random.split(key_apply, pos_batch.shape[0])

        # Vectorize loss over the batch dimension
        # We predict forces for NOISY positions but match to CLEAN forces
        def batch_loss_fn(p, s, pb, fb, vb, wb, db, zb, tb, kb):
            losses, new_states = jax.vmap(single_loss, in_axes=(None, None, 0, 0, 0, 0, 0, 0, 0, 0))(p, s, pb, fb, vb, wb, db, zb, tb, kb)
            state_single = jax.tree_util.tree_map(lambda x: x[0], new_states)
            loss = jnp.mean(losses)
            if kappa_prior_weight > 0.0 or q_prior_w > 0.0:
                reg_k, reg_q = baseline_param_prior(p)
                loss = loss + kappa_prior_weight * reg_k + q_prior_w * reg_q
            if like_sign_weight > 0.0:
                loss = loss + like_sign_weight * like_sign_penalty(
                    p, s, kb[0], zb[0])
            if pair_residual_weight > 0.0:
                loss = loss + pair_residual_weight * pair_residual_penalty(
                    p, s, kb[0], zb)
            if anchor_params is not None:
                loss = loss + base_anchor_weight * base_anchor_penalty(p)
            return loss, state_single

        (loss, new_state), grads = jax.value_and_grad(batch_loss_fn, has_aux=True)(
            params, state, pos_batch_noisy, force_batch, vmask_batch,
            fweight_batch, dens_batch, zeta_batch, logt_batch, keys)

        updates, new_opt = opt.update(grads, opt_state, params)
        new_params = optax.apply_updates(params, updates)
        return new_params, new_state, new_opt, loss

    # ── Validation pass (data term only, no noise, no regularizers) ───────
    _val_loss_fn = functools.partial(single_loss, with_reg=False)

    @jax.jit
    def val_step(params, state, pos_b, force_b, vmask_b, fweight_b, dens_b,
                 zeta_b, logt_b, keys):
        losses, _ = jax.vmap(
            _val_loss_fn, in_axes=(None, None, 0, 0, 0, 0, 0, 0, 0, 0))(
                params, state, pos_b, force_b, vmask_b, fweight_b, dens_b,
                zeta_b, logt_b, keys)
        return jnp.mean(losses)

    val_i = np.asarray(val_idx) if has_val else None
    val_keys = jax.random.split(jax.random.PRNGKey(7), batch_size)

    def evaluate_val(params, state, legacy=False):
        """Mean held-out force loss (same metric as training, unpenalized).

        legacy=True scores the v17-style targets instead (5-sigma clipped, no
        gross-jump drop); only available when this run changed either.
        """
        tot, nb = 0.0, 0
        for i in range(0, n_val - batch_size + 1, batch_size):
            sl = val_i[i:i + batch_size]
            if legacy:
                F_b = legacy_val[0][i:i + batch_size]
                W_b = legacy_val[1][i:i + batch_size]
            else:
                F_b, W_b = forces_jnp[sl], fw_jnp[sl]
            tot += float(val_step(
                params, state, pos_jnp[sl], F_b, val_jnp[sl],
                W_b, dens_jnp[sl], zetas_jnp[sl], logt_jnp[sl], val_keys))
            nb += 1
        return tot / max(nb, 1)

    has_legacy_val = has_val and legacy_val is not None

    if eval_from is not None:
        # v18 extra tests T4 (2026-10-21): score a finished checkpoint on EVERY
        # frame (train + held-out) with exactly the training data and metric,
        # per node, so callers can bootstrap loss differences between models
        # over (seed, zeta) units and split them by species / neighbour distance.
        import pickle
        with open(eval_from, "rb") as fh:
            ck_e = pickle.load(fh)
        p_e = ck_e["params"]
        s_e = ck_e.get("state", state)
        hp_e = ck_e.get("hyperparameters") or {}
        # v20: the model is rebuilt from THIS call's flags, so an eval on
        # other activities (e.g. the held-back zeta = 17) must repeat the
        # checkpoint's zeta grid, or ell(zeta) would be read off the wrong table.
        for k_e, v_now in (("lscale", lscale), ("lscale_ref", lscale_ref),
                           ("lscale_gauge", lscale_gauge),
                           ("lscale_zetas", None if lscale_zetas is None
                            else [float(z) for z in lscale_zetas])):
            if k_e in hp_e and hp_e[k_e] != v_now:
                raise ValueError(f"--eval_from: {k_e} of {eval_from} is {hp_e[k_e]!r}, "
                                 f"this call has {v_now!r}")
        # v20: score in the CHECKPOINT's units. The force scale and the c
        # transform above were fitted to the data loaded here; on other data
        # (zeta = 17 alone) they differ from the ones the model was trained
        # with. Identical, hence a no-op, when the eval reloads the training data.
        if "f_std" in ck_e:
            fs_e = np.asarray(ck_e["f_std"], np.float64)
            fm_e = np.asarray(ck_e.get("f_mean", np.zeros(2)), np.float64)
            phys = (np.asarray(forces_jnp, np.float64) * np.asarray(f_std)[None, None, :]
                    + np.asarray(f_mean)[None, None, :])
            forces_jnp = ((phys - fm_e[None, None, :]) / fs_e[None, None, :]).astype(np.float32)
            if np.max(np.abs(fs_e / np.asarray(f_std) - 1.0)) > 1e-6:
                print(f"[eval_only] force scale from the checkpoint {fs_e} "
                      f"(this data: {np.asarray(f_std)})")
            f_mean, f_std = fm_e, fs_e
        if "c_mean" in ck_e and not no_conc:
            cm_e, cs_e = float(ck_e["c_mean"]), float(ck_e["c_std"])
            if abs(cm_e - c_mean) > 1e-6 or abs(cs_e - c_std) > 1e-6:
                print(f"[eval_only] c transform from the checkpoint: log1p mean "
                      f"{cm_e:.4f} std {cs_e:.4f} (this data: {c_mean:.4f} {c_std:.4f})")
            c_mean, c_std = cm_e, cs_e
            c_placeholder = float((np.log1p(1.0) - c_mean) / c_std)
            dens_jnp = ((c_log - c_mean) / c_std).astype(np.float32)

        def node_err(params, state, pos, force_true, vmask, fweight, dens,
                     zeta_in, log_t, key):
            (pred_forces, _), _ = force_parts_t.apply(
                params, state, key, pos, types_jnp, dens, zeta_in, vmask, log_t,
                data_log_a(vmask))
            err_norm = jnp.sqrt(jnp.sum(jnp.square(pred_forces - force_true), axis=-1) + 1e-12)
            sq = jnp.where(err_norm <= HUBER_DELTA, 0.5 * err_norm ** 2,
                           HUBER_DELTA * (err_norm - 0.5 * HUBER_DELTA))
            return sq * vmask * fweight
        node_err_b = jax.jit(jax.vmap(
            node_err, in_axes=(None, None, 0, 0, 0, 0, 0, 0, 0, 0)))
        errs = np.zeros((n_frames, positions.shape[1]), np.float32)
        for i in range(0, n_frames, batch_size):
            sl = np.arange(i, min(i + batch_size, n_frames))
            pad = np.concatenate([sl, np.full(batch_size - len(sl), sl[-1])])
            e = node_err_b(p_e, s_e, pos_jnp[pad], forces_jnp[pad], val_jnp[pad],
                           fw_jnp[pad], dens_jnp[pad], zetas_jnp[pad], logt_jnp[pad],
                           val_keys)
            errs[sl] = np.asarray(e)[:len(sl)]
        ref_val = evaluate_val(p_e, s_e) if has_val else float("nan")
        print(f"[eval_only] {eval_from}: evaluate_val = {ref_val:.6f}")
        wts = np.asarray(fw_jnp) * np.asarray(validity)
        en0 = np.linalg.norm(np.asarray(forces_jnp), axis=-1)       # F = 0 reference
        errs0 = (np.where(en0 <= HUBER_DELTA, 0.5 * en0 ** 2,
                          HUBER_DELTA * (en0 - 0.5 * HUBER_DELTA)) * wts).astype(np.float32)
        return ("EVAL", errs, wts, ref_val, float(np.asarray(f_std).ravel()[0]), errs0)

    # ── Count loss setup ───────────────────────────────────────────────────
    cl_start_frame = start_frame
    if cl_start_frame >= 1000:
        skip = 300
        cl_start_frame = cl_start_frame // skip
        print(f"Converting count loss training start timestep {start_frame} to frame index {cl_start_frame}")

    if count_loss_enabled:
        from src.loss import defect_count_loss

        # Cap count_loss_frames so it does not exceed the total available frames (n_frames)
        max_allowed_frames = n_frames - cl_start_frame if start_frame > 0 else n_frames - 2
        if count_loss_frames > max_allowed_frames:
            old_frames = count_loss_frames
            count_loss_frames = max(1, max_allowed_frames)
            print(f"Warning: count_loss_frames ({old_frames}) exceeds maximum allowed frames ({max_allowed_frames}) given start_frame. Capping to {count_loss_frames}.")

        # Pre-compute ground-truth defect counts per frame
        gt_counts = jnp.zeros((n_frames, N_SPECIES))
        for s in range(N_SPECIES):
            gt_counts = gt_counts.at[:, s].set(
                jnp.sum(val_jnp * (types_jnp[None, :] == s).astype(jnp.float32),
                        axis=1))
        print(f"Ground-truth counts — frame 0: {gt_counts[0]}, "
              f"frame -1: {gt_counts[-1]}")

        # Separate optimizer state for the count-loss updates: sharing
        # opt_state with the force step made every count-loss update advance
        # Adam's step counter and overwrite its moments with gradients from a
        # different objective (2026-08-03).
        #
        # 2026-09-08: it must also get its own SCHEDULE view. The count stream
        # has its own Adam step counter, so reusing `opt` made it read the LR
        # schedule at step 0,1,2,... — i.e. train at peak LR for the whole run
        # however far along the main schedule was. It fires once every
        # count_loss_interval force steps, so c*interval is its true position.
        opt_count = optax.chain(
            optax.zero_nans(),
            optax.clip_by_global_norm(2.0),
            optax.adamw(
                learning_rate=lambda c: schedule(c * count_loss_interval),
                weight_decay=weight_decay,
                mask=lambda ps: hk.data_structures.map(
                    lambda m, n, v: not n.startswith("base_"), ps)),
        )
        opt_count_state = opt_count.init(params)

        diff_simulate = make_differentiable_simulate(
            force_t, types_jnp, box_size, n_species=N_SPECIES,
            dd_rhos=dd_rhos, dd_rs=dd_rs, dd_F=dd_F,
            f_mean=jnp.asarray(f_mean), f_std=jnp.asarray(f_std))

        # Adaptive λ: EMA of force loss for scale-matching
        force_loss_ema = None
        ema_alpha = 0.1  # smoothing factor

        # JIT-compiled count loss step with static slicing inside JIT
        @jax.jit
        def count_loss_grad_fn(params, state, pos_all, val_all, dens_all,
                               dens_phys_all, zeta_all, gt_all, start_frame):
            pos_start = pos_all[start_frame]
            alive_start = val_all[start_frame]
            dens_start = dens_all[start_frame]
            dens_phys_start = dens_phys_all[start_frame]
            zeta_start = zeta_all[start_frame]
            gt_window = jax.lax.dynamic_slice(
                gt_all, (start_frame, 0), (count_loss_frames, N_SPECIES))

            def loss_fn(p):
                pred_counts = diff_simulate(
                    p, state, pos_start, alive_start, dens_start,
                    dens_phys_start, zeta_start, count_loss_frames)
                return defect_count_loss(pred_counts, gt_window, N_SPECIES)

            return jax.value_and_grad(loss_fn)(params)

        print(f"Count loss enabled: interval={count_loss_interval}, "
              f"frames={count_loss_frames}")

    # ── Utility ────────────────────────────────────────────────────────────
    def format_time(seconds):
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        if hours > 0:
            return f"{hours}h {minutes}m {secs}s"
        elif minutes > 0:
            return f"{minutes}m {secs}s"
        else:
            return f"{secs}s"

    # ── Training loop ─────────────────────────────────────────────────────
    print(f"\nTraining MACE-2D for {num_epochs} epochs "
          f"(l_max={L_MAX}, corr={CORRELATION}, cutoff={CUTOFF:.1f}, zeta={zeta_value})")
    best = float("inf")
    best_params = None
    best_state = None
    best_epoch = None

    # Early stopping parameters — use EMA-smoothed loss to prevent
    # spurious patience exhaustion from single-epoch variance outliers.
    # es_ema_alpha, patience and min_delta are now arguments (all defaulting
    # to the values that used to be hard-coded here). With parameter
    # averaging on, es_ema_alpha=1.0 is the right setting: the jitter this
    # smoother existed to absorb has already been removed at the source, and
    # alpha=1.0 makes the patience test and the checkpoint test one test.
    ema_loss_es = None  # will be initialised on first epoch
    best_ema_loss = float("inf")
    patience_counter = 0
    batch_counter = 0
    epoch = -1  # so the post-loop provenance is well-defined if num_epochs == 0

    # t2000 (2026-11-24): epoch checkpoints. With GNN_EPOCH_CKPT=1 the full
    # training state is written to <model>_resume.pkl after each epoch, and a
    # new start with the same output path continues after the last saved
    # epoch. Without the variable nothing changes.
    import pickle as _pkl
    resume_path = None
    if os.environ.get("GNN_EPOCH_CKPT", "0") == "1" and ckpt_path:
        resume_path = ckpt_path.replace("_weights_only.pkl", "_resume.pkl")
        if resume_path == ckpt_path:
            resume_path = ckpt_path + ".resume.pkl"
    start_epoch = 0
    if resume_path and os.path.exists(resume_path):
        with open(resume_path, "rb") as _fh:
            _ck = _pkl.load(_fh)
        _to_dev = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
        params, state = _to_dev(_ck["params"]), _to_dev(_ck["state"])
        opt_state = _to_dev(_ck["opt_state"])
        if param_ema_on:
            ema_params, ema_count = _to_dev(_ck["ema_params"]), int(_ck["ema_count"])
        rng = jnp.asarray(_ck["rng"])
        best, best_epoch = float(_ck["best"]), _ck["best_epoch"]
        best_params = (None if _ck["best_params"] is None else _to_dev(_ck["best_params"]))
        best_state = (None if _ck["best_state"] is None else _to_dev(_ck["best_state"]))
        ema_loss_es, best_ema_loss = _ck["ema_loss_es"], float(_ck["best_ema_loss"])
        patience_counter, batch_counter = int(_ck["patience_counter"]), int(_ck["batch_counter"])
        start_epoch = int(_ck["epoch"]) + 1
        epoch = start_epoch - 1
        print(f"RESUMED from {resume_path}: {start_epoch} epoch(s) done, "
              f"best {best:.6f} (epoch {best_epoch}), batch_counter {batch_counter}")

    train_start_time = time.time()
    if has_val:
        # Where training starts from (v15). With --init_baseline_from and
        # --zero_readout this must equal the Stage-A loss on the same targets.
        print(f"Initial val loss (epoch 0, before any update): "
              f"{evaluate_val(params, state):.6f}")
        if has_legacy_val:
            print(f"Initial legacy-clipped val loss (epoch 0): "
                  f"{evaluate_val(params, state, legacy=True):.6f}")

    for epoch in range(start_epoch, num_epochs):
        epoch_start_time = time.time()
        rng, sr = jax.random.split(rng)
        # Same permutation as before; batches are gathered by index below
        # instead of materialising a full shuffled copy of every array.
        perm = np.asarray(train_idx)[np.asarray(
            jax.random.permutation(sr, n_train))]
        eloss = []
        eloss_count = []  # track count losses separately
        for i in range(0, n_train, batch_size):
            end = min(i + batch_size, n_train)
            # If the last batch is smaller than batch_size, we might get JIT recompilation.
            # For simplicity, we just skip the partial batch or use it (JAX will re-JIT).
            if end - i < batch_size and epoch > 0: continue

            rng, sr2 = jax.random.split(rng)
            b = perm[i:end]
            params, state, opt_state, loss = train_step(
                params, state, opt_state, sr2,
                pos_jnp[b], forces_jnp[b], val_jnp[b], fw_jnp[b], dens_jnp[b],
                zetas_jnp[b], logt_jnp[b])
            force_loss_val = float(loss)
            eloss.append(force_loss_val)
            batch_counter += 1
            if param_ema_on:
                ema_params = ema_update(ema_params, params)
                ema_count += 1

            # ── Count loss step (every K batches) ─────────────────────
            if count_loss_enabled and (batch_counter % count_loss_interval == 0):
                # Update force loss EMA for adaptive λ
                if force_loss_ema is None:
                    force_loss_ema = force_loss_val
                else:
                    force_loss_ema = (ema_alpha * force_loss_val +
                                     (1 - ema_alpha) * force_loss_ema)

                # Pick starting frame (either user-defined fixed frame or random)
                if start_frame > 0:
                    cl_start = jnp.array(cl_start_frame, dtype=jnp.int32)
                else:
                    rng, sr_cl = jax.random.split(rng)
                    max_start = max(1, n_frames - count_loss_frames)
                    cl_start = jax.random.randint(sr_cl, (), 0, max_start)

                c_loss_val, c_grads = count_loss_grad_fn(
                    params, state, pos_jnp, val_jnp, dens_jnp, dens_phys_jnp,
                    zetas_jnp, gt_counts, cl_start)

                c_loss_float = float(c_loss_val)

                # Adaptive λ: scale count loss gradient to a fixed *fraction*
                # (count_loss_weight) of the current force loss, so the count
                # objective steers without repeatedly overwriting force-fit
                # progress.
                if c_loss_float > 1e-10:
                    lam = count_loss_weight * force_loss_ema / (c_loss_float + 1e-10)
                else:
                    lam = 1.0

                # Scale and apply count-loss gradients
                c_grads_scaled = jax.tree_util.tree_map(
                    lambda g: g * lam, c_grads)
                c_updates, opt_count_state = opt_count.update(
                    c_grads_scaled, opt_count_state, params)
                params = optax.apply_updates(params, c_updates)
                # The average must see BOTH update streams, or it silently
                # ignores everything the count objective does to the weights.
                if param_ema_on:
                    ema_params = ema_update(ema_params, params)
                    ema_count += 1

                eloss_count.append(c_loss_float)

        avg = np.mean(eloss)
        # Held-out loss drives selection whenever a validation split exists;
        # without one this is the training loss and behaviour is unchanged.
        #
        # Selection, early stopping and every saved artefact now refer to the
        # SAME parameters. Evaluating the average costs exactly one val pass,
        # the same as before; --val_on both adds a second pass (~5% of epoch
        # wall time) that logs the raw-parameter val loss for diagnosis.
        sel_params = (ema_debias(ema_params, ema_decay, ema_count)
                      if (param_ema_on and ema_count > 0) else params)
        val_avg = evaluate_val(sel_params, state) if has_val else None
        raw_val = (evaluate_val(params, state)
                   if (has_val and param_ema_on and val_on == "both") else None)
        legacy_val_avg = (evaluate_val(sel_params, state, legacy=True)
                          if has_legacy_val else None)
        sel = val_avg if has_val else avg
        if not np.isfinite(sel):
            print(f"WARNING: non-finite selection loss at epoch {epoch + 1} "
                  f"({sel}) — this epoch cannot become the checkpoint.")

        # ── EMA-smoothed early stopping ───────────────────────────────
        # Use an exponential moving average of epoch losses to decide
        # patience.  This prevents a single anomalous low-loss epoch
        # (from batch-shuffle variance) from setting an unreachable
        # "best" that triggers premature early stopping.
        if ema_loss_es is None:
            ema_loss_es = sel
        else:
            ema_loss_es = es_ema_alpha * sel + (1 - es_ema_alpha) * ema_loss_es

        if ema_loss_es < best_ema_loss - min_delta:
            best_ema_loss = ema_loss_es
            patience_counter = 0
        else:
            patience_counter += 1

        # Checkpoint on the same scalar and the same threshold the patience
        # test uses. The old `sel < best` differed from the patience test by
        # min_delta; across all six joint_v13 replicas the smallest
        # improvement that ever set [NEW BEST] was 5.4e-5 > min_delta=1e-5,
        # so this is a no-op on every run to date.
        is_best = False
        if sel < best - min_delta:
            best = sel
            best_epoch = epoch + 1
            is_best = True
            # Save best parameters (deep copy)
            best_params = jax.tree_util.tree_map(lambda x: jnp.array(x), sel_params)
            best_state = jax.tree_util.tree_map(lambda x: jnp.array(x), state)
            
        marker = " [NEW BEST]" if is_best else ""
        
        # Calculate times
        epoch_end_time = time.time()
        epoch_time = epoch_end_time - epoch_start_time
        elapsed_total = epoch_end_time - train_start_time
        
        current_epoch = epoch + 1
        avg_epoch_time = elapsed_total / current_epoch
        remaining_epochs = num_epochs - current_epoch
        eta_seconds = avg_epoch_time * remaining_epochs
                
        eta_str = format_time(eta_seconds)
        elapsed_str = format_time(elapsed_total)
        
        count_str = ""
        if count_loss_enabled and eloss_count:
            avg_cl = np.mean(eloss_count)
            count_str = f" | Count Loss: {avg_cl:.6f}"
            
        val_str = f" | Val Loss: {val_avg:.6f}" if has_val else ""
        # NB: no new field may contain the substrings "Force Loss:" or
        # "Best Force Loss:" — scripts/compare_training_losses.py parses this
        # line with regexes anchored on them.
        rawval_str = f" | Val(raw): {raw_val:.6f}" if raw_val is not None else ""
        if legacy_val_avg is not None:
            rawval_str += f" | Val(legacy): {legacy_val_avg:.6f}"
        lr_str = f" | LR: {float(schedule(batch_counter)):.3e}"
        patience_str = f" | Patience: {patience_counter}/{patience}"

        print(f"[Train Progress] Epoch {current_epoch:4d}/{num_epochs:4d} | "
              f"Force Loss: {avg:.6f}{val_str}{rawval_str} | "
              f"Best {'Val' if has_val else 'Force'} Loss: {best:.6f}{marker} | "
              f"EMA Loss: {ema_loss_es:.6f}{count_str}{patience_str}{lr_str} | "
              f"Epoch Time: {epoch_time:.2f}s | "
              f"Elapsed: {elapsed_str} | "
              f"ETA: {eta_str}")
        if mobility_time:
            # Decoded from the SELECTED (EMA) parameters by the shared decoder.
            mob = MACE2D.decode_mobility(sel_params)
            pexp, alv, mzx = mob["p"], mob["a"], mob["m"]
            line = (f"[Mobility] Epoch {current_epoch:4d} p_s (mu ~ t^-p): "
                    f"out {pexp[0]:+.3f}  in {pexp[1]:+.3f}  sad {pexp[2]:+.3f}")
            if mob["has"]["a"]:
                line += f" | a_s {alv[0]:+.3f} {alv[1]:+.3f} {alv[2]:+.3f}"
            if mob["has"]["m"]:
                line += f" | m_s {mzx[0]:+.3f} {mzx[1]:+.3f} {mzx[2]:+.3f}"
            print(line)
        if lscale is not None:
            ls = MACE2D.decode_lscale(sel_params, lscale_hp)
            line = f"[Lscale] Epoch {current_epoch:4d} ell:"
            if ls.get("ell") is not None:
                line += " " + " ".join(f"{z:g}:{e:.3f}" for z, e in
                                       zip(ls["zetas"], ls["ell"]))
            if ls.get("q_ell") is not None:
                line += f" | q_ell {ls['q_ell']:+.4f}"
            if ls.get("sigma") is not None:
                line += f" | sigma {ls['sigma']:+.4f}"
            print(line)

        if resume_path:
            _host = lambda t: (None if t is None else jax.device_get(t))
            _ck = dict(epoch=epoch, params=_host(params), state=_host(state),
                       opt_state=_host(opt_state),
                       ema_params=_host(ema_params) if param_ema_on else None,
                       ema_count=ema_count, rng=np.asarray(rng), best=best,
                       best_epoch=best_epoch, best_params=_host(best_params),
                       best_state=_host(best_state), ema_loss_es=ema_loss_es,
                       best_ema_loss=best_ema_loss, patience_counter=patience_counter,
                       batch_counter=batch_counter)
            _tmp = resume_path + ".tmp"
            with open(_tmp, "wb") as _fh:
                _pkl.dump(_ck, _fh)
            os.replace(_tmp, resume_path)
            print(f"Epoch checkpoint written: {resume_path} (epoch {epoch + 1})", flush=True)
            _stop = os.environ.get("GNN_CKPT_STOP_AFTER")   # test only: simulate a timeout
            if _stop and epoch + 1 >= int(_stop):
                print(f"GNN_CKPT_STOP_AFTER={_stop}: exit after epoch {epoch + 1}", flush=True)
                sys.exit(3)

        if patience_counter >= patience:
            print(f"\nEarly stopping triggered: EMA loss didn't reduce by {min_delta} for {patience} epochs.")
            break

    tail = ""
    if best_epoch is not None:
        tail = (f" (epoch {best_epoch} of {epoch + 1}, "
                f"{'EMA-averaged' if param_ema_on else 'raw'} weights)")
    print(f"\nDone. Best loss: {best:.6f}{tail}")

    # Use best parameters instead of final parameters
    if best_params is None:
        # Every epoch's sel was NaN/inf, or num_epochs == 0.
        print("WARNING: no epoch ever improved on inf — falling back to the "
              "final weights. Check for NaN in the validation loss.")
        if param_ema_on and ema_count > 0:
            params = ema_debias(ema_params, ema_decay, ema_count)
    else:
        params = best_params
        state = best_state
        print("Using best-epoch parameters for inference and saving.")

    if param_ema_on and best_epoch is not None and \
            best_epoch < 2 * float(param_ema_epochs):
        print(f"WARNING: selected epoch {best_epoch} is under 2x the EMA "
              f"horizon ({param_ema_epochs:g}); the average is still dominated "
              f"by the start of training. Lower --param_ema_epochs or raise "
              f"--lr_decay_epochs.")

    # How these weights were chosen. Recorded in both pkls so a checkpoint can
    # say for itself whether it is a raw single-epoch snapshot (every run up to
    # joint_v13) or a bias-corrected average.
    selection_info = {
        "metric": "val_ema" if param_ema_on else ("val_raw" if has_val
                                                  else "train_raw"),
        "epoch": best_epoch,
        "epochs_run": epoch + 1,
        "param_ema_epochs": float(param_ema_epochs),
        "lr_decay_epochs": (num_epochs if lr_decay_epochs is None
                            else lr_decay_epochs),
        "lr_alpha": float(lr_alpha),
        "lr_warmup_epochs": float(lr_warmup_epochs),
        "es_ema_alpha": float(es_ema_alpha),
        "patience": int(patience),
        "min_delta": float(min_delta),
    }

    # Everything below here (inference, force tables, figures) can still blow up
    # -- on conc2/N=150 the post-training prediction pass OOMed on all six
    # replicas of array 14882 and threw away ~305 GPU-hours of finished
    # training. Dump the raw weights FIRST so a downstream crash costs only the
    # tables, which are cheap to regenerate from this checkpoint.
    if ckpt_path:
        try:
            import pickle
            with open(ckpt_path, "wb") as f:
                pickle.dump({"params": params, "state": state,
                             "f_mean": f_mean, "f_std": f_std,
                             "best_loss": float(best),
                             "selection": selection_info}, f)
            print(f"Wrote pre-inference weight checkpoint to {ckpt_path}")
        except Exception as e:  # never let checkpointing itself kill the run
            print(f"WARNING: could not write {ckpt_path}: {e}")

    # ── Collect force predictions (batched for GPU efficiency) ─────────────
    @jax.jit
    def predict_forces_batch(params, state, rngs, pos_batch, dens_batch, zeta_batch,
                             vmask_batch, logt_batch):
        # v18: with the time mobility the data-frame prediction carries mu_s
        # (force_parts_t passes log_t only when mobility_time is on).
        return jax.vmap(
            lambda rng, pos, dens, z, vm, lt: force_parts_t.apply(
                params, state, rng, pos, types_jnp, dens, z, vm, lt,
                data_log_a(vm))[0][0],
            in_axes=(0, 0, 0, 0, 0, 0)
        )(rngs, pos_batch, dens_batch, zeta_batch, vmask_batch, logt_batch)

    # t2000 (2026-11-26): the prediction pass over all frames needs about four
    # host copies of (n_frames x n_slots x 2) float32, about 27 GB for the t=2000
    # data, and the jobs hit the 105 GB limit here. The multi-zeta main does not
    # use trained_preds. With GNN_SKIP_PRED=1 the pass is not done.
    if os.environ.get("GNN_SKIP_PRED", "0") == "1":
        print("GNN_SKIP_PRED=1: prediction pass over the training frames is skipped.")
        return (None, params, state, f_mean, f_std, force_t, types_jnp,
                c_mean, c_std, selection_info)

    test_rngs = jax.random.split(jax.random.PRNGKey(99), n_frames)
    # A frame that only fits at batch_size during training does not suddenly fit
    # 32-wide here: the vmapped interaction gemm scales with frames x edges, so
    # the old hardcoded 32 asked for a ~4GiB single allocation on N=150 data.
    # Start from the training batch and halve on OOM rather than dying.
    PRED_BATCH = max(1, min(32, batch_size))
    while True:
        try:
            preds = []
            for i in range(0, n_frames, PRED_BATCH):
                batch_end = min(i + PRED_BATCH, n_frames)
                batch_preds = predict_forces_batch(
                    params, state,
                    test_rngs[i:batch_end], pos_jnp[i:batch_end], dens_jnp[i:batch_end],
                    zetas_jnp[i:batch_end], val_jnp[i:batch_end],
                    logt_jnp[i:batch_end])
                preds.append(np.asarray(batch_preds))   # host, not GPU
            break
        except (jax.errors.JaxRuntimeError, RuntimeError) as e:
            if PRED_BATCH == 1:
                raise
            PRED_BATCH = max(1, PRED_BATCH // 2)
            print(f"Prediction pass ran out of GPU memory ({type(e).__name__}); "
                  f"retrying at PRED_BATCH={PRED_BATCH}")
    trained_preds = np.concatenate(preds, axis=0)
    # Un-normalise
    trained_preds = trained_preds * np.asarray(f_std) + np.asarray(f_mean)

    # Print diagnostics
    pred_mag = np.linalg.norm(np.array(trained_preds), axis=-1)
    print(f"Prediction magnitudes — mean: {pred_mag.mean():.6f}, max: {pred_mag.max():.6f}")

    return (trained_preds, params, state, f_mean, f_std, force_t, types_jnp,
            c_mean, c_std, selection_info)


# ──────────────────────────────────────────────────────────────────────────────
# Analysis — 6 interaction types
# ──────────────────────────────────────────────────────────────────────────────

def analyze_forces(positions, trained_preds, types, validity, n_frames, box_size):
    """Extract binned F(r) for all 6 pair types."""
    pair_keys = [(0,0),(0,1),(0,2),(1,1),(1,2),(2,2)]
    all_dist = {k: [] for k in pair_keys}
    all_force = {k: [] for k in pair_keys}
    box = np.array([box_size, box_size])

    for t in range(0, n_frames, max(1, n_frames // 200)):
        vm = validity[t].astype(bool)
        if vm.sum() < 2: continue
        pos = positions[t]
        pred = np.array(trained_preds[t])

        diffs = pos[:, None, :] - pos[None, :, :]
        diffs = diffs - np.round(diffs / box) * box
        dists = np.linalg.norm(diffs, axis=2)
        N = pos.shape[0]
        units = diffs / (dists[:, :, None] + 1e-8)
        proj = np.sum(pred[:, None, :] * units, axis=2)

        valid_pair = vm[:, None] & vm[None, :]
        no_self = ~np.eye(N, dtype=bool)
        mask = valid_pair & no_self

        st = types[:, None].repeat(N, axis=1)
        rt = types[None, :].repeat(N, axis=0)

        for (a, b) in pair_keys:
            if a == b:
                pmask = mask & (st == a) & (rt == b)
            else:
                pmask = mask & (((st == a) & (rt == b)) | ((st == b) & (rt == a)))
            all_dist[(a,b)].append(dists[pmask])
            all_force[(a,b)].append(proj[pmask])

    # Concatenate and bin
    force_tables = {}
    for k in pair_keys:
        d = np.concatenate(all_dist[k]) if all_dist[k] else np.array([])
        f = np.concatenate(all_force[k]) if all_force[k] else np.array([])
        if len(d) == 0:
            force_tables[k] = (np.array([]), np.array([]))
            continue
        bins = np.linspace(0.5, box_size / 2, 80)
        centers = 0.5 * (bins[:-1] + bins[1:])
        idx = np.digitize(d, bins) - 1
        means = np.array([f[idx == i].mean() if (idx == i).sum() > 0 else 0.0
                          for i in range(len(bins) - 1)])
        force_tables[k] = (centers, means)

    # Plot
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=True)
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
    for ax, (k, col) in zip(axes.flat, zip(pair_keys, colors)):
        c, m = force_tables[k]
        d = np.concatenate(all_dist[k]) if all_dist[k] else np.array([])
        f = np.concatenate(all_force[k]) if all_force[k] else np.array([])
        if len(d) > 0:
            ax.scatter(d, f, alpha=0.01, s=1, c=col)
        if len(c) > 0:
            ax.plot(c, m, "k-", lw=2.5, label="Binned mean")
        ax.set_title(f"F(r) — {PAIR_NAMES[k]}")
        ax.set_xlabel("r"); ax.grid(True, alpha=0.3); ax.legend()
    axes[0, 0].set_ylabel("Learned Force")
    axes[1, 0].set_ylabel("Learned Force")
    plt.tight_layout()
    plt.savefig("learned_potential_3species.png", dpi=150)
    plt.close()
    print("Saved learned_potential_3species.png")

    # Save CSV
    rows = []
    for k in pair_keys:
        c, m = force_tables[k]
        for ci, mi in zip(c, m):
            rows.append({"pair": PAIR_NAMES[k], "r": ci, "F": mi,
                         "type_i": k[0], "type_j": k[1]})
    pd.DataFrame(rows).to_csv("learned_forces_3species.csv", index=False)
    print("Saved learned_forces_3species.csv")

    return force_tables


# ──────────────────────────────────────────────────────────────────────────────
# Simulation with learned forces
# ──────────────────────────────────────────────────────────────────────────────

def build_force_interpolators(force_tables, box_size):
    """Build interpolated F(r) functions for each pair type."""
    interps = {}
    for k, (centers, means) in force_tables.items():
        if len(centers) < 2:
            interps[k] = lambda r: np.zeros_like(r)
            continue
        f = interp1d(centers, means, kind='linear', bounds_error=False,
                     fill_value=(means[0], 0.0))
        interps[k] = f
    return interps


def load_density_dependence(prefix):
    """
    Search for density_dependence_data.npz in the prefix directory or parent directories
    to build a 2D interpolator for inward-inward (+1 inward, species 1) pair forces.
    """
    paths_to_try = []
    if prefix:
        paths_to_try.append(os.path.join(prefix, "density_dependence_data.npz"))
        paths_to_try.append(os.path.join(prefix, "averaged_density_dependence", "averaged_density_dependence_data.npz"))
        # parent of prefix
        parent = os.path.dirname(prefix.rstrip('/'))
        paths_to_try.append(os.path.join(parent, "averaged_density_dependence", "averaged_density_dependence_data.npz"))
    
    paths_to_try.append("workflow_outputs/averaged_density_dependence/averaged_density_dependence_data.npz")
    
    for path in paths_to_try:
        if os.path.exists(path):
            print(f"Loading density-dependent force data from {path}...")
            try:
                data = np.load(path)
                in_in_interp = RegularGridInterpolator(
                    (data['rhos'], data['rs']), data['F'], 
                    bounds_error=False, fill_value=0.0
                )
                return in_in_interp
            except Exception as e:
                print(f"Warning: Failed to load density dependence from {path}: {e}")
                
    print("Warning: No density_dependence_data.npz file found. Falling back to 1D force interpolators.")
    return None


def simulate_learned(positions_init, types, validity_init, force_interps,
                     n_steps, box_size, annihilation_dist=2.0, dens=None, in_in_interp=None):
    """Run overdamped dynamics with learned pair forces.

    Tracks defect counts over time including annihilation of
    opposite-charge defects (+1 with -1) when they get close.
    """
    charges = np.array([1, 1, -1])  # species 0,1 are +1, species 2 is -1

    # Initialize from first valid frame
    N = positions_init.shape[0]
    pos = positions_init.copy()
    alive = validity_init.copy().astype(bool)
    sp = types.copy()
    box = np.array([box_size, box_size])

    counts_out = np.zeros(n_steps)
    counts_in = np.zeros(n_steps)
    counts_sad = np.zeros(n_steps)
    
    # Store trajectories
    traj_pos = np.zeros((n_steps, N, 2))
    traj_pos[:] = np.nan

    for t in range(n_steps):
        # Record counts
        counts_out[t] = np.sum(alive & (sp == 0))
        counts_in[t] = np.sum(alive & (sp == 1))
        counts_sad[t] = np.sum(alive & (sp == 2))
        
        # Record trajectories
        traj_pos[t, alive] = pos[alive]

        # Compute forces on all alive particles
        alive_idx = np.where(alive)[0]
        n_alive = len(alive_idx)
        if n_alive < 2:
            # Fill rest with current counts
            counts_out[t:] = counts_out[t]
            counts_in[t:] = counts_in[t]
            counts_sad[t:] = counts_sad[t]
            break

        force = np.zeros((N, 2))
        for ii in range(n_alive):
            i = alive_idx[ii]
            for jj in range(ii + 1, n_alive):
                j = alive_idx[jj]
                dr = pos[j] - pos[i]
                dr = dr - np.round(dr / box) * box
                r = np.linalg.norm(dr)
                if r < 0.1 or r > box_size / 2:
                    continue
                unit = dr / r
                # Look up pair type (sorted)
                a, b = min(sp[i], sp[j]), max(sp[i], sp[j])
                if a == 1 and b == 1 and in_in_interp is not None and dens is not None:
                    rho = (dens[i] + dens[j]) / 2.0
                    F = float(in_in_interp([rho, r])[0])
                else:
                    F = float(force_interps[(a, b)](r))
                # Table convention: F > 0 = repulsion (see
                # analyze_forces_pair_isolation). unit points i -> j, so
                # repulsion pushes i along -unit and j along +unit.
                force[i] -= F * unit
                force[j] += F * unit

        # Update positions (overdamped: dx = F * dt, dt=1)
        pos[alive] += force[alive]
        pos[alive] = pos[alive] % box_size

        # Annihilation: opposite-charge pairs within threshold
        # +1 (species 0 or 1) can annihilate with -1 (species 2)
        plus_idx = np.where(alive & (sp < 2))[0]
        minus_idx = np.where(alive & (sp == 2))[0]
        if len(plus_idx) > 0 and len(minus_idx) > 0:
            killed_plus = set()
            killed_minus = set()
            for pi in plus_idx:
                if pi in killed_plus:
                    continue
                for mi in minus_idx:
                    if mi in killed_minus:
                        continue
                    dr = pos[pi] - pos[mi]
                    dr = dr - np.round(dr / box) * box
                    r = np.linalg.norm(dr)
                    if r < annihilation_dist:
                        killed_plus.add(pi)
                        killed_minus.add(mi)
                        break
            for k in killed_plus | killed_minus:
                alive[k] = False

    return counts_out, counts_in, counts_sad, traj_pos


def verify_simulation(positions, types, validity, force_tables, n_frames, box_size,
                      start_frame=0, sim_steps=None, prefix=""):
    """Compare defect counts: real data vs simulation with learned forces."""
    interps = build_force_interpolators(force_tables, box_size)

    # Convert start_frame if it is MD timestep
    if start_frame >= 1000:
        skip = 300
        start_frame = start_frame // skip
        print(f"Converting verify_simulation start timestep {start_frame*skip} to frame index {start_frame}")
    
    start_frame = max(0, min(start_frame, n_frames - 2))
    
    if sim_steps is None:
        sim_steps = min(n_frames - start_frame, 378)
    else:
        sim_steps = min(sim_steps, n_frames - start_frame)

    # Real defect counts per species over time (sliced window)
    real_out = np.sum(validity * (types[None, :] == 0), axis=1)
    real_in = np.sum(validity * (types[None, :] == 1), axis=1)
    real_sad = np.sum(validity * (types[None, :] == 2), axis=1)

    real_out_window = real_out[start_frame : start_frame + sim_steps]
    real_in_window = real_in[start_frame : start_frame + sim_steps]
    real_sad_window = real_sad[start_frame : start_frame + sim_steps]

    # Pre-calculate densities
    density_np = compute_density(positions, types, validity, box_size)
    dens0 = density_np[start_frame]
    
    # Load density-dependent forces
    in_in_interp = load_density_dependence(prefix)

    # Simulate from starting frame
    sim_out, sim_in, sim_sad, traj_pos = simulate_learned(
        positions[start_frame], types, validity[start_frame], interps,
        n_steps=sim_steps, box_size=box_size, annihilation_dist=2.5,
        dens=dens0, in_in_interp=in_in_interp)
        
    # Plot trajectories
    plt.figure(figsize=(8, 8))
    colors = {0: "red", 1: "blue", 2: "green"}
    for i in range(traj_pos.shape[1]):
        valid_t = ~np.isnan(traj_pos[:, i, 0])
        if np.any(valid_t):
            plt.plot(traj_pos[valid_t, i, 0], traj_pos[valid_t, i, 1], 
                     color=colors[types[i]], alpha=0.5, lw=1)
            plt.scatter(traj_pos[0, i, 0], traj_pos[0, i, 1], 
                       color=colors[types[i]], s=20, edgecolors='k')
            
    plt.title(f"Simulated Trajectories (Start Frame {start_frame})")
    plt.xlim(0, box_size)
    plt.ylim(0, box_size)
    import sys
    traj_name = "learned_trajectories.png"
    for arg in sys.argv:
        if arg.endswith('.csv'):
            traj_name = arg.replace('learned_forces', 'learned_trajectories').replace('.csv', '.png')
    plt.savefig(traj_name, dpi=150)
    plt.close()
    print(f"Saved {traj_name}")

    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    t_real = np.arange(start_frame, start_frame + sim_steps)
    t_sim = np.arange(start_frame, start_frame + sim_steps)

    # Per-species
    for ax, (label, real, sim, color) in zip(axes.flat[:3], [
        ("+1 outward", real_out_window, sim_out, "red"),
        ("+1 inward", real_in_window, sim_in, "blue"),
        ("-1 saddle", real_sad_window, sim_sad, "green"),
    ]):
        ax.plot(t_real, real, color=color, lw=1.5, label=f"Real")
        ax.plot(t_sim, sim, color=color, lw=1.5, ls="--", label=f"Simulated")
        ax.set_title(f"Defect count — {label}")
        ax.set_xlabel("Frame"); ax.set_ylabel("Count")
        ax.legend(); ax.grid(True, alpha=0.3)

    # Total
    ax = axes[1, 1]
    ax.plot(t_real, real_out_window + real_in_window + real_sad_window, "k-", lw=1.5, label="Real total")
    ax.plot(t_sim, sim_out + sim_in + sim_sad, "k--", lw=1.5, label="Sim total")
    ax.set_title("Total defect count")
    ax.set_xlabel("Frame"); ax.set_ylabel("Count")
    ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout()
    import sys
    plot_name = "defect_count_verification_3species.png"
    for arg in sys.argv:
        if arg.endswith('.csv'):
            plot_name = arg.replace('learned_forces', 'defect_count_verification').replace('.csv', '.png')
    plt.savefig(plot_name, dpi=150)
    plt.close()
    print(f"Saved {plot_name}")

    # Quantitative agreement metrics (shared with validate_force_field.py)
    from src.metrics import count_match_metrics, print_count_metrics, save_count_metrics
    gt_counts = np.stack([real_out_window, real_in_window, real_sad_window], axis=1)
    sim_counts = np.stack([sim_out, sim_in, sim_sad], axis=1)
    metrics = count_match_metrics(gt_counts, sim_counts)
    print_count_metrics(metrics, header="Verification: defect-count agreement")
    metrics_path = plot_name.replace(".png", "_metrics.json")
    save_count_metrics(metrics, metrics_path)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_trajectories", type=str, default="", help="Path to input trajectories CSV (used for prefix)")
    parser.add_argument("--pretrained_model", type=str, default=None, help="Path to pretrained model pickle file")
    parser.add_argument("--output_csv", type=str, default="learned_forces_3species.csv", help="Output CSV path for learned forces")
    parser.add_argument("--output_model", type=str, default="trained_gnn.pkl", help="Output model pickle path")
    parser.add_argument("--box_size", type=float, default=64.0, help="Simulation box size")
    parser.add_argument("--epochs", type=int, default=1500, help="Number of training epochs")
    parser.add_argument("--zeta", type=float, default=None, help="Activity parameter zeta (passed to model as input feature)")
    # Count loss arguments
    parser.add_argument("--count_loss", action="store_true", default=False,
                        help="Enable auxiliary defect-count trajectory loss")
    parser.add_argument("--count_loss_interval", type=int, default=50,
                        help="Number of batches between count-loss evaluations")
    parser.add_argument("--count_loss_frames", type=int, default=30,
                        help="Number of forward-simulation frames for count loss")
    # Smoothness & customized validation arguments
    parser.add_argument("--weight_decay", type=float, default=1e-3, help="Weight decay for model smoothness")
    parser.add_argument("--noise_scale", type=float, default=0.05, help="Noise injection scale for trajectory smoothness")
    parser.add_argument("--start_frame", type=int, default=0, help="Start frame index for validation/verification simulation")
    parser.add_argument("--sim_steps", type=int, default=None, help="Number of simulation steps/frames for validation simulation")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for GNN training")
    parser.add_argument("--cutoff", type=float, default=None, help="GNN interaction cutoff radius")
    parser.add_argument("--max_neighbors", type=int, default=None,
                        help="If set, use a k-nearest-neighbor graph (O(N*k)) instead of the "
                             "full O(N^2) graph. Speeds up large-N runs. Default: full graph.")
    # Model hyperparameters (recorded in the output pickle so downstream
    # loaders rebuild the exact architecture)
    parser.add_argument("--l_max", type=int, default=2, help="Max circular-harmonic order")
    parser.add_argument("--hidden_channels", type=int, default=16, help="Channels per irrep")
    parser.add_argument("--n_radial", type=int, default=8, help="Bessel radial basis size")
    parser.add_argument("--correlation", type=int, default=2, help="Body-order of symmetric contraction")
    parser.add_argument("--n_interactions", type=int, default=2, help="Number of MACE layers")
    parser.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate (cosine decay)")
    parser.add_argument("--lr_decay_epochs", type=float, default=None,
                        help="Epochs over which the cosine LR decays to its floor. "
                             "Default: --epochs (unchanged behaviour). Set this to the "
                             "number of epochs you actually expect to run: sizing the "
                             "horizon to --epochs and then early-stopping leaves the "
                             "saved weights un-annealed at near-peak LR (joint_v13).")
    parser.add_argument("--lr_alpha", type=float, default=0.0,
                        help="Cosine floor as a fraction of --lr. Default 0.0 "
                             "(unchanged). A small floor (0.02) keeps a run that "
                             "outlives its horizon from sitting at exactly LR=0.")
    parser.add_argument("--lr_warmup_epochs", type=float, default=0.0,
                        help="Linear LR warmup from 0 to --lr, in epochs. Default 0 "
                             "(unchanged). Must be < --lr_decay_epochs.")
    parser.add_argument("--param_ema_epochs", type=float, default=0.0,
                        help="Horizon, in epochs, of the bias-corrected EMA of the "
                             "weights. 0 disables it (unchanged behaviour). When >0, "
                             "validation, checkpoint selection, both pkls and the "
                             "force tables all use the averaged weights.")
    parser.add_argument("--val_on", choices=["ema", "both"], default="ema",
                        help="With --param_ema_epochs>0: 'ema' costs exactly one val "
                             "pass per epoch (same as today); 'both' adds a second "
                             "pass (~5%% of epoch time) that logs the raw-parameter "
                             "val loss for diagnosis. No effect when the EMA is off.")
    parser.add_argument("--es_ema_alpha", type=float, default=0.1,
                        help="EMA smoothing of the per-epoch selection loss used by "
                             "the patience test. Default 0.1 (unchanged). Set to 1.0 "
                             "together with --param_ema_epochs: the jitter this "
                             "smoother absorbs is already removed at the source, and "
                             "1.0 makes the patience and checkpoint tests identical.")
    parser.add_argument("--patience", type=int, default=100,
                        help="Epochs without a --min_delta improvement before early "
                             "stopping. Default 100 (unchanged) — at ~1810 s/epoch "
                             "that is 50 GPU-hours per replica of tail.")
    parser.add_argument("--min_delta", type=float, default=1e-5,
                        help="Improvement threshold for both the patience test and "
                             "the checkpoint test. Default 1e-5 (unchanged).")
    parser.add_argument("--huber_delta", type=float, default=5.0, help="Huber transition point (normalized units)")
    parser.add_argument("--count_loss_weight", type=float, default=0.3,
                        help="Count-loss gradient magnitude as a fraction of the force loss")
    parser.add_argument("--train_seed", type=int, default=42,
                        help="RNG seed for model init, batch shuffling and noise injection. "
                             "Vary it to train independent replicas on the same data.")
    # Physics-informed baseline
    parser.add_argument("--physics_baseline", action="store_true", default=False,
                        help="Add a learnable Yukawa pair-force baseline with fixed "
                             "interaction signs (opposite topological charges attract: "
                             "out-sad, in-sad; like charges repel: out-out, out-in, "
                             "in-in, sad-sad) under the GNN residual. Guarantees "
                             "1/r-type asymptotics at short range where trajectory "
                             "data is absent.")
    parser.add_argument("--residual_lowr", type=float, default=0.0,
                        help="If >0, smoothly fade the GNN message-passing edges below "
                             "this distance so the residual cannot express unsupported "
                             "sub-annihilation-radius pair forces; the physics baseline "
                             "dominates there. Typical value: the annihilation radius "
                             "(~2.5). 0 disables.")
    parser.add_argument("--edge_lowr", type=float, default=0.0,
                        help="If >0, fade ALL edges (physics baseline included) to zero "
                             "below this distance (zero below half of it). Protects the "
                             "~1/r^2 baseline kernel from unresolvable near-coincident "
                             "detections (duplicate-track artifact, 2026-07-15). "
                             "Typical value: 1.0. 0 disables.")
    parser.add_argument("--bounded_baseline", action="store_true", default=False,
                        help="Sigmoid-bound the baseline screening constant kappa to "
                             "[0.05, 1.0] and the zeta exponent to [0, 2] instead of "
                             "unbounded softplus/linear, so the baseline stays a "
                             "physical Yukawa and cannot flee to unscreened (kappa~0) "
                             "or dead (kappa>1) corners.")
    parser.add_argument("--zeta_kappa", action="store_true", default=False,
                        help="Let the baseline screening constant depend on activity, "
                             "kappa_ab(zeta) = kappa0_ab * (zeta/20)^q_ab with q_ab in "
                             "[0, 1] initialized at the analytic far-field exponent 1/2 "
                             "(k* ~ sqrt(zeta)). Without this the baseline range is "
                             "zeta-independent and only its amplitude can grow with "
                             "activity, so 'screens faster at higher zeta' is not "
                             "representable and is left to the GNN residual (v8 learned "
                             "it backwards). --kappa_prior_weight also anchors q to 1/2.")
    # Charge-consistency constraints (2026-07-29, v10). Both default to the
    # v9 behaviour, so existing v5-v9 command lines reproduce exactly.
    parser.add_argument("--tie_baseline", type=str, default="none",
                        choices=list(MACE2D.TIE_MODES),
                        help="Tie the Yukawa baseline parameters (amplitude, "
                             "kappa, zeta exponents, conc gain) across pairs "
                             "with the same charge product. 'aster' ties "
                             "{out-out, out-in, in-in} so the structurally "
                             "unidentifiable in-in channel inherits its "
                             "radial law from the two well-determined "
                             "like-charge channels; 'like' additionally ties "
                             "sad-sad in and ties the two opposite-charge "
                             "pairs together; 'charge' leaves only the "
                             "charge-product sign as pair dependence. "
                             "Default 'none' = v9 per-pair tables.")
    parser.add_argument("--like_sign_weight", type=float, default=0.0,
                        help="Weight of a hinge penalty on ATTRACTION in the "
                             "charge-(+1)(+1) channels (out-out, out-in, "
                             "in-in), evaluated each step on the same "
                             "isolated two-body probe that produces the "
                             "reported force table. Zero when those channels "
                             "are already repulsive, so it constrains only "
                             "the direction the data leaves free (an "
                             "isolated in-in pair essentially never occurs: "
                             "2 observations at r~4.4 across 6 zeta x 7 "
                             "seeds). Try 0.05-0.2; 0 disables (v9).")
    parser.add_argument("--like_sign_rmin", type=float, default=2.0,
                        help="Smallest probe separation for the like-charge "
                             "sign penalty (raised to edge_lowr if larger), "
                             "keeping the 1/r^2 baseline blow-up out of it.")
    parser.add_argument("--like_sign_rmax", type=float, default=16.0,
                        help="Largest probe separation for the like-charge "
                             "sign penalty (clipped to 0.9*cutoff). Defaults "
                             "to the r range the force tables report.")
    parser.add_argument("--like_sign_nr", type=int, default=8,
                        help="Number of probe radii for the sign penalty, "
                             "spanning [like_sign_rmin, like_sign_rmax].")
    parser.add_argument("--kappa_prior_weight", type=float, default=0.0,
                        help="Weight of a weak quadratic prior pulling the baseline "
                             "kappa toward the analytic anchor 0.21. Resolves the "
                             "baseline/residual split where force data are "
                             "uninformative. 0 disables; typical 0.02.")
    parser.add_argument("--residual_l2_weight", type=float, default=0.0,
                        help="Weight of an L2 penalty on the GNN residual force so the "
                             "physics baseline explains as much as possible and "
                             "baseline-residual cancellation is suppressed. "
                             "0 disables; typical 0.01.")
    parser.add_argument("--no_conc", action="store_true", default=False,
                        help="Disable the concentration field entirely: every "
                             "node is pinned to the placeholder c=1 (normalized "
                             "to 0), so all c pathways (node embedding, edge "
                             "conditioning, baseline conc gain) are inert and "
                             "the model learns F(r; zeta) from defect "
                             "trajectories alone. Parameter shapes are "
                             "unchanged, so conc-pretrained pickles "
                             "(e.g. pretrained_gnn2_conc_v2.pkl) still "
                             "warm-start cleanly.")
    parser.add_argument("--conc_inward_only", action="store_true", default=False,
                        help="Restrict the concentration input to +1 inward defects: "
                             "out/saddle nodes get the constant placeholder c=1, so the "
                             "model can only express c-dependence for pairs involving an "
                             "inward defect (in-in, out-in, in-sad); all other pairs "
                             "reduce to F(r; zeta). The pair-isolation tables then sweep "
                             "c on the inward member(s) only. Physically motivated: only "
                             "inward asters accumulate a concentration halo in the PDE.")
    parser.add_argument("--probe_c_vals", type=float, nargs="+", default=None,
                        help="Override the concentration grid used by the final "
                             "pair-isolation probe (inward-involving pairs only, i.e. "
                             "with --conc_inward_only). Default grid: 1 2 3.5 5 8. "
                             "Training is unaffected; this only selects which c values "
                             "appear in the output force tables.")
    parser.add_argument("--baseline_form", type=str, default="yukawa3d",
                        choices=list(MACE2D.BASELINE_FORMS),
                        help="Radial form of the physics baseline. "
                             "'yukawa3d' (default, v5-v10) is the THREE-"
                             "dimensional Yukawa force e^-kr(1+kr)/r^2, which "
                             "goes as 1/r^2 at short range. "
                             "'elastic_screened' (v11) replaces it with the "
                             "two channels the linearized theory predicts: an "
                             "unscreened, zeta- and c-independent elastic 2D "
                             "Coulomb term B/r, plus a concentration-mediated "
                             "term A(zeta,c)*k*K1(k r) that is the gradient of "
                             "a 2D screened field (analytic_anchor P3). In "
                             "joint_v9 the 3D kernel carried only 0-28%% of the "
                             "learned pair force, leaving the physics to the "
                             "low-r-suppressed GNN residual.")
    parser.add_argument("--kappa_init", type=float, default=None,
                        help="Initial kappa0 in cells^-1, clamped inside "
                             "KAPPA_BOUNDS. Default None = the analytic anchor "
                             "0.21. Every run up to v12 started EVERY channel "
                             "there and also sprang it back with "
                             "--kappa_prior_weight, and every channel in every "
                             "replica finished at 0.187-0.233 -- so the "
                             "absolute screening length was an assumption "
                             "restated, not a measurement. Vary this across "
                             "replicas together with --kappa_prior_weight 0 to "
                             "find out whether the force data constrains it. "
                             "Useful span: 0.2 (= 1/ell_c, the concentration "
                             "cloud) to 0.9 (= the theory's sqrt(zeta c)/5 at "
                             "zeta=20, c=1).")
    parser.add_argument("--kzexp_init", type=float, default=None,
                        help="Initial value of the screening zeta-exponent q "
                             "(kappa_eff = kappa0*(zeta/20)^q), clamped to "
                             "[0.02, 0.98]. Default None = the analytic "
                             "sqrt(zeta) anchor 1/2, i.e. v9-v11. Vary it "
                             "together with --q_prior_weight 0 to test whether "
                             "the data constrains q at all: in joint_v9 the "
                             "learned q was 0.50 +/- 0.01 over every pair and "
                             "replica, so the reported sqrt(zeta) screening "
                             "slope was the initialization, not a measurement.")
    parser.add_argument("--q_prior_weight", type=float, default=None,
                        help="Weight of the prior pulling q toward 1/2, "
                             "separately from --kappa_prior_weight (which "
                             "keeps anchoring kappa0 to 0.21). Default None = "
                             "ride kappa_prior_weight, reproducing v5-v11. "
                             "Set 0 to leave q entirely to the data.")
    parser.add_argument("--conc_kappa", action="store_true", default=False,
                        help="Let the baseline screening depend on the pair's "
                             "mean concentration, kappa_ab(zeta, c) = kappa0_ab "
                             "* (zeta/Z)^q * (c_bar)^p_c with p_c in [0, 1] "
                             "initialized at the analytic sqrt(c) exponent 1/2. "
                             "Without this the screening range has no explicit "
                             "concentration dependence and the c ~ kappa^2 "
                             "prediction is left to the GNN residual or "
                             "absorbed into the amplitude gain. (v12)")
    parser.add_argument("--kcexp_init", type=float, default=None,
                        help="Initial value of the screening conc-exponent p_c "
                             "(kappa_eff *= (c_bar)^p_c), clamped to [0.02, "
                             "0.98]. Default None = the analytic sqrt(c) anchor "
                             "1/2. Vary together with a zero prior to test "
                             "identifiability.")
    parser.add_argument("--conc_ref_center", action="store_true", default=False,
                        help="Center the baseline's concentration factor on "
                             "the placeholder c=1, i.e. use "
                             "exp(gain*((c_i-c_ref)+(c_j-c_ref))) instead of "
                             "exp(gain*(c_i+c_j)). Under --conc_inward_only "
                             "the placeholder normalizes to about -2.27, not "
                             "0, so without this the factor is a constant "
                             "exp(-4.55*gain) for pairs with no concentration "
                             "input at all — a free amplitude knob degenerate "
                             "with the amplitude itself, which in joint_v9 ran "
                             "into the +-3 clip (zero gradient) for out-out "
                             "and sad-sad in every replica.")
    parser.add_argument("--probe_mask_isolation", action="store_true", default=False,
                        help="In the final pair-isolation tables, remove the "
                             "partner with node_mask=0 instead of teleporting "
                             "it half a box away. The teleport leaves 2-hop "
                             "message-passing paths back onto the measured "
                             "particle (cutoff 50 in a box of 100) and moves "
                             "the partner into a region the background "
                             "exclusion never covered, biasing every reported "
                             "force table.")
    # Joint multi-zeta training
    parser.add_argument("--val_data_dirs", type=str, nargs="+", default=None,
                        help="Held-out datasets in the same 'path=zeta[=start]' "
                             "form as --data_dirs. They are excluded from the "
                             "gradient AND from every normalization statistic, "
                             "scored once per epoch, and drive checkpoint "
                             "selection and early stopping. Without this, "
                             "'best' means best TRAINING loss and nothing in "
                             "the force regression is out of sample.")
    parser.add_argument("--data_dirs", type=str, nargs="+", default=None,
                        help="Joint multi-zeta training: list of 'path=zeta' dataset specs. "
                             "Overrides --input_trajectories/--zeta; per-frame zeta becomes a "
                             "varying model feature so the model learns F(r, c; zeta).")
    parser.add_argument("--smoothing_window", type=int, default=5,
                        help="Rolling-average window for trajectory smoothing before the "
                             "displacement targets are computed. Use 1 to disable — smoothing "
                             "suppresses real fast motion along with detection noise, so for "
                             "clean (e.g. synthetic) trajectories it corrupts the targets.")
    parser.add_argument("--smoothing_mode", choices=("masked", "symmetric"),
                        default="masked",
                        help="masked (legacy): validity-masked rolling mean, "
                             "which is one-sided next to a death/birth and "
                             "halves the last two displacement targets before "
                             "every annihilation. symmetric (v15): the window "
                             "shrinks symmetrically near a validity gap so it "
                             "stays centred on the frame.")
    # ── v15: kappa identifiability (all defaults reproduce v14) ──────────
    g15 = parser.add_argument_group("v15 kappa identifiability")
    g15.add_argument("--kappa_param", choices=list(MACE2D.KAPPA_PARAMS),
                     default="sigmoid",
                     help="log: kappa0 = exp(base_log_kappa) with soft walls at "
                          "KAPPA_LOG_BOUNDS (0.02, 6) instead of the sigmoid "
                          "[0.05, 1] window and the hard kappa_eff clip at 4.")
    g15.add_argument("--tie_kappa", choices=list(MACE2D.TIE_KAPPA_MODES),
                     default="none",
                     help="all: one kappa0, q and p_c shared by every channel "
                          "(the screening length belongs to the c field); "
                          "amplitudes stay per pair.")
    g15.add_argument("--elastic_fixed", type=float, default=None,
                     help="elastic_screened only: pin B (normalized units) "
                          "instead of learning it.")
    g15.add_argument("--no_conc_gain", action="store_true", default=False,
                     help="Freeze the exp(g*dc) amplitude c-factor at 1, so c "
                          "acts only through kappa(c).")
    g15.add_argument("--residual_lowr_start", type=float, default=0.0,
                     help="GNN residual ramp is 0 below this r and 1 above "
                          "--residual_lowr (smoothstep in between).")
    g15.add_argument("--residual_scale", type=float, default=1.0,
                     help="Multiplies the GNN residual; 0 = baseline-only "
                          "model (Stage A; message passing skipped).")
    g15.add_argument("--baseline_env_start", type=float, default=None,
                     help="Apply the baseline cutoff envelope only on "
                          "[this, cutoff]. Default: legacy envelope over "
                          "[0, cutoff], which is 0.81 at r=16 for cutoff 50.")
    g17 = parser.add_argument_group("v17 time-drifting mobility")
    g17.add_argument("--mobility_time", action="store_true", default=False,
                     help="Multiply the predicted displacement of species s at "
                          "frame time t by mu_s(t) = (t / t_ref)^-p_s with p_s "
                          "learnable (base_mob_exp: trained with the baseline, "
                          "frozen under --trainable gnn). Probes and force "
                          "tables are evaluated at t_ref (mu = 1). Needs "
                          "--data_dirs (path=zeta=start_index specs).")
    g17.add_argument("--mobility_t_ref", type=float, default=100.0,
                     help="Reference time at which mu_s = 1 (the force tables' time).")
    g17.add_argument("--frame_t0", type=float, default=0.6,
                     help="Time of stored frame 0 (conc_dx01: frame id 600 x 1e-3).")
    g17.add_argument("--frame_dt", type=float, default=0.3,
                     help="Time between stored frames (conc_dx01: 300 steps x 1e-3).")
    g18 = parser.add_argument_group("v18 review fixes (all default to v17 behaviour)")
    g18.add_argument("--gnn_env_start", type=float, default=None,
                     help="Multiply the GNN radial weights by the quintic envelope on "
                          "[this, cutoff], so the residual is continuous at the cutoff "
                          "(v17: a hard step). Default: no envelope.")
    g18.add_argument("--zexp_bounds", type=float, nargs=2, default=None,
                     metavar=("LO", "HI"),
                     help="Window of the amplitude zeta exponent p_ab (default 0 2). "
                          "Initialised at p=1 either way.")
    g18.add_argument("--kzexp_bounds", type=float, nargs=2, default=None,
                     metavar=("LO", "HI"),
                     help="Window of the screening zeta exponent q, kappa_eff = "
                          "kappa0*(zeta/20)^q, lambda ~ zeta^-q (default 0 1). "
                          "v18 Stage A ends on the q=0 wall; widen (e.g. -1 2) to "
                          "see whether the data want q<0. Initialised at q=1/2 "
                          "when the window contains it.")
    g18.add_argument("--mobility_level", action="store_true", default=False,
                     help="Per-species mobility level a_s (base_mob_lvl, mean-zero "
                          "gauge). Needs --mobility_time.")
    g18.add_argument("--mobility_zeta", action="store_true", default=False,
                     help="Per-species mobility zeta power m_s (base_mob_zexp, "
                          "mean-zero gauge). Needs --mobility_time.")
    g18.add_argument("--train_mobility_params", nargs="*", default=[],
                     choices=["exp", "lvl", "zexp"],
                     help="Mobility parameters that keep training under --trainable "
                          "gnn (exp = base_mob_exp = p_s).")
    g18.add_argument("--strict_baseline_init", action="store_true", default=False,
                     help="With --init_baseline_from: error on any missing base_* "
                          "and on any architecture mismatch with the source pkl.")
    g18.add_argument("--target_clip", choices=["global", "none"], default="global",
                     help="global (v17): 5-sigma clip of the target vectors. none: no "
                          "clip (Huber + --gross_jump handle robustness); a "
                          "legacy-clipped val loss is logged for comparison.")
    g18.add_argument("--gross_jump", type=float, default=None,
                     help="Weight 0 for targets with |F| above this (cells/frame): "
                          "tracking glitches. Applied after the normalisation stats.")
    g18.add_argument("--probe_rmax", type=float, default=16.0,
                     help="Largest r of the pair-isolation tables. The legacy 50-point "
                          "grid on [2,16] is kept and extended with the same spacing.")
    g18.add_argument("--sign_amp", type=float, default=None,
                     help="v19: amplitude (normalized force units) of the "
                          "parameter-free --baseline_form sign term "
                          "s_ab * sign_amp / r. Required for that form; 0 = no baseline.")
    g20 = parser.add_argument_group(
        "v20 length rescaling (joint_v20_lscale; all default to v19 behaviour)")
    g20.add_argument("--radial_basis", choices=("bessel", "logrbf"), default="bessel",
                     help="logrbf: --n_radial Gaussians uniform in ln(r/ell) "
                          "(needs --gnn_env_start; the truncation stays in physical r).")
    g20.add_argument("--logrbf_range", type=float, nargs=2, default=None,
                     metavar=("LO", "HI"),
                     help="ln s window of the log-RBFs. Default: ln(max(edge_lowr/2, "
                          "0.25)) - B .. ln(cutoff) + B, B = --lscale_logbound "
                          "(+1 with --lscale_density; 0 without --lscale).")
    g20.add_argument("--no_zeta_node_input", action="store_true", default=False,
                     help="Drop zeta from the node embedding: zeta then reaches the "
                          "model only through ell(zeta), A_s(zeta) and the mobility.")
    g20.add_argument("--lscale", choices=("table", "power"), default=None,
                     help="GNN radial basis sees s = r/ell(zeta). table: free ln ell "
                          "per training zeta; power: ell = (zeta/zeta_ref)^-q_ell.")
    g20.add_argument("--lscale_zetas", type=float, nargs="+", default=None,
                     help="zeta grid of the ell / amplitude tables. Default: the "
                          "training activities. Pass it explicitly with --eval_from "
                          "on other activities.")
    g20.add_argument("--lscale_ref", type=float, default=20.0,
                     help="Gauge activity: ell(zeta_ref) = 1, A_s(zeta_ref) = 1.")
    g20.add_argument("--lscale_logbound", type=float, default=math.log(4.0),
                     help="table mode: |ln ell| < this (B tanh(raw/B)).")
    g20.add_argument("--lscale_init_q", type=float, default=0.0,
                     help="Initial ell = (zeta/zeta_ref)^-q (table: per entry; "
                          "power: q_ell). 0 = ell 1 everywhere.")
    g20.add_argument("--lscale_density", action="store_true", default=False,
                     help="ell_eff = ell(zeta) (a/a_ref)^sigma, a = box/sqrt(N_alive) "
                          "of the frame, sigma learned in [-1, 1.5].")
    g20.add_argument("--lscale_a_ref", type=float, default=10.0,
                     help="Reference spacing a_ref (cells) of --lscale_density; the "
                          "force tables are evaluated at a = a_ref.")
    g20.add_argument("--lscale_gauge", choices=("ref", "mean"), default="ref",
                     help="ref (v20): the zeta_ref entry of the ell / amplitude tables "
                          "is pinned. mean (v20b): their mean over zeta > 0 is 0, no "
                          "pinned entry (the v20 pin trapped the theory-init run). "
                          "ell is reported relative to zeta_ref either way.")
    g20.add_argument("--two_body", action="store_true", default=False,
                     help="Strictly two-body model (results/pairwise_test): needs "
                          "--n_interactions 1 --correlation 1; the readout gate sees "
                          "only the receiver's own embedding (central pair forces).")
    g20.add_argument("--radial_hidden", type=int, default=None,
                     help="Hidden width of the radial MLP (results/capacity_test); "
                          "default = --hidden_channels.")
    g20.add_argument("--charge_sign_beta", type=float, default=None,
                     help="Two-body only (results/tb_fit_gap/sign_test): enforce the charge sign "
                          "law on every pair term, like charges repel, opposite attract; the "
                          "value is beta of s softplus(beta s g) / beta (floor ln2 / beta in output "
                          "force units). Default off.")
    g20.add_argument("--distill_from", type=str, nargs="+", default=None,
                     help="Distillation (results/capacity_test T4): targets = frozen "
                          "mu_s(t) x the mean of these checkpoints at mu = 1, on every frame.")
    g20.add_argument("--amp_zeta_table", action="store_true", default=False,
                     help="Free per-zeta, per-species ln amplitude on the output "
                          "(zeta_ref row 0).")
    g20.add_argument("--freeze_lscale_q", type=float, default=None,
                     help="Pin q_ell (profile-likelihood point). Needs --lscale power.")
    g20.add_argument("--teacher_model", type=str, default=None,
                     help="SYNTHETIC targets: a checkpoint (evaluated at --lscale_ref "
                          "with ell_true imposed) or 'sign' (parameter-free s_ab/r).")
    g20.add_argument("--teacher_noise_from", type=str, default=None,
                     help="Checkpoint whose real residual is the synthetic noise "
                          "(default: --teacher_model). Required for 'sign'.")
    g20.add_argument("--teacher_lscale_q", type=float, default=0.0,
                     help="ell_true = (zeta/zeta_ref)^-Q imposed on the teacher.")
    g20.add_argument("--teacher_noise", choices=("permute", "none"), default="permute")
    g20.add_argument("--teacher_kernels", type=str, default=None,
                     help="SYNTHETIC targets (results/tb_fit_gap): mu_s(t) x a pair-kernel "
                          "law (npz with F, nodes, zetas, c_edges), cut at --cutoff with the "
                          "GNN envelope from --gnn_env_start. Noise: --teacher_noise "
                          "(permute needs --teacher_noise_from).")
    g15.add_argument("--trainable", choices=("all", "baseline", "gnn"),
                     default="all",
                     help="baseline: Stage A (only base_* move); gnn: Stage B "
                          "(base_* frozen, e.g. at --init_baseline_from).")
    g15.add_argument("--eval_from", type=str, default=None,
                     help="T4 (2026-10-21): no training. Score this checkpoint "
                          "(params/state pkl) on every frame with the training "
                          "data and metric, write --eval_dump and exit.")
    g15.add_argument("--eval_dump", type=str, default=None,
                     help="npz written by --eval_from.")
    g15.add_argument("--freeze_kappa", type=float, default=None,
                     help="Pin kappa0 at this value (profile-likelihood grid "
                          "point). Needs --kappa_param log.")
    g15.add_argument("--freeze_q", type=float, default=None,
                     help="Pin the screening zeta exponent q at this value "
                          "(q profile-likelihood point). Needs --zeta_kappa; must "
                          "lie strictly inside --kzexp_bounds.")
    g15.add_argument("--baseline_lr_mult", type=float, default=1.0,
                     help="LR multiplier for the base_* optimizer group.")
    g15.add_argument("--init_baseline_from", type=str, default=None,
                     help="pkl whose base_* parameters initialise the baseline "
                          "(Stage-A output).")
    g15.add_argument("--zero_readout", action="store_true", default=False,
                     help="Zero the GNN readout vectors after warm start so the "
                          "residual starts at exactly 0.")
    g15.add_argument("--pair_residual_weight", type=float, default=0.0,
                     help="Penalty on the GNN residual of isolated two-body "
                          "probes (all 6 channels).")
    g15.add_argument("--pair_residual_rmin", type=float, default=2.0)
    g15.add_argument("--pair_residual_rmax", type=float, default=16.0)
    g15.add_argument("--pair_residual_nr", type=int, default=12)
    g15.add_argument("--base_anchor_from", type=str, default=None,
                     help="Stage C: pkl whose base_* values anchor a quadratic "
                          "prior (raw parameter space).")
    g15.add_argument("--base_anchor_weight", type=float, default=0.0)
    parser.add_argument("--isotropic_force_norm", action="store_true",
                        default=False,
                        help="v15: normalise force targets by ONE scalar rms "
                             "(no mean subtraction) instead of per-component "
                             "mean/std, which is not rotation covariant.")
    parser.add_argument("--death_targets", choices=("keep", "noclip", "drop"),
                        default="keep",
                        help="Treatment of reconstructed death-step targets "
                             "(annihilation midpoint / merge jumps). keep "
                             "(legacy): ordinary samples, so the 5-sigma "
                             "outlier clip crushes them. noclip (v15): exempt "
                             "from the clip and from the force-normalisation "
                             "statistics, and weight 0 when the separation is "
                             "below --edge_lowr (the model masks those edges, "
                             "so the target is unfittable). drop: weight 0 for "
                             "every death-step sample (the one-frame merge "
                             "rule is not F*dt). RECOMMENDED for v15: the v15 "
                             "smoke test (2026-09-23) showed unclipped death "
                             "targets are ~1-3 cells/frame, hundreds of sigma "
                             "against a typical 0.008 displacement, so under "
                             "noclip they dominate the loss (val 0.67 -> 1.81).")
    args = parser.parse_args()

    input_trajectories = args.input_trajectories
    pretrained_model = args.pretrained_model
    output_csv = args.output_csv
    output_model = args.output_model
    box_size = args.box_size
    zeta = args.zeta
    prefix = os.path.dirname(input_trajectories) if input_trajectories else ""

    zetas = None
    val_mask = None
    frame_times = None
    if args.strict_baseline_init and args.init_baseline_from:
        # v18: fail BEFORE loading data if the Stage-A pkl was trained with a
        # different architecture (its base_* tables would mean something else).
        import pickle as _pk
        with open(args.init_baseline_from, "rb") as _f:
            _hp_a = (_pk.load(_f).get("hyperparameters") or {})

        def _norm(v):
            if isinstance(v, (list, tuple)):
                return tuple(float(x) for x in v)
            if isinstance(v, bool) or v is None or isinstance(v, str):
                return v
            return float(v)
        want = {
            "zexp_bounds": (tuple(args.zexp_bounds) if args.zexp_bounds is not None
                            else None),
            "kzexp_bounds": (tuple(args.kzexp_bounds)
                             if args.kzexp_bounds is not None else None),
            "mobility_time": args.mobility_time,
            "mobility_level": args.mobility_level,
            "mobility_zeta": args.mobility_zeta,
            "mobility_t_ref": args.mobility_t_ref,
            "frame_t0": args.frame_t0, "frame_dt": args.frame_dt,
            "baseline_form": args.baseline_form,
            "tie_kappa": args.tie_kappa, "kappa_param": args.kappa_param,
            "tie_baseline": args.tie_baseline,
            "cutoff": args.cutoff, "baseline_env_start": args.baseline_env_start,
            "zeta_kappa": args.zeta_kappa, "conc_kappa": args.conc_kappa,
            "no_conc_gain": args.no_conc_gain, "bounded_baseline": args.bounded_baseline,
            "physics_baseline": args.physics_baseline, "edge_lowr": args.edge_lowr,
            "max_neighbors": args.max_neighbors,
        }
        bad = [f"{k}: stage-A {_hp_a.get(k, '<absent>')!r} vs now {v!r}"
               for k, v in want.items() if _norm(_hp_a.get(k)) != _norm(v)]
        if bad:
            raise SystemExit("--strict_baseline_init: architecture mismatch with "
                             f"{args.init_baseline_from}:\n  " + "\n  ".join(bad))
        print(f"strict baseline init: Stage-A architecture matches ({len(want)} flags)")

    if args.mobility_time and not args.data_dirs:
        raise SystemExit("--mobility_time needs --data_dirs (frame times come "
                         "from each dataset's start_index)")
    if args.data_dirs:
        # Joint multi-zeta training path. Validation datasets are loaded in the
        # same call so species-slot padding, force targets and the frame layout
        # are identical; only the per-frame val_mask distinguishes them.
        n_train_specs = len(args.data_dirs)
        all_specs = list(args.data_dirs) + list(args.val_data_dirs or [])
        (positions, forces, types, validity, concentrations, force_weights,
         zetas, n_frames, n_particles, ds_index, death_r, frame_index) = \
            load_multi_zeta_data(
                all_specs, box_size=box_size,
                smoothing_window=args.smoothing_window,
                smoothing_symmetric=(args.smoothing_mode == "symmetric"),
                return_death_info=True, return_frame_index=True)
        if args.mobility_time:
            frame_times = args.frame_t0 + args.frame_dt * frame_index.astype(np.float64)
            print(f"Time mobility: frame times {frame_times.min():.2f} .. "
                  f"{frame_times.max():.2f} (t0 {args.frame_t0}, dt {args.frame_dt}); "
                  f"forces reported at t_ref = {args.mobility_t_ref}")
        if args.val_data_dirs:
            val_mask = ds_index >= n_train_specs
            print(f"Held-out validation: {len(args.val_data_dirs)} dataset(s), "
                  f"{int(val_mask.sum())} of {n_frames} frames "
                  f"(zetas {sorted(set(np.asarray(zetas)[val_mask].tolist()))})")
        count_loss_enabled = args.count_loss
        if count_loss_enabled:
            print("Warning: --count_loss is not supported with --data_dirs "
                  "(frames from different runs are concatenated); disabling.")
            count_loss_enabled = False
    else:
        positions, types, validity, concentrations, n_frames, n_particles = load_3species_data(
            prefix, box_size=box_size)
        print(f"Position range: {np.nanmin(positions):.1f} to {np.nanmax(positions):.1f}")

        # Trajectory smoothing to reduce force noise
        if args.smoothing_window > 1:
            print(f"Smoothing trajectories (window={args.smoothing_window}, PBC-aware)...")
            positions = smooth_trajectories(
                positions, validity, window=args.smoothing_window,
                box_size=box_size,
                symmetric=(args.smoothing_mode == "symmetric"))
        else:
            print("Trajectory smoothing disabled (--smoothing_window <= 1).")

        forces, force_weights, death_r = calculate_forces(
            positions, validity, n_frames, box_size, types=types,
            return_death_info=True)
        print(f"Force range: {forces.min():.4f} to {forces.max():.4f}")
        count_loss_enabled = args.count_loss

    # Death-step targets (v15). death_r is finite exactly on reconstructed
    # annihilation / merge samples.
    death_mask = None
    is_death = np.isfinite(death_r) & (np.asarray(force_weights) > 0)
    if args.death_targets != "keep":
        force_weights = np.asarray(force_weights, dtype=np.float32).copy()
        if args.death_targets == "drop":
            force_weights[is_death] = 0.0
            print(f"Death-step targets DROPPED: {int(is_death.sum())} samples "
                  "given weight 0.")
        else:
            too_close = is_death & (death_r < args.edge_lowr)
            force_weights[too_close] = 0.0
            death_mask = is_death & ~too_close
            print(f"Death-step targets: {int(death_mask.sum())} kept and exempt "
                  f"from the outlier clip; {int(too_close.sum())} with "
                  f"separation < edge_lowr={args.edge_lowr} given weight 0.")

    if args.no_conc and args.conc_inward_only:
        raise SystemExit("--no_conc and --conc_inward_only are mutually "
                         "exclusive: the former removes the c input entirely.")

    if args.no_conc:
        # Trajectory-only training: pin EVERY node to the placeholder c=1.
        # With the fixed (c_mean=log1p(1), c_std=1) transform this normalizes
        # to exactly 0, so no c-dependence can be expressed or learned.
        concentrations = np.ones_like(concentrations)
        print("Concentration input disabled (--no_conc): all particle slots "
              "pinned to the placeholder c=1; model reduces to F(r; zeta).")

    if args.conc_inward_only:
        # Pin the concentration of every non-inward node to the placeholder
        # c=1 (physical). The model receives a constant on those nodes, so the
        # edge conditioning (c_sender, c_receiver) and the baseline factor
        # exp(g(c_i+c_j)) can only vary through inward members: pairs without
        # a +1 inward defect are F(r; zeta) by construction.
        n_gated = int((types != 1).sum())
        concentrations = np.where(types[None, :] == 1, concentrations, 1.0)
        print(f"Inward-only concentration: pinned c=1 on {n_gated} non-inward "
              f"particle slots; only +1 inward defects carry a varying c input.")

    # v20: the zeta grid of the ell / amplitude tables (the training
    # activities unless given) and the log-RBF window, both recorded in hp.
    lscale_zetas = None
    if args.lscale is not None or args.amp_zeta_table:
        if args.lscale_zetas is not None:
            lscale_zetas = sorted(float(z) for z in args.lscale_zetas)
        elif zetas is not None:
            z_tr = np.asarray(zetas) if val_mask is None else np.asarray(zetas)[~val_mask]
            lscale_zetas = sorted(float(z) for z in set(z_tr.tolist()))
        else:
            raise SystemExit("--lscale / --amp_zeta_table need --data_dirs or --lscale_zetas")
        print(f"v20 zeta grid {lscale_zetas}, zeta_ref {args.lscale_ref:g}")
    logrbf_range = args.logrbf_range
    if args.radial_basis == "logrbf" and logrbf_range is None:
        _cut = args.cutoff if args.cutoff is not None else min(box_size / 4, 30.0)
        _B = ((args.lscale_logbound if args.lscale is not None else 0.0)
              + (1.0 if args.lscale_density else 0.0))
        logrbf_range = [math.log(max(args.edge_lowr / 2.0, 0.25)) - _B,
                        math.log(_cut) + _B]
        print(f"log-RBF window ln s in [{logrbf_range[0]:.3f}, {logrbf_range[1]:.3f}] "
              f"({args.n_radial} Gaussians)")
    if args.no_zeta_node_input and args.lscale is None and not args.amp_zeta_table:
        print("WARNING: --no_zeta_node_input without --lscale / --amp_zeta_table: "
              "zeta reaches the model only through the mobility.")

    res_train = train_gnn(
        positions, forces, types, validity, n_frames, box_size, concentrations, pretrained_model,
        count_loss_enabled=count_loss_enabled,
        count_loss_interval=args.count_loss_interval,
        count_loss_frames=args.count_loss_frames,
        num_epochs=args.epochs,
        weight_decay=args.weight_decay,
        noise_scale=args.noise_scale,
        start_frame=args.start_frame,
        prefix=prefix,
        zeta=zeta,
        batch_size=args.batch_size,
        cutoff=args.cutoff,
        max_neighbors=args.max_neighbors,
        zetas=zetas,
        l_max=args.l_max,
        hidden_channels=args.hidden_channels,
        n_radial=args.n_radial,
        correlation=args.correlation,
        n_interactions=args.n_interactions,
        lr=args.lr,
        huber_delta=args.huber_delta,
        count_loss_weight=args.count_loss_weight,
        train_seed=args.train_seed,
        force_weights=force_weights,
        death_mask=death_mask,
        isotropic_force_norm=args.isotropic_force_norm,
        physics_baseline=args.physics_baseline,
        residual_lowr=args.residual_lowr,
        conc_inward_only=args.conc_inward_only,
        edge_lowr=args.edge_lowr,
        bounded_baseline=args.bounded_baseline,
        kappa_prior_weight=args.kappa_prior_weight,
        residual_l2_weight=args.residual_l2_weight,
        no_conc=args.no_conc,
        zeta_kappa=args.zeta_kappa,
        tie_baseline=args.tie_baseline,
        like_sign_weight=args.like_sign_weight,
        like_sign_rmin=args.like_sign_rmin,
        like_sign_rmax=args.like_sign_rmax,
        like_sign_nr=args.like_sign_nr,
        baseline_form=args.baseline_form,
        conc_ref_center=args.conc_ref_center,
        val_mask=val_mask,
        kzexp_init=args.kzexp_init,
        kappa_init=args.kappa_init,
        q_prior_weight=args.q_prior_weight,
        conc_kappa=args.conc_kappa,
        kcexp_init=args.kcexp_init,
        ckpt_path=os.path.splitext(args.output_model)[0] + "_weights_only.pkl",
        lr_decay_epochs=args.lr_decay_epochs,
        lr_alpha=args.lr_alpha,
        lr_warmup_epochs=args.lr_warmup_epochs,
        param_ema_epochs=args.param_ema_epochs,
        val_on=args.val_on,
        es_ema_alpha=args.es_ema_alpha,
        patience=args.patience,
        min_delta=args.min_delta,
        kappa_param=args.kappa_param, tie_kappa=args.tie_kappa,
        elastic_fixed=args.elastic_fixed, no_conc_gain=args.no_conc_gain,
        residual_lowr_start=args.residual_lowr_start,
        residual_scale=args.residual_scale,
        baseline_env_start=args.baseline_env_start,
        trainable=args.trainable, freeze_kappa=args.freeze_kappa,
        baseline_lr_mult=args.baseline_lr_mult,
        init_baseline_from=args.init_baseline_from,
        zero_readout=args.zero_readout,
        pair_residual_weight=args.pair_residual_weight,
        pair_residual_rmin=args.pair_residual_rmin,
        pair_residual_rmax=args.pair_residual_rmax,
        pair_residual_nr=args.pair_residual_nr,
        base_anchor_from=args.base_anchor_from,
        base_anchor_weight=args.base_anchor_weight,
        frame_times=frame_times, mobility_time=args.mobility_time,
        mobility_t_ref=args.mobility_t_ref,
        gnn_env_start=args.gnn_env_start, zexp_bounds=args.zexp_bounds,
        mobility_level=args.mobility_level, mobility_zeta=args.mobility_zeta,
        train_mobility_params=tuple(args.train_mobility_params),
        strict_baseline_init=args.strict_baseline_init,
        target_clip=args.target_clip, gross_jump=args.gross_jump,
        sign_amp=args.sign_amp, eval_from=args.eval_from,
        kzexp_bounds=args.kzexp_bounds, freeze_q=args.freeze_q,
        radial_basis=args.radial_basis, logrbf_range=logrbf_range,
        zeta_node_input=not args.no_zeta_node_input, lscale=args.lscale,
        lscale_zetas=lscale_zetas, lscale_ref=args.lscale_ref,
        lscale_logbound=args.lscale_logbound, lscale_init_q=args.lscale_init_q,
        lscale_density=args.lscale_density, lscale_a_ref=args.lscale_a_ref,
        amp_zeta=args.amp_zeta_table, lscale_gauge=args.lscale_gauge,
        two_body=args.two_body, radial_hidden=args.radial_hidden,
        charge_sign_beta=args.charge_sign_beta,
        distill_from=args.distill_from,
        freeze_lscale_q=args.freeze_lscale_q,
        teacher_model=args.teacher_model, teacher_noise_from=args.teacher_noise_from,
        teacher_lscale_q=args.teacher_lscale_q, teacher_noise=args.teacher_noise,
        teacher_kernels=args.teacher_kernels)
    if args.eval_from:
        _, errs, wts, ref_val, f_std_e, errs0 = res_train
        write_eval_dump(args.eval_dump, errs, errs0, wts, positions, types, validity, box_size,
                        zetas, ds_index if args.data_dirs else None,
                        frame_index if args.data_dirs else None, val_mask, ref_val, f_std_e,
                        all_specs if args.data_dirs else None)
        return
    (trained_preds, params, state, f_mean, f_std, force_t, types_jnp,
     c_mean, c_std, selection_info) = res_train

    # Save the trained model — record the ACTUAL hyperparameters so downstream
    # loaders (plot_density_dependence, analyze_nonreciprocity, validators)
    # rebuild the exact architecture, plus the concentration transform.
    import pickle
    hyperparameters = {
        "n_species": 3,
        "cutoff": args.cutoff if args.cutoff is not None else min(box_size / 4, 30.0),
        "l_max": args.l_max,
        "hidden_channels": args.hidden_channels,
        "n_radial": args.n_radial,
        "correlation": args.correlation,
        "n_interactions": args.n_interactions,
        "max_neighbors": args.max_neighbors,
        "physics_baseline": args.physics_baseline,
        "residual_lowr": args.residual_lowr,
        "edge_lowr": args.edge_lowr,
        "bounded_baseline": args.bounded_baseline,
        "zeta_kappa": args.zeta_kappa,
        "tie_baseline": args.tie_baseline,
        "like_sign_weight": args.like_sign_weight,
        "baseline_form": args.baseline_form,
        "kzexp_init": args.kzexp_init,
        "kappa_init": args.kappa_init,
        "conc_kappa": args.conc_kappa,
        "kcexp_init": args.kcexp_init,
        # v15 architecture flags (read back by src.model_io)
        "kappa_param": args.kappa_param,
        "tie_kappa": args.tie_kappa,
        "elastic_fixed": args.elastic_fixed,
        "no_conc_gain": args.no_conc_gain,
        "residual_lowr_start": args.residual_lowr_start,
        "residual_scale": args.residual_scale,
        "baseline_env_start": args.baseline_env_start,
        # v17: mu_s(t) = (t / mobility_t_ref)^-p_s on the output (architecture:
        # adds base_mob_exp); the reported tables are the force at t_ref.
        "mobility_time": args.mobility_time,
        "mobility_t_ref": args.mobility_t_ref,
        "frame_t0": args.frame_t0,
        "frame_dt": args.frame_dt,
        # v18 architecture flags (read back by src.model_io)
        "gnn_env_start": args.gnn_env_start,
        "zexp_bounds": (list(args.zexp_bounds) if args.zexp_bounds is not None
                        else None),
        "mobility_level": args.mobility_level,
        "mobility_zeta": args.mobility_zeta,
        # v19 architecture flag (read back by src.model_io)
        "sign_amp": args.sign_amp,
        # 2026-10-23 architecture flag (read back by src.model_io)
        "kzexp_bounds": (list(args.kzexp_bounds) if args.kzexp_bounds is not None
                         else None),
        # v20 architecture flags (read back by src.model_io)
        "radial_basis": args.radial_basis,
        "logrbf_range": (list(logrbf_range) if logrbf_range is not None else None),
        "zeta_node_input": not args.no_zeta_node_input,
        "lscale": args.lscale,
        "lscale_zetas": lscale_zetas,
        "lscale_ref": float(args.lscale_ref),
        "lscale_logbound": float(args.lscale_logbound),
        "lscale_init_q": float(args.lscale_init_q),
        "lscale_density": args.lscale_density,
        "lscale_a_ref": float(args.lscale_a_ref),
        "amp_zeta": args.amp_zeta_table,
        "lscale_gauge": args.lscale_gauge,
        "two_body": args.two_body,
        "radial_hidden": args.radial_hidden,
        "charge_sign_beta": args.charge_sign_beta,
        # capacity_test T4 provenance (distilled targets: NOT a fit to the data)
        "distill_from": args.distill_from,
        # v20 provenance (synthetic targets: NOT a fit to the data)
        "v20_training": {
            "freeze_lscale_q": args.freeze_lscale_q,
            "teacher_model": args.teacher_model,
            "teacher_noise_from": args.teacher_noise_from,
            "teacher_lscale_q": args.teacher_lscale_q,
            "teacher_noise": args.teacher_noise,
            # results/tb_fit_gap: pair-kernel teacher (synthetic targets)
            "teacher_kernels": args.teacher_kernels,
        },
        # v15 provenance (not architecture)
        "v15_training": {
            "trainable": args.trainable, "freeze_kappa": args.freeze_kappa,
            "freeze_q": args.freeze_q,
            "baseline_lr_mult": args.baseline_lr_mult,
            "init_baseline_from": args.init_baseline_from,
            "zero_readout": args.zero_readout,
            "pair_residual_weight": args.pair_residual_weight,
            "base_anchor_from": args.base_anchor_from,
            "base_anchor_weight": args.base_anchor_weight,
            "smoothing_mode": args.smoothing_mode,
            "death_targets": args.death_targets,
            "isotropic_force_norm": args.isotropic_force_norm,
            # v18 provenance
            "target_clip": args.target_clip,
            "gross_jump": args.gross_jump,
            "huber_delta": args.huber_delta,
            "probe_rmax": args.probe_rmax,
            "pair_residual_range": [args.pair_residual_rmin,
                                    args.pair_residual_rmax,
                                    args.pair_residual_nr],
            "train_mobility_params": list(args.train_mobility_params),
            "noise_scale": args.noise_scale,
            "strict_baseline_init": args.strict_baseline_init,
        },
        # conc_ref is an ARCHITECTURE constant: the model's concentration
        # factor is exp(gain*((c_i-ref)+(c_j-ref))), so a consumer that
        # rebuilds with ref=0 gets different forces from the same weights.
        "conc_ref": (float((np.log1p(1.0) - c_mean) / c_std)
                     if args.conc_ref_center else 0.0),
        # Likewise architecture constants under conc_kappa: the screening
        # factor is (expm1(c*std + mean) / CONC_KAPPA_REF)^p_c, so rebuilding
        # with the wrong transform stats gives different forces from the same
        # weights. Duplicated from the checkpoint's top-level c_mean / c_std
        # because mace2d_kwargs_from_hp reads only this dict.
        "conc_log_mean": float(c_mean),
        "conc_log_std": float(c_std),
        # How the saved weights were chosen (raw single-epoch snapshot vs
        # bias-corrected average, and the LR horizon they were annealed over).
        "selection": selection_info,
    }
    if zetas is not None:
        z_arr = np.asarray(zetas)
        z_sel = z_arr if val_mask is None else z_arr[~val_mask]
        unique_zetas = sorted(set(z_sel.tolist()))
        if val_mask is not None:
            held = sorted(set(z_arr[val_mask].tolist()) - set(unique_zetas))
            if held:
                print(f"Held-out activities (not in the probe grid): {held}")
    else:
        unique_zetas = None
    with open(output_model, "wb") as f:
        pickle.dump({
            "params": params,
            "state": state,
            "f_mean": f_mean,
            "f_std": f_std,
            "hyperparameters": hyperparameters,
            "zeta": zeta,
            "zetas": unique_zetas,
            "c_mean": c_mean,
            "c_std": c_std,
            "c_transform": "log1p_zscore",
            "conc_inward_only": args.conc_inward_only,
            "no_conc": args.no_conc,
        }, f)
    print(f"Saved trained model to {output_model}")

    if args.mobility_time:
        # v18: the learned mobility of THESE (selected) weights, decoded by the
        # same helper the model uses, next to the pkl.
        import json as _json
        mob = MACE2D.decode_mobility(params)
        mob.update(t_ref=float(args.mobility_t_ref), frame_t0=float(args.frame_t0),
                   frame_dt=float(args.frame_dt), zeta_ref=float(MACE2D.ZETA_SCALE),
                   species=["out-aster", "in-aster", "saddle"],
                   formula="mu_s = exp(a_s + m_s ln(zeta/zeta_ref) - p_s ln(t/t_ref))")
        mob_path = os.path.splitext(output_model)[0] + "_mobility.json"
        with open(mob_path, "w") as _f:
            _json.dump(mob, _f, indent=1)
        print(f"Saved learned mobility to {mob_path}: p {mob['p']} a {mob['a']} m {mob['m']}")

    if args.lscale is not None or args.amp_zeta_table:
        # v20: ell(zeta), q_ell, sigma and A_s(zeta) of THESE (selected) weights.
        import json as _json
        ls = MACE2D.decode_lscale(params, hyperparameters)
        ls.update(init_q=float(args.lscale_init_q), logbound=float(args.lscale_logbound),
                  a_ref=float(args.lscale_a_ref), density=bool(args.lscale_density),
                  sigma_bounds=list(MACE2D.LSCALE_SIGMA_BOUNDS),
                  freeze_lscale_q=args.freeze_lscale_q, train_seed=int(args.train_seed),
                  teacher=hyperparameters["v20_training"],
                  selected_epoch=selection_info.get("epoch"),
                  species=["out-aster", "in-aster", "saddle"],
                  formula="F = mu_s(t) A_s(zeta) Phi(r / ell_eff), "
                          "ell_eff = ell(zeta) (a/a_ref)^sigma")
        ls_path = os.path.splitext(output_model)[0] + "_lscale.json"
        with open(ls_path, "w") as _f:
            _json.dump(ls, _f, indent=1)
        print(f"Saved learned length scale to {ls_path}: ell {ls.get('ell')} "
              f"q_ell {ls.get('q_ell')} sigma {ls.get('sigma')}")

    dump_baseline_kappa(params, unique_zetas, output_csv,
                        c_place=float((np.log1p(1.0) - c_mean) / c_std),
                        baseline_form=args.baseline_form,
                        conc_ref=hyperparameters["conc_ref"],
                        conc_kappa=args.conc_kappa,
                        probe_c_vals=args.probe_c_vals,
                        conc_inward_only=args.conc_inward_only,
                        tie_baseline=args.tie_baseline,
                        tie_kappa=args.tie_kappa,
                        kappa_param=args.kappa_param,
                        elastic_fixed=args.elastic_fixed,
                        no_conc_gain=args.no_conc_gain,
                        zexp_bounds=args.zexp_bounds,
                        kzexp_bounds=args.kzexp_bounds)

    force_fn_jit = jax.jit(
        lambda p, s, pos, ty, dens, z, vm: force_t.apply(
            p, s, jax.random.PRNGKey(0), pos, ty, dens, z, vm)[0])

    if zetas is not None:
        # Multi-zeta model: extract per-zeta force tables so the zeta
        # dependence of the force law can be compared directly. The same
        # probe_seed is used for every zeta, so the random backgrounds are
        # identical across zetas and the tables are directly comparable.
        base_csv, ext = os.path.splitext(output_csv)
        combined = []
        for z_val in unique_zetas:
            csv_z = f"{base_csv}_zeta{z_val:g}{ext}"
            print(f"\nPair-isolation analysis at zeta={z_val} -> {csv_z}")
            analyze_forces_pair_isolation(
                params, state, force_fn_jit,
                f_mean, f_std, positions, types, csv_z, box_size,
                concentrations, zeta_value=z_val, c_mean=c_mean, c_std=c_std,
                inward_only=args.conc_inward_only, no_conc=args.no_conc,
                c_vals_inward=args.probe_c_vals,
                mask_isolation=args.probe_mask_isolation,
                probe_rmax=args.probe_rmax)
            df_z = pd.read_csv(csv_z)
            df_z.insert(0, "zeta", z_val)
            combined.append(df_z)
        pd.concat(combined, ignore_index=True).to_csv(output_csv, index=False)
        print(f"Saved combined multi-zeta force table to {output_csv}")
        print("Skipping verify_simulation for multi-zeta training "
              "(concatenated runs have no single ground-truth count trajectory).")
    else:
        force_tables = analyze_forces_pair_isolation(
            params, state, force_fn_jit,
            f_mean, f_std, positions, types, output_csv, box_size,
            concentrations, zeta_value=zeta, c_mean=c_mean, c_std=c_std,
            inward_only=args.conc_inward_only, no_conc=args.no_conc,
            c_vals_inward=args.probe_c_vals,
            mask_isolation=args.probe_mask_isolation,
            probe_rmax=args.probe_rmax)

        verify_simulation(positions, types, validity, force_tables, n_frames, box_size,
                          start_frame=args.start_frame, sim_steps=args.sim_steps, prefix=prefix)

NN_EDGES = np.array([0.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, np.inf])   # cells


def write_eval_dump(path, errs, errs0, wts, positions, types, validity, box_size, zetas,
                    ds_index, frame_index, val_mask, ref_val, f_std, specs):
    """--eval_from output: per frame, the species-balanced loss decomposed by
    species and by each receiver's nearest-neighbour distance,
        loss_f = mean_s sum_b S[f, s, b] / n[f, s],
    so frame losses (and their differences between models) can be bootstrapped
    over (seed, zeta) units and split by neighbour distance."""
    from scipy.spatial import cKDTree
    nF, N = errs.shape
    nb = len(NN_EDGES) - 1
    S = np.zeros((nF, 3, nb))
    S0 = np.zeros((nF, 3, nb))          # the same for the zero-force prediction
    n = np.zeros((nF, 3))
    for f in range(nF):
        v = validity[f] > 0
        idx = np.where(v)[0]
        if len(idx) < 2:
            continue
        P = np.mod(positions[f, idx], box_size)
        d, _ = cKDTree(P, boxsize=box_size).query(P, k=2)
        nn = d[:, 1]
        b = np.clip(np.digitize(nn, NN_EDGES) - 1, 0, nb - 1)
        w = wts[f, idx] > 0
        for s in range(3):
            m = w & (types[idx] == s)
            n[f, s] = m.sum()
            np.add.at(S[f, s], b[m], errs[f, idx[m]])
            np.add.at(S0[f, s], b[m], errs0[f, idx[m]])
    # the training metric gives an empty species a 0 term (count clamped to 1)
    loss_train = (S.sum(-1) / np.maximum(n, 1)).mean(axis=1)
    np.savez_compressed(path, S=S.astype(np.float32), S0=S0.astype(np.float32),
                        n=n.astype(np.int32), loss=loss_train,
                        loss_zero=(S0.sum(-1) / np.maximum(n, 1)).mean(axis=1),
                        zeta=np.asarray(zetas), ds_index=np.asarray(ds_index),
                        frame_index=np.asarray(frame_index), val_mask=np.asarray(val_mask),
                        ref_val=ref_val, f_std=f_std, nn_edges=NN_EDGES,
                        specs=np.array(specs if specs is not None else []))
    vm = np.asarray(val_mask, bool)
    print(f"[eval_only] wrote {path}: mean frame loss all {loss_train.mean():.6f}, "
          f"held-out {loss_train[vm].mean():.6f} (evaluate_val {ref_val:.6f}, drops the "
          "last partial batch)")


def dump_baseline_kappa(params, unique_zetas, output_csv, c_place=None,
                        baseline_form="yukawa3d", conc_ref=0.0,
                        conc_kappa=False, probe_c_vals=None,
                        conc_inward_only=False, tie_baseline="none",
                        tie_kappa="none", kappa_param="sigmoid",
                        elastic_fixed=None, no_conc_gain=False,
                        zexp_bounds=None, kzexp_bounds=None):
    """Write the baseline's OWN screening constants, kappa_ab(zeta, c), to
    <output_csv>_baseline_kappa.csv.

    The kappa reported in the trend analysis is a post-hoc A*exp(-kappa r)
    fit to the TOTAL force (baseline + GNN residual); it conflates amplitude
    with range and blows up when the fit fails. These are the model
    parameters themselves, so kappa(zeta, c) can be read without a fit.

    With conc_kappa the table gains a `c` axis and the columns
    `kappa_conc_exp_pc` / `kappa_eff`, the latter including the
    (c / CONC_KAPPA_REF)^p_c factor. Without it there is a single row per
    (pair, zeta) carrying c = NaN, exactly as in v9-v11.

    Under conc_inward_only only pairs with a +1 inward member are swept over
    c: every other channel has both members pinned to the placeholder, so its
    kappa cannot vary with c no matter what p_c says, and sweeping it would
    report a dependence the model never applies (matching the c_local
    convention of the pair-isolation tables).
    """
    PAIR_NAMES = {(0, 0): "out-out", (0, 1): "out-in", (0, 2): "out-sad",
                  (1, 1): "in-in", (1, 2): "in-sad", (2, 2): "sad-sad"}

    def find(param_name):
        for mod in params.values():
            if param_name in mod:
                return np.asarray(mod[param_name])
        return None

    # Must match MACE2D._baseline_force exactly: symmetrize, then the charge-
    # class projection (tie_baseline), and for the screening tables the
    # tie_kappa mean. Before v15 the tie() step was missing here, so any
    # --tie_baseline run reported untied parameters the model never used.
    tie_ids = MACE2D.tie_class_ids(3, tie_baseline)

    def sym(m):
        m = 0.5 * (m + m.T)
        if tie_ids is None:
            return m
        ids = tie_ids.reshape(-1)
        K = int(tie_ids.max()) + 1
        sums = np.bincount(ids, weights=m.reshape(-1), minlength=K)
        cnts = np.bincount(ids, minlength=K)
        return (sums[ids] / cnts[ids]).reshape(m.shape)

    def sym_k(m):
        if tie_kappa == "all":
            return np.full_like(m, np.mean(m))
        return sym(m)

    k_log = find("base_log_kappa")
    k_logit = find("base_kappa_logit")
    k_raw = find("base_kappa_raw")
    if k_log is not None:
        kappa0 = np.exp(sym_k(k_log))
    elif k_logit is not None:
        lo, hi = MACE2D.KAPPA_BOUNDS
        kappa0 = lo + (hi - lo) / (1.0 + np.exp(-sym_k(k_logit)))
    elif k_raw is not None:
        kappa0 = np.logaddexp(0.0, sym(k_raw))
    else:
        return  # no physics baseline in this run

    # Amplitudes. Without these the screening constants are uninterpretable:
    # in joint_v9 sad-sad's kappa0 sat at exactly the prior anchor 0.21 in all
    # six replicas purely because its effective amplitude had been driven to
    # ~1e-3 by a clipped concentration factor, and the CSV gave no way to see
    # that (2026-08-03).
    amp = find("base_amp_raw")
    amp = np.logaddexp(0.0, sym(amp)) if amp is not None else None
    gain = find("base_conc_gain")
    gain = sym(gain) if gain is not None else None
    if no_conc_gain and gain is not None:
        gain = np.zeros_like(gain)       # the model ignores it
    elastic = find("base_elastic_raw")
    elastic = np.logaddexp(0.0, sym(elastic)) if elastic is not None else None
    if baseline_form in ("screened", "expdamp", "power"):
        elastic = None
    elif elastic_fixed is not None:
        elastic = np.full((3, 3), float(elastic_fixed))
    # Concentration factor a pair of placeholder-c nodes actually receives.
    if gain is not None and c_place is not None:
        c_fac_place = np.exp(np.clip(gain * 2.0 * (c_place - conc_ref), -3.0, 3.0))
        c_fac_clipped = np.abs(gain * 2.0 * (c_place - conc_ref)) >= 3.0
    else:
        c_fac_place = np.ones_like(kappa0)
        c_fac_clipped = np.zeros_like(kappa0, dtype=bool)

    kz = find("base_kzexp_logit")
    if kz is not None:
        q = MACE2D.kzexp_from_raw(sym_k(kz), kzexp_bounds)
    else:
        q = np.zeros_like(kappa0)  # zeta-independent baseline (pre-v9)

    # Concentration exponent p_c (v12). Without this the reported kappa_eff
    # is the zeta-only screening and the one parameter v12 exists to measure
    # never appears in the table that reports baseline parameters.
    kc = find("base_kcexp_logit")
    if kc is not None:
        lo, hi = MACE2D.KCEXP_BOUNDS
        p_c = lo + (hi - lo) / (1.0 + np.exp(-sym_k(kc)))
    else:
        p_c = np.zeros_like(kappa0)  # c-independent screening (pre-v12)

    zamp = find("base_zeta_logit")
    if zamp is not None:
        # v18: the checkpoint's own window (was always the class constant).
        p_amp = MACE2D.zexp_from_raw(sym(zamp), zexp_bounds)
    else:
        za = find("base_zeta_exp")
        p_amp = sym(za) if za is not None else np.ones_like(kappa0)

    zlist = unique_zetas if unique_zetas else [MACE2D.ZETA_SCALE]
    # c axis: only meaningful when the model actually screens on c. Falling
    # back to [nan] keeps one row per (pair, zeta) for v9-v11 checkpoints.
    if conc_kappa and kc is not None:
        clist = list(probe_c_vals) if probe_c_vals else [1.0, 3.5, 5.0, 8.0]
    else:
        clist = [float("nan")]
    lo_e, hi_e = MACE2D.KAPPA_EFF_BOUNDS
    rows = []
    INWARD = 1   # species index of the +1 inward defect
    # v18: the species mobility multiplies the pair force on each member
    # separately, so the effective zeta exponent and level of a pair differ
    # by receiver: p_eff_on_i = p_ab + m_i, lvl_on_i = a_i (i = type_i).
    _mob = MACE2D.decode_mobility(params)
    _a, _m = np.asarray(_mob["a"]), np.asarray(_mob["m"])
    for (a, b), pair in PAIR_NAMES.items():
        # Channels with no concentration input are reported at the reference
        # c only; their kappa is c-independent by construction.
        if conc_inward_only and INWARD not in (a, b):
            pair_clist = ([MACE2D.CONC_KAPPA_REF] if np.isfinite(clist[0])
                          else clist)
        else:
            pair_clist = clist
        for z in zlist:
            zn = max(float(z) / MACE2D.ZETA_SCALE, 1e-3)
            for cv in pair_clist:
                # Same composition as MACE2D._baseline_force: the zeta and
                # concentration factors multiply kappa0, and the clip is
                # applied once to the product.
                k_raw = kappa0[a, b] * zn ** q[a, b]
                if np.isfinite(cv):
                    # The model screens on c_eff = max(c_i, c_j) over the
                    # pair; a non-inward partner carries the placeholder
                    # CONC_KAPPA_REF under conc_inward_only.
                    c_eff = float(cv)
                    if conc_inward_only and (a != INWARD or b != INWARD):
                        c_eff = max(c_eff, MACE2D.CONC_KAPPA_REF)
                    c_ratio = max(c_eff / MACE2D.CONC_KAPPA_REF, 1e-3)
                    k_raw = k_raw * c_ratio ** p_c[a, b]
                if kappa_param == "log":
                    lo_l, hi_l = MACE2D.KAPPA_LOG_BOUNDS
                    w = MACE2D.KAPPA_SOFT_WIDTH
                    lk = np.log(max(k_raw, 1e-12))
                    llo, lhi = np.log(lo_l), np.log(hi_l)
                    lk = llo + w * np.logaddexp(0.0, (lk - llo) / w)
                    lk = lhi - w * np.logaddexp(0.0, (lhi - lk) / w)
                    k_eff = float(np.exp(lk))
                    lo_e, hi_e = lo_l, hi_l
                else:
                    k_eff = float(np.clip(k_raw, lo_e, hi_e))
                rows.append({"pair": pair, "zeta": float(z), "c": float(cv),
                             "kappa0": float(kappa0[a, b]),
                             "kappa_zeta_exp_q": float(q[a, b]),
                             "kappa_conc_exp_pc": float(p_c[a, b]),
                             "kappa_eff": k_eff,
                             "kappa_eff_clipped": bool(
                                 k_raw < lo_e or k_raw > hi_e),
                             # "power" stores its exponent n in kappa: no length
                             "screening_length": (np.nan if baseline_form == "power"
                                                  else 1.0 / k_eff),
                             "amp_zeta_exp_p": float(p_amp[a, b]),
                             "baseline_form": baseline_form,
                             "amp": float(amp[a, b]) if amp is not None else np.nan,
                             "elastic_B": (float(elastic[a, b])
                                           if elastic is not None else np.nan),
                             "conc_gain": float(gain[a, b]) if gain is not None else np.nan,
                             "c_factor_at_placeholder": float(c_fac_place[a, b]),
                             "conc_gain_clipped": bool(c_fac_clipped[a, b]),
                             "amp_eff_at_placeholder": (
                                 float(amp[a, b] * c_fac_place[a, b])
                                 if amp is not None else np.nan),
                             "amp_zeta": (float(amp[a, b] * c_fac_place[a, b]
                                                * (max(float(z) / MACE2D.ZETA_SCALE, 1e-3)
                                                   ** p_amp[a, b]))
                                          if amp is not None else np.nan),
                             "p_eff_on_i": float(p_amp[a, b] + _m[a]),
                             "p_eff_on_j": float(p_amp[a, b] + _m[b]),
                             "lvl_on_i": float(_a[a]),
                             "lvl_on_j": float(_a[b])})

    base, ext = os.path.splitext(output_csv)
    path = f"{base}_baseline_kappa{ext}"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Saved baseline screening table to {path}")
    if kc is not None:
        print("  kappa_ab(zeta, c) = kappa0_ab * (zeta/%g)^q_ab * (c/%g)^pc_ab"
              % (MACE2D.ZETA_SCALE, MACE2D.CONC_KAPPA_REF))
    else:
        print("  kappa_ab(zeta) = kappa0_ab * (zeta/%g)^q_ab" % MACE2D.ZETA_SCALE)
    for (a, b), pair in PAIR_NAMES.items():
        extra = ""
        if amp is not None:
            extra = (f"  amp={amp[a,b]:.4f}  c_fac={c_fac_place[a,b]:.3f}"
                     + ("  [GAIN CLIPPED]" if c_fac_clipped[a, b] else ""))
        if elastic is not None:
            extra += f"  B_elastic={elastic[a,b]:.4f}"
        pc_str = f"  p_c={p_c[a,b]:+.4f}" if kc is not None else ""
        print(f"    {pair:9s} kappa0={kappa0[a,b]:.4f}  q={q[a,b]:+.4f}{pc_str}  "
              f"p_amp={p_amp[a,b]:+.4f}{extra}")


def analyze_forces_pair_isolation(params, state, force_fn, f_mean, f_std,
                                  positions, types, output_csv, box_size,
                                  concentrations, num_pairs=50, n_background=30,
                                  zeta_value=None, c_mean=0.0, c_std=1.0,
                                  probe_seed=0, inward_only=False,
                                  no_conc=False, c_vals_inward=None,
                                  mask_isolation=False, probe_rmax=16.0):
    """
    Measures isolated pair forces and local concentration via inference in a random background.

    Sign convention of the output tables: F_mean > 0 means REPULSION (the pair
    lies along +x with particle 1 the source; the force on particle 0 is
    projected onto the unit vector pointing from particle 1 to particle 0).
    Every consumer that applies these tables as forces must respect this.

    c values in the output CSV are PHYSICAL concentrations; the model input is
    transformed with log1p + z-score using (c_mean, c_std) from training.

    With ``inward_only=False`` (legacy) both probe particles carry the same
    c_test. With ``inward_only=True`` (models trained with
    --conc_inward_only) c_test is applied only to probe members of species 1
    (+1 inward); non-inward members and non-inward background particles get
    the pinned placeholder c=1, matching the training input. Pairs without
    an inward member are then tabulated at the single placeholder value
    (c_local=1), since their force cannot depend on c by construction, while
    inward-involving pairs sweep a c grid matched to the observed inward-halo
    range. c_local in the CSV therefore means "concentration at the inward
    member(s)" in this mode.

    The random backgrounds are drawn from a generator seeded with
    ``probe_seed``, re-created on every call: two calls with the same seed
    (e.g. one per zeta on a multi-zeta model) evaluate the model on
    bit-identical configurations, so differences between the resulting tables
    are paired and probe sampling noise cancels out of zeta comparisons.
    """
    import jax
    import jax.numpy as jnp
    import pandas as pd

    PAIR_NAMES = {(0,0): "out-out", (0,1): "out-in", (0,2): "out-sad",
                  (1,1): "in-in", (1,2): "in-sad", (2,2): "sad-sad"}
    pair_types = [(0,0), (0,1), (0,2), (1,1), (1,2), (2,2)]
    results = []

    print("Pair-isolation analysis with concentration...")

    def norm_c(c):
        return (np.log1p(np.maximum(c, 0.0)) - c_mean) / c_std

    zeta_in = float(zeta_value) if zeta_value is not None else 0.0
    rng_np = np.random.default_rng(probe_seed)

    # Batched force evaluation: vmap over a leading "sample" axis so all
    # num_pairs random backgrounds for a given (pair, c, r) are evaluated in a
    # single GPU dispatch instead of one host-synced call each (~50x fewer
    # dispatches than the previous per-sample Python loop).
    batched_force_fn = jax.jit(jax.vmap(
        lambda p_pos, p_ty, p_de, p_vm: force_fn(
            params, state, p_pos, p_ty, p_de, zeta_in, p_vm),
        in_axes=(0, 0, 0, 0)))

    # We will measure forces at various r and concentration values for each pair
    rs = np.linspace(2.0, 16.0, 50)
    if probe_rmax > 16.0 + 1e-9:
        # v18: extend the legacy grid with the same 2/7 spacing (16 -> 20 is
        # 14 steps), keeping its first 50 points bit-identical.
        n_ext = int(round((probe_rmax - 16.0) * 49.0 / 14.0)) + 1
        rs = np.concatenate([rs, np.linspace(16.0, float(probe_rmax), n_ext)[1:]])
    elif probe_rmax < 16.0 - 1e-9:
        raise ValueError("probe_rmax below the legacy 16 is not supported")
    eval_N = n_background + 2

    for pair_idx, (t_i, t_j) in enumerate(pair_types):
        print(f"  Analysing {PAIR_NAMES[(t_i, t_j)]} ...")

        # Grid of c values to test
        pair_has_inward = 1 in (t_i, t_j)
        if no_conc:
            # Concentration disabled at training time: every node was pinned
            # to the placeholder c=1, so the force cannot depend on c. A
            # single placeholder row keeps the CSV schema unchanged.
            c_vals = np.array([1.0])
        elif inward_only:
            if pair_has_inward:
                # c at the inward member(s); default grid spans the observed
                # inward halo distribution (median ~3.4, p95 ~8 across zeta
                # runs). Callers doing a targeted reprobe (e.g. a finer c
                # sweep for one figure) can override via c_vals_inward.
                c_vals = (np.array([1.0, 2.0, 3.5, 5.0, 8.0])
                          if c_vals_inward is None else np.asarray(c_vals_inward))
            else:
                # No inward member -> no c dependence by construction; a
                # single placeholder row keeps the CSV schema unchanged.
                c_vals = np.array([1.0])
        else:
            c_vals = np.linspace(0.5, 3.5, 5)
        for c_test in c_vals:
            F_means = []
            F_stds = []
            C_locals = []

            for r in rs:
                # Build a batch of num_pairs independent random configurations
                pos_batch = rng_np.uniform(0, box_size, (num_pairs, eval_N, 2)).astype(np.float32)
                pos_batch[:, 0] = np.array([box_size / 2, box_size / 2])
                pos_batch[:, 1] = pos_batch[:, 0] + np.array([r, 0.0])

                # Exclude background particles near the test pair
                for s_i in range(num_pairs):
                    for bg_idx in range(2, eval_N):
                        for attempt in range(50):
                            p_bg = rng_np.uniform(0, box_size, 2)
                            d0 = np.linalg.norm(p_bg - pos_batch[s_i, 0])
                            d1 = np.linalg.norm(p_bg - pos_batch[s_i, 1])
                            if d0 > 18.0 and d1 > 18.0:
                                pos_batch[s_i, bg_idx] = p_bg
                                break

                types_batch = rng_np.integers(0, 3, size=(num_pairs, eval_N))
                types_batch[:, 0] = t_i
                types_batch[:, 1] = t_j

                dens_batch = np.ones((num_pairs, eval_N), dtype=np.float32)
                bg_c = rng_np.uniform(0.5, 3.0, size=(num_pairs, n_background))
                if no_conc:
                    # All nodes stay at the pinned placeholder c=1, matching
                    # the training input (normalizes to exactly 0). bg_c is
                    # still drawn so the RNG stream — and hence the random
                    # backgrounds — stay identical to conc-enabled runs.
                    pass
                elif inward_only:
                    # Match training: only inward nodes carry a varying c
                    dens_batch[:, 2:] = np.where(types_batch[:, 2:] == 1, bg_c, 1.0)
                    dens_batch[:, 0] = c_test if t_i == 1 else 1.0
                    dens_batch[:, 1] = c_test if t_j == 1 else 1.0
                else:
                    dens_batch[:, 2:] = bg_c
                    dens_batch[:, 0] = c_test
                    dens_batch[:, 1] = c_test
                dens_batch_model = norm_c(dens_batch)  # model expects transformed c

                # "Without" configuration: the partner must stop acting on
                # particle 0 without anything else about the scene changing.
                mask_with = np.ones((num_pairs, eval_N), dtype=np.float32)
                if mask_isolation:
                    # Delete the partner from the graph outright. Teleporting
                    # it (the legacy path below) is not an isolation: with
                    # cutoff=50 in a box of 100 and two message-passing layers
                    # it still reaches particle 0 along 2-hop paths through the
                    # background, and it lands in a region the 18-unit
                    # background exclusion never covered — a geometry-dependent
                    # bias that averaging over backgrounds does not remove.
                    pos_without = pos_batch
                    mask_without = mask_with.copy()
                    mask_without[:, 1] = 0.0
                else:
                    pos_without = pos_batch.copy()
                    pos_without[:, 1] = (pos_batch[:, 0] + np.array([box_size / 2, box_size / 2])) % box_size
                    mask_without = mask_with

                pred_with = np.array(batched_force_fn(
                    jnp.asarray(pos_batch), jnp.asarray(types_batch),
                    jnp.asarray(dens_batch_model), jnp.asarray(mask_with)))
                pred_without = np.array(batched_force_fn(
                    jnp.asarray(pos_without), jnp.asarray(types_batch),
                    jnp.asarray(dens_batch_model), jnp.asarray(mask_without)))

                # Un-normalize and isolate the pair force on particle 0
                pred_with = pred_with * f_std[None, None, :] + f_mean[None, None, :]
                pred_without = pred_without * f_std[None, None, :] + f_mean[None, None, :]
                delta_F = pred_with[:, 0, :] - pred_without[:, 0, :]  # (num_pairs, 2)
                # Particle 1 sits at +x of particle 0; repulsion pushes
                # particle 0 along -x, so F_proj = -delta_F_x is POSITIVE for
                # repulsion. This defines the table sign convention.
                F_proj = -delta_F[:, 0]  # (num_pairs,)

                F_means.append(float(np.mean(F_proj)))
                F_stds.append(float(np.std(F_proj)))
                C_locals.append(c_test)

            for r_val, fm, fs, cloc in zip(rs, F_means, F_stds, C_locals):
                results.append({
                    'pair': PAIR_NAMES[(t_i, t_j)],
                    'r': r_val,
                    'c_local': cloc,
                    'F_mean': fm,
                    'F_std': fs,
                    'count': num_pairs,
                    'type_i': t_i,
                    'type_j': t_j
                })

    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False)
    print(f"Saved {output_csv}")

    # Construct and return force_tables for verify_simulation
    force_tables = {}
    for (t_i, t_j) in pair_types:
        pair_rows = [res for res in results if res['type_i'] == t_i and res['type_j'] == t_j]
        r_unique = sorted(list(set(res['r'] for res in pair_rows)))
        means = []
        for r_val in r_unique:
            f_vals = [res['F_mean'] for res in pair_rows if res['r'] == r_val]
            means.append(np.mean(f_vals))
        force_tables[(t_i, t_j)] = (np.array(r_unique), np.array(means))

    return force_tables



if __name__ == "__main__":
    main()
