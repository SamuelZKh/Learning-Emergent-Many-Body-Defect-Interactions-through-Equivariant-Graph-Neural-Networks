#!/usr/bin/env python3
"""Data-driven model of how in-aster concentration changes as defects annihilate
(conc_dx01, all zetas) -- the c rule used by the conc_model particle-sim arm.

WHAT IS MEASURED (t >= t_common = 35.4, the particle sim's window)
  (a) Population law. Per frame, the in-aster count N_in and mean c_local.
      As in-asters annihilate the survivors' c rises: c_mean ~ N_in^-beta, i.e.
      the summed in-aster c goes as M ~ N_in^(1-beta) (beta = 1: every
      in-aster's c is handed on intact). Raw defects.csv, per-frame types.
  (b) Locality. Around each in-aster + saddle annihilation (tracks dying
      together, detect_events from analyse_conc_annihilation_response.py),
      the change of each surviving in-aster's c over T_resp frames, minus a
      random-time control in the same window, vs its distance d to the site:
      excess(d) = a exp(-d/lam) + b. "closure" = the summed excess over all
      survivors / the dying in-aster's c (1 = its c is handed on locally).
  (c) Cross-zeta model. beta(zeta), lam(zeta), A(zeta) as weighted linear fits
      over the trained zetas (a constant when the slope is < 2 se); zeta=17
      is held out and predicted.
  (d) Replay. The rule (ReactiveC in simulate_v15_dx01_defects.py) is run on
      the PDE's OWN in-aster track deaths from t_common, starting from the
      measured c; tracked survivors' predicted c vs measured, for frozen c,
      global release (lam = inf) and local release (lam(zeta)).

OUTPUT  scratch/conc_dx01/analysis/conc_model/: c_model.json (read by the
        sim), c_model_report.txt, c_vs_Nin.png, params_vs_zeta.png,
        event_kernel.png, replay_mean_c.png, replay_summary.png.

COMPUTE NODES ONLY (see submit_job_particle_sim_v15_dx01_conc.slurm).
"""

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.stats import pearsonr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
sys.path.insert(0, _HERE)
from simulate_v15_dx01_defects import (  # noqa: E402
    ARM_COLORS, BOX, C_MODEL_JSON, FID0, FID_STEP, HELD_ZETA, INK, SEEDS,
    TEXT2, TRAINED_ZETAS, ZETAS, ReactiveC, c_model_value,
    common_start_index, fid_to_t, grid_axes, legend_panel, load_frames,
    seed_dir, zeta_title)
from simulate_joint_defects import load_seed  # noqa: E402
from analyse_conc_annihilation_response import (  # noqa: E402
    collect_defect_response, detect_events, track_birth_death)

OUT_DIR = os.path.dirname(C_MODEL_JSON)
N_REF = 100.0                      # A = mean in-aster c at N_in = 100 (box 200)
D_EDGES = np.arange(0.0, 60.0 + 1e-9, 2.0)
MODEL_COLOR = ARM_COLORS["conc_model"]
VARIANTS = {"frozen": dict(color=ARM_COLORS["screened_tail"], ls="--"),
            "global": dict(color="#1baf7a", ls="-"),
            "local": dict(color=MODEL_COLOR, ls="-")}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--annih_dist", type=float, default=4.0,
                    help="max separation (cells) of an aster and a saddle "
                         "whose tracks end together to count as annihilating")
    ap.add_argument("--dt_tol", type=int, default=1)
    ap.add_argument("--T_resp", type=int, default=10,
                    help="frames after an event at which survivor dc is read")
    ap.add_argument("--r_max", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=32)
    return ap.parse_args()


# ──────────────────────────────────────────────────────────────────────────
# Per-seed measurements
# ──────────────────────────────────────────────────────────────────────────

def measure_seed(task):
    zeta, seed, s0, annih_dist, dt_tol, T_resp, r_max = task
    fids, frames = load_frames(zeta, seed)
    pop = []
    for k in range(s0, len(fids)):
        _, s, c = frames[k]
        c_in = c[s == 1]
        c_in = c_in[np.isfinite(c_in)]
        if len(c_in) >= 2:
            pop.append((k, len(c_in), c_in.mean()))

    sd = seed_dir(zeta, seed)
    positions, types, validity, c_traj, _, n_frames = load_seed(
        sd, os.path.join(sd, "_no_fields_"))
    events, _, _ = detect_events(positions, types, validity, BOX,
                                 annih_dist, dt_tol)
    events = [e for e in events if s0 < e["t0"] < n_frames - T_resp - 1]
    rng = np.random.default_rng(int(round(zeta * 10)) * 100 + int(seed.split("_")[1]))
    out = dict(zeta=zeta, seed=seed, pop=np.array(pop))
    for sp_plus in (0, 1):
        evs = [e for e in events if e["sp_plus"] == sp_plus]
        rows, _ = collect_defect_response(evs, positions, types, validity,
                                          c_traj, BOX, T_resp, r_max, rng, 0)
        rows = np.array(rows, float).reshape(-1, 4)
        # keep in-aster survivors: (dist, dt, dc)
        out[f"ev{sp_plus}"] = rows[rows[:, 0] == 1][:, 1:]
        out[f"n_ev{sp_plus}"] = len(evs)
        out[f"c_dying{sp_plus}"] = np.array(
            [c_traj[e["t0"], e["p"]] for e in evs if np.isfinite(c_traj[e["t0"], e["p"]])])

    # control: random in-aster (slot, frame) in the same window
    in_slots = np.where(types == 1)[0]
    ctrl = []
    for _ in range(20000):
        k = in_slots[rng.integers(len(in_slots))]
        t = int(rng.integers(s0 + 1, n_frames - T_resp))
        if validity[t - 1, k] and validity[t, k]:
            for dt in (1, 3, T_resp):
                if validity[t + dt, k]:
                    ctrl.append((dt, c_traj[t + dt, k] - c_traj[t - 1, k]))
    out["ctrl"] = np.array(ctrl, float).reshape(-1, 2)
    # mean in-aster number density in the window, for the closure integral
    out["n_in"] = np.mean([len(frames[k][1][frames[k][1] == 1])
                           for k in range(s0, len(fids))]) / BOX ** 2
    return out


# ──────────────────────────────────────────────────────────────────────────
# Replay of the rule on the PDE's own in-aster deaths
# ──────────────────────────────────────────────────────────────────────────

def replay_seed(task):
    zeta, seed, s0, variants = task
    sd = seed_dir(zeta, seed)
    positions, types, validity, c_traj, _, n_frames = load_seed(
        sd, os.path.join(sd, "_no_fields_"))
    slots = np.where(types == 1)[0]
    P, V, C = positions[:, slots], validity[:, slots], c_traj[:, slots]
    birth, death = track_birth_death(V)
    t_eval = [int(np.argmin(np.abs(fid_to_t(FID0 + FID_STEP * np.arange(n_frames)) - 100.0))),
              n_frames - 1]
    res = {}
    for name, rule in variants.items():
        alive = (birth <= s0) & (death >= s0)
        tracked = alive.copy()                 # alive since s0, never reset
        pred = np.where(alive, C[s0], np.nan)
        pred[alive & ~np.isfinite(pred)] = np.nanmean(C[s0][alive])
        mean_p, mean_m, per = [], [], {}
        for t in range(s0, n_frames):
            ok = alive & V[t] & np.isfinite(C[t])
            mean_p.append(np.nanmean(pred[ok]) if ok.any() else np.nan)
            mean_m.append(np.nanmean(C[t][ok]) if ok.any() else np.nan)
            if t in t_eval:
                m = ok & tracked
                per[t] = (pred[m].copy(), C[t][m].copy())
            if t == n_frames - 1:
                break
            for k in np.where(alive & (death == t))[0]:
                if rule is None:
                    alive[k] = False
                else:
                    rule.release(k, P[t], pred, alive)   # updates alive
            born = (birth == t + 1)
            fill = np.nanmean(pred[alive]) if alive.any() else np.nan
            pred[born] = np.where(np.isfinite(C[t + 1][born]), C[t + 1][born], fill)
            alive |= born
        res[name] = dict(mean_p=np.array(mean_p), mean_m=np.array(mean_m),
                         per=per)
    return zeta, seed, res, t_eval


# ──────────────────────────────────────────────────────────────────────────
# Fits
# ──────────────────────────────────────────────────────────────────────────

def fit_power(N, c):
    """ln c = ln A - beta ln(N/N_REF); returns beta, A, R^2."""
    x, y = np.log(N / N_REF), np.log(c)
    slope, icpt = np.polyfit(x, y, 1)
    resid = y - (slope * x + icpt)
    r2 = 1 - resid.var() / y.var()
    return -slope, np.exp(icpt), r2


def kernel(d, a, lam, b):
    return a * np.exp(-d / lam) + b


def fit_kernel(ev, ctrl, dt):
    """Binned survivor excess vs distance at lag dt, and its exp fit."""
    e = ev[ev[:, 1] == dt]
    cc = ctrl[ctrl[:, 0] == dt, 1]
    base, base_se = cc.mean(), cc.std() / np.sqrt(max(len(cc), 1))
    dc = 0.5 * (D_EDGES[1:] + D_EDGES[:-1])
    ex, se = np.full(len(dc), np.nan), np.full(len(dc), np.nan)
    for i in range(len(dc)):
        m = (e[:, 0] >= D_EDGES[i]) & (e[:, 0] < D_EDGES[i + 1])
        if m.sum() >= 10:
            ex[i] = e[m, 2].mean() - base
            se[i] = np.hypot(e[m, 2].std() / np.sqrt(m.sum()), base_se)
    ok = np.isfinite(ex)
    fit = dict(a=np.nan, lam=np.nan, b=np.nan, lam_se=np.nan, ok=False)
    try:
        p, cov = curve_fit(kernel, dc[ok], ex[ok], sigma=se[ok],
                           p0=(max(ex[ok][0], 1e-3), 10.0, 0.0),
                           bounds=([0, 0.5, -np.inf], [np.inf, 200.0, np.inf]))
        perr = np.sqrt(np.diag(cov))
        fit = dict(a=p[0], lam=p[1], b=p[2], lam_se=perr[1],
                   ok=bool(p[0] > 2 * perr[0] and p[1] < 150))
    except (RuntimeError, ValueError, TypeError):
        pass
    return dc, ex, se, fit


def smooth_fit(z, y, se):
    """Weighted linear fit in zeta; constant when the slope is < 2 se."""
    z, y, se = map(np.asarray, (z, y, se))
    w = 1.0 / np.maximum(se, 1e-9) ** 2
    X = np.column_stack([np.ones_like(z), z])
    cov = np.linalg.inv(X.T @ (X * w[:, None]))
    coef = cov @ X.T @ (w * y)
    if abs(coef[1]) < 2 * np.sqrt(cov[1, 1]):
        c0 = np.sum(w * y) / np.sum(w)
        return dict(coef=[float(c0)], se=[float(np.sqrt(1 / np.sum(w)))],
                    form="constant")
    return dict(coef=[float(coef[0]), float(coef[1])],
                se=[float(np.sqrt(cov[0, 0])), float(np.sqrt(cov[1, 1]))],
                form="linear in zeta")


# ──────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    s0 = common_start_index()
    t0 = float(fid_to_t(FID0 + FID_STEP * s0))
    tasks = [(z, s, s0, args.annih_dist, args.dt_tol, args.T_resp, args.r_max)
             for z in ZETAS for s in SEEDS if os.path.isdir(seed_dir(z, s))]
    t = time.time()
    with Pool(min(args.workers, len(tasks))) as pool:
        meas = pool.map(measure_seed, tasks)
    print(f"measured {len(meas)} seeds in {time.time() - t:.0f} s", flush=True)

    per_zeta, pops, kern = {}, {}, {}
    for z in ZETAS:
        ms = [m for m in meas if m["zeta"] == z]
        pop = np.concatenate([m["pop"] for m in ms])
        beta, A, r2 = fit_power(pop[:, 1], pop[:, 2])
        seed_fits = [fit_power(m["pop"][:, 1], m["pop"][:, 2]) for m in ms]
        b_se = np.std([f[0] for f in seed_fits], ddof=1) / np.sqrt(len(ms))
        A_se = np.std([f[1] for f in seed_fits], ddof=1) / np.sqrt(len(ms))
        ev = np.concatenate([m["ev1"] for m in ms])
        ctrl = np.concatenate([m["ctrl"] for m in ms])
        dcen, ex, se, kf = fit_kernel(ev, ctrl, args.T_resp)
        n_in = np.mean([m["n_in"] for m in ms])
        c_dying = np.concatenate([m["c_dying1"] for m in ms])
        # summed survivor excess over the whole disc / the dying c
        ok = np.isfinite(ex)
        area = np.pi * np.diff(D_EDGES ** 2)
        closure = np.nansum(np.where(ok, ex - (kf["b"] if kf["ok"] else 0.0), 0)
                            * area * n_in) / np.mean(c_dying)
        near = {}
        for dt in (1, 3, args.T_resp):
            e = ev[(ev[:, 1] == dt) & (ev[:, 0] < 6)]
            cc = ctrl[ctrl[:, 0] == dt, 1]
            near[dt] = float(e[:, 2].mean() - cc.mean()) if len(e) else np.nan
        ev0 = np.concatenate([m["ev0"] for m in ms])
        e0 = ev0[(ev0[:, 1] == args.T_resp) & (ev0[:, 0] < 6)]
        near_out = float(e0[:, 2].mean() - ctrl[ctrl[:, 0] == args.T_resp, 1].mean()) \
            if len(e0) else np.nan
        per_zeta[z] = dict(beta=beta, beta_se=b_se, A=A, A_se=A_se, r2=r2,
                           n_frames=len(pop), lam=kf["lam"], lam_se=kf["lam_se"],
                           kern_a=kf["a"], kern_b=kf["b"], kern_ok=kf["ok"],
                           closure=closure, c_dying=float(np.mean(c_dying)),
                           n_ev_in=int(sum(m["n_ev1"] for m in ms)),
                           n_ev_out=int(sum(m["n_ev0"] for m in ms)),
                           near_dt1=near[1], near_dt3=near[3],
                           near_dtT=near[args.T_resp], near_out_dtT=near_out)
        pops[z] = [m["pop"] for m in ms]
        kern[z] = (dcen, ex, se, kf)

    fit_z = [z for z in TRAINED_ZETAS]
    tab = pd.DataFrame(per_zeta).T
    tab.index.name = "zeta"
    model = {
        "form": "sum of in-aster c: M ~ N_in^(1-beta); a disappearing "
                "in-aster's c is released to survivors with weights "
                "exp(-d/lam), then all survivors scale by (N_new/N_old)^(1-beta)",
        "window_t": [t0, 1999.8], "start_index": s0, "box": BOX, "N_ref": N_REF,
        "fit_zetas": fit_z, "held_out_zeta": HELD_ZETA,
        "events": dict(annih_dist=args.annih_dist, dt_tol=args.dt_tol,
                       T_resp=args.T_resp, r_max=args.r_max),
        "per_zeta": {f"{z:g}": {k: (float(v) if not isinstance(v, (bool, np.bool_)) else bool(v))
                                for k, v in per_zeta[z].items()} for z in ZETAS},
    }
    tz = tab.loc[fit_z]
    model["beta"] = smooth_fit(tz.index.values.astype(float), tz.beta.values.astype(float),
                               tz.beta_se.values.astype(float))
    model["A"] = smooth_fit(tz.index.values.astype(float), tz.A.values.astype(float),
                            tz.A_se.values.astype(float))
    good = tz[tz.kern_ok.astype(bool)]
    if len(good) >= max(4, len(tz) // 2):
        model["lam"] = smooth_fit(good.index.values.astype(float),
                                  good.lam.values.astype(float),
                                  good.lam_se.values.astype(float))
        model["lam"]["global"] = False
    else:
        model["lam"] = {"global": True, "coef": [], "form": "global release (kernel unresolved)"}
    with open(C_MODEL_JSON, "w") as f:
        json.dump(model, f, indent=1)
    print(f"wrote {C_MODEL_JSON}")

    # ---- replay on the data's own deaths
    rtasks = []
    for z in ZETAS:
        variants = {"frozen": None,
                    "global": ReactiveC(c_model_value(model, "beta", z), np.inf),
                    "local": ReactiveC(c_model_value(model, "beta", z),
                                       c_model_value(model, "lam", z))}
        rtasks += [(z, s, s0, variants) for s in SEEDS
                   if os.path.isdir(seed_dir(z, s))]
    with Pool(min(args.workers, len(rtasks))) as pool:
        replays = pool.map(replay_seed, rtasks)
    rep_rows, rep_series = [], {}
    for z in ZETAS:
        rz = [r for r in replays if r[0] == z]
        t_eval = rz[0][3]
        for name in VARIANTS:
            series_p = np.nanmean([r[2][name]["mean_p"] for r in rz], 0)
            series_m = np.nanmean([r[2][name]["mean_m"] for r in rz], 0)
            rep_series[(z, name)] = (series_p, series_m)
            for te in t_eval:
                p = np.concatenate([r[2][name]["per"][te][0] for r in rz])
                m = np.concatenate([r[2][name]["per"][te][1] for r in rz])
                ok = np.isfinite(p) & np.isfinite(m)
                rep_rows.append(dict(
                    zeta=z, variant=name, t=float(fid_to_t(FID0 + FID_STEP * te)),
                    n=int(ok.sum()), ratio_of_means=p[ok].mean() / m[ok].mean(),
                    pearson_r=pearsonr(p[ok], m[ok])[0] if ok.sum() > 2 else np.nan,
                    rmse=np.sqrt(np.mean((p[ok] - m[ok]) ** 2)),
                    rel_rmse=np.sqrt(np.mean((p[ok] - m[ok]) ** 2)) / m[ok].mean()))
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(os.path.join(OUT_DIR, "replay_metrics.csv"), index=False)
    tab.to_csv(os.path.join(OUT_DIR, "c_model_per_zeta.csv"))

    write_report(model, tab, rep, args)
    plot_c_vs_N(model, pops, per_zeta)
    plot_params(model, tab)
    plot_kernels(kern, per_zeta, args)
    plot_replay(rep_series, rep, s0)


def write_report(model, tab, rep, args):
    L = ["In-aster concentration model (conc_dx01, t >= %.1f)" % model["window_t"][0],
         model["form"], "",
         f"{'zeta':>5s} {'beta':>6s} {'se':>5s} {'R2':>5s} {'A':>6s} "
         f"{'lam':>6s} {'se':>5s} {'kern':>5s} {'closure':>7s} {'c_dying':>7s} "
         f"{'n_ev_in':>7s} {'near1':>6s} {'near3':>6s} {'nearT':>6s} {'out_T':>6s}"]
    for z, r in tab.iterrows():
        L.append(f"{z:5g}{'*' if z == HELD_ZETA else ' '}{r.beta:5.3f} {r.beta_se:5.3f} "
                 f"{r.r2:5.2f} {r.A:6.2f} {r.lam:6.1f} {r.lam_se:5.1f} "
                 f"{'ok' if r.kern_ok else 'no':>5s} {r.closure:7.2f} {r.c_dying:7.2f} "
                 f"{int(r.n_ev_in):7d} {r.near_dt1:6.2f} {r.near_dt3:6.2f} "
                 f"{r.near_dtT:6.2f} {r.near_out_dtT:6.2f}")
    L.append("")
    for name in ("beta", "lam", "A"):
        m = model[name]
        if m.get("global"):
            L.append(f"{name}: {m['form']}")
        else:
            L.append(f"{name}(zeta) = " + " + ".join(
                f"{c:.4g}" + ("" if i == 0 else " zeta") for i, c in enumerate(m["coef"]))
                + f"   [{m['form']}; se {', '.join(f'{s:.2g}' for s in m['se'])}]")
    h = tab.loc[HELD_ZETA]
    L += ["", f"held-out zeta={HELD_ZETA:g}: beta fit {h.beta:.3f} +- {h.beta_se:.3f} vs "
          f"model {c_model_value(model, 'beta', HELD_ZETA):.3f}; A fit {h.A:.2f} vs "
          f"model {c_model_value(model, 'A', HELD_ZETA):.2f}; lam fit {h.lam:.1f} vs "
          f"model {c_model_value(model, 'lam', HELD_ZETA):.1f}", "",
          "replay on the PDE's own in-aster deaths (tracked survivors):",
          rep.pivot_table(index=["zeta", "t"], columns="variant",
                          values=["ratio_of_means", "pearson_r", "rel_rmse"]).round(3)
          .to_string(), "",
          "columns: beta, A (mean c at N_in=100) from ln c = ln A - beta ln(N_in/100) "
          "over pooled seeds; lam/kern = exp fit of the in-aster survivor excess "
          f"at dt={args.T_resp} frames; closure = summed excess / dying in-aster c; "
          "near1/3/T = excess within d<6 at dt=1,3,T after an in-aster event; "
          "out_T = same after an out-aster event (not modelled). * = held out."]
    txt = "\n".join(L)
    with open(os.path.join(OUT_DIR, "c_model_report.txt"), "w") as f:
        f.write(txt + "\n")
    print(txt)


def plot_c_vs_N(model, pops, per_zeta):
    fig, axes = grid_axes(len(ZETAS))
    for ax, z in zip(axes, ZETAS):
        for p in pops[z]:
            ax.plot(p[:, 1], p[:, 2], ".", ms=1.5, color=INK, alpha=0.25)
        N = np.geomspace(min(p[:, 1].min() for p in pops[z]),
                         max(p[:, 1].max() for p in pops[z]), 50)
        r = per_zeta[z]
        h1, = ax.plot(N, r["A"] * (N / N_REF) ** -r["beta"], color=TEXT2, lw=1.5, ls="--")
        h2, = ax.plot(N, c_model_value(model, "A", z)
                      * (N / N_REF) ** -c_model_value(model, "beta", z),
                      color=MODEL_COLOR, lw=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(zeta_title(z))
        ax.set_xlabel("in-aster count N_in")
        ax.set_ylabel("mean in-aster c")
        ax.text(0.97, 0.96, f"β = {r['beta']:.2f}, R² = {r['r2']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, color=TEXT2)
    h0, = axes[0].plot([], [], ".", color=INK, ms=4)
    legend_panel(fig, axes, len(ZETAS), [h0, h1, h2],
                 ["PDE frames (5 seeds, t ≥ 35.4)", "fit at this ζ",
                  "cross-ζ model"])
    fig.suptitle("In-aster concentration rises as in-asters annihilate: "
                 "c ∝ N_in^−β", y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "c_vs_Nin.png"), bbox_inches="tight")
    plt.close(fig)


def plot_params(model, tab):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    zz = np.linspace(min(ZETAS), max(ZETAS), 100)
    for ax, (name, se, lab) in zip(axes, [("beta", "beta_se", "β  (c ∝ N_in^−β)"),
                                          ("lam", "lam_se", "λ  release length (cells)"),
                                          ("A", "A_se", "A  = mean c at N_in = 100")]):
        for z, r in tab.iterrows():
            held = z == HELD_ZETA
            bad = name == "lam" and not r.kern_ok
            ax.errorbar(z, r[name], yerr=r[se], fmt="o", ms=5, color=INK,
                        mfc="none" if (held or bad) else INK, capsize=2, lw=1)
        m = model[name]
        if not m.get("global"):
            ax.plot(zz, [c_model_value(model, name, z) for z in zz],
                    color=MODEL_COLOR, lw=2)
        ax.set_xlabel("ζ")
        ax.set_title(lab)
    axes[1].text(0.02, 0.02, "hollow: held-out ζ = 17 / unresolved kernel",
                 transform=axes[1].transAxes, fontsize=7, color=TEXT2)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "params_vs_zeta.png"))
    plt.close(fig)


def plot_kernels(kern, per_zeta, args):
    from matplotlib.lines import Line2D
    fig, axes = grid_axes(len(ZETAS))
    for ax, z in zip(axes, ZETAS):
        dc, ex, se, kf = kern[z]
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.errorbar(dc, ex, yerr=se, fmt="o", ms=3, color=INK, lw=1)
        dd = np.linspace(0, D_EDGES[-1], 200)
        if np.isfinite(kf["lam"]):
            ax.plot(dd, kernel(dd, kf["a"], kf["lam"], kf["b"]), color=MODEL_COLOR,
                    lw=2, ls="-" if kf["ok"] else ":")
        r = per_zeta[z]
        ax.text(0.97, 0.96, f"λ = {r['lam']:.1f} ± {r['lam_se']:.1f}\n"
                f"closure {r['closure']:.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7, color=TEXT2)
        ax.set_title(zeta_title(z))
        ax.set_xlabel("distance to annihilation site (cells)")
        ax.set_ylabel(f"extra Δc after {args.T_resp} frames")
    legend_panel(fig, axes, len(ZETAS),
                 [Line2D([], [], color=INK, marker="o", ms=3, lw=1),
                  Line2D([], [], color=MODEL_COLOR, lw=2)],
                 ["in-aster survivors, minus random-time control",
                  "a·exp(−d/λ) + b (dotted: unresolved)"])
    fig.suptitle("Where an annihilated in-aster's concentration goes", y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "event_kernel.png"), bbox_inches="tight")
    plt.close(fig)


def plot_replay(series, rep, s0):
    fig, axes = grid_axes(len(ZETAS))
    for ax, z in zip(axes, ZETAS):
        pm = series[(z, "frozen")][1]
        t = fid_to_t(FID0 + FID_STEP * (s0 + np.arange(len(pm))))
        hs = [ax.plot(t, pm, color=INK, lw=2)[0]]
        for name, st in VARIANTS.items():
            hs.append(ax.plot(t, series[(z, name)][0], lw=2, **st)[0])
        ax.set_xlim(0, t[-1])
        ax.set_ylim(bottom=0)
        ax.set_title(zeta_title(z))
        ax.set_xlabel("t")
        ax.set_ylabel("mean in-aster c")
    legend_panel(fig, axes, len(ZETAS), hs,
                 ["PDE measured", "replay: c frozen", "replay: global release",
                  "replay: local release (model)"])
    fig.suptitle("Replaying the c rule on the PDE's own in-aster deaths", y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "replay_mean_c.png"), bbox_inches="tight")
    plt.close(fig)

    t_end = rep.t.max()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    for name, st in VARIANTS.items():
        m = rep[(rep.variant == name) & (rep.t == t_end)].sort_values("zeta")
        axes[0].plot(m.zeta, m.pearson_r, marker="o", ms=5, lw=2, label=name, **st)
        axes[1].plot(m.zeta, m.ratio_of_means, marker="o", ms=5, lw=2, label=name, **st)
    axes[1].axhline(1.0, color=TEXT2, lw=0.8)
    axes[0].set_title(f"per-defect Pearson r, predicted vs measured c (t = {t_end:.0f})")
    axes[1].set_title("mean predicted / mean measured c")
    for ax in axes:
        ax.set_xlabel("ζ")
        ax.axvline(HELD_ZETA, color=TEXT2, lw=0.8, ls=":")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "replay_summary.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
