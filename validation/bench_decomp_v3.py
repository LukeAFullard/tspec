"""Pre-registered validation 3: is harmonics + robust LOWESS the best decomposition?

Implements ``validation/decomposition_heldout_plan_3.md``.

    OMP_NUM_THREADS=1 MPLBACKEND=Agg python validation/bench_decomp_v3.py
"""

from __future__ import annotations

import glob
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline
from scipy.special import i0
from scipy.stats import t as t_dist
from statsmodels.nonparametric.smoothers_lowess import lowess

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "audit" / "independent_2026_11"))
import bench_decomp_heldout as B  # noqa: E402
import p23_robuststl_ct as RS  # noqa: E402
import wrtds_like as W  # noqa: E402

import tspec  # noqa: E402

warnings.filterwarnings("ignore")
REPORTS = B.REPORTS
PANEL = HERE / "data" / "wq_panel"
YD = 365.2425
NREP = int(os.environ.get("V3_NREP", "100"))
PROCS = int(os.environ.get("V3_PROCS", "4"))
SYN_METHODS = ["HLR", "HL", "GAM", "tspec", "STL", "WRTDS"]
REAL_METHODS = SYN_METHODS + ["RobustSTL"]


# ----------------------------------------------------------------------------- methods
def harm(t):
    return np.column_stack([f(2 * np.pi * k * t) for k in range(1, 5) for f in (np.cos, np.sin)])


def hl_fit(t, y, targets, robust):
    frac = min(1.0, 3.0 / (t[-1] - t[0]))
    it = 3 if robust else 0
    H = np.column_stack([np.ones_like(t), harm(t)])
    trend = lowess(y, t, frac=frac, it=it, return_sorted=False)
    for _ in range(3):
        beta = np.linalg.lstsq(H, y - trend, rcond=None)[0]
        seas = H[:, 1:] @ beta[1:]
        trend = lowess(y - seas, t, frac=frac, it=it, return_sorted=False)
    beta = np.linalg.lstsq(H, y - trend, rcond=None)[0]
    return np.interp(targets, t, trend), harm(targets) @ beta[1:]


def gam_fit(t, y, targets):
    lo, hi = float(t[0]), float(t[-1])
    nk = max(4, int(np.ceil((hi - lo) / 0.5)))
    inner = np.linspace(lo, hi, nk + 1)
    knots = np.r_[[lo] * 3, inner, [hi] * 3]
    Bm = BSpline.design_matrix(np.clip(t, lo, hi), knots, 3).toarray()
    nb = Bm.shape[1]
    X = np.column_stack([Bm, harm(t)])
    D = np.diff(np.eye(nb), 2, axis=0)
    P = np.zeros((X.shape[1], X.shape[1]))
    P[:nb, :nb] = D.T @ D
    XtX, Xty = X.T @ X, X.T @ y
    best = None
    for lam in np.logspace(-3, 4, 15):
        A = XtX + lam * P + 1e-10 * np.eye(X.shape[1])
        theta = np.linalg.solve(A, Xty)
        edf = np.trace(np.linalg.solve(A, XtX))
        rss = float(np.sum((y - X @ theta) ** 2))
        gcv = y.size * rss / max(y.size - edf, 1.0) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, theta)
    theta = best[1]
    Bt = BSpline.design_matrix(np.clip(targets, lo, hi), knots, 3).toarray()
    return Bt @ theta[:nb], harm(targets) @ theta[nb:]


def stl_fit(t, y, targets):
    g, gy = B.stl_grid_series(t, y, "bin")
    from statsmodels.tsa.seasonal import STL

    r = STL(gy, period=12, robust=True).fit()
    return np.interp(targets, g, np.asarray(r.trend)), np.interp(targets, g, np.asarray(r.seasonal))


def wrtds_fit(t, y, targets):
    f = W.wrtds_surface(t, y, targets)
    return f, np.zeros_like(f)  # total only (WRTDS has no separate components at arbitrary times)


def tspec_fit(t, y, cens, targets, at_obs):
    kw = {"season": "ols"}
    if cens is not None and cens.any():
        kw["censor_status"] = np.where(cens, -1, 0)
    if at_obs:
        d = tspec.just_decompose(t, y, **kw)
        return d.trend, d.seasonal
    d = tspec.just_decompose(t, y, eval_times=targets, **kw)
    return d.trend_reg, d.seasonal_reg


def robuststl_fit(t, y, targets):
    f = RS.fit_predict(t, y, targets)
    return f, np.zeros_like(f)


def run_method(m, t, y_tspec, y_other, cens, targets, at_obs):
    if m == "tspec":
        return tspec_fit(t, y_tspec, cens, targets, at_obs)
    if m == "HLR":
        return hl_fit(t, y_other, targets, True)
    if m == "HL":
        return hl_fit(t, y_other, targets, False)
    if m == "GAM":
        return gam_fit(t, y_other, targets)
    if m == "STL":
        return stl_fit(t, y_other, targets)
    if m == "WRTDS":
        return wrtds_fit(t, y_other, targets)
    if m == "RobustSTL":
        return robuststl_fit(t, y_other, targets)
    raise ValueError(m)


# ----------------------------------------------------------------------------- synthetic
_REAL_TIMES = {}


def real_times(site):
    if site not in _REAL_TIMES:
        d = pd.read_csv(PANEL / f"{site}_00631.csv", parse_dates=["date"])
        tt = B.to_decimal_year(d["date"])
        _REAL_TIMES[site] = tt[tt >= tt[-1] - 25]
    return _REAL_TIMES[site].copy()


def design(k, rng):
    t0 = 2000.0
    span = 25.0
    if k == 2:
        t = t0 + (np.arange(300) + 0.5) / 12
    elif k in (3, 20):
        t = np.sort(t0 + rng.uniform(0, span, rng.poisson(100)))
    elif k in (4, 19):
        routine = t0 + (np.arange(300) + 0.5) / 12
        ev = [t0 + yr + rng.uniform(0, 1) + rng.uniform(0, rng.uniform(2, 5) / YD, rng.integers(3, 7))
              for yr in range(25) for _ in range(6)]
        t = np.unique(np.concatenate([routine, *ev]))
        t = t[t < t0 + span]
    elif k == 5:
        m = np.arange(300)
        t = t0 + (m + 0.5) / 12
        t = t[rng.random(300) < np.where(np.isin(m % 12, [11, 0, 1]), 0.25, 1.0)]
    elif k == 7:
        t = real_times("01646580")
    elif k == 8:
        t = real_times("05465500")
    else:
        t = np.sort(t0 + rng.uniform(0, span, rng.poisson(300)))
        if k == 6:
            mid = t[0] + (t[-1] - t[0]) / 2
            t = t[(t < mid - 1.5) | (t > mid + 1.5)]
    t0, L = float(t[0]), float(t[-1] - t[0])
    u = (t - t0) / L
    trend = 0.02 * (t - t0) + 0.3 * np.sin(2 * np.pi * (t - t0) / 11)
    if k in (12, 20):
        trend = trend + 0.6 * (u >= 0.5)
    if k == 13:
        trend = trend + 0.3 * np.sin(2 * np.pi * (t - t0) / 4)
    seas = 0.6 * np.cos(2 * np.pi * t) + 0.2 * np.sin(4 * np.pi * t + 0.5)
    if k in (9, 19):
        a, ph = 0.3 + 0.6 * u, 1.0 * u
        seas = a * np.cos(2 * np.pi * t - ph) / 0.6 * 0.6 + 0.2 * a / 0.6 * np.sin(4 * np.pi * t + 0.5 - 2 * ph)
    if k == 10:
        seas = 0.9 * (np.exp(5 * np.cos(2 * np.pi * (t - 0.3))) - i0(5)) / (np.exp(5) - i0(5))
    if k == 11:
        late = u >= 0.5
        s2 = 1.5 * (0.6 * np.cos(2 * np.pi * (t - 0.25)) + 0.2 * np.sin(4 * np.pi * (t - 0.25) + 0.5))
        seas = np.where(late, s2, seas)
    sd = 0.3
    if k == 14 or k == 20:
        e = sd * rng.standard_t(3, t.size) / np.sqrt(3)
    elif k == 16:
        e = B.ou(t, 45 / YD, sd, rng)
    elif k == 17:
        f = 1 + 0.8 * np.cos(2 * np.pi * t)
        e = sd * f / np.mean(f) * rng.normal(size=t.size)
    else:
        e = sd * rng.normal(size=t.size)
    if k in (15, 19):
        e = e - 1.0 * (rng.random(t.size) < 0.10)
    y = trend + seas + e
    cens = np.zeros(t.size, bool)
    y_other = y.copy()
    y_tspec = y.copy()
    if k == 18:
        dl = np.quantile(y, 0.25)
        cens = y < dl
        y_tspec = np.where(cens, dl, y)
        y_other = np.where(cens, dl - np.log(2), y)  # half the DL on the concentration scale
    return t, trend, seas, y_tspec, y_other, cens


def syn_job(args):
    k, rep = args
    rng = np.random.default_rng(990_000 + 1_000 * k + rep)
    t, tr, se, yt, yo, cens = design(k, rng)
    out = {}
    for m in SYN_METHODS:
        try:
            T, S = run_method(m, t, yt, yo, cens, t, True)
        except Exception:  # noqa: BLE001 - a failure is a result; recorded as NaN and counted
            out[m] = (np.nan, np.nan, np.nan)
            continue
        sig = T + S
        out[m] = (B.rmse(sig, tr + se), B.rmse(T, tr) if m not in ("WRTDS",) else np.nan,
                  B.rmse(S, se) if m not in ("WRTDS",) else np.nan)
    return out


# ----------------------------------------------------------------------------- real
def panel():
    recs = []
    for f in sorted(glob.glob(str(PANEL / "*.csv"))):
        d = pd.read_csv(f, parse_dates=["date"])
        d["t"] = B.to_decimal_year(d["date"])
        recs.append((Path(f).stem, d))
    return recs


_PANEL = None


def real_job(args):
    k, split = args
    global _PANEL
    if _PANEL is None:
        _PANEL = panel()
    name, d = _PANEL[k]
    t = d["t"].to_numpy()
    v = d["value"].to_numpy()
    cens = d["censored"].to_numpy().astype(bool)
    y = np.log(v)
    y_half = np.where(cens, np.log(0.5 * v), y)
    rng = np.random.default_rng(995_000 + 1_000 * k + split)
    test = rng.random(t.size) < 0.20
    tr = ~test
    tt = t[tr]
    score = test & ~cens & (t >= tt[0]) & (t <= tt[-1])
    out = {}
    for m in REAL_METHODS:
        t1 = time.perf_counter()
        try:
            T, S = run_method(m, tt, y[tr], y_half[tr], cens[tr], t[score], False)
        except Exception:  # noqa: BLE001
            out[m] = (np.nan, np.nan, 1.0, time.perf_counter() - t1)
            continue
        p = T + S
        ok = np.isfinite(p)
        out[m] = (float(np.sqrt(np.mean((p[ok] - y[score][ok]) ** 2))), float(np.median(np.abs(p[ok] - y[score][ok]))),
                  float(np.mean(~ok)), time.perf_counter() - t1)
    return k, split, out


def nb_test(a, b, ratio=0.25):
    d = np.asarray(a) - np.asarray(b)
    J = d.size
    s2 = np.var(d, ddof=1)
    if s2 == 0:
        return 0.0, 1.0
    tstat = d.mean() / np.sqrt((1 / J + ratio) * s2)
    return float(tstat), float(2 * t_dist.sf(abs(tstat), J - 1))


def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (p.size - i) * p[j]))
        adj[j] = run
    return adj


def main():
    t_start = time.time()
    res = {"synthetic": {}, "real": {}}
    for k in range(1, 21):
        with mp.get_context("fork").Pool(PROCS) as p:
            rows = p.map(syn_job, [(k, r) for r in range(NREP)])
        res["synthetic"][f"D{k:02d}"] = {m: np.array([r[m] for r in rows]).tolist() for m in SYN_METHODS}
        arr = {m: np.array(res["synthetic"][f"D{k:02d}"][m])[:, 0] for m in SYN_METHODS}
        print(f"D{k:02d} " + " ".join(f"{m} {np.nanmean(v):.4f}" + (f"(fail {np.isnan(v).sum()})" if np.isnan(v).any() else "")
                                      for m, v in arr.items()), flush=True)
    recs = panel()
    jobs = [(k, s) for k in range(len(recs)) for s in range(20)]
    with mp.get_context("fork").Pool(PROCS) as p:
        rows = p.map(real_job, jobs, chunksize=1)
    for k, (name, d) in enumerate(recs):
        rr = [r for r in rows if r[0] == k]
        res["real"][name] = {m: [r[2][m] for r in sorted(rr, key=lambda x: x[1])] for m in REAL_METHODS}
        res["real"][name]["_n"] = int(len(d))
        means = {m: np.nanmean([x[0] for x in res["real"][name][m]]) for m in REAL_METHODS}
        print(f"{name} n={len(d)} " + " ".join(f"{m} {v:.4f}" for m, v in means.items()), flush=True)

    # decisions
    syn_best = {}
    for dk, v in res["synthetic"].items():
        means = {m: float(np.nanmean(np.array(v[m])[:, 0])) for m in SYN_METHODS}
        fails = {m: int(np.isnan(np.array(v[m])[:, 0]).sum()) for m in SYN_METHODS}
        lo = min(means.values())
        syn_best[dk] = dict(means=means, failures=fails, winner=min(means, key=means.get),
                            hlr_best=bool(means["HLR"] <= 1.05 * lo))
    n_syn = sum(x["hlr_best"] for x in syn_best.values())
    real_dec = {}
    lowest_counts = {m: 0 for m in REAL_METHODS}
    beaten = 0
    for name, v in res["real"].items():
        hl = [x[0] for x in v["HLR"]]
        comps = [m for m in REAL_METHODS if m != "HLR"]
        ok = [i for i in range(len(hl)) if all(np.isfinite(v[m][i][0]) for m in REAL_METHODS)]
        tests = {m: nb_test([v[m][i][0] for i in ok], [hl[i] for i in ok]) for m in comps}
        padj = dict(zip(comps, holm([tests[m][1] for m in comps]), strict=True))
        means = {m: float(np.nanmean([x[0] for x in v[m]])) for m in REAL_METHODS}
        better = [m for m in comps if padj[m] < 0.05 and tests[m][0] < 0]
        worse = [m for m in comps if padj[m] < 0.05 and tests[m][0] > 0]
        lowest_counts[min(means, key=means.get)] += 1
        beaten += bool(better)
        real_dec[name] = dict(means=means, significantly_better_than_HLR=better, significantly_worse_than_HLR=worse,
                              padj={m: float(padj[m]) for m in comps})
    most = max(lowest_counts, key=lowest_counts.get)
    syn_pass = n_syn >= 16
    real_pass = beaten <= 2 and lowest_counts["HLR"] > max(c for m, c in lowest_counts.items() if m != "HLR")
    res["decision"] = dict(synthetic_hlr_best=n_syn, synthetic_pass=syn_pass, real_beaten=beaten,
                           real_lowest_counts=lowest_counts, real_pass=real_pass,
                           recommend_HLR=bool(syn_pass and real_pass), most_lowest=most)
    res["synthetic_summary"] = syn_best
    res["real_summary"] = real_dec
    res["wall"] = time.time() - t_start
    (REPORTS / "decomp_v3_results.json").write_text(json.dumps(res, indent=0, default=float))
    print(json.dumps(res["decision"], indent=1), flush=True)


if __name__ == "__main__":
    main()
