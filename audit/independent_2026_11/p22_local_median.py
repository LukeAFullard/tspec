"""P22: continuous-time local-median backfitting (LMB) on the two real nitrate records.

Settings fixed before running (no tuning):
  trend     = weighted median of (y - S) with tricube weights in time, half-window 1.5 yr
  seasonal  = weighted median of (y - T) with tricube weights in seasonal phase (half-window 1/12 yr)
              times tricube weights in time (half-window 3.5 yr), re-centred by its local annual mean
  3 backfitting passes; all distances in continuous time (no grid, no interpolation).
Scored with the registered 20 random 80/20 splits of validation 1/2 (held-out RMSE and MAE of
ln concentration), against STL, WRTDS-style, harmonics+LOWESS (plain and robust) and tspec.
"""
import json
import sys

import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess

sys.path.insert(0, "../../validation")
import bench_decomp_heldout as B  # noqa: E402
import bench_decomp_heldout_2 as C  # noqa: E402
import wrtds_like as W  # noqa: E402

import tspec  # noqa: E402

H_T, H_PHASE, H_SEAS, PASSES = 1.5, 1.0 / 12.0, 3.5, 3


def tricube(d):
    d = np.clip(np.abs(d), 0.0, 1.0)
    return (1.0 - d ** 3) ** 3


def wmedian(values, weights):
    """Row-wise weighted median: values (n,), weights (m, n) -> (m,)."""
    o = np.argsort(values)
    v, w = values[o], weights[:, o]
    cw = np.cumsum(w, axis=1)
    half = 0.5 * cw[:, -1:]
    idx = np.argmax(cw >= half, axis=1)
    return v[idx]


def phase_dist(a, b):
    d = np.abs((a[:, None] - b[None, :]) % 1.0)
    return np.minimum(d, 1.0 - d)


def weights_trend(targets, t):
    w = tricube((targets[:, None] - t[None, :]) / H_T)
    return np.where(w.sum(1, keepdims=True) > 0, w, 1.0)


def weights_seas(targets, t):
    w = tricube(phase_dist(targets, t) / H_PHASE) * tricube((targets[:, None] - t[None, :]) / H_SEAS)
    return np.where(w.sum(1, keepdims=True) > 0, w, 1.0)


def lmb_fit(t, y):
    S = np.zeros_like(y)
    for _ in range(PASSES):
        T = wmedian(y - S, weights_trend(t, t))
        S = wmedian(y - T, weights_seas(t, t))
        # re-centre: remove the local annual mean of the seasonal component
        S = S - (tricube((t[:, None] - t[None, :]) / 0.5) * S[None, :]).sum(1) / tricube((t[:, None] - t[None, :]) / 0.5).sum(1)
    return T, S


def lmb_predict(t, y, targets):
    T, S = lmb_fit(t, y)
    T_new = wmedian(y - S, weights_trend(targets, t))
    S_raw = wmedian(y - T, weights_seas(targets, t))
    # same re-centring, using the training seasonal values around each target
    wc = tricube((targets[:, None] - t[None, :]) / 0.5)
    S_new = S_raw - (wc * S[None, :]).sum(1) / np.maximum(wc.sum(1), 1e-12)
    return T_new + S_new


def harm_lowess_pred(tt, ys, targets, robust):
    frac = min(1.0, 3.0 / (tt[-1] - tt[0]))
    X = B.harm_design(tt)
    it = 3 if robust else 0
    trend = lowess(ys, tt, frac=frac, it=it, return_sorted=False)
    for _ in range(3):
        beta = np.linalg.lstsq(X, ys - trend, rcond=None)[0]
        seas = X[:, 1:] @ beta[1:]
        trend = lowess(ys - seas, tt, frac=frac, it=it, return_sorted=False)
    coef = np.linalg.lstsq(X, ys - trend, rcond=None)[0]
    return np.interp(targets, tt, trend) + B.harm_design(targets)[:, 1:] @ coef[1:]


def cv(d, seed0):
    t = d["t"].to_numpy()
    y = np.log(d["value"].to_numpy())
    cens = d["censored"].to_numpy().astype(bool)
    y_sub = np.where(cens, np.log(0.5 * d["value"].to_numpy()), y)
    names = ["lmb", "harm_lowess", "harm_lowess_robust", "stl_bin", "wrtds", "tspec_ols"]
    rm = {k: [] for k in names}
    ma = {k: [] for k in names}
    for split in range(20):
        rng = np.random.default_rng(seed0 + split)
        test = rng.random(t.size) < 0.20
        tr = ~test
        tt, ys = t[tr], y_sub[tr]
        score = test & ~cens & (t >= tt[0]) & (t <= tt[-1])
        tg, yg = t[score], y[score]
        preds = {
            "lmb": lmb_predict(tt, ys, tg),
            "harm_lowess": harm_lowess_pred(tt, ys, tg, False),
            "harm_lowess_robust": harm_lowess_pred(tt, ys, tg, True),
            "wrtds": W.wrtds_surface(tt, ys, tg),
        }
        r = B.run_stl(tt, ys, "bin")
        preds["stl_bin"] = np.interp(tg, r["grid"], r["trend_grid"]) + np.interp(tg, r["grid"], r["seas_grid"])
        kw = {"season": "ols"}
        if cens[tr].any():
            kw["censor_status"] = np.where(cens[tr], -1, 0)
        dd = tspec.just_decompose(tt, y[tr], eval_times=tg, **kw)
        preds["tspec_ols"] = dd.trend_reg + dd.seasonal_reg
        for k, p in preds.items():
            rm[k].append(float(np.sqrt(np.mean((p - yg) ** 2))))
            ma[k].append(float(np.median(np.abs(p - yg))))
    return {k: dict(rmse=float(np.mean(rm[k])), rmse_sd=float(np.std(rm[k])), medae=float(np.mean(ma[k])),
                    medae_sd=float(np.std(ma[k])),
                    lmb_better_rmse_splits=int(np.sum(np.array(rm["lmb"]) < np.array(rm[k]))) if k != "lmb" else None)
            for k in names}


out = {"Conowingo": cv(C.conowingo(), 950_000), "Choptank": cv(B.choptank(), 920_000)}
for rec, r in out.items():
    print(rec)
    for k, v in r.items():
        extra = "" if v["lmb_better_rmse_splits"] is None else f"  (LMB lower RMSE in {v['lmb_better_rmse_splits']}/20 splits)"
        print(f"  {k:<20} RMSE {v['rmse']:.4f} ± {v['rmse_sd']:.4f}   median|err| {v['medae']:.4f} ± {v['medae_sd']:.4f}{extra}")
json.dump(out, open("p22_results.json", "w"), indent=1)
