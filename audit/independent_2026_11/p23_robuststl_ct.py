"""P23: continuous-time adaptation of RobustSTL (Wen et al., AAAI 2019) on the two real records.

Settings fixed before running, from the reference implementation defaults (reg1 = 10,
reg2 = 0.5, K = 2) translated to continuous time:
  1. bilateral denoising: time scale 18 days (window +/- 3 scales), value scale 2 x robust noise SD
  2. trend: LAD + lambda1 * sum|level changes| + lambda2 * sum|slope changes| (slope changes in
     divided differences scaled by the median spacing, so a regular grid gives the paper's
     second difference); solved exactly as a linear program (HiGHS)
  3. seasonal: non-local seasonal filter, neighbours within +/- K = 2 cycles at similar phase,
     Gaussian weights in phase-time (half a month) times Gaussian weights in value similarity
     (2 x robust SD); centred by the local annual mean
  4. three alternating passes.
Prediction at held-out times: trend linearly interpolated between training times; seasonal from
the phase-time weights only (the held-out value is unknown, so value weights cannot be used).
Scored on the registered 20 random 80/20 splits (held-out RMSE and median absolute error).
"""
import json
import sys

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog

sys.path.insert(0, "../../validation")
import bench_decomp_heldout as B  # noqa: E402
import bench_decomp_heldout_2 as C  # noqa: E402

LAM1, LAM2, K = 10.0, 0.5, 2
DEN_T = 18 / 365.2425
SEAS_T = 0.5 / 12
PASSES = 3


def robust_sd(y):
    return 1.4826 * np.median(np.abs(np.diff(y) - np.median(np.diff(y)))) / np.sqrt(2)


def bilateral(t, y, s_val):
    out = np.empty_like(y)
    for i in range(t.size):
        m = np.abs(t - t[i]) <= 3 * DEN_T
        w = np.exp(-((t[m] - t[i]) ** 2) / (2 * DEN_T ** 2)) * np.exp(-((y[m] - y[i]) ** 2) / (2 * s_val ** 2))
        out[i] = np.sum(w * y[m]) / np.sum(w)
    return out


def l1_trend(t, z):
    n = t.size
    dt = np.diff(t)
    hbar = np.median(dt)
    I = sp.identity(n, format="csr")
    D1 = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csr")
    S = sp.diags(1.0 / dt, 0) @ D1                      # slopes
    D2 = (hbar * sp.diags([-np.ones(n - 2), np.ones(n - 2)], [0, 1], shape=(n - 2, n - 1))) @ S * hbar
    nv = n + n + (n - 1) + (n - 2)                      # tau, u, a, b
    c = np.r_[np.zeros(n), np.ones(n), LAM1 * np.ones(n - 1), LAM2 * np.ones(n - 2)]
    Z = lambda r, k: sp.csr_matrix((r, k))  # noqa: E731
    In, I1, I2 = I, sp.identity(n - 1), sp.identity(n - 2)
    A = sp.vstack([
        sp.hstack([-In, -In, Z(n, n - 1), Z(n, n - 2)]),      # z - tau <= u
        sp.hstack([In, -In, Z(n, n - 1), Z(n, n - 2)]),       # tau - z <= u
        sp.hstack([D1, Z(n - 1, n), -I1, Z(n - 1, n - 2)]),
        sp.hstack([-D1, Z(n - 1, n), -I1, Z(n - 1, n - 2)]),
        sp.hstack([D2, Z(n - 2, n), Z(n - 2, n - 1), -I2]),
        sp.hstack([-D2, Z(n - 2, n), Z(n - 2, n - 1), -I2]),
    ], format="csr")
    b = np.r_[-z, z, np.zeros(2 * (n - 1)), np.zeros(2 * (n - 2))]
    bounds = [(None, None)] * n + [(0, None)] * (nv - n)
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return res.x[:n]


def phase_time_weights(targets, t):
    dt = targets[:, None] - t[None, :]
    k = np.round(dt)                                       # whole cycles apart
    off = dt - k                                           # phase offset in years
    m = (np.abs(k) <= K) & (np.abs(off) <= 3 * SEAS_T)
    return np.where(m, np.exp(-(off ** 2) / (2 * SEAS_T ** 2)), 0.0)


def seasonal(t, ypp, s_val, targets=None, use_value=True):
    tg = t if targets is None else targets
    W = phase_time_weights(tg, t)
    if use_value and targets is None:
        W = W * np.exp(-((ypp[None, :] - ypp[:, None]) ** 2) / (2 * s_val ** 2))
    W = np.where(W.sum(1, keepdims=True) > 0, W, 1.0)
    return (W * ypp[None, :]).sum(1) / W.sum(1)


def annual_centre(t, s, targets=None):
    tg = t if targets is None else targets
    w = np.exp(-((tg[:, None] - t[None, :]) ** 2) / (2 * 0.25 ** 2)) * (np.abs(tg[:, None] - t[None, :]) <= 0.5)
    return (w * s[None, :]).sum(1) / np.maximum(w.sum(1), 1e-12)


def fit_predict(t, y, targets):
    s_val = 2.0 * robust_sd(y)
    yp = bilateral(t, y, s_val)
    S = np.zeros_like(yp)
    for _ in range(PASSES):
        tau = l1_trend(t, yp - S)
        ypp = yp - tau
        S = seasonal(t, ypp, s_val)
        S = S - annual_centre(t, S)
    tau_new = np.interp(targets, t, tau)
    S_raw = seasonal(t, yp - tau, s_val, targets=targets, use_value=False)
    S_new = S_raw - annual_centre(t, S, targets=targets)
    return tau_new + S_new


def cv(d, seed0):
    t = d["t"].to_numpy()
    y = np.log(d["value"].to_numpy())
    cens = d["censored"].to_numpy().astype(bool)
    y_sub = np.where(cens, np.log(0.5 * d["value"].to_numpy()), y)
    rm, ma = [], []
    for split in range(20):
        rng = np.random.default_rng(seed0 + split)
        test = rng.random(t.size) < 0.20
        tr = ~test
        tt, ys = t[tr], y_sub[tr]
        score = test & ~cens & (t >= tt[0]) & (t <= tt[-1])
        p = fit_predict(tt, ys, t[score])
        rm.append(float(np.sqrt(np.mean((p - y[score]) ** 2))))
        ma.append(float(np.median(np.abs(p - y[score]))))
        print(f"  split {split}: RMSE {rm[-1]:.4f}", flush=True)
    return dict(rmse=float(np.mean(rm)), rmse_sd=float(np.std(rm)), medae=float(np.mean(ma)),
                medae_sd=float(np.std(ma)), rmse_splits=rm)


if __name__ == "__main__":
  out = {}
  for name, d, seed in [("Conowingo", C.conowingo(), 950_000), ("Choptank", B.choptank(), 920_000)]:
      print(name, flush=True)
      out[name] = cv(d, seed)
      print(f"{name}: RobustSTL-CT RMSE {out[name]['rmse']:.4f} ± {out[name]['rmse_sd']:.4f}, "
            f"median|err| {out[name]['medae']:.4f} ± {out[name]['medae_sd']:.4f}", flush=True)
  json.dump(out, open("p23_results.json", "w"), indent=1)
