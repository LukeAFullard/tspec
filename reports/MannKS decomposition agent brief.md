# Brief: add a robust seasonal–trend decomposition to MannKS

## 1. Goal

Add an **optional** module to the MannKS package that splits an irregularly sampled water-quality series into **trend + seasonal + remainder** using:
- **annual harmonic regression** for the seasonal part;
- a **robust local-linear (LOWESS-type) smoother** for the trend;
- **backfitting** with **one shared set of robustness weights**;
- correct handling of **censored values** (non-detects).

Its main uses:
1. **Describe seasonality**: amplitude, timing of the peak, and whether the seasonal pattern changes over time.
2. **Deseasonalise** a series so the existing MannKS tests (Mann-Kendall, Sen / Akritas-Theil-Sen slopes, segmented and rolling trends) can be run on it. Censored values stay censored throughout.

**Hard constraints**
- Do not change any existing MannKS default or result. The Seasonal Kendall test stays the recommended default for seasonal data. The new module is opt-in.
- Do not substitute values for non-detects (no DL/2) anywhere in the new code.
- Dependencies: numpy and scipy only (pandas and matplotlib only where MannKS already uses them).
- Follow MannKS's existing conventions. Before writing code, read the package and document in your plan how MannKS represents:
  - time (datetimes / decimal years);
  - censored values (flags, "<DL" strings, multiple detection limits);
  - result objects;
  - plotting;
  - errors and warnings.

## 2. Evidence this design is based on

A pre-registered comparison was run on 20 synthetic designs and 17 real USGS nitrate and total-phosphorus records (9 rivers, 20 held-out splits each). The reference version was:
- global annual harmonics 1–4;
- a robust LOWESS trend with a 3-year span;
- backfitting.

Results:
- It was significantly beaten on only 1 of 17 real records and had the lowest error most often.
- It was best under heavy tails, outliers, heteroscedastic noise and autocorrelated noise.
- It was 1.5–2.5× worse when the seasonal pattern changes over the years. That is why an opt-in time-varying mode is included.

The reference implementation is in §8. Treat it as the baseline your implementation must not regress against.

## 3. Public API (adapt names to MannKS style)

```python
res = mannks.decompose(
    t, y,                         # timestamps (datetime or decimal years), values
    censored=None,                # MannKS's usual censoring input (flags / "<DL" strings / DL column)
    transform="log",              # "log" (default for concentrations) or "none"
    n_harmonics="auto",           # 1..4 or "auto"
    trend_span_years=3.0,         # full width of the trend window; minimum allowed 2.0
    seasonal="global",            # "global" | "time_varying" | "auto"
    seasonal_window_years=7.0,    # full width for time-varying seasonal coefficients
    robust=True,
    n_outer=5,                    # robustness iterations
    n_boot=0, block_years=1.0,    # optional block bootstrap bands
    random_state=None,
)
```

Result object (immutable dataclass or MannKS's result style):

- On the transformed scale, at the observation times: `times`, `values`, `trend`, `seasonal`, `remainder`, `weights`.
- `deseasonalized`: `values − seasonal`, with the censoring carried through (see §4.6). Back-transformed where needed for MannKS tests.
- `n_harmonics_used`, `seasonal_mode_used` ("global" / "time_varying"), and the `seasonal_constancy_pvalue` when `seasonal="auto"`.
- Seasonal descriptors:
  - global mode: amplitude (max − min of the seasonal curve, also as a ratio on the original scale when log-transformed) and day of year of the peak;
  - time-varying mode: these per year.
- `diagnostics`:
  - phase-coverage summary;
  - share of zero robustness weights;
  - lag-1 autocorrelation of the remainder;
  - list of warnings.
- Optional bootstrap bands: `trend_low/high`, `seasonal_low/high` (pointwise 95%), plus a simultaneous band for the trend.
- Methods:
  - `predict(t_new)`: trend interpolated linearly between observation times, plus the seasonal evaluated at `t_new` (only inside the data span);
  - `to_dataframe()`;
  - `plot()`: four panels (data with fit, trend with band, seasonal, remainder), plus a seasonal-cycle-by-day-of-year panel;
  - `deseasonalized_series()`: returns exactly what MannKS trend functions accept, including censoring.

Integration: MannKS trend functions must accept `res.deseasonalized_series()` unchanged. Also add a short helper or doc recipe: `trend_test(res.deseasonalized_series(), ...)`.

## 4. Algorithm (implement exactly; constants are defaults, exposed as arguments)

### 4.1 Time and scale
- Convert timestamps to decimal years on a uniform axis: `2000 + (t − 2000-01-01) / 365.2425 days`. Never use calendar fractions, which compress leap years.
- With `transform="log"`, use `x = ln(y)`. For censored values, use `ln(DL)` as the limit.
- Require at least 3 years of data and at least 24 detected values. Otherwise raise a clear error.

### 4.2 Seasonal basis
- Columns `cos(2πkt), sin(2πkt)` for `k = 1..K`. There is no intercept in the seasonal part; the level belongs to the trend. The seasonal curve then averages to zero over each year by construction.
- `K` when `n_harmonics="auto"`:
  1. **Phase-coverage cap.** Sort the observation phases `t mod 1`. Find the largest gap between consecutive phases, including the wrap-around. `K_max = clip(floor(1 / (2 · max_gap)), 1, 4)`.
  2. Fit `K = 1..K_max` with the final trend and weights. Choose the K that minimises weighted BIC: `n·ln(Σw r² / Σw) + p·ln(n)`, where p is the number of seasonal plus trend degrees of freedom (approximate trend df by the trace of the smoother).

  Record `K_max` and the reason in the diagnostics.

### 4.3 Trend smoother (time-based window, irregular-safe)
- Use a weighted local-linear regression at each target time τ, with tricube kernel `K((t_i − τ)/h)` and half-width `h = trend_span_years / 2`. Multiply the kernel by the robustness weights `w_i`.
- If fewer than 10 points with non-zero weight fall in the window, widen `h` by 10% steps until there are 10 (cap at the record span), and count these widenings in the diagnostics.
- Evaluate at all observation times. For `predict`, interpolate linearly between observation-time trend values.
- Do **not** call a LOWESS routine with its own internal robustness iterations. Robustness is handled once, jointly, in §4.5.

### 4.4 Backfitting (inner loop, fixed weights `w`)
```
trend = smooth(x, w)                       # initial
repeat 3 times:
    seasonal = WLS fit of harmonics to (x − trend) with weights w, evaluated at t
    trend    = smooth(x − seasonal, w)
```

### 4.5 Robustness (outer loop, shared weights)
```
w = 1
repeat n_outer times (default 5), stop early if max |Δw| < 1e-3:
    run backfitting (4.4) with w
    r = x − trend − seasonal
    s = 6 · median(|r| over detected values)
    w = (1 − (r/s)²)²  for |r| < s, else 0        # bisquare
    censored values: w = 1                         # never down-weight from an imputed residual
```
With `robust=False`, run a single backfit with `w = 1`.

### 4.6 Censored values (left-censored, possibly multiple detection limits)
- **During fitting:** at each outer iteration, replace each censored `x_i` by its conditional expectation below its limit, given the current fit:
  - `μ_i = trend_i + seasonal_i`;
  - `σ = 1.4826 · MAD` of the detected remainders;
  - `z = (ln DL_i − μ_i) / σ`;
  - `x_i ← μ_i − σ · φ(z) / Φ(z)`.

  Start the first iteration with `x_i = ln DL_i − 0.5·σ0`, where σ0 is the MAD-based scale of the detected values. This is used only to fit the components.
- **Output:** a censored observation stays censored. Its deseasonalised value is a censored value with limit `ln DL_i − seasonal_i` (on the original scale, `DL_i · exp(−seasonal_i)`), carrying its original censoring flag. Detected values become `x_i − seasonal_i`. Hand this to MannKS's existing multiple-detection-limit machinery (Akritas-Theil-Sen, censored Kendall).
- Right-censored values: handle symmetrically if MannKS supports them; otherwise raise `NotImplementedError` with a clear message.

### 4.7 Time-varying seasonal mode (`seasonal="time_varying"`)
- Replace the global harmonic fit in §4.4 by **local harmonic fits**. At each target time τ, fit the harmonics by WLS to `x − trend`, with weights `w_i · tricube((t_i − τ)/H)` and `H = seasonal_window_years / 2`.
- Only the harmonic coefficients vary over time. Include no intercept in the local fits; the trend carries the level.
- Per-window safeguards, widening `H` by 10% until all three pass (cap at the record span, which equals global mode):
  1. the phase-coverage rule of §4.2 holds for the window's points with non-zero weight;
  2. effective sample size `(Σw)² / Σw²` is at least `10 · 2K`;
  3. the condition number of the weighted design is below 1e6.

  Record every widening.
- `seasonal_window_years` must be at least 3 (raise an error below that) so the seasonal window stays clearly wider than the trend window.

### 4.8 Automatic choice (`seasonal="auto"`)
- Fit global and time-varying modes with the same final weights. Statistic: `F = (RSS_global − RSS_tv) / RSS_tv`, using weighted residual sums of squares.
- Calibrate the null with B = 199 parametric block-bootstrap series generated from the global fit: global trend + global seasonal + resampled remainder blocks (§4.9). Refit both modes on each and compute F.
- If the bootstrap p-value is below 0.05, use time-varying; otherwise use global. Report the p-value. The default stays `"global"` until the validation in §6 passes.

### 4.9 Uncertainty (optional, `n_boot > 0`)
- **Moving-block bootstrap on time:** cut the time axis into consecutive blocks of `block_years` (default 1 year) and resample whole blocks of remainders with replacement, keeping each block's timestamps.
- Rebuild `x* = trend + seasonal + r*` and refit the **whole pipeline**, robustness and censoring steps included. For censored points, keep them censored at their original limits in the bootstrap series.
- Pointwise 95% bands are the 2.5% and 97.5% percentiles. The simultaneous trend band uses the 95th percentile of `max_t |trend* − trend| / sd_t`.
- Document that the bands do not include smoothing bias at the record ends or inside long gaps.

### 4.10 Warnings (in `diagnostics`, and through MannKS's warning mechanism)
- Phase coverage limits K below 4.
- More than 10% zero robustness weights.
- |lag-1 autocorrelation of the remainder| > 0.3. Suggest MannKS's existing autocorrelation options for the subsequent trend test.
- Trend-window or seasonal-window widenings.
- Record shorter than 2 × `seasonal_window_years` when `seasonal` is `"time_varying"` or `"auto"`.

## 5. Tests (pytest)

1. **Exact recovery:** noiseless linear trend plus two harmonics on irregular times. Components recovered to below 1e-6 (global, K=2).
2. **Robustness:** 10% of points shifted by −8σ. The trend error with `robust=True` is at least 3× smaller than with `robust=False`, and the outliers get weight 0.
3. **Censoring:** 30% left-censored with two detection limits.
   - The output keeps censoring flags.
   - Deseasonalised limits equal `DL·exp(−seasonal)`.
   - A MannKS trend test runs on `deseasonalized_series()`.
   - There is no DL/2 anywhere.
4. **Irregular sampling:** monthly samples plus storm bursts (3–6 samples within a few days, 6 times a year), and a winter-sparse pattern. No NaN, no blow-ups (|trend error| < 4σ everywhere), and K reduced when coverage is poor.
5. **Time-varying mode:** recovers a seasonal amplitude that grows from 0.3 to 0.9. Falls back to global when the window is too short. `"auto"` chooses global on constant seasonality in most seeds.
6. **Reproducibility:** same `random_state` gives identical bootstrap bands, and the global NumPy RNG is untouched.
7. **Input validation:** too short, too few detects, `trend_span_years < 2`, `seasonal_window_years < 3`, unsorted or duplicate times (follow MannKS's convention).
8. **No regression:** existing MannKS tests are unchanged and still pass.

## 6. Validation before release (pre-register, then run once)

Write a plan file (designs, seeds, metrics, pass criteria) and **commit it before running anything**. Report every result, including failures. Don't tune constants on these designs; if you change something, validate it on new designs.

**A. Decomposition accuracy (no regression)**
- Use the reference implementation in §8 on the same synthetic designs and real records.
- Pass if the new global mode's held-out prediction RMSE is within 2% of the reference on average over the 17 real records, and no worse than 5% on any single record.

**B. Trend inference (Monte Carlo, 500 runs per cell)**
- **Sampling designs:** monthly, random 12/yr, sparse 4/yr, monthly with storm bursts, winter-sparse.
- **Seasonality:** fixed or evolving.
- **Noise:** Gaussian; t₃; 10% outliers; AR(1) with ρ = 0.3 and 0.6.
- **Censoring:** 0%; 25%; 50%; 25% with the detection limit halving mid-record.
- **Trend:** none (size), or 0.25σ and 0.5σ per 10 years (power).
- **Compare:** MannKS Seasonal Kendall (existing default) vs Mann-Kendall + Sen (or ATS when censored) on `deseasonalized_series()` in global and auto modes.
- **Pass criteria:**
  - Rejection rate under no trend in [0.03, 0.07] at α = 0.05 for independent noise. Under AR(1), report the rate with MannKS's autocorrelation options and flag anything above 0.10.
  - 95% Sen/ATS slope CI coverage of at least 0.90.
  - False-trend rate when the detection limit changes, with no real trend, of at most 0.07.
  - "auto" picks time-varying in at most 10% of constant-seasonality runs.
- **Report:** power relative to Seasonal Kendall per cell, without a pass rule; it's descriptive.

**C. Real records:** the 17 USGS records listed below. Descriptive only:
- held-out prediction (20 random 80/20 splits; predict the held-out values from trend + seasonal);
- trend test results compared with Seasonal Kendall on each record.

**Real-record panel (Water Quality Portal):** sites 01491000, 01578310, 01594440, 01646580, 01668000, 02035000, 05465500, 05586100, 07374000, each with parameters 00631 (nitrate+nitrite, mg/L N) and 00665 (total phosphorus, mg/L). Drop 07374000/00665, which has too few samples.
- URL pattern: `https://www.waterqualitydata.us/data/Result/search?siteid=USGS-<site>&pCode=<code>&mimeType=csv&zip=no`
- Cleaning:
  - remove QC samples (blanks, spikes, replicates);
  - keep water media and mg/L units, taking the unit from the result column or, for non-detects, from the detection-limit unit column;
  - non-detects at their detection limit with `censored=True`;
  - average same-timestamp duplicates;
  - set missing sample times to 12:00;
  - keep records with ≥ 300 samples over ≥ 15 years.
- Analyse on ln(concentration).

## 7. Documentation

- **API reference** for `decompose` and the result object.
- **Worked example on a real record** (e.g. USGS 01491000 nitrate): plot, seasonal amplitude and peak day, deseasonalised series passed to a trend test, side by side with Seasonal Kendall.
- **"When to use it" section:**
  - Seasonal Kendall stays the default trend test for seasonal data.
  - Use `decompose` to describe and visualise seasonality, to deseasonalise for segmented or rolling analyses, and to check robustness to outliers.
  - Use time-varying mode only when the seasonal pattern is known or tested to change.
- **Limitations:**
  - sinusoidal harmonics can't follow abrupt seasonal switches (e.g. freeze/thaw);
  - bands don't include smoothing bias at the ends or in long gaps;
  - deseasonalised Mann-Kendall results depend on the Part B validation.

**Claims you may make:** "robust, censoring-aware harmonic + local-regression decomposition for irregularly sampled data, integrated with MannKS trend tests". After Part B passes you may add: "validated Type I error and slope-interval coverage under the designs tested".

**Claims you may not make:** "new method", "best decomposition", or that it outperforms Seasonal Kendall for trend testing, unless Part B shows that.

## 8. Reference implementation (the validated baseline; regression target for §6A)

```python
import numpy as np
from statsmodels.nonparametric.smoothers_lowess import lowess  # used only by this reference

def harm(t):
    return np.column_stack([f(2*np.pi*k*t) for k in range(1, 5) for f in (np.cos, np.sin)])

def reference_fit(t, y, targets):
    """Global harmonics 1-4 + robust LOWESS trend (3-yr span), 3 backfitting passes.
    t: decimal years (sorted), y: ln(values) with non-detects at ln(DL/2) (reference only)."""
    frac = min(1.0, 3.0 / (t[-1] - t[0]))
    H = np.column_stack([np.ones_like(t), harm(t)])
    trend = lowess(y, t, frac=frac, it=3, return_sorted=False)
    for _ in range(3):
        beta = np.linalg.lstsq(H, y - trend, rcond=None)[0]
        seas = H[:, 1:] @ beta[1:]
        trend = lowess(y - seas, t, frac=frac, it=3, return_sorted=False)
    beta = np.linalg.lstsq(H, y - trend, rcond=None)[0]
    return np.interp(targets, t, trend), harm(targets) @ beta[1:]   # trend, seasonal at targets
```

Note that this reference applies robustness only inside the trend smoother and substitutes DL/2 for non-detects. The MannKS implementation fixes both (§4.5, §4.6), which is why §6A requires a no-regression check against it.

## 9. Deliverables and order of work

1. **Plan:** a short note mapping §3–§4 onto MannKS conventions. Commit it before any code.
2. **Core:** §4.1–4.6 (global mode) with tests 1–4 and 6–8.
3. **Bootstrap bands:** §4.9.
4. **Time-varying and auto modes:** §4.7–4.8, with test 5.
5. **Pre-registered validation plan** for §6. Commit it, run it once, and write the report with figures and the full metric tables.
6. **Documentation:** §7, plus a CHANGELOG entry marking the module as opt-in, with no change to existing results.

Stop and report back after step 5 if any Part A or Part B pass criterion fails. Do not adjust constants to make it pass.
