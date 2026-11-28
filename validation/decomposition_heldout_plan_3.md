# Pre-registered validation 3: is "harmonics + robust LOWESS" the best decomposition for unevenly sampled water-quality data?

**Status:** registered 2026-11-28, before the harness was written or any design was run.
**Question:** before investing further, is the simple model *harmonic regression + robust LOWESS trend* (HLR) at least as good as every alternative tried so far, across many sampling patterns, signal types and real records?

## 1. Methods (all settings fixed here)

| Label | Method |
|---|---|
| **HLR** (candidate) | backfitting, 3 passes: global OLS fit of annual harmonics 1–4 to `y − trend`; trend = statsmodels `lowess(y − seasonal, t, frac = 3 years / span, it = 3)` (robust). Prediction: trend interpolated linearly, seasonal from the harmonic coefficients |
| HL | as HLR with `it = 0` (non-robust LOWESS) |
| GAM | joint least squares of annual harmonics 1–4 plus a cubic P-spline trend (knots every 0.5 year, second-difference penalty), penalty chosen by GCV over 15 log-spaced values in [1e-3, 1e4] |
| tspec | `tspec.just_decompose(t, y, season="ols")` (default 7-year seasonal window; censored values passed as censored) |
| STL | statsmodels `STL(period=12, robust=True)` on monthly bin means (empty months linearly interpolated) |
| WRTDS-style | `validation/wrtds_like.py` (EGRET defaults, no discharge) |
| RobustSTL-CT | `audit/independent_2026_11/p23_robuststl_ct.py` (real records only; too slow for 2 000 synthetic fits) |

Non-detects: `tspec` receives them as censored; all other methods use half the detection limit.

## 2. Synthetic designs (known truth)

Base design B: 25 years, Poisson-random sampling times at 12 per year; trend `0.02 (t − t0) + 0.3 sin(2π (t − t0) / 11)`; fixed seasonal `0.6 cos(2πt) + 0.2 sin(4πt + 0.5)`; Gaussian noise, σ = 0.3. Each design below changes the stated factor(s) only.

| Code | Change from base |
|---|---|
| D01 | none (base) |
| D02 | regular monthly sampling |
| D03 | sparse: 4 random samples per year |
| D04 | storm clusters: monthly samples plus 6 bursts per year of 3–6 samples within 2–5 days |
| D05 | winter-sparse: monthly, Dec–Feb kept with probability 0.25 |
| D06 | a 3-year gap in the middle of the record |
| D07 | real sampling times of USGS 01646580 (Potomac, nitrate), last 25 years |
| D08 | real sampling times of USGS 05465500 (Iowa River, nitrate), last 25 years |
| D09 | evolving seasonality: amplitude 0.3 → 0.9 and phase drift 1 rad over the record |
| D10 | peaked seasonality: `0.9 [exp(5 cos(2π(t − 0.3))) − I0(5)] / (exp(5) − I0(5))` |
| D11 | seasonal regime change: base shape before mid-record, shape shifted by 0.25 year and amplitude ×1.5 after |
| D12 | trend step +0.6 at mid-record |
| D13 | fast trend: add `0.3 sin(2π (t − t0) / 4)` |
| D14 | Student-t₃ noise scaled to SD 0.3 |
| D15 | storm-dilution outliers: 10% of samples shifted by −1.0 |
| D16 | Ornstein–Uhlenbeck noise, e-folding 45 days |
| D17 | heteroscedastic noise: SD `0.3 (1 + 0.8 cos(2πt))` normalised to mean 0.3 |
| D18 | 25% left-censored at the 25th percentile of `y` |
| D19 | combination: D04 sampling + D15 outliers + D09 seasonality |
| D20 | combination: D03 sampling + D12 step + D14 noise |

100 replicates per design; replicate `r` of design `k` uses `default_rng(990_000 + 1_000 k + r)`.

**Metrics:** primary = RMSE of the estimated signal (trend + seasonal) against the true signal at the observation times. Secondary = trend RMSE, seasonal RMSE.

## 3. Real records

17 USGS records (`validation/data/wq_panel/`, 9 sites × nitrate 00631 / total phosphorus 00665, 365–1 770 samples, 32–54 years). Choptank and Conowingo nitrate were used in earlier validations; the other 15 are new. Analysis on ln(concentration). 20 random 80/20 splits per record (`default_rng(995_000 + 1_000 k + split)`). Each method decomposes the 80% and predicts the held-out 20% (detected values inside the training span) from trend + seasonal. Metrics: RMSE (primary), median absolute error.

## 4. Decision rules

- **Synthetic:** HLR is "best" in a design if its mean primary RMSE is the lowest or within 5% of the lowest. **Pass** if HLR is best in ≥ 16 of 20 designs.
- **Real:** for each record, HLR is compared with each competitor by the Nadeau–Bengio corrected resampled t-test on the 20 paired split RMSEs (variance × (1/20 + 0.2/0.8)), two-sided, Holm across competitors at 0.05. HLR is "beaten" on a record if any competitor is significantly better. **Pass** if HLR is beaten on ≤ 2 of 17 records *and* has the lowest mean RMSE on more records than any other method.
- **Recommendation:** HLR is recommended as the default only if both pass. Otherwise the report names where it fails and which method did better there. Every design and record is reported, including failures.
