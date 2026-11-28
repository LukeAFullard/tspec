# Software landscape: seasonal-trend decomposition and Mann-Kendall/Sen trend analysis for irregular, censored water-quality data (as of 2026-11-28)

Method notes: release dates and versions come from the live PyPI JSON API (`https://pypi.org/pypi/<pkg>/json`) and the CRAN metadata mirror (`https://crandb.r-pkg.org/<pkg>`), queried 2026-11-28. MannKS was also inspected directly: its 0.7.2 wheel was downloaded from PyPI and the source was grepped. Claims marked **[prior knowledge, not re-verified this session]** come from my familiarity with the package documentation. I could not fetch a page to confirm them in this session, so the report writer should treat them as plausible but unconfirmed.

## Q1. What is "MannKS", and what does it already cover?

### Takeaway
MannKS is real. It is the PyPI package `mannks` (import name `MannKS`), MIT-licensed, by Luke A. Fullard, the same author as this `tspec` repo and `ndimpute`. Version 0.7.2 was released 2026-11-22. It is a mature, LWP-TRENDS-parity Mann-Kendall/Sen package that already handles censoring, irregular timestamps, seasonal Kendall tests, autocorrelation, rolling/segmented/quantile trends and plotting. It has **no** decomposition, deseasonalisation, smoothing (LOWESS/LOESS/GAM/harmonic) or covariate/flow adjustment.

### Cited Findings
- PyPI name `mannks`, version 0.7.2, MIT, summary "Non-parametric trend analysis for unequally spaced time series with censored data and large dataset support". First release 0.1.0 on 2026-01-01, latest 0.7.2 on 2026-11-22, 13 releases in total (0.1.0 through 0.7.2). Homepage/repo is github.com/LukeAFullard/MannKS — [PyPI JSON](https://pypi.org/pypi/mannks/json); [PyPI page](https://pypi.org/project/mannks/)
- Dependencies: matplotlib>=3.6, numpy>=1.23, pandas>=2.2, piecewise-regression>=1.5,<2, scipy>=1.10, seaborn>=0.13. Requires Python >=3.9 — [PyPI JSON](https://pypi.org/pypi/mannks/json)
- README scope: built for "environmental monitoring, water quality analysis... where data is messy, irregular, or contains detection limits". It lists irregular sampling, censored values (`<5`, `>100`), seasonal patterns and n > 10,000 — [PyPI page](https://pypi.org/project/mannks/)
- Censoring: left-censored, right-censored and mixed. Slope estimators are Akritas–Theil–Sen (the default), LWP-TRENDS-compatible, and drop-ambiguous-pairs. Var(S) includes tie and censoring corrections (0.6.0) — [PyPI page](https://pypi.org/project/mannks/)
- Unequal spacing: "Uses actual time differences (not just rank order)". It also handles missing data and missing seasons, and offers temporal aggregation strategies — [PyPI page](https://pypi.org/project/mannks/)
- Public API (from `MannKS/__init__.py`, 0.7.2 wheel):
  - Tests: `trend_test`, `seasonal_trend_test`, `check_seasonality`, `regional_test`, `rolling_trend_test`, `compare_periods`, `segmented_trend_test`, `quantile_trend_test`
  - Bootstrap: `block_bootstrap_mann_kendall`, `block_bootstrap_confidence_intervals`
  - Plots: `plot_seasonal_distribution`, `plot_rolling_trend`, `plot_segmented_trend`, `plot_quantile_trend`, `plot_quantile_kendall`
  - Utilities: `inspect_trend_data`, `classify_trend`, `prepare_censored_data`

  — [mannks 0.7.2 wheel on PyPI](https://pypi.org/project/mannks/0.7.2/#files)
- Seasonality handling: `check_seasonality` is a Kruskal–Wallis H-test across seasons (`scipy.stats.kruskal`). `seasonal_trend_test` is a block (seasonal Kendall) test. Seasons are calendar categories: `month`, `quarter`, `week_of_year`, `day_of_year`, `biweekly`, `day_of_week`, `year`. Multiple samples per season can be aggregated (`agg_method='robust_median'`, etc.) — [mannks 0.7.2 source](https://pypi.org/project/mannks/0.7.2/#files) (`check_seasonality.py`, `_datetime.py`, `seasonal_trend_test.py`)
- Autocorrelation options: `autocorr_method` in {'none','auto','block_bootstrap','yue_wang'}. `quantile_trend_test` also offers Zhang prewhitening — [mannks 0.7.2 source](https://pypi.org/project/mannks/0.7.2/#files)
- Validation: agrees with the LWP-TRENDS R script v2502 to 1e-6 relative under LWP settings (S, Var(S), Z, p, C, Cd, tau, Sen slope and CI). It agrees with NADA::cenken ATS within NADA's bisection tolerance (median 0.3%). 0.7.2 adds validation against CRAN `segmented` — [PyPI page](https://pypi.org/project/mannks/)
- 0.7.0 added a "Generalized Quantile-Kendall" test that generalises USGS EGRET's Quantile-Kendall to arbitrary frequencies and to censored data — [PyPI page](https://pypi.org/project/mannks/)
- A grep of the whole 0.7.2 source (about 10.7k lines) finds **no** occurrence of lowess, loess, STL, harmonic, Fourier, decomposition or covariate/flow adjustment. `segmented_trend_test.py` (line ~456) even warns users to "consider check_seasonality() or deseasonalization before segmented regression", but the package ships no deseasonalisation tool — [mannks 0.7.2 source](https://pypi.org/project/mannks/0.7.2/#files)
- The README states its own limitation: "Monotonic trend: Cannot detect U-shaped or cyclical patterns" — [PyPI page](https://pypi.org/project/mannks/)

### Inferences
- A "harmonics + robust LOWESS" decomposition would fill a gap MannKS already admits to (its own deseasonalisation warning) and match LWP-TRENDS more closely. LWP-TRENDS supports covariate (flow) adjustment; MannKS does not.
- The natural integration points are:
  - a `deseasonalize`/`decompose` function that returns a residual-plus-trend series, which could be fed to `trend_test` as an alternative to the blocked `seasonal_trend_test`;
  - a covariate/flow-adjustment hook (LOWESS of concentration on flow, LWP-style);
  - a plot of the components.
- MannKS already depends on matplotlib and seaborn, so adding component plots costs no new dependencies. Its tests run through `scipy`/`numpy`, so a pure numpy/scipy LOWESS + least-squares harmonic fit would keep that dependency set.
- A sibling project in this repo matters here. `tspec` (local, unpublished, version 0.1.0) already implements `just_decompose`, a least-squares spectral decomposition on irregular timestamps with Tobit/`ndimpute` censoring and robust Huber/MM options. MannKS could reuse its design ideas rather than rebuilding them. Note that the PyPI name `tspec` is already taken by an unrelated alpha package (0.0.2, 2022-07-01) — [PyPI tspec](https://pypi.org/pypi/tspec/json); local `/home/user/tspec/pyproject.toml`, `/home/user/tspec/README.md`

### Gaps
- The GitHub repo page could not be read: session GitHub access was refused for LukeAFullard/MannKS. Stars, open issues and the roadmap are unverified. All facts above come from PyPI metadata, the README and the wheel source.
- I did not check whether MannKS's docs or Examples folder (on GitHub, not in the wheel) contain a deseasonalisation recipe that uses another package.

## Q2. R packages: capabilities for irregular sampling, censoring, robustness, time-varying seasonality and uncertainty

### Takeaway
R covers every required feature, but in separate packages:
- **EGRET/WRTDS** (censored, irregular-native, time-varying seasonality, bootstrap CIs via EGRETci) and **mgcv/baytrends** (GAMs with censoring, time-varying seasonal smooths, CIs) are the closest to a censoring-aware, irregular-native decomposition.
- **stlplus/STR/mstl** are decompositions on a regular grid.
- **rkt/trend/Kendall/wql/EnvStats** are trend tests without censoring.
- **NADA/NADA2/LWP-Trends/smwrQW** provide censored Kendall/ATS, plus covariate adjustment in LWP-Trends and NADA2.

### Cited Findings (versions and dates from crandb, queried 2026-11-28)
- **stats::stl** (base R): regular `ts` objects only, no missing values; robust option via `robust=TRUE` **[prior knowledge, not re-verified this session]**.
- **stlplus**: 0.5.2, published 2026-04-14, BSD-3, maintainer Ryan Hafen. Enhancements over STL: "handling missing values", quadratic local fits with automated parameter choices, extra frequency components, diagnostic plots. The CRAN page does not claim irregular-sampling support — [CRAN stlplus](https://cran.r-project.org/web/packages/stlplus/index.html); [crandb](https://crandb.r-pkg.org/stlplus)
  - Inference: missing values are handled on a regular grid (NA slots), which is not the same as arbitrary timestamps.
- **EGRET**: 3.0.12, published 2026-07-30, CC0. **EGRETci**: 2.0.5, published 2025-04-17, CC0 — [crandb EGRET](https://crandb.r-pkg.org/EGRET); [crandb EGRETci](https://crandb.r-pkg.org/EGRETci)
  - WRTDS fits locally weighted censored (survival/Tobit) regression of ln(C) on time, ln(Q) and sin/cos of season. Tricube weights in time, discharge and season make seasonality and the flow relationship time-varying. It works on irregular sample dates and produces flow-normalised trends. EGRETci adds block-bootstrap CIs and trend likelihoods **[prior knowledge, not re-verified this session; the general description is corroborated by the Python port's docs below]**.
- **mgcv**: 1.9-5, published 2026-11-02, GPL>=2 — [crandb mgcv](https://crandb.r-pkg.org/mgcv)
  - Cyclic smooths (`bs="cc"`) and tensor products (`te(time, doy)`) give time-varying seasonality on irregular timestamps. The `cnorm` family handles censored-normal/Tobit responses and the `scat` family gives heavy-tailed robustness. Bayesian CIs come from `predict(se.fit=TRUE)` **[prior knowledge, not re-verified this session]**.
- **baytrends** (Chesapeake Bay Program / Tetra Tech): 2.0.14, published 2026-02-24, GPL-3 — [CRAN baytrends](https://cran.r-project.org/web/packages/baytrends/index.html)
  - GAMs (via mgcv) for "nonlinear, seasonally varying changes over time", hydrologic adjustment by flow or salinity, and step-change "interventions" for method/lab changes.
  - Handles "left- and interval-censored data" and imports `survival`. Requires R>=4.1. Method in Murphy (2019).
- **rkt** (Aldo Marchetto): 1.9, published 2026-09-16, GPL-2 — [CRAN rkt](https://cran.r-project.org/web/packages/rkt/index.html); [rkt() help](https://rdrr.io/cran/rkt/man/rkt.html)
  - Tests: Mann-Kendall, Seasonal Kendall and Regional Kendall, plus Theil-Sen slope.
  - Data: decimal-year dates, missing `y` allowed.
  - Covariate `cv` gives the partial SKT/RKT (Libiseller & Grimvall 2002).
  - `correct=TRUE` applies an inter-block correlation correction (needs >1 block and >9 years).
  - `rep` handles tied dates (average or median).
  - **No censored-data support**: the docs refer users to NADA.
- **trend**: 1.1.10, published 2026-10-24, GPL-3 — [crandb trend](https://crandb.r-pkg.org/trend)
  - Includes smk.test, csmk.test, partial MK, sens.slope, sea.sens.slope and change-point tests. Operates on regular `ts`. No censoring **[prior knowledge, not re-verified this session]**.
- **Kendall**: 2.2.2, published 2025-12-22, GPL>=2 — [crandb Kendall](https://crandb.r-pkg.org/Kendall)
  - MannKendall and SeasonalMannKendall on regular `ts`. No censoring **[prior knowledge, not re-verified this session]**.
- **NADA**: 1.6-1.2, published 2025-08-29 (on CRAN, not archived) — [crandb NADA](https://crandb.r-pkg.org/NADA)
  - Includes `cenken` (Akritas-Theil-Sen/Kendall for censored data) **[prior knowledge]**. MannKS validates against NADA::cenken — [PyPI mannks](https://pypi.org/project/mannks/)
- **NADA2**: 2.0.2, published 2026-03-23, MIT — [crandb NADA2](https://crandb.r-pkg.org/NADA2); [rdocumentation NADA2](https://www.rdocumentation.org/packages/NADA2/versions/2.0.2)
  - `centrend`: trend analysis of censored data with a covariate.
  - `centrendsea`: covariate plus seasonal blocks.
  - `censeaken`: seasonal Kendall permutation test on censored data.
  - `ATS`/`ATSmini`/`cenken`: Akritas-Theil-Sen.
  - `kenplot`: ATS line plot.
  - That `centrend` uses a GAM smooth of Y vs the covariate is **[prior knowledge, not confirmed on the fetched page]**.
- **LWP-Trends** (Land Water People, NZ): "2025 release", updated 20 March 2025, distributed as `LWPTrends_v2502.zip` from the LWP site. The page states no licence. It is not on CRAN (crandb returns nothing for "LWPTrends") — [LWP 2025 release page](https://landwaterpeople.co.nz/pdf_report/water-quality-trend-analysis-functions-for-r/); [crandb](https://crandb.r-pkg.org/LWPTrends)
  - The methodology guidance (Snelder, Fraser, Larned, Whitehead; Envirolink 2105-HZLC154, 2021) covers covariate adjustment and seasonality assessment — [Envirolink guidance PDF](https://www.envirolink.govt.nz/assets/Envirolink/2105-HZLC154-Guidance-for-the-analysis-of-temporal-trends-in-environmental-data.pdf) (the PDF itself would not load: redirect loop; content seen via search snippet only)
  - That LWP-Trends adjusts for flow by LOESS or GAM of concentration on flow, tests seasonality with Kruskal–Wallis, and handles censored values in the Sen slope by substitution/ambiguous-pair rules is **[prior knowledge, not re-verified this session]**. MannKS's Kruskal–Wallis `check_seasonality` and `sens_slope_method='lwp'` mirror these.
- **wql**: 1.0.4, published 2026-10-25, GPL-2 (back on CRAN) — [crandb wql](https://crandb.r-pkg.org/wql)
  - Functions include seaKen, seaRoll, trendHomog and decompTs (a decomposition on regular monthly series with interpolation). No censoring **[prior knowledge, not re-verified this session]**.
- **forecast**: 9.0.2, published 2026-03-18, GPL-3 — [crandb forecast](https://crandb.r-pkg.org/forecast)
  - `mstl()` does multi-seasonal STL on regular `ts`. Missing values are interpolated first (na.interp) **[prior knowledge]**.
- **stR**: 0.7.1, published 2025-09-03, GPL-3 — [crandb stR](https://crandb.r-pkg.org/stR)
  - STR (Dokumentov & Hyndman) is regression-based. It allows missing values, multiple and fractional seasonalities, time-varying seasonal patterns, covariates with time-varying coefficients, confidence intervals, and a robust (L1) variant. It runs on a regular time grid **[prior knowledge, not re-verified this session]**.
- **EnvStats**: 3.1.0, published 2025-04-24 — [crandb EnvStats](https://crandb.r-pkg.org/EnvStats)
  - kendallSeasonalTrendTest with a van Belle–Hughes heterogeneity test **[prior knowledge]**.
- **smwrStats/smwrQW** (USGS): GitHub-only and not on CRAN. They provide censored seasonal Kendall, ATS, and censored regression with "qw" objects. They are believed to be archived and unmaintained **[prior knowledge, not re-verified this session]**.
- Other R tools found in passing:
  - TAFA (Arkansas Water Center, GitHub): LOESS flow adjustment with K-fold cross-validation of the span — [TAFA README](https://rdrr.io/github/arkansas-water-center/TAFA/f/README.md)
  - USGS `restrend::flowAdjust` — [restrend flowAdjust](https://rdrr.io/github/USGS-R/restrend/man/flowAdjust.html)

### Inferences
- In R, censored data combined with time-varying seasonality on irregular dates with uncertainty is a solved problem: WRTDS, mgcv `cnorm`, and baytrends. These are model-based (censored regression/GAM) rather than a nonparametric "harmonics + robust LOWESS" decomposition feeding a Mann-Kendall test.
- STL-family tools (stl, stlplus, mstl, STR) all assume a regular grid. That gap matters for grab-sample water-quality data.

### Gaps
- smwrQW status, the LWP-Trends licence and internals, and the exact NADA2 `centrend` method were not confirmed from primary pages in this session.

## Q3. Python tools

### Takeaway
Python has good building blocks but no water-quality-oriented decomposition:
- statsmodels STL/MSTL require a regular grid;
- statsmodels `lowess` and scikit-misc `loess` handle irregular x and robustness but have no seasonal model;
- astropy LombScargle and Prophet fit harmonics on irregular times but are not censoring-aware or robust;
- pyGAM has no censored likelihood.

The only censored seasonal Kendall in Python appears to be MannKS itself. pymannkendall has no censoring and assumes regular series. A young Python WRTDS port (`wrtds` 0.1.0, Feb 2026) is the closest overlap with any decomposition plan.

### Cited Findings
- **statsmodels**: 0.15.0, latest upload 2026-08-27 — [PyPI statsmodels](https://pypi.org/pypi/statsmodels/json)
  - `STL(endog, period=..., robust=...)`: `robust` uses "a weighted version that is robust to some forms of outliers". For a NumPy array, `period` must be supplied. The docs' CO2 example resamples to monthly and forward-fills before calling STL (so a regular, gap-free series is effectively required). No uncertainty estimates are documented. MSTL is also available — [statsmodels STL docs](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html)
  - `statsmodels.nonparametric.lowess` accepts arbitrary (irregular) x and has robustifying iterations (`it`). `UnobservedComponents` (state space) allows trigonometric seasonals and NaN on a regular grid via the Kalman filter. None is censoring-aware **[prior knowledge, not re-verified this session]**.
- **scikit-misc**: 0.5.3, released 2026-10-05, BSD-3 — [PyPI scikit-misc](https://pypi.org/pypi/scikit-misc/json)
  - Provides `skmisc.loess`, a wrapper of the Cleveland netlib loess. It supports multivariate/irregular x, `family='symmetric'` robust fitting and standard errors/CIs from `predict(stderror=True)` **[prior knowledge, not re-verified this session]**.
- **pymannkendall** (mmhs013): 1.4.3, last release 2023-01-14, MIT — [PyPI pymannkendall](https://pypi.org/pypi/pymannkendall/json); [GitHub README](https://github.com/mmhs013/pymannkendall)
  - Offers 11 MK variants: original, Hamed–Rao, Yue–Wang, prewhitening, trend-free prewhitening, multivariate, seasonal, regional, correlated multivariate, correlated seasonal, and partial MK. Also Theil–Sen and seasonal Sen slopes.
  - Input is a plain vector with `period`, so seasonal tests assume regular spacing. The README does not mention censoring or irregular timestamps.
  - About three years without a release; the README shows 9 open issues and 3 open PRs.
- **wrtds** (Python): 0.1.0, released 2026-02-19, Apache-2.0, sole maintainer "mullenkamp". Described as "a Python transcription of the USGS R package EGRET" — [PyPI wrtds](https://pypi.org/project/wrtds/)
  - Claims locally weighted MLE with tricube kernels on time, discharge and season (censored handling implied by "weighted censored regression").
  - Also claims flow normalisation, WRTDS-K (AR(1) residual interpolation), pairwise/group trends and CQTC/QTC decomposition, block-bootstrap CIs with bias correction, and EGRET-style plots.
  - The project docs URL (mullenkamp.github.io/wrtds) returned 404 in this session. Maturity is unverified beyond "0.1.0".
- **pyGAM**: 0.12.0, released 2025-12-18, Apache-2.0 — [PyPI pygam](https://pypi.org/pypi/pygam/json)
  - LinearGAM/ExpectileGAM with spline terms (including cyclic) and CIs. No censored or Tobit family **[prior knowledge, not re-verified this session]**.
- **astropy**: 8.0.3, released 2026-11-17 — [PyPI astropy](https://pypi.org/pypi/astropy/json)
  - `LombScargle` handles irregular times and measurement errors `dy`, with `nterms` for multi-harmonic models and `model()` for fitted harmonic curves. It is not robust and not censoring-aware **[prior knowledge, not re-verified this session]**.
- **Prophet**: 1.5.0, released 2026-10-05, MIT — [PyPI prophet](https://pypi.org/pypi/prophet/json)
  - Fourier-series seasonality and a piecewise-linear/logistic trend on arbitrary (irregular) timestamps, with simulation-based uncertainty intervals. Gaussian likelihood, so not robust and not censoring-aware **[prior knowledge, not re-verified this session]**.
- Remote-sensing harmonic / break tools (Python):
  - `bfast` (Python, GPU/OpenCL BFAST Monitor): 0.7, last release 2021-04-22, GPL — [PyPI bfast](https://pypi.org/pypi/bfast/json)
  - `lcmap-pyccd` (USGS CCDC: harmonic regression with Lasso and robust screening on irregular Landsat dates): 2021.7.19, public domain, last release 2021-07-19 — [PyPI lcmap-pyccd](https://pypi.org/pypi/lcmap-pyccd/json)
  - No `pyhants`/`hants` package exists on PyPI (lookups returned not found); HANTS ports exist only as GitHub scripts **[unverified]** — [PyPI lookup](https://pypi.org/pypi/pyhants/json)
- Other decomposition packages (all assume regular series):
  - `stldecompose`: 0.0.5, last release 2019-03-03 — [PyPI stldecompose](https://pypi.org/pypi/stldecompose/json)
  - `seasonal` (welch): 0.3.1, last release 2016-06-11 — [PyPI seasonal](https://pypi.org/pypi/seasonal/json)
  - `tsmoothie`: 1.0.5, last release 2023-11-23 — [PyPI tsmoothie](https://pypi.org/pypi/tsmoothie/json)
  - No `robuststl`/`RobustSTL` package exists on PyPI (lookup returned not found) — [PyPI lookup](https://pypi.org/pypi/robuststl/json)
- `pyleoclim`: 1.3.1, released 2026-11-04, GPL-3. Paleoclimate series analysis for irregular data **[detailed features not verified]** — [PyPI pyleoclim](https://pypi.org/pypi/pyleoclim/json)
- `ndimpute` (same author as MannKS): 0.1.1, released 2026-11-07, MIT. "Imputing arbitrarily censored data". It could supply censoring handling for a decomposition — [PyPI ndimpute](https://pypi.org/pypi/ndimpute/json)
- MannKS is the only Python package found with a censored seasonal Kendall test and LWP-TRENDS parity — [PyPI mannks](https://pypi.org/project/mannks/)

### Inferences
- The building blocks for "harmonics + robust LOWESS" on irregular times exist in Python: least-squares harmonics (numpy, or astropy-style) plus robust lowess (statsmodels/skmisc). They are not packaged as a decomposition, are not censoring-aware, and do not connect to MK/Sen.
- The Python `wrtds` port overlaps most with any "time-varying seasonality plus flow plus censoring" ambition. It is model-based (weighted Tobit), early-stage and single-maintainer. A MannKS decomposition should be positioned as complementary to it, not as a WRTDS clone: nonparametric deseasonalisation feeding MK/Sen.

### Gaps
- Not verified in this session:
  - whether statsmodels STL raises on NaN;
  - skmisc loess standard-error behaviour under the robust family;
  - pyGAM's cyclic basis name.
- I did not search GitHub-only Python repos (HANTS ports, RobustSTL implementations, WRBTrends-like scripts) because GitHub API access is limited in this session.

## Q4. Feature matrix and gaps a Python "harmonics + robust LOWESS" decomposition could fill

### Takeaway
No maintained Python package combines all of the following:
- (a) irregular-sampling-native seasonal-trend decomposition;
- (b) awareness of censored values (<DL);
- (c) robustness to outliers;
- (d) optionally time-varying seasonal amplitude and phase;
- (e) uncertainty bands;
- (f) direct hand-off to censoring-aware Mann-Kendall/Sen, with optional LWP-style flow adjustment.

In R this need is met piecemeal by WRTDS, mgcv/baytrends and LWP-Trends. In Python the pieces are scattered, regular-grid-only, or very new (`wrtds` 0.1.0).

### Cited Findings (summary matrix)

Legend: Y = yes, N = no, P = partial, ? = unverified.

| Tool (lang) | Irregular-native | Censoring | Robust | Time-varying season | Uncertainty | Licence | Latest release |
|---|---|---|---|---|---|---|---|
| MannKS (Py) | Y (tests) | Y (ATS/LWP) | Y (rank-based) | N (no decomposition) | Y (slope CI, bootstrap) | MIT | 0.7.2, 2026-11-22 |
| pymannkendall (Py) | N (`period` vector) | N | rank-based | N | Sen CI | MIT | 1.4.3, 2023-01-14 |
| statsmodels STL/MSTL (Py) | N | N | Y (`robust`) | Y (seasonal smoother) | N | BSD | 0.15.0, 2026-08-27 |
| statsmodels lowess (Py) | Y (x arbitrary) | N | Y (`it`)? | n/a | N? | BSD | 0.15.0 |
| scikit-misc loess (Py) | Y | N | Y (symmetric)? | n/a | Y (stderr)? | BSD-3 | 0.5.3, 2026-10-05 |
| astropy LombScargle (Py) | Y | N | N? | N | P? | BSD | 8.0.3, 2026-11-17 |
| Prophet (Py) | Y? | N? | N? | N (fixed Fourier)? | Y? | MIT | 1.5.0, 2026-10-05 |
| pyGAM (Py) | Y | N? | P (expectile)? | via tensor terms? | Y | Apache-2.0 | 0.12.0, 2025-12-18 |
| wrtds (Py) | Y | Y (claimed) | N? | Y | Y (bootstrap, claimed) | Apache-2.0 | 0.1.0, 2026-02-19 |
| lcmap-pyccd (Py) | Y | N | P (screening)? | N | N? | Public domain | 2021-07-19 |
| bfast (Py) | N? | N | ? | N | N? | GPL | 0.7, 2021-04-22 |
| stats::stl (R) | N | N | Y | Y | N | GPL | base R |
| stlplus (R) | P (NA on grid) | N | Y? | Y | N? | BSD-3 | 0.5.2, 2026-04-14 |
| stR (R) | P (NA on grid)? | N | Y (L1)? | Y? | Y? | GPL-3 | 0.7.1, 2025-09-03 |
| forecast::mstl (R) | N | N | Y? | Y | N | GPL-3 | 9.0.2, 2026-03-18 |
| EGRET/EGRETci (R) | Y | Y | N? | Y | Y | CC0 | 3.0.12, 2026-07-30 / 2.0.5, 2025-04-17 |
| mgcv (R) | Y | Y (cnorm)? | P (scat)? | Y (te) | Y | GPL>=2 | 1.9-5, 2026-11-02 |
| baytrends (R) | Y? | Y (left/interval) | ? | Y | Y? | GPL-3 | 2.0.14, 2026-02-24 |
| rkt (R) | Y (decimal dates) | N | rank-based | N | ? | GPL-2 | 1.9, 2026-09-16 |
| trend / Kendall (R) | N? | N | rank-based | N | Sen CI | GPL | 1.1.10, 2026-10-24 / 2.2.2, 2025-12-22 |
| NADA / NADA2 (R) | Y | Y | rank-based | N | ? | GPL / MIT | 1.6-1.2, 2025-08-29 / 2.0.2, 2026-03-23 |
| LWP-Trends (R scripts) | Y | Y | rank-based | N (flow-adjust via smoother?) | Sen CI | not stated | v2502, 2025-03-20 |
| wql (R) | N? | N | rank-based | N | ? | GPL-2 | 1.0.4, 2026-10-25 |

Sources for the release and licence columns are the PyPI/crandb links in Q1–Q3. Feature cells without "?" are cited in Q1–Q3; cells with "?" are prior knowledge or inference.

- What is missing in MannKS specifically (verified by grepping its source): deseasonalisation or decomposition, covariate or flow adjustment (no partial Kendall equivalent to rkt `cv` or NADA2 `centrend`), and component plots — [mannks 0.7.2 source](https://pypi.org/project/mannks/0.7.2/#files); [rkt() help](https://rdrr.io/cran/rkt/man/rkt.html); [rdocumentation NADA2](https://www.rdocumentation.org/packages/NADA2/versions/2.0.2)

### Inferences (candidate gap statement for a "harmonics + robust LOWESS" feature in MannKS)
1. **Irregular-native seasonal decomposition in Python.** statsmodels STL needs a regular grid. A harmonic least-squares seasonal component evaluated at the actual timestamps, with a robust LOWESS trend on arbitrary x, needs no interpolation or resampling. That is the key difference from STL/MSTL/stlplus/STR.
2. **Censoring-aware decomposition.** No Python decomposition handles `<DL` values. Options:
   - a Tobit/EM harmonic fit;
   - `ndimpute`-style imputation with multiple draws;
   - interval-valued residuals passed to MannKS's censored MK/ATS, so "deseasonalised" censored values remain intervals rather than being substituted.

   This would be the clearest differentiator over pymannkendall and statsmodels.
3. **Robustness.** Bisquare robustness weights shared between the harmonic fit and LOWESS, as in STL's outer loop, but on irregular times.
4. **Optional time-varying seasonality.** Harmonic coefficients that vary slowly, for example local or windowed harmonic regression or harmonics interacted with a smooth in time. This is the nonparametric analogue of WRTDS's time-season weighting and mgcv `te(time, doy)`, neither of which exists in Python outside the early `wrtds` port.
5. **Uncertainty.** Block or wild bootstrap bands on components, consistent with MannKS's existing block bootstrap.
6. **LWP-style flow adjustment.** A robust LOWESS of concentration on log-flow, mirroring LWP-Trends, TAFA and NADA2 `centrend`, to close the remaining LWP-parity gap.
7. **Avoid reinventing.**
   - Do not build a WRTDS clone: `wrtds` (Py) and EGRET (R) exist.
   - Do not build a GAM framework: pyGAM and mgcv exist.
   - Do not rebuild STL on a regular grid: statsmodels exists.
   - The new value is the *combination*: irregular, censored, robust, time-varying, with bootstrap uncertainty, wired into MK/Sen and seasonal-Kendall-compatible.
   - Consider borrowing `tspec`'s existing irregular LSSA/JUST decomposition and Tobit machinery (same author).

### Gaps
- No head-to-head tests of the listed Python tools on irregular censored data were run in this research.
- The "?" cells need confirming from each package's docs before they are cited in a final report.
- Maintenance health (commit activity, issue response) beyond release dates is unverified for all GitHub-hosted projects because GitHub API access was restricted in this session.
