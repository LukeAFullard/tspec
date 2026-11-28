# Prior art: harmonic seasonal + robust LOWESS trend (backfitting), and time-varying harmonic coefficients

Scope note: sources marked **[verified]** were opened and read in this session (full text or official documentation). Sources marked **[snippet]** were seen only as search-result summaries. Sources marked **[prior knowledge, not re-opened]** are standard references I'm confident exist, but their details were not re-checked in this session. Treat those as leads to confirm before quoting them in a paper.

## Q1. Is "global annual harmonics (1-4) by least squares + robust LOWESS trend, alternated by backfitting" a named or published method?

### Takeaway
No source found names this exact recipe (fixed sin/cos harmonics 1-4 + robust LOWESS trend such as statsmodels `lowess(it=3)`, alternated by backfitting, on unevenly sampled data). It is, however, a direct special case of well-established ideas: additive models fitted by backfitting with a parametric (harmonic) term plus a loess smoother (Hastie & Tibshirani), and the NOAA "harmonics + polynomial + low-pass-filtered residuals" CO2 curve fit (Thoning et al. 1989). The closest named academic proposal is an unpublished 2013 Western University MSc thesis (Gweon) that combines loess and harmonic regression, but it assumes evenly spaced data. Adding this to a package would be a **re-implementation or assembly of known pieces**, not a new method. Its value is the engineering: native irregular sampling, robustness and diagnostics.

### Cited Findings
- **NOAA CCGCRV (Thoning, Tans & Komhyr 1989, JGR 94(D6):8549-8565)** is the closest widely used analogue. It is two steps: (1) least-squares fit of a polynomial plus yearly harmonics, then (2) FFT low-pass filtering of the residuals. Trend = polynomial + long-cutoff filtered residuals. Typical NOAA settings are "3 polynomial terms (a quadratic) and 4 yearly harmonics". The FFT step "requires that the data be equally spaced without gaps", so it does not handle irregular sampling natively. It is not robust and does a single pass, not iterated backfitting. Implementations: C `ccgcrv` and Python `ccgfilt` from NOAA. — [NOAA GML curve-fitting page](https://gml.noaa.gov/ccgg/mbl/crvfit/) [verified via search summary of official page]; [ccgcrv man page](https://gml.noaa.gov/aftp/user/john/ccgcrv/help/ccgcrv.html) [snippet]
  - The harmonic count used by CCGCRV (4 annual harmonics) is the same as the user's default of 1-4 harmonics. The main structural difference is that CCGCRV smooths residuals with a low-pass filter (needs a regular grid), where the user uses robust LOWESS (works on any sampling) and iterates.
- **Comparison of CO2 curve-fitting programs (Pickers & Manning 2015, Atmos. Meas. Tech. 8:1469):** compared CCGCRV, HPspline and STL on CO2, CH4 and O3 records and found that conclusions can depend on which program is used. This is useful prior art for benchmarking claims. — [AMT 8, 1469, 2015](https://amt.copernicus.org/articles/8/1469/2015/amt-8-1469-2015.pdf) [snippet]
- **Gweon, H. (2013), "Seasonal Decomposition for Geographical Time Series using Nonparametric Regression," MSc thesis, Western University (supervisor A. I. McLeod).** It proposes a method "based on both loess and harmonic regression" with an optimal model-selection method, compared against STL, and adapts a seasonal adjustment algorithm to daily data. Its abstract notes that decomposition "often requires that time series be evenly spaced; any missing value is therefore necessarily estimated". — [Western ETD 1222](https://ir.lib.uwo.ca/etd/1222) [snippet; full text returned HTTP 403]
  - **Conflict:** one search summary said the thesis uses backfitting (alternating loess trend and harmonic seasonal fit). A second summary said backfitting could not be confirmed. Treat "Gweon uses backfitting" as **unverified**.
- **McLeod & Gweon, "Optimal Deseasonalization for Monthly and Daily Geophysical Time Series," Journal of Environmental Statistics (c. 2013), R package `deseasonalize` (McLeod & Gweon 2012).** It uses harmonic regression for the seasonal mean and SD (daily period 365.25), with the number of harmonics chosen by AIC/BIC/generalized AIC (BIC is the default). There is **no loess trend and no backfitting**. The paper says `stl()` is "only applicable to monthly series" and is "less automatic". — [McLeod & Gweon PDF](https://www.stats.uwo.ca/faculty/aim/vita/pdf/ds.pdf) [verified, full text read]
- **Hastie & Tibshirani (1993), "Varying-Coefficient Models," JRSS B 55(4):757-779.** Coefficients change smoothly with an "effect modifier" (for example, time), estimated by an iterative smoothing scheme. Combined with their additive-model and backfitting framework, a model of the form `y = f(t) + Σ_k [a_k(t) cos(2πkt) + b_k(t) sin(2πkt)]` is a textbook varying-coefficient model. — [Scilit record](https://scilit.com/publications/bf60d11826c7b073158c3cb1e3aafdcc) [snippet; page range conflicts between 757-779 and 757-796, the first is more likely]
- **Background (not re-opened):** Hastie & Tibshirani (1986, Statistical Science; 1990 book *Generalized Additive Models*) define backfitting for additive models that mix parametric terms with loess/spline smoothers. Cleveland (1979, JASA 74:829-836) defines robust LOWESS with bisquare robustness iterations, which statsmodels `lowess(it=3)` implements. Cleveland, Cleveland, McRae & Terpenning (1990, J. Official Statistics 6:3-73) define STL, an inner loop of loess backfitting with outer robustness iterations, on regularly spaced data. [prior knowledge, not re-opened]
- **iAR R package `harmonicfit`:** fits harmonics to irregularly observed series, optionally removing a linear trend, with weights. This is a parametric trend, not LOWESS. — [iAR harmonicfit doc](https://rdrr.io/cran/iAR/man/harmonicfit.html) [snippet]
- **Lomb-Scargle + harmonic regression for uneven data (LSPR, Bioinformatics 2011):** estimates the period with Lomb-Scargle, then fits a harmonic regression in the time domain. There is no LOWESS trend. — [LSPR, doi:10.1093/bioinformatics/btr041](https://dx.doi.org/10.1093/bioinformatics/btr041) [snippet]
- **wotan (Hippke et al. 2019, AJ):** a Python library for robust detrending of unevenly sampled light curves, including LOWESS (Cleveland 1979/1981) with least-squares or biweight robust estimators. It has no explicit harmonic seasonal term. — [arXiv:1906.00966](https://arxiv.org/pdf/1906.00966) [snippet]

### Inferences
- "Harmonic regression seasonal + LOWESS trend via backfitting" is a straightforward instance of an additive model (parametric periodic term + nonparametric smooth). Any statistician would recognise it as a partially linear or semiparametric additive model. It is unlikely to be publishable as a new method on its own, but it is defensible and well grounded.
- The closest established analogues for the global-harmonic version are:
  - CCGCRV, the closest in spirit and the same harmonic count; it differs in using an FFT filter that needs regular data, a single pass and no robustness.
  - STL, which differs in using loess for the seasonal component and needing regular data.
  - Prophet and SEAWAVE-Q, which take parametric seasonal approaches (see Q2).

### Gaps
- Could not read the Gweon (2013) thesis full text (HTTP 403 on both the repository and CORE). Whether it uses backfitting, robust loess, or any irregular-sampling handling is unverified.
- Did not find any hydrology or water-quality paper that explicitly names "harmonic + LOWESS backfitting". Absence of evidence after targeted searches, not proof of absence.
- Thoning et al. (1989) primary text was not opened. Details come from NOAA's own documentation, which says the current code is a "slight modification" of the 1989 filter.

## Q2. Which published methods have TIME-VARYING harmonic (seasonal) coefficients, and how do they handle irregular sampling, robustness and window selection?

### Takeaway
Time-varying seasonality is well covered by four families: (a) **local, kernel-weighted regression** (WRTDS is the canonical water-quality example and is the closest existing method to "kernel-weighted time-varying harmonic coefficients"); (b) **state-space / Kalman models** (Dynamic Harmonic Regression and its irregular-sampling extension ASDHR, S-CCD, TBATS); (c) **penalised or regularised smooth interactions** (GAM tensor-product interactions such as baytrends/wqtrends, and STR); (d) **piecewise-constant harmonics between breakpoints** (BFAST, CCDC). None of them combines all of the following: native irregular sampling, a robustness-iterated kernel-weighted local harmonic fit, a robust LOWESS trend, and data-driven window selection.

### Cited Findings

**WRTDS (Hirsch, Moyer & Archfield 2010, JAWRA 46(5):857-880; R package EGRET)**: the closest water-quality prior art.
- Model: ln(c) regressed on time t, ln(Q), sin(2πt) and cos(2πt), described as "linear in t, linear in ln(Q), and sinusoidal on an annual period". So it uses **one annual harmonic** (a "four variable model") plus intercept. — [PMC3307614](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/) [verified]
- Coefficients are **re-estimated at every estimation point** ("estimated for every combination of Q and t values where estimates are required") using the **product of tricube weights** in time, season and discharge distance. This makes the harmonic amplitude and phase vary in time and with discharge. Results are stored on a grid and interpolated. — [PMC3307614](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/) [verified]
- Windows: the 2010 paper used half-windows of 10 years (time), 0.5 years (season) and 2 ln units (Q), with at least 100 observations of nonzero weight; windows grow by 10% if needed. EGRET defaults are `windowY = 7, windowQ = 2, windowS = 0.5, minNumObs = 100, minNumUncen = 50, edgeAdjust = TRUE`. **Windows are user-set defaults, not data-driven.** — [PMC3307614](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/) [verified]; [EGRET runSurvReg doc](https://water.code-pages.usgs.gov/EGRET/reference/runSurvReg.html) [snippet]
- Robustness: the 2010 paper describes **no robust (outlier-downweighting) estimator**. Influence is limited only by the kernel weights. — [PMC3307614](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/) [verified]
- Censoring: the 2010 paper says WRTDS "does not have the capability of analyzing censored data". EGRET later fits each local regression with `survival::survreg` on interval-censored log concentrations (`Surv(log(ConcLow), log(ConcHigh), type="interval2")`). — [PMC3307614](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/); [EGRET runSurvReg source](https://rdrr.io/cran/EGRET/src/R/runSurvReg.R) [snippet]
- Irregular sampling: handled natively, because weights are computed from actual decimal times. Data requirements: more than 200 samples over at least 20 years, plus a **complete daily discharge record**. — [PMC3307614](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/) [verified]
- How WRTDS differs from the user's proposed method:
  - (i) it needs discharge as a covariate; the user's method is univariate;
  - (ii) it fits one joint local regression with no separate trend/seasonal backfitting, and the trend is a local linear term in t inside each local fit, not a LOWESS smoother;
  - (iii) it uses one harmonic, not 1-4;
  - (iv) it has no robustness iterations;
  - (v) its windows are fixed defaults, not data-driven;
  - (vi) it adds a weighted seasonal-distance kernel, which the user's design does not need because harmonics already encode season.

**Dynamic Harmonic Regression, DHR (Young, Pedregal & Tych 1999, J. Forecasting 18:369-394; CAPTAIN Toolbox, Taylor et al. 2007, Env. Modelling & Software 22:797-814)**
- DHR is a state-space unobserved-components model: trend plus harmonics whose **amplitudes follow (integrated) random walks**, estimated by Kalman filter and fixed-interval smoothing, implemented in the MATLAB CAPTAIN Toolbox. Hyperparameters (noise variance ratios, NVRs) were originally chosen by fitting the DHR spectrum to an AR spectrum of the data. — [Mindham & Tych preprint](https://eprints.lancs.ac.uk/id/eprint/138014/1/Mindham_and_Tych_2019_submitted.pdf) [verified, full text read]; original [DHR paper PDF](http://www.es.lancs.ac.uk/cres/papers/available/dhr.pdf) [snippet]
- **Irregular-sampling extension ASDHR: Mindham, D.A. & Tych, W. (2019), "Dynamic harmonic regression and irregular sampling; avoiding pre-processing and minimising modelling assumptions," Environmental Modelling & Software** ([ScienceDirect S1364815218311538](https://www.sciencedirect.com/science/article/abs/pii/S1364815218311538)).
  - It uses a Taylor-series expansion to obtain time-step-dependent state increments, so the transition matrices depend on the actual sampling gaps and no interpolation is needed.
  - Trend and seasonal components are estimated jointly.
  - It is applied to POPs (persistent organic pollutants) at Alert, water-quality cycles and paleoclimate data.
  - NVR choice for irregular data: "choosing the NVRs needs to reflect the time scale of the modelled process, rather than the best fit in any particular sense". This means **window/smoothness selection is not data-driven** in ASDHR.
  - Robustness: there is no robust estimator. In the original DHR workflow, outliers beyond 3 SD of a fitted trend were removed by hand before analysis. "Robustness" in the paper means robustness to data sparseness, not to outliers.
  - Software: MATLAB functions "available from the corresponding author upon request", to be added to CAPTAIN.
  - Source for all of the above: [Mindham & Tych preprint](https://eprints.lancs.ac.uk/id/eprint/138014/1/Mindham_and_Tych_2019_submitted.pdf) [verified; volume/pages not confirmed]
- How ASDHR differs from the user's proposed method: it is a stochastic state-space model (time-varying coefficients as random walks, Kalman smoothing) rather than kernel-weighted least squares. It is not outlier-robust, its smoothness is set by hand via NVRs, and its software is MATLAB on request. **It is the closest existing method on the dimensions "irregular sampling + time-varying harmonic amplitudes + environmental data".**

**Varying-coefficient models (Hastie & Tibshirani 1993, JRSS B 55:757-779)**
- These are general models whose coefficients are smooth functions of an effect modifier such as time. Seasonal amplitude/phase varying in t is a direct application, and kernel-local estimation of varying coefficients is the standard local-polynomial approach (Fan & Zhang line of work). — [Scilit](https://scilit.com/publications/bf60d11826c7b073158c3cb1e3aafdcc) [snippet]; [Fan & Zhang, Ann. Stat. 1999](https://projecteuclid.org/euclid.aos/1017939139) [snippet]
- A **kernel-weighted local harmonic regression in time is a local-constant or local-linear estimator of a varying-coefficient model.** The method class is therefore established statistics, even if not packaged for irregular environmental series.

**GAMs with time-varying seasonality (water quality)**
- Murphy, R.R., Perry, E., Harcum, J., Keisman, J. (2019), "A Generalized Additive Model approach to evaluating water quality: Chesapeake Bay case study," Environmental Modelling & Software (R package **baytrends**). It applies GAMs to a 32-year record of many constituents. — [USGS pub page](https://www.usgs.gov/publications/a-generalized-additive-model-approach-evaluating-water-quality-chesapeake-bay-case) [snippet]
  - [prior knowledge, not re-opened] baytrends model forms include a cyclic day-of-year smooth plus a `ti(cyear, doy)` tensor interaction, which gives seasonality that changes over years. Smoothing is chosen by REML/GCV (data-driven), irregular sampling is native, and the error model is Gaussian (not robust).
- **wqtrends** (R, Beck et al., Tampa Bay Estuary Program / SFEI): built on mgcv. Model `chl ~ s(cont_year, k = large)`, smoothing chosen by mgcv; seasonal metrics are derived from predictions over a day-of-year window. It targets roughly monthly or biweekly monitoring over at least a decade. — [wqtrends vignette](https://cran.rstudio.com/web/packages/wqtrends/vignettes/wqtrends.html) [snippet]
- A Springer (2023) concentration-discharge paper notes that GAMs can estimate time-varying relationships via "time-varying coefficient models". — [Springer 10.1007/s10666-023-09915-z](https://link.springer.com/10.1007/s10666-023-09915-z) [snippet]
- How GAMs differ from the user's proposed method: they use penalised splines (global optimisation, REML/GCV) rather than local kernel weighting. They are not robust by default (no bisquare iterations), and the trend is a spline rather than robust LOWESS. **They are the strongest existing competitor on "irregular + time-varying seasonality + data-driven smoothness".**

**SEAWAVE-Q (Vecchia, Martin & Gilliom 2008, JAWRA 44(5):1308-1324; R package `seawaveQ`, Ryberg & Vecchia 2013 USGS OFR 2013-1255)**
- Log pesticide concentration is modelled as a parametric "seasonal wave": the periodic solution of a differential equation with pulse input, seasonal shift and half-life. It adds streamflow anomalies and a linear trend; v2.0.2 adds a restricted cubic-spline trend (Ryberg & York 2020, USGS SIR 2020-1082). The seasonal wave is **fixed over time**. A California review notes that the fixed-wave assumption can fail when application rates or irrigation change. Censoring is handled via Tobit-type regression [prior knowledge]. — [USGS pub 70033702](https://pubs.usgs.gov/publication/70033702); [CRAN seawaveQ](https://search.r-project.org/CRAN/refmans/seawaveQ/html/seawaveQ-package.html); [CDPR review](https://cdpr.ca.gov/wp-content/uploads/2024/12/seawaveq_model.pdf) [snippet]

**STR (Dokumentov & Hyndman 2022, INFORMS Journal on Data Science 1(1):50-62; R package `stR`)**
- A regularised (ridge-like) regression decomposition with multiple, non-integer-period and complex-topology seasonalities plus covariates. **Robust STR** is LASSO/L1-related (`RSTRmodel`), and `AutoSTR` chooses parameters automatically. The abstract says it works for series with "any regular time index", which implies regular spacing; irregular times are not supported per the abstract. — [arXiv:2009.05894](https://arxiv.org/abs/2009.05894v2) [verified abstract]; [RePEc](https://ideas.repec.org/a/inm/orijds/v1y2022i1p50-62.html); [stR manual](https://archive.linux.duke.edu/cran/web/packages/stR/refman/stR.html) [snippet]
- [prior knowledge] STR's seasonal component is allowed to evolve smoothly over time, regularised by second-difference penalties; the regularisation parameters are chosen by cross-validation in AutoSTR.

**HANTS (Roerink, Menenti & Verhoef 2000, Int. J. Remote Sensing 21(9):1911-1917)**
- A global harmonic least-squares fit with **iterative outlier rejection**: points whose fit error exceeds `fitErrorTol` are excluded and the fit is redone. This is hard-rejection robustness, mainly one-sided for clouds. Irregular sampling is supported via explicit time steps (GRASS `r.hants`; R `geoTS::haRmonics`).
- Harmonic **coefficients are fixed over the series** (not time-varying). Too many frequencies make the fit absorb outliers. Reconstruction degrades with large gaps (Zhou et al. 2012).
- Sources: [geoTS haRmonics](https://search.r-project.org/CRAN/refmans/geoTS/html/haRmonics.html); [GRASS r.hants](https://grass.osgeo.org/grass85/manuals/addons/r.hants.html); [WUR evaluation](https://research.wur.nl/en/publications/evaluation-of-harmonic-analysis-of-time-series-hants-impact-of-ga) [snippet]

**BFAST (Verbesselt, Hyndman, Newnham & Culvenor 2010, RSE 114:106-115) and "Phenological change detection while accounting for abrupt and gradual trends" (Verbesselt, Hyndman, Zeileis 2010, RSE 114:2970-2980)**
- Season is a harmonic model and trend is piecewise linear. Robust regression based on **M-estimation** "reduces the influence of outliers such as clouds", with 3 harmonic terms. Harmonic coefficients are **piecewise constant between detected breaks**, not smoothly time-varying. Breakpoints come from the `strucchange` / OLS-MOSUM machinery. Classic BFAST assumes a regular time series. — [Verbesselt, Hyndman & Zeileis 2010 PDF](http://bfast.r-forge.r-project.org/Verbesselt+Hyndman+Zeileis-2010.pdf) [snippet]
- bfastmonitor (Verbesselt, Zeileis & Herold 2012, RSE 123:98-108) applies harmonic + trend models for near-real-time monitoring. [prior knowledge, not re-opened]

**CCDC (Zhu & Woodcock 2014, RSE 144:152-171, doi:10.1016/j.rse.2014.01.011); COLD (Zhu et al. 2020); S-CCD (Ye, Rogan, Zhu & Eastman 2021, RSE 252:112167)**
- CCDC fits a harmonic + linear-trend model to all available (irregularly dated) Landsat observations. Coefficients are **piecewise constant between detected breaks**, and a break is flagged when residuals exceed thresholds 3 consecutive times. — [MODIS abstract page](https://modis.gsfc.nasa.gov/sci_team/pubs/abstract_new.php?id=10221); [BU OpenBU](https://open.bu.edu/items/e91f4cdc-0810-467b-b02e-51e36c91a3a3) [snippet]
  - [prior knowledge, not re-opened] CCDC uses Tmask (Zhu & Woodcock 2014, RSE) for cloud/outlier screening via a robust iteratively reweighted least squares (RIRLS) harmonic fit, and Lasso-regularised OLS for the main model.
- **S-CCD** replaces the refits with a **Kalman filter** (structural time-series model), so the harmonic coefficients evolve stochastically over time. Implemented in `pyxccd`. — [pyxccd docs](https://pyxccd.readthedocs.io/en/latest/7_near_realtime_logging_hls.html); [MDPI RS 12(19):3135 summary](https://www.mdpi.com/2072-4292/12/19/3135) [snippet]

**Other remote-sensing harmonic variants**
- **HAPO, "A novel regression method for harmonic analysis of time series" (ISPRS J. Photogramm. Remote Sens. 2022):** harmonic regression for unevenly distributed time series with an adaptive penalty to limit overfitting across gaps. Coefficients are global (not time-varying). — [ScienceDirect S0924271622000107](https://www.sciencedirect.com/science/article/pii/S0924271622000107) [snippet]
- A recent preprint on resilience of non-stationary systems models seasonality with **harmonic terms within moving temporal windows**. It notes that robust regression can be used against outliers and that weights can be integrated via weighted least squares. This is a moving-window, time-varying harmonic approach, but its focus is resilience indicators, not decomposition software. — [PMC13743781](https://pmc.ncbi.nlm.nih.gov/articles/PMC13743781) [snippet; details unverified]
- **WOMBAT v2.0 (flux inversion, arXiv:2210.10479):** a seasonal component written as K harmonics with **time-varying amplitude A_{c,k} and phase P_{c,k}** (Bayesian hierarchical model). — [arXiv:2210.10479](https://arxiv.org/pdf/2210.10479) [snippet]
- TIMESAT (Jönsson & Eklundh 2002 IEEE TGRS; 2004 Computers & Geosciences): local asymmetric-Gaussian / double-logistic or Savitzky-Golay fits per season with upper-envelope weighting. It gives per-season (hence time-varying) phenology, but not a harmonic model. [prior knowledge, not re-opened]
- BEAST (Zhao et al. 2019, RSE 232:111181): Bayesian model averaging over changepoints with harmonic seasons of varying order; coefficients are piecewise constant between changepoints. [prior knowledge, not re-opened]

**Classical decompositions (regular data)**
- STL (Cleveland et al. 1990, J. Official Statistics 6:3-73): loess seasonal (cycle-subseries) + loess trend with bisquare robustness iterations. Seasonality is time-varying through the `s.window` span. It **requires regular spacing**; R `stlplus` (Hafen) tolerates missing values on a regular grid. [prior knowledge, not re-opened]
- MSTL (Bandara, Hyndman & Bergmeir 2021, arXiv:2107.13462; `forecast::mstl`, statsmodels `MSTL`) applies STL iteratively for multiple seasonalities on regular data. [prior knowledge, not re-opened]
- TBATS (De Livera, Hyndman & Snyder 2011, JASA 106:1513-1527) uses trigonometric seasonality with stochastically evolving coefficients (innovations state space) on regular data. [prior knowledge, not re-opened]
- RobustSTL (Wen et al. 2019, AAAI) is a robust sparse-regularised decomposition on regular data. [prior knowledge, not re-opened]
- Prophet (Taylor & Letham 2018, The American Statistician 72(1):37-45; R/Python `prophet`): Fourier-series seasonality with **fixed coefficients** (seasonal components added by period plus number of Fourier terms) and a piecewise-linear or logistic trend with changepoints. It works with irregularly timestamped and missing data because it is a regression on time. — [PeerJ preprint page](https://peerj.com/preprints/3190); [CRAN prophet manual](https://cran.r-project.org/web/packages/prophet/refman/prophet.html) [snippet]
  - [prior knowledge] Prophet's default yearly Fourier order is 10. Its likelihood is Gaussian (not robust), fitted by MAP in Stan.

**Epidemiology**
- Serfling-type cyclic regression (Serfling 1963) for influenza mortality uses a fixed harmonic seasonal + polynomial trend. [prior knowledge, not re-opened; no time-varying version verified in this session]

### Comparison table (for the report writer)

| Method | Irregular times native | Outlier-robust | Seasonal coeffs time-varying | Smoothness / window choice | Software |
|---|---|---|---|---|---|
| CCGCRV (Thoning 1989) | No (FFT needs regular) | No | No (global harmonics) | User cutoffs | NOAA C / Python `ccgfilt` |
| WRTDS (Hirsch 2010) | Yes | No (kernel only) | Yes (local tricube in t, Q, season; 1 harmonic) | Fixed defaults 7 yr / 2 lnQ / 0.5 yr | R `EGRET` |
| DHR (Young 1999) | No | No | Yes (random-walk amplitudes) | NVRs by spectral ML fit | MATLAB CAPTAIN |
| ASDHR (Mindham & Tych 2019) | **Yes** | No (sparseness-robust only) | **Yes** | NVRs set by user judgement | MATLAB, on request |
| Varying-coef. models (H&T 1993) | Yes (in principle) | Not inherently | Yes | Spline/kernel smoothing (CV possible) | general (mgcv etc.) |
| GAM `ti(year, doy)` (baytrends/wqtrends) | Yes | No (Gaussian) | Yes (tensor interaction) | REML/GCV (data-driven) | R `baytrends`, `wqtrends`, `mgcv` |
| SEAWAVE-Q (Vecchia 2008) | Yes | No | No (fixed wave) | Parametric | R `seawaveQ` |
| STR (Dokumentov & Hyndman 2022) | No (regular index) | Yes (Robust STR, L1) | Yes | AutoSTR (CV) | R `stR` |
| HANTS (Roerink 2000) | Yes (time steps) | Hard rejection | No | User tolerance / #freq | GRASS `r.hants`, R `geoTS` |
| BFAST (Verbesselt 2010) | No (classic) | Yes (M-estimation) | Piecewise constant between breaks | Break tests | R `bfast` |
| CCDC / COLD (Zhu 2014) | Yes | Screening via Tmask (RIRLS) [unverified] | Piecewise constant between breaks | Thresholds | `pyxccd`, GEE |
| S-CCD (Ye 2021) | Yes | Partly | Yes (Kalman) | State-space noise settings | `pyxccd` |
| STL / MSTL | No | Yes (bisquare) | Yes (via s.window) | User spans | R `stats`, statsmodels |
| TBATS | No | No | Yes (stochastic) | AIC | R `forecast` |
| Prophet | Yes | No (Gaussian) | No | Priors / changepoints | R/Python `prophet` |

### Inferences
- **The closest existing method to "kernel-weighted, time-varying harmonic coefficients on irregular data" is WRTDS.** It does exactly local tricube-weighted harmonic regression in time on irregular water-quality samples, but with one harmonic, a discharge covariate, no robustness iterations and fixed windows.
- **The closest on "irregular + smoothly time-varying amplitudes + environmental decomposition" is ASDHR (Mindham & Tych 2019).** It is state-space rather than kernel-based, not robust, and has hand-set smoothness.
- **The closest on "data-driven smoothness for time-varying seasonality on irregular data" is the GAM tensor-interaction approach** (baytrends), which is not robust and uses a spline trend.
- In statistical terms, a kernel-weighted local harmonic fit is a local-polynomial varying-coefficient estimator (Hastie & Tibshirani 1993; Fan & Zhang 1999), so the estimator class itself is not new.

### Gaps
- Could not open full texts of CCDC/Tmask, Prophet, STR, BFAST or TBATS in this session (403s or PDF extraction failures). The bracketed "[prior knowledge]" details should be confirmed before publication.
- The resilience preprint (PMC13743781) with moving-window robust harmonics was only seen as a snippet. Its exact estimator (kernel vs boxcar window, IRLS or not, irregular times or not) is unverified and worth checking, as it could be close prior art.
- No published "robust local harmonic regression" in hydrology was found by name. The remote-sensing literature uses robust global or piecewise harmonics, not smoothly kernel-varying ones.

## Q3. Does any published method combine ALL of: native irregular sampling + robust iterations + kernel-weighted time-varying harmonic coefficients + robust LOWESS trend + data-driven window selection?

### Takeaway
No such combined method was found. Each ingredient exists separately: irregular-time kernel-weighted harmonics (WRTDS), robust bisquare iterations (STL, LOWESS, BFAST M-estimation), time-varying harmonics on irregular data (ASDHR, S-CCD, GAM interactions) and data-driven smoothing (GAM REML/GCV, AutoSTR). The specific combination appears **unpublished as a single named method**. That makes it a reasonable **novel engineering combination**, not a fundamentally new statistical idea. It should be described as "a robust, irregular-time, kernel-local varying-coefficient harmonic decomposition (cf. WRTDS, STL, DHR)".

### Cited Findings
- **WRTDS** has irregular times and kernel-weighted time-varying harmonics, but no robustness iterations, no LOWESS trend, fixed windows and one harmonic. — [PMC3307614](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/); [EGRET runSurvReg](https://water.code-pages.usgs.gov/EGRET/reference/runSurvReg.html)
- **ASDHR** has irregular times and time-varying harmonic amplitudes, but it is state-space (not kernel-based), not outlier-robust, and its smoothness is user-chosen ("rather than the best fit in any particular sense"). — [Mindham & Tych preprint](https://eprints.lancs.ac.uk/id/eprint/138014/1/Mindham_and_Tych_2019_submitted.pdf)
- **STL** has robust iterations, loess trend and time-varying seasonality, but needs regular spacing and its spans are user-chosen. — Cleveland et al. 1990 [prior knowledge]
- **Robust STR** is robust (L1) with time-varying seasonality and automatic parameter selection, but requires a regular time index. — [arXiv:2009.05894](https://arxiv.org/abs/2009.05894v2)
- **GAMs** (baytrends/wqtrends) handle irregular times with time-varying seasonality and data-driven smoothing, but are not robust and use a spline trend rather than LOWESS. — [USGS Murphy et al. 2019](https://www.usgs.gov/publications/a-generalized-additive-model-approach-evaluating-water-quality-chesapeake-bay-case); [wqtrends](https://cran.rstudio.com/web/packages/wqtrends/vignettes/wqtrends.html)
- **BFAST** has a robust (M-estimation) harmonic fit, but its coefficients are piecewise constant and it assumes regular data. — [Verbesselt et al. 2010](http://bfast.r-forge.r-project.org/Verbesselt+Hyndman+Zeileis-2010.pdf)
- **HANTS** handles irregular times with iterative outlier rejection, but its harmonics are global. — [GRASS r.hants](https://grass.osgeo.org/grass85/manuals/addons/r.hants.html)
- **CCGCRV** uses the same harmonic count (4) with a filtered-residual trend, but needs regular data and is non-robust. — [NOAA GML](https://gml.noaa.gov/ccgg/mbl/crvfit/)

### Inferences
- **Global-harmonics + robust LOWESS (backfit) version:** this is effectively a re-implementation of a textbook semiparametric additive model and a robust, irregular-time cousin of CCGCRV. It is worth adding to a package for utility, but should not be claimed as a novel method. Recommended framing: "harmonic-regression seasonal + robust LOWESS trend, fitted by backfitting (cf. Hastie & Tibshirani 1990; Cleveland 1979; Thoning et al. 1989)".
- **Time-varying (kernel-weighted, robust) version:** no exact precedent was found. The honest novelty claim is the **combination plus software**: robust (bisquare-reweighted) kernel-local varying-coefficient harmonics, alternated with a robust LOWESS trend, on native irregular times, with data-driven bandwidth (for example CV/GCV). Expected reviewer comparisons: WRTDS (water quality), ASDHR/DHR (environmental state-space), GAM `ti(year, doy)` (water quality), STL/Robust STR (statistics) and S-CCD (remote sensing).
- Identifiability caveat worth documenting: with time-varying seasonal coefficients plus a nonparametric trend, the harmonic bandwidth must be wider than about 1 year (and the LOWESS span chosen accordingly). Otherwise trend and seasonal compete in backfitting. WRTDS sidesteps this by fitting one joint local model; DHR handles it through NVR-defined spectral bands.

### Gaps
- Exhaustive verification of non-existence is not possible. Unchecked candidates include: Bayesian structural models with irregular times (for example `KFAS`, `bsts` with missing values on a grid), astronomical "local harmonic" detrending of quasi-periodic variables, the Gweon (2013) thesis full text, and the moving-window resilience preprint (PMC13743781).
- No source was found on data-driven window selection specifically for WRTDS-style kernel harmonic fits (EGRET windows are defaults). A targeted search for "WRTDS window selection cross-validation" was not run.
