# Ship harmonic-LOWESS as MannKS's robust diagnostic layer

**Recommendation: yes, add it, but sell it honestly.** Make "harmonic regression + robust LOWESS" (call it HLR) an opt-in seasonal-trend decomposition and deseasonalisation layer in MannKS. Do not make it a new trend test, and do not make it the default in place of the seasonal Kendall test. On methods, HLR is a re-implementation, not a novel method. It is a textbook semiparametric additive model fitted by backfitting: a parametric harmonic term plus a robust loess smoother, in the tradition of Hastie & Tibshirani, Cleveland (1979) and STL. Its closest operational ancestor is NOAA's CCGCRV CO2 curve fit, which uses the same four annual harmonics but needs a regular grid and is not robust ([NOAA GML](https://gml.noaa.gov/ccgg/mbl/crvfit/)). The kernel-weighted, time-varying-harmonic extension is also built from known parts. It is a local varying-coefficient estimator, and in water quality it is a robust, univariate cousin of WRTDS ([Hirsch et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/)). Still, no published method or maintained Python package was found that combines all of the following:

- native irregular timestamps
- shared bisquare robustness
- time-varying harmonics
- a LOWESS trend
- censoring-aware hand-off to Mann-Kendall/Sen

That combination, and the software, is the defensible contribution. Your own pre-registered validation supports this framing. HLR was significantly beaten on only 1 of 17 real USGS records, and it won every single-factor heavy-tailed, outlier, heteroscedastic and red-noise design. It still failed your own "best in at least 16 of 20 synthetic designs" rule (6/20) and lost by 1.5-2.5x whenever seasonality evolved. So it is a robust default, not a universal winner. The work that matters before release is not more RMSE benchmarking. It is four things:

1. Redesign the robustness so one set of weights is shared by every component.
2. Treat censoring properly instead of substituting half the detection limit.
3. Gate the time-varying mode behind a test.
4. Run a new pre-registered study of Mann-Kendall Type I error and power against the seasonal Kendall test.

## Your held-out test says "robust default, not universal winner"

The motivating evidence is a pre-registered comparison (`validation/decomposition_heldout_plan_3.md`; results in `validation/reports/decomp_v3_results.json`). It compared HLR with six alternatives: non-robust HL, a harmonics + P-spline GAM with GCV, tspec's windowed-harmonic `just_decompose`, STL on monthly bins, a WRTDS-style fit without discharge, and RobustSTL. The HLR configuration was annual harmonics 1-4, statsmodels `lowess(it=3)` with a 3-year span, and 3 backfitting passes. The test bed was 20 synthetic designs (100 replicates each, known truth) and 17 real USGS nitrate and total-phosphorus records from 9 rivers, each with 20 random 80/20 held-out splits.

**The pre-registered verdict was mixed.** The real-data rule passed. HLR was beaten (Nadeau-Bengio corrected t-test, Holm-adjusted) on **only 1 of 17 records**, the Potomac total-phosphorus record, where HL, the GAM and RobustSTL were 2%, 5% and 6% better respectively. HLR also had the lowest mean held-out RMSE most often (**5/17**, against 4 for HL and 3 each for the GAM and WRTDS). The synthetic rule failed: HLR was best or within 5% of best in **6 of 20** designs. Under the plan's own decision rule, HLR therefore does not qualify as the recommended default.

The pattern behind those counts is more informative than the counts themselves:

| Condition (design) | HLR RMSE relative to best | Winner |
|---|---|---|
| Clean Gaussian, any sampling pattern (D01-D08, D10) | 1.08-1.19x | GAM |
| Fast trend wiggle (D13) | 1.24x | GAM |
| Student-t3 noise (D14) | 1.00 (HL 1.17x) | HLR |
| 10% dilution outliers (D15) | 1.00 (HL 1.34x, GAM 1.26x) | HLR |
| Red (OU) noise (D16) | 1.00 (GAM 1.54x) | HLR |
| Heteroscedastic noise (D17) | 1.00 | HLR |
| Evolving seasonal amplitude/phase (D09) | 1.76x | tspec (windowed harmonics) |
| Seasonal regime change (D11) | 2.45x | tspec |
| 25% left-censored, half-DL substitution (D18) | 1.18x | tspec (Tobit) |
| Storm clusters + outliers + evolving season (D19) | 1.46x | tspec |

Four lessons follow, and each one maps to a design decision later in this report.

**Robustness is nearly free and often decisive.** Robust LOWESS costs about 1-2% against non-robust HL on clean data and gains 17-34% under heavy tails and outliers. That makes it the right default for grab-sample water-quality data.

**The GAM's 8-24% edge on clean data comes from data-driven smoothness, and that same feature is what fails under autocorrelation.** The GAM fell to 1.54x on the red-noise design. This is exactly the undersmoothing failure Opsomer, Wang & Yang describe for GCV with positively correlated errors ([Opsomer et al. 2001](https://projecteuclid.org/euclid.ss/1009213287)).

**Global harmonics cannot follow a seasonal pattern that changes.** No amount of tuning fixes that. Only a time-varying mode does.

**Half-DL substitution costs accuracy.** The Tobit-aware method won the one censored design.

On real records the differences are small. HLR was within 3% of the best method on 15 of 17 records, and its ratio to the GAM ranged from 0.79 to 1.09. So the practical case for HLR is robustness and simplicity, not accuracy on typical rivers.

Three limits of this evidence matter:

- The real records are long (32-54 years, 365-1,770 samples). Short NZ-style 10-15-year monthly records are untested.
- Random 80/20 held-out RMSE measures interpolation quality. It says nothing about whether Mann-Kendall run on HLR-deseasonalised data has the right Type I error or power, and that is the question a trend package must answer.
- The validated HLR calls `lowess(it=3)` inside backfitting with an OLS harmonic fit. That robustness architecture is flawed (see the pitfalls section below), so the robust-design wins came despite it, not because of it.

## Every ingredient is decades old; the integration is the contribution

**No source names the exact recipe** (fixed harmonics 1-4 + robust LOWESS, alternated by backfitting, on uneven data). Every component is established, though.

**The theory.** Backfitting additive models with mixed parametric and smooth terms is Hastie & Tibshirani's framework. Robust backfitting with robust local-polynomial smoothers is a well-defined M-type estimator with a studied influence function ([Boente, Martínez & Salibián-Barrera 2017](https://www.stat.ubc.ca/~matias/RBF.pdf)).

**The closest global-harmonic analogues.** NOAA's CCGCRV fits a polynomial plus 4 yearly harmonics and then FFT-filters the residuals. That requires "equally spaced data without gaps", is a single pass, and is not robust ([NOAA GML](https://gml.noaa.gov/ccgg/mbl/crvfit/)). An unpublished 2013 Western University MSc thesis (Gweon) combined loess and harmonic regression, but for evenly spaced series. Whether it used backfitting could not be verified ([Western ETD 1222](https://ir.lib.uwo.ca/etd/1222)). Remote sensing uses robust global harmonics: HANTS applies iterative hard rejection ([GRASS r.hants](https://grass.osgeo.org/grass85/manuals/addons/r.hants.html)), and BFAST uses M-estimation with piecewise-constant harmonics ([Verbesselt et al. 2010](http://bfast.r-forge.r-project.org/Verbesselt+Hyndman+Zeileis-2010.pdf)). Neither pairs those harmonics with a LOWESS trend. The global version is therefore a re-implementation. Describe it as "harmonic-regression seasonal + robust LOWESS trend fitted by backfitting (cf. Hastie & Tibshirani 1990; Cleveland 1979; Thoning et al. 1989)".

**Time-varying seasonality is crowded territory.**

- **WRTDS is the closest water-quality prior art.** For every estimation point it re-fits ln(c) on time, ln(Q), sin(2πt) and cos(2πt) using tricube weights in time, season and discharge. So amplitude and phase drift natively on irregular dates ([Hirsch et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/)). It differs from the proposed design in five ways: it needs a complete daily discharge record, uses one harmonic, has no robustness iterations, has no separate trend smoother, and uses fixed, experience-based windows (EGRET defaults: `windowY = 7`, `windowS = 0.5`, `minNumObs = 100`) ([EGRET runSurvReg](https://search.r-project.org/CRAN/refmans/EGRET/html/runSurvReg.html)).
- **The closest on "irregular sampling + smoothly varying harmonic amplitudes" is Mindham & Tych's ASDHR.** It is a state-space dynamic harmonic regression with gap-dependent transition matrices. It is not outlier-robust, its smoothness is set by judgement "rather than the best fit in any particular sense", and its software is MATLAB on request ([Mindham & Tych preprint](https://eprints.lancs.ac.uk/id/eprint/138014/1/Mindham_and_Tych_2019_submitted.pdf)).
- **GAM tensor interactions in baytrends** give irregular, data-driven, time-varying seasonality, with Gaussian (non-robust) errors ([USGS, Murphy et al. 2019](https://www.usgs.gov/publications/a-generalized-additive-model-approach-evaluating-water-quality-chesapeake-bay-case)). You have ruled this route out.
- **STL and Robust STR** are robust with evolving seasonality, but both need a regular time index ([Dokumentov & Hyndman](https://arxiv.org/abs/2009.05894v2)).

In statistical terms, a kernel-weighted local harmonic fit is a local-polynomial estimator of a varying-coefficient model ([Fan & Zhang 1999](https://projecteuclid.org/euclid.aos/1017939139)). The estimator class is not new.

| Method | Irregular times | Outlier-robust | Time-varying harmonics | Smoothness choice |
|---|---|---|---|---|
| CCGCRV | No | No | No | User cut-offs |
| WRTDS / EGRET | Yes | No | Yes (1 harmonic, kernel) | Fixed defaults |
| ASDHR | Yes | No | Yes (state space) | User NVRs |
| GAM `ti(year, doy)` | Yes | No | Yes (penalised) | REML/GCV |
| STL / Robust STR | No | Yes | Yes | User / CV |
| HANTS / BFAST | Yes / No | Hard rejection / M-est. | No / piecewise | User / break tests |
| **Proposed robust local HLR** | **Yes** | **Yes (shared bisquare)** | **Yes (kernel, K ≤ 4)** | **Time-unit spans, gated** |

**The honest novelty claim is narrow.** No exact precedent was found for the full combination: irregular times, bisquare-reweighted kernel-local harmonics, a robust LOWESS trend, and data-driven or gated window choice. Absence after targeted searches is not proof. Before claiming novelty in a paper, check two leads: a moving-window robust-harmonic resilience preprint seen only as a snippet ([PMC13743781](https://pmc.ncbi.nlm.nih.gov/articles/PMC13743781)) and the Gweon thesis full text.

## Practitioners handle seasonality inside the test, not before it

The reference US text, USGS TM 4-A3 (Helsel et al. 2020), offers a menu: nonparametric, mixed or parametric seasonal handling, each with or without adjustment for flow. Its nonparametric default is the **seasonal Kendall test** with a within-season Sen slope, run on raw values or on residuals from a LOESS of concentration on flow ([USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)).

Three of its positions bear directly on this feature.

**It disfavours deseasonalise-then-test.** Subtracting seasonal medians and then regressing on time has "generally lower power" and is "not preferred". The reason given is that it uses many parameters and ignores the smoothness of the annual cycle ([USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)).

**It endorses harmonics, with a caveat.** sin/cos regression is the canonical parametric seasonal model. Harmonics are added in sin/cos pairs, checked by F-test, and reported as amplitude and peak day. The caveat is that harmonics can become a "straightjacket" when there are abrupt freeze-thaw or growing-season breaks ([USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)).

**It flags the seasonal Kendall test's blind spot.** The test assumes one trend shared by all seasons, which can be "a gross over-simplification". TM 4-A3 recommends per-season plots and the van Belle-Hughes homogeneity test ([USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)).

HLR's smooth harmonics answer the "too many parameters" criticism of median deseasonalising. A time-varying mode answers the homogeneity concern. The text never recommends "fit harmonics, subtract, then run Mann-Kendall", and no study testing that workflow was found.

**Other regimes use model-based tools.**

- In New Zealand's LWP-Trends practice, used in Ministry for the Environment (MfE) national reporting, a Kruskal-Wallis test chooses between the seasonal and plain Kendall test, flow adjustment is optional, and results are reported as a probability of trend direction rather than a p-value ([Snelder et al. 2022 via OLW](https://ourlandandwater.nz/outputs/continuous-measures-of-confidence-in-direction-of-environmental-trends-at-site-and-other-spatial-scales)). MannKS already mirrors this workflow.
- WRTDS is used where there are more than about 100 samples and a daily flow record. Stationary flow normalisation is "really the only viable approach" below about 20 years of data ([EGRET Overview](https://doi-usgs.github.io/EGRET/articles/Overview.html)).
- Chesapeake Bay runs baytrends GAMs operationally ([Murphy et al. 2019](https://www.chesapeakebay.net/files/documents/Murphy_etal_2019_accepted_GAM_approach_for_Chesapeake_Bay.pdf)).

**Comparisons between methods are scarce and mostly find small differences.** A 2025 study of 137 Melbourne sites compared Sen slope, linear models, GAMs and WRTDS. It found "only minimal differences" and concluded that practitioners "lack a solid understanding of the circumstances in which each method should be used" ([Lintern et al. 2025](https://mssanz.org.au/modsim2025/files/L04.lintern.pdf)). Your real-record result, with most differences between methods within ±5%, agrees.

**Censoring practice sets a hard constraint.** TM 4-A3 prefers Akritas-Theil-Sen (ATS) for multiple detection limits. Its simpler option is to re-censor everything below the highest detection limit, and it warns that half-DL substitution "can place a false trend into the dataset". It also states there is "no suitable nonparametric procedure" for censored data adjusted for a covariate ([USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)).

## Five pitfalls separate a good smoother from a valid trend test

**Pitfall 1: Robustness has to be joint.** If the harmonic term is fitted by OLS while LOWESS runs its own bisquare iterations, an outlier spike is absorbed as a seasonal amplitude change. LOWESS then sees a "clean" residual, and the two weight sets disagree, so convergence can oscillate. STL avoids this with an outer robustness loop around an inner backfit. The final weights multiply both the seasonal and the trend smoothers, and R returns those weights to the user ([R stats::stl](https://search.r-project.org/CRAN/refmans/stats/html/stl.html)). Boente et al. show that robust backfitting of this kind solves a well-defined optimisation problem, and that it exposes outliers the classical fit hides ([Boente et al. 2017](https://www.stat.ubc.ca/~matias/RBF.pdf)). statsmodels `lowess` does not accept external case weights, so the fix needs a small custom weighted local-linear smoother.

**Pitfall 2: Data-driven spans undersmooth under serial correlation.** CV, GCV and AIC all read positive autocorrelation as signal and choose spans that are too small ([Opsomer et al. 2001](https://projecteuclid.org/euclid.ss/1009213287)). AICc avoids the undersmoothing and variability of GCV for linear smoothers ([Hurvich, Simonoff & Tsai 1998](https://ideas.repec.org/a/bla/jorssb/v60y1998i2p271-293.html)), but it shares the same weakness to correlated errors. For a series that feeds Mann-Kendall, undersmoothing is the dangerous direction, and your GAM's red-noise collapse shows it in practice. Spans should be expressed in years, not as fractions of points, and should have a floor.

**Pitfall 3: Time-varying harmonics compete with the trend.**

- **Only amplitude and phase may vary.** A time-varying seasonal intercept is the trend.
- **The seasonal component must be centred on the continuous annual cycle,** not the sample mean, so that changes in sampling seasonality do not leak into level.
- **Windows must be wide.** WRTDS uses 7-10-year time half-windows and a 100-observation floor. Its iterative window widening produces "sawtooth" behaviour and estimates that are "less stable… near the ends" ([Hirsch et al. 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3307614/)).
- **Higher harmonics are poorly determined across seasonal gaps.** With quarterly or monthly sampling, a ±2-year window holds only 16-48 points. Inside such a window, harmonics above the first swing across gaps and invent spurious "seasonal change".

The validation's cost of local fitting on stable-season designs supports this: tspec was 1.4-1.5x worse than the GAM there.

**Pitfall 4: Removing a fitted component changes the Mann-Kendall test.** Residuals from fitted smoothers are not iid. Nominal p-values ignore the uncertainty in the estimated seasonal component. Mann-Kendall must never be run on the LOWESS trend itself, which is a heavily autocorrelated smooth. Remaining serial correlation still needs handling. Pre-whitening removes part of a real trend. Trend-free pre-whitening inflates Type I error at high autocorrelation, and the hydrology community discourages it ([zyp docs](https://search.r-project.org/CRAN/refmans/zyp/html/zyp.html)). Variance correction ([modifiedmk mmkh](https://search.r-project.org/CRAN/refmans/modifiedmk/html/mmkh.html)) and block bootstrap are the safer options. By contrast, the seasonal Kendall test with the Hirsch-Slack correction needs no seasonal model and is robust to serial correlation except under strong persistence or very short records ([USGS](https://www.usgs.gov/publications/a-nonparametric-trend-test-seasonal-data-serial-dependence)).

**Pitfall 5: Censoring has to stay censored.** Substitution creates artificial trends when reporting limits change ([SLU](https://pub.epsilon.slu.se/id/document/20442440)). Subtracting a fitted seasonal value from "<0.5" yields a censored residual whose limit varies by season, which turns a single-limit record into a multiple-limit one. That is harmless only if the downstream test handles multiple limits, which ATS does ([NADA2](https://cran.ms.unimelb.edu.au/web/packages/NADA2/refman/NADA2.html)). No published robust-LOWESS or backfitting method handles left-censored responses natively.

**Uncertainty must come from refitting the whole pipeline.** Use a time-block residual bootstrap or a dependent wild bootstrap, and refit including the robustness weights. Pointwise bands are not simultaneous bands; sup-t quantiles give simultaneous coverage ([Claeskens & Van Keilegom 2003](https://projecteuclid.org/journals/annals-of-statistics/volume-31/issue-6/Bootstrap-confidence-bands-for-regression-curves-and-their-derivatives/10.1214/aos/1074290329.pdf)). Bootstrap bands centre on the smoothed function, so at the record ends they are variability bands, not coverage of the truth.

## Python has no irregular, censored, robust decomposition wired to Mann-Kendall

**MannKS 0.7.2 has none of these pieces.** It already offers censored seasonal Kendall, ATS, LWP-TRENDS parity, block bootstrap, and rolling, segmented and quantile trend tests. It ships **no** decomposition, smoothing, harmonic or flow-adjustment code. Its own `segmented_trend_test` tells users to "consider… deseasonalization" that the package does not provide ([PyPI mannks](https://pypi.org/project/mannks/)).

**The Python alternatives each miss something.**

- statsmodels STL/MSTL need a regular grid; even the docs' own example resamples and forward-fills first ([statsmodels STL](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html)).
- pymannkendall assumes regular `period` vectors, has no censoring, and has not had a release since 2023 ([PyPI](https://pypi.org/pypi/pymannkendall/json)).
- The new Python `wrtds` port (0.1.0, February 2026, single maintainer) is the only overlap. It is a model-based WRTDS clone that needs discharge ([PyPI wrtds](https://pypi.org/project/wrtds/)).

**R covers the ground piecemeal.** EGRET and mgcv/baytrends handle censored, irregular, time-varying seasonality ([CRAN baytrends](https://cran.r-project.org/web/packages/baytrends/index.html)). rkt covers covariate-partial seasonal Kendall but not censoring ([rkt](https://rdrr.io/cran/rkt/man/rkt.html)). NADA2 provides censored trend tests with covariates ([NADA2](https://www.rdocumentation.org/packages/NADA2/versions/2.0.2)).

**The gap is the integration,** and your tspec repository already contains the hardest parts: irregular windowed harmonics and Tobit/ndimpute censoring. Reuse them; do not rebuild a GAM, a WRTDS or a regular-grid STL.

## Build it as a gated, censoring-aware diagnostic layer

### Design: what to implement

**API.** Add a `decompose()` function returning a result object with these fields:

- `trend`, `seasonal`, `residual` and `deseasonalised` (that is, y − seasonal)
- final robustness `weights`
- amplitude and peak day per harmonic fit, which TM 4-A3 ranks as the best tabular summary of seasonality
- per-window seasonal-coverage and design-condition diagnostics
- the residual autocorrelation function (ACF)

Add a `plot_decomposition()` that uses the matplotlib and seaborn already in the dependency set. Add a `deseasonalize=` option on `trend_test` that runs the Mann-Kendall test and Sen slope on `deseasonalised`, never on `trend`. Keep `seasonal_trend_test` as the primary documented path. Keep the implementation pure numpy/scipy so MannKS takes on no statsmodels dependency.

**Global mode (default).**

- Fit on the log scale by default for concentrations.
- Use annual harmonics up to K = 4, centred on the continuous cycle, with no seasonal intercept.
- Make the trend a weighted local-linear tricube smoother with a span in years (default 3, the validated value, floor 2).
- Wrap an inner backfit of 2-3 passes in an outer bisquare loop. Each outer iteration computes the remainder r = y − s − t and a robust scale (MAD of the uncensored residuals). It then applies one shared weight vector to both the harmonic weighted least squares and the smoother.
- Start from the non-robust (or Huber) fit and only then switch to bisquare, which guards against the non-convexity of a redescending loss.
- Offer `n_harmonics='auto'` by BIC, capped at 1-2 when any circular seasonal gap exceeds about 3 months. Keep the validated fixed K = 4 as the default until v4 says otherwise.
- Offer `span='aicc'` with the 2-year floor as an option only. A fixed time-unit span is the safer default given the evidence on correlated errors.

**Time-varying mode (`seasonal='local'`, opt-in).**

- Use tricube kernel weights in time, multiplied by the shared robustness weights. Default half-window 7 years, the WRTDS precedent.
- Vary only the amplitude and phase coefficients. Use local-linear coefficients in time to reduce boundary bias.
- Shrink K inside windows that have poor seasonal coverage.
- Fall back to the global coefficients when the local weighted [sin, cos] design is ill-conditioned or fewer than about 100 effective observations are present.
- Flag the outer half-window at each record end.

Gate the mode with a test of seasonal constancy. The cheap option is a joint test of t·sin and t·cos interaction terms with block-bootstrap calibration. The general option is a bootstrap-calibrated generalised likelihood ratio (GLR) of local versus constant coefficients ([Fan, Zhang & Zhang 2001](https://pages.stat.wisc.edu/~cmzhang/publication-paper/Annals_of_Statistics_2001_153.pdf)). Offer `seasonal='auto'`, which picks local only when the gate rejects. This is what turns the 1.5-2.5x wins on D09/D11 into a default users can trust, without paying the 1.4-1.5x penalty when seasonality is stable.

**Censoring.**

- Fit the seasonal and trend components on uncensored points, plus a Tobit/EM step (reuse tspec/ndimpute) for the harmonic block.
- Pass each non-detect downstream as a censored deseasonalised value, "< DL − s(t)". MannKS's existing multiple-limit ATS then treats it correctly.
- Never feed half-DL-substituted residuals to Mann-Kendall. Exclude censored points from the robustness scale.
- Above about 50% censoring, or with fewer than about 50 uncensored points, refuse decomposition and recommend the seasonal Kendall test.

**Uncertainty.** Run a time-block (1-2 year) residual bootstrap. Refit the whole robust pipeline each time, using winsorised residuals for heavily downweighted points. Report pointwise and simultaneous component bands and a bootstrap Sen-slope interval that includes seasonal-estimation uncertainty. This builds directly on MannKS's existing `block_bootstrap_*` functions.

### Validation: a v4 pre-registered study

Pre-register it with the same discipline as v3, but aim it at trend inference rather than interpolation. It needs six parts.

1. **Size and power.** Under null and trend designs (irregular, AR(1), changing detection limits, seasonally heterogeneous trends), compare deseasonalised Mann-Kendall with HLR, with local HLR, and with `seasonal_trend_test`. Require empirical size within roughly 0.04-0.06 at α = 0.05, with the autocorrelation option on, and power at least that of the seasonal Kendall test before calling deseasonalised Mann-Kendall an endorsed alternative.
2. **Sen-slope accuracy.** Measure bias and bootstrap-interval coverage of the Sen slope.
3. **Censoring.** Measure the false-trend rate of the censored "< DL − s(t)" route against half-DL substitution when the detection limit steps down mid-record.
4. **The gate.** Measure its false-positive rate on stationary-season designs and its regret against an oracle choice between global and local fits.
5. **No regression.** Show that the shared-weights redesign matches or beats the v3 HLR on all v3 designs.
6. **Short records and record ends.** Test 10-15-year monthly records, and run Hirsch-style "add a year" end-stability checks.

### Claims: what you can say and what you cannot

| Claim | Status |
|---|---|
| "Robust, irregular-time implementation of harmonic + LOWESS backfitting decomposition (cf. Hastie & Tibshirani; Cleveland 1979; CCGCRV; STL)" | Defensible now |
| "In a pre-registered held-out test on 17 USGS records, never significantly worse than six alternatives on 16; most accurate in single-factor heavy-tail, outlier, heteroscedastic and red-noise designs" | Defensible (cite v3) |
| "To our knowledge, no maintained Python package combines irregular-time decomposition, shared robustness, censoring-aware hand-off and Mann-Kendall/Sen" | Defensible, with "to our knowledge" |
| "Valid deseasonalised Mann-Kendall test; alternative to seasonal Kendall" | Only after v4 size/power |
| "Handles censored data" | Only after the censored route is built and validated |
| "New method", "best decomposition", "more accurate than GAMs" | Do not claim: v3 contradicts the last two, and prior art contradicts the first |
| "Novel time-varying robust harmonic decomposition" | Frame as a novel combination plus software, after checking the two leads named above |

## Conclusion

The research changes the question you are deciding. Whether HLR is novel or the most accurate turns out not to matter much. It is neither, and on real rivers the methods mostly tie within a few percent. What matters is that MannKS currently forces users to choose between the seasonal Kendall test, which gives no seasonal description, and leaving the package for R's model-based tools, which need flow records, GAMs, or regular grids. A robust, censoring-honest decomposition on irregular timestamps fills that gap. It provides the amplitude, peak-day and changing-seasonality diagnostics that USGS guidance asks for, and it matches the conditions where your own benchmark found HLR strongest: heavy tails, dilution outliers and autocorrelation, which are typical of grab-sample water quality.

The main risk is scientific, not engineering: a deseasonalise-then-Mann-Kendall path that looks rigorous but has unmeasured Type I error. Two things would make the feature genuinely publishable. One is a v4 study showing that deseasonalised Mann-Kendall keeps nominal size and matches seasonal Kendall power on irregular, censored, autocorrelated data. The other is a gate that switches to local harmonics only when seasonality demonstrably changes. As a by-product, those results would answer the "which method when" question that the water-quality literature itself names as missing.
