# Water-quality practice for seasonality and flow in Mann-Kendall / Sen trend analysis (as of late 2026)

Scope note: the primary sources read in full this session were the USGS *Statistical Methods in Water Resources* (Helsel, Hirsch, Ryberg, Archfield & Gilroy 2020, TM 4-A3, ch. 10 and 12; PDF downloaded from pubs.usgs.gov/tm/04/a03/tm4a3.pdf) and the EGRET overview page. The NZ guidance PDFs (Envirolink 2105-HZLC154, MfE state-and-trend reports) sit behind an Incapsula bot wall, so I could not retrieve their full text. NZ method details below are confirmed only where noted, and the rest are flagged as unverified recollection. I found no 2019–2026 EPA trend guidance in the searches I ran (see Gaps).

## Q1. What do USGS, EPA and NZ guidance recommend for seasonality and flow (SK, seasonal Sen, deseasonalising, flow adjustment, WRTDS, GAMs)?

### Takeaway
The main US reference (USGS TM 4-A3, 2020) offers a 3×2 menu: nonparametric, mixed or parametric, each with or without adjustment for an exogenous variable X such as flow. Its nonparametric default is the Seasonal Kendall (SK) test with a within-season Sen slope, run on raw Y or on residuals from a LOESS of Y on flow. It names WRTDS (EGRET) as the more flexible smoothing method when there are more than about 100 samples. In NZ practice (LWP-Trends, used in MfE national reporting), SK or MK is chosen by a seasonality test, flow adjustment is optional, and the result is reported as confidence in trend direction rather than a p-value. GAMs (Murphy et al. 2019, R package baytrends) are the operational standard in Chesapeake Bay tidal waters.

### Cited Findings
**USGS TM 4-A3 (2020), chapter 12**
- Table 12.4 lists the options for seasonal data:
  - Nonparametric: "Seasonal Kendall test for trend on Y" / "Seasonal Kendall trend test on residuals from loess of Y on X"
  - Mixed: "OLS regression of deseasonalized Y on T" / "Seasonal Kendall trend test on residuals from OLS regression of Y on X"
  - Parametric: "Multiple regression of Y on T and seasonal terms" / "…on X, T, and seasonal terms"

  — [USGS TM 4-A3, Helsel et al. 2020](https://pubs.usgs.gov/publication/tm4A3)
- Defining seasons: they "should be just long enough so that there is some data available for most of the seasons in most of the years of record but no shorter than monthly blocks." Monthly data gives 12 seasons and quarterly data gives 4 — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)
- How SK works: it computes MK within each season and sums the S statistics. "No comparisons are made across season boundaries." The normal approximation holds when seasons × years exceeds about 25. The seasonal Sen slope is "the median of all of these within-season slopes" — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3); original method in [Hirsch, Slack & Smith 1982, "Techniques of trend analysis for monthly water quality data"](https://pubs.usgs.gov/publication/70011649)
- Irregular sampling (explicit guidance relevant to MannKS):
  - Random gaps or extra samples: collapse to the median of each season-year.
  - Systematic change in sampling frequency (e.g. monthly then quarterly): "define the seasons on the basis of the lowest sampling frequency" and take "the observation taken closest to the midpoint of the season." Do not use the median here, because "it will induce a trend in variance, which will invalidate the null distribution."

  — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)
- Deseasonalising by subtracting seasonal medians then running OLS on time: the "method has generally lower power to detect trend than other methods and is not preferred over the alternatives." It is "perhaps the least robust" because it has many parameters and "fails to take advantage of the idea that geophysical processes have some degree of smoothness in the annual cycle" — [USGS TM 4-A3 §12.4.2, §12.4.4](https://pubs.usgs.gov/publication/tm4A3)
- Harmonic (sin/cos) regression is an endorsed parametric option (eq. 12.8, Y = β0 + β1 sin 2πT + β2 cos 2πT + β3 T + β4 X + ε):
  - Seasonality can be reported as amplitude and peak day (an R function MaxDay is supplied).
  - Higher harmonics should be added in pairs and tested with an F-test. "Leaving out just the sine or just the cosine is not a sensible thing to do."
  - The caveat: sin/cos "can become a straightjacket," for example with abrupt growing-season or freeze/thaw breaks.

  — [USGS TM 4-A3 §12.4.3–12.4.4](https://pubs.usgs.gov/publication/tm4A3)
- Ways to describe seasonality, ranked in Table 12.5:
  - Best: "Boxplot by season, or loess of data versus time of year" (graphical) and "amplitude and peak day of cycle" (tabular).
  - Worst: seasonal means with SD or SE bars.

  — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)
- Cyclic smoothing: standard LOESS on day of year is "not appropriate" because late December and early January end up far apart. A circular variant is needed, and WRTDS uses one — [USGS TM 4-A3 §10.3](https://pubs.usgs.gov/publication/tm4A3)
- Flow adjustment (from Hirsch et al. 1982):
  - Fit a LOESS of concentration on a function of discharge, then run MK or SK on the residuals ("flow-adjusted concentration"). This "avoids the problem of identifying trends that are artifacts of the sequence of discharges observed."
  - TM 4-A3 uses span 1.0 in its worked example and says the transformation and span "are judgement calls on the part of the analyst."
  - Alley (1988) showed the two-stage procedure has lower power than an "adjusted variable Kendall test."

  — [USGS TM 4-A3 §12.3](https://pubs.usgs.gov/publication/tm4A3); [USGS 70011649](https://pubs.usgs.gov/publication/70011649)
- Seasonal heterogeneity: SK and the other single-statistic methods "assume a single pattern of trend across all seasons." Opposite trends in different seasons can cancel out. TM 4-A3 recommends per-season MK plots (fig. 12.10) and the van Belle & Hughes (1984) homogeneity chi-square test — [USGS TM 4-A3 §12.4.6](https://pubs.usgs.gov/publication/tm4A3)
- WRTDS:
  - Described as a smoothing method (similar to LOESS) that needs "a fairly large dataset (more than 100 observations)."
  - It "does not prescribe one shape of the concentration versus discharge relation, and it does not prescribe that the trends in these relations be the same in different seasons."
  - It produces flow-normalised concentrations and fluxes.
  - It will make an abrupt change look gradual.

  — [USGS TM 4-A3 §12.8.2](https://pubs.usgs.gov/publication/tm4A3)
- EGRET specifics:
  - Window parameters windowY, windowS and windowQ.
  - Stationary flow normalisation is "really the only viable approach" for records shorter than about 20 years. Generalized flow normalisation (2019) splits the trend into concentration–discharge and discharge components that "sum to the total trend."
  - WRTDS-K (Kalman) is used for daily estimates.
  - The EGRETci bootstrap gives uncertainty.
  - Discharge must be a complete daily record, but water-quality sampling has "no requirements of maximum or minimum frequency."

  — [EGRET Overview (v3.0.x)](https://doi-usgs.github.io/EGRET/articles/Overview.html)
- Choquette et al. 2019 (J. Great Lakes Res. 45:21–39) applied generalized vs stationary flow normalisation to Lake Erie tributary nutrients — [search summary of EGRET bibliography](https://rconnect.usgs.gov/EGRET/articles/References_WRTDS.html) (citation details from search snippet; not read in full)
- Antecedent-flow and seasonal-wave methods:
  - Vecchia (2005) used flow anomalies.
  - SEAWAVE-Q (Ryberg et al. 2014) uses pesticide-specific seasonal wave functions and flow anomalies.
  - TM 4-A3 says adding antecedent-discharge variables gives "considerable advantage" when data are sufficient.

  — [USGS TM 4-A3 §12.8.1](https://pubs.usgs.gov/publication/tm4A3)
- GAMs (Murphy, Perry, Harcum & Keisman 2019, Environ. Model. Softw. 118, doi:10.1016/j.envsoft.2019.03.027):
  - The model allows "non-linear seasonally varying changes over time" and includes flow or salinity.
  - It can represent laboratory or method changes and "left- and interval-censored data."
  - It is implemented in baytrends (mgcv) and used operationally for more than 130 Chesapeake tidal stations.

  — [Murphy et al. 2019 accepted MS](https://www.chesapeakebay.net/files/documents/Murphy_etal_2019_accepted_GAM_approach_for_Chesapeake_Bay.pdf); [baytrends CRAN](https://cran.r-project.org/web/packages/baytrends/baytrends.pdf); [CAST Estuary Trends](https://cast.chesapeakebay.net/EstuaryTrends)
- NZ guidance: a 2021 Envirolink report for Horizons Regional Council, *Guidance for the analysis of temporal trends in environmental data* by Snelder, Fraser, Larned & Whitehead, covers covariate (flow) adjustment, seasonality assessment and formatting censored values, with worked LWPTrends examples — [Envirolink 2105-HZLC154](https://www.envirolink.govt.nz/assets/Envirolink/2105-HZLC154-Guidance-for-the-analysis-of-temporal-trends-in-environmental-data.pdf) (contents known from search snippet only; full text blocked)
- NZ trend-direction confidence: Snelder, Fraser & Whitehead (2022, Environmental Challenges, doi:10.1016/j.envc.2022.100601) propose a "continuous measure of confidence in the direction of a site trend… expressed as a probability" instead of significance testing, aggregated across 352 NZ river sites with spatial correlation — [Our Land and Water output page](https://ourlandandwater.nz/outputs/continuous-measures-of-confidence-in-direction-of-environmental-trends-at-site-and-other-spatial-scales). MfE publications on aggregating and interpreting trends (Snelder & Fraser 2018/2019) and the national river state-and-trend reports, including data to 2024, use this framing — [MfE aggregating trend data 2018](https://environment.govt.nz/assets/Publications/Files/aggregating-trend-data-for-environmental-reporting-final-2018.pdf); [MfE river WQ state and trends](https://environment.govt.nz/assets/publications/river-water-quality-state-and-trends.pdf)
- A Python port of the NZ workflow (environmentaltrends v0.0.4 by Kurt van Ness) is partial confirmation of LWP-style defaults:
  - A Kruskal-Wallis seasonality test at `seasonality_alpha=0.05` selects SK vs MK.
  - Confidence categories default to {0.90: "Very likely", 0.67: "Likely"}, otherwise "Indeterminate."
  - The Sen slope uses a 90% CI.

  — [PyPI environmentaltrends](https://pypi.org/project/environmentaltrends) / [GitHub](https://github.com/kurtvanness/EnvironmentalTrends)

### Inferences
- Harmonic regression is already canonical in USGS guidance (eq. 12.8) as the parametric seasonal model. WRTDS is, in effect, a locally weighted harmonic regression, ln c ~ t + ln Q + sin + cos with tricube weights in time, flow and season (from memory of Hirsch et al. 2010; not re-verified this session). A "harmonic + robust LOWESS" step would therefore not conflict with guidance. It sits between TM 4-A3's "parametric periodic" option and WRTDS.
- The conflict risk lies elsewhere. TM 4-A3 explicitly disfavours deseasonalise-then-test (with seasonal medians and OLS) on power and robustness grounds. A deseasonalise-then-MK workflow would need to show that its power and Type I error are at least as good as SK, especially with smooth harmonics in place of 12 medians. It would also need to propagate the extra degrees of freedom and uncertainty from the fitted seasonal component.
- Harmonics address TM 4-A3's main criticism of median deseasonalising: lack of smoothness and too many parameters. Robust LOWESS can address the "straightjacket" criticism by absorbing non-sinusoidal residual seasonality, if done circularly. This framing would resonate with the USGS text.
- One clear gap: SK assumes the same trend in every season and a fixed seasonal shape. A decomposition that shows changing amplitude or phase, and gives per-season trends, matches TM 4-A3's recommendations (per-season plots, homogeneity test, amplitude/peak-day reporting).

### Gaps
- No current EPA trend-analysis guidance (2019–2026) was found in these searches. EPA appears to host the older USGS TWRI 4-A3 PDF, but whether EPA has newer guidance (e.g. the Unified Guidance for groundwater, 2009) is unverified this session.
- The full LWP-Trends method details could not be read, including span, degrees of freedom, LOWESS vs GAM options for flow adjustment, and season definitions. This is because landwaterpeople.co.nz returned 404 and the Envirolink/MfE PDFs were bot-blocked. From recollection only (unverified): LWP-Trends offers covariate adjustment by LOWESS or GAM of log value vs log flow, recommends checking the flow-adjustment fit, and uses a Kruskal-Wallis seasonality test on de-trended data.

## Q2. Is harmonic and/or LOWESS deseasonalising used for MK/Sen, and are there published comparisons (SK vs deseasonalise-then-MK vs WRTDS vs GAM)?

### Takeaway
Harmonics are used within regression (TM 4-A3 eq. 12.8; WRTDS's local regression) rather than as a deseasonalising pre-step for MK/Sen. I found no agency guidance recommending "fit harmonics (+LOWESS), subtract, then MK/Sen." Published comparisons exist but are scattered. The ones I found are mainly GAM vs SK (Morton & Henderson 2008), WRTDS vs GAM (Beck & Murphy), SK vs WRTDS (USGS SIR 2017-5006 appendix) and a 2025 Melbourne four-way comparison. None that I found tests harmonic deseasonalising followed by MK.

### Cited Findings
- Morton & Henderson (2008, WRR 44, doi:10.1029/2007WR006191) advocate GAMs for nonlinear trends with serially correlated errors. They compare against "Seasonal Kendall's Slope and robust regression" on monthly data with lag-1 autocorrelation above 0.5 — [AGRIS record](https://agris.fao.org/search/en/records/65dfbe3a63b8185d9cae77fb)
- Beck & Murphy compare WRTDS and GAMs in tidal waters. They find "similar potential to characterize system response," with GAMs "less computationally intense" and giving "more accessible estimates of model uncertainty" — [Chesapeake Bay Program PDF](https://www.chesapeakebay.net/documents/Numerical_and_Qualitative_Contrasts_of_Two_Statistical_Models_for_Water_Quality_Change_in_Tidal_Waters._Beck%2C_M._and_Murphy%2C_R._R..pdf)
- USGS SIR 2017-5006 (Oelsner et al., national U.S. river trends) includes an appendix titled "Comparison of Trends Determined Using the Seasonal Kendall Test and the Weighted Regressions on Time, Discharge, and Season Model" — [USGS SIR 2017-5006](https://pubs.usgs.gov/publication/sir20175006) (appendix results not read)
- Lintern, Grey & Kemp (MODSIM 2025):
  - They compared Sen's slope, linear models, GAMs and WRTDS for TSS and turbidity across 137 Melbourne Water sites, 2007–2024. They also tested instantaneous vs daily-mean flow on 40 sites.
  - They found "only minimal differences between some of the outputs."
  - They note that critical comparisons are "less available" and that "we lack a solid understanding of the circumstances in which each method should be used."

  — [Lintern et al. 2025, MODSIM](https://mssanz.org.au/modsim2025/files/L04.lintern.pdf)
- A 2025 Prairie-rivers study (Biogeochemistry) combined WRTDS and Mann-Kendall results in a weight-of-evidence approach — [Springer 2025](https://link.springer.com/article/10.1007/s10533-025-01302-y) (snippet only)
- TM 4-A3 on its own options: deseasonalising by medians has lower power and is "not preferred," and periodic regression risks a "straightjacket" — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)

### Inferences
- Running MK/Sen on residuals from a harmonic + robust-LOWESS seasonal fit would be a novel combination in the water-quality context. Its closest relatives are TM 4-A3's parametric periodic regression and STL-style decomposition. It fills a gap if positioned as (a) an exploratory decomposition and visualisation layer, and/or (b) a pre-whitening of seasonal structure validated against SK on Type I error and power. It should not replace SK as the default test.
- The lack of head-to-head benchmarks, which Lintern et al. 2025 explicitly name as a gap, means that a MannKS validation suite comparing SK, harmonic-deseasonalised MK and WRTDS-like fits on irregular, censored data would itself be a contribution.

### Gaps
- I could not confirm any peer-reviewed paper that specifically evaluates "harmonic deseasonalise then MK" for water quality.
- I did not retrieve the results of the SK vs WRTDS appendix in SIR 2017-5006, or the detailed findings of Morton & Henderson. Choquette et al. 2019 and Lloyd et al. comparisons were not verified.

## Q3. How is censored data (multiple detection limits) handled in these workflows?

### Takeaway
USGS guidance prefers Akritas-Theil-Sen (ATS) for multiple detection limits. Its simpler fallback is to re-censor everything below the highest detection limit and run MK/SK, and it warns that half-DL substitution can create false trends. LWP-style NZ tools use tie-based handling for the Kendall S test and a substitution rule (0.5×DL left, 1.1× right) only for the Sen slope magnitude. WRTDS and GAM workflows use survival (Tobit-like) likelihoods. No nonparametric method exists for censored data adjusted for flow.

### Cited Findings
- From TM 4-A3 §12.7:
  - For multiple detection limits, ATS "will perform the equivalent nonparametric trend test and Theil-Sen slope (Helsel, 2012)."
  - Simpler alternative: recode all data below the highest DL as tied, e.g. "<1, <1, 3, <5, 7 → <5, <5, <5, <5, 7." This loses power, "but if a trend is found after recoding, it can be believed."
  - Substitution such as half the DL "can place a false trend into the dataset."
  - The sign of the Theil-Sen slope is reliable under heavy censoring, but its magnitude is "likely to be in error." With fewer than about 5% censored values, half-DL substitution for the slope is acceptable.

  — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)
- Table 12.8 shows "No test available" for nonparametric trend tests on censored data adjusted for X. Parametric options are Tobit regression on T, or on X and T. The book states: "In situations where we want to adjust for an exogenous variable (X) and we have censoring, there is no suitable nonparametric procedure" — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)
- SK and MK are rank-based and robust to "less than" values — [Hirsch, Slack & Smith 1982](https://pubs.usgs.gov/publication/70011649)
- Murphy et al. GAMs (baytrends) handle left- and interval-censored data through a survival-based likelihood — [baytrends](https://cran.r-project.org/web/packages/baytrends/baytrends.pdf); [Murphy et al. 2019](https://www.chesapeakebay.net/files/documents/Murphy_etal_2019_accepted_GAM_approach_for_Chesapeake_Bay.pdf)
- EGRET's "Random Residuals" for censored values are for graphics only: "These random values are not used in computing any of the WRTDS results." The WRTDS fit itself uses censored (survival) regression, per Hirsch et al. 2010; the survival detail is from memory and not shown on the overview page — [EGRET Overview](https://doi-usgs.github.io/EGRET/articles/Overview.html)
- Python environmentaltrends, which follows the NZ convention: with multiple detection limits, all left-censored values and all non-censored values below the largest left-censored limit are converted to 0.5 × that limit. Right-censored values are converted to 1.1 × the least right-censored limit (`lower_conversion_factor=0.5`, `upper_conversion_factor=1.1`) — [PyPI environmentaltrends](https://pypi.org/project/environmentaltrends)

### Inferences
- A deseasonalise-then-MK step clashes with censoring in a specific way. Subtracting a fitted seasonal value from "<0.5" yields an interval or censored residual whose effective detection limit varies by season. That turns a single-DL record into a multiple-DL one and could induce artefactual trends unless handled by ATS-style or interval logic. Any MannKS harmonic step therefore needs censored-aware fitting (e.g. Tobit or survival harmonics) and a censored residual representation. Otherwise it conflicts directly with TM 4-A3's warning against substitution.
- TM 4-A3's "No test available" for censored data adjusted for flow is a genuine gap. A censored-aware covariate and seasonal adjustment feeding ATS would fill it, but would need validation.

### Gaps
- The LWP-Trends rule for the Kendall S statistic with censoring (which pairs are counted as ties), and its treatment of slopes between two censored values, were not verified from primary documentation. From recollection (unverified), LWP sets pairwise slopes involving censored values to zero or to ties, and follows Helsel 2012.

## Q4. How is serial correlation handled?

### Takeaway
Three approaches are in use: the Hirsch & Slack (1984) SK covariance correction for records of about 10 years or more, MK adjustments such as Yue et al. 2002 prewhitening and Hamed (2008), and the EGRETci block bootstrap, which covers dependence up to about 200 days. TM 4-A3 stresses that none of these handles long-term persistence or quasi-periodic oscillation.

### Cited Findings
- "For datasets of about 10 years or longer, the variance (σ²Sk) can be modified to account for serial correlation (Hirsch and Slack, 1984)." This is implemented in R rkt::rkt and EnvStats::kendallSeasonalTrendTest — [USGS TM 4-A3 §12.4.1](https://pubs.usgs.gov/publication/tm4A3)
- MK autocorrelation adjustments: Yue et al. (2002) prewhitening (R package zyp) and Hamed (2008), among others. Using a dependence-robust test costs "only a very small loss of power" when data are actually independent (Cohn & Lins 2005) — [USGS TM 4-A3 §12.9](https://pubs.usgs.gov/publication/tm4A3)
- WRTDS uses a block bootstrap (Hirsch et al. 2015) that "accounts for the influence of serial correlation at time scales of about 200 days or less, but does not account for longer term persistence" — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)
- "Neither the seasonal Kendall test nor the alternatives can be considered an exact test in the presence of serial correlation" — [USGS 1982/83 trend reports, via search](https://pubs.usgs.gov/publication/70011649)
- NZ: Snelder et al. 2022 account for spatial correlation when aggregating site trends — [OLW](https://ourlandandwater.nz/outputs/continuous-measures-of-confidence-in-direction-of-environmental-trends-at-site-and-other-spatial-scales)

### Inferences
- Deseasonalising removes deterministic seasonality but leaves stochastic autocorrelation, which can be strong after flow adjustment. MannKS would still need Hamed-Rao or block-bootstrap variance on the deseasonalised residuals. Residual autocorrelation diagnostics after decomposition would be a natural output.

### Gaps
- I found no source comparing serial-correlation corrections specifically for irregularly sampled, censored water-quality series.

## Q5. What do practitioners say they need that tools lack?

### Takeaway
The explicit needs in the sources are:
- guidance on which method to use when (Lintern et al. 2025)
- handling of seasonally varying trends (TM 4-A3 §12.4.6)
- handling of non-sinusoidal or abrupt seasonality
- irregular and changing sampling frequency
- censored data adjusted for covariates (no nonparametric method)
- continuous confidence measures instead of significance labels (Snelder et al. 2022)
- accessible uncertainty (Beck & Murphy)

### Cited Findings
- "Less available is a critical assessment and comparison of the trend outputs… we lack a solid understanding of the circumstances in which each method should be used" — [Lintern et al. 2025](https://mssanz.org.au/modsim2025/files/L04.lintern.pdf)
- Single-statistic seasonal tests "will [not] provide any clue" of seasonal differences in trend. TM 4-A3 calls this potentially "a gross over-simplification" — [USGS TM 4-A3 §12.4.6](https://pubs.usgs.gov/publication/tm4A3)
- Seasonal patterns may have "abrupt breaks associated with freezing and thawing, or the growing season," which sin/cos cannot capture without "physically based definition of the timing" — [USGS TM 4-A3 §12.4.4](https://pubs.usgs.gov/publication/tm4A3)
- Systematic changes in sampling frequency require special handling to avoid inducing a trend in variance — [USGS TM 4-A3 §12.4.1](https://pubs.usgs.gov/publication/tm4A3)
- No nonparametric censored test adjusted for X exists — [USGS TM 4-A3 Table 12.8](https://pubs.usgs.gov/publication/tm4A3)
- Non-significant results are often misread as "no trend," which motivates continuous direction-confidence measures — [Snelder et al. 2022 via OLW](https://ourlandandwater.nz/outputs/continuous-measures-of-confidence-in-direction-of-environmental-trends-at-site-and-other-spatial-scales)
- GAMs are preferred over WRTDS partly for "more accessible estimates of model uncertainty" — [Beck & Murphy](https://www.chesapeakebay.net/documents/Numerical_and_Qualitative_Contrasts_of_Two_Statistical_Models_for_Water_Quality_Change_in_Tidal_Waters._Beck%2C_M._and_Murphy%2C_R._R..pdf)
- WRTDS needs a complete daily discharge record and is designed for more than about 100 samples. SFN is the only viable option for records shorter than about 20 years — [EGRET Overview](https://doi-usgs.github.io/EGRET/articles/Overview.html); [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)
- Telling deterministic trends apart from persistence or quasi-periodic oscillation "remains a challenge." Few water-quality records are both long (more than 30 years) and frequent — [USGS TM 4-A3](https://pubs.usgs.gov/publication/tm4A3)

### Inferences
Where a "harmonic + robust LOWESS" step would fit:
1. As a descriptive or diagnostic decomposition for short, irregular, flow-less records. That niche falls between SK, which gives no seasonal description, and WRTDS, which needs daily flow and more than 100 samples. Its outputs would be amplitude, peak day and residual seasonality, which TM 4-A3 ranks as "best" for presenting seasonality.
2. As a check on changing seasonality: amplitude or phase drift over time, per-season trends, and homogeneity.
3. As an optional alternative to SK, but only with documented Type I error and power against SK. It would also need censored-aware handling and serial-correlation-corrected variance.

Where it would conflict with guidance:
- Making it the default ahead of SK.
- Using substitution for censored values before fitting.
- Ignoring the degrees of freedom used by the fitted seasonal and LOESS components.
- Using non-circular LOWESS on day of year.

### Gaps
- I found no systematic practitioner survey (2019–2026) of tool needs. The needs above are inferred from methods literature and guidance texts, not from user surveys.
- LWP-Trends version history and any 2023–2026 updates (e.g. new covariate options) could not be checked.
