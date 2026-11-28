# Public-Domain Real-World Benchmark Datasets (`validation/data/`)

All datasets in this directory are classic public-domain scientific records used strictly for Tier 2c real-world validation (`validation/bench_public_datasets.py`). As part of `validation/`, they are excluded from built wheels and source distributions (`pyproject.toml`).

1. **`nile_aswan_1871_1970.csv`** ($n = 100$, 1871–1970)
   - Annual flow volume ($10^8\ \text{m}^3$) of the River Nile at Aswan.
   - Classic change-point benchmark with a known abrupt regime drop in **1898–1899** (Cobb, 1978, *Biometrika* 65:243–251; Durbin & Koopman, 2001). Public domain.
2. **`mauna_loa_co2_monthly.csv`** ($n = 824$, March 1958 – October 2026)
   - Monthly mean atmospheric $\text{CO}_2$ (ppm) at Mauna Loa Observatory, Hawaii.
   - Source: NOAA Global Monitoring Laboratory (`https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv`; Lan, Tans, & Thoning, NOAA GML). US Government public domain.
3. **`sunspots_annual_1700_2008.csv`** ($n = 309$, 1700–2008)
   - Yearly mean sunspot activity numbers.
   - Classic geophysical spectral benchmark for the ~11-year Schwabe solar cycle (`f ≈ 0.091` cy/yr). Public domain (Wolf / SILSO / `statsmodels.datasets.sunspots`).
4. **`nasa_gistemp_global_annual.csv`** ($n = 146$, 1880–2025)
   - Annual Land-Ocean Global Mean Surface Temperature Anomaly (°C, relative to 1951–1980).
   - Source: NASA Goddard Institute for Space Studies (`https://data.giss.nasa.gov/gistemp/tabledata_v4/GLB.Ts+dSST.csv`, GISTEMP Team / Lenssen et al., 2019). US Government public domain.
5. **`us_macrodata_quarterly.csv`** ($n = 203$, 1959Q1–2009Q3)
   - US quarterly macroeconomic indicators (`realgdp`, `cpi`, `infl`, `unemp`).
   - Classic econometrics benchmark capturing the 1972 Great Inflation onset, 1981 Volcker disinflation turning point, and 1991 Great Moderation. Public domain (US BEA / BLS / `statsmodels.datasets.macrodata`).
6. **`elnino_sst_monthly.csv`** ($n = 732$, Jan 1950 – Dec 2010)
   - Monthly Pacific Niño 1+2 Sea Surface Temperature (°C).
   - Classic oceanography / climate oscillation benchmark combining annual seasonality with the 3–6 year irregular ENSO cycle. Public domain (NOAA CPC / `statsmodels.datasets.elnino`).
7. **`psmsl_san_francisco_msl_monthly.csv`** ($n = 2058$, 1854–2025; 9 missing months left blank)
   - Monthly Revised Local Reference (RLR) mean sea level (mm) at San Francisco (PSMSL station 10; NOAA 9414290). Longest continuous tide-gauge record in the Americas; used in `bench_stl_headtohead.py` for secular sea-level rise + seasonal cycle on a gappy record.
   - Source: Permanent Service for Mean Sea Level (PSMSL), `https://psmsl.org/data/obtaining/rlr.monthly.data/10.rlrdata` (Holgate et al., 2013, *J. Coastal Res.* 29:493–504). Free to use with attribution.
8. **`airpassengers_monthly.csv`** ($n = 144$, 1949–1960)
   - Monthly international airline passengers (thousands); the classic multiplicative-seasonality benchmark (Box & Jenkins, 1976, Series G).
   - Source: R `datasets::AirPassengers` via Rdatasets (`https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/AirPassengers.csv`). Public domain.
9. **`choptank_01491000_nitrate.csv`** ($n = 846$, June 1973 – September 2023; irregular grab samples)
   - Dissolved nitrate plus nitrite (mg/L as N, USGS parameter code 00631) in the Choptank River near Greensboro, Maryland (USGS station 01491000). This is the example record of the USGS WRTDS/EGRET method (Hirsch, Moyer & Archfield, 2010, *J. Am. Water Resour. Assoc.* 46:857–880).
   - Source: Water Quality Portal (National Water Quality Monitoring Council; USGS/EPA), `https://www.waterqualitydata.us/data/Result/search?siteid=USGS-01491000&pCode=00631&mimeType=csv&zip=no`, downloaded 2026-11-28 (925 result rows). US Government public domain.
   - Cleaning: field-replicate QC samples (79) removed; routine, composite and undetermined-type samples kept (846, no duplicate timestamps remained); missing sample times set to 12:00. One non-detect (1998-12-14, `<0.05`) is stored at its detection limit with `censored=True`. `event` is the WQP `HydrologicEvent` (about 39% storm samples, which are not random in time). Sampling ranges from 1 to 74 samples per year (sparse before 1985).
10. **`conowingo_01578310_nitrate.csv`** ($n = 1222$, November 1978 – September 2023; irregular grab samples)
   - Dissolved nitrate plus nitrite (mg/L as N, USGS parameter code 00631) in the Susquehanna River at Conowingo, Maryland (USGS station 01578310), a long-term WRTDS trend station.
   - Source: Water Quality Portal, `https://www.waterqualitydata.us/data/Result/search?siteid=USGS-01578310&pCode=00631&mimeType=csv&zip=no`, downloaded 2026-11-28 (1338 result rows). US Government public domain.
   - Cleaning as for the Choptank record: field-replicate QC samples (116) removed, missing times set to 12:00, no duplicate timestamps or non-detects remained. About 24% storm samples; 5 to 106 samples per year. Held out for the second pre-registered decomposition validation.
11. **`wq_panel/`** — 17 USGS long-term water-quality records from the Water Quality Portal (downloaded 2026-11-28; US Government public domain): dissolved nitrate + nitrite (00631) and total phosphorus (00665), mg/L, at 01491000 Choptank, 01578310 Susquehanna (Conowingo), 01594440 Patuxent, 01646580 Potomac (Chain Bridge), 01668000 Rappahannock, 02035000 James (Cartersville), 05465500 Iowa River (Wapello), 05586100 Illinois River (Valley City) and 07374000 Mississippi (Baton Rouge; nitrate only). Same cleaning as above (QC samples removed, same-time duplicates averaged, non-detects at their detection limit with `censored=True`); records kept if ≥ 300 samples over ≥ 15 years. Used by the third pre-registered decomposition validation.
