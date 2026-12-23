# Data Licenses & Provenance

`MacroEconometricModels.jl` is licensed under the **GNU General Public License v3.0 (`GPL-3.0-only`)** (see [LICENSE](LICENSE)). The 20 bundled example dataset files (`23` `load_example` keys) in `data/` are distributed as **mere aggregation** alongside the software under their respective US Federal Government public-domain statuses (`17 U.S.C. § 105`) or open data licenses (`CC-BY-4.0` / published academic replication archives), independently of the `GPL-3.0-only` software license.

---

## Summary Table

| Key | File | Observations × Vars | Source / Citation | License / Redistribution Basis |
| :--- | :--- | :--- | :--- | :--- |
| `:fred_md` | `data/fred_md.toml` | 804 × 114 (Monthly) | McCracken & Ng (2016), *JBES* 34(4), 574–589 (Jan 2026 vintage, public-domain subset) | **Public Domain** (US Federal Government works, 17 U.S.C. § 105: BEA, BLS, Census, DOL, Federal Reserve Board). Commercial/third-party series excluded (see below). |
| `:fred_qd` | `data/fred_qd.toml` | 268 × 226 (Quarterly) | McCracken & Ng (2020), St. Louis Fed WP 2020-005 (Jan 2026 vintage, public-domain subset) | **Public Domain** (US Federal Government works, 17 U.S.C. § 105: BEA, BLS, Census, DOL, Federal Reserve Board, US Treasury, FHFA). Commercial/third-party series excluded (see below). |
| `:frb_daily` | `data/frb_daily.toml` | 1,743 × 7 (Daily, 2019–2025) | Board of Governors of the Federal Reserve System, Statistical Releases H.10 & H.15 | **Public Domain** (US Federal Government works, 17 U.S.C. § 105: Federal Reserve Board spot FX rates `DEXUSEU`, `DEXJPUS`, `DEXUSUK`, `DEXSZUS` and Constant Maturity US Treasury yields `DGS3MO`, `DGS2`, `DGS10`). |
| `:us_nsa` (`:us_nsa_q`) | `data/us_nsa.toml` | 408 × 2 (Monthly) & 96 × 1 (Quarterly) | US Census Bureau (`RSXFSN`, `HOUSTNSA`) & US BEA NIPA Table 8.1.6 (`ND000334Q`) | **Public Domain** (US Federal Government works, 17 U.S.C. § 105: US Census Bureau Advance Monthly Retail Trade & New Residential Construction; US BEA Not-Seasonally-Adjusted Quarterly Real GDP). |
| `:bea_io` (`:bea_io_2017`, `:bea_io_2022`) | `data/bea_io.toml` | 15 sectors × 2 yr (2017 & 2022 IO tables) | US BEA Make-Use Input-Output Accounts; US BLS CES/CPS; US EPA GHG Inventory Flow-By-Sector | **Public Domain** (US Federal Government works, 17 U.S.C. § 105: US Bureau of Economic Analysis, Bureau of Labor Statistics, and Environmental Protection Agency). |
| `:wiod_mrio` | `data/wiod_mrio.toml` | 30 region-sectors (5 regions × 6 sectors, 2009 MRIO) | Timmer, Dietzenbacher, Los, Stehrer & de Vries (2015), *Rev. Int. Econ.* 23(3), 575–605; WIOD 2013 Release (GGDC) | **[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)** (attribution, DOI `10.34894/XDTAUZ`, and modification notice below). |
| `:wiot` | `data/wiot.toml` | 2 sectors (IO table) | Miller & Blair (2009), *Input-Output Analysis*, 2nd ed., Table 2.3 | Synthetic 2×2 textbook illustrative numerical example with illustrative employment and CO₂ extensions (`:bea_io` and `:wiod_mrio` serve as the primary empirical IO/MRIO benchmarks). |
| `:pwt` | `data/pwt.toml` | 2,812 × 42 (38 OECD × 74 yr) | Feenstra, Inklaar & Timmer (2015), *AER* 105(10), 3150–3182; Penn World Table v10.01 (Groningen Growth and Development Centre) | **[CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)** (attribution & modification notice below). |
| `:ddcg` | `data/ddcg.toml` | 9,384 × 2 (184 countries × 51 yr) | Acemoglu, Naidu, Restrepo & Robinson (2019), *JPE* 127(1), 47–100; Dube, Girardi, Jordà & Taylor (2025) | Published academic replication archive extract (factual country-year GDP per capita and binary democracy indicator, converted to TOML). |
| `:mpdta` | `data/mpdta.toml` | 2,500 × 3 (500 counties × 5 yr) | Callaway & Sant'Anna (2021), *J. Econometrics* 225(2), 200–230 | Distributed in R `did` (GPL-2.0-or-later); derived from US Census QWI and public county minimum-wage records, converted to TOML. |
| `:nls_wages` | `data/nls_wages.toml` | 1,920 × 10 (320 women × 6 waves) | US Bureau of Labor Statistics, National Longitudinal Survey of Young Women (1968–1988 Cohort); Hausman & Taylor (1981) | **Public Domain** (US Federal Government works, 17 U.S.C. § 105: US Department of Labor, Bureau of Labor Statistics NLS public-use wage panel extract). |
| `:head_start_rd` | `data/head_start_rd.toml` | 639 × 10 (Cross-section) | Ludwig & Miller (2007), *QJE* 122(1), 159–208; Cattaneo, Titiunik & Vazquez-Bare (2017) | **Public Domain** underlying US Federal records (17 U.S.C. § 105: 1960 US Census, NCHS Vital Statistics, NARA Office of Economic Opportunity outlays) from published academic replication archive. |
| `:us_counties` | `data/us_counties.toml` | 238 × 9 (Cross-section, 2022) | US Census Bureau CBP & Gazetteer (2022); US BEA CAINC1 (2022); US BLS LAUS (2022) | **Public Domain** (US Federal Government works, 17 U.S.C. § 105: US Census Bureau, Bureau of Economic Analysis, and Bureau of Labor Statistics). |
| `:nile` | `data/nile.toml` | 100 × 1 (1871–1970) | Cobb (1978), *Biometrika* 65(2), 243–251; Durbin & Koopman (2012), 2nd ed. | **Public Domain** historical hydrological measurements (1871–1970 annual flow of the Nile at Aswan). |
| `:mroz` | `data/mroz.toml` | 753 × 22 (Cross-section) | Mroz (1987), *Econometrica* 55(4), 765–799 | Publicly distributed textbook econometric extract from the 1976 Panel Study of Income Dynamics (PSID, University of Michigan ISR). |
| `:gnp_hamilton` | `data/gnp_hamilton.toml` | 135 × 1 (1951Q2–1984Q4) | Hamilton (1989), *Econometrica* 57(2), 357–384 | **Public Domain** US Bureau of Economic Analysis (BEA) real GNP growth series (17 U.S.C. § 105). |
| `:stackloss` | `data/stackloss.toml` | 21 × 4 (Cross-section) | Brownlee (1965), *Statistical Theory and Methodology in Science and Engineering*, 2nd ed., p. 454 | **Public Domain** published engineering measurement benchmark dataset. |
| `:grunfeld` | `data/grunfeld.toml` | 200 × 3 (10 firms × 20 yr) | Grunfeld (1958), Univ. of Chicago PhD thesis; Zellner (1962), *JASA* 57(298), 348–368 | Classical published corporate financial statistics (1935–1954), widely redistributed econometric benchmark. |
| `:denmark` | `data/denmark.toml` | 55 × 5 (1974Q1–1987Q3) | Johansen & Juselius (1990), *Oxford Bull. Econ. Statist.* 52(2), 169–210 | Historical Danish macroeconomic aggregates; distributed in R `urca` (GPL-2.0-or-later, Pfaff 2008). |
| `:mp_shocks` | `data/mp_shocks.toml` | 240 × 8 (1960Q1–2019Q4) | McKay & Wolf (2023), *Econometrica* 91(5), 1695–1725 (replication data appendix) | Published academic replication archive combining US federal macro series (BEA, FRB) and published academic shock estimates (Romer & Romer 2004 / Wieland & Yang 2020; Gertler & Karadi 2015; Aruoba & Drechsel 2024; Ben Zeev & Khan 2016). |

---

## Detailed Notices

### Penn World Table 10.01 (`:pwt` — `data/pwt.toml`) — CC-BY-4.0 Attribution

- **Dataset**: Penn World Table, version 10.01 (Groningen Growth and Development Centre, University of Groningen).
- **Attribution**: Feenstra, Robert C., Robert Inklaar, and Marcel P. Timmer (2015), *"The Next Generation of the Penn World Table"*, *American Economic Review*, 105(10), 3150–3182. DOI: [10.1257/aer.20130954](https://doi.org/10.1257/aer.20130954).
- **License**: Creative Commons Attribution 4.0 International (**CC-BY-4.0**), [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/).
- **Modifications Made**: Subset to 38 OECD member countries across 42 national-accounts variables (1950–2023) and converted from the upstream Stata/Excel release to TOML format for `MacroEconometricModels.jl`.

### World Input-Output Database (`:wiod_mrio` — `data/wiod_mrio.toml`) — CC-BY-4.0 Attribution

- **Dataset**: World Input-Output Database (WIOD), 2013 Release — World Input-Output Tables (`WIOT09`), Socio-Economic Accounts (July 2014), and Environmental Accounts ($\text{CO}_2$ emissions, May 2012), Groningen Growth and Development Centre (GGDC), University of Groningen. Archive DOI: [10.34894/XDTAUZ](https://doi.org/10.34894/XDTAUZ).
- **Attribution**: Timmer, Marcel P., Erik Dietzenbacher, Bart Los, Robert Stehrer, and Gaaitzen J. de Vries (2015), *"An Illustrated User Guide to the World Input-Output Database: the Case of Global Automotive Production"*, *Review of International Economics*, 23(3), 575–605. DOI: [10.1111/roie.12178](https://doi.org/10.1111/roie.12178).
- **License**: Creative Commons Attribution 4.0 International (**CC-BY-4.0**), [https://creativecommons.org/licenses/by/4.0/](https://creativecommons.org/licenses/by/4.0/).
- **Modifications Made**: Aggregated the 2009 41-region × 35-industry World Input-Output Table (`Million USD`), Socio-Economic Accounts (`LAB`/`CAP` value-added shares and `EMP` persons engaged), and Environmental Accounts ($\text{CO}_2$ emissions) into a flow-conserving 5-region (`USA`, `CHN`, `EUR` [EU-27], `JPN`, `ROW`) × 6-sector ISIC Rev. 3 global MRIO table (`30 × 30` intermediate flows `Z`, `30 × 15` destination-blocked final demand `Y` across Consumption, Government, and Investment, `2 × 30` `Labor`/`Capital` value added `va`, plus territorial `CO2` [`Mt CO2`] and `employment` [`thousand persons`] satellite extensions), applying GDP-weighted emerging-ROW SEA labor and employment intensities to the unenumerated `RoW` residual block, and serialized to UTF-8 TOML.

### US Federal Public-Domain Benchmark Datasets (`17 U.S.C. § 105`)

The following bundled datasets are derived exclusively from official US Federal Government statistical publications and public-use archives (`17 U.S.C. § 105`), containing zero commercial or third-party proprietary series:

1. **US BEA 15-Sector Input-Output Accounts (`:bea_io`, `:bea_io_2017`, `:bea_io_2022` — `data/bea_io.toml`)**:
   - **Economic Flows**: Constructed from the US Bureau of Economic Analysis (BEA) Sector-Level Make and Use Tables (*Before Redefinitions, Producers' Prices, Million USD*, [https://www.bea.gov/industry/input-output-accounts-data](https://www.bea.gov/industry/input-output-accounts-data)) for calendar years **2017** and **2022**, transformed to flow-conserving 15-sector Industry-by-Industry matrices via the standard industry-technology market-share matrix $D = M \hat{q}^{-1}$ (Miller & Blair 2009, Ch. 5, Model D), retaining the 3 official BEA value-added rows (`Compensation`, `Net Production Taxes`, `Gross Operating Surplus`) and 6 final-demand columns (`PCE`, `Fixed Investment`, `Change in Private Inventories` [naturally signed], `Exports`, `Imports`, `Government`).
   - **Satellite Accounts**: Paired with annual sectoral employment (`thousand persons`) from the US Bureau of Labor Statistics (BLS) Current Employment Statistics (CES) and Current Population Survey (CPS), and direct sectoral $\text{CO}_2$ emissions (`MMT CO2`) from the US Environmental Protection Agency (EPA) Greenhouse Gas Inventory Flow-By-Sector (`GHG_national_2017_m2_v2.0.3` and `GHG_national_2022_m2_v2.0.3`).
2. **Federal Reserve Board Daily FX & Treasury Yields (`:frb_daily` — `data/frb_daily.toml`)**:
   - Extracted from Board of Governors of the Federal Reserve System Statistical Releases **H.10** (*Foreign Exchange Rates*: `DEXUSEU`, `DEXJPUS`, `DEXUSUK`, `DEXSZUS`) and **H.15** (*Selected Interest Rates*: Constant Maturity US Treasury yields `DGS3MO`, `DGS2`, `DGS10`) across 1,743 jointly observed trading days (`2019-01-02` to `2025-12-31`).
3. **US Not-Seasonally-Adjusted Seasonal Series (`:us_nsa`, `:us_nsa_q` — `data/us_nsa.toml`)**:
   - Combines US Census Bureau Advance Monthly Retail Trade (`RSXFSN`, Million USD) and New Privately-Owned Housing Starts (`HOUSTNSA`, Thousand Units) over `1992M01`–`2025M12` (`408` hole-free months) with US BEA NIPA Table 8.1.6 Not-Seasonally-Adjusted Quarterly Real GDP (`ND000334Q`, Billions of Chained 2017 Dollars) over `2002Q1`–`2025Q4` (`96` hole-free quarters).
4. **US County Head Start Sharp & Fuzzy RD (`:head_start_rd` — `data/head_start_rd.toml`)**:
   - Combines 1960 US Census of Population county poverty rates (`povrate60`, centered around the `59.1984%` Office of Economic Opportunity 300-poorest-counties cutoff) and county demographics (`pop60`, `pct_urban60`, `pct_black60`), National Center for Health Statistics (NCHS) Vital Statistics county child mortality rates (`mort_hs`, `mort_injury`, `mort_pre`), and US National Archives and Records Administration (NARA) OEO Head Start county grant outlays (`hs_spend_68`, `hs_part_72`) for 639 complete-case counties (`povrate60 >= 49.1984%`), from the published replication archives of Ludwig & Miller (2007, *QJE*) and Cattaneo, Titiunik & Vazquez-Bare (2017, *JPAM*).
5. **US County Spatial, Business & Labor Cross-Section (`:us_counties` — `data/us_counties.toml`)**:
   - Merges 2022 US Census Bureau County Business Patterns (`establishments` and NAICS 31–33 `mfg_plants`), 2022 US Census Gazetteer internal-point coordinates (`lat`, `lon`, `land_area`), 2022 US BEA Regional Economic Accounts Table `CAINC1` (`population` and `log_pc_income`), and 2022 US BLS Local Area Unemployment Statistics (`unemp_rate`) across a systematic 238-county contiguous US sample spanning 48 states + DC (`state_fips`).
6. **BLS National Longitudinal Survey Wage Panel (`:nls_wages` — `data/nls_wages.toml`)**:
   - Balanced 320-individual × 6-wave (`1,920` observations across survey years `1980, 1982, 1983, 1985, 1987, 1988`) post-schooling extract from the US Bureau of Labor Statistics National Longitudinal Survey of Young Women (`1968–1988` public-use cohort), pairing time-varying `lwage`, `exper`, `tenure`, `union`, `hours`, `south`, `married`, and `age` with strictly time-invariant `educ` and `black`.

### FRED-MD (`:fred_md`) & FRED-QD (`:fred_qd`) — Public-Domain Subset & Loading Official CSVs

The official McCracken & Ng FRED-MD and FRED-QD databases distributed by the Federal Reserve Bank of St. Louis include several commercial third-party copyrighted indices alongside US federal government public-domain series. Under the St. Louis Fed FRED® Services Terms of Use, personal/research access does not grant blanket third-party redistribution rights for copyrighted constituent series.

To ensure clean redistribution for both `MacroEconometricModels.jl` and downstream standalone releases, the bundled `data/fred_md.toml` (114 series) and `data/fred_qd.toml` (226 series) contain **only US federal government public-domain series** (BEA, BLS, Census Bureau, DOL, Board of Governors of the Federal Reserve System, US Treasury, and FHFA; 17 U.S.C. § 105). The following commercial or third-party copyrighted series were removed from the bundled files:

- **Removed from `data/fred_md.toml` (12 series)**:
  - S&P Dow Jones Indices: `S&P 500`, `S&P div yield`, `S&P PE ratio`
  - Moody's Investors Service: `AAA`, `BAA`, `AAAFFM`, `BAAFFM`
  - University of Michigan: `UMCSENTx`
  - CBOE Global Markets: `VIXCLSx`
  - The Conference Board / Barnichon Help-Wanted Index: `HWI`, `HWIURATIO`
  - Dow Jones / spliced WTI crude oil: `OILPRICEx`
- **Removed from `data/fred_qd.toml` (19 series)**:
  - S&P Dow Jones Indices: `S&P 500`, `S&P div yield`, `S&P PE ratio`, `SPCS10RSA`, `SPCS20RSA`
  - Moody's Investors Service: `AAA`, `BAA`, `BAA10YM`, `AAAFFM`
  - Freddie Mac: `MORTGAGE30US`, `MORTG10YRx`
  - University of Michigan: `UMCSENTx`
  - CBOE Global Markets: `VIXCLSx`
  - The Conference Board / Barnichon Help-Wanted Index: `HWIx`, `HWIURATIOx`
  - Baker, Bloom & Davis Policy Uncertainty: `USEPUINDXM`
  - Nikkei Inc.: `NIKKEI225`
  - Nasdaq, Inc.: `NASDAQCOM`
  - Dow Jones / spliced WTI crude oil: `OILPRICEx`

#### Loading the Full Official McCracken & Ng Databases Directly

Users who need the complete official FRED-MD or FRED-QD vintage (including equity, credit-spread, sentiment, and housing indices) can download the CSV directly from the Federal Reserve Bank of St. Louis under the FRED® Terms of Use at [https://research.stlouisfed.org/econ/mccracken/fred-databases/](https://research.stlouisfed.org/econ/mccracken/fred-databases/) and load it into a `TimeSeriesData` container:

```julia
using MacroEconometricModels, DelimitedFiles, Downloads

url = "https://www.stlouisfed.org/-/media/project/frbstl/stlouisfed/research/fred-md/monthly/current.csv"
raw, header = readdlm(Downloads.download(url), ',', Any; header=true)
varnames = String.(strip.(vec(header[2:end])))
tcodes   = Int.(raw[1, 2:end])             # row 1 carries FRED-MD transformation codes
dates    = String.(raw[2:end, 1])
mat      = [x isa Real ? Float64(x) : NaN for x in raw[2:end, 2:end]]

fred_full = TimeSeriesData(mat; varnames=varnames, frequency=Monthly, tcode=tcodes)
set_dates!(fred_full, dates)
```
