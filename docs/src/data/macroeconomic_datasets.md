# [Macroeconomic Benchmark Datasets](@id macroeconomic_datasets)

Eight curated macroeconomic time-series benchmark datasets ship directly inside **MacroEconometricModels.jl** and load offline via [`load_example`](@ref): the US federal public-domain monthly **FRED-MD** (`:fred_md`) and quarterly **FRED-QD** (`:fred_qd`) databases, the daily Federal Reserve Board FX and Treasury yield panel (`:frb_daily`), the US federal not-seasonally-adjusted monthly retail/housing (`:us_nsa`) and quarterly real GDP (`:us_nsa_q`) benchmarks, the US monetary policy shock panel (`:mp_shocks`), Danish money demand (`:denmark`), US real GNP growth (`:gnp_hamilton`), and annual Nile River flow (`:nile`). Every call returns a [`TimeSeriesData`](@ref) container pre-populated with variable names, frequency, calendar dates, transformation codes, descriptions, and bibliographic keys.

```@setup macro_data
using MacroEconometricModels, Random
rng = Xoshiro(2026)

md = load_example(:fred_md)
qd = load_example(:fred_qd)
frb = load_example(:frb_daily)
nsa_m = load_example(:us_nsa)
nsa_q = load_example(:us_nsa; frequency=:quarterly)
mp = load_example(:mp_shocks)
den = load_example(:denmark)
gnp = load_example(:gnp_hamilton)
nile = load_example(:nile)
```

## Syntax

```julia
# Load any bundled macroeconomic time-series benchmark
md    = load_example(:fred_md)                       # 804 x 114 Monthly   (1959M01-2025M12)
qd    = load_example(:fred_qd)                       # 268 x 226 Quarterly (1959Q1-2025Q4)
frb   = load_example(:frb_daily)                     # 1,743 x 7 Daily     (2019-2025)
nsa_m = load_example(:us_nsa)                        # 408 x 2   Monthly   (1992M01-2025M12)
nsa_q = load_example(:us_nsa; frequency=:quarterly)  # 96  x 1   Quarterly (2002Q1-2025Q4)
nsa_q = load_example(:us_nsa_q)                      # alias for :us_nsa with frequency=:quarterly
mp    = load_example(:mp_shocks)                     # 240 x 8   Quarterly (1960Q1-2019Q4)
den   = load_example(:denmark)                       # 55  x 5   Quarterly (1974Q1-1987Q3)
gnp   = load_example(:gnp_hamilton)                  # 135 x 1   Quarterly (1951Q2-1984Q4)
nile  = load_example(:nile)                          # 100 x 1   Yearly    (1871-1970)

# Metadata, descriptive summaries, and runtime AEA citations
desc(md);  vardesc(md, "INDPRO");  describe_data(md[:, ["INDPRO", "CPIAUCSL", "FEDFUNDS"]])
refs(md; format=get_display_backend())
```

## Quick Start

Load the monthly **FRED-MD** database, slice four flagship indicators, and report their level summary statistics:

```@example macro_data
report(describe_data(dropna(md[:, ["INDPRO", "CPIAUCSL", "UNRATE", "FEDFUNDS"]])))
```

Inspect the daily Federal Reserve Board H.10 foreign-exchange and H.15 Treasury yield benchmark (`:frb_daily` [frb_h10_h15](@cite)):

```@example macro_data
report(describe_data(frb))
```

## Model Specification

Each bundled macroeconomic benchmark stores a structured multivariate time series in a strict UTF-8 TOML archive parsed at runtime into a typed container:

```math
\mathcal{B}_{\text{macro}} = \bigl(X \in (\mathbb{R} \cup \{\text{NaN}\})^{T \times k},\; \kappa \in \{1, \dots, 7\}^{k},\; \phi \in \mathcal{F},\; \delta,\; \mathcal{R}\bigr)
```

where:
- ``X`` is the ``T \times k`` `Float64` data matrix preserving published missing spans as `NaN` (never silently zero-filled)
- ``\kappa`` (`tcode`) stores per-series stationarity transformation codes (`1`–`7` on FRED-MD, FRED-QD, FRB daily, and US NSA; `1` on pre-transformed benchmarks)
- ``\phi`` (`frequency`) records the calendar observation cadence (`Daily`, `Monthly`, `Quarterly`, or `Yearly`)
- ``\delta`` (`dates`) stores parsed `Dates.Date` calendar stamps enabling exact interval slicing and mixed-frequency alignment
- ``\mathcal{R}`` (`source_refs`) attaches verified bibliography keys emitted in AEA format via `refs(d)`

### Catalog Provenance

| Symbol | Dimensions | Frequency | Coverage | Primary Source |
|---|---|---|---|---|
| `:fred_md` | `804 × 114` | `Monthly` | 1959M01–2025M12 | [mccracken_ng2016](@cite); US federal public-domain subset |
| `:fred_qd` | `268 × 226` | `Quarterly` | 1959Q1–2025Q4 | [mccracken_ng2020](@cite); US federal public-domain subset |
| `:frb_daily` | `1,743 × 7` | `Daily` | 2019-01-02–2025-12-31 | [frb_h10_h15](@cite); FRB H.10 FX and H.15 Treasury yields |
| `:us_nsa` | `408 × 2` | `Monthly` | 1992M01–2025M12 | [census_bea_nsa](@cite); Census NSA retail sales and housing starts |
| `:us_nsa_q` | `96 × 1` | `Quarterly` | 2002Q1–2025Q4 | [census_bea_nsa](@cite); BEA NIPA Table 8.1.6 NSA real GDP |
| `:mp_shocks` | `240 × 8` | `Quarterly` | 1960Q1–2019Q4 | [mckay_wolf2023](@cite); US macro block and policy shock series |
| `:denmark` | `55 × 5` | `Quarterly` | 1974Q1–1987Q3 | [johansen_juselius1990](@cite); Danish money demand (`LRM`, `LRY`, `LPY`, `IBO`, `IDE`) |
| `:gnp_hamilton` | `135 × 1` | `Quarterly` | 1951Q2–1984Q4 | [hamilton1989](@cite); BEA real GNP growth (`100 × Δlog`) |
| `:nile` | `100 × 1` | `Yearly` | 1871–1970 | [durbin_koopman2012](@cite); Aswan Nile annual flow (`10⁸ m³`) |

## Empirical Usage

### Federal Public-Domain FRED Subsets

Both `:fred_md` (`114` monthly series) and `:fred_qd` (`226` quarterly series) are restricted strictly to US federal public-domain releases published by BEA, BLS, Census Bureau, DOL, the Federal Reserve Board, US Treasury, and FHFA (17 U.S.C. § 105). Commercial third-party indices are excluded to maintain clean redistribution compliance (`DATA_LICENSES.md`). Here we transform the core **FRED-QD** macro block with its codebook stationarity codes:

```@example macro_data
qd_core = apply_tcode(dropna(qd[:, ["GDPC1", "PCECC96", "GPDIC1", "GDPCTPI", "FEDFUNDS"]]))
report(describe_data(qd_core))
```

### Daily Financial Volatility Benchmark

The `:frb_daily` benchmark pairs four Federal Reserve Board H.10 spot exchange rates (`DEXUSEU`, `DEXJPUS`, `DEXUSUK`, `DEXSZUS`; `tcode = 5`) with three H.15 Constant Maturity US Treasury yields (`DGS3MO`, `DGS2`, `DGS10`; `tcode = 2`) over `1,743` jointly observed trading days without missing entries—tailored for GARCH, FIGARCH [baillie_bollerslev_mikkelsen1996](@cite), GARCH-MIDAS, and frequency-aggregation workflows:

```@example macro_data
fx_ret = compute_growth(frb[:, ["DEXUSEU", "DEXJPUS", "DEXUSUK", "DEXSZUS"]]; kind=:log, drop_na=true)
report(describe_data(fx_ret))
```

### Not-Seasonally-Adjusted Seasonal Benchmarks

The `:us_nsa` archive ships hole-free US Census Bureau monthly not-seasonally-adjusted retail trade sales (`RSXFSN`) and housing starts (`HOUSTNSA`) at `frequency=:monthly` (default), plus BEA NIPA Table 8.1.6 quarterly not-seasonally-adjusted real GDP (`ND000334Q`) via `frequency=:quarterly` or alias `:us_nsa_q` [census_bea_nsa](@cite), supporting X-13ARIMA-SEATS [findley1998](@cite), SARIMA, and HEGY seasonal unit-root analysis:

```@example macro_data
report(describe_data(nsa_m))
```

```@example macro_data
report(describe_data(nsa_q))
```

### Monetary Policy Shock Panel

The `:mp_shocks` benchmark ships the quarterly US macroeconomic block (`ygap`, `infl`, `ffr`, `lpcom`) alongside four published structural shock series (`rr` Romer–Romer narrative, `mp1` Gertler–Karadi high-frequency surprise, `ad` Aruoba–Drechsel narrative, and `bzk_ist` Ben Zeev–Khan investment-specific technology news [mckay_wolf2023](@cite)). Because zero is a valid policy shock, periods outside each shock's published span remain `NaN`:

```@example macro_data
mp_rr = dropna(mp[:, ["ygap", "infl", "ffr", "lpcom", "rr"]])
report(describe_data(mp_rr))
```

### Classical Cointegration and Univariate Benchmarks

The Danish money-demand panel (`:denmark` [johansen_juselius1990](@cite)), Hamilton's real GNP growth series (`:gnp_hamilton` [hamilton1989](@cite)), and the annual Nile River flow series (`:nile` [durbin_koopman2012](@cite)) provide compact benchmarks for cointegrated VECM, Markov-switching AR, and state-space estimation:

```@example macro_data
report(describe_data(den))
```

```@example macro_data
report(describe_data(gnp))
```

```@example macro_data
report(describe_data(nile))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `year` | `Union{Integer,Nothing}` | `nothing` | Reference year selector for multi-year Input-Output datasets (`:bea_io` accepts `2017` or `2022`) |
| `frequency` | `Union{Symbol,Frequency,Nothing}` | `nothing` | Sampling frequency selector for multi-frequency datasets (`:us_nsa` accepts `:monthly` or `:quarterly`) |
| `format` | `Symbol` | `get_display_backend()` | Citation rendering format for `refs(d; format=...)`: `:text`, `:latex`, `:html`, or `:bibtex` |

Passing `year` to a time-series dataset or passing a mismatched `frequency` to a fixed-frequency dataset (such as `:frb_daily` or `:us_nsa_q`) throws `ArgumentError`.

## Stored Results

| Dataset Symbol | Returned Container | Metadata Populated |
|---|---|---|
| `:fred_md` | `TimeSeriesData{Float64}` (`804 × 114`) | `varnames`, `tcode` (1–7), `Monthly`, `dates`, `desc`, `vardesc`, `source_refs` |
| `:fred_qd` | `TimeSeriesData{Float64}` (`268 × 226`) | `varnames`, `tcode` (1–7), `Quarterly`, `dates`, `desc`, `vardesc`, `source_refs` |
| `:frb_daily` | `TimeSeriesData{Float64}` (`1,743 × 7`) | `varnames`, `tcode = [5,5,5,5,2,2,2]`, `Daily`, ISO `dates`, `desc`, `vardesc`, `source_refs` |
| `:us_nsa` | `TimeSeriesData{Float64}` (`408 × 2`) | `varnames = ["RSXFSN", "HOUSTNSA"]`, `tcode = [5, 4]`, `Monthly`, `dates`, `source_refs` |
| `:us_nsa_q` | `TimeSeriesData{Float64}` (`96 × 1`) | `varnames = ["ND000334Q"]`, `tcode = [5]`, `Quarterly`, `dates`, `source_refs` |
| `:mp_shocks` | `TimeSeriesData{Float64}` (`240 × 8`) | `varnames`, `tcode = ones(Int, 8)`, `Quarterly`, `dates`, `desc`, `vardesc`, `source_refs` |
| `:denmark` | `TimeSeriesData{Float64}` (`55 × 5`) | `varnames`, `tcode = ones(Int, 5)`, `Quarterly`, `dates`, `desc`, `vardesc`, `source_refs` |
| `:gnp_hamilton` | `TimeSeriesData{Float64}` (`135 × 1`) | `varnames = ["gnp_growth"]`, `tcode = [1]`, `Quarterly`, `dates`, `source_refs` |
| `:nile` | `TimeSeriesData{Float64}` (`100 × 1`) | `varnames = ["Nile"]`, `tcode = [1]`, `Yearly`, `dates`, `source_refs` |

## Methodology

### Relocatable Runtime Loading

`load_example` resolves the bundled `data/` directory dynamically at runtime via `pkgdir(MacroEconometricModels)` (honoring the `MEMS_DATA_DIR` environment override for relocated standalone builds) rather than freezing build-time paths during precompilation. Every TOML archive is validated as strict UTF-8 and parsed with Julia's standard-library `TOML.parsefile` into a column-major `Matrix{Float64}` with `Dates.Date` calendar labels.

### Error Diagnostics

- `ArgumentError`: thrown when `name` is unregistered, when `year` is supplied to non-IO datasets, or when `frequency` conflicts with a dataset's native cadence.
- `DataValidationError`: thrown if `pkgdir(MacroEconometricModels)` returns `nothing`, `MEMS_DATA_DIR` points to a missing directory, or the expected TOML archive cannot be located on disk.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Panel Benchmark Datasets](@ref panel_datasets), [Time Series Containers](@ref time_series_data), [Stationarity Transformations](@ref stationarity_transforms), [Standard GARCH Models](@ref arch_garch), [Long-Memory Volatility Models](@ref long_memory_garch), [Seasonal Adjustment](@ref seasonal_adjustment), [Seasonal ARIMA Models](@ref sarima), [Data Architecture API](@ref api_data).
