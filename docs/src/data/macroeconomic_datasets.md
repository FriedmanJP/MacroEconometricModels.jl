# [Macroeconomic Benchmark Datasets](@id macroeconomic_datasets)

Six curated macroeconomic time-series benchmark datasets ship directly inside **MacroEconometricModels.jl** and load offline via [`load_example`](@ref): the US federal public-domain monthly **FRED-MD** (`:fred_md`) and quarterly **FRED-QD** (`:fred_qd`) databases, the US monetary policy shock panel (`:mp_shocks`), Danish money demand (`:denmark`), US real GNP growth (`:gnp_hamilton`), and annual Nile River flow (`:nile`). Every dataset returns a [`TimeSeriesData`](@ref) container pre-populated with variable names, frequency, transformation codes, descriptions, and bibliographic keys.

```@setup macro_data
using MacroEconometricModels, Random
rng = Xoshiro(2026)

md = load_example(:fred_md)
qd = load_example(:fred_qd)
mp = load_example(:mp_shocks)
den = load_example(:denmark)
gnp = load_example(:gnp_hamilton)
nile = load_example(:nile)
```

## Syntax

```julia
# Load any bundled macroeconomic time-series benchmark
md   = load_example(:fred_md)        # 804 x 114 Monthly  (US federal public-domain subset)
qd   = load_example(:fred_qd)        # 268 x 226 Quarterly (US federal public-domain subset)
mp   = load_example(:mp_shocks)      # 240 x 8   Quarterly (US macro block + policy shocks)
den  = load_example(:denmark)        # 55  x 5   Quarterly (Danish money demand)
gnp  = load_example(:gnp_hamilton)   # 135 x 1   Quarterly (US real GNP growth)
nile = load_example(:nile)           # 100 x 1   Yearly    (Aswan Nile annual flow)

# Metadata, descriptive summaries, and runtime AEA citations
desc(md);  vardesc(md, "INDPRO");  describe_data(md[:, ["INDPRO", "CPIAUCSL", "FEDFUNDS"]])
refs(md; format=get_display_backend())
```

## Quick Start

Load the monthly **FRED-MD** database, slice four flagship indicators, and report their level summary statistics:

```@example macro_data
report(describe_data(dropna(md[:, ["INDPRO", "CPIAUCSL", "UNRATE", "FEDFUNDS"]])))
```

Load the Danish money-demand benchmark (`:denmark` [johansen_juselius1990](@cite)) and verify its five cointegrated quarterly series (`LRM`, `LRY`, `LPY`, `IBO`, `IDE`):

```@example macro_data
report(describe_data(den))
```

## Model Specification

Each bundled macroeconomic benchmark stores a structured multivariate time series in a strict UTF-8 TOML archive parsed at runtime into a typed container:

```math
\mathcal{B}_{\text{macro}} = \bigl(X \in (\mathbb{R} \cup \{\text{NaN}\})^{T \times k},\; \kappa \in \{1, \dots, 7\}^{k},\; \phi \in \mathcal{F},\; \mathcal{R}\bigr)
```

where:
- ``X`` is the ``T \times k`` `Float64` data matrix preserving published missing spans as `NaN` (never silently zero-filled)
- ``\kappa`` (`tcode`) stores per-series stationarity transformation codes (`1`–`7` on FRED-MD and FRED-QD; `1` on pre-transformed series such as `:gnp_hamilton`)
- ``\phi`` (`frequency`) records the calendar observation cadence (`Monthly`, `Quarterly`, or `Yearly`)
- ``\mathcal{R}`` (`source_refs`) attaches verified keys from `data/references.toml` emitted in AEA format via `refs(d)`

### Catalog Provenance

| Symbol | Dimensions | Frequency | Coverage | Primary Source |
|---|---|---|---|---|
| `:fred_md` | `804 × 114` | `Monthly` | 1959M01–2025M12 | [mccracken_ng2016](@cite); US federal public-domain subset |
| `:fred_qd` | `268 × 226` | `Quarterly` | 1959Q1–2025Q4 | [mccracken_ng2020](@cite); US federal public-domain subset |
| `:mp_shocks` | `240 × 8` | `Quarterly` | 1960Q1–2019Q4 | [mckay_wolf2023](@cite); US macro block + external shock series |
| `:denmark` | `55 × 5` | `Quarterly` | 1974Q1–1987Q3 | [johansen_juselius1990](@cite); Danish money demand (`LRM`, `LRY`, `LPY`, `IBO`, `IDE`) |
| `:gnp_hamilton` | `135 × 1` | `Quarterly` | 1951Q2–1984Q4 | [hamilton1989](@cite); BEA real GNP growth (`100 × Δlog`) |
| `:nile` | `100 × 1` | `Yearly` | 1871–1970 | [durbin_koopman2012](@cite); Aswan Nile flow (`10⁸ m³`) |

## Empirical Usage

### Federal Public-Domain FRED Subsets

Both `:fred_md` (`114` monthly series) and `:fred_qd` (`226` quarterly series) are restricted strictly to US federal public-domain series published by BEA, BLS, Census Bureau, DOL, the Federal Reserve Board, US Treasury, and FHFA (17 U.S.C. § 105). Commercial third-party indices (equity benchmarks, corporate bond spreads, volatility indices, consumer sentiment surveys, and private mortgage rates) are excluded to maintain clean redistribution compliance (`DATA_LICENSES.md`). Researchers requiring the full St. Louis Fed vintage can load official CSV releases directly into `TimeSeriesData(df)`.

Here we inspect the quarterly **FRED-QD** real output, consumption, investment, inflation, and policy-rate block after applying each series' codebook stationarity transform:

```@example macro_data
qd_core = apply_tcode(dropna(qd[:, ["GDPC1", "PCECC96", "GPDIC1", "GDPCTPI", "FEDFUNDS"]]))
report(describe_data(qd_core))
```

### Monetary Policy Shock Panel

The `:mp_shocks` benchmark ships the quarterly US macroeconomic block (`ygap`, `infl`, `ffr`, `lpcom`) alongside four published structural shock series (`rr` Romer–Romer narrative, `mp1` Gertler–Karadi high-frequency surprise, `ad` Aruoba–Drechsel narrative, and `bzk_ist` Ben Zeev–Khan investment-specific technology news [mckay_wolf2023](@cite)). Because zero is a valid policy shock, periods outside each shock's published span remain `NaN` so researchers slice the exact overlap explicitly:

```@example macro_data
mp_rr = dropna(mp[:, ["ygap", "infl", "ffr", "lpcom", "rr"]])
report(describe_data(mp_rr))
```

### Classical Univariate Benchmarks

Both `:gnp_hamilton` (Hamilton's business-cycle real GNP growth series [hamilton1989](@cite)) and `:nile` (the annual Nile River flow benchmark with a structural level shift around 1898 [durbin_koopman2012](@cite)) load as single-variable `TimeSeriesData` containers ready for regime-switching or state-space estimation:

```@example macro_data
report(describe_data(gnp))
```

```@example macro_data
report(describe_data(nile))
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `format` | `Symbol` | `get_display_backend()` | Rendering format for `refs(d; format=...)`: `:text`, `:latex`, `:html`, or `:bibtex` |

`load_example(name::Symbol)` takes a single positional `Symbol` selector (`:fred_md`, `:fred_qd`, `:mp_shocks`, `:denmark`, `:gnp_hamilton`, `:nile`, plus the panel, cross-section, and input-output symbols documented in [Panel Benchmark Datasets](@ref panel_datasets)) and accepts no keyword arguments.

## Stored Results

| Dataset Symbol | Returned Container | Metadata Populated |
|---|---|---|
| `:fred_md` | `TimeSeriesData{Float64}` (`804 × 114`) | `varnames`, `tcode` (FRED codes 1–7), `frequency = Monthly`, `desc`, `vardesc`, `source_refs = [:mccracken_ng2016]` |
| `:fred_qd` | `TimeSeriesData{Float64}` (`268 × 226`) | `varnames`, `tcode` (FRED codes 1–7), `frequency = Quarterly`, `desc`, `vardesc`, `source_refs = [:mccracken_ng2020]` |
| `:mp_shocks` | `TimeSeriesData{Float64}` (`240 × 8`) | `varnames`, `tcode = ones(Int, 8)`, `frequency = Quarterly`, `desc`, `vardesc`, `source_refs = [:mckay_wolf2023]` |
| `:denmark` | `TimeSeriesData{Float64}` (`55 × 5`) | `varnames`, `tcode = ones(Int, 5)`, `frequency = Quarterly`, `desc`, `vardesc`, `source_refs = [:johansen_juselius1990]` |
| `:gnp_hamilton` | `TimeSeriesData{Float64}` (`135 × 1`) | `varnames = ["gnp_growth"]`, `tcode = [1]`, `frequency = Quarterly`, `desc`, `vardesc`, `source_refs = [:hamilton1989]` |
| `:nile` | `TimeSeriesData{Float64}` (`100 × 1`) | `varnames = ["Nile"]`, `tcode = [1]`, `frequency = Yearly`, `desc`, `vardesc`, `source_refs = [:durbin_koopman2012]` |

## Methodology

### Relocatable Runtime Loading

`load_example` resolves the bundled `data/` directory dynamically at call time via `joinpath(pkgdir(MacroEconometricModels), "data", filename)` rather than freezing build-time paths during precompilation. This guarantees relocatability across precompiled system images and depot moves. Every TOML asset is verified to be strict valid UTF-8 and parsed with Julia's standard-library `TOML.parsefile` into a column-major `Matrix{Float64}`.

### Error Diagnostics

- `ArgumentError`: thrown by `load_example` when `name` is not one of the 13 registered dataset symbols (the message lists all valid symbols alphabetically).
- `DataValidationError`: thrown if `pkgdir(MacroEconometricModels)` returns `nothing` or if the expected TOML archive cannot be located on disk.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Panel Benchmark Datasets](@ref panel_datasets), [Time Series Containers](@ref time_series_data), [Stationarity Transformations](@ref stationarity_transforms), [Reduced-Form Vector Autoregression](@ref var), [Proxy SVAR](@ref svar_proxy), [Markov-Switching Autoregression](@ref markov_switching), [Data Architecture API](@ref api_data).
