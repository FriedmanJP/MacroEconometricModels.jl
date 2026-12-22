# [Panel Benchmark Datasets](@id panel_datasets)

Twelve longitudinal panel, microeconometric cross-section, and official input-output benchmarks ship directly inside **MacroEconometricModels.jl** via [`load_example`](@ref): five panels (`:pwt`, `:ddcg`, `:mpdta`, `:grunfeld`, `:nls_wages`), four cross-sections (`:head_start_rd`, `:us_counties`, `:mroz`, `:stackloss`), two primary official IO/MRIO tables (`:bea_io` for `2017`/`2022` and `:wiod_mrio` for global trade), plus the legacy pedagogical two-sector fixture `:wiot`. All symbols return typed containers pre-populated with metadata, accounting extensions, and verified AEA citations.

```@setup panel_data_ds
using MacroEconometricModels, Random
rng = Xoshiro(2026)

pwt = load_example(:pwt)
ddcg = load_example(:ddcg)
mpdta = load_example(:mpdta)
grunfeld = load_example(:grunfeld)
nls = load_example(:nls_wages)
head_start = load_example(:head_start_rd)
counties = load_example(:us_counties)
mroz = load_example(:mroz)
stackloss = load_example(:stackloss)
bea22 = load_example(:bea_io)
bea17 = load_example(:bea_io; year=2017)
wiod = load_example(:wiod_mrio)
```

## Syntax

```julia
# Panel datasets -> PanelData{Float64}
pwt      = load_example(:pwt)              # 2,812 x 42 (38 OECD countries x 74 years, 1950-2023)
ddcg     = load_example(:ddcg)             # 9,384 x 2  (184 countries x 51 years, 1960-2010)
mpdta    = load_example(:mpdta)            # 2,500 x 3  (500 US counties x 5 years, 2003-2007)
grunfeld = load_example(:grunfeld)         # 200   x 3  (10 US firms x 20 years, 1935-1954)
nls      = load_example(:nls_wages)        # 1,920 x 10 (320 women x 6 waves, 1980-1988)

# Cross-section datasets -> CrossSectionData{Float64}
head_start = load_example(:head_start_rd)  # 639 x 10   (1960 cutoff 59.1984% sharp/fuzzy RD)
counties   = load_example(:us_counties)    # 238 x 9    (48 states + DC, counts & centroids)
mroz       = load_example(:mroz)           # 753 x 22   (1975 PSID married women labor supply)
stackloss  = load_example(:stackloss)      # 21  x 4    (industrial ammonia-oxidation runs)

# Official Input-Output and Global MRIO datasets -> IOData{Float64}
bea22 = load_example(:bea_io)              # 15 sectors, 2022 default (+ CO2 & employment)
bea17 = load_example(:bea_io; year=2017)   # 15 sectors, 2017 (alias :bea_io_2017)
bea22 = load_example(:bea_io_2022)         # alias fixing year=2022
wiod  = load_example(:wiod_mrio)           # 5 regions x 6 sectors (30x30 Z, 2009)
wiot  = load_example(:wiot)                # legacy 2-sector textbook fixture (Miller & Blair)

# Summaries and citations
panel_summary(pwt);  describe_data(counties);  refs(wiod; format=get_display_backend())
```

## Quick Start

Inspect the **US BEA 15-Sector Input-Output Accounts** (`:bea_io`, 2022 default [bea_io2024](@cite)) and the **WIOD Global MRIO** (`:wiod_mrio` [timmer_etal2015](@cite)):

```@example panel_data_ds
report(bea22)
```

```@example panel_data_ds
report(wiod)
```

Check the longitudinal panel layout of the BLS **National Longitudinal Survey of Young Women** (`:nls_wages` [bls_nls_yw](@cite)):

```@example panel_data_ds
report(panel_summary(nls))
```

## Model Specification

Panel archives construct stacked multi-entity containers from entity-by-year TOML tables, cross-sections materialize `CrossSectionData` with preserved `NaN` entries, and input-output tables validate exact row and column accounting conservation before attaching satellite extensions:

```math
\mathcal{B}_{\text{panel}} = \bigl(X \in (\mathbb{R} \cup \{\text{NaN}\})^{(G \cdot T) \times k},\; g \in \{1,\dots,G\}^{GT},\; t \in \mathbb{Z}^{GT},\; \mathcal{R}\bigr)
```

where:
- ``G`` is the number of cross-sectional entities (countries, counties, firms, or survey respondents) and ``T`` is the number of wave periods in `time_id`
- ``X`` stacks entity blocks sequentially with `NaN` marking unrecorded cells (such as pre-1990 national accounts in `:pwt`, democracy/GDP gaps in `:ddcg`, or non-participant wages in `:mroz`)
- ``\mathcal{R}`` (`source_refs`) carries verified bibliography keys rendered via `refs(d)`

### Catalog Provenance

| Symbol | Container | Dimensions | Coverage | Source and License Basis (`DATA_LICENSES.md`) |
|---|---|---|---|---|
| `:pwt` | `PanelData` | `2,812 × 42` (`38 × 74`) | 1950–2023 | [feenstra_etal2015](@cite); PWT v10.01 OECD, **CC-BY-4.0** |
| `:ddcg` | `PanelData` | `9,384 × 2` (`184 × 51`) | 1960–2010 | [acemoglu_naidu_restrepo_robinson2019](@cite), [dube_girardi_jorda_taylor2023](@cite) |
| `:mpdta` | `PanelData` | `2,500 × 3` (`500 × 5`) | 2003–2007 | [callaway_santanna2021](@cite); US county teen employment |
| `:grunfeld` | `PanelData` | `200 × 3` (`10 × 20`) | 1935–1954 | [grunfeld1958](@cite), [zellner1962](@cite); firm investment panel |
| `:nls_wages` | `PanelData` | `1,920 × 10` (`320 × 6`) | 1980–1988 | [bls_nls_yw](@cite), [hausman_taylor1981](@cite); 17 U.S.C. § 105 |
| `:head_start_rd` | `CrossSectionData` | `639 × 10` | 1960–1983 | [ludwig_miller2007](@cite), [calonico_cattaneo_titiunik2014](@cite); 17 U.S.C. § 105 |
| `:us_counties` | `CrossSectionData` | `238 × 9` | 2022 | [census_cbp_bea_bls](@cite), [conley1999](@cite); 17 U.S.C. § 105 |
| `:mroz` | `CrossSectionData` | `753 × 22` | 1975 PSID | [mroz1987](@cite); female labor supply (`325` `NaN` wages) |
| `:stackloss` | `CrossSectionData` | `21 × 4` | Plant runs | [brownlee1965](@cite); industrial outlier regression benchmark |
| `:bea_io` | `IOData` | `15` sectors (`2017`, `2022`) | 2017, 2022 | [bea_io2024](@cite); BEA/BLS/EPA (`CO2`, `employment`), 17 U.S.C. § 105 |
| `:wiod_mrio` | `IOData` | `5 × 6 = 30` sectors | 2009 | [timmer_etal2015](@cite), [koopman_wang_wei2014](@cite); **CC-BY-4.0** |
| `:wiot` | `IOData` | `2` sectors + 2 extensions | Legacy | [miller_blair_2009](@cite) Table 2.3; pedagogical textbook fixture |

## Empirical Usage

### Official Input-Output and Global MRIO Accounts

`:bea_io` (default `year=2022`; also `:bea_io_2017` and `:bea_io_2022`) delivers official US BEA industry-by-industry tables with `3` value-added rows, `6` final-demand columns (including naturally signed `Change in Private Inventories` and competitive `Imports` suited to GRAS balancing), and BLS `employment` plus EPA `CO2` satellite accounts. `:wiod_mrio` aggregates the 2009 WIOD release into `5` regions (`USA`, `CHN`, `EUR`, `JPN`, `ROW`) by `6` sector groups (`30 × 30` `Z`, `30 × 15` destination-blocked `Y`, `Labor`/`Capital` `va`, and `CO2`/`employment` extensions). `:wiot` remains solely as a compact legacy two-sector textbook fixture:

```@example panel_data_ds
report(io_linkages(bea22))
```

```@example panel_data_ds
report(export_decomposition(wiod, "CHN"))
```

### Federal Microeconometric and Causal Panel Benchmarks

Three US federal public-domain micro datasets anchor panel IV, RD, count, and spatial inference: `:nls_wages` covers six non-consecutive survey waves (`1980, 1982, 1983, 1985, 1987, 1988`) with strictly time-invariant `educ` and `black` for Hausman–Taylor identification [hausman_taylor1981](@cite); `:head_start_rd` tracks `639` counties around the `59.1984%` 1960 Census poverty cutoff with both sharp eligibility (`assist`) and continuous 1968 NARA outlays (`hs_spend_68`) [ludwig_miller2007](@cite); and `:us_counties` merges Census CBP establishment counts, Gazetteer centroid `(lat, lon)`, BEA population and income, BLS unemployment, and `state_fips` clusters [census_cbp_bea_bls](@cite):

```@example panel_data_ds
report(describe_data(head_start[:, ["povrate60", "mort_hs", "mort_injury", "assist", "hs_spend_68"]]))
```

```@example panel_data_ds
report(describe_data(counties))
```

### Classic Longitudinal and Cross-Section Benchmarks

The Penn World Table (`:pwt`), democracy-and-growth panel (`:ddcg`), county minimum-wage panel (`:mpdta`), firm investment panel (`:grunfeld`), PSID labor-supply extract (`:mroz`), and plant runs (`:stackloss`) remain available for growth, staggered DiD, SUR/3SLS, Heckman selection, and robust estimation:

```@example panel_data_ds
report(panel_summary(pwt))
```

```@example panel_data_ds
report(describe_data(mroz[:, ["inlf", "hours", "educ", "exper", "wage", "lwage"]]))
```

### CC-BY-4.0 Attribution

Both `:pwt` [feenstra_etal2015](@cite) and `:wiod_mrio` [timmer_etal2015](@cite) are redistributed under **CC-BY-4.0**. Full license URLs, source DOIs (`10.1111/roie.12178`, dataset `10.34894/XDTAUZ` for WIOD), citation attributions, and documented aggregation modifications reside inside `data/pwt.toml`, `data/wiod_mrio.toml`, and `DATA_LICENSES.md`.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `year` | `Union{Integer,Nothing}` | `nothing` | Reference year selector for `:bea_io` (`2017` or `2022`; defaults to `2022`) |
| `frequency` | `Union{Symbol,Frequency,Nothing}` | `nothing` | Unused on panel, cross-section, and IO datasets (raises `ArgumentError` if set) |
| `format` | `Symbol` | `get_display_backend()` | Citation format in `refs(d; format=...)`: `:text`, `:latex`, `:html`, or `:bibtex` |

## Stored Results

| Dataset Symbol | Returned Type | Attached Structure |
|---|---|---|
| `:pwt` | `PanelData{Float64}` | `38` OECD ISO-3 `group_names`, `1950:2023`, `42` series, `balanced = true` |
| `:ddcg` | `PanelData{Float64}` | `184` countries, `1960:2010`, `["y", "dem"]`, `NaN` gaps preserved |
| `:mpdta` | `PanelData{Float64}` | `500` county codes, `2003:2007`, `cohort_id` pre-populated from `first_treat` |
| `:grunfeld` | `PanelData{Float64}` | `10` firms, `1935:1954`, `["invest", "value", "capital"]` |
| `:nls_wages` | `PanelData{Float64}` | `320` respondents × `6` waves (`1980, 1982, 1983, 1985, 1987, 1988`), `10` vars |
| `:head_start_rd` | `CrossSectionData{Float64}` | `639` counties, `10` vars (`povrate60`, `mort_hs`, `assist`, `hs_spend_68`, `hs_part_72`, …) |
| `:us_counties` | `CrossSectionData{Float64}` | `238` counties, `9` vars (`establishments`, `mfg_plants`, `population`, `lat`, `lon`, `state_fips`, …) |
| `:mroz` / `:stackloss` | `CrossSectionData{Float64}` | `753 × 22` (`428` finite `lwage`) / `21 × 4` plant runs |
| `:bea_io` / `:bea_io_2017` / `:bea_io_2022` | `IOData{Float64}` | `15 × 15` `Z`, `15 × 6` `Y`, `3 × 15` `va`, `extensions["CO2"]` and `["employment"]` |
| `:wiod_mrio` | `IOData{Float64}` | `30 × 30` `Z`, `30 × 15` `Y`, `2 × 30` `va`, `regions = ["USA","CHN","EUR","JPN","ROW"]`, 2 extensions |
| `:wiot` | `IOData{Float64}` | Legacy `2 × 2` pedagogical table with `employment` and `CO2` extensions |

## Methodology

### Archive Materialization

For panel TOML archives, `_load_panel_example` builds a contiguous ``(G \cdot T) \times k`` `Matrix{Float64}` ordered by entity and wave, populating `group_id`, `time_id`, `group_names`, `cohort_id` (when `first_treat` is present), `vardesc`, and `source_refs`. For IO archives (`:bea_io`, `:wiod_mrio`, `:wiot`), `_load_io_example` parses flow matrices `Z`, `Y`, and `va`, validates accounting identities via `IOData(Z, Y, va; ...)`, records license history in `IOMetadata`, and attaches each `IOExtension{Float64}` with direct intensity matrix ``S = F\,\operatorname{diag}(x)^{-1}``.

### Error Diagnostics

- `ArgumentError`: raised on unregistered dataset names, fixed-alias year overrides (such as `:bea_io_2017` with `year=2022`), unsupported years, or setting `frequency` on non-time-series benchmarks.
- `DataValidationError`: raised when a TOML archive cannot be located on disk or fails accounting conservation checks during `IOData` construction.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Leontief Demand-Driven Analysis](@ref leontief_demand), [Multi-Regional Input-Output Systems](@ref mrio_systems), [Global Value Chain Decomposition](@ref gvc_decomposition), [Official Input-Output Databases](@ref official_io_databases), [Regression Discontinuity Designs](@ref regression_discontinuity), [Count Data Regression](@ref count_regression), [Panel Instrumental Variables](@ref panel_iv), [Data Architecture API](@ref api_data).
