# [Panel Benchmark Datasets](@id panel_datasets)

Seven curated longitudinal panel, microeconometric cross-section, and input-output benchmark datasets ship directly inside **MacroEconometricModels.jl** via [`load_example`](@ref): the OECD **Penn World Table** (`:pwt`), the democracy-and-growth panel (`:ddcg`), the county minimum-wage DiD panel (`:mpdta`), the **Grunfeld** corporate investment panel (`:grunfeld`), the **Mroz** female labor-supply survey (`:mroz`), the **Stackloss** outlier benchmark (`:stackloss`), and the Miller–Blair environmentally extended input-output table (`:wiot`).

```@setup panel_data_ds
using MacroEconometricModels, Random
rng = Xoshiro(2026)

pwt = load_example(:pwt)
ddcg = load_example(:ddcg)
mpdta = load_example(:mpdta)
grunfeld = load_example(:grunfeld)
mroz = load_example(:mroz)
stackloss = load_example(:stackloss)
wiot = load_example(:wiot)
```

## Syntax

```julia
# Panel datasets -> PanelData{Float64}
pwt      = load_example(:pwt)         # 2,812 x 42  (38 OECD countries x 74 years, 1950-2023)
ddcg     = load_example(:ddcg)        # 9,384 x 2   (184 countries x 51 years)
mpdta    = load_example(:mpdta)       # 2,500 x 3   (500 US counties x 5 years, 2003-2007)
grunfeld = load_example(:grunfeld)    # 200   x 3   (10 US firms x 20 years, 1935-1954)

# Cross-section datasets -> CrossSectionData{Float64}
mroz      = load_example(:mroz)       # 753 x 22    (PSID married women labor supply)
stackloss = load_example(:stackloss)  # 21  x 4     (industrial ammonia-oxidation runs)

# Input-output dataset -> IOData{Float64}
wiot = load_example(:wiot)            # 2 sectors + employment and CO2 satellite accounts

# Summaries and citations
panel_summary(pwt);  describe_data(mroz)
refs(pwt; format=get_display_backend())
```

## Quick Start

Inspect the cross-country structure of the **Penn World Table** (`:pwt` [feenstra_etal2015](@cite)) and compute summary statistics for core macro growth variables:

```@example panel_data_ds
report(panel_summary(pwt))
```

```@example panel_data_ds
report(describe_data(pwt[:, ["rgdpna", "emp", "hc", "rkna", "rtfpna"]]))
```

Inspect the Miller–Blair environmentally extended input-output benchmark (`:wiot` [miller_blair_2009](@cite)):

```@example panel_data_ds
report(wiot)
```

## Model Specification

Panel benchmarks construct balanced multi-entity containers from country-by-year TOML archives, while cross-section and input-output fixtures build `CrossSectionData` and `IOData` containers with preserved missing indicators and satellite accounts:

```math
\mathcal{B}_{\text{panel}} = \bigl(X \in (\mathbb{R} \cup \{\text{NaN}\})^{(G \cdot T) \times k},\; g \in \{1,\dots,G\}^{GT},\; t \in \mathbb{Z}^{GT},\; \mathcal{R}\bigr)
```

where:
- ``G`` is the number of cross-sectional entities (countries, counties, or firms) and ``T`` is the number of annual calendar periods stored in `time_id`
- ``X`` stacks entity blocks sequentially with `NaN` marking unrecorded historical cells (such as pre-1990 national accounts for transition economies in `:pwt` or non-participant wages in `:mroz`)
- ``\mathcal{R}`` (`source_refs`) carries verified bibliography keys rendered via `refs(d)`

### Catalog Provenance

| Symbol | Container | Dimensions | Coverage | Source and License Basis (`DATA_LICENSES.md`) |
|---|---|---|---|---|
| `:pwt` | `PanelData` | `2,812 × 42` (`38 × 74`) | 1950–2023 | [feenstra_etal2015](@cite); Penn World Table v10.01 (38 OECD), **CC-BY-4.0** |
| `:ddcg` | `PanelData` | `9,384 × 2` (`184 × 51`) | 1960–2010 | [acemoglu_naidu_restrepo_robinson2019](@cite), [dube_girardi_jorda_taylor2023](@cite); democracy-GDP panel (`y`, `dem`) |
| `:mpdta` | `PanelData` | `2,500 × 3` (`500 × 5`) | 2003–2007 | [callaway_santanna2021](@cite); US county teen employment (`lemp`, `lpop`, `first_treat`) |
| `:grunfeld` | `PanelData` | `200 × 3` (`10 × 20`) | 1935–1954 | [grunfeld1958](@cite), [zellner1962](@cite); firm investment (`invest`, `value`, `capital`) |
| `:mroz` | `CrossSectionData` | `753 × 22` | 1975 PSID | [mroz1987](@cite); female labor supply (`lwage`/`wage` are `NaN` for `325` non-participants) |
| `:stackloss` | `CrossSectionData` | `21 × 4` | Plant runs | [brownlee1965](@cite); industrial outlier regression benchmark |
| `:wiot` | `IOData` | `2` sectors + 2 extensions | Benchmark | [miller_blair_2009](@cite) Table 2.3; two-sector IO table with `employment` and `CO2` |

## Empirical Usage

### Causal Panel Benchmarks

The `:ddcg` dataset (`184` countries over `51` years [acemoglu_naidu_restrepo_robinson2019](@cite)) powers dynamic event-study local projections and LP-DiD, while `:mpdta` (`500` US counties over `2003`–`2007` [callaway_santanna2021](@cite)) benchmarks staggered difference-in-differences estimators:

```@example panel_data_ds
report(panel_summary(ddcg))
```

```@example panel_data_ds
report(describe_data(mpdta))
```

### Cross-Sectional Micro Benchmarks

The `:mroz` dataset (`753` married women [mroz1987](@cite)) benchmarks binary choice (`inlf`), Tobit (`hours`), instrumental variables (`educ` instrumented by parental schooling `motheduc`/`fatheduc`), and Heckman selection (`lwage`), whereas `:stackloss` (`21` runs [brownlee1965](@cite)) benchmarks outlier-resistant M/MM estimation:

```@example panel_data_ds
report(describe_data(mroz[:, ["inlf", "hours", "educ", "exper", "wage", "lwage"]]))
```

```@example panel_data_ds
report(describe_data(stackloss))
```

### Penn World Table Attribution

The bundled `:pwt` extract derives from Penn World Table v10.01 [feenstra_etal2015](@cite) redistributed under **CC-BY-4.0**. Full license metadata, source URL, citation attribution, and modification records (subsetting to 38 OECD countries across 42 series over 1950–2023 and serializing to UTF-8 TOML) are stored directly inside `data/pwt.toml` and summarized in `DATA_LICENSES.md`.

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `format` | `Symbol` | `get_display_backend()` | Citation format in `refs(d; format=...)`: `:text`, `:latex`, `:html`, or `:bibtex` |

## Stored Results

| Dataset Symbol | Returned Type | Attached Structure |
|---|---|---|
| `:pwt` | `PanelData{Float64}` | `38` OECD ISO-3 `group_names`, `time_id` in `1950:2023`, `42` national-accounts variables, `balanced = true` |
| `:ddcg` | `PanelData{Float64}` | `184` country codes, `51` annual periods, variables `["y", "dem"]`, `balanced = true` |
| `:mpdta` | `PanelData{Float64}` | `500` county FIPS codes, years `2003:2007`, variables `["lemp", "lpop", "first_treat"]`, `balanced = true` |
| `:grunfeld` | `PanelData{Float64}` | `10` corporate names (including General Electric and Westinghouse), years `1935:1954`, `["invest", "value", "capital"]` |
| `:mroz` | `CrossSectionData{Float64}` | `753` observations across `22` labor-supply variables (`428` finite `lwage` rows) |
| `:stackloss` | `CrossSectionData{Float64}` | `21` observations across `["Air.Flow", "Water.Temp", "Acid.Conc.", "stack.loss"]` |
| `:wiot` | `IOData{Float64}` | `Z`, `Y`, `va`, `x` for `["Agriculture", "Manufacturing"]` plus `extensions["employment"]` and `extensions["CO2"]` |

## Methodology

### Archive Materialization

For panel TOML archives, `_load_panel_example` builds a contiguous ``(G \cdot T) \times k`` `Matrix{Float64}` ordered by entity and year, populating integer `group_id`, calendar-year `time_id`, `group_names`, `vardesc`, and `source_refs`. For `:wiot`, `_load_io_example` parses flow matrices `Z`, `Y`, and `va`, validates accounting identities via `IOData(Z, Y, va; ...)`, and attaches each declared satellite extension `IOExtension{Float64}` with direct intensity matrix ``S = F\,\operatorname{diag}(x)^{-1}``.

### Error Diagnostics

- `ArgumentError`: raised when `load_example` receives an unregistered dataset symbol.
- `DataValidationError`: raised when a TOML fixture cannot be located in `pkgdir(MacroEconometricModels)/data` or fails structural accounting validation during `IOData` construction.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Macroeconomic Benchmark Datasets](@ref macroeconomic_datasets), [Panel Data Containers](@ref panel_data), [Cross-Section Containers](@ref cross_section_data), [Static Linear Panel Models](@ref static_panel), [Staggered Difference-in-Differences](@ref difference_in_differences), [Leontief Demand-Driven Analysis](@ref leontief_demand), [Data Architecture API](@ref api_data).
