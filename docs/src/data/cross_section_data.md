# [Cross-Section Containers](@id cross_section_data)

[`CrossSectionData`](@ref) stores cross-sectional microeconometric and survey observations paired with observation identifiers (`obs_id`), variable names, per-variable descriptions, and citation metadata. It implements the same 2D indexing, validation, and `Tables.jl` contracts as [`TimeSeriesData`](@ref) and dispatches directly into OLS, IV/2SLS, quantile, robust, penalized, binary/ordered/multinomial choice, count, Tobit, Heckman selection, and RDD estimators using column selectors.

```@setup cs_cont
using MacroEconometricModels, DataFrames, Random
rng = Xoshiro(2026)

mroz = load_example(:mroz)
stack = load_example(:stackloss)
```

## Syntax

```julia
# Matrix and DataFrame constructors
cs = CrossSectionData(data::AbstractMatrix{T}; varnames=nothing, obs_id=nothing,
                      desc="", vardesc=nothing, source_refs=Symbol[])
cs = CrossSectionData(df::DataFrame; varnames=nothing, obs_id=nothing,
                      desc="", vardesc=nothing, source_refs=Symbol[])

# 2D indexing, metadata updates, and row filtering
sub = cs[rows, cols]                  # (collection, collection) -> CrossSectionData{T}
col = cs[rows, col_sel]               # (collection, single)     -> Vector{T}
row = cs[row_sel, cols]               # (single, collection)     -> Vector{T}
val = cs[row_sel, col_sel]            # (single, single)         -> T

set_obs_id!(cs, ids);                 rename_vars!(cs, old => new)
cs2 = with_desc(cs, text);            set_vardesc!(cs, var, text)
cs_clean = dropna(cs; vars=nothing);  cs_sub = keeprows(cs, mask_or_indices)
validate_for_model(cs, :ols)

# Direct column-selector regression dispatch
fit_ols = estimate_reg(cs, depvar, indepvars; intercept=true, cov_type=:hc3)
fit_iv  = estimate_iv(cs, depvar, exog, endog, instruments; intercept=true)
fit_bin = estimate_logit(cs, depvar, indepvars; intercept=true)
fit_hck = estimate_heckman(cs, outcome_var, outcome_vars, sel_var, sel_vars; intercept=true)
```

## Quick Start

Load the bundled **Mroz** (1987) female labor-supply survey (`753` married women, `22` variables [mroz1987](@cite)), inspect missingness across `lwage` and `wage` (which are `NaN` for the `325` non-participants), and report summary statistics for working women:

```@example cs_cont
workers = keeprows(mroz, mroz[:, :inlf] .== 1.0)
report(describe_data(workers[:, [:lwage, :educ, :exper, :age, :hours]]))
```

Fit a heteroskedasticity-robust log-wage regression directly on `workers` using `Symbol` column selectors:

```@example cs_cont
wage_ols = estimate_reg(workers, :lwage, [:educ, :exper, :expersq]; cov_type=:hc3)
report(wage_ols)
```

## Model Specification

A cross-sectional container pairs an observation-major design matrix with unique integer observation identifiers and variable metadata [wooldridge2010](@cite):

```math
\mathcal{D}_{\text{cs}} = \bigl(X \in \mathbb{R}^{N \times k},\; \omega \in \mathbb{Z}^{N}\bigr)
```

where:
- ``X`` (`data`) is the ``N \times k`` numeric matrix stored in element type `T <: AbstractFloat`
- ``\omega`` (`obs_id`) is the length-``N`` integer observation identifier vector (defaulting to `1:N`)

When dispatching a `CrossSectionData` container to a regression estimator, the container extracts response vector ``y`` and design matrix ``\tilde{X}`` by resolving `Int`, `Symbol`, or `String` column selectors, prepending a unit column labeled `"(Intercept)"` whenever `intercept=true` (the default for linear, IV, quantile, robust, binary, multinomial, count, Tobit, truncated, and Heckman models; `intercept=false` by default for ordered choice models that identify cutpoints and penalized regressions that center internally).

## Empirical Usage

### Labor-Supply Participation Screening

In empirical labor-supply surveys such as [mroz1987](@citet), wages are observed only for market participants (`inlf == 1`), so `diagnose` flags `NaN` entries in `wage` and `lwage` across the full sample while confirming all participation covariates are complete:

```@example cs_cont
report(diagnose(mroz[:, [:inlf, :lwage, :educ, :exper, :age, :kidslt6, :nwifeinc]]))
```

Because `inlf` and its covariates contain zero missing observations, binary labor-force participation dispatches directly on `mroz` without dropping non-participants:

```@example cs_cont
lfp_logit = estimate_logit(mroz, :inlf, [:educ, :exper, :expersq, :age, :kidslt6, :nwifeinc])
report(lfp_logit)
```

### Outlier-Robust Regression Dispatch

Use `dropna(cs; vars=...)` to restrict listwise filtering to a specific regression block without discarding rows that have `NaN` in unrelated columns, or construct custom `CrossSectionData` containers from any `DataFrame`. On the bundled industrial **Stackloss** benchmark (`21` plant runs [brownlee1965](@cite)), `CrossSectionData` dispatches directly into outlier-resistant regression:

```@example cs_cont
rob_fit = estimate_robust(stack, Symbol("stack.loss"),
                          [Symbol("Air.Flow"), Symbol("Water.Temp"), Symbol("Acid.Conc.")])
report(rob_fit)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `varnames` | `Union{Vector{String},Nothing}` | `nothing` | Override variable names (`["x1", ...]` for matrices; numeric column names for `DataFrame`) |
| `obs_id` | `Union{Vector{Int},Nothing}` | `nothing` | Integer observation identifiers (defaults to `1:N_obs`) |
| `desc` | `AbstractString` | `""` | Dataset-level description metadata |
| `vardesc` | `Union{Dict{String,String},Nothing}` | `nothing` | Per-variable description dictionary keyed by variable name |
| `source_refs` | `Vector{Symbol}` | `Symbol[]` | Citation keys from `data/references.toml` queried via `refs(cs)` |
| `vars` | `Union{AbstractVector,Nothing}` | `nothing` | Column subset (`Int`, `Symbol`, or `String`) checked by `dropna` |
| `intercept` | `Bool` | `true` | Prepend `"(Intercept)"` column in regression wrappers (`false` by default for ordered and penalized models) |

## Stored Results

| Type | Fields | Accessors and Protocols |
|---|---|---|
| `CrossSectionData{T}` | `data::Matrix{T}`, `varnames::Vector{String}`, `obs_id::Vector{Int}`, `N_obs::Int`, `n_vars::Int`, `desc::String`, `vardesc::Dict{String,String}`, `source_refs::Vector{Symbol}` | `nobs`, `nvars`, `varnames`, `obs_id`, `desc`, `vardesc`, `to_matrix`, `Matrix`, `size`, `length`, `Tables.columns`, `report`, `refs` |

## Methodology

### Wrapper Column Assembly

For any container regression call `estimate_*(cs, depvar, indepvars; intercept=...)`, column selectors resolve through `_resolve_col_index`, assembling the design matrix cleanly while preserving exact floating-point precision ``T``:

```math
y = X_{\cdot, j_y} \in \mathbb{R}^{N},
\qquad
\tilde{X} = \begin{cases} [\mathbf{1}_N,\; X_{\cdot, J}] & \text{if } \texttt{intercept = true}, \\ X_{\cdot, J} & \text{if } \texttt{intercept = false} \end{cases}
```

where:
- ``j_y`` is the resolved integer column index of `depvar`
- ``J`` is the ordered vector of resolved column indices for `indepvars`
- ``\mathbf{1}_N`` is a length-``N`` vector of ones of element type `T`, labeled `"(Intercept)"` in the returned model's `varnames`

For `estimate_iv(cs, depvar, exog, endog, instruments; intercept=true)`, the wrapper concatenates `[exog; endog]` into the regressor matrix and `[exog; instruments]` into the instrument matrix, automatically setting `endogenous` indices to the trailing `endog` positions.

### Error Diagnostics

- `DataValidationError`: raised when constructed with `N_obs < 1` or `n_vars < 1`; when `CrossSectionData(df)` contains zero numeric columns; when `dropna` or `fix` leaves zero observations; or when `validate_for_model(cs, :ols)` encounters fewer than 2 variables (or when a panel model is passed a `CrossSectionData`).
- `ArgumentError`: raised on mismatched `varnames` or `obs_id` lengths, empty `indepvars` selectors, or unknown column names.
- `BoundsError`: raised by `keeprows` or `getindex` when row indices fall outside `1:N_obs`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Time Series Containers](@ref time_series_data), [Panel Data Containers](@ref panel_data), [Tabular Interoperability](@ref tables_interoperability), [Panel Benchmark Datasets](@ref panel_datasets), [Least Squares Regression](@ref ols_wls), [Sample Selection Models](@ref sample_selection), [Data Architecture API](@ref api_data).
