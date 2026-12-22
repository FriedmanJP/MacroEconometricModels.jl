# [Cross-Section Containers](@id cross_section_data)

[`CrossSectionData`](@ref) stores cross-sectional microeconometric and survey observations paired with integer identifiers (`obs_id`), optional string observation labels (`obs_labels`), optional finite non-negative survey weights (`weights`), variable descriptions, and citation metadata. It provides direct column-selector dispatch into regression estimators alongside immutable preprocessing operators—[`encode_dummies`](@ref), [`add_interactions`](@ref), [`add_polynomials`](@ref), and survey-weighted [`bin_quantiles`](@ref).

```@setup cs_cont
using MacroEconometricModels, DataFrames, Random
rng = Xoshiro(2026)

mroz = load_example(:mroz)
counties = load_example(:us_counties)
stack = load_example(:stackloss)
```

## Syntax

```julia
# Matrix and DataFrame constructors (with observation labels and survey weights)
cs = CrossSectionData(data::AbstractMatrix{T}; varnames=nothing, obs_id=nothing,
                      obs_labels=nothing, weights=nothing,
                      desc="", vardesc=nothing, source_refs=Symbol[])
cs = CrossSectionData(df::DataFrame; varnames=nothing, obs_id=nothing,
                      obs_labels=nothing, weights=nothing,
                      id_col=nothing, weight_col=nothing,
                      desc="", vardesc=nothing, source_refs=Symbol[])

# Label, weight, and column ergonomics (immutable)
lbls = obs_labels(cs)
cs2  = with_obs_labels(cs, labels);       cs3 = with_weights(cs2, w)
cs4  = drop_missing(cs; vars=nothing);    cs5 = keeprows(cs, mask_or_indices)
validate_for_model(cs, :ols)

# Design-matrix preprocessing operators
cs_dum = encode_dummies(cs, cols; drop_first=true, ref=nothing, prefix=true, keep_original=false)
cs_int = add_interactions(cs, [:educ => :exper]; center=false, weighted=true)
cs_pol = add_polynomials(cs, [:exper]; degree=2, orthogonal=false)
cs_bin = bin_quantiles(cs, :log_pc_income, 5; weights=nothing, labels=:index, name=nothing)

# Direct column-selector regression dispatch
fit_ols = estimate_reg(cs, depvar, indepvars; intercept=true, cov_type=:hc3)
fit_bin = estimate_logit(cs, depvar, indepvars; intercept=true)
fit_rob = estimate_robust(cs, depvar, indepvars)
```

## Quick Start

Load the bundled **Mroz** (1987) female labor-supply survey [mroz1987](@cite), retain working participants, and report summary statistics:

```@example cs_cont
workers = keeprows(mroz, mroz[:, :inlf] .== 1.0)
report(describe_data(workers[:, [:lwage, :educ, :exper, :age, :hours]]))
```

Fit a heteroskedasticity-robust log-wage regression directly on `workers`:

```@example cs_cont
wage_ols = estimate_reg(workers, :lwage, [:educ, :exper, :expersq]; cov_type=:hc3)
report(wage_ols)
```

## Model Specification

A cross-sectional container pairs an observation-major design matrix with unique integer identifiers, optional unit labels, and optional non-negative sampling weights [wooldridge2010](@cite):

```math
\mathcal{D}_{\text{cs}} = \bigl(X \in \mathbb{R}^{N \times k},\; \omega \in \mathbb{Z}^{N},\; \ell \in \Sigma^{N},\; w \in \mathbb{R}_{\ge 0}^{N}\bigr)
```

where:
- ``X`` (`data`) is the ``N \times k`` numeric matrix stored in element type `T <: AbstractFloat`
- ``\omega`` (`obs_id`) is the length-``N`` integer identifier vector (default `1:N`)
- ``\ell`` (`obs_labels`) stores optional string identifiers such as county names, FIPS tags, or ISO codes (empty when unset)
- ``w`` (`weights`) stores optional finite non-negative sampling or survey weights with strictly positive total sum ``\sum_{i=1}^{N} w_i > 0``

For orthogonal polynomial expansion (`orthogonal=true`), [`add_polynomials`](@ref) standardizes finite entries ``z_i = (x_i - \bar{x}) / s_x`` and applies double-pass Modified Gram–Schmidt to produce degree-``2, \dots, d`` columns that are unit-norm, mutually orthogonal, and orthogonal to both ``\mathbf{1}`` and ``x``.

## Empirical Usage

### Observation Labels and Survey Weights

On the US county cross-section (`:us_counties` [census_cbp_bea_bls](@cite)), `CrossSectionData(df; id_col=..., weight_col=...)` extracts string labels into `obs_labels` and county population into `weights` while excluding both columns from the numeric feature matrix. The immutable setters `with_obs_labels` and `with_weights` update existing containers without mutation:

```@example cs_cont
df_c = DataFrame(counties)
df_c.county_tag = ["ST" * lpad(string(Int(s)), 2, '0') * "_R" * string(i)
                   for (i, s) in enumerate(df_c.state_fips)]
cs_w = CrossSectionData(df_c; id_col=:county_tag, weight_col=:population,
                        desc="Population-weighted US counties (2022)")
report(describe_data(cs_w[:, [:establishments, :mfg_plants, :log_pc_income, :unemp_rate]]))
```

### Weighted Quantile Binning

`bin_quantiles` automatically picks up `cs_w.weights` when `weights=nothing`, computing tie-safe empirical-CDF quantile bins (`labels=:index` writes `1..n_bins`; `labels=:midpoint` writes weighted bin means):

```@example cs_cont
cs_binned = bin_quantiles(cs_w, :log_pc_income, 5; labels=:index, name="inc_q5")
cs_mid = bin_quantiles(cs_w, :log_pc_income, 5; labels=:midpoint, name="inc_q5_mid")
report(describe_data(cs_mid[:, [:log_pc_income, :inc_q5_mid]]))
```

### Dummy Encoding, Interactions, and Orthogonal Polynomials

Preprocessing operators compose cleanly without mutating the source survey. On `:mroz`, `encode_dummies` expands discrete young-children counts (`kidslt6`) with the lowest sorted level omitted (`drop_first=true`), `add_interactions` constructs a mean-centered schooling–experience term (`center=true`), and `add_polynomials` builds orthonormal cubic experience terms (`degree=3, orthogonal=true`):

```@example cs_cont
mroz_fe = encode_dummies(mroz, :kidslt6; drop_first=true, prefix=true)
mroz_fe = add_interactions(mroz_fe, [:educ => :exper]; center=true)
mroz_fe = add_polynomials(mroz_fe, [:exper]; degree=3, orthogonal=true)
report(describe_data(mroz_fe[:, ["kidslt6_1", "kidslt6_2", "educ:exper", "exper^2", "exper^3"]]))
```

### Participation Logit and Outlier-Robust Regression

Because `inlf` and its covariates contain zero missing values, binary labor-force participation dispatches directly on `mroz`, while the industrial **Stackloss** benchmark (`21` runs [brownlee1965](@cite)) dispatches directly into outlier-resistant regression:

```@example cs_cont
lfp_logit = estimate_logit(mroz, :inlf, [:educ, :exper, :expersq, :age, :kidslt6, :nwifeinc])
report(lfp_logit)
```

```@example cs_cont
rob_fit = estimate_robust(stack, Symbol("stack.loss"),
                          [Symbol("Air.Flow"), Symbol("Water.Temp"), Symbol("Acid.Conc.")])
report(rob_fit)
```

## Options

| Keyword | Type | Default | Description |
|---|---|---|---|
| `obs_id` | `Union{Vector{Int},Nothing}` | `nothing` | Integer observation identifiers (defaults to `1:N_obs`) |
| `obs_labels` | `Union{AbstractVector{<:AbstractString},Nothing}` | `nothing` | String unit labels (`""`-free vector of length `0` or `N_obs`) |
| `weights` | `Union{AbstractVector{<:Real},Nothing}` | `nothing` | Finite non-negative survey weights (defaults to `d.weights` in weighted operators) |
| `id_col` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | `DataFrame` column extracted into `obs_labels` and excluded from `data` |
| `weight_col` | `Union{Symbol,AbstractString,Nothing}` | `nothing` | `DataFrame` column extracted into `weights` and excluded from `data` |
| `drop_first` | `Bool` | `true` | Omit first sorted level in `encode_dummies` to avoid intercept collinearity |
| `ref` | `Any` | `nothing` | Explicit omitted reference level (scalar or `Dict`) in `encode_dummies` |
| `prefix` | `Bool` | `true` | Prefix dummy column names as `"<col>_<level>"` in `encode_dummies` |
| `keep_original` | `Bool` | `false` | Retain original encoded numeric columns in `encode_dummies` |
| `center` | `Bool` | `false` | Mean-center factors before multiplication in `add_interactions` |
| `weighted` | `Bool` | `true` | Use `d.weights` when centering inside `add_interactions` |
| `degree` | `Int` | `2` | Maximum polynomial degree (`>= 2`) in `add_polynomials` |
| `orthogonal` | `Bool` | `false` | Construct orthonormal Modified Gram–Schmidt terms in `add_polynomials` |
| `labels` | `Symbol` | `:index` | Output encoding in `bin_quantiles` (`:index` or `:midpoint`) |
| `name` | `Union{Nothing,String}` | `nothing` | Output column name in `bin_quantiles` (default `"<var>_q<n_bins>"`) |
| `intercept` | `Bool` | `true` | Prepend `"(Intercept)"` column in regression wrappers |

## Stored Results

| Type / Operator | Key Fields and Guarantees |
|---|---|
| `CrossSectionData{T}` | `data::Matrix{T}`, `varnames`, `obs_id`, `N_obs`, `n_vars`, `desc`, `vardesc`, `source_refs`, `obs_labels::Vector{String}`, `weights::Union{Nothing,Vector{T}}` |
| `obs_labels` / `with_obs_labels` / `with_weights` | Read or immutably update `obs_labels` and `weights` while preserving all metadata |
| `encode_dummies` | Propagates `NaN` across all generated indicators rather than assigning missing entries to the reference level |
| `add_interactions` / `add_polynomials` | Appends `"a:b"` or `"x^p"` columns with populated `vardesc`; propagates `NaN` cleanly |
| `bin_quantiles` | Assigns tie-consistent quantile bins (`1..n_bins` or weighted midpoints); preserves `NaN` entries |

## Methodology

### Wrapper Column Assembly and Weighted Quantiles

For `estimate_*(cs, depvar, indepvars; intercept=...)`, column selectors assemble the design matrix in precision ``T``:

```math
y = X_{\cdot, j_y} \in \mathbb{R}^{N},
\qquad
\tilde{X} = \begin{cases} [\mathbf{1}_N,\; X_{\cdot, J}] & \text{if } \texttt{intercept = true}, \\ X_{\cdot, J} & \text{if } \texttt{intercept = false} \end{cases}
```

where:
- ``j_y`` is the resolved integer column index of `depvar`
- ``J`` is the ordered vector of resolved column indices for `indepvars`
- ``\mathbf{1}_N`` is a unit vector labeled `"(Intercept)"`

In `bin_quantiles`, observations with finite values and non-negative weights are sorted, exact ties are collapsed into shared cumulative-weight mass ``c_k = \sum_{s < k} w_s / W``, and each tied block is assigned ``b = \operatorname{clamp}(\lfloor c_k \cdot B \rfloor + 1, 1, B)`` so identical values always receive the same bin regardless of row order.

### Error Diagnostics

- `DataValidationError`: raised when `N_obs < 1`, `n_vars < 1`, weights are negative, non-finite, or sum to zero, `orthogonal=true` lacks enough distinct finite values, or `drop_missing` leaves zero rows.
- `ArgumentError`: raised on mismatched `obs_labels`/`weights`/`obs_id` lengths, boolean weights, unknown `id_col`/`weight_col`/`ref` levels, `degree < 2`, `n_bins < 2`, invalid `labels`, or duplicate generated column names.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Time Series Containers](@ref time_series_data), [Panel Data Containers](@ref panel_data), [Tabular Interoperability](@ref tables_interoperability), [Panel Benchmark Datasets](@ref panel_datasets), [Least Squares Regression](@ref ols_wls), [Count Data Regression](@ref count_regression), [Data Architecture API](@ref api_data).
