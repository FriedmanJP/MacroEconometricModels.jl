# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
PANIC (Panel Analysis of Nonstationarity in Idiosyncratic and Common components)
panel unit root test.

Decomposes panel data into common factors and idiosyncratic components via
principal components, then tests each for unit roots separately.

References:
- Bai, J., & Ng, S. (2004). A PANIC Attack on Unit Roots and Cointegration.
  Econometrica, 72(4), 1127-1177.
- Bai, J., & Ng, S. (2010). Panel Unit Root Tests with Cross-Section Dependence:
  A Further Investigation. Econometric Theory, 26(4), 1088-1114.
"""

# =============================================================================
# PANIC Test
# =============================================================================

"""
    test_panic(X::AbstractMatrix{T}; r=:auto, method=:pooled,
               lags=:auto, trend=:constant) -> PANICResult{T}

Bai-Ng (2004, 2010) PANIC panel unit root test.

Decomposes panel data X (T x N) into common factors and idiosyncratic errors
via PCA on first differences, then tests each recumulated component for unit roots.

# Arguments
- `X`: Panel data matrix (T x N), time in rows, units in columns

# Keyword Arguments
- `var::Union{Int,Symbol,String}=1`: Variable selector when called on a [`PanelData`](@ref)
- `r::Union{Int,Symbol}=:auto`: Number of common factors (`:auto` uses IC criteria)
- `method::Symbol=:pooled`: Idiosyncratic combination method — `:pooled` uses Bai–Ng (2004)
  Fisher statistic `P_a = (-2 Σ ln p_i - 2N) / √(4N)` (right-tailed); `:individual` uses
  Choi (2001) inverse-normal combination `Z = N^{-1/2} Σ Φ⁻¹(p_i)` (left-tailed)
- `lags::Union{Int,Symbol}=:auto`: ADF augmentation lags (`:auto`/`:aic`/`:bic`/`:hqic` or non-negative `Int`)
- `trend::Symbol=:constant`: Deterministic specification (`:none`, `:constant`, or `:trend`).
  Per Bai & Ng (2004, Theorems 1–2), `:constant` tests recumulated common factors with an
  intercept (accounting for the `-H F_1` initial offset) and idiosyncratic errors without
  an intercept; `:trend` demeans `ΔX` prior to PCA and tests both with linear trend.

# Returns
`PANICResult{T}` with factor ADF statistics, individual unit statistics,
and combined test statistic.

# Examples
```julia
X = randn(100, 20)
result = test_panic(X; r=1)
result.pooled_pvalue  # p-value for pooled idiosyncratic unit root test
```

# References
- Bai, J., & Ng, S. (2004). Econometrica, 72(4), 1127-1177.
- Bai, J., & Ng, S. (2010). Econometric Theory, 26(4), 1088-1114.
"""
function test_panic(X::AbstractMatrix{T};
                    r::Union{Int,Symbol}=:auto,
                    method::Symbol=:pooled,
                    lags::Union{Int,Symbol}=:auto,
                    trend::Symbol=:constant) where {T<:AbstractFloat}
    T_obs, N = size(X)

    # Validate inputs
    T_obs < 20 && throw(ArgumentError(
        "Time dimension T=$T_obs too small; need at least 20 observations"))
    N < 2 && throw(ArgumentError(
        "PANIC test needs at least N=2 units, got N=$N"))
    any(!isfinite, X) && throw(ArgumentError(
        "PANIC test does not allow NaN or Inf values"))
    method in (:pooled, :individual) || throw(ArgumentError(
        "method must be :pooled or :individual, got :$method"))
    trend in (:none, :constant, :trend) || throw(ArgumentError(
        "trend must be :none, :constant, or :trend, got :$trend"))
    if lags isa Int
        lags >= 0 || throw(ArgumentError("lags must be >= 0, got $lags"))
    elseif !(lags in (:auto, :aic, :bic, :hqic))
        throw(ArgumentError("lags must be a non-negative Int or :auto/:aic/:bic/:hqic, got :$lags"))
    end

    # Bai–Ng (2004) PANIC pipeline:
    #   1. Difference the panel (and demean differences when trend == :trend)
    #   2. Estimate factors by PCA on the differenced data
    #   3. Recumulate factors and residuals to levels
    #   4. Augmented DF tests on recumulated factors / idiosyncratic components

    dX = diff(X; dims=1)                   # (T_obs-1) × N
    dX_proc = trend == :trend ? (dX .- mean(dX; dims=1)) : dX
    Td = size(dX_proc, 1)

    n_factors = if r === :auto
        r_max = min(10, min(Td, N) - 1)
        r_max < 1 && throw(ArgumentError(
            "Panel too small for automatic factor selection"))
        ic = select_factors(dX_proc, r_max; standardize=true)
        max(1, ic.r_IC2)
    else
        r::Int
        r < 1 && throw(ArgumentError("Number of factors r must be >= 1, got r=$r"))
        r > min(Td, N) - 1 && throw(ArgumentError(
            "Number of factors r=$r too large for differenced panel of size ($Td, $N)"))
        r
    end

    # Step 1: PCA on differences (no standardize — Bai–Ng accumulate raw
    # residuals; standardizing before accumulation distorts the I(1) scale).
    fm = estimate_factors(dX_proc, n_factors; standardize=false)
    dF = fm.factors                        # Td × r
    de_hat = Matrix{T}(residuals(fm))      # Td × N

    # Step 2: Recumulate to levels (start at 0)
    F_hat = Matrix{T}(undef, T_obs, n_factors)
    e_hat = Matrix{T}(undef, T_obs, N)
    F_hat[1, :] .= zero(T)
    e_hat[1, :] .= zero(T)
    @inbounds for t in 1:Td
        F_hat[t + 1, :] = F_hat[t, :] .+ dF[t, :]
        e_hat[t + 1, :] = e_hat[t, :] .+ de_hat[t, :]
    end

    lags_adf = lags === :auto ? :aic : lags
    # Bai & Ng (2004, Theorem 1): recumulated factors carry -H F_1 offset → trend (:constant/:trend)
    factor_trend = trend
    # Bai & Ng (2004, Theorem 2 & §3.2): recumulated e_hat starts at 0 (:none for :none/:constant;
    # :trend when ΔX was demeaned to remove linear trends).
    idio_trend = trend == :trend ? :trend : :none

    # Step 3: Factor unit root tests on recumulated factors
    factor_adf_stats = Vector{T}(undef, n_factors)
    factor_adf_pvals = Vector{T}(undef, n_factors)
    for j in 1:n_factors
        adf_result = test_adf(F_hat[:, j]; trend=factor_trend, lags=lags_adf)
        factor_adf_stats[j] = adf_result.statistic
        factor_adf_pvals[j] = adf_result.pvalue
    end

    # Step 4: Idiosyncratic unit root tests with requested lag augmentation
    individual_stats = Vector{T}(undef, N)
    individual_pvals = Vector{T}(undef, N)
    for i in 1:N
        adf_result = test_adf(e_hat[:, i]; trend=idio_trend, lags=lags_adf)
        individual_stats[i] = adf_result.statistic
        individual_pvals[i] = adf_result.pvalue
    end

    # Step 5: Combine idiosyncratic unit-root evidence according to `method`
    # - :pooled     -> Bai–Ng (2004) Fisher pooled Pa = (-2 Σ ln p_i - 2N) / √(4N), right-tailed
    # - :individual -> Choi (2001) inverse-normal Z = N^{-1/2} Σ Φ⁻¹(p_i), left-tailed
    p_clamped = clamp.(individual_pvals, T(1e-12), one(T) - T(1e-12))
    if method == :pooled
        logp_sum = sum(log, p_clamped)
        Pa = (-2 * logp_sum - 2 * T(N)) / sqrt(4 * T(N))
        pooled_pval = T(ccdf(Normal(), Pa))
    else
        Pa = sum(x -> quantile(Normal(), x), p_clamped) / sqrt(T(N))
        pooled_pval = T(cdf(Normal(), Pa))
    end

    PANICResult{T}(
        factor_adf_stats,
        factor_adf_pvals,
        Pa,
        pooled_pval,
        individual_stats,
        individual_pvals,
        n_factors,
        method,
        T_obs,
        N
    )
end

# Float64 fallback for non-float matrices
test_panic(X::AbstractMatrix; kwargs...) = test_panic(Float64.(X); kwargs...)

# PanelData dispatch
function test_panic(pd::PanelData; var=nothing, kwargs...)
    X = _panel_to_matrix(pd; var=var)
    test_panic(X; kwargs...)
end

# =============================================================================
# Show method
# =============================================================================

function Base.show(io::IO, r::PANICResult{T}) where {T}
    spec_data = Any[
        "H0"          "All idiosyncratic components have unit roots";
        "H1"          "Some idiosyncratic components are stationary";
        "Method"       r.method == :pooled ? "Pooled" : "Individual";
        "Factors"      r.n_factors;
        "Units (N)"    r.n_units;
        "Time (T)"     r.nobs
    ]
    _pretty_table(io, spec_data;
        title = "PANIC Panel Unit Root Test (Bai-Ng 2004, 2010)",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    # Factor ADF results
    f_data = Matrix{Any}(undef, r.n_factors, 3)
    for j in 1:r.n_factors
        stars = _significance_stars(r.factor_adf_pvalues[j])
        st_s = _fmt(r.factor_adf_stats[j]; digits=4)
        f_data[j, 1] = "Factor $j"
        f_data[j, 2] = isempty(stars) ? st_s : string(st_s, " ", stars)
        f_data[j, 3] = _format_pvalue(r.factor_adf_pvalues[j])
    end
    _pretty_table(io, f_data;
        title = "Common Factor Unit Root Tests (ADF)",
        column_labels = ["Factor", "Statistic", "P-value"],
        alignment = [:l, :r, :r],
    )

    # Pooled / individual combination result
    stars = _significance_stars(r.pooled_pvalue)
    stat_label = r.method == :pooled ? "Pooled statistic (Pa)" : "Individual combination (Z)"
    p_s = _fmt(r.pooled_statistic; digits=4)
    pooled_data = Any[
        stat_label (isempty(stars) ? p_s : string(p_s, " ", stars));
        "P-value" _format_pvalue(r.pooled_pvalue)
    ]
    _pretty_table(io, pooled_data;
        title = "Pooled Idiosyncratic Unit Root Test",
        column_labels = ["", "Value"],
        alignment = [:l, :r],
    )

    reject = r.pooled_pvalue < 0.05
    conclusion = reject ?
        "Reject H0: evidence that some idiosyncratic components are stationary" :
        "Fail to reject H0: idiosyncratic components appear to have unit roots"
    conc_data = Any["Conclusion" conclusion; "Note" "*** p<0.01, ** p<0.05, * p<0.10"]
    _pretty_table(io, conc_data; column_labels=["",""], alignment=[:l,:l])
end

# =============================================================================
# Helper: convert PanelData to T x N matrix
# =============================================================================

"""Convert PanelData to a time-aligned T x N matrix (first variable by default, or `var`).
Aligns all cross-sectional units by the sorted intersection of `time_index` and drops
calendar periods containing any non-finite value."""
function _panel_to_matrix(pd::PanelData{T};
                          var::Union{Nothing,Int,Symbol,AbstractString}=nothing) where {T}
    col = var === nothing ? 1 : _panel_varindex(pd, var)
    N = pd.n_groups
    N == 0 && return Matrix{T}(undef, 0, 0)

    group_maps = Vector{Dict{Int,T}}(undef, N)
    common_times = Set{Int}()
    for g in 1:N
        gd = group_data(pd, g)
        ti = gd.time_index
        vals = @view gd.data[:, col]
        mp = Dict{Int,T}()
        sizehint!(mp, length(ti))
        @inbounds for k in eachindex(ti)
            v = vals[k]
            if isfinite(v)
                mp[ti[k]] = v
            end
        end
        group_maps[g] = mp
        if g == 1
            common_times = Set{Int}(keys(mp))
        else
            intersect!(common_times, keys(mp))
        end
    end

    sorted_times = sort!(collect(common_times))
    T_common = length(sorted_times)
    X = Matrix{T}(undef, T_common, N)
    @inbounds for g in 1:N
        mp = group_maps[g]
        for (r, t) in enumerate(sorted_times)
            X[r, g] = mp[t]
        end
    end
    return X
end
