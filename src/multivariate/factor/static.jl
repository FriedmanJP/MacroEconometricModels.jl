# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Static Factor Model via Principal Component Analysis.

Implements Bai & Ng (2002) static factor model: X_t = Λ F_t + e_t

References:
- Bai, J., & Ng, S. (2002). Determining the number of factors in approximate factor models.
  Econometrica, 70(1), 191-221.
"""


# =============================================================================
# Factor Model Type
# =============================================================================

"""
    FactorModel{T} <: AbstractFactorModel

Static factor model estimated via PCA or block-restricted EM: ``X_t = \\Lambda F_t + e_t``.

# Fields
- `X::Matrix{T}`: Original `T_obs × N` panel data matrix.
- `factors::Matrix{T}`: Extracted `T_obs × r` static factors.
- `loadings::Matrix{T}`: Estimated `N × r` factor loading matrix.
- `eigenvalues::Vector{T}`: Sample covariance eigenvalues sorted in descending order.
- `explained_variance::Vector{T}`: Fraction of total variance explained by each principal component.
- `cumulative_variance::Vector{T}`: Cumulative fraction of total variance explained.
- `r::Int`: Number of extracted factors.
- `standardized::Bool`: Whether panel columns were standardized prior to estimation.
- `block_names::Union{Vector{Symbol},Nothing}`: Block factor names when estimated with block restrictions, otherwise `nothing`.
- `varnames::Vector{String}`: Names of the `N` panel variables.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct FactorModel{T<:AbstractFloat} <: AbstractFactorModel
    X::Matrix{T}
    factors::Matrix{T}
    loadings::Matrix{T}
    eigenvalues::Vector{T}
    explained_variance::Vector{T}
    cumulative_variance::Vector{T}
    r::Int
    standardized::Bool
    block_names::Union{Vector{Symbol}, Nothing}
    varnames::Vector{String}
    dates::Union{Nothing, Vector{String}}
end

FactorModel{T}(X, factors, loadings, eigenvalues, explained_variance, cumulative_variance,
               r, standardized, block_names, varnames) where {T<:AbstractFloat} =
    FactorModel{T}(X, factors, loadings, eigenvalues, explained_variance, cumulative_variance,
                   r, standardized, block_names, varnames, nothing)

# =============================================================================
# Static Factor Model Estimation
# =============================================================================

"""
    estimate_factors(X, r; standardize=true, blocks=nothing) -> FactorModel

Estimate static factor model X_t = Λ F_t + e_t via Principal Component Analysis,
or via block-restricted EM when `blocks` is provided.

# Arguments
- `X`: Data matrix (T × N), observations × variables
- `r`: Number of factors to extract

# Keyword Arguments
- `standardize::Bool=true`: Standardize data before estimation
- `blocks::Union{Nothing, Dict{Symbol, Vector{Int}}}=nothing`: Block restriction map.
  When provided, each key is a block (factor) name and the value is a vector of variable
  indices that load on that factor. Variables not in a block have zero loadings on that
  factor. The number of blocks must equal `r`.
- `varnames::Union{Nothing, Vector{String}}=nothing`: Names for the N panel variables
  (defaults to `"Var 1"`, …). Used by `report` / loadings tables.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
`FactorModel` containing factors, loadings, eigenvalues, and explained variance.
When `blocks` is provided, `block_names` is set on the returned model.


# Examples
```julia
X = randn(200, 50)  # 200 observations, 50 variables
fm = estimate_factors(X, 3)  # Extract 3 factors via PCA
r2(fm)  # R² for each variable

# Block-restricted estimation
blocks = Dict(:real => [1,2,3,4,5], :nominal => [6,7,8,9,10])
fm_restricted = estimate_factors(X, 2; blocks=blocks)
```
"""
function estimate_factors(X::AbstractMatrix{T}, r::Int;
        standardize::Bool=true,
        blocks::Union{Nothing, AbstractDict{Symbol, <:AbstractVector{Int}}}=nothing,
        varnames::Union{Nothing, Vector{String}}=nothing,
        dates::Union{Nothing, AbstractVector}=nothing) where {T<:AbstractFloat}
    _validate_data(X, "X")
    T_obs, N = size(X)
    validate_factor_inputs(T_obs, N, r)
    vn = something(varnames, ["Var $i" for i in 1:N])
    length(vn) == N || throw(ArgumentError(
        "varnames has $(length(vn)) entries but X has $N columns"))
    dts = _coerce_model_dates(dates; len=T_obs)

    # Route to block-restricted EM if blocks provided
    if blocks !== nothing
        return _estimate_restricted_em(X, r, blocks, standardize, vn; dates=dts)
    end

    X_orig = copy(X)
    X_proc = standardize ? _standardize(X) : X

    # Eigendecomposition of sample covariance
    Σ = (X_proc'X_proc) / T_obs
    eig = eigen(Symmetric(Σ))
    idx = sortperm(eig.values, rev=true)
    λ, V = eig.values[idx], eig.vectors[:, idx]

    # Extract loadings and factors.
    # Normalize factors to unit variance (F'F/T = Iᵣ) and put the scale in the loadings,
    # so the reconstruction F·Λ' = X·Vᵣ·Vᵣ' is the true PCA projection. Without the
    # 1/√λ normalization of `factors`, predict/residuals/r2 and the Bai–Ng `ic_criteria`
    # are mis-scaled (see audit F-06).
    sqrtλ = sqrt.(max.(λ[1:r], eps(T)))
    loadings = V[:, 1:r] * Diagonal(sqrtλ)
    factors = X_proc * V[:, 1:r] * Diagonal(one(T) ./ sqrtλ)

    # Variance explained
    total = sum(λ)
    expl = λ / total
    cumul = cumsum(expl)

    FactorModel{T}(X_orig, factors, loadings, λ, expl, cumul, r, standardize, nothing, vn, dts)
end

@float_fallback estimate_factors X

# =============================================================================
# Block-Restricted Factor Estimation via EM
# =============================================================================

"""
    _estimate_restricted_em(X, r, blocks, standardize, varnames; max_iter=500, tol=1e-6) -> FactorModel

Estimate block-restricted factor model via EM algorithm.

Each factor loads only on its assigned block of variables. The restriction mask R
enforces zero loadings outside each block.

# Algorithm
1. Validate block structure (count, overlap, range, minimum size)
2. Build N × r restriction mask R from block assignments
3. Initialize Λ via block-wise PCA (first eigenvector per block)
4. EM iteration:
   - E-step: F = X Λ (Λ'Λ)⁻¹ (posterior mean of factors given loadings)
   - M-step: Λ_new = (F'F)⁻¹ F'X, masked by R (zero out restricted entries)
5. Convergence when max absolute change in Λ < tol

The stored `explained_variance` retains the full-panel PC eigenvalue spectrum
(length N) for API compatibility. Display uses per-block shares via
`_block_explained_variance` so block names are not mislabelled (#526).
"""
function _estimate_restricted_em(X::AbstractMatrix{T}, r::Int,
        blocks::AbstractDict{Symbol, <:AbstractVector{Int}}, standardize::Bool,
        varnames::Vector{String}=String[];
        max_iter::Int=500, tol::T=T(1e-6),
        dates::Union{Nothing, Vector{String}}=nothing) where {T<:AbstractFloat}
    T_obs, N = size(X)

    # --- Validate blocks ---
    block_names = collect(keys(blocks))
    block_indices = [collect(Int, blocks[name]) for name in block_names]

    length(blocks) == r || throw(ArgumentError(
        "Number of blocks ($(length(blocks))) must equal number of factors r=$r"))

    # Check for overlapping indices
    all_idx = Int[]
    for (name, idx) in zip(block_names, block_indices)
        for i in idx
            i in all_idx && throw(ArgumentError(
                "Variable index $i appears in multiple blocks"))
            push!(all_idx, i)
        end
    end

    # Check index range and minimum block size
    for (name, idx) in zip(block_names, block_indices)
        length(idx) < 2 && throw(ArgumentError(
            "Block :$name has $(length(idx)) variable(s); minimum is 2"))
        for i in idx
            (1 <= i <= N) || throw(ArgumentError(
                "Variable index $i in block :$name is out of range [1, $N]"))
        end
    end

    X_orig = copy(X)
    X_proc = standardize ? _standardize(X) : X

    # --- Build restriction mask R (N × r): 1 where loading is allowed, 0 otherwise ---
    R = zeros(T, N, r)
    for (f, idx) in enumerate(block_indices)
        for i in idx
            R[i, f] = one(T)
        end
    end

    # --- Initialize Λ via block-wise PCA ---
    Λ = zeros(T, N, r)
    for (f, idx) in enumerate(block_indices)
        X_block = X_proc[:, idx]
        Σ_block = (X_block'X_block) / T_obs
        eig_block = eigen(Symmetric(Σ_block))
        # First eigenvector (largest eigenvalue)
        max_idx = argmax(eig_block.values)
        v1 = eig_block.vectors[:, max_idx]
        scale = sqrt(max(eig_block.values[max_idx], eps(T)))
        for (row, i) in enumerate(idx)
            Λ[i, f] = v1[row] * scale
        end
    end

    # Precompute active factor indices per variable for exact constrained row-wise OLS
    active_per_var = [findall(!iszero, @view(R[i, :])) for i in 1:N]

    # --- Constrained alternating least squares (exact blockwise OLS M-step) ---
    factors = zeros(T, T_obs, r)
    Λ_new = zeros(T, N, r)
    for iter in 1:max_iter
        # E-step: compute factors given loadings
        # F = X_proc * Λ * inv(Λ'Λ)
        ΛtΛ = Λ' * Λ
        ΛtΛ_inv = Matrix{T}(robust_inv(ΛtΛ))
        factors .= X_proc * Λ * ΛtΛ_inv

        # M-step: solve exact constrained OLS per variable over its active factors only
        # (avoids omitted-variable bias from masking unconstrained multivariate OLS)
        fill!(Λ_new, zero(T))
        @inbounds for i in 1:N
            act = active_per_var[i]
            isempty(act) && continue
            xi = @view X_proc[:, i]
            if length(act) == 1
                f_idx = act[1]
                fi = @view factors[:, f_idx]
                denom = dot(fi, fi)
                Λ_new[i, f_idx] = denom > eps(T) ? dot(fi, xi) / denom : zero(T)
            else
                F_act = @view factors[:, act]
                FtF_act = F_act' * F_act
                Λ_new[i, act] = Matrix{T}(robust_inv(FtF_act)) * (F_act' * xi)
            end
        end

        # Check convergence
        max_change = maximum(abs.(Λ_new .- Λ))
        Λ .= Λ_new
        max_change < tol && break
    end

    # Final factor estimates
    ΛtΛ = Λ' * Λ
    ΛtΛ_inv = Matrix{T}(robust_inv(ΛtΛ))
    factors .= X_proc * Λ * ΛtΛ_inv

    # Full-panel PC eigenvalue spectrum (length N) retained for diagnostics / API
    # compatibility. Per-block shares are computed separately for display (#526).
    Σ_full = (X_proc'X_proc) / T_obs
    eig_full = eigen(Symmetric(Σ_full))
    idx_sort = sortperm(eig_full.values, rev=true)
    λ_all = eig_full.values[idx_sort]
    total_var = sum(λ_all)
    expl = λ_all / total_var
    cumul = cumsum(expl)

    vn = isempty(varnames) ? ["Var $i" for i in 1:N] : varnames
    FactorModel{T}(X_orig, factors, Λ, λ_all, expl, cumul, r, standardize, block_names, vn, dates)
end

"""Per-block variance share: fraction of block-i variance fit by its restricted factor (#526)."""
function _block_explained_variance(m::FactorModel{T}) where {T}
    m.block_names === nothing && return m.explained_variance[1:m.r]
    X_proc = m.standardized ? _standardize(m.X) : m.X
    expl = zeros(T, m.r)
    # Reconstruct block index sets from non-zero loadings
    for f in 1:m.r
        idx = findall(!iszero, @view m.loadings[:, f])
        isempty(idx) && continue
        Xb = @view X_proc[:, idx]
        total_b = sum(abs2, Xb)
        total_b > 0 || continue
        fitted_b = m.factors[:, f] * m.loadings[idx, f]'
        share = sum(abs2, fitted_b) / total_b
        expl[f] = min(max(share, zero(T)), one(T))
    end
    expl
end

function Base.show(io::IO, m::FactorModel{T}) where {T}
    Tobs, N = size(m.X)
    estimation_type = m.block_names !== nothing ? "Block-Restricted" : "PCA"
    spec = Any[
        "Factors"       m.r;
        "Variables"     N;
        "Observations"  Tobs;
        "Standardized"  m.standardized ? "Yes" : "No";
        "Estimation"    estimation_type
    ]
    _pretty_table(io, spec;
        title = "Static Factor Model (r=$(m.r))",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )
    # Variance explained
    n_show = min(m.r, 5)
    if m.block_names !== nothing
        # Per-block shares (not panel-wide PC shares mislabelled with block names;
        # #526). No Cumulative column here: per-block shares are computed against
        # different denominators (each block's own ‖X_b‖²), so their running sum
        # is meaningless (it can exceed 100%).
        block_expl = _block_explained_variance(m)
        var_data = Matrix{Any}(undef, n_show, 2)
        for i in 1:n_show
            var_data[i, 1] = string(m.block_names[i])
            var_data[i, 2] = _fmt_pct(block_expl[i])
        end
        _pretty_table(io, var_data;
            title = "Variance Explained (per-block share)",
            column_labels = ["", "Variance"],
            alignment = [:l, :r],
        )
    else
        var_data = Matrix{Any}(undef, n_show, 3)
        for i in 1:n_show
            var_data[i, 1] = "Factor $i"
            var_data[i, 2] = _fmt_pct(m.explained_variance[i])
            var_data[i, 3] = _fmt_pct(m.cumulative_variance[i])
        end
        _pretty_table(io, var_data;
            title = "Variance Explained",
            column_labels = ["", "Variance", "Cumulative"],
            alignment = [:l, :r, :r],
        )
    end
    # Top loadings per factor (top 5 for up to 3 factors)
    n_factors_show = min(m.r, 3)
    n_top = min(5, N)
    names = m.varnames
    for f in 1:n_factors_show
        loadings_f = m.loadings[:, f]
        sorted_idx = sortperm(abs.(loadings_f); rev=true)
        top_idx = sorted_idx[1:n_top]
        load_data = Matrix{Any}(undef, n_top, 2)
        for (row, idx) in enumerate(top_idx)
            load_data[row, 1] = names[idx]
            load_data[row, 2] = _fmt(loadings_f[idx])   # sorted by |loading|; the sort key is internal (I01/T174)
        end
        ftitle = m.block_names !== nothing ? "Top Loadings — $(m.block_names[f])" : "Top Loadings — Factor $f"
        _pretty_table(io, load_data;
            title = ftitle,
            column_labels = ["Variable", "Loading"],
            alignment = [:l, :r],
        )
    end
end

# =============================================================================
# StatsAPI Interface
# =============================================================================

"""Predicted values: F * Λ'."""
StatsAPI.predict(m::FactorModel) = m.factors * m.loadings'

"""Residuals: X - predicted."""
function StatsAPI.residuals(m::FactorModel{T}) where {T}
    fitted = predict(m)
    m.standardized ? _standardize(m.X) - fitted : m.X - fitted
end

"""R² for each variable."""
function StatsAPI.r2(m::FactorModel{T}) where {T}
    resid = residuals(m)
    X_ref = m.standardized ? _standardize(m.X) : m.X
    [max(zero(T), 1 - var(@view(resid[:, i])) / max(var(@view(X_ref[:, i])), T(1e-10)))
     for i in 1:size(m.X, 2)]
end

"""Number of observations."""
StatsAPI.nobs(m::FactorModel) = size(m.X, 1)

"""Degrees of freedom."""
StatsAPI.dof(m::FactorModel) = size(m.X, 2) * m.r + size(m.X, 1) * m.r - m.r^2

# =============================================================================
# Information Criteria (Bai & Ng 2002)
# =============================================================================

"""
    select_factors(X, max_factors; method=:bai_ng, standardize=true, kwargs...)

Select the number of static factors in panel `X` (`T × N`).

# Keyword Arguments
- `method::Symbol=:bai_ng`: Selection criterion (`:bai_ng` for Bai–Ng 2002 IC1/IC2/IC3,
  `:ahn_horenstein` for Ahn–Horenstein 2013 ER/GR, or `:onatski_ed` for Onatski 2010 ED).
- `standardize::Bool=true`: Standardize columns before PCA.

For `method=:bai_ng`, returns a `NamedTuple` with `IC1`, `IC2`, `IC3`, `r_IC1`, `r_IC2`, `r_IC3`.
"""
function select_factors(X::AbstractMatrix{T}, max_factors::Int;
                        method::Symbol=:bai_ng, standardize::Bool=true,
                        kwargs...) where {T<:AbstractFloat}
    validate_option(method, "method", (:bai_ng, :ahn_horenstein, :onatski_ed))
    if method === :ahn_horenstein
        return ahn_horenstein(X, max_factors; standardize=standardize, kwargs...)
    elseif method === :onatski_ed
        return onatski_ed(X, max_factors; standardize=standardize, kwargs...)
    end
    isempty(kwargs) || throw(ArgumentError(
        "select_factors(method=:bai_ng) does not accept extra keyword arguments: $(collect(keys(kwargs)))"))
    _validate_data(X, "X")
    T_obs, N = size(X)
    eff_rank = min(standardize ? T_obs - 1 : T_obs, N)
    max_allowed = eff_rank - 1
    (1 <= max_factors <= max_allowed) || throw(ArgumentError(
        "max_factors must be in [1, min(T, N) - 1] (effective max $max_allowed), got $max_factors"))

    IC1, IC2, IC3 = Vector{T}(undef, max_factors), Vector{T}(undef, max_factors), Vector{T}(undef, max_factors)
    NT, minNT = N * T_obs, min(N, T_obs)
    X_ref = standardize ? _standardize(X) : X
    V_0 = sum(abs2, X_ref) / NT
    V_floor = max(T(1e-24) * V_0, floatmin(T))
    # Bai & Ng (2002) null-factor (r = 0) criterion: penalty vanishes at r = 0
    IC0 = log(max(V_0, V_floor))

    for r in 1:max_factors
        resid = residuals(estimate_factors(X, r; standardize))
        V_r = sum(abs2, resid) / NT
        logV = log(max(V_r, V_floor))
        pen_base = r * (N + T_obs) / NT

        IC1[r] = logV + pen_base * log(NT / (N + T_obs))
        IC2[r] = logV + pen_base * log(minNT)
        IC3[r] = logV + r * log(minNT) / minNT
    end

    i1, i2, i3 = argmin(IC1), argmin(IC2), argmin(IC3)
    r_IC1 = IC0 <= IC1[i1] ? 0 : i1
    r_IC2 = IC0 <= IC2[i2] ? 0 : i2
    r_IC3 = IC0 <= IC3[i3] ? 0 : i3
    (IC1=IC1, IC2=IC2, IC3=IC3, IC0=IC0, r_IC1=r_IC1, r_IC2=r_IC2, r_IC3=r_IC3)
end

@float_fallback select_factors X

# =============================================================================
# Visualization Helpers
# =============================================================================

"""
    scree_plot_data(m::FactorModel)

Return data for scree plot: factor indices, explained variance, cumulative variance.

# Examples
```julia
data = scree_plot_data(fm)
# Plot: data.factors vs data.explained_variance
```
"""
scree_plot_data(m::FactorModel) = (factors=1:length(m.eigenvalues), explained_variance=m.explained_variance,
                                    cumulative_variance=m.cumulative_variance)

# =============================================================================
# Forecasting
# =============================================================================

"""
    forecast(model::FactorModel, h; p=1, ci_method=:theoretical, conf_level=DEFAULT_CI_MACRO, n_boot=1000)

Forecast factors and observables h steps ahead from a static factor model.

Internally fits a VAR(p) on the extracted factors, then uses the VAR dynamics
to produce multi-step forecasts and confidence intervals.

# Arguments
- `model`: Estimated static factor model
- `h`: Forecast horizon

# Keyword Arguments
- `p::Int=1`: VAR lag order for factor dynamics
- `ci_method::Symbol=:theoretical`: CI method — `:none`, `:theoretical`, or `:bootstrap`
- `conf_level::Real=0.68`: Confidence level for intervals (`DEFAULT_CI_MACRO`)
- `n_boot::Int=1000`: Number of bootstrap replications (if `ci_method=:bootstrap`)

# Returns
`FactorForecast` with factor and observable forecasts (and CIs if requested).
"""
function forecast(m::FactorModel{T}, h::Int; p::Int=1, ci_method::Symbol=:theoretical,
    conf_level::Real=DEFAULT_CI_MACRO, n_boot::Int=1000,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing) where {T}
    rng = _resolve_repro_rng(rng, seed)

    h < 1 && throw(ArgumentError("h must be ≥ 1"))
    p < 1 && throw(ArgumentError("p must be ≥ 1"))
    _validate_conf_level(conf_level)
    ci_method ∈ (:none, :theoretical, :bootstrap) || throw(ArgumentError("ci_method must be :none, :theoretical, or :bootstrap"))

    r = m.r
    T_obs, N = size(m.X)
    F = m.factors
    Lambda = m.loadings

    # Fit VAR(p) on extracted factors (preserving intercept when unstandardized / non-zero-mean)
    var_model = estimate_var(F, p)
    c_var = m.standardized ? zeros(T, r) : Vector{T}(var_model.B[1, :])
    A = [Matrix{T}(var_model.B[(2+(lag-1)*r):(1+lag*r), :]') for lag in 1:p]
    Sigma_eta = var_model.Sigma

    # Idiosyncratic covariance from PCA residuals
    X_proc = m.standardized ? _standardize(m.X) : m.X
    e = X_proc - F * Lambda'
    Sigma_e = diagm(vec(var(e, dims=1)))

    # Last p factor vectors (most recent first)
    F_last = [F[T_obs-lag+1, :] for lag in 1:p]

    # Point forecasts
    F_fc = zeros(T, h, r)
    X_fc = zeros(T, h, N)
    for step in 1:h
        F_h = copy(c_var)
        for lag in 1:p
            F_h .+= A[lag] * (step - lag >= 1 ? F_fc[step - lag, :] : F_last[lag - step + 1])
        end
        F_fc[step, :] = F_h
        X_fc[step, :] = Lambda * F_h
    end

    conf_T = T(conf_level)

    if ci_method == :none
        m.standardized && _unstandardize_point!(X_fc, m.X)
        return _build_factor_forecast(F_fc, X_fc,
            zeros(T, h, r), zeros(T, h, r), zeros(T, h, N), zeros(T, h, N),
            zeros(T, h, r), zeros(T, h, N), h, conf_T, :none; dates=m.dates)
    end

    if ci_method == :theoretical
        factor_mse = _factor_forecast_var_theoretical(A, Sigma_eta, r, p, h)
        z_val = T(quantile(Normal(), 1 - (1 - conf_level) / 2))

        F_se = Matrix{T}(undef, h, r)
        for step in 1:h
            F_se[step, :] = sqrt.(max.(diag(factor_mse[step]), zero(T)))
        end
        F_lo = F_fc .- z_val .* F_se
        F_hi = F_fc .+ z_val .* F_se

        X_se = _factor_forecast_obs_se(factor_mse, Lambda, Sigma_e, h)
        X_lo = X_fc .- z_val .* X_se
        X_hi = X_fc .+ z_val .* X_se

        if m.standardized
            _unstandardize_factor_forecast!(X_fc, X_lo, X_hi, X_se, m.X)
        end
        return _build_factor_forecast(F_fc, X_fc, F_lo, F_hi, X_lo, X_hi, F_se, X_se, h, conf_T, :theoretical; dates=m.dates)
    end

    # Bootstrap (center and Stine DoF-rescale factor VAR residuals with k = 1 + r * p)
    factor_resids = var_model.U
    f_lo, f_hi, o_lo, o_hi, f_se, o_se = _factor_forecast_bootstrap(
        F_last, A, factor_resids, Sigma_e, Lambda, h, r, p, n_boot, conf_T, rng;
        c=c_var, k=1 + r * p, center=true, dof_adjust=true)

    if m.standardized
        _unstandardize_factor_forecast!(X_fc, o_lo, o_hi, o_se, m.X)
    end
    _build_factor_forecast(F_fc, X_fc, f_lo, f_hi, o_lo, o_hi, f_se, o_se, h, conf_T, :bootstrap; dates=m.dates)
end
