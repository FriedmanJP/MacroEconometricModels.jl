# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel estimation: Fixed Effects (within), Random Effects (GLS),
First Differences, Between, and Correlated Random Effects (Mundlak).
"""


# =============================================================================
# Within-Transformation Helpers
# =============================================================================

"""
    _group_index_map(ids) -> Dict{Int,Vector{Int}}

Build a group -> observation-indices map in one O(N) forward pass. Buckets fill
in ascending index order, so `_group_index_map(ids)[g] == findall(==(g), ids)`
exactly — group means and demeaning writes are bit-for-bit unchanged while
avoiding the O(G*N) rescan of one `findall` per group.
"""
function _group_index_map(ids::AbstractVector{Int})
    m = Dict{Int,Vector{Int}}()
    @inbounds for i in eachindex(ids)
        push!(get!(() -> Int[], m, ids[i]), i)
    end
    m
end

"""
    _within_demean(v, groups, unique_groups) -> (demeaned, group_means)

Demean vector `v` by subtracting group means. Returns the demeaned vector
and a dictionary of group means.
"""
function _within_demean(v::AbstractVector{T}, groups::AbstractVector{Int},
                        unique_groups::AbstractVector{Int}) where {T}
    n = length(v)
    demeaned = similar(v)
    group_means = Dict{Int,T}()

    gmap = _group_index_map(groups)
    for g in unique_groups
        idx = gmap[g]
        gm = mean(@view v[idx])
        group_means[g] = gm
        for i in idx
            demeaned[i] = v[i] - gm
        end
    end

    demeaned, group_means
end

"""
    _within_demean_matrix(X, groups, unique_groups) -> (demeaned, group_means_matrix)

Demean each column of matrix `X` by group means.
"""
function _within_demean_matrix(X::AbstractMatrix{T}, groups::AbstractVector{Int},
                               unique_groups::AbstractVector{Int}) where {T}
    n, k = size(X)
    demeaned = similar(X)
    # group_means_matrix[g] = k-vector of means for group g
    group_means = Dict{Int,Vector{T}}()

    gmap = _group_index_map(groups)
    for g in unique_groups
        idx = gmap[g]
        gm = vec(mean(@view(X[idx, :]); dims=1))
        group_means[g] = gm
        for i in idx
            for j in 1:k
                demeaned[i, j] = X[i, j] - gm[j]
            end
        end
    end

    demeaned, group_means
end

"""
    _twoway_demean!(y_dm, X_dm, y, X, groups, time_ids, unique_groups, unique_times)

Apply two-way within-transformation: subtract entity means, time means,
and add back the grand mean.

y_dm_{it} = y_{it} - y_bar_i - y_bar_t + y_bar
"""
function _twoway_demean!(y_dm::Vector{T}, X_dm::Matrix{T},
                         y::Vector{T}, X::Matrix{T},
                         groups::Vector{Int}, time_ids::Vector{Int},
                         unique_groups::Vector{Int},
                         unique_times::Vector{Int}) where {T}
    n, k = size(X)
    grand_mean_y = mean(y)
    grand_mean_X = vec(mean(X; dims=1))

    # Entity means
    entity_mean_y = Dict{Int,T}()
    entity_mean_X = Dict{Int,Vector{T}}()
    gmap = _group_index_map(groups)
    for g in unique_groups
        idx = gmap[g]
        entity_mean_y[g] = mean(@view y[idx])
        entity_mean_X[g] = vec(mean(@view(X[idx, :]); dims=1))
    end

    # Time means
    time_mean_y = Dict{Int,T}()
    time_mean_X = Dict{Int,Vector{T}}()
    tmap = _group_index_map(time_ids)
    for t in unique_times
        idx = tmap[t]
        time_mean_y[t] = mean(@view y[idx])
        time_mean_X[t] = vec(mean(@view(X[idx, :]); dims=1))
    end

    # Apply two-way demeaning
    for i in 1:n
        g = groups[i]
        t = time_ids[i]
        y_dm[i] = y[i] - entity_mean_y[g] - time_mean_y[t] + grand_mean_y
        for j in 1:k
            X_dm[i, j] = X[i, j] - entity_mean_X[g][j] - time_mean_X[t][j] + grand_mean_X[j]
        end
    end
end

# =============================================================================
# Between Regression Helper
# =============================================================================

"""
    _between_regression(y, X, groups, unique_groups) -> (beta, sigma2, y_bar, X_bar)

Run OLS on group means: ȳᵢ on X̄ᵢ with intercept. Returns coefficients
(including intercept as first element), residual variance, and group-mean vectors.
"""
function _between_regression(y::Vector{T}, X::Matrix{T},
                              groups::Vector{Int},
                              unique_groups::Vector{Int}) where {T}
    N = length(unique_groups)
    k = size(X, 2)

    y_bar = zeros(T, N)
    X_bar = zeros(T, N, k)
    gmap = _group_index_map(groups)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        y_bar[j] = mean(@view y[idx])
        X_bar[j, :] .= vec(mean(@view(X[idx, :]); dims=1))
    end

    # Add intercept
    X_bar_c = hcat(ones(T, N), X_bar)
    XtX = X_bar_c' * X_bar_c
    XtXinv = robust_inv(XtX)
    beta_between = XtXinv * (X_bar_c' * y_bar)
    resid_between = y_bar .- X_bar_c * beta_between
    sigma2_between = dot(resid_between, resid_between) / T(max(N - k - 1, 1))

    beta_between, sigma2_between, y_bar, X_bar, X_bar_c, XtXinv, resid_between
end

# =============================================================================
# R-squared Variants Helper
# =============================================================================

"""
    _panel_r2(y, fitted, groups, unique_groups) -> (r2_within, r2_between, r2_overall)

Compute within, between, and overall R-squared from full residuals.
"""
function _panel_r2(y::Vector{T}, fitted::Vector{T},
                   groups::Vector{Int}, unique_groups::Vector{Int};
                   xb::AbstractVector=fitted) where {T}
    N = length(unique_groups)

    # Within R²: from demeaned data (α_i is group-constant → removed by demeaning, so
    # using `fitted` here is correct and unchanged by the between/overall fix).
    y_dm, _ = _within_demean(y, groups, unique_groups)
    f_dm, _ = _within_demean(fitted, groups, unique_groups)
    ssr_w = dot(y_dm .- f_dm, y_dm .- f_dm)
    tss_w = dot(y_dm, y_dm)
    tss_w = max(tss_w, T(1e-300))
    r2_within = one(T) - ssr_w / tss_w

    # Between R²: corr(ȳᵢ, x̄ᵢ'β̂)². Use the regressor prediction `xb` (standard
    # fixed/between-effects convention), EXCLUDING the entity fixed effect — otherwise mean(fitted)=ȳᵢ once α_i
    # is added back and the group-mean fit is trivially perfect (=1). (B3/T172)
    y_bar_g = zeros(T, N)
    xb_bar_g = zeros(T, N)
    gmap = _group_index_map(groups)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        y_bar_g[j] = mean(@view y[idx])
        xb_bar_g[j] = mean(@view xb[idx])
    end
    r2_between = if std(y_bar_g) > T(1e-10) && std(xb_bar_g) > T(1e-10)
        cor(y_bar_g, xb_bar_g)^2
    else
        zero(T)
    end

    # Overall R²: corr(yᵢₜ, xᵢₜ'β̂)² — same regressor-prediction convention.
    r2_overall = if std(y) > T(1e-10) && std(xb) > T(1e-10)
        cor(y, xb)^2
    else
        zero(T)
    end

    r2_within, r2_between, r2_overall
end

# =============================================================================
# Fixed Effects (Within) Estimation
# =============================================================================

"""
    estimate_panel_reg(pd::PanelData{T}, depvar::Union{Symbol,AbstractString}, indepvars::AbstractVector;
                       model=:fe, twoway=false, cov_type=:cluster, bandwidth=nothing) -> PanelRegModel{T}

Estimate a linear panel regression model.

# Arguments
- `pd::PanelData{T}` — panel data container (created via `PanelData` or `xtset`)
- `depvar::Union{Symbol,AbstractString}` — dependent variable name
- `indepvars::AbstractVector` — independent variable names (`Symbol` or `String`)

# Keyword Arguments
- `model::Symbol` — `:fe`, `:re`, `:fd`, `:between`, `:cre`, `:ab` (Arellano-Bond),
  or `:bb` (Blundell-Bond) (default: `:fe`)
- `collapse::Bool` — collapse GMM instruments (`:ab`/`:bb` only; default `false`)
- `min_lag_endo::Int` / `max_lag_endo::Int` — instrument lag window for endogenous
  regressors (`:ab`/`:bb` only; defaults `2` / `99`)
- `pca_instruments::Bool` / `pca_max_components::Int` — PCA instrument reduction
  (`:ab`/`:bb` only)
- `twoway::Bool` — entity **and** time fixed effects (FE only, default: `false`).
  Equivalent to `absorb=[:entity, :time]`, and computed the same way: by alternating
  projections, which are exact on unbalanced panels too. The additive identity
  `y - ȳᵢ - ȳₜ + ȳ` is the two-way within transformation only when the panel is
  balanced.
- `absorb::Vector{Symbol}` — high-dimensional fixed effects to absorb by alternating
  projections (`model=:fe` only, default: none). Names resolve to panel variables, or
  to the reserved indices `:entity` (`:id`/`:unit`/`:group`), `:time` (`:period`), and
  `:cohort`. `absorb=[:entity]` reproduces one-way FE and `absorb=[:entity, :time]`
  reproduces `twoway=true`, but any number of non-nested dimensions is allowed.
  Mutually exclusive with `twoway`. See [`absorb_fe`](@ref).
- `hdfe_tol::Real` — absorption convergence tolerance (default: `1e-8`)
- `hdfe_maxiter::Int` — maximum alternating-projection iterations (default: `1000`)
- `hdfe_accel::Bool` — Irons-Tuck acceleration of the projection loop (default: `true`)
- `collinearity::Symbol=:omit` — rank-deficiency handling (`:omit` to drop collinear columns or `:error` to throw)
- `drop_singletons::Bool=true` — iteratively drop singleton fixed-effect observations before HDFE absorption (`model=:fe`)
- `cov_type::Symbol` — covariance type: `:ols`, `:cluster` (default), `:twoway`,
  `:driscoll_kraay`, or `:pcse` (Beck-Katz 1995 panel-corrected SE)
- `bandwidth::Union{Nothing,Int}` — Driscoll-Kraay bandwidth (default: auto)
- `pcse_unbalanced::Symbol` — `:pcse` unbalanced handling: `:casewise` (default) or `:pairwise`
- `ar1::Symbol` — Prais-Winsten AR(1) FGLS: `:none` (default), `:common` (one ρ̂),
  or `:panel_specific` (per-unit ρ̂ᵢ). Supported for `model ∈ (:fe, :re, :cre)`.
  Pipeline order: Prais-Winsten transform of `(y, X)` → estimate → covariance
  (`cov_type`, e.g. `:pcse`) on the transformed residuals.

# Returns
`PanelRegModel{T}` with estimated coefficients, variance components, and R-squared variants.

# Examples
```julia
using DataFrames
df = DataFrame(id=repeat(1:50, inner=20), t=repeat(1:20, 50),
               x1=randn(1000), x2=randn(1000))
df.y = repeat(randn(50), inner=20) .+ 1.5 .* df.x1 .- 0.8 .* df.x2 .+ 0.5 .* randn(1000)
df.region = Float64.(rand(1:6, 1000))
pd = xtset(df, :id, :t)
m_fe = estimate_panel_reg(pd, :y, [:x1, :x2])
m_re = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:re)
m_fd = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:fd)
m_be = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:between)
m_cre = estimate_panel_reg(pd, :y, [:x1, :x2]; model=:cre)

# High-dimensional fixed effects (entity × time × region), no dummies formed
m_hdfe = estimate_panel_reg(pd, :y, [:x1, :x2]; absorb=[:entity, :time, :region])
```

# References
- Baltagi, B. H. (2021). *Econometric Analysis of Panel Data*. 6th ed. Springer.
- Wooldridge, J. M. (2010). *Econometric Analysis of Cross Section and Panel Data*. 2nd ed. MIT Press.
- Swamy, P. A. V. B. & Arora, S. S. (1972). *Econometrica* 40(2), 311-323.
- Mundlak, Y. (1978). *Econometrica* 46(1), 69-85.
- Guimarães, P. & Portugal, P. (2010). *The Stata Journal* 10(4), 628-649.
- Correia, S. (2016). *A Feasible Estimator for Linear Models with Multi-Way Fixed Effects*.
"""
function estimate_panel_reg(pd::PanelData{T}, depvar::Union{Symbol,AbstractString},
                            indepvars::AbstractVector;
                            model::Symbol=:fe, twoway::Bool=false,
                            absorb::AbstractVector=Symbol[],
                            hdfe_tol::Real=1e-8, hdfe_maxiter::Int=1000,
                            hdfe_accel::Bool=true,
                            collinearity::Symbol=:omit,
                            drop_singletons::Bool=true,
                            cov_type::Symbol=:cluster,
                            bandwidth::Union{Nothing,Int}=nothing,
                            pcse_unbalanced::Symbol=:casewise,
                            ar1::Symbol=:none,
                            # Instrument-proliferation controls (model=:ab / :bb only)
                            collapse::Bool=false,
                            min_lag_endo::Int=2,
                            max_lag_endo::Int=99,
                            pca_instruments::Bool=false,
                            pca_max_components::Int=0) where {T<:AbstractFloat}
    dep_sym = Symbol(depvar)
    indep_syms = Symbol[Symbol(v) for v in indepvars]
    absorb_syms = Symbol[Symbol(a) for a in absorb]
    model in (:fe, :re, :fd, :between, :cre, :ab, :bb) ||
        throw(ArgumentError("model must be :fe, :re, :fd, :between, :cre, :ab, or :bb; got :$model"))
    collinearity in (:omit, :error) ||
        throw(ArgumentError("estimate_panel_reg: collinearity must be :omit or :error, got :$collinearity."))
    if !isempty(absorb_syms)
        model === :fe || throw(ArgumentError(
            "absorb= is supported only for model=:fe (the within estimator); got :$model"))
        twoway && throw(ArgumentError(
            "absorb= and twoway=true are mutually exclusive — pass absorb=[:entity, :time] " *
            "to absorb entity and time fixed effects"))
        length(unique(absorb_syms)) == length(absorb_syms) || throw(ArgumentError(
            "absorb contains duplicate dimensions: $absorb_syms"))
    elseif twoway && model !== :fe
        throw(ArgumentError(
            "twoway=true is supported only for model=:fe; got :$model"))
    end
    cov_type in (:ols, :cluster, :twoway, :driscoll_kraay, :pcse) ||
        throw(ArgumentError("cov_type must be :ols, :cluster, :twoway, :driscoll_kraay, or :pcse; got :$cov_type"))
    if model in (:ab, :bb) && cov_type != :cluster
        @warn "Dynamic panel GMM (:$model) uses Windmeijer-corrected cluster-robust GMM standard errors; requested cov_type=:$cov_type is ignored."
    end
    pcse_unbalanced in (:casewise, :pairwise) ||
        throw(ArgumentError("pcse_unbalanced must be :casewise or :pairwise; got :$pcse_unbalanced"))
    ar1 in (:none, :common, :panel_specific) ||
        throw(ArgumentError("ar1 must be :none, :common, or :panel_specific; got :$ar1"))

    # ---- Extract data columns ----
    y_idx = findfirst(==(String(dep_sym)), pd.varnames)
    y_idx === nothing && throw(ArgumentError("Variable :$dep_sym not found in panel data. Available: $(pd.varnames)"))

    x_idxs = Int[]
    for v in indep_syms
        idx = findfirst(==(String(v)), pd.varnames)
        idx === nothing && throw(ArgumentError("Variable :$v not found in panel data. Available: $(pd.varnames)"))
        push!(x_idxs, idx)
    end

    # ---- Automatic listwise NaN exclusion (#980) ----
    pd, _ = _panel_listwise_filter(pd, vcat([y_idx], x_idxs); caller="estimate_panel_reg")

    y = pd.data[:, y_idx]
    X = pd.data[:, x_idxs]
    n = length(y)
    k = length(indep_syms)

    groups = pd.group_id
    time_ids = pd.time_id
    unique_groups = sort(unique(groups))
    unique_times = sort(unique(time_ids))
    N = length(unique_groups)
    n_times = length(unique_times)

    # ---- Prais-Winsten AR(1) FGLS pre-transform (EV-25) ----
    # Order: estimate ρ̂ from first-pass within residuals → quasi-difference (y, X)
    # per unit (first obs weighted by √(1-ρ̂²)) → construct exact transformed entity-FE
    # weight vector d_pw ([√(1-ρ²), 1-ρ, ..., 1-ρ]) so FE/RE/CRE project out d_pw
    # orthogonally (Baltagi & Wu 1999) → apply requested cov_type to transformed residuals.
    ar1_rho = nothing
    d_pw = nothing
    X_orig = X
    if ar1 != :none
        model in (:fe, :re, :cre) || throw(ArgumentError(
            "ar1=:$ar1 (Prais-Winsten) is supported only for model=:fe, :re, or :cre; got :$model"))
        resid0 = if model == :fe && (twoway || !isempty(absorb_syms))
            dims0 = isempty(absorb_syms) ? [:entity, :time] : absorb_syms
            fe_ids0 = AbstractVector[_hdfe_dimension(pd, d) for d in dims0]
            ab0 = absorb_fe(y, X, fe_ids0; tol=hdfe_tol, max_iter=hdfe_maxiter,
                            accel=hdfe_accel, drop_singletons=false)
            XtXinv0 = robust_inv(ab0.X' * ab0.X; silent=true)
            beta0 = XtXinv0 * (ab0.X' * ab0.y)
            ab0.y .- ab0.X * beta0
        else
            _panel_first_pass_resid(y, X, groups, unique_groups)
        end
        y, X, ar1_rho = _prais_winsten_transform(y, X, groups, time_ids, resid0; ar1=ar1)
        d_pw = _prais_winsten_fe_weights(groups, time_ids, unique_groups, ar1_rho)
    end

    # Dispatch to specific estimator.
    # `twoway=true` routes through the SAME alternating-projections path as
    # `absorb=[:entity, :time]`. The additive identity y - ȳᵢ - ȳₜ + ȳ that the
    # dedicated two-way branch applies is the two-way within transformation only
    # on a BALANCED panel; on an unbalanced one it is simply a different (biased)
    # estimator. Sharing the path means one estimator with one set of numbers.
    if model == :fe && (!isempty(absorb_syms) || twoway)
        dims = isempty(absorb_syms) ? [:entity, :time] : absorb_syms
        return _estimate_fe_hdfe(pd, y, X, groups, time_ids, unique_groups,
                                 N, n, k, indep_syms, dims, cov_type, bandwidth,
                                 hdfe_tol, hdfe_maxiter, hdfe_accel;
                                 pcse_unbalanced=pcse_unbalanced, ar1_rho=ar1_rho,
                                 d_pw=d_pw, twoway=twoway, collinearity=collinearity,
                                 drop_singletons=drop_singletons,
                                 depvar_name=string(dep_sym))
    elseif model == :fe
        return _estimate_fe(pd, y, X, groups, time_ids, unique_groups, unique_times,
                            N, n_times, n, k, indep_syms, twoway, cov_type, bandwidth;
                            pcse_unbalanced=pcse_unbalanced, ar1_rho=ar1_rho,
                            d_pw=d_pw, collinearity=collinearity, depvar_name=string(dep_sym))
    elseif model == :re
        return _estimate_re(pd, y, X, groups, time_ids, unique_groups, unique_times,
                            N, n_times, n, k, indep_syms, cov_type, bandwidth;
                            pcse_unbalanced=pcse_unbalanced, ar1_rho=ar1_rho,
                            d_pw=d_pw, collinearity=collinearity, depvar_name=string(dep_sym))
    elseif model == :fd
        return _estimate_fd(pd, y, X, groups, time_ids, unique_groups,
                            N, n, k, indep_syms, cov_type, bandwidth;
                            pcse_unbalanced=pcse_unbalanced,
                            collinearity=collinearity, depvar_name=string(dep_sym))
    elseif model == :between
        return _estimate_between(pd, y, X, groups, time_ids, unique_groups,
                                  N, n, k, indep_syms, cov_type, bandwidth;
                                  collinearity=collinearity, depvar_name=string(dep_sym))
    elseif model == :cre
        return _estimate_cre(pd, y, X, groups, time_ids, unique_groups, unique_times,
                             N, n_times, n, k, indep_syms, cov_type, bandwidth;
                             pcse_unbalanced=pcse_unbalanced, ar1_rho=ar1_rho,
                             d_pw=d_pw, X_orig=X_orig,
                             collinearity=collinearity, depvar_name=string(dep_sym))
    elseif model == :ab
        return _estimate_ab(pd, dep_sym, indep_syms, n, N, k;
                            collapse=collapse, min_lag_endo=min_lag_endo,
                            max_lag_endo=max_lag_endo,
                            pca_instruments=pca_instruments,
                            pca_max_components=pca_max_components)
    elseif model == :bb
        return _estimate_bb(pd, dep_sym, indep_syms, n, N, k;
                            collapse=collapse, min_lag_endo=min_lag_endo,
                            max_lag_endo=max_lag_endo,
                            pca_instruments=pca_instruments,
                            pca_max_components=pca_max_components)
    end
end

# =============================================================================
# Fixed Effects (Within) Estimation
# =============================================================================

# NOTE: `estimate_xtreg` no longer routes `twoway=true` here — it goes through
# `_estimate_fe_hdfe`, whose alternating projections are exact on unbalanced panels
# as well. The `twoway` branch below is retained because it is correct on balanced
# panels and is exercised directly by the `_twoway_demean!` unit tests, but it is
# not reachable from the public API.
function _solve_with_intercept_collinearity(X_c::Matrix{T}, y_vec::Vector{T},
                                            slope_names::Vector{String},
                                            collinearity::Symbol;
                                            caller::AbstractString="estimate_xtreg") where {T}
    k_full = size(X_c, 2)
    names_c = vcat(["(Intercept)"], slope_names)
    keep_mask, omit_names, cond_est = _resolve_collinearity(X_c, names_c, collinearity; caller=caller)
    keep_idx = findall(keep_mask)
    isempty(keep_idx) && throw(SingularSystemError(
        "$caller: all regressors are zero or linearly dependent.";
        cond=cond_est, collinear_vars=omit_names))
    X_red = X_c[:, keep_idx]
    XtXinv_red = Matrix{T}(robust_inv(X_red' * X_red))
    beta_red = XtXinv_red * (X_red' * y_vec)
    beta_full = zeros(T, k_full)
    beta_full[keep_idx] .= beta_red
    omitted_slopes = collect(.!keep_mask[2:end])
    return beta_full, XtXinv_red, keep_idx, X_red, omitted_slopes
end

function _estimate_fe(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                      groups::Vector{Int}, time_ids::Vector{Int},
                      unique_groups::Vector{Int}, unique_times::Vector{Int},
                      N::Int, n_times::Int, n::Int, k::Int,
                      indepvars::Vector{Symbol}, twoway::Bool,
                      cov_type::Symbol, bandwidth;
                      pcse_unbalanced::Symbol=:casewise, ar1_rho=nothing,
                      d_pw::Union{Nothing,Vector{T}}=nothing,
                      collinearity::Symbol=:omit, depvar_name::String="y") where {T}

    n > k + N || throw(ArgumentError("Need more observations than parameters (n=$n, k=$k, N=$N)"))

    # ---- Within-transformation (exact FWL projection onto (d_pw)^⊥ under Prais-Winsten) ----
    if twoway
        y_dm = similar(y)
        X_dm = similar(X)
        _twoway_demean!(y_dm, X_dm, y, X, groups, time_ids,
                        unique_groups, unique_times)
    elseif d_pw !== nothing
        y_dm, y_group_means = _weighted_within_demean(y, d_pw, groups, unique_groups)
        X_dm, X_group_means = _weighted_within_demean_matrix(X, d_pw, groups, unique_groups)
    else
        y_dm, y_group_means = _within_demean(y, groups, unique_groups)
        X_dm, X_group_means = _within_demean_matrix(X, groups, unique_groups)
    end

    # ---- OLS on demeaned kept columns (no intercept) ----
    vn = [String(v) for v in indepvars]
    keep_mask, omit_names, cond_est = _resolve_collinearity(X_dm, vn, collinearity;
                                                            caller="estimate_xtreg")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_xtreg: all regressors are zero or collinear with fixed effects after within-demeaning.";
        cond=cond_est, collinear_vars=omit_names))
    X_dm_red = X_dm[:, keep_idx]
    XtX = X_dm_red' * X_dm_red
    XtXinv_red = robust_inv(XtX)
    beta_red = XtXinv_red * (X_dm_red' * y_dm)
    beta = zeros(T, k)
    beta[keep_idx] .= beta_red
    omitted = collect(.!keep_mask)

    # ---- Residuals (from demeaned regression) ----
    resid_dm = y_dm .- X_dm_red * beta_red

    # ---- Recover entity fixed effects ----
    # alpha_i = y_bar_i - x_bar_i' * beta
    group_effects = zeros(T, N)
    if !twoway
        for (j, g) in enumerate(unique_groups)
            group_effects[j] = y_group_means[g] - dot(X_group_means[g], beta)
        end
    else
        # For two-way FE, recover from original data
        gmap = _group_index_map(groups)
        for (j, g) in enumerate(unique_groups)
            idx = gmap[g]
            ym = mean(@view y[idx])
            xm = vec(mean(@view(X[idx, :]); dims=1))
            group_effects[j] = ym - dot(xm, beta)
        end
    end

    # ---- Full residuals (original / PW-transformed scale) ----
    fitted_full = similar(y)
    resid_full = similar(y)
    for i in 1:n
        g = groups[i]
        g_idx = searchsortedfirst(unique_groups, g)
        w_i = d_pw === nothing ? one(T) : d_pw[i]
        fitted_full[i] = dot(@view(X[i, :]), beta) + w_i * group_effects[g_idx]
        resid_full[i] = y[i] - fitted_full[i]
    end

    # ---- R-squared variants ----
    # Within R^2: 1 - SSR_within / TSS_within
    ssr_within = dot(resid_dm, resid_dm)
    tss_within = dot(y_dm, y_dm)
    tss_within = max(tss_within, T(1e-300))
    r2_within = one(T) - ssr_within / tss_within

    # Between/Overall R² use the regressor prediction xb = X·β̂ (standard fixed/between-effects convention),
    # EXCLUDING the entity fixed effect α_i — otherwise mean(fitted_full)=ȳᵢ and the
    # group-mean fit is trivially perfect (=1). (B3/T172)
    xb = X * beta
    y_bar_g = zeros(T, N)
    xb_bar_g = zeros(T, N)
    gmap = _group_index_map(groups)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        y_bar_g[j] = mean(@view y[idx])
        xb_bar_g[j] = mean(@view xb[idx])
    end
    r2_between = if std(y_bar_g) > T(1e-10) && std(xb_bar_g) > T(1e-10)
        cor(y_bar_g, xb_bar_g)^2
    else
        zero(T)
    end

    # Overall R^2: corr(y_it, x_it'β̂)^2 — same regressor-prediction convention.
    r2_overall = if std(y) > T(1e-10) && std(xb) > T(1e-10)
        cor(y, xb)^2
    else
        zero(T)
    end

    # ---- Variance components ----
    # sigma_e^2 = SSR / (NT - N - K)  [or NT - N - K - n_times + 1 for twoway]
    dof_fe = twoway ? n - N - k_eff - n_times + 1 : n - N - k_eff
    dof_fe = max(dof_fe, 1)
    sigma_e2 = ssr_within / T(dof_fe)
    sigma_e = sqrt(sigma_e2)

    # sigma_u^2 from between variation of group effects
    mean_alpha = mean(group_effects)
    sigma_u2 = var(group_effects; corrected=true)
    sigma_u = sqrt(max(sigma_u2, zero(T)))

    # rho = sigma_u^2 / (sigma_u^2 + sigma_e^2)
    total_var = sigma_u2 + sigma_e2
    rho = total_var > zero(T) ? sigma_u2 / total_var : zero(T)

    # ---- F-test for joint significance ----
    n_abs_ols = twoway ? (N + n_times - 1) : N
    n_abs_ent = twoway ? max(n_times - 1, 0) : 0
    n_abs_time = twoway ? max(N - 1, 0) : N
    vcov_red = _panel_vcov(X_dm_red, resid_dm, XtXinv_red, groups, time_ids, cov_type;
                           bandwidth=bandwidth,
                           n_absorbed=n_abs_ent,
                           n_absorbed_time=n_abs_time,
                           n_absorbed_inter=n_abs_ols,
                           n_absorbed_ols=n_abs_ols,
                           pcse_unbalanced=pcse_unbalanced)
    vcov_mat = zeros(T, k, k)
    vcov_mat[keep_idx, keep_idx] .= vcov_red

    f_stat = try
        T(dot(beta_red, robust_inv(vcov_red) * beta_red) / k_eff)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        zero(T)
    end
    f_pval = if f_stat > zero(T) && isfinite(f_stat)
        df2 = cov_type == :ols ? dof_fe : max(N - 1, 1)
        df2 > 0 ? T(ccdf(FDist(k_eff, df2), f_stat)) : one(T)
    else
        one(T)
    end

    # ---- Log-likelihood, AIC, BIC (include absorbed FE count matching StatsAPI.dof) ----
    sigma2_ml = ssr_within / T(n)
    loglik = -T(n) / 2 * log(T(2) * T(pi)) - T(n) / 2 * log(max(sigma2_ml, T(1e-300))) - T(n) / 2
    k_aic = k_eff + n_abs_ols
    aic_val = -2 * loglik + 2 * T(k_aic)
    bic_val = -2 * loglik + log(T(n)) * T(k_aic)

    # ---- Average periods per group ----
    n_periods_avg = T(n) / T(N)

    PanelRegModel{T}(
        beta, vcov_mat, resid_full, fitted_full, y, X,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        nothing,  # theta (RE only)
        f_stat, f_pval,
        loglik, aic_val, bic_val,
        vn, :fe, twoway, cov_type,
        n, N, n_periods_avg,
        group_effects, pd, nothing, ar1_rho, nothing, omitted, depvar_name
    )
end

# =============================================================================
# High-Dimensional Fixed Effects (T272, #371)
# =============================================================================

"""
    _estimate_fe_hdfe(pd, y, X, ..., absorb, cov_type, bandwidth, tol, maxiter, accel)

Within estimator with `absorb` fixed-effect dimensions removed by alternating
projections ([`absorb_fe`](@ref)) instead of an explicit within transformation.

OLS on the absorbed data is the within-all-FE estimator; the only additional work
is the degrees-of-freedom accounting, which uses the exact rank of the dummy
design (connected components for two dimensions) and charges the cluster-robust
correction only for dimensions **not** nested within the clustering variable.
"""
# Exact Prais-Winsten transform of non-entity FE dummy columns:
# at each unit's first / post-gap observation, scale dummy indicator by √(1-ρᵢ²);
# at consecutive observations (t == t_prev + dt), emit 1[dim_it] - ρᵢ 1[dim_{i,t-dt}].
# Combined with entity-weighted within demeaning (d_pw) and Householder pivoted-QR FWL
# projection, this yields exact multi-way FE-AR(1) GLS without unweighted-dummy bias.
function _prais_winsten_absorb_fe(y::Vector{T}, X::Matrix{T},
                                  fe_ids::Vector{AbstractVector},
                                  absorb::Vector{Symbol},
                                  groups::Vector{Int}, time_ids::Vector{Int},
                                  unique_groups::Vector{Int},
                                  d_pw::Vector{T},
                                  ar1_rho::Union{T,AbstractVector{T}},
                                  drop_singletons::Bool) where {T<:AbstractFloat}
    n = length(y)
    D = length(fe_ids)
    codes_full = Vector{Vector{Int}}(undef, D)
    levels_full = Vector{Int}(undef, D)
    for d in 1:D
        cd, Gd = _hdfe_codes(fe_ids[d])
        codes_full[d] = cd
        levels_full[d] = Gd
    end

    has_entity = any(d -> d in (:entity, :id, :unit, :group), absorb)
    non_entity_idx = Int[d for d in 1:D if !(absorb[d] in (:entity, :id, :unit, :group))]
    drop_first = Bool[has_entity || pos > 1 for pos in eachindex(non_entity_idx)]
    col_counts = Int[max(levels_full[d] - Int(drop_first[pos]), 0)
                     for (pos, d) in enumerate(non_entity_idx)]
    total_cols = sum(col_counts; init=0)
    total_cols <= 2000 || throw(ArgumentError(
        "estimate_panel_reg: ar1 != :none with $total_cols non-entity fixed-effect levels " *
        "exceeds the dense Prais-Winsten GLS limit (2000)."))

    D_pw = zeros(T, n, total_cols)
    if total_cols > 0
        gmap = _group_index_map(groups)
        dt = _panel_time_step(sort(unique(time_ids)))
        col_offsets = Vector{Int}(undef, length(non_entity_idx))
        off = 0
        for pos in eachindex(non_entity_idx)
            col_offsets[pos] = off
            off += col_counts[pos]
        end
        for (gi, g) in enumerate(unique_groups)
            r = ar1_rho isa AbstractVector ? ar1_rho[gi] : ar1_rho
            w1 = sqrt(max(one(T) - r^2, zero(T)))
            idx = gmap[g]
            perm = sortperm(@view time_ids[idx])
            is = idx[perm]
            ts = time_ids[idx][perm]
            @inbounds for (pos, d) in enumerate(non_entity_idx)
                cd = codes_full[d]
                skip1 = Int(drop_first[pos])
                coff = col_offsets[pos]
                c1 = cd[is[1]] - skip1
                c1 >= 1 && (D_pw[is[1], coff + c1] += w1)
                for j in 2:length(is)
                    c_cur = cd[is[j]] - skip1
                    if ts[j] == ts[j - 1] + dt
                        c_cur >= 1 && (D_pw[is[j], coff + c_cur] += one(T))
                        c_prev = cd[is[j - 1]] - skip1
                        c_prev >= 1 && (D_pw[is[j], coff + c_prev] -= r)
                    else
                        c_cur >= 1 && (D_pw[is[j], coff + c_cur] += w1)
                    end
                end
            end
        end
    end

    # Singleton handling mirroring `absorb_fe`
    keep_obs = fill(true, n)
    codes_use = codes_full
    levels_use = levels_full
    n_dropped = 0
    if drop_singletons
        changed = true
        while changed
            changed = false
            for d in 1:D
                cd = codes_use[d]
                counts = zeros(Int, levels_use[d])
                @inbounds for i in 1:n
                    keep_obs[i] && (counts[cd[i]] += 1)
                end
                @inbounds for i in 1:n
                    if keep_obs[i] && counts[cd[i]] == 1
                        keep_obs[i] = false
                        changed = true
                    end
                end
            end
        end
        n_dropped = count(!, keep_obs)
        n_kept = n - n_dropped
        n_kept == 0 && throw(ArgumentError(
            "absorb_fe: all $n observations belong to singleton fixed-effect groups — " *
            "no within-group variation remains."))
        if n_dropped > 0
            @info "Note: $n_dropped singleton fixed-effect observations dropped (effective sample N = $n_kept)."
            codes_use = Vector{Vector{Int}}(undef, D)
            levels_use = Vector{Int}(undef, D)
            for d in 1:D
                cd_kept, Gd = _hdfe_codes(codes_full[d][keep_obs])
                codes_use[d] = cd_kept
                levels_use[d] = Gd
            end
        end
    else
        for d in 1:D
            levels_use[d] == n && throw(ArgumentError(
                "FE dimension $d has one level per observation ($n levels) — absorbing it " *
                "would remove all variation. Pass a categorical dimension, not a continuous one."))
        end
    end

    y_use = n_dropped == 0 ? y : y[keep_obs]
    X_use = n_dropped == 0 ? X : X[keep_obs, :]
    d_pw_use = n_dropped == 0 ? d_pw : d_pw[keep_obs]
    D_pw_use = n_dropped == 0 ? D_pw : D_pw[keep_obs, :]
    g_use = n_dropped == 0 ? groups : groups[keep_obs]
    ug_use = n_dropped == 0 ? unique_groups : sort(unique(g_use))

    if has_entity
        y_w, _ = _weighted_within_demean(y_use, d_pw_use, g_use, ug_use)
        X_w, _ = _weighted_within_demean_matrix(X_use, d_pw_use, g_use, ug_use)
        W_t = total_cols > 0 ? _weighted_within_demean_matrix(D_pw_use, d_pw_use, g_use, ug_use)[1] : D_pw_use
    else
        y_w, X_w, W_t = y_use, X_use, D_pw_use
    end

    if total_cols > 0
        F = qr(W_t, ColumnNorm())
        R = F.R
        r_max = min(size(R, 1), size(R, 2))
        tol_qr = T(100) * eps(T) * max(size(W_t, 1), size(W_t, 2)) * (r_max > 0 ? abs(R[1, 1]) : zero(T))
        rank_w = (r_max > 0 && abs(R[1, 1]) > zero(T)) ? count(j -> abs(R[j, j]) > tol_qr, 1:r_max) : 0
        if rank_w > 0
            V_w = hcat(y_w, X_w)
            lmul!(F.Q', V_w)
            @inbounds for j in 1:size(V_w, 2), i in 1:rank_w
                V_w[i, j] = zero(T)
            end
            lmul!(F.Q, V_w)
            y_dm = V_w[:, 1]
            X_dm = V_w[:, 2:end]
        else
            y_dm = y_w
            X_dm = X_w
        end
    else
        y_dm = y_w
        X_dm = X_w
    end

    dof = _hdfe_dof(codes_use, levels_use)
    return (y = y_dm,
            X = X_dm,
            n_absorbed = dof.n_absorbed,
            n_levels = levels_use,
            n_components = dof.n_components,
            marginal = dof.marginal,
            converged = true,
            iterations = 1,
            sweeps = 1,
            change = zero(T),
            keep_mask = keep_obs,
            n_singletons_dropped = n_dropped)
end

function _estimate_fe_hdfe(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                           groups::Vector{Int}, time_ids::Vector{Int},
                           unique_groups::Vector{Int},
                           N::Int, n::Int, k::Int,
                           indepvars::Vector{Symbol}, absorb::Vector{Symbol},
                           cov_type::Symbol, bandwidth,
                           hdfe_tol::Real, hdfe_maxiter::Int, hdfe_accel::Bool;
                           pcse_unbalanced::Symbol=:casewise, ar1_rho=nothing,
                           d_pw::Union{Nothing,Vector{T}}=nothing,
                           twoway::Bool=false, collinearity::Symbol=:omit,
                           drop_singletons::Bool=true, depvar_name::String="y") where {T}

    # `AbstractVector[...]`, not `Any[...]`: dimensions come back as `Vector{T}`
    # (data column) or `Vector{Int}` (panel index), and only an element type that
    # is itself `<:AbstractVector` matches `absorb_fe`'s signature.
    fe_ids = AbstractVector[_hdfe_dimension(pd, d) for d in absorb]
    has_non_entity = any(d -> !(d in (:entity, :id, :unit, :group)), absorb)

    ab = if d_pw !== nothing && has_non_entity
        _prais_winsten_absorb_fe(y, X, fe_ids, absorb, groups, time_ids,
                                 unique_groups, d_pw, ar1_rho, drop_singletons)
    else
        dim_weights = if d_pw === nothing
            nothing
        else
            Union{Nothing,Vector{T}}[d in (:entity, :id, :unit, :group) ? d_pw : nothing for d in absorb]
        end
        absorb_fe(y, X, fe_ids; tol=hdfe_tol, max_iter=hdfe_maxiter, accel=hdfe_accel,
                  drop_singletons=drop_singletons, dim_weights=dim_weights)
    end

    if ab.n_singletons_dropped > 0
        pd = _panel_subset_rows(pd, ab.keep_mask)
        y = y[ab.keep_mask]
        X = X[ab.keep_mask, :]
        fe_ids = AbstractVector[f[ab.keep_mask] for f in fe_ids]
        groups = pd.group_id
        time_ids = pd.time_id
        unique_groups = sort(unique(groups))
        N = length(unique_groups)
        n = length(y)
    end

    vn = [String(v) for v in indepvars]
    y_dm, X_dm = ab.y, ab.X
    keep_mask, omit_names, cond_est = _resolve_collinearity(X_dm, vn, collinearity;
                                                            caller="estimate_xtreg")
    keep_idx = findall(keep_mask)
    k_eff = length(keep_idx)
    k_eff == 0 && throw(SingularSystemError(
        "estimate_xtreg: all regressors are zero or collinear with absorbed fixed effects.";
        cond=cond_est, collinear_vars=omit_names))

    n > k_eff + ab.n_absorbed || throw(ArgumentError(
        "Need more observations than parameters (n=$n, k=$k_eff, absorbed FE=$(ab.n_absorbed))"))

    X_dm_red = X_dm[:, keep_idx]

    # ---- OLS on absorbed kept columns (no intercept — absorbed by the first dimension) ----
    XtX = X_dm_red' * X_dm_red
    XtXinv_red = robust_inv(XtX)
    beta_red = XtXinv_red * (X_dm_red' * y_dm)
    beta = zeros(T, k)
    beta[keep_idx] .= beta_red
    omitted = collect(.!keep_mask)
    resid_dm = y_dm .- X_dm_red * beta_red

    # ---- Full fitted values and residuals (including ALL absorbed fixed effects) ----
    # Exact absorbed residual is resid_dm = M(y - X*beta); subtracting it from y yields
    # fitted_full = X*beta + sum_d δ_{d, g_d}, ensuring time/multi-way FEs are excluded
    # from stored residuals (RP-H2).
    xb = X * beta
    resid_full = copy(resid_dm)
    fitted_full = y .- resid_dm
    group_effects = zeros(T, N)
    gmap = _group_index_map(groups)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        group_effects[j] = mean(@view y[idx]) - mean(@view xb[idx])
    end

    # ---- R-squared variants ----
    ssr_within = dot(resid_dm, resid_dm)
    tss_within = max(dot(y_dm, y_dm), T(1e-300))
    r2_within = one(T) - ssr_within / tss_within

    y_bar_g = zeros(T, N)
    xb_bar_g = zeros(T, N)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        y_bar_g[j] = mean(@view y[idx])
        xb_bar_g[j] = mean(@view xb[idx])
    end
    r2_between = if std(y_bar_g) > T(1e-10) && std(xb_bar_g) > T(1e-10)
        cor(y_bar_g, xb_bar_g)^2
    else
        zero(T)
    end
    r2_overall = if std(y) > T(1e-10) && std(xb) > T(1e-10)
        cor(y, xb)^2
    else
        zero(T)
    end

    # ---- Variance components ----
    dof_fe = max(n - ab.n_absorbed - k_eff, 1)
    sigma_e2 = ssr_within / T(dof_fe)
    sigma_e = sqrt(sigma_e2)
    sigma_u2 = var(group_effects; corrected=true)
    sigma_u = sqrt(max(sigma_u2, zero(T)))
    total_var = sigma_u2 + sigma_e2
    rho = total_var > zero(T) ? sigma_u2 / total_var : zero(T)

    # ---- Covariance ----
    # Separate nesting-aware absorbed FE counts for entity, time, and (entity, time)
    # clusters per Correia (2016) / CGM (2011) (B4): dimensions nested in the cluster
    # variable contribute 0, while non-nested dimensions contribute their exact marginal rank.
    n_abs_cluster = _hdfe_cluster_absorbed(fe_ids, ab.marginal, groups)
    n_abs_time = _hdfe_cluster_absorbed(fe_ids, ab.marginal, time_ids)
    n_abs_inter = if cov_type == :twoway
        pair_map = Dict{Tuple{Int,Int},Int}()
        inter_ids = Vector{Int}(undef, n)
        next_pid = 0
        @inbounds for i in 1:n
            key = (groups[i], time_ids[i])
            cid = get(pair_map, key, 0)
            if cid == 0
                next_pid += 1
                pair_map[key] = next_pid
                cid = next_pid
            end
            inter_ids[i] = cid
        end
        _hdfe_cluster_absorbed(fe_ids, ab.marginal, inter_ids)
    else
        ab.n_absorbed
    end
    vcov_red = _panel_vcov(X_dm_red, resid_dm, XtXinv_red, groups, time_ids, cov_type;
                           bandwidth=bandwidth,
                           n_absorbed=n_abs_cluster,
                           n_absorbed_time=n_abs_time,
                           n_absorbed_inter=n_abs_inter,
                           n_absorbed_ols=ab.n_absorbed,
                           pcse_unbalanced=pcse_unbalanced)
    vcov_mat = zeros(T, k, k)
    vcov_mat[keep_idx, keep_idx] .= vcov_red

    f_stat = try
        T(dot(beta_red, robust_inv(vcov_red) * beta_red) / k_eff)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        zero(T)
    end
    f_pval = if f_stat > zero(T) && isfinite(f_stat)
        df2 = cov_type == :ols ? dof_fe : max(N - 1, 1)
        df2 > 0 ? T(ccdf(FDist(k_eff, df2), f_stat)) : one(T)
    else
        one(T)
    end

    sigma2_ml = ssr_within / T(n)
    loglik = -T(n) / 2 * log(T(2) * T(pi)) - T(n) / 2 * log(max(sigma2_ml, T(1e-300))) - T(n) / 2
    k_aic = k_eff + ab.n_absorbed
    aic_val = -2 * loglik + 2 * T(k_aic)
    bic_val = -2 * loglik + log(T(n)) * T(k_aic)

    hdfe_info = (absorb = copy(absorb),
                 n_absorbed = ab.n_absorbed,
                 n_levels = ab.n_levels,
                 n_components = ab.n_components,
                 marginal = ab.marginal,
                 n_absorbed_cluster = n_abs_cluster,
                 converged = ab.converged,
                 iterations = ab.iterations,
                 sweeps = ab.sweeps,
                 change = ab.change,
                 tol = T(hdfe_tol),
                 accel = hdfe_accel,
                 n_singletons_dropped = ab.n_singletons_dropped)

    PanelRegModel{T}(
        beta, vcov_mat, resid_full, fitted_full, y, X,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        nothing,
        f_stat, f_pval,
        loglik, aic_val, bic_val,
        vn, :fe, twoway, cov_type,
        n, N, T(n) / T(N),
        group_effects, pd, nothing, ar1_rho, hdfe_info, omitted, depvar_name
    )
end

# =============================================================================
# Random Effects (GLS) Estimation — Swamy-Arora
# =============================================================================

# Exact multivariate Gaussian GLS log-likelihood for Random Effects / CRE panel models:
#   Ω_i = σ_e² I_{T_i} + σ_u² w_i w_i',  ||w_i||² = g_i  (= T_i when ar1 == :none),
#   log|Ω_i| = (T_i - 1) log(σ_e²) + log(σ_e² + g_i σ_u²),
#   Σ_i r_i' Ω_i⁻¹ r_i = ||resid_qd||² / σ_e².
function _panel_re_gls_loglik(resid_qd::Vector{T}, sigma_e2::T, sigma_u2::T,
                              T_i::Vector{T}, g_i::Vector{T}) where {T<:AbstractFloat}
    n = length(resid_qd)
    s_e2 = max(sigma_e2, T(1e-300))
    s_u2 = max(sigma_u2, zero(T))
    log_s_e2 = log(s_e2)
    log_det = zero(T)
    @inbounds for j in eachindex(T_i)
        log_det += (T_i[j] - one(T)) * log_s_e2 + log(max(s_e2 + g_i[j] * s_u2, T(1e-300)))
    end
    quad = dot(resid_qd, resid_qd) / s_e2
    return -T(n) / 2 * log(T(2) * T(pi)) - log_det / 2 - quad / 2
end

function _estimate_re(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                      groups::Vector{Int}, time_ids::Vector{Int},
                      unique_groups::Vector{Int}, unique_times::Vector{Int},
                      N::Int, n_times::Int, n::Int, k::Int,
                      indepvars::Vector{Symbol},
                      cov_type::Symbol, bandwidth;
                      pcse_unbalanced::Symbol=:casewise, ar1_rho=nothing,
                      d_pw::Union{Nothing,Vector{T}}=nothing,
                      collinearity::Symbol=:omit, depvar_name::String="y") where {T}

    n > k + 1 || throw(ArgumentError(
        "estimate_panel_reg (:re): need more observations than parameters (n=$n, k=$k + intercept)"))
    n > N || throw(ArgumentError(
        "estimate_panel_reg (:re): need n > N to identify within-group variance σ_e² (n=$n, N=$N)"))

    w_vec = d_pw === nothing ? ones(T, n) : d_pw

    # Step 1: Run FE internally to get sigma_e^2 (weighted FWL projection under PW AR(1))
    if d_pw !== nothing
        y_dm, y_group_means = _weighted_within_demean(y, w_vec, groups, unique_groups)
        X_dm, X_group_means = _weighted_within_demean_matrix(X, w_vec, groups, unique_groups)
    else
        y_dm, y_group_means = _within_demean(y, groups, unique_groups)
        X_dm, X_group_means = _within_demean_matrix(X, groups, unique_groups)
    end

    # Prune zero-within-variance (time-invariant) columns before FE inversion & DoF count
    tv_cols = Int[p for p in 1:k if norm(@view X_dm[:, p]) > T(1e-12) * max(norm(@view X[:, p]), one(T))]
    k_tv = length(tv_cols)
    if k_tv > 0
        X_dm_tv = @view X_dm[:, tv_cols]
        XtX_fe = X_dm_tv' * X_dm_tv
        XtXinv_fe = robust_inv(XtX_fe)
        beta_fe = XtXinv_fe * (X_dm_tv' * y_dm)
        resid_fe = y_dm .- X_dm_tv * beta_fe
    else
        resid_fe = y_dm
    end
    ssr_fe = dot(resid_fe, resid_fe)
    dof_fe = max(n - N - k_tv, 1)
    sigma_e2 = ssr_fe / T(dof_fe)

    # Step 2: Run Between internally to get sigma_between^2
    _, sigma2_between, y_bar, X_bar, _, _, _ = if d_pw !== nothing
        _weighted_between_regression(y, X, w_vec, groups, unique_groups)
    else
        _between_regression(y, X, groups, unique_groups)
    end

    # Step 3: Swamy-Arora / Baltagi-Wu variance components
    # g_i = ||d_i^*||^2 (equals T_i when ar1 == :none)
    gmap = _group_index_map(groups)
    T_i = zeros(T, N)
    g_i = zeros(T, N)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        T_i[j] = T(length(idx))
        g_i[j] = d_pw === nothing ? T_i[j] : dot(@view(w_vec[idx]), @view(w_vec[idx]))
    end
    g_bar_harmonic = T(N) / sum(one(T) ./ max.(g_i, eps(T)))

    # sigma_u^2 = max(sigma2_between - sigma_e2 / g_bar_harmonic, 0)
    sigma_u2 = max(sigma2_between - sigma_e2 / g_bar_harmonic, zero(T))

    # Step 4: Compute theta (quasi-demeaning parameter)
    # theta_i = 1 - sqrt(sigma_e2 / (g_i * sigma_u2 + sigma_e2))
    theta_vec = zeros(T, N)
    for j in 1:N
        denom = g_i[j] * sigma_u2 + sigma_e2
        if denom > zero(T)
            theta_vec[j] = one(T) - sqrt(sigma_e2 / denom)
        end
    end

    # Use average theta for display
    theta_avg = mean(theta_vec)

    # Step 5: Quasi-demean y, X, AND the intercept column:
    # ỹᵢₜ = yᵢₜ - θᵢ ȳᵢ wᵢₜ, X̃ᵢₜ = Xᵢₜ - θᵢ X̄ᵢ wᵢₜ, c̃ᵢₜ = (1 - θᵢ) wᵢₜ
    # (RP-C1: intercept MUST be quasi-demeaned as (1 - θᵢ), never untransformed 1.0)
    y_qd = copy(y)
    X_qd = copy(X)
    c_qd = Vector{T}(undef, n)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        th = theta_vec[j]
        one_m_th = one(T) - th
        ym = y_group_means[g]
        xm = X_group_means[g]
        for i in idx
            wi = w_vec[i]
            c_qd[i] = one_m_th * wi
            y_qd[i] = y[i] - th * ym * wi
            for p in 1:k
                X_qd[i, p] = X[i, p] - th * xm[p] * wi
            end
        end
    end

    # Step 6: OLS on quasi-demeaned data WITH quasi-demeaned intercept (1 - θᵢ) wᵢₜ
    vn = [String(v) for v in indepvars]
    X_qd_c = hcat(c_qd, X_qd)
    beta_full, XtXinv_red, keep_idx, X_qd_red, omitted = _solve_with_intercept_collinearity(
        X_qd_c, y_qd, vn, collinearity; caller="estimate_xtreg")
    k_eff_full = length(keep_idx)
    keep_slopes = findall(.!omitted)
    k_eff = length(keep_slopes)

    # Separate intercept and slopes (beta_full[1] is directly α̂ on original scale!)
    intercept = beta_full[1]
    beta = beta_full[2:end]

    # ---- Fitted values and residuals (on original / PW-transformed data) ----
    fitted_full = X * beta .+ intercept .* w_vec
    resid_full = y .- fitted_full

    # Residuals for covariance estimation (quasi-demeaned)
    resid_qd = y_qd .- X_qd_c * beta_full

    # ---- R-squared variants ----
    r2_within, r2_between, r2_overall = _panel_r2(y, fitted_full, groups, unique_groups)

    # ---- Variance components for display ----
    sigma_e = sqrt(sigma_e2)
    sigma_u = sqrt(sigma_u2)
    total_var = sigma_u2 + sigma_e2
    rho = total_var > zero(T) ? sigma_u2 / total_var : zero(T)

    # ---- Covariance matrix ----
    vcov_red = _panel_vcov(X_qd_red, resid_qd, XtXinv_red, groups, time_ids, cov_type;
                           bandwidth=bandwidth, pcse_unbalanced=pcse_unbalanced)
    vcov_full = zeros(T, k + 1, k + 1)
    vcov_full[keep_idx, keep_idx] .= vcov_red
    vcov_mat = vcov_full[2:end, 2:end]

    # ---- F-test for joint significance (non-omitted slopes) ----
    f_stat = if k_eff == 0
        zero(T)
    else
        try
            T(dot(beta[keep_slopes], robust_inv(vcov_mat[keep_slopes, keep_slopes]) * beta[keep_slopes]) / k_eff)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            zero(T)
        end
    end
    f_pval = if f_stat > zero(T) && isfinite(f_stat) && k_eff > 0
        df2 = cov_type == :ols ? max(n - k_eff_full, 1) : max(N - 1, 1)
        df2 > 0 ? T(ccdf(FDist(k_eff, df2), f_stat)) : one(T)
    else
        one(T)
    end

    # ---- Log-likelihood, AIC, BIC (exact RE GLS multivariate Gaussian likelihood, D5) ----
    loglik = _panel_re_gls_loglik(resid_qd, sigma_e2, sigma_u2, T_i, g_i)
    k_aic = k_eff + 1
    aic_val = -2 * loglik + 2 * T(k_aic)
    bic_val = -2 * loglik + log(T(n)) * T(k_aic)

    n_periods_avg = T(n) / T(N)

    PanelRegModel{T}(
        beta, vcov_mat, resid_full, fitted_full, y, X,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        theta_avg,
        f_stat, f_pval,
        loglik, aic_val, bic_val,
        vn, :re, false, cov_type,
        n, N, n_periods_avg,
        nothing, pd, nothing, ar1_rho, nothing, omitted, depvar_name
    )
end

# =============================================================================
# First Differences Estimation
# =============================================================================

function _estimate_fd(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                      groups::Vector{Int}, time_ids::Vector{Int},
                      unique_groups::Vector{Int},
                      N::Int, n::Int, k::Int,
                      indepvars::Vector{Symbol},
                      cov_type::Symbol, bandwidth;
                      pcse_unbalanced::Symbol=:casewise,
                      collinearity::Symbol=:omit, depvar_name::String="y") where {T}

    # Compute first differences within each group
    # Only difference consecutive time periods (handle gaps)
    dy_list = Vector{T}()
    dX_list = Vector{Vector{T}}()
    dgroups = Int[]
    dtimes = Int[]

    gmap = _group_index_map(groups)
    dt = _panel_time_step(sort(unique(time_ids)))
    for g in unique_groups
        idx = gmap[g]
        # Sort by time within group
        t_g = time_ids[idx]
        perm = sortperm(t_g)
        idx_sorted = idx[perm]
        t_sorted = t_g[perm]

        for j in 2:length(idx_sorted)
            # Only difference if consecutive on the panel time grid
            if t_sorted[j] == t_sorted[j-1] + dt
                push!(dy_list, y[idx_sorted[j]] - y[idx_sorted[j-1]])
                dx = Vector{T}(undef, k)
                for p in 1:k
                    dx[p] = X[idx_sorted[j], p] - X[idx_sorted[j-1], p]
                end
                push!(dX_list, dx)
                push!(dgroups, g)
                push!(dtimes, t_sorted[j])
            end
        end
    end

    n_fd = length(dy_list)
    n_fd > k + 1 || throw(ArgumentError("Too few observations after first differencing (n_fd=$n_fd, k=$k)"))

    dy = Vector{T}(dy_list)
    dX = zeros(T, n_fd, k)
    for i in 1:n_fd
        dX[i, :] .= dX_list[i]
    end

    # OLS on (Δy, ΔX) WITH intercept (captures trend)
    vn = [String(v) for v in indepvars]
    dX_c = hcat(ones(T, n_fd), dX)
    beta_full, XtXinv_red, keep_idx, dX_red, omitted = _solve_with_intercept_collinearity(
        dX_c, dy, vn, collinearity; caller="estimate_xtreg")
    k_eff_full = length(keep_idx)
    keep_slopes = findall(.!omitted)
    k_eff = length(keep_slopes)

    intercept = beta_full[1]
    beta = beta_full[2:end]

    resid_fd = dy .- dX_c * beta_full

    # Fitted and residuals on original scale (using first-differenced data)
    fitted_fd = dX_c * beta_full

    # ---- R-squared ----
    ssr = dot(resid_fd, resid_fd)
    tss = dot(dy .- mean(dy), dy .- mean(dy))
    tss = max(tss, T(1e-300))
    r2_within = one(T) - ssr / tss

    # Between and overall R² don't apply cleanly to FD; use correlations
    N_fd = length(unique(dgroups))
    unique_dgroups = sort(unique(dgroups))

    y_bar_g = zeros(T, N_fd)
    yhat_bar_g = zeros(T, N_fd)
    dmap = _group_index_map(dgroups)
    for (j, g) in enumerate(unique_dgroups)
        idx = dmap[g]
        y_bar_g[j] = mean(@view dy[idx])
        yhat_bar_g[j] = mean(@view fitted_fd[idx])
    end
    r2_between = if std(y_bar_g) > T(1e-10) && std(yhat_bar_g) > T(1e-10)
        cor(y_bar_g, yhat_bar_g)^2
    else
        zero(T)
    end
    r2_overall = if std(dy) > T(1e-10) && std(fitted_fd) > T(1e-10)
        cor(dy, fitted_fd)^2
    else
        zero(T)
    end

    # ---- Variance components ----
    sigma_e2 = ssr / T(max(n_fd - k_eff_full, 1))
    sigma_e = sqrt(sigma_e2)
    sigma_u = zero(T)
    rho = zero(T)

    # ---- Covariance ----
    vcov_red = _panel_vcov(dX_red, resid_fd, XtXinv_red, dgroups, dtimes, cov_type;
                           bandwidth=bandwidth, pcse_unbalanced=pcse_unbalanced)
    vcov_full = zeros(T, k + 1, k + 1)
    vcov_full[keep_idx, keep_idx] .= vcov_red
    vcov_mat = vcov_full[2:end, 2:end]

    # ---- F-test ----
    f_stat = if k_eff == 0
        zero(T)
    else
        try
            T(dot(beta[keep_slopes], robust_inv(vcov_mat[keep_slopes, keep_slopes]) * beta[keep_slopes]) / k_eff)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            zero(T)
        end
    end
    f_pval = if f_stat > zero(T) && isfinite(f_stat) && k_eff > 0
        df2 = cov_type == :ols ? max(n_fd - k_eff_full, 1) : (N_fd - 1)
        df2 > 0 ? T(ccdf(FDist(k_eff, df2), f_stat)) : one(T)
    else
        one(T)
    end

    # ---- Log-likelihood, AIC, BIC ----
    sigma2_ml = ssr / T(n_fd)
    loglik = -T(n_fd) / 2 * log(T(2) * T(pi)) - T(n_fd) / 2 * log(max(sigma2_ml, T(1e-300))) - T(n_fd) / 2
    k_aic = k_eff + 1
    aic_val = -2 * loglik + 2 * T(k_aic)
    bic_val = -2 * loglik + log(T(n_fd)) * T(k_aic)

    n_periods_avg = T(n_fd) / T(N_fd)

    PanelRegModel{T}(
        beta, vcov_mat, resid_fd, fitted_fd, dy, dX,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        nothing,
        f_stat, f_pval,
        loglik, aic_val, bic_val,
        vn, :fd, false, cov_type,
        n_fd, N_fd, n_periods_avg,
        nothing, pd, nothing, nothing, nothing, omitted, depvar_name
    )
end

# =============================================================================
# Between Estimator
# =============================================================================

function _estimate_between(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                            groups::Vector{Int}, time_ids::Vector{Int},
                            unique_groups::Vector{Int},
                            N::Int, n::Int, k::Int,
                            indepvars::Vector{Symbol},
                            cov_type::Symbol, bandwidth;
                            collinearity::Symbol=:omit, depvar_name::String="y") where {T}

    N > k + 1 || throw(ArgumentError(
        "estimate_panel_reg (:between): need more groups than parameters (N=$N, k=$k + intercept)"))

    vn = [String(v) for v in indepvars]
    y_bar = zeros(T, N)
    X_bar = zeros(T, N, k)
    gmap = _group_index_map(groups)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        y_bar[j] = mean(@view y[idx])
        X_bar[j, :] .= vec(mean(@view(X[idx, :]); dims=1))
    end
    X_bar_c = hcat(ones(T, N), X_bar)
    beta_full, XtXinv_red, keep_idx, _, omitted = _solve_with_intercept_collinearity(
        X_bar_c, y_bar, vn, collinearity; caller="estimate_xtreg")
    k_eff_full = length(keep_idx)
    keep_slopes = findall(.!omitted)
    k_eff = length(keep_slopes)

    intercept = beta_full[1]
    beta = beta_full[2:end]

    # Fitted values and residuals (group-level)
    fitted_between = X_bar_c * beta_full
    resid_be = y_bar .- fitted_between

    # ---- R-squared ----
    tss = dot(y_bar .- mean(y_bar), y_bar .- mean(y_bar))
    tss = max(tss, T(1e-300))
    ssr = dot(resid_be, resid_be)
    r2_between = one(T) - ssr / tss

    # Within and overall: use correlations on group means
    r2_within = zero(T)  # not meaningful for between
    r2_overall = r2_between  # between = overall at group level

    # ---- Variance components ----
    sigma2_between = ssr / T(max(N - k_eff_full, 1))
    sigma_e = sqrt(sigma2_between)
    sigma_u = zero(T)
    rho = zero(T)

    # ---- Covariance: OLS on group means ----
    # For between estimator, use OLS vcov (no clustering at group level — each obs is a group)
    if cov_type != :ols
        @warn "between estimator uses classical (OLS) standard errors on the group-means regression; requested cov_type=:$cov_type is ignored"
    end
    sigma2_ols = ssr / T(max(N - k_eff_full, 1))
    vcov_red = sigma2_ols .* XtXinv_red
    vcov_full = zeros(T, k + 1, k + 1)
    vcov_full[keep_idx, keep_idx] .= vcov_red
    vcov_mat = vcov_full[2:end, 2:end]

    # ---- F-test ----
    f_stat = if k_eff == 0
        zero(T)
    else
        try
            T(dot(beta[keep_slopes], robust_inv(vcov_mat[keep_slopes, keep_slopes]) * beta[keep_slopes]) / k_eff)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            zero(T)
        end
    end
    f_pval = if f_stat > zero(T) && isfinite(f_stat) && k_eff > 0
        df2 = max(N - k_eff_full, 1)
        T(ccdf(FDist(k_eff, df2), f_stat))
    else
        one(T)
    end

    # ---- Log-likelihood, AIC, BIC ----
    sigma2_ml = ssr / T(N)
    loglik = -T(N) / 2 * log(T(2) * T(pi)) - T(N) / 2 * log(max(sigma2_ml, T(1e-300))) - T(N) / 2
    k_aic = k_eff + 1
    aic_val = -2 * loglik + 2 * T(k_aic)
    bic_val = -2 * loglik + log(T(N)) * T(k_aic)

    n_periods_avg = T(n) / T(N)

    PanelRegModel{T}(
        beta, vcov_mat, resid_be, fitted_between, y_bar, X_bar,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        nothing,
        f_stat, f_pval,
        loglik, aic_val, bic_val,
        vn, :between, false, cov_type,
        N, N, n_periods_avg,  # n_obs = N for between
        nothing, pd, nothing, nothing, nothing, omitted, depvar_name
    )
end

# =============================================================================
# Correlated Random Effects (Mundlak) Estimation
# =============================================================================

function _estimate_cre(pd::PanelData{T}, y::Vector{T}, X::Matrix{T},
                       groups::Vector{Int}, time_ids::Vector{Int},
                       unique_groups::Vector{Int}, unique_times::Vector{Int},
                       N::Int, n_times::Int, n::Int, k::Int,
                       indepvars::Vector{Symbol},
                       cov_type::Symbol, bandwidth;
                       pcse_unbalanced::Symbol=:casewise, ar1_rho=nothing,
                       d_pw::Union{Nothing,Vector{T}}=nothing,
                       X_orig::Matrix{T}=X,
                       collinearity::Symbol=:omit, depvar_name::String="y") where {T}

    n > N || throw(ArgumentError(
        "estimate_panel_reg (:cre): need n > N to identify within-group variance σ_e² (n=$n, N=$N)"))

    w_vec = d_pw === nothing ? ones(T, n) : d_pw
    gmap = _group_index_map(groups)

    # Step 1: Compute untransformed group means X̄ᵢ and identify time-varying regressors.
    # Time-invariant regressors satisfy X_{it} == X̄_i identically, so appending their _mean
    # column would create an exact duplicate column (G4); prune duplicate _mean columns cleanly.
    X_orig_dm, X_orig_means = _within_demean_matrix(X_orig, groups, unique_groups)
    tv_cols = Int[p for p in 1:k if norm(@view X_orig_dm[:, p]) > T(1e-12) * max(norm(@view X_orig[:, p]), one(T))]
    k_tv = length(tv_cols)
    k_aug = k + k_tv
    n > k_aug + 1 || throw(ArgumentError(
        "estimate_panel_reg (:cre): need more observations than parameters (n=$n, k_aug=$k_aug + intercept)"))

    # Step 2: Augment X with time-varying group means (multiplied by w_vec under Prais-Winsten
    # since X̄ᵢ is time-invariant and P(ρ)(X̄ᵢ) = d_pw * X̄ᵢ)
    X_aug = zeros(T, n, k_aug)
    for i in 1:n
        g = groups[i]
        wi = w_vec[i]
        for p in 1:k
            X_aug[i, p] = X[i, p]
        end
        for (mi, p) in enumerate(tv_cols)
            X_aug[i, k + mi] = X_orig_means[g][p] * wi
        end
    end

    # Step 3: Within FE on original X to get sigma_e^2 (weighted FWL under PW AR(1))
    if d_pw !== nothing
        y_dm, y_group_means = _weighted_within_demean(y, w_vec, groups, unique_groups)
        X_dm, X_group_means = _weighted_within_demean_matrix(X, w_vec, groups, unique_groups)
    else
        y_dm, y_group_means = _within_demean(y, groups, unique_groups)
        X_dm, X_group_means = _within_demean_matrix(X, groups, unique_groups)
    end

    XtX_fe = X_dm' * X_dm
    XtXinv_fe = robust_inv(XtX_fe)
    beta_fe = XtXinv_fe * (X_dm' * y_dm)
    resid_fe = y_dm .- X_dm * beta_fe
    ssr_fe = dot(resid_fe, resid_fe)
    dof_fe = max(n - N - max(k_tv, 1), 1)
    sigma_e2 = ssr_fe / T(dof_fe)

    # Between regression (on original X — for variance component)
    _, sigma2_between, _, _, _, _, _ = if d_pw !== nothing
        _weighted_between_regression(y, X, w_vec, groups, unique_groups)
    else
        _between_regression(y, X, groups, unique_groups)
    end

    # Swamy-Arora / Baltagi-Wu variance components
    T_i = zeros(T, N)
    g_i = zeros(T, N)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        T_i[j] = T(length(idx))
        g_i[j] = d_pw === nothing ? T_i[j] : dot(@view(w_vec[idx]), @view(w_vec[idx]))
    end
    g_bar_harmonic = T(N) / sum(one(T) ./ max.(g_i, eps(T)))
    sigma_u2 = max(sigma2_between - sigma_e2 / g_bar_harmonic, zero(T))

    # Theta per group
    theta_vec = zeros(T, N)
    for j in 1:N
        denom = g_i[j] * sigma_u2 + sigma_e2
        if denom > zero(T)
            theta_vec[j] = one(T) - sqrt(sigma_e2 / denom)
        end
    end
    theta_avg = mean(theta_vec)

    # Quasi-demean augmented data AND constant column (1 - θᵢ) wᵢₜ (RP-C1 / RP-C3)
    y_qd = copy(y)
    X_aug_qd = copy(X_aug)
    c_qd = Vector{T}(undef, n)
    for (j, g) in enumerate(unique_groups)
        idx = gmap[g]
        th = theta_vec[j]
        one_m_th = one(T) - th
        ym = y_group_means[g]
        xm_orig = X_group_means[g]
        xm_mean = X_orig_means[g]
        for i in idx
            wi = w_vec[i]
            c_qd[i] = one_m_th * wi
            y_qd[i] = y[i] - th * ym * wi
            for p in 1:k
                X_aug_qd[i, p] = X_aug[i, p] - th * xm_orig[p] * wi
            end
            for (mi, p) in enumerate(tv_cols)
                X_aug_qd[i, k + mi] = one_m_th * xm_mean[p] * wi
            end
        end
    end

    # Variable names: original + time-varying mean variables
    vn = [String(v) for v in indepvars]
    vn_mean = [String(indepvars[p]) * "_mean" for p in tv_cols]
    vn_all = vcat(vn, vn_mean)

    # OLS on quasi-demeaned augmented data WITH quasi-demeaned intercept (1 - θᵢ) wᵢₜ
    X_aug_qd_c = hcat(c_qd, X_aug_qd)
    beta_full, XtXinv_red, keep_idx, X_aug_qd_red, omitted = _solve_with_intercept_collinearity(
        X_aug_qd_c, y_qd, vn_all, collinearity; caller="estimate_xtreg")
    k_eff_full = length(keep_idx)
    keep_slopes = findall(.!omitted)
    k_eff = length(keep_slopes)

    # Separate intercept + original slopes + mean slopes
    intercept = beta_full[1]
    beta_all = beta_full[2:end]  # k_aug coefficients

    # Fitted values on original / PW-transformed data
    fitted_full = X_aug * beta_all .+ intercept .* w_vec
    resid_full = y .- fitted_full

    # Residuals for covariance (quasi-demeaned)
    resid_qd = y_qd .- X_aug_qd_c * beta_full

    # ---- R-squared variants ----
    r2_within, r2_between, r2_overall = _panel_r2(y, fitted_full, groups, unique_groups)

    # ---- Variance components ----
    sigma_e = sqrt(sigma_e2)
    sigma_u = sqrt(sigma_u2)
    total_var = sigma_u2 + sigma_e2
    rho = total_var > zero(T) ? sigma_u2 / total_var : zero(T)

    # ---- Covariance ----
    vcov_red = _panel_vcov(X_aug_qd_red, resid_qd, XtXinv_red, groups, time_ids, cov_type;
                           bandwidth=bandwidth, pcse_unbalanced=pcse_unbalanced)
    vcov_full = zeros(T, k_aug + 1, k_aug + 1)
    vcov_full[keep_idx, keep_idx] .= vcov_red
    vcov_mat = vcov_full[2:end, 2:end]  # drop intercept

    # ---- F-test (on non-omitted slopes) ----
    f_stat = if k_eff == 0
        zero(T)
    else
        try
            T(dot(beta_all[keep_slopes], robust_inv(vcov_mat[keep_slopes, keep_slopes]) * beta_all[keep_slopes]) / k_eff)
        catch _err
            _is_numerical_fallback_error(_err) || rethrow(_err)
            zero(T)
        end
    end
    f_pval = if f_stat > zero(T) && isfinite(f_stat) && k_eff > 0
        df2 = cov_type == :ols ? max(n - k_eff_full, 1) : max(N - 1, 1)
        df2 > 0 ? T(ccdf(FDist(k_eff, df2), f_stat)) : one(T)
    else
        one(T)
    end

    # ---- Log-likelihood, AIC, BIC (exact RE/CRE GLS multivariate Gaussian likelihood, D5) ----
    loglik = _panel_re_gls_loglik(resid_qd, sigma_e2, sigma_u2, T_i, g_i)
    k_aic = k_eff + 1
    aic_val = -2 * loglik + 2 * T(k_aic)
    bic_val = -2 * loglik + log(T(n)) * T(k_aic)

    n_periods_avg = T(n) / T(N)

    PanelRegModel{T}(
        beta_all, vcov_mat, resid_full, fitted_full, y, X_aug,
        r2_within, r2_between, r2_overall,
        sigma_u, sigma_e, rho,
        theta_avg,
        f_stat, f_pval,
        loglik, aic_val, bic_val,
        vn_all, :cre, false, cov_type,
        n, N, n_periods_avg,
        nothing, pd, nothing, ar1_rho, nothing, omitted, depvar_name
    )
end

# =============================================================================
# Arellano-Bond (AB) — Thin wrapper over PVAR GMM
# =============================================================================

function _estimate_ab(pd::PanelData{T}, depvar::Symbol, indepvars::Vector{Symbol},
                      n::Int, N::Int, k::Int;
                      collapse::Bool=false, min_lag_endo::Int=2, max_lag_endo::Int=99,
                      pca_instruments::Bool=false, pca_max_components::Int=0) where {T}
    _estimate_dynamic_panel(pd, depvar, indepvars, n, N, k, :ab, false;
                            collapse=collapse, min_lag_endo=min_lag_endo,
                            max_lag_endo=max_lag_endo,
                            pca_instruments=pca_instruments,
                            pca_max_components=pca_max_components)
end

# =============================================================================
# Blundell-Bond (BB) — Thin wrapper over PVAR System GMM
# =============================================================================

function _estimate_bb(pd::PanelData{T}, depvar::Symbol, indepvars::Vector{Symbol},
                      n::Int, N::Int, k::Int;
                      collapse::Bool=false, min_lag_endo::Int=2, max_lag_endo::Int=99,
                      pca_instruments::Bool=false, pca_max_components::Int=0) where {T}
    _estimate_dynamic_panel(pd, depvar, indepvars, n, N, k, :bb, true;
                            collapse=collapse, min_lag_endo=min_lag_endo,
                            max_lag_endo=max_lag_endo,
                            pca_instruments=pca_instruments,
                            pca_max_components=pca_max_components)
end

"""
    _estimate_dynamic_panel(pd, depvar, indepvars, n, N, k, method, system_instruments;
                            collapse, min_lag_endo, max_lag_endo, pca_instruments,
                            pca_max_components) -> PanelRegModel{T}

Shared implementation for Arellano-Bond and Blundell-Bond dynamic panel estimators.
Dispatches to `estimate_pvar` and extracts the first equation's coefficients.
Instrument-proliferation knobs are forwarded to the PVAR GMM machinery.
"""
function _estimate_dynamic_panel(pd::PanelData{T}, depvar::Symbol, indepvars::Vector{Symbol},
                                  n::Int, N::Int, k::Int, method::Symbol,
                                  system_instruments::Bool;
                                  collapse::Bool=false, min_lag_endo::Int=2,
                                  max_lag_endo::Int=99,
                                  pca_instruments::Bool=false,
                                  pca_max_components::Int=0) where {T}
    # G5: Filter out short groups (T_g < 3 cannot contribute first-differenced lagged levels)
    # and reject interior time_id gaps before invoking estimate_pvar (which diffs adjacent rows).
    gmap_dyn = _group_index_map(pd.group_id)
    dt_dyn = _panel_time_step(sort(unique(pd.time_id)))
    kept_groups = Int[]
    short_groups = Int[]
    total_fd_obs = 0
    for g in sort(collect(keys(gmap_dyn)))
        idx = gmap_dyn[g]
        if length(idx) < 3
            push!(short_groups, g)
            continue
        end
        ts = sort(pd.time_id[idx])
        for j in 2:length(ts)
            if ts[j] - ts[j - 1] != dt_dyn
                throw(ArgumentError(
                    "estimate_panel_reg (:$method): group $g has an interior time_id gap " *
                    "($(ts[j - 1]) -> $(ts[j]), expected step $dt_dyn); dynamic panel GMM " *
                    "requires contiguous observations within each group."))
            end
        end
        push!(kept_groups, g)
        total_fd_obs += length(idx) - 2
    end
    length(kept_groups) >= 2 || throw(ArgumentError(
        "estimate_panel_reg (:$method): need at least 2 groups with >= 3 contiguous periods " *
        "(found $(length(kept_groups)))."))
    total_fd_obs > 1 + k || throw(ArgumentError(
        "estimate_panel_reg (:$method): too few first-differenced observations ($total_fd_obs) " *
        "for $(1 + k) regressors."))
    if !isempty(short_groups)
        @warn "estimate_panel_reg (:$method): dropping $(length(short_groups)) group(s) with < 3 observations required for dynamic panel GMM."
        keep_set = Set(kept_groups)
        keep_mask = Bool[g in keep_set for g in pd.group_id]
        pd = _panel_subset_rows(pd, keep_mask)
        N = pd.n_groups
    end

    m_pvar = estimate_pvar(pd, 1;
        dependent_vars=[String(depvar)],
        exog_vars=String.(indepvars),
        transformation=:fd,
        steps=:two_step,
        system_instruments=system_instruments,
        collapse=collapse,
        min_lag_endo=min_lag_endo,
        max_lag_endo=max_lag_endo,
        pca_instruments=pca_instruments,
        pca_max_components=pca_max_components)

    # Extract first (only) equation results from PVARModel
    # Phi is m x K where K = m*p + n_exog
    # For single-equation: row 1 is our equation
    # Columns: [lag1_of_depvar, exog1, exog2, ...]
    phi_row = vec(m_pvar.Phi[1, :])
    se_row = vec(m_pvar.se[1, :])
    pval_row = vec(m_pvar.pvalues[1, :])

    # Variable names: L.depvar + exogenous (+ level intercept for System GMM :bb)
    vn = vcat(["L.$(String(depvar))"], [String(v) for v in indepvars])
    if m_pvar.system_constant && length(phi_row) > length(vn)
        push!(vn, _INTERCEPT_LABEL)
    end

    k_total = length(phi_row)

    # Full per-equation GMM coefficient covariance (Windmeijer-corrected two-step). Its
    # diagonal reproduces se_row.^2, but the off-diagonals are now retained so the joint
    # Wald/F test below uses the GMM cross-coefficient covariances (was: diagonal-only).
    vcov_mat_dense = Matrix{T}(m_pvar.coef_vcov[1])

    # Assemble real transformed y, X, residuals, and fitted values from m_pvar (M-3)
    dep_idx = findfirst(==(String(depvar)), pd.varnames)
    exog_idx = Int[findfirst(==(String(v)), pd.varnames) for v in indepvars]
    y_parts = Vector{T}[]
    X_parts = Matrix{T}[]
    r_parts = Vector{T}[]
    for g in 1:N
        gd = group_data(pd, g)
        Y_g = Matrix{T}(gd.data[:, [dep_idx]])
        Y_eff, X_lag = _panel_lag_levels(Y_g, 1)
        X_full = isempty(exog_idx) ? X_lag : hcat(X_lag, Matrix{T}(gd.data[2:end, exog_idx]))
        dY = _panel_first_difference(Y_eff)
        dX = _panel_first_difference(X_full)
        if system_instruments
            Y_lev = Y_eff[2:end, :]
            X_lev = X_full[2:end, :]
            if m_pvar.system_constant
                dX = hcat(dX, zeros(T, size(dX, 1), 1))
                X_lev = hcat(X_lev, ones(T, size(X_lev, 1), 1))
            end
            push!(y_parts, vcat(vec(dY), vec(Y_lev)))
            push!(X_parts, vcat(dX, X_lev))
        else
            push!(y_parts, vec(dY))
            push!(X_parts, dX)
        end
        push!(r_parts, vec(m_pvar.residuals_transformed[g][:, 1]))
    end
    y_trans_vec = reduce(vcat, y_parts)
    X_trans_mat = reduce(vcat, X_parts)
    resid_trans_vec = reduce(vcat, r_parts)
    fitted_trans_vec = y_trans_vec .- resid_trans_vec

    # F-test for joint significance (slopes only, excluding system intercept if present)
    slope_k = 1 + length(indepvars)
    slope_beta = phi_row[1:slope_k]
    slope_vcov = vcov_mat_dense[1:slope_k, 1:slope_k]
    f_stat = try
        T(dot(slope_beta, robust_inv(slope_vcov) * slope_beta) / slope_k)
    catch _err
        _is_numerical_fallback_error(_err) || rethrow(_err)
        zero(T)
    end
    f_pval = if f_stat > zero(T) && isfinite(f_stat)
        df2 = max(N - 1, 1)
        T(ccdf(FDist(slope_k, df2), f_stat))
    else
        one(T)
    end

    n_periods_avg = T(m_pvar.n_obs) / T(N)

    # Dynamic-panel diagnostics: Arellano-Bond AR(1)/AR(2) using model's actual instruments
    # and Windmeijer covariance + Hansen J (RP-C6).
    ar = _pvar_ar_stats(m_pvar)
    hj = try
        test_hansen_j(m_pvar)
    catch _err
        (_is_numerical_fallback_error(_err) || _err isa ArgumentError) || rethrow(_err)
        nothing
    end
    if m_pvar.n_instruments > N
        @warn "estimate_panel_reg ($method): instrument proliferation (n_instruments = $(m_pvar.n_instruments) > n_groups = $N; Roodman 2009). Over-fitting endogenous variables can bias estimates and weaken the Hansen J test; consider `collapse=true`, `max_lag_endo`, or `pca_instruments=true`."
    end
    dynamic_diagnostics = (ar1=ar.m1, ar1_p=ar.p1, ar2=ar.m2, ar2_p=ar.p2,
                           hansen = hj === nothing ? T(NaN) : hj.statistic,
                           hansen_df = hj === nothing ? 0 : hj.df,
                           hansen_p = hj === nothing ? one(T) : hj.pvalue,
                           n_instruments=m_pvar.n_instruments)

    PanelRegModel{T}(
        phi_row, vcov_mat_dense, resid_trans_vec, fitted_trans_vec, y_trans_vec, X_trans_mat,
        zero(T), zero(T), zero(T),  # r2_within, r2_between, r2_overall
        zero(T), zero(T), zero(T),  # sigma_u, sigma_e, rho
        nothing,  # theta
        f_stat, f_pval,
        T(NaN), T(NaN), T(NaN),  # loglik, aic, bic (non-likelihood GMM, D5)
        vn, method, false, :cluster,
        m_pvar.n_obs, N, n_periods_avg,
        nothing, pd, dynamic_diagnostics, nothing, nothing, fill(false, k_total), string(depvar)
    )
end
