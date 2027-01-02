# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Multiple imputation (MICE/FCS, Type-1 PMM, Schafer MVN Data Augmentation,
Durbin–Koopman state-space simulation smoother, panel nuclear-norm bootstrap,
and Rubin–Schenker approximate Bayesian bootstrap hot-deck), universal
Rubin (1987) / Barnard–Rubin (1999) pooling, and Li–Raghunathan–Rubin (1991)
D₁ multi-parameter Wald F-tests (#1125).
"""

# =============================================================================
# Domain Metadata & Container Helpers
# =============================================================================

const _MI_VALID_METHODS = (
    :auto, :mice, :pmm, :em_mvn,
    :dfm, :kalman_trend, :kalman_bsm, :kalman_arima,
    :mc_nnm_boot, :hot_deck,
)

const _MI_TS_ONLY_METHODS = (:dfm, :kalman_trend, :kalman_bsm, :kalman_arima)

function _mi_seasonal_period(freq::Frequency)::Int
    freq == Monthly && return 12
    freq == Quarterly && return 4
    freq == SemiAnnual && return 2
    freq == Weekly && return 52
    freq == Daily && return 252
    return 1
end

function _mi_col_tcode(d::TimeSeriesData, j::Int)::Int
    return d.tcode[j]
end
function _mi_col_tcode(d::PanelData, j::Int)::Int
    return d.tcode[j]
end
_mi_col_tcode(::CrossSectionData, ::Int)::Int = 1

function _mi_is_binary_col(x::AbstractVector{<:Real})::Bool
    n_valid = 0
    @inbounds for v in x
        isnan(v) && continue
        isfinite(v) || return false
        (v == 0 || v == 1) || return false
        n_valid += 1
    end
    return n_valid >= 2
end

function _mi_is_integer_col(x::AbstractVector{<:Real})::Bool
    n_valid = 0
    has_nonbin = false
    @inbounds for v in x
        isnan(v) && continue
        isfinite(v) || return false
        isinteger(v) || return false
        (v == 0 || v == 1) || (has_nonbin = true)
        n_valid += 1
    end
    return n_valid >= 3 && has_nonbin
end

function _mi_is_nonneg_int_col(x::AbstractVector{<:Real})::Bool
    _mi_is_integer_col(x) || return false
    @inbounds for v in x
        isnan(v) && continue
        v >= 0 || return false
    end
    return true
end

function _mi_is_count_col(x::AbstractVector{<:Real})::Bool
    _mi_is_nonneg_int_col(x) || return false
    vals = Float64[Float64(v) for v in x if isfinite(v)]
    length(vals) >= 10 || return false
    return maximum(vals) <= 500.0 && length(unique(vals)) <= div(length(vals), 2)
end

function _mi_col_metadata(d::AbstractMacroData, X::Matrix{Float64})
    K = size(X, 2)
    is_bin = falses(K)
    is_int = falses(K)
    is_nonneg_int = falses(K)
    is_count = falses(K)
    tcode = Vector{Int}(undef, K)
    min_pos = fill(1e-8, K)
    for j in 1:K
        col = @view X[:, j]
        tc = _mi_col_tcode(d, j)
        tcode[j] = tc
        is_log_tc = tc in (4, 5, 6)
        is_bin[j] = _mi_is_binary_col(col)
        # Match imputation.jl discrete integer / count guard so large continuous
        # integer-valued series (e.g. GDP, income) are never routed to Poisson PMM.
        obs_vals = Float64[Float64(v) for v in col if isfinite(v)]
        has_discrete_rep = length(obs_vals) >= 10 && length(unique(obs_vals)) <= div(length(obs_vals), 2)
        small_int = !isempty(obs_vals) && maximum(abs, obs_vals) <= 500.0
        is_int[j] = !is_bin[j] && !is_log_tc && _mi_is_integer_col(col) && (small_int || has_discrete_rep)
        is_nonneg_int[j] = is_int[j] && _mi_is_nonneg_int_col(col)
        is_count[j] = !is_bin[j] && !is_log_tc && _mi_is_count_col(col)
        pos_min = Inf
        @inbounds for v in col
            if isfinite(v) && v > 0 && v < pos_min
                pos_min = v
            end
        end
        if isfinite(pos_min)
            min_pos[j] = pos_min
        end
    end
    return (is_bin=is_bin, is_int=is_int, is_nonneg_int=is_nonneg_int,
            is_count=is_count, tcode=tcode, min_pos=min_pos)
end

function _mi_apply_domain!(col::AbstractVector{Float64}, orig_col::AbstractVector{Float64},
                           tcode::Int, is_bin::Bool, is_int::Bool, is_nonneg_int::Bool,
                           min_pos::Float64)
    @inbounds for i in eachindex(col, orig_col)
        if !isnan(orig_col[i])
            col[i] = orig_col[i]
            continue
        end
        v = col[i]
        isfinite(v) || continue
        if is_bin
            col[i] = v >= 0.5 ? 1.0 : 0.0
        elseif tcode in (4, 5, 6)
            v <= 0.0 && (col[i] = min_pos)
        elseif is_nonneg_int
            col[i] = max(0.0, round(v))
        elseif is_int
            col[i] = round(v)
        end
    end
    return col
end

function _mi_restore_observed!(X::Matrix{Float64}, orig_X::Matrix{Float64})
    @inbounds for idx in eachindex(X, orig_X)
        if !isnan(orig_X[idx])
            X[idx] = orig_X[idx]
        end
    end
    return X
end

function _mi_rebuild_container(d::TimeSeriesData{T}, mat::Matrix{T}) where {T<:AbstractFloat}
    return TimeSeriesData{T}(
        mat, copy(d.varnames), d.frequency, copy(d.tcode), copy(d.time_index),
        d.T_obs, d.n_vars, d.desc, copy(d.vardesc), copy(d.source_refs), copy(d.dates),
    )
end

function _mi_rebuild_container(d::PanelData{T}, mat::Matrix{T}) where {T<:AbstractFloat}
    coh = d.cohort_id === nothing ? nothing : copy(d.cohort_id)
    tl = d.time_labels === nothing ? nothing : copy(d.time_labels)
    return PanelData{T}(
        mat, copy(d.varnames), d.frequency, copy(d.tcode), copy(d.group_id),
        copy(d.time_id), coh, copy(d.group_names), d.n_groups, d.n_vars,
        d.T_obs, d.balanced, d.desc, copy(d.vardesc), copy(d.source_refs), tl,
    )
end

function _mi_rebuild_container(d::CrossSectionData{T}, mat::Matrix{T}) where {T<:AbstractFloat}
    wts = d.weights === nothing ? nothing : copy(d.weights)
    return CrossSectionData{T}(
        mat, copy(d.varnames), copy(d.obs_id), d.N_obs, d.n_vars,
        d.desc, copy(d.vardesc), copy(d.source_refs), copy(d.obs_labels), wts,
    )
end

function _mi_resolve_var_indices(d::AbstractMacroData, vars)::Vector{Int}
    vars === nothing && return collect(1:d.n_vars)
    items = vars isa Union{Integer,Symbol,AbstractString} ? (vars,) : vars
    idx = Int[]
    seen = Set{Int}()
    for v in items
        j = _resolve_col_index(d, v)
        if !(j in seen)
            push!(idx, j)
            push!(seen, j)
        end
    end
    isempty(idx) && throw(ArgumentError("vars must select at least one variable"))
    return idx
end

function _mi_resolve_method(d::AbstractMacroData, method::Symbol)::Symbol
    method in _MI_VALID_METHODS || throw(ArgumentError(
        "Unknown multiple imputation method $(repr(method)). " *
        "Valid methods: $(join(string.(_MI_VALID_METHODS), ", "))."))
    if method === :auto
        if d isa CrossSectionData
            return :mice
        elseif d isa PanelData
            return :mc_nnm_boot
        else
            ts = d::TimeSeriesData
            if ts.n_vars == 1
                s = _mi_seasonal_period(ts.frequency)
                return (s > 1 && ts.T_obs >= 2 * s) ? :kalman_bsm : :kalman_trend
            end
            return :dfm
        end
    end
    if d isa CrossSectionData && (method in _MI_TS_ONLY_METHODS || method === :mc_nnm_boot)
        throw(ArgumentError(
            "Method $(repr(method)) is not applicable to CrossSectionData; " *
            "use :mice, :pmm, :em_mvn, or :hot_deck."))
    end
    if d isa TimeSeriesData && method === :mc_nnm_boot
        throw(ArgumentError(
            "Method :mc_nnm_boot requires PanelData; use :dfm, :kalman_trend, " *
            ":kalman_bsm, :kalman_arima, :em_mvn, :mice, :pmm, or :hot_deck."))
    end
    return method
end

# =============================================================================
# Linear Algebra & Bayesian Sampling Helpers
# =============================================================================

function _mi_safe_psd_sqrt(A::AbstractMatrix{Float64})::Matrix{Float64}
    k = size(A, 1)
    k == 0 && return zeros(Float64, 0, 0)
    S = Symmetric(0.5 .* (A .+ A'))
    eig = eigen(S)
    vals = sqrt.(max.(eig.values, 0.0))
    return eig.vectors * Diagonal(vals)
end

function _mi_safe_inv_sym(A::AbstractMatrix{Float64}; ridge::Float64=1e-8)::Matrix{Float64}
    k = size(A, 1)
    k == 0 && return zeros(Float64, 0, 0)
    S = Matrix{Float64}(0.5 .* (A .+ A'))
    if ridge > 0.0
        scale = max(mean(abs.(diag(S))), 1.0)
        @inbounds for i in 1:k
            S[i, i] += ridge * scale
        end
    end
    try
        C = cholesky(Symmetric(S))
        return Matrix{Float64}(inv(C))
    catch
        return robust_inv(S; silent=true)
    end
end

function _mi_draw_mvn(rng::AbstractRNG, mu::AbstractVector{Float64},
                      Sigma::AbstractMatrix{Float64})::Vector{Float64}
    k = length(mu)
    k == 0 && return Float64[]
    L = _mi_safe_psd_sqrt(Sigma)
    return Vector{Float64}(mu) .+ L * randn(rng, k)
end

function _mi_draw_inv_wishart(rng::AbstractRNG, df::Float64,
                              Psi::AbstractMatrix{Float64})::Matrix{Float64}
    k = size(Psi, 1)
    Psi_sym = 0.5 .* (Psi .+ Psi')
    eig = eigen(Symmetric(Psi_sym))
    floor_v = max(maximum(eig.values; init=0.0) * 1e-10, 1e-12)
    vals = max.(eig.values, floor_v)
    Psi_inv = eig.vectors * Diagonal(1.0 ./ vals) * eig.vectors'
    L_inv = cholesky(Symmetric(0.5 .* (Psi_inv .+ Psi_inv'))).L
    A = zeros(Float64, k, k)
    for i in 1:k
        dof_i = max(df - i + 1, 1.0)
        A[i, i] = sqrt(rand(rng, Chisq(dof_i)))
        for j in 1:(i - 1)
            A[i, j] = randn(rng)
        end
    end
    W = L_inv * (A * A') * L_inv'
    W_sym = 0.5 .* (W .+ W')
    S_draw = _mi_safe_inv_sym(W_sym; ridge=0.0)
    return 0.5 .* (S_draw .+ S_draw')
end

# Approximate Bayesian Bootstrap (Rubin & Schenker 1986) donor draw.
function _mi_abb_draw(rng::AbstractRNG, obs_vals::AbstractVector{Float64}, n_mis::Int)::Vector{Float64}
    n_obs = length(obs_vals)
    n_mis == 0 && return Float64[]
    n_obs == 0 && return zeros(Float64, n_mis)
    pool_idx = rand(rng, 1:n_obs, n_obs)
    out = Vector{Float64}(undef, n_mis)
    @inbounds for i in 1:n_mis
        out[i] = obs_vals[pool_idx[rand(rng, 1:n_obs)]]
    end
    return out
end

function _mi_build_design(X::Matrix{Float64}, obs_rows::Vector{Int}, pred_cols::Vector{Int})
    n_obs = length(obs_rows)
    active = Int[]
    means = Float64[]
    stds = Float64[]
    for c in pred_cols
        s = 0.0
        @inbounds for i in obs_rows
            s += X[i, c]
        end
        mu = s / n_obs
        ss = 0.0
        @inbounds for i in obs_rows
            dv = X[i, c] - mu
            ss += dv * dv
        end
        sd = n_obs > 1 ? sqrt(ss / (n_obs - 1)) : 0.0
        if isfinite(sd) && sd > 1e-12
            push!(active, c)
            push!(means, mu)
            push!(stds, sd)
        end
    end
    p = 1 + length(active)
    Z = Matrix{Float64}(undef, n_obs, p)
    @inbounds for r in 1:n_obs
        Z[r, 1] = 1.0
    end
    @inbounds for (k, c) in enumerate(active)
        mu = means[k]
        inv_sd = 1.0 / stds[k]
        for r in 1:n_obs
            Z[r, k + 1] = (X[obs_rows[r], c] - mu) * inv_sd
        end
    end
    return Z, active, means, stds
end

function _mi_apply_design(X::Matrix{Float64}, rows::Vector{Int},
                          active::Vector{Int}, means::Vector{Float64}, stds::Vector{Float64})
    nr = length(rows)
    p = 1 + length(active)
    Z = Matrix{Float64}(undef, nr, p)
    @inbounds for r in 1:nr
        Z[r, 1] = 1.0
    end
    @inbounds for (k, c) in enumerate(active)
        mu = means[k]
        inv_sd = 1.0 / stds[k]
        for r in 1:nr
            Z[r, k + 1] = (X[rows[r], c] - mu) * inv_sd
        end
    end
    return Z
end

# Rubin (1987, p. 167) Bayesian ridge linear regression posterior draw.
function _mi_ridge_bayes_linear(rng::AbstractRNG, Z::Matrix{Float64}, y::Vector{Float64};
                                ridge::Float64=1e-6)
    n, p = size(Z)
    ZtZ = Z' * Z
    diag_scale = p > 0 ? max(mean(abs.(diag(ZtZ))), 1.0) : 1.0
    lam = n <= p ? max(ridge, 1e-2) * diag_scale : ridge * diag_scale
    A = Matrix{Float64}(0.5 .* (ZtZ .+ ZtZ'))
    @inbounds for j in 2:p
        A[j, j] += lam
    end
    # Ensure invertibility even if intercept-only or severely collinear.
    A[1, 1] += min(lam, 1e-10 * diag_scale)
    A_inv = _mi_safe_inv_sym(A; ridge=0.0)
    beta_hat = A_inv * (Z' * y)
    resid = y .- Z * beta_hat
    rss = dot(resid, resid)
    df = max(Float64(n - p), 1.0)
    sigma2_star = if rss <= 1e-24
        0.0
    else
        rss / rand(rng, Chisq(df))
    end
    L_cov = _mi_safe_psd_sqrt(A_inv)
    beta_star = beta_hat .+ sqrt(sigma2_star) .* (L_cov * randn(rng, p))
    return beta_hat, beta_star, sigma2_star
end

# Type-1 PMM (Little 1988 / Rubin 1986) with random tie-breaking.
function _mi_pmm_match(rng::AbstractRNG, y_hat_obs::Vector{Float64},
                       y_star_mis::Vector{Float64}, y_obs::Vector{Float64},
                       k_donors::Int)::Vector{Float64}
    n_obs = length(y_obs)
    n_mis = length(y_star_mis)
    n_mis == 0 && return Float64[]
    n_obs == 0 && return zeros(Float64, n_mis)
    kd = clamp(k_donors, 1, n_obs)
    span = maximum(y_hat_obs) - minimum(y_hat_obs)
    out = Vector{Float64}(undef, n_mis)
    if !(isfinite(span) && span > 1e-12)
        @inbounds for i in 1:n_mis
            out[i] = y_obs[rand(rng, 1:n_obs)]
        end
        return out
    end
    perm = randperm(rng, n_obs)
    dists = Vector{Float64}(undef, n_obs)
    cand = Vector{Int}(undef, n_obs)
    @inbounds for i in 1:n_mis
        target = y_star_mis[i]
        for j in 1:n_obs
            dists[j] = abs(y_hat_obs[perm[j]] - target)
            cand[j] = j
        end
        partialsort!(cand, 1:kd; by=j -> dists[j])
        pick = cand[rand(rng, 1:kd)]
        out[i] = y_obs[perm[pick]]
    end
    return out
end

function _mi_logit_bayes_draw(rng::AbstractRNG, Z_obs::Matrix{Float64}, y_obs::Vector{Float64},
                              Z_mis::Matrix{Float64}; ridge::Float64=1e-3, max_iter::Int=25)
    _, p = size(Z_obs)
    beta = zeros(Float64, p)
    p_bar = clamp(mean(y_obs), 1e-4, 1.0 - 1e-4)
    beta[1] = log(p_bar / (1.0 - p_bar))
    pen = fill(ridge, p)
    pen[1] = 1e-8
    H = Matrix{Float64}(undef, p, p)
    for _ in 1:max_iter
        eta = clamp.(Z_obs * beta, -20.0, 20.0)
        probs = 1.0 ./ (1.0 .+ exp.(-eta))
        w = max.(probs .* (1.0 .- probs), 1e-8)
        grad = Z_obs' * (y_obs .- probs) .- pen .* beta
        Zw = Z_obs .* w
        H .= Zw' * Z_obs
        @inbounds for j in 1:p
            H[j, j] += pen[j]
        end
        step = _mi_safe_inv_sym(H; ridge=0.0) * grad
        step_norm = maximum(abs.(step))
        if step_norm > 5.0
            step .*= (5.0 / step_norm)
        end
        beta .+= step
        maximum(abs.(step)) < 1e-6 && break
    end
    eta = clamp.(Z_obs * beta, -20.0, 20.0)
    probs = 1.0 ./ (1.0 .+ exp.(-eta))
    w = max.(probs .* (1.0 .- probs), 1e-8)
    H .= (Z_obs .* w)' * Z_obs
    @inbounds for j in 1:p
        H[j, j] += pen[j]
    end
    H_inv = _mi_safe_inv_sym(H; ridge=0.0)
    beta_star = _mi_draw_mvn(rng, beta, H_inv)
    eta_mis = clamp.(Z_mis * beta_star, -20.0, 20.0)
    p_mis = 1.0 ./ (1.0 .+ exp.(-eta_mis))
    out = Vector{Float64}(undef, size(Z_mis, 1))
    @inbounds for i in eachindex(out)
        out[i] = rand(rng) < p_mis[i] ? 1.0 : 0.0
    end
    return out
end

function _mi_poisson_pmm_draw(rng::AbstractRNG, Z_obs::Matrix{Float64}, y_obs::Vector{Float64},
                              Z_mis::Matrix{Float64}; k_donors::Int=5,
                              ridge::Float64=1e-3, max_iter::Int=25)
    _, p = size(Z_obs)
    beta = zeros(Float64, p)
    beta[1] = log(max(mean(y_obs), 1e-4))
    pen = fill(ridge, p)
    pen[1] = 1e-8
    H = Matrix{Float64}(undef, p, p)
    for _ in 1:max_iter
        eta = clamp.(Z_obs * beta, -12.0, 12.0)
        mu = exp.(eta)
        grad = Z_obs' * (y_obs .- mu) .- pen .* beta
        H .= (Z_obs .* mu)' * Z_obs
        @inbounds for j in 1:p
            H[j, j] += pen[j]
        end
        step = _mi_safe_inv_sym(H; ridge=0.0) * grad
        step_norm = maximum(abs.(step))
        if step_norm > 2.5
            step .*= (2.5 / step_norm)
        end
        beta .+= step
        maximum(abs.(step)) < 1e-6 && break
    end
    eta_obs = clamp.(Z_obs * beta, -12.0, 12.0)
    mu_obs = exp.(eta_obs)
    H .= (Z_obs .* mu_obs)' * Z_obs
    @inbounds for j in 1:p
        H[j, j] += pen[j]
    end
    H_inv = _mi_safe_inv_sym(H; ridge=0.0)
    beta_star = _mi_draw_mvn(rng, beta, H_inv)
    eta_star_mis = clamp.(Z_mis * beta_star, -12.0, 12.0)
    return _mi_pmm_match(rng, eta_obs, eta_star_mis, y_obs, k_donors)
end

# =============================================================================
# Engine 1: MICE / FCS & Type-1 PMM
# =============================================================================

function _mi_mice_one(rng::AbstractRNG, orig_X::Matrix{Float64},
                      target_cols::Vector{Int}, obs_rows::Vector{Vector{Int}},
                      mis_rows::Vector{Vector{Int}}, col_meta;
                      max_cycles::Int=10, k_donors::Int=5,
                      continuous_method::Symbol=:pmm,
                      preserve_domain::Bool=true,
                      is_pmm_only::Bool=false)::Matrix{Float64}
    n, K = size(orig_X)
    X = copy(orig_X)

    # Initialize every incomplete column with a proper ABB draw so predictor
    # uncertainty is reflected from cycle 1 onward.
    for j in 1:K
        isempty(mis_rows[j]) && continue
        if isempty(obs_rows[j])
            @inbounds for i in mis_rows[j]
                X[i, j] = 0.0
            end
        else
            y_obs = orig_X[obs_rows[j], j]
            init_vals = _mi_abb_draw(rng, y_obs, length(mis_rows[j]))
            @inbounds for (k, i) in enumerate(mis_rows[j])
                X[i, j] = init_vals[k]
            end
        end
    end

    # Visit incomplete target columns in ascending missingness order.
    visit_order = Int[j for j in target_cols if !isempty(mis_rows[j]) && !isempty(obs_rows[j])]
    sort!(visit_order; by=j -> length(mis_rows[j]))
    isempty(visit_order) && return _mi_restore_observed!(X, orig_X)

    n_cycles = is_pmm_only ? (length(visit_order) == 1 ? 1 : min(max_cycles, 5)) : max_cycles
    for _ in 1:n_cycles
        for j in visit_order
            o_idx = obs_rows[j]
            m_idx = mis_rows[j]
            y_obs = orig_X[o_idx, j]
            n_obs = length(o_idx)
            n_mis = length(m_idx)

            # All observed-at-least-once predictors other than j.
            pred_cols = Int[c for c in 1:K if c != j && !isempty(obs_rows[c])]
            if isempty(pred_cols) || n_obs <= 2
                vals = _mi_abb_draw(rng, y_obs, n_mis)
            else
                Z_obs, active, means, stds = _mi_build_design(X, o_idx, pred_cols)
                Z_mis = _mi_apply_design(X, m_idx, active, means, stds)
                if isempty(active)
                    vals = _mi_abb_draw(rng, y_obs, n_mis)
                elseif col_meta.is_bin[j] && !is_pmm_only
                    n_ones = count(==(1.0), y_obs)
                    if n_ones == 0 || n_ones == n_obs
                        vals = fill(n_ones == 0 ? 0.0 : 1.0, n_mis)
                    else
                        vals = _mi_logit_bayes_draw(rng, Z_obs, y_obs, Z_mis)
                    end
                elseif col_meta.is_count[j] && !is_pmm_only && n_obs >= 10 && maximum(y_obs) > 0.0
                    vals = _mi_poisson_pmm_draw(rng, Z_obs, y_obs, Z_mis; k_donors=k_donors)
                elseif continuous_method === :bayes_linear && !is_pmm_only &&
                       !col_meta.is_bin[j] && !col_meta.is_int[j] &&
                       !(preserve_domain && col_meta.tcode[j] in (4, 5, 6))
                    _, beta_star, sigma2_star = _mi_ridge_bayes_linear(rng, Z_obs, y_obs)
                    vals = Z_mis * beta_star .+ sqrt(sigma2_star) .* randn(rng, n_mis)
                else
                    beta_hat, beta_star, _ = _mi_ridge_bayes_linear(rng, Z_obs, y_obs)
                    y_hat_obs = Z_obs * beta_hat
                    y_star_mis = Z_mis * beta_star
                    vals = _mi_pmm_match(rng, y_hat_obs, y_star_mis, y_obs, k_donors)
                end
            end

            @inbounds for (k, i) in enumerate(m_idx)
                X[i, j] = vals[k]
            end
            if preserve_domain
                _mi_apply_domain!(@view(X[:, j]), @view(orig_X[:, j]),
                                  col_meta.tcode[j], col_meta.is_bin[j],
                                  col_meta.is_int[j], col_meta.is_nonneg_int[j],
                                  col_meta.min_pos[j])
            end
        end
    end

    # Leave non-target columns strictly at their original values (including NaNs).
    target_set = Set(target_cols)
    for j in 1:K
        if !(j in target_set)
            @inbounds for i in 1:n
                X[i, j] = orig_X[i, j]
            end
        end
    end
    return _mi_restore_observed!(X, orig_X)
end

# =============================================================================
# Engine 2: Multivariate Normal EM & Schafer (1997) Data Augmentation
# =============================================================================

function _mi_row_patterns(X::Matrix{Float64})
    n, K = size(X)
    pat_map = Dict{Vector{Int},Vector{Int}}()
    for i in 1:n
        o = Int[]
        @inbounds for j in 1:K
            isnan(X[i, j]) || push!(o, j)
        end
        rows = get!(pat_map, o, Int[])
        push!(rows, i)
    end
    out = Vector{Tuple{Vector{Int},Vector{Int},Vector{Int}}}()
    for (o, rows) in pat_map
        m = Int[j for j in 1:K if !(j in o)]
        push!(out, (o, m, rows))
    end
    return out
end

function _mi_em_mvn_fit(X::Matrix{Float64}; max_iter::Int=300, tol::Float64=1e-7,
                        ridge::Float64=1e-6)
    n, K = size(X)
    mu = zeros(Float64, K)
    var_init = ones(Float64, K)
    for j in 1:K
        vals = Float64[X[i, j] for i in 1:n if !isnan(X[i, j])]
        if !isempty(vals)
            mu[j] = mean(vals)
            v = length(vals) > 1 ? var(vals) : 1.0
            var_init[j] = (isfinite(v) && v > 1e-8) ? v : 1.0
        end
    end
    Sigma = Matrix{Float64}(Diagonal(var_init))
    patterns = _mi_row_patterns(X)
    n_active = sum(length(rows) for (o, _, rows) in patterns if !isempty(o); init=0)
    n_active == 0 && return (mu, Sigma, true, 0)

    T1 = zeros(Float64, K)
    T2 = zeros(Float64, K, K)
    y_hat = Vector{Float64}(undef, K)
    converged = false
    iters = 0
    for it in 1:max_iter
        iters = it
        fill!(T1, 0.0)
        fill!(T2, 0.0)
        for (o, m, rows) in patterns
            isempty(o) && continue
            if isempty(m)
                for i in rows
                    @inbounds for j in 1:K
                        y_hat[j] = X[i, j]
                    end
                    T1 .+= y_hat
                    mul!(T2, y_hat, y_hat', 1.0, 1.0)
                end
            else
                S_OO = Sigma[o, o]
                S_OO_inv = _mi_safe_inv_sym(S_OO; ridge=ridge)
                S_MO = Sigma[m, o]
                B_MO = S_MO * S_OO_inv
                C_MM = 0.5 .* ((Sigma[m, m] .- B_MO * S_MO') .+ (Sigma[m, m] .- B_MO * S_MO')')
                for i in rows
                    y_o = X[i, o]
                    y_m = mu[m] .+ B_MO * (y_o .- mu[o])
                    @inbounds for (k, j) in enumerate(o)
                        y_hat[j] = y_o[k]
                    end
                    @inbounds for (k, j) in enumerate(m)
                        y_hat[j] = y_m[k]
                    end
                    T1 .+= y_hat
                    mul!(T2, y_hat, y_hat', 1.0, 1.0)
                    @inbounds for (a, ja) in enumerate(m), (b, jb) in enumerate(m)
                        T2[ja, jb] += C_MM[a, b]
                    end
                end
            end
        end
        mu_new = T1 ./ n_active
        S_new = T2 ./ n_active .- mu_new * mu_new'
        S_new = 0.5 .* (S_new .+ S_new')
        scale = max(mean(abs.(diag(S_new))), 1.0)
        @inbounds for j in 1:K
            S_new[j, j] = max(S_new[j, j], ridge * scale)
        end
        denom = max(1.0, maximum(abs.(mu)), maximum(abs.(Sigma)))
        delta = max(maximum(abs.(mu_new .- mu)), maximum(abs.(S_new .- Sigma))) / denom
        mu = mu_new
        Sigma = S_new
        if delta < tol
            converged = true
            break
        end
    end
    return (mu, Sigma, converged, iters)
end

function _mi_da_mvn_one(rng::AbstractRNG, orig_X::Matrix{Float64},
                        mu0::Vector{Float64}, Sigma0::Matrix{Float64},
                        target_cols::Vector{Int}, col_meta;
                        max_cycles::Int=15, ridge::Float64=1e-6,
                        preserve_domain::Bool=true)::Matrix{Float64}
    n, K = size(orig_X)
    active_cols = Int[]
    const_vals = Dict{Int,Float64}()
    for j in 1:K
        vals = Float64[orig_X[i, j] for i in 1:n if !isnan(orig_X[i, j])]
        if isempty(vals)
            continue
        elseif length(vals) == 1 || maximum(vals) - minimum(vals) <= 1e-12
            const_vals[j] = vals[1]
        else
            push!(active_cols, j)
        end
    end

    X_out = copy(orig_X)
    target_set = Set(target_cols)
    for (j, cv) in const_vals
        if j in target_set
            @inbounds for i in 1:n
                if isnan(orig_X[i, j])
                    X_out[i, j] = cv
                end
            end
        end
    end
    isempty(active_cols) && return X_out

    Ka = length(active_cols)
    X_sub = orig_X[:, active_cols]
    patterns = _mi_row_patterns(X_sub)
    mu = mu0[active_cols]
    Sigma = Sigma0[active_cols, active_cols]
    Y_comp = copy(X_sub)

    n_cycles = max(max_cycles, 5)
    for _ in 1:n_cycles
        # I-step: conditional multivariate normal draw per missingness pattern.
        for (o, m, rows) in patterns
            isempty(m) && continue
            if isempty(o)
                L = _mi_safe_psd_sqrt(Sigma)
                for i in rows
                    Y_comp[i, :] = mu .+ L * randn(rng, Ka)
                end
            else
                S_OO = Sigma[o, o]
                S_OO_inv = _mi_safe_inv_sym(S_OO; ridge=ridge)
                S_MO = Sigma[m, o]
                B_MO = S_MO * S_OO_inv
                C_MM = Sigma[m, m] .- B_MO * S_MO'
                L_cond = _mi_safe_psd_sqrt(C_MM)
                nm = length(m)
                for i in rows
                    y_o = X_sub[i, o]
                    c_mu = mu[m] .+ B_MO * (y_o .- mu[o])
                    draw_m = c_mu .+ L_cond * randn(rng, nm)
                    @inbounds for (k, j) in enumerate(m)
                        Y_comp[i, j] = draw_m[k]
                    end
                end
            end
        end

        # P-step: exact Jeffreys-prior posterior draw of (Sigma, mu) | Y_comp.
        ybar = vec(mean(Y_comp; dims=1))
        C = Y_comp .- ybar'
        S = C' * C
        if n > Ka + 2
            Sigma = _mi_draw_inv_wishart(rng, Float64(n - 1), S)
        else
            idx = rand(rng, 1:n, n)
            Cb = Y_comp[idx, :] .- mean(Y_comp[idx, :]; dims=1)
            Sigma = 0.5 .* ((Cb' * Cb) ./ max(n - 1, 1) .+ ((Cb' * Cb) ./ max(n - 1, 1))')
            sc = max(mean(abs.(diag(Sigma))), 1.0)
            @inbounds for j in 1:Ka
                Sigma[j, j] += max(ridge, 1e-4) * sc
            end
        end
        mu = _mi_draw_mvn(rng, ybar, Sigma ./ n)
    end

    for (ka, j) in enumerate(active_cols)
        if j in target_set
            @inbounds for i in 1:n
                if isnan(orig_X[i, j])
                    X_out[i, j] = Y_comp[i, ka]
                end
            end
            if preserve_domain
                _mi_apply_domain!(@view(X_out[:, j]), @view(orig_X[:, j]),
                                  col_meta.tcode[j], col_meta.is_bin[j],
                                  col_meta.is_int[j], col_meta.is_nonneg_int[j],
                                  col_meta.min_pos[j])
            end
        end
    end
    return _mi_restore_observed!(X_out, orig_X)
end

# =============================================================================
# Engine 3: Panel Nuclear-Norm Matrix Completion Bootstrap (:mc_nnm_boot)
# =============================================================================

# Exact Candès, Sing-Long & Trzasko (2013, Theorem 1) effective degrees of freedom
# for rectangular singular value thresholding SVT_tau(Z) on a G × T_grid matrix.
function _mi_svt_df(sv::Vector{Float64}, tau::Float64, G::Int, T_grid::Int)::Float64
    isempty(sv) && return 0.0
    tau <= 0.0 && return Float64(G * T_grid)
    m = min(G, T_grid)
    M = max(G, T_grid)
    r = count(>(tau), sv)
    r == 0 && return 0.0
    df = 0.0
    @inbounds for k in 1:r
        sk = sv[k]
        df += 1.0 + Float64(M - m) * (sk - tau) / sk
    end
    @inbounds for i in 1:r
        si = sv[i]
        for j in (i + 1):m
            sj = j <= length(sv) ? sv[j] : 0.0
            if sj > tau
                # Algebraic simplification of 2*(si*(si-tau) - sj*(sj-tau))/(si^2 - sj^2)
                df += 2.0 * (1.0 - tau / (si + sj))
            else
                denom = si * si - sj * sj
                term = denom > 0.0 ? (si * (si - tau) / denom) : 0.5
                df += 2.0 * clamp(term, 0.0, 1.0)
            end
        end
    end
    return clamp(df, 0.0, Float64(G * T_grid))
end

function _mi_soft_impute_2way_sv(Y::Matrix{Float64}, W::Matrix{Float64}, lambda::Float64;
                                 alpha0::Union{Nothing,Vector{Float64}}=nothing,
                                 gamma0::Union{Nothing,Vector{Float64}}=nothing,
                                 L0::Union{Nothing,Matrix{Float64}}=nothing,
                                 max_iter::Int=200, tol::Float64=1e-7)
    G, T_grid = size(Y)
    w_max = maximum(W)
    if w_max <= 0.0
        return (zeros(Float64, G), zeros(Float64, T_grid), zeros(Float64, G, T_grid), 0, true, Float64[], 0.0)
    end
    W_norm = W ./ w_max
    lam_eff = lambda / w_max

    row_w = vec(sum(W_norm; dims=2))
    col_w = vec(sum(W_norm; dims=1))

    alpha = alpha0 === nothing ? zeros(Float64, G) : copy(alpha0)
    gamma = gamma0 === nothing ? zeros(Float64, T_grid) : copy(gamma0)
    L = L0 === nothing ? zeros(Float64, G, T_grid) : copy(L0)
    Z = zeros(Float64, G, T_grid)
    scale = max(sqrt(sum(abs2, W_norm .* Y) / max(count(>(0.0), W_norm), 1)), 1.0)
    converged = false
    iters = 0
    rank_eff = 0
    sv_last = Float64[]

    for it in 1:max_iter
        iters = it
        alpha_old = copy(alpha)
        gamma_old = copy(gamma)
        L_old = copy(L)

        # Update row fixed effects alpha_i
        @inbounds for i in 1:G
            if row_w[i] > 0.0
                s = 0.0
                for t in 1:T_grid
                    if W_norm[i, t] > 0.0
                        s += W_norm[i, t] * (Y[i, t] - gamma[t] - L[i, t])
                    end
                end
                alpha[i] = s / row_w[i]
            else
                alpha[i] = 0.0
            end
        end

        # Update column fixed effects gamma_t
        @inbounds for t in 1:T_grid
            if col_w[t] > 0.0
                s = 0.0
                for i in 1:G
                    if W_norm[i, t] > 0.0
                        s += W_norm[i, t] * (Y[i, t] - alpha[i] - L[i, t])
                    end
                end
                gamma[t] = s / col_w[t]
            else
                gamma[t] = 0.0
            end
        end

        # Proximal gradient step for L with Lipschitz constant 1.0
        @inbounds for t in 1:T_grid, i in 1:G
            if W_norm[i, t] > 0.0
                Z[i, t] = L[i, t] + W_norm[i, t] * (Y[i, t] - alpha[i] - gamma[t] - L[i, t])
            else
                Z[i, t] = L[i, t]
            end
        end
        F = svd(Z)
        sv_last = F.S
        s_shrunk = max.(F.S .- lam_eff, 0.0)
        rank_eff = count(>(0.0), s_shrunk)
        if rank_eff == 0
            fill!(L, 0.0)
        else
            L = (F.U[:, 1:rank_eff] .* s_shrunk[1:rank_eff]') * F.Vt[1:rank_eff, :]
        end

        # Change check
        diff_num = max(maximum(abs.(L .- L_old); init=0.0),
                       maximum(abs.(alpha .- alpha_old); init=0.0),
                       maximum(abs.(gamma .- gamma_old); init=0.0))
        if diff_num / scale < tol
            converged = true
            break
        end
    end
    return (alpha, gamma, L, rank_eff, converged, sv_last, lam_eff)
end

function _mi_soft_impute_2way(Y::Matrix{Float64}, W::Matrix{Float64}, lambda::Float64;
                              alpha0::Union{Nothing,Vector{Float64}}=nothing,
                              gamma0::Union{Nothing,Vector{Float64}}=nothing,
                              L0::Union{Nothing,Matrix{Float64}}=nothing,
                              max_iter::Int=200, tol::Float64=1e-7)
    alpha, gamma, L, rank_eff, converged, _, _ = _mi_soft_impute_2way_sv(
        Y, W, lambda; alpha0=alpha0, gamma0=gamma0, L0=L0, max_iter=max_iter, tol=tol)
    return (alpha, gamma, L, rank_eff, converged)
end

function _mi_select_lambda_cv(rng::AbstractRNG, Y::Matrix{Float64}, obs_mask::BitMatrix;
                              n_folds::Int=5, n_grid::Int=7)
    G, T_grid = size(Y)
    obs_idx = findall(obs_mask)
    n_obs = length(obs_idx)
    W_full = Float64.(obs_mask)
    # Initial residual spectral norm sets upper bound for lambda grid.
    a0, g0, _, _, _ = _mi_soft_impute_2way(Y, W_full, 1e12; max_iter=30, tol=1e-5)
    R0 = zeros(Float64, G, T_grid)
    @inbounds for idx in obs_idx
        i, t = Tuple(idx)
        R0[i, t] = Y[i, t] - a0[i] - g0[t]
    end
    smax = maximum(svdvals(R0); init=0.0)
    smax <= 1e-12 && return 0.0
    n_obs < 10 && return 0.1 * smax

    lam_grid = exp.(range(log(0.6 * smax), log(0.005 * smax); length=n_grid))
    k_folds = min(n_folds, max(2, n_obs ÷ 4))
    perm = randperm(rng, n_obs)
    mse = zeros(Float64, n_grid)
    for f in 1:k_folds
        val_pos = f:k_folds:n_obs
        W_tr = copy(W_full)
        val_idx = obs_idx[perm[val_pos]]
        for idx in val_idx
            W_tr[idx] = 0.0
        end
        a_w = nothing; g_w = nothing; L_w = nothing
        for (li, lam) in enumerate(lam_grid)
            a_w, g_w, L_w, _, _ = _mi_soft_impute_2way(
                Y, W_tr, lam; alpha0=a_w, gamma0=g_w, L0=L_w, max_iter=60, tol=1e-5,
            )
            err = 0.0
            for idx in val_idx
                i, t = Tuple(idx)
                pred = a_w[i] + g_w[t] + L_w[i, t]
                d = Y[i, t] - pred
                err += d * d
            end
            mse[li] += err
        end
    end
    return lam_grid[argmin(mse)]
end

function _mi_mc_nnm_boot(pd::PanelData{T}, orig_X::Matrix{Float64},
                         target_cols::Vector{Int}, sub_seeds::Vector{UInt64},
                         cv_seed::UInt64, col_meta;
                         lambda::Union{Nothing,Real}=nothing,
                         preserve_domain::Bool=true,
                         threaded::Bool=true) where {T<:AbstractFloat}
    M = length(sub_seeds)
    n, K = size(orig_X)
    G = pd.n_groups
    u_times = sort!(unique(pd.time_id))
    T_grid = length(u_times)
    t_map = Dict{Int,Int}(tv => idx for (idx, tv) in enumerate(u_times))

    # Build grid coordinate map once.
    row_g = pd.group_id
    row_t = Int[t_map[pd.time_id[i]] for i in 1:n]

    # Pre-fit baseline two-way FE + Soft-Impute once per incomplete target variable.
    cv_rng = Random.Xoshiro(cv_seed)
    n_t = length(target_cols)
    Y_grids = Vector{Matrix{Float64}}(undef, n_t)
    obs_masks = Vector{BitMatrix}(undef, n_t)
    lam_vec = Vector{Float64}(undef, n_t)
    a0_vec = Vector{Vector{Float64}}(undef, n_t)
    g0_vec = Vector{Vector{Float64}}(undef, n_t)
    L0_vec = Vector{Matrix{Float64}}(undef, n_t)
    resid_pools = Vector{Vector{Float64}}(undef, n_t)
    all_conv = true

    for (ti, j) in enumerate(target_cols)
        Y = zeros(Float64, G, T_grid)
        obs = falses(G, T_grid)
        has_miss = false
        @inbounds for i in 1:n
            v = orig_X[i, j]
            if isnan(v)
                has_miss = true
            else
                Y[row_g[i], row_t[i]] = v
                obs[row_g[i], row_t[i]] = true
            end
        end
        Y_grids[ti] = Y
        obs_masks[ti] = obs
        if !has_miss || !any(obs) || G < 2 || T_grid < 2
            lam_vec[ti] = 0.0
            a0_vec[ti] = zeros(Float64, G)
            g0_vec[ti] = zeros(Float64, T_grid)
            L0_vec[ti] = zeros(Float64, G, T_grid)
            resid_pools[ti] = Float64[]
            continue
        end
        lam = lambda === nothing ? _mi_select_lambda_cv(cv_rng, Y, obs) : Float64(lambda)
        lam_vec[ti] = lam
        a0, g0, L0, _, conv, sv_last, lam_eff = _mi_soft_impute_2way_sv(Y, Float64.(obs), lam; max_iter=200, tol=1e-7)
        all_conv = all_conv && conv
        a0_vec[ti] = a0
        g0_vec[ti] = g0
        L0_vec[ti] = L0
        obs_idx = findall(obs)
        e_vec = Float64[Y[idx] - (a0[idx[1]] + g0[idx[2]] + L0[idx]) for idx in obs_idx]
        e_mean = mean(e_vec)
        e_vec .-= e_mean
        n_obs = length(e_vec)
        # Candès, Sing-Long & Trzasko (2013) shrunk SVT effective DoF avoids the
        # hard-rank explosion (up to sqrt(n_obs)) under CV-selected soft thresholding.
        df_svt = _mi_svt_df(sv_last, lam_eff, G, T_grid)
        df_eff = Float64(G + T_grid - 1) + df_svt
        denom_df = Float64(n_obs) - df_eff
        inflate = denom_df > 0.0 ? min(sqrt(Float64(n_obs) / denom_df), 2.0) : 1.0
        if maximum(abs.(e_vec); init=0.0) <= 1e-12
            resid_pools[ti] = Float64[]
        else
            resid_pools[ti] = e_vec .* inflate
        end
    end

    mats = Vector{Matrix{Float64}}(undef, M)
    conv_flags = fill(true, M)
    _parallel_for(1:M; threaded=threaded) do m
        rng_m = Random.Xoshiro(sub_seeds[m])
        Xm = copy(orig_X)
        w_entity = -log.(max.(rand(rng_m, G), 1e-12))
        w_entity ./= mean(w_entity)
        c_m = true
        for (ti, j) in enumerate(target_cols)
            obs = obs_masks[ti]
            Y = Y_grids[ti]
            if !any(i -> isnan(orig_X[i, j]), 1:n)
                continue
            end
            if !any(obs)
                continue
            end
            if G < 2 || T_grid < 2
                obs_vals = Float64[orig_X[i, j] for i in 1:n if !isnan(orig_X[i, j])]
                mis_rows = Int[i for i in 1:n if isnan(orig_X[i, j])]
                draws = _mi_abb_draw(rng_m, obs_vals, length(mis_rows))
                @inbounds for (k, i) in enumerate(mis_rows)
                    Xm[i, j] = draws[k]
                end
                continue
            end
            W_boot = Float64.(obs) .* w_entity
            a_m, g_m, L_m, _, conv_v = _mi_soft_impute_2way(
                Y, W_boot, lam_vec[ti];
                alpha0=a0_vec[ti], gamma0=g0_vec[ti], L0=L0_vec[ti],
                max_iter=150, tol=1e-6,
            )
            c_m = c_m && conv_v
            epool = resid_pools[ti]
            ne = length(epool)
            @inbounds for i in 1:n
                if isnan(orig_X[i, j])
                    gi = row_g[i]
                    ti_idx = row_t[i]
                    pred = a_m[gi] + g_m[ti_idx] + L_m[gi, ti_idx]
                    e_star = ne == 0 ? 0.0 : epool[rand(rng_m, 1:ne)]
                    Xm[i, j] = pred + e_star
                end
            end
            if preserve_domain
                _mi_apply_domain!(@view(Xm[:, j]), @view(orig_X[:, j]),
                                  col_meta.tcode[j], col_meta.is_bin[j],
                                  col_meta.is_int[j], col_meta.is_nonneg_int[j],
                                  col_meta.min_pos[j])
            end
        end
        mats[m] = _mi_restore_observed!(Xm, orig_X)
        conv_flags[m] = c_m
    end
    return mats, all_conv && all(conv_flags)
end

# =============================================================================
# Engine 4: State-Space Simulation Smoother MI (:kalman_*, :dfm)
# =============================================================================

function _mi_linear_fill_vec(y::AbstractVector{Float64})::Vector{Float64}
    out = copy(y)
    obs = findall(!isnan, out)
    isempty(obs) && return zeros(Float64, length(out))
    first_o = obs[1]
    last_o = obs[end]
    @inbounds for i in 1:(first_o - 1)
        out[i] = out[first_o]
    end
    @inbounds for i in (last_o + 1):length(out)
        out[i] = out[last_o]
    end
    for k in 1:(length(obs) - 1)
        a = obs[k]
        b = obs[k + 1]
        if b > a + 1
            ya = out[a]
            yb = out[b]
            inv_span = 1.0 / (b - a)
            @inbounds for i in (a + 1):(b - 1)
                out[i] = ya + (i - a) * inv_span * (yb - ya)
            end
        end
    end
    return out
end

# Build Harvey (1989) exact state-space model for ARIMA(p, d, q) with NaN support.
function _mi_fit_arima_ssm(y_col::Vector{Float64}, p::Int, d::Int, q::Int)
    p >= 0 && d >= 0 && q >= 0 || throw(ArgumentError("ARIMA orders (p, d, q) must be non-negative"))
    d <= 2 || throw(ArgumentError("ARIMA differencing order d for :kalman_arima must be 0, 1, or 2, got $d"))
    y_fill = _mi_linear_fill_vec(y_col)
    c_hat = 0.0
    mu_obs = d == 0 ? mean(y_fill) : 0.0
    phi = zeros(Float64, p)
    theta = zeros(Float64, q)
    sigma2 = max(var(diff(y_fill)), 1e-4)
    try
        am = estimate_arima(y_fill, p, d, q; include_intercept=(d == 0))
        c_hat = Float64(am.c)
        phi = Float64.(am.phi)
        theta = Float64.(am.theta)
        sigma2 = max(Float64(am.sigma2), 1e-8)
        if d == 0
            denom = 1.0 - sum(phi)
            mu_obs = abs(denom) > 1e-8 ? c_hat / denom : mean(y_fill)
        end
    catch
        if p >= 1
            yd = d == 0 ? y_fill .- mean(y_fill) : (d == 1 ? diff(y_fill) : diff(diff(y_fill)))
            if length(yd) >= 3 && var(yd) > 1e-12
                r1 = clamp(dot(yd[1:(end - 1)], yd[2:end]) / max(dot(yd, yd), 1e-12), -0.95, 0.95)
                phi[1] = r1
                sigma2 = max(var(yd) * (1.0 - r1 * r1), 1e-6)
            end
        end
        d == 0 && (mu_obs = mean(y_fill))
    end

    r = max(p, q + 1, 1)
    phi_ext = zeros(Float64, r)
    @inbounds for i in 1:p
        phi_ext[i] = phi[i]
    end
    theta_ext = zeros(Float64, r)
    theta_ext[1] = 1.0
    @inbounds for i in 1:q
        theta_ext[i + 1] = theta[i]
    end

    m = d + r
    Tt = zeros(Float64, m, m)
    R_mat = zeros(Float64, m, 1)
    Z = zeros(Float64, 1, m)
    Z[1, 1] = 1.0
    c_state = zeros(Float64, m)
    d_obs = zeros(Float64, 1)

    if d == 0
        d_obs[1] = mu_obs
        for i in 1:r
            Tt[i, 1] = phi_ext[i]
            if i < r
                Tt[i, i + 1] = 1.0
            end
            R_mat[i, 1] = theta_ext[i]
        end
    elseif d == 1
        c_state[1] = c_hat
        Tt[1, 1] = 1.0
        Tt[1, 2] = phi_ext[1]
        if r >= 2
            Tt[1, 3] = 1.0
        end
        R_mat[1, 1] = 1.0
        for i in 1:r
            Tt[1 + i, 2] = phi_ext[i]
            if i < r
                Tt[1 + i, 2 + i] = 1.0
            end
            R_mat[1 + i, 1] = theta_ext[i]
        end
    else # d == 2
        c_state[1] = c_hat
        c_state[2] = c_hat
        Tt[1, 1] = 1.0; Tt[1, 2] = 1.0; Tt[1, 3] = phi_ext[1]
        Tt[2, 2] = 1.0; Tt[2, 3] = phi_ext[1]
        if r >= 2
            Tt[1, 4] = 1.0
            Tt[2, 4] = 1.0
        end
        R_mat[1, 1] = 1.0
        R_mat[2, 1] = 1.0
        for i in 1:r
            Tt[2 + i, 3] = phi_ext[i]
            if i < r
                Tt[2 + i, 3 + i] = 1.0
            end
            R_mat[2 + i, 1] = theta_ext[i]
        end
    end

    H = zeros(Float64, 1, 1)
    Q = reshape([sigma2], 1, 1)
    init_mode = d == 0 ? :stationary : :kappa
    spec = StateSpaceModel(Z, H, Tt, Q; d=d_obs, c=c_state, R=R_mat, init_mode=init_mode)
    return estimate_statespace(reshape(y_col, :, 1), spec)
end

# Extract observation draws (T_obs × n_obs × M) from kalman_simulation_smoother(...; draw_obs=true).
function _mi_extract_obs_draws(sim, T_obs::Int, n_obs::Int, M::Int)::Vector{Matrix{Float64}}
    raw = sim.obs
    size(raw) == (T_obs, n_obs, M) || throw(ArgumentError(
        "Unexpected kalman_simulation_smoother obs shape $(size(raw)); expected ($T_obs, $n_obs, $M)"))
    return Matrix{Float64}[Float64.(raw[:, :, m]) for m in 1:M]
end

function _mi_seed_int(u::UInt64)::Int
    return Int(u & 0x7fffffffffffffff)
end

function _mi_ssm_impute_col(y_col::Vector{Float64}, eff_method::Symbol, freq::Frequency,
                            M::Int, seed_int::Int;
                            s::Union{Nothing,Int}=nothing,
                            seasonal::Symbol=:dummy,
                            p_ar::Int=1, d_ar::Int=1, q_ar::Int=0,
                            threaded::Bool=true)::Tuple{Vector{Vector{Float64}},Bool}
    T_obs = length(y_col)
    obs_idx = findall(!isnan, y_col)
    if length(obs_idx) == T_obs
        return ([copy(y_col) for _ in 1:M], true)
    end
    if length(obs_idx) < 2
        rng_f = Random.Xoshiro(seed_int)
        vals = isempty(obs_idx) ? Float64[0.0] : y_col[obs_idx]
        draws = Vector{Vector{Float64}}(undef, M)
        for m in 1:M
            ym = copy(y_col)
            mis = findall(isnan, ym)
            fill_v = _mi_abb_draw(rng_f, vals, length(mis))
            @inbounds for (k, i) in enumerate(mis)
                ym[i] = fill_v[k]
            end
            draws[m] = ym
        end
        return (draws, true)
    end

    ssm = if eff_method === :kalman_trend
        estimate_local_linear_trend(y_col)
    elseif eff_method === :kalman_bsm
        s_eff = s === nothing ? _mi_seasonal_period(freq) : s
        if s_eff < 2 || T_obs < s_eff + 2
            estimate_local_linear_trend(y_col)
        else
            estimate_basic_structural(y_col; s=s_eff, seasonal=seasonal)
        end
    else
        _mi_fit_arima_ssm(y_col, p_ar, d_ar, q_ar)
    end
    sim = kalman_simulation_smoother(ssm; n_draws=M, draw_obs=true, seed=seed_int, threaded=threaded)
    obs_mats = _mi_extract_obs_draws(sim, T_obs, 1, M)
    draws = Vector{Vector{Float64}}(undef, M)
    for m in 1:M
        ym = copy(y_col)
        @inbounds for i in 1:T_obs
            if isnan(y_col[i])
                ym[i] = obs_mats[m][i, 1]
            end
        end
        draws[m] = ym
    end
    return (draws, ssm.converged)
end

# NaN-preserving forward FRED tcode transformation for :dfm stationarization.
function _mi_dfm_tcode_forward(X::Matrix{Float64}, tcodes::Vector{Int},
                                p_eff::Int)::Tuple{Matrix{Float64},Vector{Int}}
    T_obs, N = size(X)
    Y_tr = fill(NaN, T_obs, N)
    eff = copy(tcodes)
    for j in 1:N
        col = @view X[:, j]
        tc = eff[j]
        # Demote log codes when any observed entry is non-positive.
        if tc in (4, 5, 6)
            has_nonpos = false
            @inbounds for t in 1:T_obs
                v = col[t]
                if isfinite(v) && v <= 0.0
                    has_nonpos = true
                    break
                end
            end
            has_nonpos && (tc -= 3)
        elseif tc == 7
            bad_t7 = false
            @inbounds for t in 1:T_obs
                v = col[t]
                if isfinite(v) && v <= 0.0
                    bad_t7 = true
                    break
                end
            end
            bad_t7 && (tc = 1)
        end
        tmp = fill(NaN, T_obs)
        if tc == 1
            copyto!(tmp, col)
        elseif tc == 2
            @inbounds for t in 2:T_obs
                if isfinite(col[t]) && isfinite(col[t - 1])
                    tmp[t] = col[t] - col[t - 1]
                end
            end
        elseif tc == 3
            @inbounds for t in 3:T_obs
                if isfinite(col[t]) && isfinite(col[t - 1]) && isfinite(col[t - 2])
                    tmp[t] = col[t] - 2.0 * col[t - 1] + col[t - 2]
                end
            end
        elseif tc == 4
            @inbounds for t in 1:T_obs
                isfinite(col[t]) && (tmp[t] = log(col[t]))
            end
        elseif tc == 5
            @inbounds for t in 2:T_obs
                if isfinite(col[t]) && isfinite(col[t - 1])
                    tmp[t] = log(col[t]) - log(col[t - 1])
                end
            end
        elseif tc == 6
            @inbounds for t in 3:T_obs
                if isfinite(col[t]) && isfinite(col[t - 1]) && isfinite(col[t - 2])
                    tmp[t] = log(col[t]) - 2.0 * log(col[t - 1]) + log(col[t - 2])
                end
            end
        elseif tc == 7
            @inbounds for t in 3:T_obs
                if isfinite(col[t]) && isfinite(col[t - 1]) && isfinite(col[t - 2])
                    r1 = col[t] / col[t - 1] - 1.0
                    r0 = col[t - 1] / col[t - 2] - 1.0
                    tmp[t] = r1 - r0
                end
            end
        else
            tc = 1
            copyto!(tmp, col)
        end
        n_fin = count(isfinite, tmp)
        if tc != 1 && n_fin < max(p_eff + 3, 4)
            eff[j] = 1
            copyto!(@view(Y_tr[:, j]), col)
        else
            eff[j] = tc
            copyto!(@view(Y_tr[:, j]), tmp)
        end
    end
    return Y_tr, eff
end

function _mi_reconstruct_d1_bridge!(z::Vector{Float64}, dz_sm::Vector{Float64},
                                    obs_mask::Vector{Bool})
    n = length(z)
    first_obs = findfirst(obs_mask)
    last_obs = findlast(obs_mask)
    first_obs === nothing && return z
    @inbounds for t in (first_obs - 1):-1:1
        dt = isfinite(dz_sm[t + 1]) ? dz_sm[t + 1] : 0.0
        z[t] = z[t + 1] - dt
    end
    @inbounds for t in (last_obs + 1):n
        dt = isfinite(dz_sm[t]) ? dz_sm[t] : 0.0
        z[t] = z[t - 1] + dt
    end
    t = first_obs + 1
    while t <= last_obs
        if !obs_mask[t]
            a = t
            b = t
            while b <= last_obs && !obs_mask[b]
                b += 1
            end
            b -= 1
            n_steps = b - a + 2
            sum_dz = 0.0
            @inbounds for s in a:(b + 1)
                sum_dz += isfinite(dz_sm[s]) ? dz_sm[s] : 0.0
            end
            adj = ((z[b + 1] - z[a - 1]) - sum_dz) / n_steps
            @inbounds for s in a:b
                ds = isfinite(dz_sm[s]) ? dz_sm[s] : 0.0
                z[s] = z[s - 1] + ds + adj
            end
            t = b + 2
        else
            t += 1
        end
    end
    return z
end

function _mi_reconstruct_d2_ls!(z::Vector{Float64}, d2_sm::Vector{Float64},
                                obs_mask::Vector{Bool})
    n = length(z)
    miss_idx = findall(!, obs_mask)
    isempty(miss_idx) && return z
    n_obs = n - length(miss_idx)
    if n_obs < 2 || n < 3
        z_lin = _mi_linear_fill_vec(z)
        copyto!(z, z_lin)
        return z
    end
    miss_map = zeros(Int, n)
    for (k, i) in enumerate(miss_idx)
        miss_map[i] = k
    end
    n_m = length(miss_idx)
    rows_I = Int[]
    cols_J = Int[]
    vals_V = Float64[]
    rhs = Float64[]
    eq = 0
    for t in 3:n
        isfinite(d2_sm[t]) || continue
        eq += 1
        target = d2_sm[t]
        for (idx, coef) in ((t, 1.0), (t - 1, -2.0), (t - 2, 1.0))
            if obs_mask[idx]
                target -= coef * z[idx]
            else
                push!(rows_I, eq)
                push!(cols_J, miss_map[idx])
                push!(vals_V, coef)
            end
        end
        push!(rhs, target)
    end
    if eq == 0
        copyto!(z, _mi_linear_fill_vec(z))
        return z
    end
    A = sparse(rows_I, cols_J, vals_V, eq, n_m)
    ATA = Matrix(A' * A) + 1e-10 * I
    z_m = ATA \ (A' * rhs)
    @inbounds for (k, idx) in enumerate(miss_idx)
        z[idx] = z_m[k]
    end
    return z
end

function _mi_reconstruct_col_tcode!(out_col::AbstractVector{Float64}, orig_col::Vector{Float64},
                                    sim_tr::Vector{Float64}, tc::Int)
    T_obs = length(orig_col)
    obs_mask = Vector{Bool}(isfinite.(orig_col))
    any(obs_mask) || return out_col
    any(!, obs_mask) || return out_col
    if tc == 1
        @inbounds for t in 1:T_obs
            obs_mask[t] || (out_col[t] = sim_tr[t])
        end
    elseif tc == 4
        @inbounds for t in 1:T_obs
            obs_mask[t] || (out_col[t] = exp(clamp(sim_tr[t], -700.0, 700.0)))
        end
    elseif tc == 2
        z = copy(orig_col)
        _mi_reconstruct_d1_bridge!(z, sim_tr, obs_mask)
        @inbounds for t in 1:T_obs
            obs_mask[t] || (out_col[t] = z[t])
        end
    elseif tc == 5
        z = [obs_mask[t] ? log(orig_col[t]) : NaN for t in 1:T_obs]
        _mi_reconstruct_d1_bridge!(z, sim_tr, obs_mask)
        @inbounds for t in 1:T_obs
            obs_mask[t] || (out_col[t] = exp(clamp(z[t], -700.0, 700.0)))
        end
    elseif tc == 3
        z = copy(orig_col)
        _mi_reconstruct_d2_ls!(z, sim_tr, obs_mask)
        @inbounds for t in 1:T_obs
            obs_mask[t] || (out_col[t] = z[t])
        end
    elseif tc == 6
        z = [obs_mask[t] ? log(orig_col[t]) : NaN for t in 1:T_obs]
        _mi_reconstruct_d2_ls!(z, sim_tr, obs_mask)
        @inbounds for t in 1:T_obs
            obs_mask[t] || (out_col[t] = exp(clamp(z[t], -700.0, 700.0)))
        end
    elseif tc == 7
        # Reconstruct percentage changes r_t from simulated Δr_t, then bridge log(x_t).
        r_obs = fill(NaN, T_obs)
        r_mask = falses(T_obs)
        @inbounds for t in 2:T_obs
            if obs_mask[t] && obs_mask[t - 1] && orig_col[t - 1] != 0.0
                r_obs[t] = orig_col[t] / orig_col[t - 1] - 1.0
                r_mask[t] = true
            end
        end
        if any(r_mask)
            r_rec = copy(r_obs)
            _mi_reconstruct_d1_bridge!(r_rec, sim_tr, Vector{Bool}(r_mask))
            if all(t -> isfinite(r_rec[t]) && (1.0 + r_rec[t] > 0.0), 2:T_obs)
                dz = fill(0.0, T_obs)
                @inbounds for t in 2:T_obs
                    dz[t] = log(1.0 + r_rec[t])
                end
                z = [obs_mask[t] ? log(orig_col[t]) : NaN for t in 1:T_obs]
                _mi_reconstruct_d1_bridge!(z, dz, obs_mask)
                @inbounds for t in 1:T_obs
                    obs_mask[t] || (out_col[t] = exp(clamp(z[t], -700.0, 700.0)))
                end
                return out_col
            end
        end
        z_lin = _mi_linear_fill_vec(orig_col)
        @inbounds for t in 1:T_obs
            obs_mask[t] || (out_col[t] = z_lin[t])
        end
    end
    return out_col
end

function _mi_dfm_impute_ts(d::TimeSeriesData, orig_X::Matrix{Float64},
                           target_cols::Vector{Int}, M::Int,
                           sub_seeds::Vector{UInt64}, col_meta;
                           r::Union{Nothing,Int}=nothing,
                           p::Union{Nothing,Int}=nothing,
                           preserve_domain::Bool=true,
                           tcode_transform::Bool=true,
                           s::Union{Nothing,Int}=nothing,
                           seasonal::Symbol=:dummy,
                           p_ar::Int=1, d_ar::Int=1, q_ar::Int=0,
                           threaded::Bool=true)
    T_obs, K = size(orig_X)
    # Identify non-constant columns with >= 2 observed values for DFM.
    active = Int[]
    const_vals = Dict{Int,Float64}()
    for j in 1:K
        vals = Float64[orig_X[i, j] for i in 1:T_obs if !isnan(orig_X[i, j])]
        if length(vals) < 2
            isempty(vals) || (const_vals[j] = vals[1])
        elseif maximum(vals) - minimum(vals) <= 1e-12
            const_vals[j] = vals[1]
        else
            push!(active, j)
        end
    end

    mats = [copy(orig_X) for _ in 1:M]
    target_set = Set(target_cols)
    for (j, cv) in const_vals
        if j in target_set
            for m in 1:M
                @inbounds for i in 1:T_obs
                    if isnan(orig_X[i, j])
                        mats[m][i, j] = cv
                    end
                end
            end
        end
    end

    Na = length(active)
    if Na == 0
        return mats, true
    elseif Na == 1
        j = active[1]
        if j in target_set && any(i -> isnan(orig_X[i, j]), 1:T_obs)
            draws_j, conv_j = _mi_ssm_impute_col(
                orig_X[:, j], :kalman_trend, d.frequency, M, _mi_seed_int(sub_seeds[1]);
                s=s, seasonal=seasonal, p_ar=p_ar, d_ar=d_ar, q_ar=q_ar, threaded=threaded,
            )
            for m in 1:M
                mats[m][:, j] = draws_j[m]
                if preserve_domain
                    _mi_apply_domain!(@view(mats[m][:, j]), @view(orig_X[:, j]),
                                      col_meta.tcode[j], col_meta.is_bin[j],
                                      col_meta.is_int[j], col_meta.is_nonneg_int[j],
                                      col_meta.min_pos[j])
                end
                _mi_restore_observed!(mats[m], orig_X)
            end
            return mats, conv_j
        end
        return mats, true
    end

    p_eff = p === nothing ? 1 : p
    Y_sub = orig_X[:, active]
    use_tcode = tcode_transform && any(j -> d.tcode[j] in 2:7, active)
    Y_model, eff_tcodes = if use_tcode
        _mi_dfm_tcode_forward(Y_sub, d.tcode[active], p_eff)
    else
        Y_sub, ones(Int, Na)
    end

    # Exclude columns that became constant or too sparse after tcode differencing.
    fit_local = Int[]
    const_tr = Dict{Int,Float64}()
    for ka in 1:Na
        vals = Float64[Y_model[i, ka] for i in 1:T_obs if isfinite(Y_model[i, ka])]
        if length(vals) < 2
            isempty(vals) || (const_tr[ka] = vals[1])
        elseif maximum(vals) - minimum(vals) <= 1e-12
            const_tr[ka] = vals[1]
        else
            push!(fit_local, ka)
        end
    end
    for (ka, cv) in const_tr
        j = active[ka]
        j in target_set || continue
        sim_const = fill(cv, T_obs)
        for m in 1:M
            _mi_reconstruct_col_tcode!(@view(mats[m][:, j]), orig_X[:, j], sim_const, eff_tcodes[ka])
        end
    end

    Nf = length(fit_local)
    conv_all = true
    if Nf == 1
        ka = fit_local[1]
        j = active[ka]
        if j in target_set && any(i -> isnan(orig_X[i, j]), 1:T_obs)
            draws_j, conv_j = _mi_ssm_impute_col(
                orig_X[:, j], :kalman_trend, d.frequency, M, _mi_seed_int(sub_seeds[1]);
                s=s, seasonal=seasonal, p_ar=p_ar, d_ar=d_ar, q_ar=q_ar, threaded=threaded,
            )
            conv_all = conv_j
            for m in 1:M
                mats[m][:, j] = draws_j[m]
            end
        end
    elseif Nf >= 2
        r_eff = r === nothing ? min(2, Nf - 1) : min(r, Nf)
        r_eff = max(r_eff, 1)
        Y_fit = Y_model[:, fit_local]
        if T_obs <= p_eff + 1
            for (kf, ka) in enumerate(fit_local)
                j = active[ka]
                (j in target_set && any(i -> isnan(orig_X[i, j]), 1:T_obs)) || continue
                seed_j = _mi_seed_int(sub_seeds[mod1(kf, M)])
                draws_j, conv_j = _mi_ssm_impute_col(
                    orig_X[:, j], :kalman_trend, d.frequency, M, seed_j; threaded=threaded,
                )
                conv_all = conv_all && conv_j
                for m in 1:M
                    mats[m][:, j] = draws_j[m]
                end
            end
        else
            ndfm = _estimate_nowcast_dfm_core(
                Y_fit, Nf, 0;
                r=r_eff, p=p_eff, max_iter=100,
                strict_init=false, warn_nonconvergence=false,
            )
            sim = kalman_simulation_smoother(
                ndfm; n_draws=M, draw_obs=true,
                seed=_mi_seed_int(sub_seeds[1]), threaded=threaded,
            )
            obs_mats = _mi_extract_obs_draws(sim, T_obs, Nf, M)
            conv_all = ndfm.converged
            for m in 1:M
                for (kf, ka) in enumerate(fit_local)
                    j = active[ka]
                    j in target_set || continue
                    _mi_reconstruct_col_tcode!(
                        @view(mats[m][:, j]), orig_X[:, j],
                        obs_mats[m][:, kf], eff_tcodes[ka],
                    )
                end
            end
        end
    end

    for m in 1:M
        for j in target_cols
            if preserve_domain
                _mi_apply_domain!(@view(mats[m][:, j]), @view(orig_X[:, j]),
                                  col_meta.tcode[j], col_meta.is_bin[j],
                                  col_meta.is_int[j], col_meta.is_nonneg_int[j],
                                  col_meta.min_pos[j])
            end
        end
        _mi_restore_observed!(mats[m], orig_X)
    end
    return mats, conv_all
end

function _mi_ssm_impute_panel(pd::PanelData, orig_X::Matrix{Float64},
                              target_cols::Vector{Int}, eff_method::Symbol,
                              M::Int, col_seeds::Vector{UInt64}, col_meta;
                              s::Union{Nothing,Int}=nothing,
                              seasonal::Symbol=:dummy,
                              p_ar::Int=1, d_ar::Int=1, q_ar::Int=0,
                              preserve_domain::Bool=true,
                              threaded::Bool=true)
    n, _ = size(orig_X)
    mats = [copy(orig_X) for _ in 1:M]
    conv_all = true
    seed_pos = 0
    for g in 1:pd.n_groups
        rows = findall(==(g), pd.group_id)
        isempty(rows) && continue
        sort!(rows; by=i -> pd.time_id[i])
        for j in target_cols
            seed_pos += 1
            y_g = orig_X[rows, j]
            any(isnan, y_g) || continue
            seed_int = _mi_seed_int(col_seeds[mod1(seed_pos, length(col_seeds))])
            draws_g, conv_g = _mi_ssm_impute_col(
                y_g, eff_method, pd.frequency, M, seed_int;
                s=s, seasonal=seasonal, p_ar=p_ar, d_ar=d_ar, q_ar=q_ar,
                threaded=threaded,
            )
            conv_all = conv_all && conv_g
            for m in 1:M
                @inbounds for (k, r_idx) in enumerate(rows)
                    mats[m][r_idx, j] = draws_g[m][k]
                end
            end
        end
    end
    for m in 1:M
        for j in target_cols
            if preserve_domain
                _mi_apply_domain!(@view(mats[m][:, j]), @view(orig_X[:, j]),
                                  col_meta.tcode[j], col_meta.is_bin[j],
                                  col_meta.is_int[j], col_meta.is_nonneg_int[j],
                                  col_meta.min_pos[j])
            end
        end
        _mi_restore_observed!(mats[m], orig_X)
    end
    return mats, conv_all
end

# =============================================================================
# Public API: impute_multiple
# =============================================================================

"""
    impute_multiple(d::D; M=20, method=:auto, vars=nothing, max_cycles=10,
                    k_donors=5, continuous_method=:pmm, preserve_domain=true,
                    r=nothing, p=nothing, lambda=nothing, tcode_transform=true,
                    fill_edges=true, max_gap=nothing, s=nothing, seasonal=:dummy,
                    p_ar=1, d_ar=1, q_ar=0, rng=nothing, seed=nothing,
                    threaded=true) -> MultipleImputationData{D,T}

Generate ``M`` stochastic completed datasets from the predictive distribution of
missing observations in `d` for subsequent pooling via [`pool_mi`](@ref).

Draws `M` `UInt64` sub-seeds sequentially from the resolved RNG before any
parallel execution, guaranteeing bit-exact single-thread versus multi-thread
(`1T == NT`) reproducibility whenever `seed` is supplied.

# Arguments
- `d::D`: input data container (`TimeSeriesData`, `PanelData`, or `CrossSectionData`).

# Keyword Arguments
- `M::Int=20`: number of completed datasets (must satisfy `M >= 2`).
- `method::Symbol=:auto`: multiple-imputation engine (`:auto`, `:mice`, `:pmm`,
  `:em_mvn`, `:dfm`, `:kalman_trend`, `:kalman_bsm`, `:kalman_arima`,
  `:mc_nnm_boot`, `:hot_deck`).
- `vars=nothing`: subset of variables to impute (`nothing` imputes all columns).
- `max_cycles::Int=10`: chained-equation cycles (`:mice`/`:pmm`) or Data
  Augmentation iterations (`:em_mvn`).
- `k_donors::Int=5`: donor neighborhood size for Type-1 PMM matching.
- `continuous_method::Symbol=:pmm`: conditional model for continuous variables
  in `:mice` (`:pmm` or `:bayes_linear`).
- `preserve_domain::Bool=true`: preserve binary `{0, 1}`, integer, and
  `tcode ∈ (4, 5, 6)` positivity constraints on imputed cells.
- `r::Union{Nothing,Int}=nothing`: latent factor count for `:dfm`.
- `p::Union{Nothing,Int}=nothing`: factor VAR lag order for `:dfm`.
- `lambda::Union{Nothing,Real}=nothing`: nuclear-norm penalty for `:mc_nnm_boot`
  (`nothing` selects via masked-entry cross-validation).
- `tcode_transform::Bool=true`: when `true` and `method=:dfm` (or `:auto` on
  multivariate `TimeSeriesData`), stationarize columns with `d.tcode ∈ 2:7`
  before fitting the DFM simulation smoother and reconstruct levels via
  anchored Brownian-bridge (`d = 1`) or sparse least-squares (`d = 2`)
  inversion.
- `fill_edges::Bool=true`: whether leading/trailing edge gaps are imputed
  (`false` leaves pre-inception/trailing `NaN` blocks intact).
- `max_gap::Union{Nothing,Int}=nothing`: optional maximum interior gap length
  to impute on time-ordered data (`nothing` imputes all gaps).
- `s::Union{Nothing,Int}=nothing`: seasonal period for `:kalman_bsm` (`nothing`
  auto-infers from `frequency(d)`).
- `seasonal::Symbol=:dummy`: seasonal block type for `:kalman_bsm`.
- `p_ar::Int=1`: autoregressive order `p` for `:kalman_arima`.
- `d_ar::Int=1`: differencing order `d ∈ {0, 1, 2}` for `:kalman_arima`.
- `q_ar::Int=0`: moving-average order `q` for `:kalman_arima`.
- `rng::Union{Nothing,AbstractRNG}=nothing`: optional random number generator.
- `seed::Union{Nothing,Integer}=nothing`: optional integer seed enabling exact
  [`reproduce`](@ref) verification and `1T == NT` invariance.
- `threaded::Bool=true`: parallelize independent imputation draws across threads.

# Returns
- `MultipleImputationData{D,T}`: container holding `M` completed datasets,
  original matrix, `imputed_mask`, and attached [`ReproManifest`](@ref).

# Throws
- `ArgumentError`: if `M < 2`, `method` is unknown or incompatible with `D`,
  `continuous_method` is invalid, or `max_cycles < 1` / `k_donors < 1`.
- `DataValidationError`: if `d.data` contains `Inf` or `-Inf`.

# Examples
```julia
cs = load_example(:mroz)
mi = impute_multiple(cs; M=10, method=:mice, seed=42)
pooled = pool_mi(mi) do d
    estimate_reg(d[:, :lwage], hcat(ones(nobs(d)), Matrix(d[:, [:educ, :exper]])))
end
```

# See Also
[`pool_mi`](@ref), [`test_wald_mi`](@ref), [`impute_data`](@ref), [`reproduce`](@ref)
"""
function impute_multiple(d::D; M::Int=20, method::Symbol=:auto, vars=nothing,
                         max_cycles::Int=10, k_donors::Int=5,
                         continuous_method::Symbol=:pmm,
                         preserve_domain::Bool=true,
                         r::Union{Nothing,Int}=nothing,
                         p::Union{Nothing,Int}=nothing,
                         lambda::Union{Nothing,Real}=nothing,
                         tcode_transform::Bool=true,
                         fill_edges::Bool=true,
                         max_gap::Union{Nothing,Int}=nothing,
                         s::Union{Nothing,Int}=nothing,
                         seasonal::Symbol=:dummy,
                         p_ar::Int=1, d_ar::Int=1, q_ar::Int=0,
                         rng::Union{Nothing,AbstractRNG}=nothing,
                         seed::Union{Nothing,Integer}=nothing,
                         threaded::Bool=true) where {D<:AbstractMacroData}
    M >= 2 || throw(ArgumentError("M must be >= 2 for multiple imputation, got $M"))
    max_cycles >= 1 || throw(ArgumentError("max_cycles must be >= 1, got $max_cycles"))
    k_donors >= 1 || throw(ArgumentError("k_donors must be >= 1, got $k_donors"))
    continuous_method in (:pmm, :bayes_linear) || throw(ArgumentError(
        "continuous_method must be :pmm or :bayes_linear, got $(repr(continuous_method))"))
    (max_gap === nothing || max_gap >= 1) || throw(ArgumentError("max_gap must be >= 1 or nothing, got $max_gap"))
    (lambda === nothing || (isfinite(lambda) && lambda >= 0)) || throw(ArgumentError(
        "lambda must be finite and non-negative, got $lambda"))
    any(isinf, d.data) && throw(DataValidationError(
        "impute_multiple: data contains Inf/-Inf values (use NaN for missing observations)."))

    eff_method = _mi_resolve_method(d, method)
    target_cols = _mi_resolve_var_indices(d, vars)
    T_el = eltype(d.data)
    orig_X = Float64.(d.data)
    n, K = size(orig_X)
    col_meta = _mi_col_metadata(d, orig_X)

    # Resolve RNG once and pre-draw seeds sequentially before any threaded loop.
    rng_eff = _resolve_repro_rng(rng, seed)
    rng_eff === nothing && (rng_eff = Random.default_rng())
    sub_seeds = rand(rng_eff, UInt64, M)
    cv_seed = rand(rng_eff, UInt64)
    extra_seed_count = d isa PanelData ? _mi_pd_seed_len(d, length(target_cols)) : max(K, 1)
    col_seeds = rand(rng_eff, UInt64, extra_seed_count)

    # Build manifest settings (strictly primitive metadata).
    settings = Dict{String,Any}(
        "M" => M,
        "method" => String(method),
        "effective_method" => String(eff_method),
        "max_cycles" => max_cycles,
        "k_donors" => k_donors,
        "continuous_method" => String(continuous_method),
        "preserve_domain" => preserve_domain,
        "tcode_transform" => tcode_transform,
        "fill_edges" => fill_edges,
        "seasonal" => String(seasonal),
        "p_ar" => p_ar,
        "d_ar" => d_ar,
        "q_ar" => q_ar,
    )
    vars !== nothing && length(target_cols) <= 256 && (settings["vars"] = String[d.varnames[j] for j in target_cols])
    r !== nothing && (settings["r"] = Int(r))
    p !== nothing && (settings["p"] = Int(p))
    lambda !== nothing && (settings["lambda"] = Float64(lambda))
    max_gap !== nothing && (settings["max_gap"] = Int(max_gap))
    s !== nothing && (settings["s"] = Int(s))

    man = capture_manifest(; seed=seed, rng=rng, data=d, settings=settings)

    # Determine cells eligible for imputation respecting fill_edges & max_gap.
    eligible_mask = falses(n, K)
    for j in target_cols
        @inbounds for i in 1:n
            eligible_mask[i, j] = isnan(orig_X[i, j])
        end
    end
    if (!fill_edges || max_gap !== nothing) && !(d isa CrossSectionData)
        _mi_filter_gap_mask!(eligible_mask, d, orig_X, target_cols, fill_edges, max_gap)
    end

    if !any(eligible_mask)
        datasets = D[_mi_rebuild_container(d, copy(d.data)) for _ in 1:M]
        return MultipleImputationData{D,T_el}(
            datasets, copy(d.data), falses(n, K), M, eff_method,
            copy(d.varnames), true, man,
        )
    end

    mats, converged = if eff_method === :hot_deck
        (_mi_run_hot_deck(orig_X, target_cols, sub_seeds; threaded=threaded), true)
    elseif eff_method === :mice || eff_method === :pmm
        is_pmm = eff_method === :pmm
        (_mi_run_mice_batch(
            orig_X, target_cols, col_meta, sub_seeds;
            max_cycles=max_cycles, k_donors=k_donors,
            continuous_method=continuous_method,
            preserve_domain=preserve_domain, is_pmm_only=is_pmm,
            threaded=threaded,
        ), true)
    elseif eff_method === :em_mvn
        mu0, Sigma0, conv_em, _ = _mi_em_mvn_fit(orig_X; max_iter=300, tol=1e-7)
        (_mi_run_em_mvn_batch(
            orig_X, mu0, Sigma0, target_cols, col_meta, sub_seeds;
            max_cycles=max_cycles, preserve_domain=preserve_domain,
            threaded=threaded,
        ), conv_em)
    elseif eff_method === :mc_nnm_boot
        _mi_mc_nnm_boot(
            d::PanelData, orig_X, target_cols, sub_seeds, cv_seed, col_meta;
            lambda=lambda, preserve_domain=preserve_domain, threaded=threaded,
        )
    elseif eff_method === :dfm
        if d isa TimeSeriesData
            _mi_dfm_impute_ts(
                d, orig_X, target_cols, M, sub_seeds, col_meta;
                r=r, p=p, preserve_domain=preserve_domain,
                tcode_transform=tcode_transform,
                s=s, seasonal=seasonal, p_ar=p_ar, d_ar=d_ar, q_ar=q_ar,
                threaded=threaded,
            )
        else
            _mi_mc_nnm_boot(
                d::PanelData, orig_X, target_cols, sub_seeds, cv_seed, col_meta;
                lambda=lambda, preserve_domain=preserve_domain, threaded=threaded,
            )
        end
    else # :kalman_trend, :kalman_bsm, :kalman_arima
        if d isa TimeSeriesData
            mats_ts = [copy(orig_X) for _ in 1:M]
            conv_all = true
            for (ti, j) in enumerate(target_cols)
                any(i -> isnan(orig_X[i, j]), 1:n) || continue
                draws_j, conv_j = _mi_ssm_impute_col(
                    orig_X[:, j], eff_method, d.frequency, M,
                    _mi_seed_int(col_seeds[mod1(ti, length(col_seeds))]);
                    s=s, seasonal=seasonal, p_ar=p_ar, d_ar=d_ar, q_ar=q_ar,
                    threaded=threaded,
                )
                conv_all = conv_all && conv_j
                for m in 1:M
                    mats_ts[m][:, j] = draws_j[m]
                    if preserve_domain
                        _mi_apply_domain!(@view(mats_ts[m][:, j]), @view(orig_X[:, j]),
                                          col_meta.tcode[j], col_meta.is_bin[j],
                                          col_meta.is_int[j], col_meta.is_nonneg_int[j],
                                          col_meta.min_pos[j])
                    end
                    _mi_restore_observed!(mats_ts[m], orig_X)
                end
            end
            (mats_ts, conv_all)
        else
            _mi_ssm_impute_panel(
                d::PanelData, orig_X, target_cols, eff_method, M, col_seeds, col_meta;
                s=s, seasonal=seasonal, p_ar=p_ar, d_ar=d_ar, q_ar=q_ar,
                preserve_domain=preserve_domain, threaded=threaded,
            )
        end
    end

    # Enforce eligible_mask (respecting fill_edges / max_gap) and exact observed values.
    imputed_mask = falses(n, K)
    datasets = Vector{D}(undef, M)
    for m in 1:M
        mat_T = Matrix{T_el}(undef, n, K)
        @inbounds for j in 1:K, i in 1:n
            if !isnan(orig_X[i, j])
                mat_T[i, j] = d.data[i, j]
            elseif eligible_mask[i, j] && !isnan(mats[m][i, j])
                mat_T[i, j] = T_el(mats[m][i, j])
                imputed_mask[i, j] = true
            else
                mat_T[i, j] = T_el(NaN)
            end
        end
        datasets[m] = _mi_rebuild_container(d, mat_T)
    end

    return MultipleImputationData{D,T_el}(
        datasets, copy(d.data), imputed_mask, M, eff_method,
        copy(d.varnames), converged, man,
    )
end

# Standalone batch runners keep every closure binding single-assignment (zero Core.Box).
function _mi_run_hot_deck(orig_X::Matrix{Float64}, target_cols::Vector{Int},
                          sub_seeds::Vector{UInt64};
                          threaded::Bool=true)::Vector{Matrix{Float64}}
    n, _ = size(orig_X)
    M = length(sub_seeds)
    n_t = length(target_cols)
    obs_by_t = Vector{Vector{Float64}}(undef, n_t)
    mis_by_t = Vector{Vector{Int}}(undef, n_t)
    for (ti, j) in enumerate(target_cols)
        obs_by_t[ti] = Float64[orig_X[i, j] for i in 1:n if !isnan(orig_X[i, j])]
        mis_by_t[ti] = Int[i for i in 1:n if isnan(orig_X[i, j])]
    end
    mats = Vector{Matrix{Float64}}(undef, M)
    _parallel_for(1:M; threaded=threaded) do m
        rng_m = Random.Xoshiro(sub_seeds[m])
        Xm = copy(orig_X)
        for (ti, j) in enumerate(target_cols)
            obs_vals = obs_by_t[ti]
            mis_idx = mis_by_t[ti]
            (isempty(mis_idx) || isempty(obs_vals)) && continue
            draws = _mi_abb_draw(rng_m, obs_vals, length(mis_idx))
            @inbounds for (k, i) in enumerate(mis_idx)
                Xm[i, j] = draws[k]
            end
        end
        mats[m] = _mi_restore_observed!(Xm, orig_X)
    end
    return mats
end

function _mi_run_mice_batch(orig_X::Matrix{Float64}, target_cols::Vector{Int},
                            col_meta, sub_seeds::Vector{UInt64};
                            max_cycles::Int=10, k_donors::Int=5,
                            continuous_method::Symbol=:pmm,
                            preserve_domain::Bool=true,
                            is_pmm_only::Bool=false,
                            threaded::Bool=true)::Vector{Matrix{Float64}}
    n, K = size(orig_X)
    M = length(sub_seeds)
    obs_rows = [Int[i for i in 1:n if !isnan(orig_X[i, j])] for j in 1:K]
    mis_rows = [Int[i for i in 1:n if isnan(orig_X[i, j])] for j in 1:K]
    mats = Vector{Matrix{Float64}}(undef, M)
    _parallel_for(1:M; threaded=threaded) do m
        rng_m = Random.Xoshiro(sub_seeds[m])
        mats[m] = _mi_mice_one(
            rng_m, orig_X, target_cols, obs_rows, mis_rows, col_meta;
            max_cycles=max_cycles, k_donors=k_donors,
            continuous_method=continuous_method,
            preserve_domain=preserve_domain, is_pmm_only=is_pmm_only,
        )
    end
    return mats
end

function _mi_run_em_mvn_batch(orig_X::Matrix{Float64}, mu0::Vector{Float64},
                              Sigma0::Matrix{Float64}, target_cols::Vector{Int},
                              col_meta, sub_seeds::Vector{UInt64};
                              max_cycles::Int=10,
                              preserve_domain::Bool=true,
                              threaded::Bool=true)::Vector{Matrix{Float64}}
    M = length(sub_seeds)
    mats = Vector{Matrix{Float64}}(undef, M)
    _parallel_for(1:M; threaded=threaded) do m
        rng_m = Random.Xoshiro(sub_seeds[m])
        mats[m] = _mi_da_mvn_one(
            rng_m, orig_X, mu0, Sigma0, target_cols, col_meta;
            max_cycles=max_cycles, preserve_domain=preserve_domain,
        )
    end
    return mats
end

_mi_pd_seed_len(pd::PanelData, n_target::Int) = max(pd.n_groups * max(n_target, 1), 1)

function _mi_filter_gap_mask!(mask::BitMatrix, d::TimeSeriesData,
                              orig_X::Matrix{Float64}, target_cols::Vector{Int},
                              fill_edges::Bool, max_gap::Union{Nothing,Int})
    T_obs = d.T_obs
    for j in target_cols
        obs = findall(i -> !isnan(orig_X[i, j]), 1:T_obs)
        if isempty(obs)
            fill_edges || (@inbounds mask[:, j] .= false)
            continue
        end
        if !fill_edges
            @inbounds for i in 1:(obs[1] - 1)
                mask[i, j] = false
            end
            @inbounds for i in (obs[end] + 1):T_obs
                mask[i, j] = false
            end
        end
        if max_gap !== nothing
            for k in 1:(length(obs) - 1)
                gap_len = obs[k + 1] - obs[k] - 1
                if gap_len > max_gap
                    @inbounds for i in (obs[k] + 1):(obs[k + 1] - 1)
                        mask[i, j] = false
                    end
                end
            end
        end
    end
    return mask
end

function _mi_filter_gap_mask!(mask::BitMatrix, pd::PanelData,
                              orig_X::Matrix{Float64}, target_cols::Vector{Int},
                              fill_edges::Bool, max_gap::Union{Nothing,Int})
    for g in 1:pd.n_groups
        rows = findall(==(g), pd.group_id)
        isempty(rows) && continue
        sort!(rows; by=i -> pd.time_id[i])
        for j in target_cols
            obs_pos = findall(k -> !isnan(orig_X[rows[k], j]), eachindex(rows))
            if isempty(obs_pos)
                if !fill_edges
                    @inbounds for r in rows
                        mask[r, j] = false
                    end
                end
                continue
            end
            if !fill_edges
                @inbounds for k in 1:(obs_pos[1] - 1)
                    mask[rows[k], j] = false
                end
                @inbounds for k in (obs_pos[end] + 1):length(rows)
                    mask[rows[k], j] = false
                end
            end
            if max_gap !== nothing
                for p_i in 1:(length(obs_pos) - 1)
                    gap_len = obs_pos[p_i + 1] - obs_pos[p_i] - 1
                    if gap_len > max_gap
                        @inbounds for k in (obs_pos[p_i] + 1):(obs_pos[p_i + 1] - 1)
                            mask[rows[k], j] = false
                        end
                    end
                end
            end
        end
    end
    return mask
end

# =============================================================================
# Public API: pool_mi (Rubin 1987 + Barnard–Rubin 1999)
# =============================================================================

"""
    pool_mi(estimator_fn::Function, mi::MultipleImputationData;
            conf_level=nothing, dof_complete=nothing) -> MIPooledModel{Float64}
    pool_mi(models::AbstractVector; conf_level=nothing, dof_complete=nothing,
            method=:custom) -> MIPooledModel{Float64}

Pool parameter estimates and covariance matrices across ``M \\ge 2`` completed
datasets or fitted `StatsAPI`-conforming models using Rubin's (1987) combination
rules and Barnard & Rubin's (1999) small-sample degrees-of-freedom adjustment.

# Arguments
- `estimator_fn::Function`: callable mapping each completed dataset `mi[m]` to a
  fitted model supporting `StatsAPI.coef` and `StatsAPI.vcov`.
- `mi::MultipleImputationData`: multiple-imputation dataset container.
- `models::AbstractVector`: vector of ``M \\ge 2`` fitted model objects.

# Keyword Arguments
- `conf_level::Union{Nothing,Real}=nothing`: confidence level in `(0, 1)`;
  defaults to `default_ci_level(models[1])`.
- `dof_complete::Union{Nothing,Real}=nothing`: complete-data residual degrees of
  freedom ``\\nu_{\\text{com}}`` (`nothing` queries `StatsAPI.dof_residual`,
  falling back to `Inf` when unavailable).
- `method::Symbol=:custom`: provenance tag recorded on the returned
  [`MIPooledModel`](@ref) (vector dispatch only).

# Returns
- `MIPooledModel{Float64}`: pooled estimates, within/between/total covariance
  matrices, Barnard–Rubin degrees of freedom, `riv`, `fmi`, p-values, and
  confidence intervals.

# Throws
- `ArgumentError`: if `M < 2`, `conf_level` is outside `(0, 1)`, `dof_complete <= 0`,
  or models have inconsistent parameter dimensions.
- `DataValidationError`: if extracted coefficients or covariances contain non-finite values.

# Examples
```julia
mi = impute_multiple(load_example(:mroz); M=10, method=:mice, seed=7)
pooled = pool_mi(mi) do d
    estimate_reg(d[:, :lwage], hcat(ones(nobs(d)), Matrix(d[:, [:educ, :exper]])))
end
report(pooled)
```

# References
- Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys*. Wiley.
- Barnard, J., & Rubin, D. B. (1999). Small-sample degrees of freedom with
  multiple imputation. *Biometrika*, 86(4), 948–955.

# See Also
[`impute_multiple`](@ref), [`test_wald_mi`](@ref), [`MIPooledModel`](@ref)
"""
function pool_mi(estimator_fn::Function, mi::MultipleImputationData;
                 conf_level::Union{Nothing,Real}=nothing,
                 dof_complete::Union{Nothing,Real}=nothing)::MIPooledModel{Float64}
    models = [estimator_fn(mi.datasets[m]) for m in 1:mi.m]
    return pool_mi(models; conf_level=conf_level, dof_complete=dof_complete, method=mi.method)
end

function pool_mi(models::AbstractVector;
                 conf_level::Union{Nothing,Real}=nothing,
                 dof_complete::Union{Nothing,Real}=nothing,
                 method::Symbol=:custom)::MIPooledModel{Float64}
    M = length(models)
    M >= 2 || throw(ArgumentError("pool_mi requires at least M = 2 models, got $M"))

    theta1 = Float64.(vec(collect(StatsAPI.coef(models[1]))))
    K = length(theta1)
    K >= 1 || throw(ArgumentError("pool_mi: model has zero parameters"))
    V1 = Float64.(Matrix(StatsAPI.vcov(models[1])))
    size(V1) == (K, K) || throw(ArgumentError(
        "pool_mi: vcov size $(size(V1)) does not match ($K, $K)"))
    all(isfinite, theta1) && all(isfinite, V1) || throw(DataValidationError(
        "pool_mi: model 1 contains non-finite coefficients or covariances"))

    theta_draws = Matrix{Float64}(undef, M, K)
    theta_draws[1, :] .= theta1
    W_acc = copy(V1)
    for m in 2:M
        tm = Float64.(vec(collect(StatsAPI.coef(models[m]))))
        length(tm) == K || throw(ArgumentError(
            "pool_mi: model $m has $(length(tm)) parameters, expected $K"))
        Vm = Float64.(Matrix(StatsAPI.vcov(models[m])))
        size(Vm) == (K, K) || throw(ArgumentError(
            "pool_mi: model $m vcov has size $(size(Vm)), expected ($K, $K)"))
        all(isfinite, tm) && all(isfinite, Vm) || throw(DataValidationError(
            "pool_mi: model $m contains non-finite coefficients or covariances"))
        theta_draws[m, :] .= tm
        W_acc .+= Vm
    end

    lv = conf_level === nothing ? Float64(default_ci_level(models[1])) : Float64(_validate_conf_level(conf_level))
    nu_com = if dof_complete !== nothing
        dv = Float64(dof_complete)
        (isnan(dv) || dv <= 0.0) && throw(ArgumentError(
            "dof_complete must be positive (or Inf), got $dof_complete"))
        dv
    else
        try
            dr = Float64(StatsAPI.dof_residual(models[1]))
            (isfinite(dr) && dr > 0.0) ? dr : Inf
        catch
            Inf
        end
    end

    beta = vec(mean(theta_draws; dims=1))
    W_bar = 0.5 .* (W_acc ./ M .+ (W_acc ./ M)')
    centered = theta_draws .- beta'
    B_raw = (centered' * centered) ./ (M - 1)
    B = 0.5 .* (B_raw .+ B_raw')
    factor = 1.0 + 1.0 / M
    V_raw = W_bar .+ factor .* B
    V_total = 0.5 .* (V_raw .+ V_raw')
    se = _safe_diag_se(V_total)

    t_stats = Vector{Float64}(undef, K)
    dof_mi = Vector{Float64}(undef, K)
    pvals = Vector{Float64}(undef, K)
    ci_lo = Vector{Float64}(undef, K)
    ci_hi = Vector{Float64}(undef, K)
    riv = Vector{Float64}(undef, K)
    fmi = Vector{Float64}(undef, K)
    alpha = 1.0 - lv

    for j in 1:K
        W_jj = max(W_bar[j, j], 0.0)
        B_jj = max(B[j, j], 0.0)
        T_jj = max(V_total[j, j], 0.0)
        b_sc = factor * B_jj
        t_stats[j] = (se[j] > 0.0 && isfinite(se[j])) ? beta[j] / se[j] : NaN
        is_zero_B = all(m -> isequal(theta_draws[m, j], theta_draws[1, j]), 2:M) ||
                    b_sc <= 100.0 * eps(Float64)^2 * max(W_jj, abs2(beta[j]), floatmin(Float64))

        if is_zero_B
            riv[j] = 0.0
            lam_j = 0.0
            nu_tilde = nu_com
        elseif W_jj == 0.0
            riv[j] = Inf
            lam_j = 1.0
            nu_tilde = isfinite(nu_com) ? min(Float64(M - 1), nu_com) : Float64(M - 1)
        else
            riv[j] = b_sc / W_jj
            lam_j = clamp(b_sc / T_jj, 0.0, 1.0)
            nu_M = (M - 1) / (lam_j * lam_j)
            if isfinite(nu_com)
                nu_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * (1.0 - lam_j)
                nu_tilde = nu_obs > 0.0 ? 1.0 / (1.0 / nu_M + 1.0 / nu_obs) : min(nu_M, nu_com)
                nu_tilde = min(nu_tilde, nu_com)
            else
                nu_tilde = nu_M
            end
        end
        dof_mi[j] = nu_tilde
        if is_zero_B
            fmi[j] = 0.0
        elseif !isfinite(riv[j])
            fmi[j] = 1.0
        elseif isfinite(nu_tilde)
            fmi[j] = (riv[j] + 2.0 / (nu_tilde + 3.0)) / (riv[j] + 1.0)
        else
            fmi[j] = lam_j
        end

        if isfinite(nu_tilde) && nu_tilde > 0.0
            dist = TDist(nu_tilde)
            crit = quantile(dist, 1.0 - alpha / 2.0)
            pvals[j] = isnan(t_stats[j]) ? NaN : 2.0 * ccdf(dist, abs(t_stats[j]))
        else
            crit = quantile(Normal(), 1.0 - alpha / 2.0)
            pvals[j] = isnan(t_stats[j]) ? NaN : 2.0 * ccdf(Normal(), abs(t_stats[j]))
        end
        ci_lo[j] = beta[j] - crit * se[j]
        ci_hi[j] = beta[j] + crit * se[j]
    end

    cnames = try
        raw_cn = StatsAPI.coefnames(models[1])
        cn = String[string(x) for x in raw_cn]
        length(cn) == K ? cn : ["x$j" for j in 1:K]
    catch
        ["x$j" for j in 1:K]
    end
    n_eff = try
        Int(StatsAPI.nobs(models[1]))
    catch
        0
    end
    is_lin = try
        Bool(StatsAPI.islinear(models[1]))
    catch
        false
    end
    mtype = string(nameof(typeof(models[1])))

    return MIPooledModel{Float64}(
        beta, V_total, W_bar, B, se, t_stats, dof_mi, nu_com,
        pvals, ci_lo, ci_hi, riv, fmi, cnames, M, n_eff, lv,
        mtype, method, is_lin, theta_draws,
    )
end

# =============================================================================
# Public API: test_wald_mi (Li, Raghunathan & Rubin 1991 D₁ Test)
# =============================================================================

"""
    test_wald_mi(m::MIPooledModel, R::AbstractMatrix{<:Real},
                 r::AbstractVector{<:Real}=zeros(eltype(m.beta), size(R, 1))) -> MIWaldTestResult{Float64}
    test_wald_mi(m::MIPooledModel, indices::AbstractVector{<:Integer}) -> MIWaldTestResult{Float64}

Compute the Li, Raghunathan & Rubin (1991) ``D_1`` multi-parameter ``F``-test
for the joint linear restriction ``H_0: R\\theta = r`` on a pooled
multiple-imputation model [`MIPooledModel`](@ref), applying the Barnard–Rubin
small-sample denominator degrees-of-freedom cap when `isfinite(m.dof_complete)`.

# Arguments
- `m::MIPooledModel`: Rubin-pooled multiple-imputation model.
- `R::AbstractMatrix{<:Real}`: full-row-rank `k × K` linear restriction matrix.
- `r::AbstractVector{<:Real}`: length-`k` hypothesized restriction vector
  (defaults to zeros).
- `indices::AbstractVector{<:Integer}`: distinct parameter indices to test
  jointly equal to zero.

# Returns
- `MIWaldTestResult{Float64}`: test result carrying ``D_1``, `(df1, df2)`,
  p-value, average relative increase in variance `riv_bar`, and restriction matrices.

# Throws
- `ArgumentError`: if `R` or `r` has invalid dimensions, contains non-finite
  values, is rank-deficient, or `indices` contains out-of-range or duplicate entries.

# Examples
```julia
mi = impute_multiple(load_example(:mroz); M=10, method=:mice, seed=7)
pooled = pool_mi(mi) do d
    estimate_reg(d[:, :lwage], hcat(ones(nobs(d)), Matrix(d[:, [:educ, :exper]])))
end
w = test_wald_mi(pooled, [2, 3])
report(w)
```

# References
- Li, K. H., Raghunathan, T. E., & Rubin, D. B. (1991). Large-sample significance
  levels from multiply imputed data using moment-based statistics and an F
  reference distribution. *Journal of the American Statistical Association*,
  86(416), 1065–1073.

# See Also
[`pool_mi`](@ref), [`MIPooledModel`](@ref), [`MIWaldTestResult`](@ref)
"""
function test_wald_mi(m::MIPooledModel, R::AbstractMatrix{<:Real},
                      r::AbstractVector{<:Real}=zeros(eltype(m.beta), size(R, 1)))::MIWaldTestResult{Float64}
    K = length(m.beta)
    k, p = size(R)
    p == K || throw(ArgumentError("Restriction matrix R has $p columns, expected $K"))
    k >= 1 || throw(ArgumentError("Restriction matrix R must have at least 1 row"))
    length(r) == k || throw(ArgumentError("Restriction vector r has length $(length(r)), expected $k"))
    Rf = Float64.(Matrix(R))
    rf = Float64.(Vector(r))
    all(isfinite, Rf) && all(isfinite, rf) || throw(ArgumentError("R and r must contain only finite values"))
    rank(Rf) == k || throw(ArgumentError("Restriction matrix R must have full row rank $k, got $(rank(Rf))"))

    M = m.m
    M >= 2 || throw(ArgumentError("MIPooledModel must pool at least M = 2 imputations, got $M"))
    d = Rf * Float64.(m.beta) .- rf
    WR_raw = Rf * Float64.(m.vcov_within) * Rf'
    BR_raw = Rf * Float64.(m.vcov_between) * Rf'
    WR = 0.5 .* (WR_raw .+ WR_raw')
    BR = 0.5 .* (BR_raw .+ BR_raw')
    WR_inv = _mi_safe_inv_sym(WR; ridge=0.0)

    factor = 1.0 + 1.0 / M
    r1 = max(factor * tr(BR * WR_inv) / k, 0.0)
    q_stat = max(dot(d, WR_inv * d), 0.0)
    D1 = q_stat / (k * (1.0 + r1))

    nu_com = Float64(m.dof_complete)
    if r1 == 0.0
        nu_w = nu_com
    else
        t_km = Float64(k * (M - 1))
        nu_lrr = if t_km > 4.0
            4.0 + (t_km - 4.0) * (1.0 + (1.0 - 2.0 / t_km) / r1)^2
        else
            0.5 * t_km * (1.0 + 1.0 / k) * (1.0 + 1.0 / r1)^2
        end
        if isfinite(nu_com)
            lam_bar = r1 / (1.0 + r1)
            nu_obs = ((nu_com + 1.0) / (nu_com + 3.0)) * nu_com * (1.0 - lam_bar)
            nu_w = nu_obs > 0.0 ? min(nu_com, 1.0 / (1.0 / nu_lrr + 1.0 / nu_obs)) : min(nu_com, nu_lrr)
        else
            nu_w = nu_lrr
        end
    end

    pval = if isfinite(nu_w) && nu_w > 0.0
        ccdf(FDist(k, nu_w), D1)
    else
        ccdf(Chisq(k), k * D1)
    end
    return MIWaldTestResult{Float64}(D1, k, nu_w, pval, r1, Rf, rf, M)
end

function test_wald_mi(m::MIPooledModel, indices::AbstractVector{<:Integer})::MIWaldTestResult{Float64}
    K = length(m.beta)
    k = length(indices)
    k >= 1 || throw(ArgumentError("indices must not be empty"))
    seen = Set{Int}()
    R = zeros(Float64, k, K)
    for (i, idx) in enumerate(indices)
        ii = Int(idx)
        (1 <= ii <= K) || throw(ArgumentError("Index $ii out of bounds for K = $K parameters"))
        ii in seen && throw(ArgumentError("Duplicate parameter index $ii in test_wald_mi"))
        push!(seen, ii)
        R[i, ii] = 1.0
    end
    return test_wald_mi(m, R, zeros(Float64, k))
end

# =============================================================================
# StatsAPI, Tables.jl, Collection & Reporting Interfaces
# =============================================================================

Base.length(mi::MultipleImputationData) = mi.m
Base.getindex(mi::MultipleImputationData, idx::Integer) = mi.datasets[idx]
Base.getindex(mi::MultipleImputationData, idx) = mi.datasets[idx]
Base.firstindex(::MultipleImputationData) = 1
Base.lastindex(mi::MultipleImputationData) = mi.m
Base.iterate(mi::MultipleImputationData, state::Int=1) = state > mi.m ? nothing : (mi.datasets[state], state + 1)

StatsAPI.coef(m::MIPooledModel) = m.beta
StatsAPI.vcov(m::MIPooledModel) = m.vcov_total
StatsAPI.stderror(m::MIPooledModel) = m.se
StatsAPI.coefnames(m::MIPooledModel) = m.coefnames
StatsAPI.nobs(m::MIPooledModel) = m.nobs
StatsAPI.dof(m::MIPooledModel) = length(m.beta)
StatsAPI.dof_residual(m::MIPooledModel) = m.dof_complete
StatsAPI.islinear(m::MIPooledModel) = m.is_linear
StatsAPI.pvalue(m::MIPooledModel) = m.pvalues

function StatsAPI.confint(m::MIPooledModel{T}; level::Real=m.conf_level) where {T}
    lv = _validate_conf_level(level)
    alpha = 1.0 - lv
    K = length(m.beta)
    ci = Matrix{T}(undef, K, 2)
    @inbounds for j in 1:K
        nu_j = Float64(m.dof_mi[j])
        crit = (isfinite(nu_j) && nu_j > 0.0) ?
            quantile(TDist(nu_j), 1.0 - alpha / 2.0) :
            quantile(Normal(), 1.0 - alpha / 2.0)
        ci[j, 1] = m.beta[j] - T(crit) * m.se[j]
        ci[j, 2] = m.beta[j] + T(crit) * m.se[j]
    end
    return ci
end

function _coef_nt(m::MIPooledModel; level::Real=m.conf_level)
    ci = StatsAPI.confint(m; level=level)
    return (
        term=copy(m.coefnames),
        estimate=Float64.(m.beta),
        std_error=Float64.(m.se),
        stat=Float64.(m.t_stats),
        p_value=Float64.(m.pvalues),
        ci_lower=Float64.(ci[:, 1]),
        ci_upper=Float64.(ci[:, 2]),
        dof_mi=Float64.(m.dof_mi),
        riv=Float64.(m.riv),
        fmi=Float64.(m.fmi),
    )
end

Tables.istable(::Type{<:MIPooledModel}) = true
Tables.columnaccess(::Type{<:MIPooledModel}) = true
Tables.rowaccess(::Type{<:MIPooledModel}) = true
Tables.columns(m::MIPooledModel) = _coef_nt(m)
Tables.rows(m::MIPooledModel) = Tables.rows(Tables.columns(m))
Tables.schema(m::MIPooledModel) = Tables.schema(_coef_nt(m))

StatsAPI.pvalue(r::MIWaldTestResult) = r.pvalue
StatsAPI.dof(r::MIWaldTestResult) = r.df1

# --- Display & report(): MultipleImputationData ---

function Base.show(io::IO, mi::MultipleImputationData)
    if get(io, :compact, false)
        print(io, "MultipleImputationData(M=", mi.m, ", method=:", mi.method,
              ", imputed=", count(mi.imputed_mask), ")")
        return
    end
    n_tot = length(mi.original_data)
    n_imp = count(mi.imputed_mask)
    n_orig_na = count(isnan, mi.original_data)
    spec = Any[
        "Container"          string(nameof(eltype(mi.datasets)));
        "Imputations (M)"    mi.m;
        "Method"             string(":", mi.method);
        "Dimensions"         "$(size(mi.original_data, 1)) × $(size(mi.original_data, 2))";
        "Missing cells"      n_orig_na;
        "Imputed cells"      "$n_imp ($(_fmt_pct(n_tot == 0 ? 0.0 : n_imp / n_tot)))";
        "Converged"          _yesno(mi.converged);
    ]
    _pretty_table(io, spec; title="Multiple Imputation Dataset",
                  column_labels=["", ""], alignment=[:l, :r])
    _manifest_footer(io, mi.manifest)
end
Base.show(io::IO, ::MIME"text/plain", mi::MultipleImputationData) = show(io, mi)

report(mi::MultipleImputationData; repro::Bool=false) = report(stdout, mi; repro=repro)
function report(io::IO, mi::MultipleImputationData; repro::Bool=false)
    show(IOContext(io, :repro => repro), mi)
end

# --- Display & report(): MIPooledModel ---

function Base.show(io::IO, m::MIPooledModel)
    if get(io, :compact, false)
        print(io, "MIPooledModel(", m.model_type, ", M=", m.m,
              ", K=", length(m.beta), ", method=:", m.method, ")")
        return
    end
    lv = _validate_conf_level(get(io, :conf_level, m.conf_level))
    pct = _ci_pct(lv)
    ci_mat = isapprox(lv, Float64(m.conf_level); atol=1e-12) ?
        hcat(m.ci_lower, m.ci_upper) :
        StatsAPI.confint(m; level=lv)
    dof_str = isfinite(m.dof_complete) ? _fmt(m.dof_complete; digits=1) : "Inf"
    spec = Any[
        "Model type"        m.model_type;
        "MI method"         string(":", m.method);
        "Imputations (M)"   m.m;
        "Observations"      m.nobs;
        "Complete DoF"      dof_str;
        "CI level"          "$(pct)%";
    ]
    _pretty_table(io, spec; title="Multiple Imputation Pooled Model (Rubin 1987 / Barnard–Rubin 1999)",
                  column_labels=["", ""], alignment=[:l, :r])

    K = length(m.beta)
    data = Matrix{Any}(undef, K, 10)
    for j in 1:K
        stars = isfinite(m.pvalues[j]) ? _significance_stars(m.pvalues[j]) : ""
        data[j, 1] = m.coefnames[j]
        data[j, 2] = _fmt(m.beta[j])
        data[j, 3] = _fmt(m.se[j])
        data[j, 4] = isempty(stars) ? _fmt(m.t_stats[j]) : "$(_fmt(m.t_stats[j])) $stars"
        data[j, 5] = _format_pvalue(m.pvalues[j])
        data[j, 6] = _fmt(ci_mat[j, 1])
        data[j, 7] = _fmt(ci_mat[j, 2])
        data[j, 8] = isfinite(m.dof_mi[j]) ? _fmt(m.dof_mi[j]; digits=1) : "Inf"
        data[j, 9] = _fmt(m.riv[j])
        data[j, 10] = _fmt(m.fmi[j])
    end
    _pretty_table(io, data;
                  title="Pooled Coefficients",
                  column_labels=["Parameter", "Estimate", "Std.Err.", "t-stat",
                                 "P-value", "Lower $(pct)%", "Upper $(pct)%",
                                 "DoF (BR)", "RIV", "FMI"],
                  alignment=[:l, :r, :r, :r, :r, :r, :r, :r, :r, :r])
    _sig_legend(io)
end
Base.show(io::IO, ::MIME"text/plain", m::MIPooledModel) = show(io, m)

report(m::MIPooledModel; conf_level::Real=default_ci_level(m)) =
    report(stdout, m; conf_level=conf_level)
function report(io::IO, m::MIPooledModel; conf_level::Real=default_ci_level(m))
    show(IOContext(io, :conf_level => _validate_conf_level(conf_level)), m)
    return nothing
end

# --- Display & report(): MIWaldTestResult ---

function Base.show(io::IO, r::MIWaldTestResult)
    if get(io, :compact, false)
        print(io, "MIWaldTestResult(D1=", _fmt(r.statistic),
              ", df=(", r.df1, ", ", isfinite(r.df2) ? _fmt(r.df2; digits=1) : "Inf",
              "), p=", _format_pvalue(r.pvalue), ")")
        return
    end
    df2_str = isfinite(r.df2) ? _fmt(r.df2; digits=1) : "Inf"
    dist_lbl = isfinite(r.df2) ? "F($(r.df1), $(df2_str))" : "χ²($(r.df1)) / $(r.df1)"
    _hypothesis_test_table(
        io, "Multiple Imputation Wald Test (Li–Raghunathan–Rubin 1991 D₁)";
        h0="Rθ = r",
        h1="Rθ ≠ r",
        statistic=r.statistic,
        stat_label="D₁ F-statistic",
        dist_label=dist_lbl,
        pvalue=r.pvalue,
        spec_rows=Pair{String,Any}[
            "Restrictions (k)"  => r.df1,
            "Imputations (M)"   => r.m,
        ],
        extra_rows=Pair{String,Any}[
            "Denominator DoF"   => df2_str,
            "Average RIV (r̄₁)"  => _fmt(r.riv_bar),
        ],
    )
end
Base.show(io::IO, ::MIME"text/plain", r::MIWaldTestResult) = show(io, r)

report(r::MIWaldTestResult) = report(stdout, r)
report(io::IO, r::MIWaldTestResult) = _report_via_show(io, r)
