# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel VAR estimation — GMM (FD-GMM, System GMM) and FE-OLS within estimator.

Implements Arellano-Bond (1991) first-differenced GMM and Blundell-Bond (1998) system
GMM with Windmeijer (2005) finite-sample corrected standard errors.
"""

# =============================================================================
# Main GMM estimator
# =============================================================================

"""
    _ab_h_matrix(T, r) -> SymTridiagonal{T,Vector{T}}

Arellano-Bond (1991) band matrix for one-step first-difference GMM weighting: an `r × r`
symmetric tridiagonal matrix with `2` on the main diagonal and `-1` on the first off-diagonals
— the covariance structure (up to scale) of the MA(1) errors induced by first differencing.
Returned as a structured `SymTridiagonal` to avoid dense `O(r²)` materialization.
"""
function _ab_h_matrix(::Type{T}, r::Int) where {T<:AbstractFloat}
    r <= 0 && return SymTridiagonal(T[], T[])
    SymTridiagonal(fill(T(2), r), fill(T(-1), max(r - 1, 0)))
end

function _ab_h_matrix(::Type{T}, ts::AbstractVector{<:Integer}) where {T<:AbstractFloat}
    r = length(ts)
    r <= 0 && return SymTridiagonal(T[], T[])
    if r == 1 || all(i -> ts[i] - ts[i - 1] == 1, 2:r)
        return SymTridiagonal(fill(T(2), r), fill(T(-1), max(r - 1, 0)))
    end
    H = zeros(T, r, r)
    @inbounds for i in 1:r
        H[i, i] = T(2)
        for j in (i + 1):r
            if abs(ts[i] - ts[j]) == 1
                H[i, j] = -one(T)
                H[j, i] = -one(T)
            end
        end
    end
    Symmetric(H)
end

function _panel_unique_dates(d::PanelData)::Union{Nothing,Vector{String}}
    uniq_tids = sort(unique(d.time_id))
    isempty(uniq_tids) && return nothing
    if d.time_labels !== nothing && length(d.time_labels) == length(d.time_id)
        out = Vector{String}(undef, length(uniq_tids))
        for (i, tid) in enumerate(uniq_tids)
            idx = findfirst(==(tid), d.time_id)
            out[i] = idx === nothing ? string(tid) : _format_date(d.time_labels[idx], d.frequency)
        end
        return out
    elseif all(t -> 1000 <= t <= 3000, uniq_tids) || (d.frequency == Yearly && minimum(uniq_tids) >= 100)
        return String[string(t) for t in uniq_tids]
    end
    return nothing
end

"""
    estimate_pvar(d::PanelData{T}, p::Int; kwargs...) -> PVARModel{T}

Estimate Panel VAR(p) via GMM.

# Arguments
- `d::PanelData{T}`: panel data container constructed via `xtset`.
- `p::Int`: number of autoregressive lags.

# Keyword Arguments
- `dependent_vars::Union{Vector{String},Nothing}=nothing`: endogenous variable names (default: all).
- `predet_vars::Vector{String}=String[]`: predetermined variable names.
- `exog_vars::Vector{String}=String[]`: strictly exogenous variable names.
- `transformation::Symbol=:fd`: `:fd` (first-difference) or `:fod` (forward orthogonal deviations).
- `steps::Symbol=:two_step`: `:one_step`, `:two_step`, or `:m_step` (iterated).
- `system_instruments::Bool=false`: if `true`, use System GMM (Blundell and Bond 1998).
- `system_constant::Bool=true`: include constant in the level equation under System GMM.
- `min_lag_endo::Union{Int,Nothing}=nothing`: minimum instrument lag for endogenous variables (`nothing` defaults to `1` for `transformation=:fod` per Arellano–Bover 1995, and `2` for `transformation=:fd`).
- `max_lag_endo::Int=99`: maximum instrument lag (`99` = all available).
- `collapse::Bool=false`: collapse instruments to limit proliferation.
- `pca_instruments::Bool=false`: apply PCA reduction to instruments.
- `pca_max_components::Int=0`: maximum PCA components (`0` = automatic).
- `max_iter::Int=100`: maximum iterations for iterated GMM.
- `dates::Union{Nothing,AbstractVector}=nothing`: optional calendar date labels overriding panel period labels.

# Returns
- `PVARModel{T}`: estimated Panel VAR model with coefficients, Windmeijer standard errors, and GMM internals.

# References
- Arellano, Manuel, and Stephen Bond. 1991. "Some Tests of Specification for Panel Data: Monte Carlo Evidence and an Application to Employment Equations." *Review of Economic Studies* 58 (2): 277–297.
- Blundell, Richard, and Stephen Bond. 1998. "Initial Conditions and Moment Restrictions in Dynamic Panel Data Models." *Journal of Econometrics* 87 (1): 115–143.
- Windmeijer, Frank. 2005. "A Finite Sample Correction for the Variance of Linear Efficient Two-Step GMM Estimators." *Journal of Econometrics* 126 (1): 25–51.
"""
function estimate_pvar(d::PanelData{T}, p::Int;
                       dependent_vars::Union{Vector{String},Nothing}=nothing,
                       predet_vars::Vector{String}=String[],
                       exog_vars::Vector{String}=String[],
                       transformation::Symbol=:fd,
                       steps::Symbol=:two_step,
                       system_instruments::Bool=false,
                       system_constant::Bool=true,
                       min_lag_endo::Union{Int,Nothing}=nothing,
                       max_lag_endo::Int=99,
                       collapse::Bool=false,
                       pca_instruments::Bool=false,
                       pca_max_components::Int=0,
                       max_iter::Int=100,
                       dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    _estimate_pvar_impl(d, p;
                        dependent_vars=dependent_vars, predet_vars=predet_vars,
                        exog_vars=exog_vars, transformation=transformation,
                        steps=steps, system_instruments=system_instruments,
                        system_constant=system_constant, min_lag_endo=min_lag_endo,
                        max_lag_endo=max_lag_endo, collapse=collapse,
                        pca_instruments=pca_instruments,
                        pca_max_components=pca_max_components, max_iter=max_iter,
                        common_sample_skip=0, dates=dates)
end

function _estimate_pvar_impl(d::PanelData{T}, p::Int;
                             dependent_vars::Union{Vector{String},Nothing}=nothing,
                             predet_vars::Vector{String}=String[],
                             exog_vars::Vector{String}=String[],
                             transformation::Symbol=:fd,
                             steps::Symbol=:two_step,
                             system_instruments::Bool=false,
                             system_constant::Bool=true,
                             min_lag_endo::Union{Int,Nothing}=nothing,
                             max_lag_endo::Int=99,
                             collapse::Bool=false,
                             pca_instruments::Bool=false,
                             pca_max_components::Int=0,
                             max_iter::Int=100,
                             common_sample_skip::Int=0,
                             dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    # Validate inputs
    p < 1 && throw(ArgumentError("Number of lags p must be positive, got p=$p"))
    common_sample_skip < 0 && throw(ArgumentError("common_sample_skip must be non-negative, got $common_sample_skip"))
    transformation ∈ (:fd, :fod) || throw(ArgumentError("transformation must be :fd or :fod"))
    validate_option(steps, "steps", (:one_step, :two_step, :m_step))
    min_lag_endo_eff = min_lag_endo === nothing ? (transformation === :fod ? 1 : 2) : Int(min_lag_endo)
    min_lag_endo_eff >= 1 || throw(ArgumentError("min_lag_endo must be >= 1, got $min_lag_endo_eff"))

    # Resolve variable indices
    dep_names = something(dependent_vars, copy(d.varnames))
    dep_idx = [findfirst(==(v), d.varnames) for v in dep_names]
    any(isnothing, dep_idx) && throw(ArgumentError("Some dependent variables not found in data"))
    dep_idx = Int[i for i in dep_idx]

    predet_idx = Int[]
    for v in predet_vars
        idx = findfirst(==(v), d.varnames)
        idx === nothing && throw(ArgumentError("Predetermined variable '$v' not found"))
        push!(predet_idx, idx)
    end

    exog_idx = Int[]
    for v in exog_vars
        idx = findfirst(==(v), d.varnames)
        idx === nothing && throw(ArgumentError("Exogenous variable '$v' not found"))
        push!(exog_idx, idx)
    end

    m_dim = length(dep_idx)
    n_predet = length(predet_idx)
    n_exog = length(exog_idx)
    has_sys_const = system_instruments && system_constant
    K = m_dim * p + n_predet + n_exog + (has_sys_const ? 1 : 0)

    method = system_instruments ? :system_gmm : :fd_gmm

    # Extract per-group data, validate finiteness on observed rows, expand onto
    # calendar time_id lattice (inserting NaN for interior gaps), and track surviving group IDs.
    N_raw = ngroups(d)
    group_Y_levels = Matrix{T}[]
    group_X_predet = Matrix{T}[]
    group_X_exog = Matrix{T}[]
    group_t_grids = Vector{Int}[]
    active_groups = Int[]
    obs_counts = Int[]
    n_dropped_short = 0
    min_Ti = p + 2 + common_sample_skip

    for g in 1:N_raw
        gd = group_data(d, g)
        Y_obs = Matrix{T}(gd.data[:, dep_idx])
        all(isfinite, Y_obs) || throw(ArgumentError(
            "estimate_pvar: dependent variables contain NaN or Inf in group $g"))
        Xp_obs = n_predet > 0 ? Matrix{T}(gd.data[:, predet_idx]) : Matrix{T}(undef, size(Y_obs, 1), 0)
        n_predet > 0 && (all(isfinite, Xp_obs) || throw(ArgumentError(
            "estimate_pvar: predetermined variables contain NaN or Inf in group $g")))
        Xe_obs = n_exog > 0 ? Matrix{T}(gd.data[:, exog_idx]) : Matrix{T}(undef, size(Y_obs, 1), 0)
        n_exog > 0 && (all(isfinite, Xe_obs) || throw(ArgumentError(
            "estimate_pvar: exogenous variables contain NaN or Inf in group $g")))
        Ti_obs = size(Y_obs, 1)
        if Ti_obs < min_Ti
            n_dropped_short += 1
            continue
        end
        Y_cal, Xp_cal, Xe_cal, t_grid, _ = _panel_expand_calendar(Y_obs, Xp_obs, Xe_obs, gd.time_index)
        T_span = size(Y_cal, 1)
        if T_span < min_Ti
            n_dropped_short += 1
            continue
        end
        # Pre-verify at least one valid transformed row remains after accounting for calendar gaps
        Y_eff_chk, X_lag_chk = _panel_lag_levels(Y_cal, p)
        X_full_chk = X_lag_chk
        n_predet > 0 && (X_full_chk = hcat(X_full_chk, Xp_cal[(p + 1):end, :]))
        n_exog > 0 && (X_full_chk = hcat(X_full_chk, Xe_cal[(p + 1):end, :]))
        n_eff_chk = size(Y_eff_chk, 1)
        valid_eff_chk = Bool[all(isfinite, @view Y_eff_chk[r, :]) && all(isfinite, @view X_full_chk[r, :]) for r in 1:n_eff_chk]
        has_valid_tr = if transformation == :fd
            any(s -> s > common_sample_skip && valid_eff_chk[s] && valid_eff_chk[s + 1], 1:(n_eff_chk - 1))
        else
            any(s -> s > common_sample_skip && valid_eff_chk[s] && any(@view valid_eff_chk[(s + 1):n_eff_chk]), 1:(n_eff_chk - 1))
        end
        if !has_valid_tr
            n_dropped_short += 1
            continue
        end
        push!(group_Y_levels, Y_cal)
        push!(group_X_predet, Xp_cal)
        push!(group_X_exog, Xe_cal)
        push!(group_t_grids, t_grid)
        push!(active_groups, g)
        push!(obs_counts, Ti_obs)
    end
    N = length(group_Y_levels)
    N >= 2 || throw(ArgumentError(
        "estimate_pvar: need at least 2 groups with ≥ $min_Ti observations (got $N active of $N_raw groups)."))
    n_dropped_short > 0 && @warn "estimate_pvar: dropped $n_dropped_short group(s) with fewer than $min_Ti observations."

    global_t_min = minimum(first, group_t_grids)
    global_t_max = maximum(last, group_t_grids)

    # Build per-group transformed data and separate instrument blocks (aligned across groups below)
    group_Y_trans = Vector{Matrix{T}}(undef, N)
    group_X_trans = Vector{Matrix{T}}(undef, N)
    group_T_fd = Vector{Int}(undef, N)
    group_ts_fd = Vector{Vector{Int}}(undef, N)
    Z_fd_endo = Vector{Matrix{T}}(undef, N)
    Z_fd_predet = n_predet > 0 ? Vector{Matrix{T}}(undef, N) : Matrix{T}[]
    Z_fd_exog = n_exog > 0 ? Vector{Matrix{T}}(undef, N) : Matrix{T}[]
    Z_lev_list = system_instruments ? Vector{Matrix{T}}(undef, N) : Matrix{T}[]

    for g in 1:N
        Y_g = group_Y_levels[g]
        t_grid = group_t_grids[g]

        # Build level response and lagged regressors on calendar grid
        Y_eff, X_lag = _panel_lag_levels(Y_g, p)

        # Append predetermined and exogenous covariates
        X_full = X_lag
        if n_predet > 0
            X_full = hcat(X_full, group_X_predet[g][(p+1):end, :])
        end
        if n_exog > 0
            X_full = hcat(X_full, group_X_exog[g][(p+1):end, :])
        end
        n_eff_g = size(Y_eff, 1)
        valid_eff = Bool[all(isfinite, @view Y_eff[r, :]) && all(isfinite, @view X_full[r, :]) for r in 1:n_eff_g]

        # Apply transformation (:fd or :fod), then align to common sample and drop gap-invalid rows
        if transformation == :fd
            Y_trans_full = _panel_first_difference(Y_eff)
            X_trans_full = _panel_first_difference(X_full)
        else  # :fod
            Y_trans_full = _panel_fod(Y_eff; valid_rows=valid_eff)
            X_trans_full = _panel_fod(X_full; valid_rows=valid_eff)
        end
        if common_sample_skip > 0
            Y_trans_full = Y_trans_full[(common_sample_skip + 1):end, :]
            X_trans_full = X_trans_full[(common_sample_skip + 1):end, :]
        end
        keep_tr = findall(s -> all(isfinite, @view Y_trans_full[s, :]) && all(isfinite, @view X_trans_full[s, :]),
                          axes(Y_trans_full, 1))
        Y_trans = Y_trans_full[keep_tr, :]
        X_trans = X_trans_full[keep_tr, :]
        T_fd_g = size(Y_trans, 1)
        group_T_fd[g] = T_fd_g
        group_ts_fd[g] = if transformation == :fd
            Int[t_grid[p + 1 + common_sample_skip + s] for s in keep_tr]
        else
            Int[t_grid[p + common_sample_skip + s] for s in keep_tr]
        end

        # Endogenous GMM instruments for transformed equations (alignment matches :fd vs :fod).
        # Missing lagged levels on calendar gaps become 0 (Holtz-Eakin, Newey & Rosen 1988).
        collapse_gmm = collapse || pca_instruments
        Z_fd_endo[g] = _build_instruments_fd(Y_g, p, m_dim;
                                             min_lag=min_lag_endo_eff, max_lag=max_lag_endo,
                                             collapse=collapse_gmm,
                                             transformation=transformation,
                                             skip_rows=common_sample_skip,
                                             t_grid=t_grid,
                                             global_t_min=global_t_min,
                                             global_t_max=global_t_max,
                                             keep_rows=keep_tr)
        # Predetermined GMM instruments: lags >= 1 for :fd, lags >= 0 for :fod
        if n_predet > 0
            min_lag_pre = transformation == :fod ? 0 : 1
            Z_fd_predet[g] = _build_instruments_fd(group_X_predet[g], p, n_predet;
                                                   min_lag=min_lag_pre, max_lag=max_lag_endo,
                                                   collapse=collapse_gmm,
                                                   transformation=transformation,
                                                   skip_rows=common_sample_skip,
                                                   t_grid=t_grid,
                                                   global_t_min=global_t_min,
                                                   global_t_max=global_t_max,
                                                   keep_rows=keep_tr)
        end
        # Strictly exogenous IV-style instruments: transformed exog columns directly
        if n_exog > 0
            exog_start = m_dim * p + n_predet + 1
            Z_fd_exog[g] = X_trans[:, exog_start:(exog_start + n_exog - 1)]
        end

        if system_instruments
            # Level equations: Y_lev = X_lev * Phi + e_lev (valid calendar rows only)
            Y_lev_full = Y_eff[(2 + common_sample_skip):end, :]
            X_lev_full = X_full[(2 + common_sample_skip):end, :]
            keep_lev = findall(s -> all(isfinite, @view Y_lev_full[s, :]) && all(isfinite, @view X_lev_full[s, :]),
                               axes(Y_lev_full, 1))
            Y_lev = Y_lev_full[keep_lev, :]
            X_lev = X_lev_full[keep_lev, :]
            T_lev_g = size(Y_lev, 1)
            if has_sys_const
                # Constant annihilated in FD/FOD block (0), active in level block (1)
                X_trans = hcat(X_trans, zeros(T, T_fd_g, 1))
                X_lev = hcat(X_lev, ones(T, T_lev_g, 1))
            end
            group_Y_trans[g] = vcat(Y_trans, Y_lev)
            group_X_trans[g] = vcat(X_trans, X_lev)
            Z_lev_list[g] = _build_instruments_level(
                Y_g, p, m_dim;
                include_constant=system_constant,
                X_predet=(n_predet > 0 ? group_X_predet[g] : nothing),
                X_exog=(n_exog > 0 ? group_X_exog[g] : nothing),
                skip_rows=common_sample_skip,
                keep_rows=keep_lev)
        else
            group_Y_trans[g] = Y_trans
            group_X_trans[g] = X_trans
        end
    end

    # Align each GMM instrument block to its maximum width across groups (zero-padding
    # shorter groups on the right so leading lag/period columns align identically across
    # unbalanced panels without ever truncating Z_lev or Z_exog).
    max_endo_cols = maximum(size(Z, 2) for Z in Z_fd_endo)
    for g in 1:N
        ncur = size(Z_fd_endo[g], 2)
        if ncur < max_endo_cols
            Z_fd_endo[g] = hcat(Z_fd_endo[g], zeros(T, size(Z_fd_endo[g], 1), max_endo_cols - ncur))
        end
    end
    if n_predet > 0
        max_pre_cols = maximum(size(Z, 2) for Z in Z_fd_predet)
        for g in 1:N
            ncur = size(Z_fd_predet[g], 2)
            if ncur < max_pre_cols
                Z_fd_predet[g] = hcat(Z_fd_predet[g], zeros(T, size(Z_fd_predet[g], 1), max_pre_cols - ncur))
            end
        end
    end

    # Assemble transformed-equation GMM block (endogenous + predetermined)
    Z_gmm = Vector{Matrix{T}}(undef, N)
    for g in 1:N
        Z_gmm[g] = n_predet > 0 ? hcat(Z_fd_endo[g], Z_fd_predet[g]) : Z_fd_endo[g]
    end

    # Mehrhoff (2009) stacked cross-entity PCA compression of GMM-style instruments
    # (leaves IV-style exogenous columns and compact level block intact).
    if pca_instruments
        Z_gmm = _pca_reduce_group_instruments(Z_gmm;
                                              max_components=pca_max_components,
                                              min_components=max(m_dim * p + n_predet, 1))
    end

    # Assemble final per-group instrument matrices
    group_Z = Vector{Matrix{T}}(undef, N)
    for g in 1:N
        Z_fd_g = n_exog > 0 ? hcat(Z_gmm[g], Z_fd_exog[g]) : Z_gmm[g]
        if system_instruments
            T_fd_g = group_T_fd[g]
            Z_lev_g = Z_lev_list[g]
            T_lev_g, q_lev = size(Z_lev_g)
            q_fd = size(Z_fd_g, 2)
            Z_full = zeros(T, T_fd_g + T_lev_g, q_fd + q_lev)
            Z_full[1:T_fd_g, 1:q_fd] .= Z_fd_g
            Z_full[(T_fd_g + 1):end, (q_fd + 1):end] .= Z_lev_g
            group_Z[g] = Z_full
        else
            group_Z[g] = Z_fd_g
        end
    end

    n_inst = size(group_Z[1], 2)
    n_inst >= K || throw(ArgumentError(
        "Underidentified PVAR GMM: number of instruments n_inst=$n_inst must be at least number of parameters per equation K=$K."))

    if n_inst > N
        @warn "Too many instruments: PVAR GMM has n_inst=$(n_inst) moment conditions > N=$(N) groups (ratio $(round(n_inst / N, digits=2))). Instrument proliferation overfits the endogenous regressors, biases the two-step weighting matrix toward singularity, and pushes the Hansen J-test toward non-rejection (Roodman 2009, OBES 71(1):135-158). Consider collapse=true or a smaller max_lag_endo."
    end

    # Aggregate cross-products for equation-by-equation GMM
    # Each equation: y_eq = X * phi_eq + error
    # Stacked: vec(Y') = (I_m ⊗ X) vec(Phi') + vec(E')
    # Moment conditions: (I_m ⊗ Z)' vec(E') = 0

    # Compute aggregated sums
    S_ZX = zeros(T, n_inst, K)
    S_Zy = zeros(T, n_inst, m_dim)
    total_obs = 0

    for g in 1:N
        Z_g = group_Z[g]
        X_g = group_X_trans[g]
        Y_g = group_Y_trans[g]
        T_g = size(Y_g, 1)
        total_obs += T_g

        # Trim to common K columns
        X_g_use = X_g[:, 1:min(size(X_g, 2), K)]
        if size(X_g_use, 2) < K
            X_g_use = hcat(X_g_use, zeros(T, T_g, K - size(X_g_use, 2)))
        end

        S_ZX .+= Z_g' * X_g_use
        S_Zy .+= Z_g' * Y_g
    end

    # Equation-by-equation GMM estimation
    Phi = Matrix{T}(undef, m_dim, K)
    SE = Matrix{T}(undef, m_dim, K)
    PVAL = Matrix{T}(undef, m_dim, K)
    group_resid_trans = Vector{Matrix{T}}(undef, N)
    W_eq = Vector{Matrix{T}}(undef, m_dim)
    W_final = Matrix{T}(undef, 0, 0)

    # One-step GMM weighting matrix W1 = (1/N Σ_g Z_g' H_g Z_g)^{-1} (Arellano-Bond 1991,
    # Blundell-Bond 1998). Under FD, H_fd is the MA(1) tridiagonal band matrix (2 on diag,
    # -1 off-diag); under FOD, H_fod = I. For System GMM, H_g = blockdiag(H_trans, I_lev)
    # so the level equations receive identity weighting with zero cross-block coupling.
    W1_accum = zeros(T, n_inst, n_inst)
    for g in 1:N
        Z_g = group_Z[g]
        if system_instruments
            T_fd_g = group_T_fd[g]
            Z_fd_part = @view Z_g[1:T_fd_g, :]
            Z_lev_part = @view Z_g[(T_fd_g + 1):end, :]
            if transformation == :fd
                W1_accum .+= Z_fd_part' * (_ab_h_matrix(T, group_ts_fd[g]) * Z_fd_part)
            else
                W1_accum .+= Z_fd_part' * Z_fd_part
            end
            W1_accum .+= Z_lev_part' * Z_lev_part
        else
            if transformation == :fd
                W1_accum .+= Z_g' * (_ab_h_matrix(T, group_ts_fd[g]) * Z_g)
            else
                W1_accum .+= Z_g' * Z_g
            end
        end
    end
    W1_accum ./= N
    W1 = Matrix{T}(robust_inv(Hermitian((W1_accum + W1_accum') / 2); silent=true))

    coef_vcov = [zeros(T, K, K) for _ in 1:m_dim]   # full per-equation K×K GMM covariance

    for eq in 1:m_dim
        s_zy_eq = S_Zy[:, eq]

        # Solve one-step
        phi1 = linear_gmm_solve(S_ZX, s_zy_eq, W1)

        if steps == :one_step
            # Robust sandwich variance
            D_e = zeros(T, n_inst, n_inst)
            for g in 1:N
                Z_g = group_Z[g]
                X_g = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
                if size(X_g, 2) < K
                    X_g = hcat(X_g, zeros(T, size(X_g, 1), K - size(X_g, 2)))
                end
                Y_g = group_Y_trans[g]
                e_g = Y_g[:, eq] - X_g * phi1
                Ze = Z_g' * e_g
                D_e .+= Ze * Ze'
            end
            V = gmm_sandwich_vcov(S_ZX, W1, D_e)
            coef_vcov[eq] = V
            Phi[eq, :] = phi1
            se_eq = sqrt.(max.(diag(V), zero(T)))
            SE[eq, :] = se_eq
            W_eq[eq] = W1
            W_final = W1
        else
            # Two-step (or iterated): use standard uncentered Arellano-Bond / Windmeijer
            # weighting for estimation and SEs, while storing per-equation centered 1st-step
            # (or iterated fixed-point) moment covariance inverses in `W_eq` for `test_hansen_j`
            # so Hansen J is free of the uncentered Sherman-Morrison `J <= N` cap.
            phi_curr = phi1
            V1 = Matrix{T}(undef, 0, 0)  # first-step variance (for two-step Windmeijer)
            denom_cov = T(max(N - 1, 1))
            g_mat = Matrix{T}(undef, n_inst, N)

            n_steps = steps == :m_step ? max_iter : 1
            iters_done = 0
            W_curr = W1
            W_j_eq = W1
            for step in 1:n_steps
                iters_done = step
                # Compute residuals and optimal weighting matrix (uncentered for estimation)
                D_e = zeros(T, n_inst, n_inst)
                for g in 1:N
                    Z_g = group_Z[g]
                    X_g = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
                    if size(X_g, 2) < K
                        X_g = hcat(X_g, zeros(T, size(X_g, 1), K - size(X_g, 2)))
                    end
                    Y_g = group_Y_trans[g]
                    e_g = Y_g[:, eq] - X_g * phi_curr
                    Ze = Z_g' * e_g
                    D_e .+= Ze * Ze'
                    g_mat[:, g] = Ze
                end
                D_e ./= N

                W2 = Matrix{T}(robust_inv(Hermitian((D_e + D_e') / 2); silent=true))

                # Solve step
                phi_new = linear_gmm_solve(S_ZX, s_zy_eq, W2)

                # Save first-step variance for two-step Windmeijer and centered 1st-step weight for Hansen J.
                # When n_inst >= N (rank-deficient centered S_c), add scale-equivariant diagonal ridge
                # D_c + diag(D_c) so Hansen J avoids Marchenko–Pastur pole blow-up under H0 while
                # remaining strictly centered and unbounded above N under H1.
                if step == 1
                    V1 = gmm_sandwich_vcov(S_ZX, W1, D_e * N)
                    g_mean = vec(mean(g_mat; dims=2))
                    G_c = g_mat .- g_mean
                    D_c = (G_c * G_c') / denom_cov
                    D_c_sym = (D_c + D_c') / 2
                    if n_inst >= N
                        D_c_sym = D_c_sym + Diagonal(max.(diag(D_c_sym), eps(T)))
                    end
                    W_j_eq = Matrix{T}(robust_inv(Hermitian(D_c_sym); silent=true))
                end

                W_curr = W2
                if steps == :m_step && norm(phi_new - phi_curr) < T(1e-8)
                    phi_curr = phi_new
                    break
                end
                phi_curr = phi_new
            end

            if steps == :m_step && iters_done > 1
                # Re-evaluate weighting matrix at the iterated fixed point phi_curr
                D_fp = zeros(T, n_inst, n_inst)
                for g in 1:N
                    Z_g = group_Z[g]
                    X_g = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
                    if size(X_g, 2) < K
                        X_g = hcat(X_g, zeros(T, size(X_g, 1), K - size(X_g, 2)))
                    end
                    e_g = group_Y_trans[g][:, eq] - X_g * phi_curr
                    Ze = Z_g' * e_g
                    D_fp .+= Ze * Ze'
                    g_mat[:, g] = Ze
                end
                D_fp ./= N
                W_curr = Matrix{T}(robust_inv(Hermitian((D_fp + D_fp') / 2); silent=true))
                g_mean = vec(mean(g_mat; dims=2))
                G_c = g_mat .- g_mean
                D_fp_c = (G_c * G_c') / denom_cov
                D_fp_sym = (D_fp_c + D_fp_c') / 2
                if n_inst >= N
                    D_fp_sym = D_fp_sym + Diagonal(max.(diag(D_fp_sym), eps(T)))
                end
                W_j_eq = Matrix{T}(robust_inv(Hermitian(D_fp_sym); silent=true))
                bread_inv = robust_inv(S_ZX' * W_curr * S_ZX; silent=true)
                V_corrected = _windmeijer_correct_iterated(
                    S_ZX, W_curr, group_Z, group_X_trans,
                    group_Y_trans, phi_curr, eq, K, N, bread_inv)
            else
                # Two-step Windmeijer (2005) finite-sample correction evaluated at phi1
                bread_inv = robust_inv(S_ZX' * W_curr * S_ZX; silent=true)
                V_corrected = _windmeijer_correct(
                    S_ZX, W_curr, group_Z, group_X_trans,
                    group_Y_trans, phi1, phi_curr, eq, K, N, V1, bread_inv)
            end

            W_eq[eq] = W_j_eq
            W_final = W_curr
            coef_vcov[eq] = V_corrected
            Phi[eq, :] = phi_curr
            se_eq = sqrt.(max.(diag(V_corrected), zero(T)))
            SE[eq, :] = se_eq
        end

        # P-values
        for k in 1:K
            z_stat = SE[eq, k] > 0 ? Phi[eq, k] / SE[eq, k] : T(NaN)
            PVAL[eq, k] = isnan(z_stat) ? T(NaN) : T(2 * ccdf(Normal(), abs(z_stat)))
        end
    end

    # Compute level residuals for Sigma
    for g in 1:N
        Y_g = group_Y_trans[g]
        X_g = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
        if size(X_g, 2) < K
            X_g = hcat(X_g, zeros(T, size(X_g, 1), K - size(X_g, 2)))
        end
        E_g = Y_g - X_g * Phi'
        group_resid_trans[g] = E_g
    end

    # Residual covariance from level residuals (for structural analysis)
    # Use untransformed residuals from level equation
    Sigma = _compute_innovation_sigma(group_Y_levels, group_X_predet, group_X_exog,
                                       Phi, transformation, m_dim, p, K, N, n_predet, n_exog)

    # Panel descriptors
    eff_obs = [size(group_Y_trans[g], 1) for g in 1:N]
    min_obs = minimum(eff_obs)
    max_obs = maximum(eff_obs)
    avg_obs = mean(eff_obs)
    n_periods_max = maximum(obs_counts)

    _pvar_check_boundary_roots("estimate_pvar", Phi, m_dim, p)

    pvar_dts = dates !== nothing ? _coerce_model_dates(dates; freq=d.frequency) : _panel_unique_dates(d)
    PVARModel{T}(
        Phi, Sigma, SE, PVAL,
        m_dim, p, n_predet, n_exog,
        dep_names, predet_vars, exog_vars,
        method, transformation, steps, system_constant && system_instruments,
        min_lag_endo_eff, max_lag_endo, collapse, pca_instruments, pca_max_components,
        N, n_periods_max, total_obs,
        (min=min_obs, avg=avg_obs, max=max_obs),
        group_Z, group_resid_trans, W_final, n_inst,
        d, coef_vcov;
        weighting_matrices=W_eq,
        dates=pvar_dts,
        active_groups=active_groups
    )
end

"""
Windmeijer (2005) finite-sample correction of the two-step GMM coefficient covariance for
equation `eq`. The naive two-step variance `V₂ = (S_ZX'·W·S_ZX)⁻¹` (`bread_inv`) treats the
estimated optimal weight `W = A_N(φ̂₁)⁻¹` as fixed and is downward biased; the corrected covariance is

    V_c = V₂ + D·V₂ + V₂·D' + D·V₁·D'

with `V₁` the first-step robust variance and the k-th column of `D` given by

    D[:,k] = -V₂·(S_ZX'·W)·(∂A_N/∂φ_k |_{φ̂₁})·W·(Z'ê₂),

where `∂A_N/∂φ_k` is the derivative of the optimal-weighting moment covariance evaluated at the
first-step estimate `φ̂₁`, and `Z'ê₂ = Σ_g Z_g'·ê₂_g` is the second-step moment vector. (audit F-07:
the previous version computed the derivative matrices but discarded them, so no correction applied.)
"""
function _windmeijer_correct(S_ZX::Matrix{T}, W::Matrix{T},
                              group_Z, group_X_trans, group_Y_trans,
                              phi1::Vector{T}, phi2::Vector{T}, eq::Int, K::Int, N::Int,
                              V1::Matrix{T}, bread_inv::Matrix{T}) where {T}
    n_inst = size(S_ZX, 1)
    isempty(V1) && return bread_inv

    # Trimmed/padded regressor block for a group (matches the estimation loop).
    _Xg(g) = begin
        Xg = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
        size(Xg, 2) < K ? hcat(Xg, zeros(T, size(Xg, 1), K - size(Xg, 2))) : Xg
    end

    # Second-step moment vector Z'ê₂ = Σ_g Z_g'(Y_g[:,eq] − X_g·φ̂₂)
    Zres2 = zeros(T, n_inst)
    for g in 1:N
        Zres2 .+= group_Z[g]' * (group_Y_trans[g][:, eq] - _Xg(g) * phi2)
    end
    WZr2  = W * Zres2          # n_inst
    SZXtW = S_ZX' * W          # K × n_inst

    # Correctly-scaled efficient two-step variance V₂ = (Ḡ'W₂Ḡ)⁻¹. With the code's weight
    # W = A_N(φ̂₁)⁻¹ = inv((1/N)·Ω₁) this equals the robust sandwich at W with the first-step
    # moment covariance Ω₁ = Σ_g (Z_g'ê₁_g)(Z_g'ê₁_g)' (= N·bread_inv, but computed as a sandwich
    # so it is robust to the weight's scaling). `bread_inv` itself is the (1/N)-scaled inverse and
    # is the right object inside the D formula below.
    Omega1 = zeros(T, n_inst, n_inst)
    for g in 1:N
        g1 = group_Z[g]' * (group_Y_trans[g][:, eq] - _Xg(g) * phi1)
        Omega1 .+= g1 * g1'
    end
    V2 = gmm_sandwich_vcov(S_ZX, W, Omega1)

    # D[:,k] = -bread_inv · SZXtW · (∂A_N/∂φ_k at φ̂₁) · W · Z'ê₂ ; A_N = (1/N) Σ_g (Z_g'e₁_g)(Z_g'e₁_g)'
    D = zeros(T, K, K)
    for k in 1:K
        dA = zeros(T, n_inst, n_inst)
        for g in 1:N
            Z_g = group_Z[g]; X_g = _Xg(g)
            g1  = Z_g' * (group_Y_trans[g][:, eq] - X_g * phi1)   # first-step moment contribution
            dgk = Z_g' * (-X_g[:, k])                             # ∂(Z_g'e_g)/∂φ_k
            dA .+= dgk * g1' + g1 * dgk'
        end
        dA ./= N
        D[:, k] = -bread_inv * (SZXtW * (dA * WZr2))
    end

    V_corrected = V2 + D * V2 + V2 * D' + D * V1 * D'
    V_corrected = (V_corrected + V_corrected') / 2               # enforce symmetry
    @inbounds for i in 1:K
        V_corrected[i, i] <= zero(T) && (V_corrected[i, i] = V2[i, i])   # safety floor
    end
    V_corrected
end

"""
Hansen & Lee (2021) / Windmeijer (2005 §4.2) finite-sample variance correction for
iterated (`:m_step`) GMM evaluated at the fixed point `phi_fp` and optimal weight `W(phi_fp)`:
`V_iter = (I - D)^{-1} V_2 (I - D')^{-1}`, where `D[:, k] = -bread_inv · S_ZX'W · (∂A_N/∂φ_k |_{phi_fp}) · W · (Z'ê_fp)`.
Falls back to the first-order symmetric expansion `V_2 + D V_2 + V_2 D' + D V_2 D'` if `I - D`
is near-singular (spectral radius of `D >= 0.95`).
"""
function _windmeijer_correct_iterated(S_ZX::Matrix{T}, W::Matrix{T},
                                      group_Z, group_X_trans, group_Y_trans,
                                      phi_fp::Vector{T}, eq::Int, K::Int, N::Int,
                                      bread_inv::Matrix{T}) where {T}
    n_inst = size(S_ZX, 1)
    _Xg(g) = begin
        Xg = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
        size(Xg, 2) < K ? hcat(Xg, zeros(T, size(Xg, 1), K - size(Xg, 2))) : Xg
    end

    Zres = zeros(T, n_inst)
    Omega_fp = zeros(T, n_inst, n_inst)
    for g in 1:N
        gg = group_Z[g]' * (group_Y_trans[g][:, eq] - _Xg(g) * phi_fp)
        Zres .+= gg
        Omega_fp .+= gg * gg'
    end
    V2 = gmm_sandwich_vcov(S_ZX, W, Omega_fp)

    WZr = W * Zres
    SZXtW = S_ZX' * W

    D = zeros(T, K, K)
    for k in 1:K
        dA = zeros(T, n_inst, n_inst)
        for g in 1:N
            Z_g = group_Z[g]; X_g = _Xg(g)
            gg  = Z_g' * (group_Y_trans[g][:, eq] - X_g * phi_fp)
            dgk = Z_g' * (-X_g[:, k])
            dA .+= dgk * gg' + gg * dgk'
        end
        dA ./= N
        D[:, k] = -bread_inv * (SZXtW * (dA * WZr))
    end

    max_mod = all(isfinite, D) ? maximum(abs, eigvals(D)) : T(Inf)
    V_corrected = if isfinite(max_mod) && max_mod < T(0.95)
        M_inv = robust_inv(Matrix{T}(I, K, K) - D; silent=true)
        M_inv * V2 * M_inv'
    else
        V2 + D * V2 + V2 * D' + D * V2 * D'
    end
    V_corrected = (V_corrected + V_corrected') / 2
    @inbounds for i in 1:K
        V_corrected[i, i] <= zero(T) && (V_corrected[i, i] = V2[i, i])
    end
    V_corrected
end

"""Compute level residual covariance Sigma for structural analysis."""
function _compute_innovation_sigma(group_Y_levels::Vector{Matrix{T}},
                                    group_X_predet, group_X_exog,
                                    Phi::Matrix{T}, transformation::Symbol,
                                    m_dim::Int, p::Int, K::Int, N::Int,
                                    n_predet::Int, n_exog::Int) where {T}
    # Structural Σ for IRF/FEVD must be the covariance of the idiosyncratic innovation ε,
    # NOT of the level residual α_i + ε (which inflates Σ by Var(α_i) on the diagonal and
    # by between-unit cross terms off-diagonal). Recompute from the SAME transformation used
    # for estimation, then map the transformed-residual covariance back to the level scale.
    Sigma = zeros(T, m_dim, m_dim)
    total = 0
    for g in 1:N
        Y_g = group_Y_levels[g]
        size(Y_g, 1) <= p + 1 && continue
        Y_eff, X_lag = _panel_lag_levels(Y_g, p)
        X_full = X_lag
        if n_predet > 0
            X_full = hcat(X_full, group_X_predet[g][(p+1):end, :])
        end
        if n_exog > 0
            X_full = hcat(X_full, group_X_exog[g][(p+1):end, :])
        end
        n_eff_g = size(Y_eff, 1)
        valid_eff = Bool[all(isfinite, @view Y_eff[r, :]) && all(isfinite, @view X_full[r, :]) for r in 1:n_eff_g]
        if transformation == :fd
            Yt_full = _panel_first_difference(Y_eff)
            Xt_full = _panel_first_difference(X_full)
        else
            Yt_full = _panel_fod(Y_eff; valid_rows=valid_eff)
            Xt_full = _panel_fod(X_full; valid_rows=valid_eff)
        end
        keep_r = findall(s -> all(isfinite, @view Yt_full[s, :]) && all(isfinite, @view Xt_full[s, :]),
                         axes(Yt_full, 1))
        isempty(keep_r) && continue
        Yt = Yt_full[keep_r, :]
        Xt = Xt_full[keep_r, :]
        Xu = Xt[:, 1:min(size(Xt, 2), K)]
        if size(Xu, 2) < K
            Xu = hcat(Xu, zeros(T, size(Xu, 1), K - size(Xu, 2)))
        end
        E = Yt - Xu * Phi'
        Sigma .+= E' * E
        total += size(E, 1)
    end
    # FD: E[Δε_t Δε_t'] = 2Σ (ε iid, homoskedastic) ⇒ scale 0.5. FOD/Helmert is orthonormal
    # ⇒ transformed-error covariance = Σ exactly ⇒ scale 1.0.
    scale = transformation == :fd ? T(0.5) : one(T)
    total > 0 ? scale .* (Sigma ./ total) : Sigma
end

# =============================================================================
# FE-OLS within estimator
# =============================================================================

"""
    estimate_pvar_feols(d::PanelData{T}, p::Int; kwargs...) -> PVARModel{T}

Estimate Panel VAR(p) via Fixed Effects OLS (within estimator).

Simpler than GMM but subject to Nickell (1981) bias when T is small relative to N.
Uses within-group demeaning to remove fixed effects, then pooled OLS with
cluster-robust standard errors.

# Arguments
- `d::PanelData{T}` — panel data
- `p::Int` — number of lags

# Keyword Arguments
- `dependent_vars::Union{Vector{String},Nothing}=nothing` — endogenous variable names
- `predet_vars::Vector{String}=String[]` — predetermined variable names
- `exog_vars::Vector{String}=String[]` — strictly exogenous variable names
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Examples
```julia
pd = xtset(df, :id, :time)
model = estimate_pvar_feols(pd, 2)
```
"""
function estimate_pvar_feols(d::PanelData{T}, p::Int;
                             dependent_vars::Union{Vector{String},Nothing}=nothing,
                             predet_vars::Vector{String}=String[],
                             exog_vars::Vector{String}=String[],
                             dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    p < 1 && throw(ArgumentError("Number of lags p must be positive"))

    dep_names = something(dependent_vars, copy(d.varnames))
    dep_idx = [findfirst(==(v), d.varnames) for v in dep_names]
    any(isnothing, dep_idx) && throw(ArgumentError("Some dependent variables not found"))
    dep_idx = Int[i for i in dep_idx]

    predet_idx = Int[]
    for v in predet_vars
        idx = findfirst(==(v), d.varnames)
        idx === nothing && throw(ArgumentError("Predetermined variable '$v' not found"))
        push!(predet_idx, idx)
    end
    exog_idx = Int[]
    for v in exog_vars
        idx = findfirst(==(v), d.varnames)
        idx === nothing && throw(ArgumentError("Exogenous variable '$v' not found"))
        push!(exog_idx, idx)
    end

    m_dim = length(dep_idx)
    n_predet = length(predet_idx)
    n_exog = length(exog_idx)
    K = m_dim * p + n_predet + n_exog

    N = ngroups(d)

    # Collect demeaned data per group, then pool
    Y_pool = Matrix{T}(undef, 0, m_dim)
    X_pool = Matrix{T}(undef, 0, K)
    group_ranges = Vector{Union{Nothing,UnitRange{Int}}}(nothing, N)
    obs_counts = Int[]
    row_offset = 0

    for g in 1:N
        gd = group_data(d, g)
        Y_obs = Matrix{T}(gd.data[:, dep_idx])
        all(isfinite, Y_obs) || throw(ArgumentError(
            "estimate_pvar_feols: dependent variables contain NaN or Inf in group $g"))
        Ti_obs = size(Y_obs, 1)
        push!(obs_counts, Ti_obs)

        Xp_obs = n_predet > 0 ? Matrix{T}(gd.data[:, predet_idx]) : Matrix{T}(undef, Ti_obs, 0)
        n_predet > 0 && (all(isfinite, Xp_obs) || throw(ArgumentError(
            "estimate_pvar_feols: predetermined variables contain NaN or Inf in group $g")))
        Xe_obs = n_exog > 0 ? Matrix{T}(gd.data[:, exog_idx]) : Matrix{T}(undef, Ti_obs, 0)
        n_exog > 0 && (all(isfinite, Xe_obs) || throw(ArgumentError(
            "estimate_pvar_feols: exogenous variables contain NaN or Inf in group $g")))

        Ti_obs <= p && continue

        Y_g, Xp_g, Xe_g, _, _ = _panel_expand_calendar(Y_obs, Xp_obs, Xe_obs, gd.time_index)
        size(Y_g, 1) <= p && continue

        Y_eff_full = Y_g[(p+1):end, :]
        X_full = _panel_lag(Y_g, p)
        n_predet > 0 && (X_full = hcat(X_full, Xp_g[(p+1):end, :]))
        n_exog > 0 && (X_full = hcat(X_full, Xe_g[(p+1):end, :]))

        keep_g = findall(r -> all(isfinite, @view Y_eff_full[r, :]) && all(isfinite, @view X_full[r, :]),
                         axes(Y_eff_full, 1))
        # Within-group FE demeaning annihilates singleton effective rows (Y_dm == 0, X_dm == 0),
        # so require >= 2 valid rows after lags to contribute to estimation and DoF.
        length(keep_g) < 2 && continue
        Y_eff = Y_eff_full[keep_g, :]
        X_use = X_full[keep_g, :]

        # Demean strictly over valid calendar-aligned rows
        Y_dm = _panel_demean(Y_eff)
        X_dm = _panel_demean(X_use)

        T_eff = size(Y_dm, 1)
        Y_pool = vcat(Y_pool, Y_dm)
        X_pool = vcat(X_pool, X_dm)
        group_ranges[g] = (row_offset+1):(row_offset+T_eff)
        row_offset += T_eff
    end

    total_obs = size(Y_pool, 1)
    n_active_groups = count(!isnothing, group_ranges)
    n_active_groups >= 2 || throw(ArgumentError(
        "estimate_pvar_feols: requires at least 2 active groups with > $p observations (got $n_active_groups)."))
    total_obs > n_active_groups + K || throw(ArgumentError(
        "Not enough observations for PVAR FE-OLS: total_obs=$total_obs must exceed n_active_groups + K = $(n_active_groups + K)."))

    # Pooled OLS equation by equation
    Phi = Matrix{T}(undef, m_dim, K)
    SE = Matrix{T}(undef, m_dim, K)
    PVAL = Matrix{T}(undef, m_dim, K)

    XtX_inv = robust_inv(X_pool' * X_pool; silent=true)
    coef_vcov = [zeros(T, K, K) for _ in 1:m_dim]   # full per-equation cluster-robust covariance

    for eq in 1:m_dim
        y_eq = Y_pool[:, eq]
        phi_eq = XtX_inv * (X_pool' * y_eq)

        # Cluster-robust standard errors (groups are clusters)
        e_eq = y_eq - X_pool * phi_eq
        meat = zeros(T, K, K)
        for g in 1:N
            gr = group_ranges[g]
            if gr !== nothing
                Xe = X_pool[gr, :]' * e_eq[gr]
                meat .+= Xe * Xe'
            end
        end
        # Small-sample correction: G/(G-1) * (n-1)/(n-K) using active group count G
        n_eff = total_obs
        correction = T(n_active_groups) / T(n_active_groups - 1) * T(n_eff - 1) / T(n_eff - K)
        V_cluster = correction * XtX_inv * meat * XtX_inv
        coef_vcov[eq] = V_cluster

        Phi[eq, :] = phi_eq
        SE[eq, :] = sqrt.(max.(diag(V_cluster), zero(T)))
        for k in 1:K
            z_stat = SE[eq, k] > 0 ? Phi[eq, k] / SE[eq, k] : T(NaN)
            PVAL[eq, k] = isnan(z_stat) ? T(NaN) : T(2 * ccdf(Normal(), abs(z_stat)))
        end
    end

    # Sigma from WITHIN residuals with absorbed-FE degrees-of-freedom adjustment
    # (within-demeaning consumes n_active_groups intercepts plus K slope params per eq).
    E_pool = Y_pool - X_pool * Phi'
    dof_fe = total_obs - n_active_groups - K
    Sigma = (E_pool' * E_pool) ./ T(dof_fe)

    active_groups = Int[g for g in 1:N if group_ranges[g] !== nothing]
    eff_obs = Int[length(group_ranges[g]::UnitRange{Int}) for g in active_groups]
    n_periods_max = maximum(obs_counts)
    empty_Z = [zeros(T, 0, 0) for _ in active_groups]
    group_E = [Matrix{T}(E_pool[group_ranges[g]::UnitRange{Int}, :]) for g in active_groups]

    _pvar_check_boundary_roots("estimate_pvar_feols", Phi, m_dim, p)

    pvar_dts = dates !== nothing ? _coerce_model_dates(dates; freq=d.frequency) : _panel_unique_dates(d)
    PVARModel{T}(
        Phi, Sigma, SE, PVAL,
        m_dim, p, n_predet, n_exog,
        dep_names, predet_vars, exog_vars,
        :fe_ols, :demean, :one_step, false,
        2, 99, false, false, 0,   # instrument knobs unused for FE-OLS
        n_active_groups, n_periods_max, total_obs,
        (min=minimum(eff_obs), avg=mean(eff_obs), max=maximum(eff_obs)),
        empty_Z, group_E, zeros(T, 0, 0), 0,
        d, coef_vcov;
        dates=pvar_dts,
        active_groups=active_groups
    )
end

function _pvar_check_boundary_roots(fn::AbstractString, Phi::AbstractMatrix{T},
                                    m_dim::Int, p::Int) where {T<:AbstractFloat}
    p > 0 && m_dim > 0 || return nothing
    A_block = @view Phi[:, 1:(m_dim * p)]
    all(isfinite, A_block) || return nothing
    np = m_dim * p
    F = zeros(T, np, np)
    for l in 1:p
        cols = ((l - 1) * m_dim + 1):(l * m_dim)
        F[1:m_dim, cols] .= @view A_block[:, cols]
    end
    if p > 1
        for i in 1:(p - 1)
            F[(i * m_dim + 1):((i + 1) * m_dim), ((i - 1) * m_dim + 1):(i * m_dim)] .= I(m_dim)
        end
    end
    max_mod = maximum(abs, eigvals(F))
    if isfinite(max_mod) && max_mod >= 0.999
        @warn "$fn: PVAR companion matrix has maximum eigenvalue modulus $(round(max_mod; digits=5)) (>= 0.999); model may be non-stationary or near unit root."
    end
    return nothing
end
