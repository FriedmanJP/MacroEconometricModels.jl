# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
News decomposition for DFM and BVAR nowcasting (Bańbura & Modugno 2014).

Decomposes the revision of a nowcast into contributions from new data
releases (news), data revisions, and parameter re-estimation.
"""

# =============================================================================
# Shared internals (DFM + BVAR)
# =============================================================================

# Identify new releases (NaN in old, observed in new) and revisions (observed in
# both, value moved), and patch the revised-old baseline. Operates on raw levels;
# each method scales to its own working units afterwards.
function _news_vintage_sets(
    X_new_mat::Matrix{T}, X_old_mat::Matrix{T},
) where {T<:AbstractFloat}
    # Identify new data releases: positions where old is NaN but new is not
    i_new = findall((isnan.(X_old_mat)) .& (.!isnan.(X_new_mat)))
    # Identify revisions: cells observed in BOTH vintages whose value actually moved.
    # An exact `!=` also flags round-trip standardization noise (~1e-13), which turns
    # every observed cell into a "revision" (#573).
    _is_revised(a, b) = abs(a - b) > T(1e-9) * max(one(T), abs(a))
    i_rev = findall((.!isnan.(X_old_mat)) .& (.!isnan.(X_new_mat)) .&
                    _is_revised.(X_old_mat, X_new_mat))

    # Revisions are not news. The Bańbura–Modugno weights are derived for cells that were
    # MISSING in the old vintage, so they cannot price an already-observed cell that merely
    # changed value. The revision impact is instead the conditional-expectation difference
    # between the old vintage and the old vintage with the revised values patched in, at
    # fixed parameters; the news step then runs from that revised-old baseline, so the news
    # weights only ever see genuinely new cells (#573).
    X_base = copy(X_old_mat)
    for idx in i_rev
        X_base[idx] = X_new_mat[idx]
    end
    return i_new, i_rev, X_base
end

# Bańbura–Modugno joint news system over working-scale vintages (T_obs × N).
# `unscale`/`level_shift` map working units back to levels:
# DFM passes (Wx[target_var], Mx[target_var]); BVAR passes (1, μ[target_var]).
function _news_kernel(y_new::Matrix{T}, y_old::Matrix{T}, y_base::Matrix{T},
        A::Matrix{T}, C::Matrix{T}, Q::Matrix{T}, R::Matrix{T},
        x0::Vector{T}, P0::Matrix{T},
        i_new::Vector{CartesianIndex{2}}, i_rev::Vector{CartesianIndex{2}},
        target_period::Int, target_var::Int,
        groups::Union{Vector{Int},Nothing}, group_names::Union{Vector{String},Nothing},
        unscale::T, level_shift::T;
        dates::Union{Nothing,Vector{String}}=nothing,
        varnames::Union{Nothing,Vector{String}}=nothing) where {T<:AbstractFloat}
    T_obs, N = size(y_new)

    # Baseline (revised-old) smoother: lagged cross-covariances are only needed when
    # there are new releases (n_releases > 0).
    n_releases = length(i_new)
    if n_releases > 0
        release_times = [idx[1] for idx in i_new]
        all_times = vcat(target_period, release_times)
        kmax = max(min(maximum(all_times) - minimum(all_times), T_obs - 1), 1)
        x_smooth_base, P_smooth_base, Plag_base, _ = _kalman_smoother_lag(
            y_base', A, C, Q, R, x0, P0, kmax,
        )
    else
        release_times = Int[]
        x_smooth_base, _, _, _ = _kalman_smoother_missing(y_base', A, C, Q, R, x0, P0)
        P_smooth_base = nothing
        Plag_base = nothing
    end
    x_smooth_new, _, _, _ = _kalman_smoother_missing(y_new', A, C, Q, R, x0, P0)

    # Nowcast implied by a smoothed state path (in levels)
    _nowcast_from(xs) = dot(@view(C[target_var, :]), @view(xs[:, target_period])) * unscale + level_shift

    now_base = _nowcast_from(x_smooth_base)
    now_new = _nowcast_from(x_smooth_new)
    # The old-vintage nowcast needs its own smoother pass only when something was revised.
    now_old = if isempty(i_rev)
        now_base
    else
        x_smooth_old, _, _, _ = _kalman_smoother_missing(y_old', A, C, Q, R, x0, P0)
        _nowcast_from(x_smooth_old)
    end
    impact_revision = now_base - now_old

    # Compute news impacts (Bańbura–Modugno joint news system) without O(n_releases²)
    # state-covariance matrix copies or permutedims allocations.
    impact_news = zeros(T, n_releases)
    variable_names = String[]

    if n_releases > 0
        state_dim = size(C, 2)
        release_var = [idx[2] for idx in i_new]
        I_vec = zeros(T, n_releases)
        for k in 1:n_releases
            t_k, v_k = release_times[k], release_var[k]
            v_lbl = (varnames !== nothing && 1 <= v_k <= length(varnames)) ? varnames[v_k] : "Var$(v_k)"
            t_lbl = (dates !== nothing && 1 <= t_k <= length(dates)) ? dates[t_k] : "t$(t_k)"
            push!(variable_names, "$(v_lbl)_$(t_lbl)")
            I_vec[k] = y_new[t_k, v_k] - dot(@view(C[v_k, :]), @view(x_smooth_base[:, t_k]))
        end
        tmp = Vector{T}(undef, state_dim)
        VarI = zeros(T, n_releases, n_releases)
        @inbounds for k in 1:n_releases
            t_k, v_k = release_times[k], release_var[k]
            ck = @view C[v_k, :]
            for l in k:n_releases
                t_l, v_l = release_times[l], release_var[l]
                cl = @view C[v_l, :]
                val = if t_k == t_l
                    mul!(tmp, @view(P_smooth_base[:, :, t_k]), cl)
                    dot(ck, tmp) + R[v_k, v_l]
                elseif t_k > t_l
                    mul!(tmp, @view(Plag_base[t_k - t_l][:, :, t_k]), cl)
                    dot(ck, tmp)
                else
                    # ck' * Plag(t_l, t_k)' * cl == cl' * Plag(t_l, t_k) * ck
                    mul!(tmp, @view(Plag_base[t_l - t_k][:, :, t_l]), ck)
                    dot(cl, tmp)
                end
                VarI[k, l] = val
                VarI[l, k] = val
            end
        end
        CovFI = zeros(T, n_releases)
        c_tgt = @view C[target_var, :]
        @inbounds for k in 1:n_releases
            t_k, v_k = release_times[k], release_var[k]
            ck = @view C[v_k, :]
            CovFI[k] = if target_period == t_k
                mul!(tmp, @view(P_smooth_base[:, :, target_period]), ck)
                dot(c_tgt, tmp)
            elseif target_period > t_k
                mul!(tmp, @view(Plag_base[target_period - t_k][:, :, target_period]), ck)
                dot(c_tgt, tmp)
            else
                mul!(tmp, @view(Plag_base[t_k - target_period][:, :, t_k]), c_tgt)
                dot(ck, tmp)
            end
        end
        Bw = robust_inv(Symmetric(VarI)) * CovFI
        for k in 1:n_releases
            impact_news[k] = Bw[k] * I_vec[k] * unscale
        end
    end

    # Total revision decomposition: news + data revisions + residual (re-estimation)
    total_revision = now_new - now_old
    sum_news = sum(impact_news)
    impact_reestimation = total_revision - sum_news - impact_revision

    # Group aggregation
    if groups !== nothing
        n_groups = maximum(groups)
        group_impacts = zeros(T, n_groups)
        for (k, idx) in enumerate(i_new)
            v_k = idx[2]
            if v_k <= length(groups)
                g = groups[v_k]
                group_impacts[g] += impact_news[k]
            end
        end
        if group_names !== nothing && length(group_names) != n_groups
            throw(ArgumentError(
                "group_names length ($(length(group_names))) must match " *
                "number of groups ($n_groups)",
            ))
        end
        gn = group_names !== nothing ? group_names : ["Group $i" for i in 1:n_groups]
    else
        # Default: one group per variable
        group_impacts = zeros(T, N)
        for (k, idx) in enumerate(i_new)
            v_k = idx[2]
            group_impacts[v_k] += impact_news[k]
        end
        if group_names !== nothing && length(group_names) != N
            throw(ArgumentError(
                "group_names length ($(length(group_names))) must match " *
                "number of variables ($N)",
            ))
        end
        gn = group_names !== nothing ? group_names :
             (varnames !== nothing && length(varnames) == N ? copy(varnames) : ["Var$i" for i in 1:N])
    end

    return NowcastNews{T}(now_old, now_new, impact_news, impact_revision,
                          impact_reestimation, group_impacts, gn, variable_names)
end

# =============================================================================
# Public API
# =============================================================================

function _resolve_news_target_period(tp::Int, ::Union{Nothing,Vector{String}}, ::Int)
    return tp
end

function _resolve_news_target_period(tp::Union{AbstractString,Dates.Date,Dates.DateTime},
                                     dts::Union{Nothing,Vector{String}},
                                     T_obs::Int)
    (dts === nothing || isempty(dts)) && throw(ArgumentError(
        "Calendar target_period '$tp' requires attached `dates` on the model, TimeSeriesData, or `dates=` keyword"))
    st = tp isa Union{Dates.Date,Dates.DateTime} ? Dates.format(Dates.Date(tp), "yyyy-mm-dd") : strip(String(tp))
    idx = findfirst(==(st), dts)
    if idx === nothing
        dt = tryparse(Dates.Date, st)
        if dt !== nothing
            for freq in (Monthly, Quarterly, Yearly, Daily)
                idx = findfirst(==(_format_date(dt, freq)), dts)
                idx !== nothing && break
            end
        end
    end
    idx === nothing && throw(ArgumentError("target_period '$tp' not found in dates ($(first(dts)) – $(last(dts)))"))
    return idx
end

"""
    nowcast_news(model::NowcastDFM, X_old, X_new, target_period;
                 target_var=size(X_new,2), groups=nothing,
                 group_names=nothing, dates=nothing, varnames=nothing) -> NowcastNews{T}

Compute news decomposition between two data vintages.

Identifies new data releases (positions where `X_old` is NaN but `X_new` is
not) and computes their individual impacts on the nowcast via Kalman gain weights.
Cells observed in both vintages whose value changed are *revisions*, not news: their
joint impact is the difference between the nowcast under `X_old` and the nowcast under
`X_old` with the revised values patched in, at fixed parameters. Whatever the news and
revision terms leave unexplained is attributed to parameter re-estimation.

# Arguments
- `model::NowcastDFM`: estimated DFM model.
- `X_old`: old data vintage (`T_obs × N` matrix or `TimeSeriesData`, with more `NaN` entries).
- `X_new`: new data vintage (same dimensions as `X_old`).
- `target_period`: integer period index or calendar date label/`Date` for the nowcast target.

# Keyword Arguments
- `target_var::Int=size(X_new, 2)`: target variable column index (or variable name on `TimeSeriesData`).
- `groups::Union{Vector{Int},Nothing}=nothing`: group assignment per variable for release aggregation.
- `group_names::Union{Vector{String},Nothing}=nothing`: labels for each group (auto-generated if omitted).
- `dates::Union{Nothing,AbstractVector}=nothing`: optional calendar date labels overriding `model.dates`.
- `varnames::Union{Nothing,Vector{String}}=nothing`: optional variable names overriding `model.varnames`.

# Returns
- `NowcastNews{T}`: per-release impacts and total revision decomposition.

# References
- Bańbura, Marta, and Michele Modugno. 2014. "Maximum Likelihood Estimation of Factor Models on Datasets with Arbitrary Pattern of Missing Data." *Journal of Applied Econometrics* 29 (1): 133–160.
"""
function nowcast_news(
    model::NowcastDFM{T},
    X_old::AbstractMatrix,
    X_new::AbstractMatrix,
    target_period::Union{Int,AbstractString,Dates.Date,Dates.DateTime};
    target_var::Int=size(X_new, 2),
    groups::Union{Vector{Int},Nothing}=nothing,
    group_names::Union{Vector{String},Nothing}=nothing,
    dates::Union{Nothing,AbstractVector}=nothing,
    varnames::Union{Nothing,AbstractVector{<:Union{AbstractString,Symbol}}}=nothing,
) where {T<:AbstractFloat}
    T_obs, N = size(X_new)
    size(X_old) == (T_obs, N) || throw(ArgumentError("X_new and X_old must have same size"))
    N == model.nM + model.nQ || throw(ArgumentError(
        "X_new has $N columns, expected $(model.nM + model.nQ) (model.nM + model.nQ)"))
    dts_eff = dates !== nothing ? _coerce_model_dates(dates; len=T_obs) :
              (model.dates !== nothing && length(model.dates) == T_obs ? model.dates : nothing)
    vns_eff = varnames !== nothing ? String.(collect(varnames)) :
              (model.varnames !== nothing && length(model.varnames) == N ? model.varnames : nothing)
    tp_idx = _resolve_news_target_period(target_period, dts_eff, T_obs)
    1 <= tp_idx <= T_obs || throw(ArgumentError("target_period out of range"))
    1 <= target_var <= N || throw(ArgumentError("target_var out of range"))
    if groups !== nothing
        length(groups) == N || throw(ArgumentError(
            "groups length ($(length(groups))) must equal number of variables ($N)"))
        all(g -> g >= 1, groups) || throw(ArgumentError("all group indices must be >= 1"))
    end

    X_new_mat = Matrix{T}(X_new)
    X_old_mat = Matrix{T}(X_old)
    (any(isinf, X_old_mat) || any(isinf, X_new_mat)) &&
        throw(ArgumentError("X_old and X_new must not contain Inf/-Inf values; use NaN for missing observations"))
    i_new, i_rev, X_base = _news_vintage_sets(X_new_mat, X_old_mat)

    # Standardize with model parameters
    x_new = (X_new_mat .- model.Mx') ./ model.Wx'
    x_old = (X_old_mat .- model.Mx') ./ model.Wx'
    x_base = (X_base .- model.Mx') ./ model.Wx'

    A, C, Q, R = model.A, model.C, model.Q, model.R
    Z_0, V_0 = model.Z_0, model.V_0
    return _news_kernel(x_new, x_old, x_base, A, C, Q, R, Z_0, V_0,
        i_new, i_rev, tp_idx, target_var, groups, group_names,
        model.Wx[target_var], model.Mx[target_var];
        dates=dts_eff, varnames=vns_eff)
end

"""
    nowcast_news(model::NowcastBVAR, X_old, X_new, target_period;
                 target_var=size(X_new,2), groups=nothing,
                 group_names=nothing) -> NowcastNews{T}

Compute news decomposition between two data vintages for a BVAR nowcast.

Same Bańbura–Modugno semantics as the DFM method: per-release Kalman-gain
impacts, revision-vs-news distinction, and the total-revision decomposition.
The BVAR(`lags`) runs in companion state-space form (state
`[y_t; …; y_{t-lags+1}]`, observation `C = [I 0]`, tiny measurement ridge),
centred by the steady-state mean — the same construction the ragged-edge
smoother fill uses — so quarterly columns observed every 3rd month are
handled by the missing-data smoother exactly as monthly ones.

# Arguments
- `model::NowcastBVAR` — estimated BVAR nowcast model
- `X_old::AbstractMatrix` — old data vintage (T_obs × N, more NaN)
- `X_new::AbstractMatrix` — new data vintage (same size)
- `target_period::Int` — time period for which to compute nowcast

# Keyword Arguments
- `target_var::Int` — target variable index (default: last column)
- `groups::Union{Vector{Int},Nothing}` — group assignment per variable (for aggregation)
- `group_names::Union{Vector{String},Nothing}` — labels for each group
  (auto-generated if omitted)

# Returns
`NowcastNews{T}` with per-release impacts and total decomposition.

# References
- Bańbura, M. & Modugno, M. (2014). Maximum Likelihood Estimation of Factor
  Models on Datasets with Arbitrary Pattern of Missing Data.
"""
function nowcast_news(
    model::NowcastBVAR{T},
    X_old::AbstractMatrix,
    X_new::AbstractMatrix,
    target_period::Union{Int,AbstractString,Dates.Date,Dates.DateTime};
    target_var::Int=size(X_new, 2),
    groups::Union{Vector{Int},Nothing}=nothing,
    group_names::Union{Vector{String},Nothing}=nothing,
    dates::Union{Nothing,AbstractVector}=nothing,
    varnames::Union{Nothing,AbstractVector{<:Union{AbstractString,Symbol}}}=nothing,
) where {T<:AbstractFloat}
    T_obs, N = size(X_new)
    size(X_old) == (T_obs, N) || throw(ArgumentError("X_new and X_old must have same size"))
    N == model.nM + model.nQ || throw(ArgumentError(
        "X_new has $N columns, expected $(model.nM + model.nQ) (model.nM + model.nQ)"))
    dts_eff = dates !== nothing ? _coerce_model_dates(dates; len=T_obs) :
              (model.dates !== nothing && length(model.dates) == T_obs ? model.dates : nothing)
    vns_eff = varnames !== nothing ? String.(collect(varnames)) :
              (model.varnames !== nothing && length(model.varnames) == N ? model.varnames : nothing)
    tp_idx = _resolve_news_target_period(target_period, dts_eff, T_obs)
    1 <= tp_idx <= T_obs || throw(ArgumentError("target_period out of range"))
    1 <= target_var <= N || throw(ArgumentError("target_var out of range"))
    if groups !== nothing
        length(groups) == N || throw(ArgumentError(
            "groups length ($(length(groups))) must equal number of variables ($N)"))
        all(g -> g >= 1, groups) || throw(ArgumentError("all group indices must be >= 1"))
    end

    X_new_mat = Matrix{T}(X_new)
    X_old_mat = Matrix{T}(X_old)
    (any(isinf, X_old_mat) || any(isinf, X_new_mat)) &&
        throw(ArgumentError("X_old and X_new must not contain Inf/-Inf values; use NaN for missing observations"))
    i_new, i_rev, X_base = _news_vintage_sets(X_new_mat, X_old_mat)

    A, C, Q, R, x0, P0, mu = _bvar_companion_statespace(Matrix{T}(model.data),
        Matrix{T}(model.beta), Matrix{T}(model.sigma), model.lags;
        nM=model.nM, nQ=model.nQ)
    y_new = X_new_mat .- mu'
    y_old = X_old_mat .- mu'
    y_base = X_base .- mu'
    return _news_kernel(y_new, y_old, y_base, A, C, Q, R, x0, P0,
        i_new, i_rev, tp_idx, target_var, groups, group_names,
        one(T), mu[target_var];
        dates=dts_eff, varnames=vns_eff)
end
