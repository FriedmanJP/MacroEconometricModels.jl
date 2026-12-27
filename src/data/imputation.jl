# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Unified domain- and edge-safe single imputation suite across `TimeSeriesData`,
`PanelData`, and `CrossSectionData` (#1125):
- Family A (univariate & seasonal time series, within-entity on panels):
  `:locf`, `:nocb`, `:linear`, `:pchip`, `:cubic_spline`, `:akima`,
  `:moving_median`, `:moving_mean`, `:kalman_level`, `:kalman_trend`,
  `:kalman_bsm`, `:kalman_arima`.
- Family B (multivariate macro time series):
  `:dfm` (tcode-aware Bańbura–Modugno EM Kalman smoother), `:em_pca`
  (Stock–Watson 2002 EM PCA with Bai–Ng auto-rank), `:gdfm`, `:fhlz`.
- Family C (cross-sectional & survey multivariate):
  `:mean`, `:median`, `:group_mean`, `:group_median`, `:hot_deck`, `:knn`,
  `:em_mvn` (Dempster–Laird–Rubin 1977 Gaussian EM), `:pmm` (Type-1 Bayesian
  ridge predictive mean matching), `:mice` (chained equations / FCS).
- Family D (longitudinal panel factor & matrix completion):
  `:panel_em_pca` (two-way FE + interactive factor EM-PCA) and `:mc_nnm`
  (Athey et al. 2021 matrix completion via nuclear-norm minimization).
"""

const _IMPUTE_FAMILY_A = (
    :locf, :nocb, :linear, :pchip, :cubic_spline, :akima,
    :moving_median, :moving_mean,
    :kalman_level, :kalman_trend, :kalman_bsm, :kalman_arima,
)

const _IMPUTE_FAMILY_B = (:dfm, :em_pca, :gdfm, :fhlz)

const _IMPUTE_FAMILY_C = (
    :mean, :median, :group_mean, :group_median, :hot_deck,
    :knn, :em_mvn, :pmm, :mice,
)

const _IMPUTE_FAMILY_D = (:panel_em_pca, :mc_nnm)

const _IMPUTE_ALL_METHODS = (
    _IMPUTE_FAMILY_A..., _IMPUTE_FAMILY_B...,
    _IMPUTE_FAMILY_C..., _IMPUTE_FAMILY_D...,
)

# =============================================================================
# ImputationResult display & report
# =============================================================================

function Base.show(io::IO, ir::ImputationResult{D,T}) where {D,T}
    n_obs, n_vars = size(ir.original_data)
    total_imp = sum(ir.n_imputed)
    total_rem = sum(ir.n_remaining_nan)
    if get(io, :compact, false)
        print(io, "ImputationResult($(nameof(D)), method=:", ir.method,
              ", imputed=", total_imp, ", remaining=", total_rem, ")")
        return
    end
    spec = Any[
        "Container"      "$(nameof(D)){$T}";
        "Method"         string(":", ir.method);
        "Dimensions"     "$n_obs × $n_vars";
        "Imputed cells"  total_imp;
        "Remaining NaN"  total_rem;
        "Converged"      _yesno(ir.converged);
        "Iterations"     ir.iterations;
    ]
    _pretty_table(io, spec;
        title = "Imputation Result",
        column_labels = ["", ""],
        alignment = [:l, :r])

    affected = findall(j -> ir.n_imputed[j] > 0 || ir.n_remaining_nan[j] > 0, 1:n_vars)
    if isempty(affected)
        _show_note(io, "No missing values encountered.")
        return
    end
    vn = varnames(ir.data)
    max_show = min(length(affected), 20)
    tbl = Matrix{Any}(undef, max_show, 4)
    for (row, j) in enumerate(@view affected[1:max_show])
        pct = n_obs > 0 ? 100.0 * ir.n_imputed[j] / n_obs : 0.0
        tbl[row, 1] = vn[j]
        tbl[row, 2] = ir.n_imputed[j]
        tbl[row, 3] = ir.n_remaining_nan[j]
        tbl[row, 4] = _fmt(pct; digits=4)
    end
    _pretty_table(io, tbl;
        column_labels = ["Variable", "Imputed", "Remaining NaN", "Imputed (%)"],
        alignment = [:l, :r, :r, :r])
    if length(affected) > max_show
        _show_note(io, "$(length(affected) - max_show) additional affected variables omitted.")
    end
end

function Base.show(io::IO, ::MIME"text/plain", ir::ImputationResult)
    show(io, ir)
end

"""
    report(ir::ImputationResult)
    report(io::IO, ir::ImputationResult)

Print a formatted summary table for an [`ImputationResult`](@ref) using
fixed-decimal numeric formatting.
"""
report(ir::ImputationResult) = show(stdout, ir)
report(io::IO, ir::ImputationResult) = show(io, ir)

# =============================================================================
# Container helpers & domain/edge utilities
# =============================================================================

_imp_seasonal_period(freq::Frequency) =
    freq == Monthly ? 12 :
    freq == Quarterly ? 4 :
    freq == SemiAnnual ? 2 :
    freq == Weekly ? 52 :
    freq == Daily ? 7 : 1

function _imp_rebuild(d::TimeSeriesData{T}, mat::Matrix{T}) where {T}
    TimeSeriesData{T}(
        mat, copy(d.varnames), d.frequency, copy(d.tcode), copy(d.time_index),
        d.T_obs, d.n_vars, d.desc, copy(d.vardesc), copy(d.source_refs),
        copy(d.dates),
    )
end

function _imp_rebuild(d::PanelData{T}, mat::Matrix{T}) where {T}
    PanelData{T}(
        mat, copy(d.varnames), d.frequency, copy(d.tcode), copy(d.group_id),
        copy(d.time_id), d.cohort_id === nothing ? nothing : copy(d.cohort_id),
        copy(d.group_names), d.n_groups, d.n_vars, d.T_obs, d.balanced,
        d.desc, copy(d.vardesc), copy(d.source_refs),
        d.time_labels === nothing ? nothing : copy(d.time_labels),
    )
end

function _imp_rebuild(d::CrossSectionData{T}, mat::Matrix{T}) where {T}
    CrossSectionData{T}(
        mat, copy(d.varnames), copy(d.obs_id), d.N_obs, d.n_vars,
        d.desc, copy(d.vardesc), copy(d.source_refs), copy(d.obs_labels),
        d.weights === nothing ? nothing : copy(d.weights),
    )
end

function _imp_tcode_vec(d::TimeSeriesData)
    return d.tcode
end
function _imp_tcode_vec(d::PanelData)
    return d.tcode
end
_imp_tcode_vec(d::CrossSectionData) = nothing

function _imp_column_times(times::AbstractVector{<:Real})
    n = length(times)
    t = Vector{Float64}(undef, n)
    ok = true
    @inbounds for i in 1:n
        v = Float64(times[i])
        t[i] = v
        if !isfinite(v) || (i > 1 && v <= t[i - 1])
            ok = false
        end
    end
    return ok ? t : collect(1.0:Float64(n))
end

function _imp_apply_edge_and_gap_mask!(col_out::AbstractVector{Float64},
                                       obs_mask::AbstractVector{Bool},
                                       fill_edges::Bool,
                                       max_gap::Union{Nothing,Int})
    n = length(col_out)
    n == 0 && return
    first_obs = findfirst(obs_mask)
    last_obs = findlast(obs_mask)
    if first_obs === nothing
        fill!(col_out, NaN)
        return
    end
    if !fill_edges
        @inbounds for i in 1:(first_obs - 1)
            col_out[i] = NaN
        end
        @inbounds for i in (last_obs + 1):n
            col_out[i] = NaN
        end
    end
    if max_gap !== nothing
        i = first_obs + 1
        while i <= last_obs
            if !obs_mask[i]
                j = i
                while j <= last_obs && !obs_mask[j]
                    j += 1
                end
                run_len = j - i
                if run_len > max_gap
                    @inbounds for idx in i:(j - 1)
                        col_out[idx] = NaN
                    end
                end
                i = j + 1
            else
                i += 1
            end
        end
    end
end

function _imp_apply_domain!(mat::Matrix{T},
                            orig::Matrix{T},
                            imputed_mask::BitMatrix,
                            target_cols::Vector{Int},
                            tcodes::Union{Nothing,Vector{Int}}) where {T<:AbstractFloat}
    n_obs = size(mat, 1)
    for j in target_cols
        obs_vals = Float64[]
        sizehint!(obs_vals, n_obs)
        @inbounds for i in 1:n_obs
            v = orig[i, j]
            isfinite(v) && push!(obs_vals, Float64(v))
        end
        isempty(obs_vals) && continue
        is_log_tcode = tcodes !== nothing && tcodes[j] in (4, 5, 6)
        is_binary = all(v -> v == 0.0 || v == 1.0, obs_vals)
        # Only infer discrete integer rounding on non-log columns with genuinely repeated discrete support
        is_int = !is_binary && !is_log_tcode && length(obs_vals) >= 10 &&
                 all(isinteger, obs_vals) && length(unique(obs_vals)) <= div(length(obs_vals), 2)
        is_nonneg = all(>=(0.0), obs_vals)
        min_obs = minimum(obs_vals)
        strict_pos = is_log_tcode && min_obs > 0.0
        pos_floor = strict_pos ? max(Float64(sqrt(eps(T))), min_obs * 0.01) : Float64(sqrt(eps(T)))

        @inbounds for i in 1:n_obs
            imputed_mask[i, j] || continue
            v = Float64(mat[i, j])
            isfinite(v) || continue
            if is_binary
                v = v >= 0.5 ? 1.0 : 0.0
            elseif is_int
                v = round(v)
                is_nonneg && (v = max(v, 0.0))
            end
            if !is_binary && strict_pos && v <= 0.0
                v = pos_floor
            end
            mat[i, j] = T(v)
        end
    end
end

function _imp_column_kind(obs_vals::Vector{Float64})::Symbol
    isempty(obs_vals) && return :empty
    length(unique(obs_vals)) == 1 && return :constant
    if all(v -> v == 0.0 || v == 1.0, obs_vals)
        return :binary
    end
    if all(v -> isinteger(v) && v >= 0.0, obs_vals) && maximum(obs_vals) <= 500.0 && length(unique(obs_vals)) >= 3
        return :count
    end
    return :continuous
end

function _imp_resolve_method(d::TimeSeriesData, method::Symbol)
    if method === :auto
        if d.n_vars == 1
            s = _imp_seasonal_period(d.frequency)
            return (s >= 2 && d.T_obs >= 2 * s) ? :kalman_bsm : :kalman_trend
        end
        n_valid = count(j -> any(isfinite, @view d.data[:, j]), 1:d.n_vars)
        n_nonconst = count(j -> begin
            obs = filter(isfinite, @view d.data[:, j])
            length(obs) >= 2 && any(!=(obs[1]), obs)
        end, 1:d.n_vars)
        if n_nonconst >= 2 && d.T_obs >= 6
            return :dfm
        elseif n_valid == 1
            return :kalman_trend
        else
            return :em_pca
        end
    end
    method in _IMPUTE_ALL_METHODS || throw(ArgumentError(
        "Unknown imputation method :$method. Supported methods: $(join(string.(_IMPUTE_ALL_METHODS), ", "))"))
    if method in _IMPUTE_FAMILY_D
        throw(ArgumentError(
            "Imputation method :$method is only defined for PanelData; for TimeSeriesData use :dfm, :em_pca, :gdfm, :fhlz, or a univariate method"))
    elseif method in (:group_mean, :group_median)
        throw(ArgumentError(
            "Imputation method :$method requires PanelData or CrossSectionData with group labels"))
    end
    return method
end

function _imp_resolve_method(d::PanelData, method::Symbol)
    if method === :auto
        return :mc_nnm
    end
    method in _IMPUTE_ALL_METHODS || throw(ArgumentError(
        "Unknown imputation method :$method. Supported methods: $(join(string.(_IMPUTE_ALL_METHODS), ", "))"))
    if method in _IMPUTE_FAMILY_B
        throw(ArgumentError(
            "Imputation method :$method is designed for TimeSeriesData; for PanelData use :panel_em_pca, :mc_nnm, or a within-entity Family A / Family C method"))
    end
    return method
end

function _imp_resolve_method(::CrossSectionData, method::Symbol)
    if method === :auto
        return :pmm
    end
    method in _IMPUTE_ALL_METHODS || throw(ArgumentError(
        "Unknown imputation method :$method. Supported methods: $(join(string.(_IMPUTE_ALL_METHODS), ", "))"))
    if method in _IMPUTE_FAMILY_A || method in _IMPUTE_FAMILY_B || method in _IMPUTE_FAMILY_D
        throw(ArgumentError(
            "Imputation method :$method relies on temporal or panel ordering and cannot be applied to CrossSectionData; use one of $(join(string.(_IMPUTE_FAMILY_C), ", "))"))
    end
    return method
end

function _imp_std_matrix(X::AbstractMatrix{Float64})
    n, p = size(X)
    μ = zeros(Float64, p)
    σ = ones(Float64, p)
    is_const = trues(p)
    for j in 1:p
        vals = Float64[]
        @inbounds for i in 1:n
            v = X[i, j]
            isfinite(v) && push!(vals, v)
        end
        if isempty(vals)
            continue
        end
        m = mean(vals)
        μ[j] = m
        if length(vals) >= 2
            s = std(vals)
            if isfinite(s) && s > 1e-12
                σ[j] = s
                is_const[j] = false
            end
        end
    end
    Z = similar(X)
    @inbounds for j in 1:p, i in 1:n
        v = X[i, j]
        Z[i, j] = isfinite(v) ? (v - μ[j]) / σ[j] : NaN
    end
    return Z, μ, σ, is_const
end

function _imp_psd_factor(A::Matrix{Float64}; rel_jitter::Float64=1e-10)::Matrix{Float64}
    Asym = Symmetric((A + A') .* 0.5)
    L = try
        Matrix(safe_cholesky(Asym; rel_jitter=rel_jitter, silent=true))
    catch
        E = eigen(Asym)
        evals = max.(E.values, 0.0)
        E.vectors * Diagonal(sqrt.(evals))
    end
    return L
end

function _imp_safe_inv_psd(A::Matrix{Float64}; rel_ridge::Float64=1e-8)::Matrix{Float64}
    n = size(A, 1)
    n == 0 && return zeros(Float64, 0, 0)
    Asym = Symmetric((A + A') .* 0.5)
    scale = max(tr(Matrix(Asym)) / n, 1.0)
    Areg = Matrix(Asym) + (rel_ridge * scale) * I
    return try
        inv(cholesky(Symmetric(Areg)))
    catch
        robust_inv(Areg; silent=true)
    end
end

# =============================================================================
# Family A: Univariate & Seasonal Time-Series Imputers
# =============================================================================

function _imp_eval_hermite(xk::Float64, xk1::Float64,
                          yk::Float64, yk1::Float64,
                          dk::Float64, dk1::Float64,
                          x::Float64)::Float64
    h = xk1 - xk
    u = (x - xk) / h
    u2 = u * u
    u3 = u2 * u
    return (2.0 * u3 - 3.0 * u2 + 1.0) * yk +
           (u3 - 2.0 * u2 + u) * h * dk +
           (-2.0 * u3 + 3.0 * u2) * yk1 +
           (u3 - u2) * h * dk1
end

function _imp_pchip_slopes(xs::Vector{Float64}, ys::Vector{Float64})::Vector{Float64}
    m = length(xs)
    d = zeros(Float64, m)
    m < 2 && return d
    if m == 2
        sl = (ys[2] - ys[1]) / (xs[2] - xs[1])
        d[1] = sl
        d[2] = sl
        return d
    end
    h = diff(xs)
    δ = [(ys[i + 1] - ys[i]) / h[i] for i in 1:(m - 1)]

    # Interior slopes: Fritsch–Butland weighted harmonic mean
    @inbounds for k in 2:(m - 1)
        δ0 = δ[k - 1]
        δ1 = δ[k]
        if δ0 == 0.0 || δ1 == 0.0 || sign(δ0) != sign(δ1)
            d[k] = 0.0
        else
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / δ0 + w2 / δ1)
        end
    end

    # One-sided shape-preserving endpoint slopes (Fritsch–Carlson 1980)
    d1 = ((2.0 * h[1] + h[2]) * δ[1] - h[1] * δ[2]) / (h[1] + h[2])
    if sign(d1) != sign(δ[1])
        d1 = 0.0
    elseif sign(δ[1]) != sign(δ[2]) && abs(d1) > 3.0 * abs(δ[1])
        d1 = 3.0 * δ[1]
    end
    d[1] = d1

    dm = ((2.0 * h[m - 1] + h[m - 2]) * δ[m - 1] - h[m - 1] * δ[m - 2]) / (h[m - 1] + h[m - 2])
    if sign(dm) != sign(δ[m - 1])
        dm = 0.0
    elseif sign(δ[m - 1]) != sign(δ[m - 2]) && abs(dm) > 3.0 * abs(δ[m - 1])
        dm = 3.0 * δ[m - 1]
    end
    d[m] = dm
    return d
end

function _imp_akima_slopes(xs::Vector{Float64}, ys::Vector{Float64})::Vector{Float64}
    m = length(xs)
    m <= 2 && return _imp_pchip_slopes(xs, ys)
    m == 3 && return _imp_pchip_slopes(xs, ys)
    h = diff(xs)
    # Padded secant slopes δ_pad[k] corresponds to original δ[k - 2]
    δ_pad = Vector{Float64}(undef, m + 3)
    @inbounds for i in 1:(m - 1)
        δ_pad[i + 2] = (ys[i + 1] - ys[i]) / h[i]
    end
    δ_pad[2] = 2.0 * δ_pad[3] - δ_pad[4]
    δ_pad[1] = 2.0 * δ_pad[2] - δ_pad[3]
    δ_pad[m + 2] = 2.0 * δ_pad[m + 1] - δ_pad[m]
    δ_pad[m + 3] = 2.0 * δ_pad[m + 2] - δ_pad[m + 1]

    d = Vector{Float64}(undef, m)
    @inbounds for k in 1:m
        # For knot k, adjacent secants are δ_pad[k], δ_pad[k+1], δ_pad[k+2], δ_pad[k+3]
        w1 = abs(δ_pad[k + 3] - δ_pad[k + 2])
        w2 = abs(δ_pad[k + 1] - δ_pad[k])
        ws = w1 + w2
        if ws > 0.0
            d[k] = (w1 * δ_pad[k + 1] + w2 * δ_pad[k + 2]) / ws
        else
            d[k] = 0.5 * (δ_pad[k + 1] + δ_pad[k + 2])
        end
    end
    return d
end

function _imp_natural_spline_M(xs::Vector{Float64}, ys::Vector{Float64})::Vector{Float64}
    m = length(xs)
    M = zeros(Float64, m)
    m <= 2 && return M
    h = diff(xs)
    n_int = m - 2
    dl = Vector{Float64}(undef, max(n_int - 1, 0))
    dg = Vector{Float64}(undef, n_int)
    du = Vector{Float64}(undef, max(n_int - 1, 0))
    rhs = Vector{Float64}(undef, n_int)
    @inbounds for i in 1:n_int
        k = i + 1
        dg[i] = 2.0 * (h[k - 1] + h[k])
        rhs[i] = 6.0 * ((ys[k + 1] - ys[k]) / h[k] - (ys[k] - ys[k - 1]) / h[k - 1])
        if i < n_int
            du[i] = h[k]
            dl[i] = h[k]
        end
    end
    M_int = Tridiagonal(dl, dg, du) \ rhs
    @inbounds for i in 1:n_int
        M[i + 1] = M_int[i]
    end
    return M
end

function _imp_eval_spline(xs::Vector{Float64}, ys::Vector{Float64}, M::Vector{Float64},
                          k::Int, x::Float64)::Float64
    hk = xs[k + 1] - xs[k]
    a = xs[k + 1] - x
    b = x - xs[k]
    return (M[k] * a^3 + M[k + 1] * b^3) / (6.0 * hk) +
           (ys[k] - M[k] * hk^2 / 6.0) * (a / hk) +
           (ys[k + 1] - M[k + 1] * hk^2 / 6.0) * (b / hk)
end

function _imp_moving_window!(out::Vector{Float64}, obs_mask::Vector{Bool},
                              use_median::Bool, width::Int)
    n = length(out)
    hw = max(1, fld(width, 2))
    @inbounds for i in 1:n
        obs_mask[i] && continue
        lo = max(1, i - hw)
        hi = min(n, i + hw)
        vals = Float64[]
        for j in lo:hi
            obs_mask[j] && push!(vals, out[j])
        end
        if isempty(vals)
            # Widen symmetrically to nearest finite observation(s)
            left = findprev(obs_mask, i)
            right = findnext(obs_mask, i)
            left !== nothing && push!(vals, out[left])
            right !== nothing && push!(vals, out[right])
        end
        isempty(vals) && continue
        out[i] = use_median ? median(vals) : mean(vals)
    end
end

function _imp_linear_bridge_sub(y::Vector{Float64}, obs_idx::Vector{Int})::Vector{Float64}
    first_i, last_i = obs_idx[1], obs_idx[end]
    sub = copy(@view y[first_i:last_i])
    sub_obs = findall(isfinite, sub)
    if length(sub_obs) < length(sub)
        for p in 1:(length(sub_obs) - 1)
            a, b = sub_obs[p], sub_obs[p + 1]
            if b > a + 1
                ya, yb = sub[a], sub[b]
                span = Float64(b - a)
                for idx in (a + 1):(b - 1)
                    sub[idx] = ya + ((idx - a) / span) * (yb - ya)
                end
            end
        end
    end
    return sub
end

function _imp_stationary_P0(Tt::Matrix{Float64}, RQR::Matrix{Float64})::Matrix{Float64}
    r = size(Tt, 1)
    kron_mat = Matrix{Float64}(I, r * r, r * r) - kron(Tt, Tt)
    P0 = try
        reshape(kron_mat \ vec(RQR), r, r)
    catch
        Matrix{Float64}(I, r, r) .* max(maximum(abs, RQR), 1.0)
    end
    P0 = 0.5 .* (P0 + P0')
    evals = try eigvals(Symmetric(P0)) catch; [-1.0] end
    if any(e -> !isfinite(e) || e < -1e-8, evals)
        return Matrix{Float64}(I, r, r) .* (1e4 * max(maximum(abs, RQR), 1.0))
    end
    return P0 + 1e-10 * I
end

function _imp_kalman_arima(y::Vector{Float64}, obs_idx::Vector{Int}, kwargs)::Tuple{Vector{Float64},Bool,Int}
    n = length(y)
    m = length(obs_idx)
    out = copy(y)
    if m <= 2
        return _imp_univariate_curve(y, collect(1.0:Float64(n)), :linear), true, 1
    end
    first_val = y[obs_idx[1]]
    if all(==(first_val), @view y[obs_idx])
        fill!(out, first_val)
        return out, true, 1
    end

    # Determine (p, d, q) order
    order_kw = get(kwargs, :order, nothing)
    p_kw = get(kwargs, :p, nothing)
    d_kw = get(kwargs, :d, nothing)
    q_kw = get(kwargs, :q, nothing)
    y_bridge = _imp_linear_bridge_sub(y, obs_idx)

    model = try
        if order_kw !== nothing
            po, do_, qo = Int(order_kw[1]), Int(order_kw[2]), Int(order_kw[3])
            estimate_arima(y_bridge, po, do_, qo; method=:css_mle, include_intercept=(do_ == 0))
        elseif p_kw !== nothing || d_kw !== nothing || q_kw !== nothing
            po = something(p_kw, 1)
            do_ = something(d_kw, 0)
            qo = something(q_kw, 0)
            estimate_arima(y_bridge, Int(po), Int(do_), Int(qo); method=:css_mle, include_intercept=(Int(do_) == 0))
        else
            auto_arima(y_bridge; max_p=2, max_q=2, max_d=1, criterion=:bic, method=:css_mle, stepwise=true)
        end
    catch
        try
            estimate_arima(y_bridge, 1, 0, 0; method=:css_mle, include_intercept=true)
        catch
            return _imp_univariate_curve(y, collect(1.0:Float64(n)), :linear), false, 0
        end
    end

    p_ord = Int(ar_order(model))
    d_ord = Int(diff_order(model))
    q_ord = Int(ma_order(model))
    c_val = hasproperty(model, :c) ? Float64(model.c) : 0.0
    phi = hasproperty(model, :phi) ? Float64.(model.phi) : Float64[]
    theta = hasproperty(model, :theta) ? Float64.(model.theta) : Float64[]
    sigma2 = max(Float64(model.sigma2), 1e-10 * max(var(@view y[obs_idx]), 1.0))

    Zw, Tw, Rw, Qw, _, r_w = _arma_state_space(0.0, phi, theta, sigma2, p_ord, q_ord)
    Zw_m = Matrix{Float64}(Zw)
    Tw_m = Matrix{Float64}(Tw)
    Rw_m = Matrix{Float64}(Rw)
    Qw_m = Matrix{Float64}(Qw)
    RQR_w = Rw_m * Qw_m * Rw_m'
    Pw0 = _imp_stationary_P0(Tw_m, RQR_w)

    ykern = reshape(copy(y), 1, n)
    local Z_aug::Matrix{Float64}, T_aug::Matrix{Float64}, RQR_aug::Matrix{Float64}
    local H_aug::Matrix{Float64}, b_aug::Vector{Float64}, a0::Vector{Float64}, P0::Matrix{Float64}
    mu_shift = 0.0

    if d_ord == 0
        denom = 1.0 - sum(phi)
        mu_shift = abs(denom) > 1e-6 ? c_val / denom : mean(@view y[obs_idx])
        ykern .-= mu_shift
        Z_aug = Zw_m
        T_aug = Tw_m
        RQR_aug = RQR_w
        H_aug = zeros(Float64, 1, 1)
        b_aug = zeros(Float64, r_w)
        a0 = zeros(Float64, r_w)
        P0 = Pw0
    else
        # Augmented ARIMA(p, d, q) state-space (Durbin & Koopman 2012, §3.4):
        # x_t = [y_t, Δy_t, ..., Δ^{d-1} y_t, α_t']'
        m_aug = d_ord + r_w
        Z_aug = zeros(Float64, 1, m_aug)
        Z_aug[1, 1] = 1.0
        T_aug = zeros(Float64, m_aug, m_aug)
        R_aug = zeros(Float64, m_aug, 1)
        b_aug = zeros(Float64, m_aug)
        ZwTw = Zw_m * Tw_m
        ZwRw = Zw_m * Rw_m
        for row in 1:d_ord
            for col in row:d_ord
                T_aug[row, col] = 1.0
            end
            T_aug[row, (d_ord + 1):m_aug] .= @view ZwTw[1, :]
            R_aug[row, 1] = ZwRw[1, 1]
            b_aug[row] = c_val
        end
        T_aug[(d_ord + 1):m_aug, (d_ord + 1):m_aug] .= Tw_m
        R_aug[(d_ord + 1):m_aug, 1] .= @view Rw_m[:, 1]
        RQR_aug = R_aug * Qw_m * R_aug'
        H_aug = zeros(Float64, 1, 1)

        a0 = zeros(Float64, m_aug)
        a0[1] = y[obs_idx[1]]
        scale_v = max(var(@view y[obs_idx]), 1.0)
        P0 = zeros(Float64, m_aug, m_aug)
        for j in 1:d_ord
            P0[j, j] = 1e6 * scale_v
        end
        P0[(d_ord + 1):m_aug, (d_ord + 1):m_aug] .= Pw0
    end

    store = KalmanFilterStore{Float64}(size(T_aug, 1), n; innovations=false)
    _kalman_filter!(store, ykern, Z_aug, T_aug, RQR_aug, H_aug;
                    b=b_aug, a0=a0, P0=P0, scalar=true, predict_first=true)
    a_sm, _, _ = _rts_smoother(store, T_aug)
    y_hat = vec(Z_aug * a_sm) .+ mu_shift
    @inbounds for i in 1:n
        isfinite(y[i]) || (out[i] = y_hat[i])
    end
    m_conv = hasproperty(model, :converged) ? Bool(model.converged) : true
    m_iter = hasproperty(model, :iterations) ? Int(model.iterations) : 1
    return out, m_conv, m_iter
end

function _imp_univariate_curve(y::Vector{Float64}, times::Vector{Float64},
                               method::Symbol;
                               fill_edges::Bool=true,
                               width::Int=5)::Vector{Float64}
    n = length(y)
    out = copy(y)
    obs_mask = BitVector(isfinite(y[i]) for i in 1:n)
    obs_idx = findall(obs_mask)
    m = length(obs_idx)
    m == 0 && return out

    if method === :locf
        last_v = NaN
        @inbounds for i in 1:n
            if obs_mask[i]
                last_v = y[i]
            elseif isfinite(last_v)
                out[i] = last_v
            end
        end
        return out
    elseif method === :nocb
        next_v = NaN
        @inbounds for i in n:-1:1
            if obs_mask[i]
                next_v = y[i]
            elseif isfinite(next_v)
                out[i] = next_v
            end
        end
        return out
    elseif method === :moving_mean
        _imp_moving_window!(out, Vector{Bool}(obs_mask), false, width)
        return out
    elseif method === :moving_median
        _imp_moving_window!(out, Vector{Bool}(obs_mask), true, width)
        return out
    end

    if m == 1
        if fill_edges
            fill!(out, y[obs_idx[1]])
        end
        return out
    end

    xs = times[obs_idx]
    ys = y[obs_idx]
    slopes = method === :pchip ? _imp_pchip_slopes(xs, ys) :
             method === :akima ? _imp_akima_slopes(xs, ys) : Float64[]
    M_sp = method === :cubic_spline ? _imp_natural_spline_M(xs, ys) : Float64[]

    first_i, last_i = obs_idx[1], obs_idx[end]
    if fill_edges
        @inbounds for i in 1:(first_i - 1)
            out[i] = ys[1]
        end
        @inbounds for i in (last_i + 1):n
            out[i] = ys[end]
        end
    end

    # Interior interpolation between consecutive observed knots
    @inbounds for k in 1:(m - 1)
        a, b = obs_idx[k], obs_idx[k + 1]
        b <= a + 1 && continue
        xk, xk1 = xs[k], xs[k + 1]
        yk, yk1 = ys[k], ys[k + 1]
        span = xk1 - xk
        for idx in (a + 1):(b - 1)
            x = times[idx]
            if method === :linear || m == 2
                out[idx] = yk + ((x - xk) / span) * (yk1 - yk)
            elseif method === :pchip || method === :akima
                out[idx] = _imp_eval_hermite(xk, xk1, yk, yk1, slopes[k], slopes[k + 1], x)
            elseif method === :cubic_spline
                out[idx] = _imp_eval_spline(xs, ys, M_sp, k, x)
            end
        end
    end
    return out
end

function _imp_family_a_vector(y::Vector{Float64}, times::Vector{Float64},
                              method::Symbol, freq::Frequency,
                              fill_edges::Bool, max_gap::Union{Nothing,Int},
                              k_width::Int, kwargs)::Tuple{Vector{Float64},Bool,Int}
    obs_mask = Vector{Bool}(isfinite.(y))
    obs_idx = findall(obs_mask)
    if isempty(obs_idx)
        return copy(y), true, 0
    end
    if !any(!, obs_mask)
        return copy(y), true, 0
    end

    conv = true
    iters = 1
    local out::Vector{Float64}
    width = Int(get(kwargs, :window, k_width))

    if method in (:locf, :nocb, :linear, :pchip, :cubic_spline, :akima, :moving_mean, :moving_median)
        out = _imp_univariate_curve(y, times, method; fill_edges=fill_edges, width=width)
    elseif method === :kalman_level
        if length(obs_idx) < 2
            out = fill(y[obs_idx[1]], length(y))
        elseif all(==(y[obs_idx[1]]), @view y[obs_idx])
            out = fill(y[obs_idx[1]], length(y))
        else
            ssm = estimate_local_level(y)
            y_hat = vec(ssm.smoothed_state * ssm.Z[1, :]) .+ ssm.d[1]
            out = [obs_mask[i] ? y[i] : y_hat[i] for i in eachindex(y)]
            conv = ssm.converged
            iters = 1
        end
    elseif method === :kalman_trend
        if length(obs_idx) < 3
            out = _imp_univariate_curve(y, times, :linear; fill_edges=fill_edges)
        elseif all(==(y[obs_idx[1]]), @view y[obs_idx])
            out = fill(y[obs_idx[1]], length(y))
        else
            ssm = estimate_local_linear_trend(y)
            y_hat = vec(ssm.smoothed_state * ssm.Z[1, :]) .+ ssm.d[1]
            out = [obs_mask[i] ? y[i] : y_hat[i] for i in eachindex(y)]
            conv = ssm.converged
            iters = 1
        end
    elseif method === :kalman_bsm
        s_kw = get(kwargs, :s, nothing)
        s = s_kw === nothing ? _imp_seasonal_period(freq) : Int(s_kw)
        seasonal_type = get(kwargs, :seasonal, :dummy)
        if s <= 1 || length(obs_idx) < max(2 * s, 6)
            out, conv, iters = _imp_family_a_vector(
                y, times, :kalman_trend, freq, fill_edges, max_gap, k_width, kwargs)
            return out, conv, iters
        elseif all(==(y[obs_idx[1]]), @view y[obs_idx])
            out = fill(y[obs_idx[1]], length(y))
        else
            ssm = estimate_basic_structural(y; s=s, seasonal=seasonal_type)
            y_hat = vec(ssm.smoothed_state * ssm.Z[1, :]) .+ ssm.d[1]
            out = [obs_mask[i] ? y[i] : y_hat[i] for i in eachindex(y)]
            conv = ssm.converged
            iters = 1
        end
    elseif method === :kalman_arima
        out, conv, iters = _imp_kalman_arima(y, obs_idx, kwargs)
    else
        throw(ArgumentError("Unsupported Family A imputation method :$method"))
    end

    _imp_apply_edge_and_gap_mask!(out, obs_mask, fill_edges, max_gap)
    # Bit-exact preservation of observed cells
    @inbounds for i in eachindex(y)
        obs_mask[i] && (out[i] = y[i])
    end
    return out, conv, iters
end

# =============================================================================
# Family B: Multivariate Macro Time-Series Imputers
# =============================================================================

function _imp_dfm_tcode_forward(X::Matrix{Float64}, tcodes::Vector{Int}, time_index::Vector{Int})
    T_obs, N = size(X)
    eff = copy(tcodes)
    Y_tr = fill(NaN, T_obs, N)
    step_ok = trues(T_obs)
    if T_obs >= 2
        dt = diff(time_index)
        pos_dt = filter(>(0), dt)
        med_dt = isempty(pos_dt) ? 1 : Int(round(median(pos_dt)))
        for t in 2:T_obs
            step_ok[t] = (dt[t - 1] == med_dt)
        end
    end

    for j in 1:N
        col = @view X[:, j]
        obs = filter(isfinite, col)
        isempty(obs) && continue
        tc = eff[j]
        if tc in (4, 5, 6) && any(<=(0.0), obs)
            tc = tc == 4 ? 1 : (tc == 5 ? 2 : 3)
            eff[j] = tc
        elseif tc == 7
            # Safe first-difference fallback avoids zero-crossing blowup during level inversion
            tc = 2
            eff[j] = 2
        end

        if tc == 1
            Y_tr[:, j] .= col
        elseif tc == 4
            @inbounds for t in 1:T_obs
                isfinite(col[t]) && (Y_tr[t, j] = log(col[t]))
            end
        elseif tc == 2
            @inbounds for t in 2:T_obs
                if step_ok[t] && isfinite(col[t]) && isfinite(col[t - 1])
                    Y_tr[t, j] = col[t] - col[t - 1]
                end
            end
        elseif tc == 5
            @inbounds for t in 2:T_obs
                if step_ok[t] && isfinite(col[t]) && isfinite(col[t - 1])
                    Y_tr[t, j] = log(col[t]) - log(col[t - 1])
                end
            end
        elseif tc == 3
            @inbounds for t in 3:T_obs
                if step_ok[t] && step_ok[t - 1] &&
                   isfinite(col[t]) && isfinite(col[t - 1]) && isfinite(col[t - 2])
                    Y_tr[t, j] = col[t] - 2.0 * col[t - 1] + col[t - 2]
                end
            end
        elseif tc == 6
            @inbounds for t in 3:T_obs
                if step_ok[t] && step_ok[t - 1] &&
                   isfinite(col[t]) && isfinite(col[t - 1]) && isfinite(col[t - 2])
                    Y_tr[t, j] = log(col[t]) - 2.0 * log(col[t - 1]) + log(col[t - 2])
                end
            end
        end
    end
    return Y_tr, eff
end

function _imp_reconstruct_d1_bridge!(z::Vector{Float64}, dz_sm::Vector{Float64}, obs_mask::Vector{Bool})
    n = length(z)
    first_obs = findfirst(obs_mask)
    last_obs = findlast(obs_mask)
    first_obs === nothing && return

    # Leading edge: backward integrate from first observed anchor
    @inbounds for t in (first_obs - 1):-1:1
        dt = isfinite(dz_sm[t + 1]) ? dz_sm[t + 1] : 0.0
        z[t] = z[t + 1] - dt
    end
    # Trailing edge: forward integrate from last observed anchor
    @inbounds for t in (last_obs + 1):n
        dt = isfinite(dz_sm[t]) ? dz_sm[t] : 0.0
        z[t] = z[t - 1] + dt
    end
    # Interior gaps: exact Brownian-bridge discrepancy distribution between anchors z[a-1] and z[b+1]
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
end

function _imp_reconstruct_d2_ls!(z::Vector{Float64}, d2_sm::Vector{Float64}, obs_mask::Vector{Bool})
    n = length(z)
    miss_idx = findall(!, obs_mask)
    isempty(miss_idx) && return
    n_obs = n - length(miss_idx)
    if n_obs < 2 || n < 3
        z_lin = _imp_univariate_curve(z, collect(1.0:Float64(n)), :linear)
        copyto!(z, z_lin)
        return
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
        return
    end
    A = sparse(rows_I, cols_J, vals_V, eq, n_m)
    ATA = Matrix(A' * A) + 1e-10 * I
    ATb = A' * rhs
    z_m = ATA \ ATb
    @inbounds for (k, idx) in enumerate(miss_idx)
        z[idx] = z_m[k]
    end
end

function _imp_dfm_tcode_invert(X_orig::Matrix{Float64}, Y_tr_sm::Matrix{Float64}, eff::Vector{Int})
    T_obs, N = size(X_orig)
    X_out = copy(X_orig)
    for j in 1:N
        col = @view X_orig[:, j]
        obs_mask = Vector{Bool}(isfinite.(col))
        any(obs_mask) || continue
        any(!, obs_mask) || continue
        tc = eff[j]
        if tc == 1
            @inbounds for t in 1:T_obs
                obs_mask[t] || (X_out[t, j] = Y_tr_sm[t, j])
            end
        elseif tc == 4
            @inbounds for t in 1:T_obs
                obs_mask[t] || (X_out[t, j] = exp(Y_tr_sm[t, j]))
            end
        elseif tc == 2
            z = copy(col)
            _imp_reconstruct_d1_bridge!(z, @view(Y_tr_sm[:, j]) |> collect, obs_mask)
            @inbounds for t in 1:T_obs
                obs_mask[t] || (X_out[t, j] = z[t])
            end
        elseif tc == 5
            z = [obs_mask[t] ? log(col[t]) : NaN for t in 1:T_obs]
            _imp_reconstruct_d1_bridge!(z, @view(Y_tr_sm[:, j]) |> collect, obs_mask)
            @inbounds for t in 1:T_obs
                obs_mask[t] || (X_out[t, j] = exp(z[t]))
            end
        elseif tc == 3
            z = copy(col)
            _imp_reconstruct_d2_ls!(z, @view(Y_tr_sm[:, j]) |> collect, obs_mask)
            @inbounds for t in 1:T_obs
                obs_mask[t] || (X_out[t, j] = z[t])
            end
        elseif tc == 6
            z = [obs_mask[t] ? log(col[t]) : NaN for t in 1:T_obs]
            _imp_reconstruct_d2_ls!(z, @view(Y_tr_sm[:, j]) |> collect, obs_mask)
            @inbounds for t in 1:T_obs
                obs_mask[t] || (X_out[t, j] = exp(z[t]))
            end
        end
    end
    return X_out
end

function _imp_em_pca_fit(Z_in::Matrix{Float64}, obs_act::BitMatrix, r_use::Int;
                         max_iter::Int=200, tol::Float64=1e-8)::Tuple{Matrix{Float64},Bool,Int}
    T_obs, n_act = size(Z_in)
    miss_act = .!obs_act
    Z_act = copy(Z_in)
    @inbounds for j in 1:n_act, i in 1:T_obs
        miss_act[i, j] && (Z_act[i, j] = 0.0)
    end
    any(miss_act) || return Z_act, true, 0

    converged = false
    iters = 0
    for it in 1:max_iter
        iters = it
        prev = Z_act[miss_act]
        # Re-center & re-scale on completed active block for Stock–Watson (2002) EM
        μ_it = vec(mean(Z_act; dims=1))
        σ_it = max.(vec(std(Z_act; dims=1)), 1e-12)
        Zc = (Z_act .- μ_it') ./ σ_it'
        F = svd(Zc)
        r_eff = min(r_use, length(F.S))
        L_hat = (@view(F.U[:, 1:r_eff]) * Diagonal(@view(F.S[1:r_eff])) * @view(F.Vt[1:r_eff, :])) .* σ_it' .+ μ_it'
        Z_act[miss_act] .= L_hat[miss_act]
        curr = Z_act[miss_act]
        denom = max(maximum(abs, curr), 1.0)
        if maximum(abs.(curr .- prev)) / denom < tol
            converged = true
            break
        end
    end
    return Z_act, converged, iters
end

function _imp_em_pca_core(X::Matrix{Float64}, r::Union{Nothing,Int};
                          max_iter::Int=200, tol::Float64=1e-8)::Tuple{Matrix{Float64},Bool,Int}
    T_obs, N = size(X)
    obs_mask = isfinite.(X)
    miss_mask = .!obs_mask
    if !any(miss_mask)
        return copy(X), true, 0
    end
    Z, μ, σ, is_const = _imp_std_matrix(X)
    active = findall(!, is_const)
    if isempty(active)
        out = copy(X)
        @inbounds for j in 1:N, i in 1:T_obs
            miss_mask[i, j] && (out[i, j] = μ[j])
        end
        return out, true, 1
    end
    Z_act = Z[:, active]
    obs_act = obs_mask[:, active]
    n_act = length(active)
    max_rank = max(1, min(T_obs, n_act) - 1)
    r_use = if r !== nothing
        clamp(r, 1, max_rank)
    elseif max_rank == 1
        1
    else
        # Masked-entry holdout CV avoids zero-init warm-start overfitting above true rank
        rng_cv = Random.Xoshiro(20261125)
        obs_coords = Tuple{Int,Int}[]
        for j in 1:n_act, i in 1:T_obs
            obs_act[i, j] && push!(obs_coords, (i, j))
        end
        n_obs_act = length(obs_coords)
        n_val = max(1, min(div(n_obs_act, 5), 200))
        perm = randperm(rng_cv, n_obs_act)
        train_mask = copy(obs_act)
        val_mask = falses(T_obs, n_act)
        for idx in 1:n_val
            ii, jj = obs_coords[perm[idx]]
            if count(@view train_mask[ii, :]) > 1 && count(@view train_mask[:, jj]) > 1
                train_mask[ii, jj] = false
                val_mask[ii, jj] = true
            end
        end
        if any(val_mask)
            z_vals = Z_act[obs_act]
            z_scale = max(length(z_vals) >= 2 ? std(z_vals) : 1.0, 1.0)
            r_cand_max = min(6, max_rank)
            best_r = 1
            best_rmse = Inf
            for rc in 1:r_cand_max
                Z_cv, _, _ = _imp_em_pca_fit(Z_act, train_mask, rc; max_iter=150, tol=1e-7)
                se = 0.0
                nv = 0
                @inbounds for j in 1:n_act, i in 1:T_obs
                    if val_mask[i, j]
                        e = Z_cv[i, j] - Z_act[i, j]
                        se += e * e
                        nv += 1
                    end
                end
                rmse = sqrt(se / nv)
                if rmse < best_rmse * 0.99
                    best_rmse = rmse
                    best_r = rc
                end
                rmse < 1e-8 * z_scale && break
            end
            best_r
        else
            min(2, max_rank)
        end
    end

    Z_act, converged, iters = _imp_em_pca_fit(Z_act, obs_act, r_use; max_iter=max_iter, tol=tol)

    out = copy(X)
    @inbounds for j in 1:N
        if is_const[j]
            any(isfinite, @view X[:, j]) || continue
            for i in 1:T_obs
                miss_mask[i, j] && (out[i, j] = μ[j])
            end
        end
    end
    @inbounds for (k, j) in enumerate(active), i in 1:T_obs
        if miss_mask[i, j]
            out[i, j] = Z_act[i, k] * σ[j] + μ[j]
        end
    end
    return out, converged, iters
end

function _imp_family_b(X::Matrix{Float64}, d::TimeSeriesData, method::Symbol,
                       r::Union{Nothing,Int}, tcode_transform::Bool,
                       rng::AbstractRNG, kwargs)::Tuple{Matrix{Float64},Bool,Int}
    T_obs, N = size(X)
    obs_mask = isfinite.(X)
    # Identify active (non-all-NaN, non-constant) columns
    const_cols = Int[]
    const_vals = Dict{Int,Float64}()
    active = Int[]
    for j in 1:N
        vals = Float64[]
        @inbounds for i in 1:T_obs
            obs_mask[i, j] && push!(vals, X[i, j])
        end
        isempty(vals) && continue
        if all(==(vals[1]), vals)
            push!(const_cols, j)
            const_vals[j] = vals[1]
        else
            push!(active, j)
        end
    end

    out = copy(X)
    for j in const_cols
        v = const_vals[j]
        @inbounds for i in 1:T_obs
            obs_mask[i, j] || (out[i, j] = v)
        end
    end
    isempty(active) && return out, true, 0

    if length(active) == 1
        j = active[1]
        if method === :dfm || method === :em_pca
            col_imp, conv, iters = _imp_family_a_vector(
                X[:, j], _imp_column_times(d.time_index), :kalman_trend,
                d.frequency, true, nothing, 5, kwargs)
            @inbounds for i in 1:T_obs
                obs_mask[i, j] || (out[i, j] = col_imp[i])
            end
            return out, conv, iters
        else
            throw(DataValidationError(
                "Imputation method :$method requires at least 2 non-constant observed series (got 1)"))
        end
    end

    X_act = X[:, active]
    conv = true
    iters = 1
    local X_act_imp::Matrix{Float64}

    if method === :dfm
        tc_act = d.tcode[active]
        use_tc = tcode_transform && any(!=(1), tc_act)
        if use_tc
            Y_work, eff_tc = _imp_dfm_tcode_forward(X_act, tc_act, d.time_index)
            # Re-check non-constant columns after differencing
            dfm_active = Int[]
            for j in 1:length(active)
                vals = filter(isfinite, @view Y_work[:, j])
                if length(vals) >= 2 && any(!=(vals[1]), vals)
                    push!(dfm_active, j)
                end
            end
            Y_sm = copy(Y_work)
            if length(dfm_active) >= 2 && T_obs >= 4
                n_da = length(dfm_active)
                r_use = r === nothing ? clamp(min(2, n_da - 1), 1, n_da - 1) :
                        clamp(r, 1, max(1, min(n_da - 1, T_obs - 2)))
                p_use = clamp(Int(get(kwargs, :p, 1)), 1, max(1, min(2, T_obs - 2)))
                max_it = Int(get(kwargs, :max_iter, 60))
                tol_dfm = Float64(get(kwargs, :tol, 1e-4))
                dfm_res = _estimate_nowcast_dfm_core(
                    Y_work[:, dfm_active], n_da, 0;
                    r=r_use, p=p_use, max_iter=max_it, tol=tol_dfm,
                    strict_init=false, warn_nonconvergence=false)
                Y_sm[:, dfm_active] .= dfm_res.X_sm
                conv = dfm_res.converged
                iters = dfm_res.iterations
            else
                # Constant difference fallback (e.g., noiseless linear trend)
                for j in 1:length(active)
                    vals = filter(isfinite, @view Y_work[:, j])
                    isempty(vals) && continue
                    fill_v = mean(vals)
                    @inbounds for i in 1:T_obs
                        isfinite(Y_sm[i, j]) || (Y_sm[i, j] = fill_v)
                    end
                end
            end
            X_act_imp = _imp_dfm_tcode_invert(X_act, Y_sm, eff_tc)
        else
            n_act = length(active)
            r_use = r === nothing ? clamp(min(2, n_act - 1), 1, n_act - 1) :
                    clamp(r, 1, max(1, min(n_act - 1, T_obs - 2)))
            p_use = clamp(Int(get(kwargs, :p, 1)), 1, max(1, min(2, T_obs - 2)))
            max_it = Int(get(kwargs, :max_iter, 60))
            tol_dfm = Float64(get(kwargs, :tol, 1e-4))
            dfm_res = _estimate_nowcast_dfm_core(
                X_act, n_act, 0; r=r_use, p=p_use, max_iter=max_it, tol=tol_dfm,
                strict_init=false, warn_nonconvergence=false)
            X_act_imp = dfm_res.X_sm
            conv = dfm_res.converged
            iters = dfm_res.iterations
        end
    elseif method === :em_pca
        max_it = Int(get(kwargs, :max_iter, 200))
        tol_em = Float64(get(kwargs, :tol, 1e-8))
        X_act_imp, conv, iters = _imp_em_pca_core(X_act, r; max_iter=max_it, tol=tol_em)
    elseif method === :gdfm
        n_act = length(active)
        q_use = r === nothing ? clamp(min(2, n_act - 1), 1, n_act - 1) :
                clamp(r, 1, n_act - 1)
        r_static = min(max(q_use, 2 * q_use), n_act)
        bw = Int(get(kwargs, :bandwidth, _select_lag_window(T_obs)))
        bw = max(1, min(bw, max(1, T_obs - 1)))
        n_lags_proj = clamp(Int(get(kwargs, :n_lags_proj, 2)), 0, max(0, T_obs - 2))
        em_max_iter = Int(get(kwargs, :max_iter, 40))
        em_tol = Float64(get(kwargs, :tol, 1e-4))
        X_act_imp = _gdfm_em_spectral_impute(
            X_act, q_use, r_static, true, bw, :bartlett, :lag_window,
            em_max_iter, em_tol, n_lags_proj)
        conv = true
        iters = em_max_iter
    elseif method === :fhlz
        n_act = length(active)
        q_use = r === nothing ? clamp(min(2, n_act - 1), 1, n_act - 1) :
                clamp(r, 1, n_act - 1)
        p_max_use = min(Int(get(kwargs, :p_max, 2)), max(1, T_obs - max(2, q_use) - 1))
        M_bw = max(1, Int(get(kwargs, :bandwidth, _select_lag_window(T_obs))))
        n_perm = max(1, Int(get(kwargs, :n_perm, 10)))
        seeds = rand(rng, UInt64, n_perm)
        em_max_iter = Int(get(kwargs, :max_iter, 25))
        em_tol = Float64(get(kwargs, :tol, 1e-4))
        X_act_imp = _fhlz_em_impute(
            X_act, q_use, M_bw, :bartlett, p_max_use, :bic,
            n_perm, 1, true, false, seeds, em_max_iter, em_tol)
        conv = true
        iters = em_max_iter
    else
        throw(ArgumentError("Unsupported Family B imputation method :$method"))
    end

    @inbounds for (k, j) in enumerate(active), i in 1:T_obs
        obs_mask[i, j] || (out[i, j] = X_act_imp[i, k])
    end
    return out, conv, iters
end

# =============================================================================
# Family C: Cross-Sectional & Survey Multivariate Imputers
# =============================================================================

function _imp_group_stat!(out::Matrix{Float64}, orig::Matrix{Float64},
                          target_cols::Vector{Int}, groups::AbstractVector,
                          use_median::Bool)
    n_obs = size(orig, 1)
    length(groups) == n_obs || throw(ArgumentError(
        "groups length ($(length(groups))) must match n_obs ($n_obs)"))
    g_map = Dict{Any,Vector{Int}}()
    for i in 1:n_obs
        push!(get!(g_map, groups[i], Int[]), i)
    end
    for j in target_cols
        all_obs = Float64[]
        @inbounds for i in 1:n_obs
            isfinite(orig[i, j]) && push!(all_obs, orig[i, j])
        end
        isempty(all_obs) && continue
        global_fill = use_median ? median(all_obs) : mean(all_obs)
        for (_, idxs) in g_map
            g_obs = Float64[]
            for i in idxs
                isfinite(orig[i, j]) && push!(g_obs, orig[i, j])
            end
            fill_v = isempty(g_obs) ? global_fill : (use_median ? median(g_obs) : mean(g_obs))
            for i in idxs
                isfinite(orig[i, j]) || (out[i, j] = fill_v)
            end
        end
    end
end

function _imp_hot_deck!(out::Matrix{Float64}, orig::Matrix{Float64},
                        target_cols::Vector{Int}, groups,
                        rng::AbstractRNG)
    n_obs = size(orig, 1)
    if groups !== nothing
        length(groups) == n_obs || throw(ArgumentError(
            "groups length ($(length(groups))) must match n_obs ($n_obs)"))
        g_map = Dict{Any,Vector{Int}}()
        for i in 1:n_obs
            push!(get!(g_map, groups[i], Int[]), i)
        end
        for j in target_cols
            all_obs = Float64[orig[i, j] for i in 1:n_obs if isfinite(orig[i, j])]
            isempty(all_obs) && continue
            for (_, idxs) in g_map
                g_obs = Float64[orig[i, j] for i in idxs if isfinite(orig[i, j])]
                pool = isempty(g_obs) ? all_obs : g_obs
                for i in idxs
                    if !isfinite(orig[i, j])
                        out[i, j] = pool[rand(rng, 1:length(pool))]
                    end
                end
            end
        end
    else
        for j in target_cols
            obs = Float64[orig[i, j] for i in 1:n_obs if isfinite(orig[i, j])]
            isempty(obs) && continue
            for i in 1:n_obs
                if !isfinite(orig[i, j])
                    out[i, j] = obs[rand(rng, 1:length(obs))]
                end
            end
        end
    end
end

function _imp_knn!(out::Matrix{Float64}, orig::Matrix{Float64},
                   target_cols::Vector{Int}, k::Int, preserve_domain::Bool)
    n_obs, p = size(orig)
    Z, _, _, is_const = _imp_std_matrix(orig)
    min_overlap = 1
    for j in target_cols
        obs_rows = findall(i -> isfinite(orig[i, j]), 1:n_obs)
        miss_rows = findall(i -> !isfinite(orig[i, j]), 1:n_obs)
        (isempty(obs_rows) || isempty(miss_rows)) && continue
        pred_cols = [c for c in 1:p if c != j && !is_const[c]]
        obs_vals = orig[obs_rows, j]
        is_bin = preserve_domain && all(v -> v == 0.0 || v == 1.0, obs_vals)
        fallback = mean(obs_vals)

        if isempty(pred_cols)
            for i in miss_rows
                out[i, j] = is_bin ? (fallback >= 0.5 ? 1.0 : 0.0) : fallback
            end
            continue
        end
        n_pred = length(pred_cols)
        for i in miss_rows
            dists = Float64[]
            vals = Float64[]
            for d_idx in obs_rows
                sq = 0.0
                n_ov = 0
                @inbounds for c in pred_cols
                    zi = Z[i, c]
                    zd = Z[d_idx, c]
                    if isfinite(zi) && isfinite(zd)
                        diff_z = zi - zd
                        sq += diff_z * diff_z
                        n_ov += 1
                    end
                end
                if n_ov >= min_overlap
                    push!(dists, sqrt(sq * (n_pred / n_ov)))
                    push!(vals, orig[d_idx, j])
                end
            end
            if isempty(dists)
                out[i, j] = is_bin ? (fallback >= 0.5 ? 1.0 : 0.0) : fallback
                continue
            end
            k_eff = min(k, length(dists))
            perm = partialsortperm(dists, 1:k_eff)
            d_top = dists[perm]
            v_top = vals[perm]
            exact_idx = findall(==(0.0), d_top)
            w = if !isempty(exact_idx)
                [m in exact_idx ? 1.0 : 0.0 for m in 1:k_eff]
            else
                [1.0 / (dm + 1e-8) for dm in d_top]
            end
            sw = sum(w)
            if is_bin
                p1 = sum(w[m] * v_top[m] for m in 1:k_eff) / sw
                out[i, j] = p1 >= 0.5 ? 1.0 : 0.0
            else
                out[i, j] = sum(w[m] * v_top[m] for m in 1:k_eff) / sw
            end
        end
    end
end

function _imp_em_mvn_core(X::Matrix{Float64}; max_iter::Int=500, tol::Float64=1e-8,
                          ridge::Float64=1e-6)::Tuple{Matrix{Float64},Bool,Int}
    n_obs, p = size(X)
    obs_mask = isfinite.(X)
    active = Int[]
    const_fills = Dict{Int,Float64}()
    for j in 1:p
        vals = Float64[X[i, j] for i in 1:n_obs if obs_mask[i, j]]
        isempty(vals) && continue
        if length(vals) >= 2 && any(!=(vals[1]), vals)
            push!(active, j)
        else
            const_fills[j] = vals[1]
        end
    end
    out = copy(X)
    for (j, v) in const_fills
        @inbounds for i in 1:n_obs
            obs_mask[i, j] || (out[i, j] = v)
        end
    end
    isempty(active) && return out, true, 0

    Xa = X[:, active]
    obs_a = obs_mask[:, active]
    pa = length(active)
    valid_rows = [i for i in 1:n_obs if any(@view obs_a[i, :])]
    isempty(valid_rows) && return out, true, 0
    if !any(!, @view obs_a[valid_rows, :])
        @inbounds for (k, j) in enumerate(active)
            μ_k = mean(@view Xa[valid_rows, k])
            for i in 1:n_obs
                obs_a[i, k] || (out[i, j] = μ_k)
            end
        end
        return out, true, 0
    end

    # Pattern grouping over valid rows
    patterns = Dict{Vector{Int},Vector{Int}}()
    for i in valid_rows
        key = findall(@view obs_a[i, :])
        push!(get!(patterns, key, Int[]), i)
    end

    # Initialize μ and Σ from observed entries
    μ = zeros(Float64, pa)
    diag_v = ones(Float64, pa)
    for j in 1:pa
        vals = Float64[Xa[i, j] for i in valid_rows if obs_a[i, j]]
        μ[j] = mean(vals)
        v = length(vals) >= 2 ? var(vals) : 1.0
        diag_v[j] = max(isfinite(v) ? v : 1.0, 1e-8)
    end
    Σ = Matrix{Float64}(Diagonal(diag_v))
    reg_diag = ridge .* diag_v

    n_used = Float64(length(valid_rows))
    converged = false
    iters = 0
    S1 = zeros(Float64, pa)
    S2 = zeros(Float64, pa, pa)
    X_imp = copy(Xa)

    for it in 1:max_iter
        iters = it
        fill!(S1, 0.0)
        fill!(S2, 0.0)

        for (o_idx, rows) in patterns
            m_idx = setdiff(1:pa, o_idx)
            if isempty(m_idx)
                for i in rows
                    xi = @view Xa[i, :]
                    @inbounds for a in 1:pa
                        S1[a] += xi[a]
                        for b in 1:pa
                            S2[a, b] += xi[a] * xi[b]
                        end
                    end
                end
            else
                Σ_oo = Σ[o_idx, o_idx]
                Σ_mo = Σ[m_idx, o_idx]
                Σ_mm = Σ[m_idx, m_idx]
                Σ_oo_inv = _imp_safe_inv_psd(Σ_oo; rel_ridge=1e-10)
                B_mo = Σ_mo * Σ_oo_inv
                C_mm = Σ_mm - B_mo * Σ_mo'
                C_mm = 0.5 .* (C_mm + C_mm')
                μ_o = μ[o_idx]
                μ_m = μ[m_idx]
                x_hat = Vector{Float64}(undef, pa)
                for i in rows
                    @inbounds for a in o_idx
                        x_hat[a] = Xa[i, a]
                    end
                    Δo = x_hat[o_idx] .- μ_o
                    xm = μ_m .+ B_mo * Δo
                    @inbounds for (km, am) in enumerate(m_idx)
                        x_hat[am] = xm[km]
                        X_imp[i, am] = xm[km]
                    end
                    @inbounds for a in 1:pa
                        S1[a] += x_hat[a]
                        for b in 1:pa
                            S2[a, b] += x_hat[a] * x_hat[b]
                        end
                    end
                    @inbounds for (kb, ab) in enumerate(m_idx), (ka, aa) in enumerate(m_idx)
                        S2[aa, ab] += C_mm[ka, kb]
                    end
                end
            end
        end

        μ_new = S1 ./ n_used
        Σ_new = (S2 ./ n_used) .- (μ_new * μ_new')
        Σ_new = 0.5 .* (Σ_new + Σ_new')
        @inbounds for j in 1:pa
            Σ_new[j, j] = max(Σ_new[j, j], reg_diag[j])
        end
        scale_μ = max(maximum(abs, μ_new), 1.0)
        scale_Σ = max(maximum(abs, Σ_new), 1.0)
        diff_param = maximum(abs.(μ_new .- μ)) / scale_μ + maximum(abs.(Σ_new .- Σ)) / scale_Σ
        μ .= μ_new
        Σ .= Σ_new
        if diff_param < tol
            converged = true
            break
        end
    end

    @inbounds for (k, j) in enumerate(active), i in 1:n_obs
        if !obs_a[i, k]
            out[i, j] = any(@view obs_a[i, :]) ? X_imp[i, k] : μ[k]
        end
    end
    return out, converged, iters
end

function _imp_design_std(X_cur::Matrix{Float64}, obs_rows::Vector{Int},
                         miss_rows::Vector{Int}, pred_cols::Vector{Int})
    n_o = length(obs_rows)
    n_m = length(miss_rows)
    keep_cols = Int[]
    μs = Float64[]
    σs = Float64[]
    for c in pred_cols
        vals = @view X_cur[obs_rows, c]
        m = mean(vals)
        s = n_o >= 2 ? std(vals) : 0.0
        if isfinite(s) && s > 1e-12
            push!(keep_cols, c)
            push!(μs, m)
            push!(σs, s)
        end
    end
    p = 1 + length(keep_cols)
    Xo = ones(Float64, n_o, p)
    Xm = ones(Float64, n_m, p)
    @inbounds for (k, c) in enumerate(keep_cols)
        mk, sk = μs[k], σs[k]
        for (i, r) in enumerate(obs_rows)
            Xo[i, k + 1] = (X_cur[r, c] - mk) / sk
        end
        for (i, r) in enumerate(miss_rows)
            Xm[i, k + 1] = (X_cur[r, c] - mk) / sk
        end
    end
    return Xo, Xm
end

function _imp_pmm_column!(X_cur::Matrix{Float64}, obs_rows::Vector{Int},
                          miss_rows::Vector{Int}, y_obs::Vector{Float64},
                          pred_cols::Vector{Int}, k_donors::Int,
                          rng::AbstractRNG; bayes_linear::Bool=false)
    n_o = length(obs_rows)
    n_m = length(miss_rows)
    (n_o == 0 || n_m == 0) && return
    if n_o == 1 || isempty(pred_cols)
        return y_obs[rand(rng, 1:n_o, n_m)]
    end

    Xo, Xm = _imp_design_std(X_cur, obs_rows, miss_rows, pred_cols)
    p = size(Xo, 2)
    XtX = Xo' * Xo
    # Small ridge on non-intercept predictors prevents rank deficiency on collinear covariates
    @inbounds for j in 2:p
        XtX[j, j] += 1e-6
    end
    XtX_inv = _imp_safe_inv_psd(XtX; rel_ridge=1e-10)
    β_hat = XtX_inv * (Xo' * y_obs)
    resid = y_obs .- Xo * β_hat
    df = max(n_o - p, 1)
    rss = dot(resid, resid)
    chi_draw = max(rand(rng, Chisq(Float64(df))), 1e-8)
    σ2_star = max(rss / chi_draw, 1e-12 * max(var(y_obs), 1.0))
    L_cov = _imp_psd_factor(XtX_inv)
    β_star = β_hat .+ sqrt(σ2_star) .* (L_cov * randn(rng, p))

    if bayes_linear
        return Xm * β_star .+ sqrt(σ2_star) .* randn(rng, n_m)
    end

    # Type-1 PMM (Little 1988 / Rubin 1986): β_hat for donors, β_star for missing
    y_hat_obs = Xo * β_hat
    y_hat_miss = Xm * β_star
    kd = min(k_donors, n_o)
    out = Vector{Float64}(undef, n_m)
    dists = Vector{Float64}(undef, n_o)
    @inbounds for i in 1:n_m
        ym = y_hat_miss[i]
        for l in 1:n_o
            dists[l] = abs(y_hat_obs[l] - ym)
        end
        cand = partialsortperm(dists, 1:kd)
        out[i] = y_obs[cand[rand(rng, 1:kd)]]
    end
    return out
end

function _imp_mice_logit_column(X_cur::Matrix{Float64}, obs_rows::Vector{Int},
                                miss_rows::Vector{Int}, y_obs::Vector{Float64},
                                pred_cols::Vector{Int}, rng::AbstractRNG)::Vector{Float64}
    n_o = length(obs_rows)
    n_m = length(miss_rows)
    p_bar = clamp(mean(y_obs), 1e-6, 1.0 - 1e-6)
    if isempty(pred_cols) || n_o < 5
        return Float64[rand(rng) < p_bar ? 1.0 : 0.0 for _ in 1:n_m]
    end
    Xo, Xm = _imp_design_std(X_cur, obs_rows, miss_rows, pred_cols)
    p = size(Xo, 2)
    β = zeros(Float64, p)
    β[1] = log(p_bar / (1.0 - p_bar))
    pen = zeros(Float64, p)
    @inbounds for j in 2:p
        pen[j] = 1e-2  # Ridge stabilizes quasi-complete separation
    end
    H = Matrix{Float64}(undef, p, p)
    for _ in 1:25
        η = clamp.(Xo * β, -25.0, 25.0)
        prob = 1.0 ./ (1.0 .+ exp.(-η))
        w = max.(prob .* (1.0 .- prob), 1e-8)
        grad = Xo' * (y_obs .- prob) .- pen .* β
        H = Xo' * (w .* Xo)
        @inbounds for j in 1:p
            H[j, j] += pen[j] + 1e-8
        end
        step = _imp_safe_inv_psd(H; rel_ridge=1e-10) * grad
        β .+= step
        maximum(abs, step) < 1e-6 && break
    end
    V = _imp_safe_inv_psd(H; rel_ridge=1e-8)
    β_star = β .+ _imp_psd_factor(V) * randn(rng, p)
    η_m = clamp.(Xm * β_star, -25.0, 25.0)
    p_m = 1.0 ./ (1.0 .+ exp.(-η_m))
    return Float64[rand(rng) < p_m[i] ? 1.0 : 0.0 for i in 1:n_m]
end

function _imp_mice_poisson_column(X_cur::Matrix{Float64}, obs_rows::Vector{Int},
                                  miss_rows::Vector{Int}, y_obs::Vector{Float64},
                                  pred_cols::Vector{Int}, k_donors::Int,
                                  rng::AbstractRNG)::Vector{Float64}
    n_o = length(obs_rows)
    n_m = length(miss_rows)
    y_mean = max(mean(y_obs), 1e-3)
    y_cap = max(maximum(y_obs) * 5.0, 10.0)
    log_cap = log(y_cap)
    if isempty(pred_cols) || n_o < 5
        return Float64[min(Float64(rand(rng, Poisson(y_mean))), y_cap) for _ in 1:n_m]
    end
    Xo, Xm = _imp_design_std(X_cur, obs_rows, miss_rows, pred_cols)
    p = size(Xo, 2)
    β = zeros(Float64, p)
    β[1] = log(y_mean)
    pen = zeros(Float64, p)
    @inbounds for j in 2:p
        pen[j] = 1e-1
    end
    H = Matrix{Float64}(undef, p, p)
    ok = true
    for _ in 1:25
        η = clamp.(Xo * β, -15.0, log_cap)
        μ = exp.(η)
        grad = Xo' * (y_obs .- μ) .- pen .* β
        H = Xo' * (μ .* Xo)
        @inbounds for j in 1:p
            H[j, j] += pen[j] + 1e-6
        end
        step = _imp_safe_inv_psd(H; rel_ridge=1e-8) * grad
        if any(!isfinite, step)
            ok = false
            break
        end
        step_norm = maximum(abs, step)
        step_scale = step_norm > 2.0 ? 2.0 / step_norm : 1.0
        β .+= step_scale .* step
        step_norm < 1e-5 && break
    end
    if !ok || any(!isfinite, β)
        return _imp_pmm_column!(X_cur, obs_rows, miss_rows, y_obs, pred_cols, k_donors, rng)
    end
    V = _imp_safe_inv_psd(H; rel_ridge=1e-8)
    β_star = β .+ _imp_psd_factor(V) * randn(rng, p)
    η_m = clamp.(Xm * β_star, -15.0, log_cap)
    λ_m = clamp.(exp.(η_m), 1e-6, y_cap)
    return Float64[Float64(rand(rng, Poisson(λ_m[i]))) for i in 1:n_m]
end

function _imp_pmm_or_mice(orig::Matrix{Float64}, target_cols::Vector{Int},
                          method::Symbol, k_donors::Int, max_cycles::Int,
                          rng::AbstractRNG, mice_continuous::Symbol)::Tuple{Matrix{Float64},Bool,Int}
    n_obs, p = size(orig)
    obs_mask = isfinite.(orig)
    X_cur = copy(orig)

    # Identify all usable predictor columns (at least 2 finite values, non-constant)
    valid_preds = Int[]
    for j in 1:p
        vals = Float64[orig[i, j] for i in 1:n_obs if obs_mask[i, j]]
        isempty(vals) && continue
        if length(vals) == 1 || all(==(vals[1]), vals)
            # Fill constant columns so they don't carry NaN
            v = vals[1]
            @inbounds for i in 1:n_obs
                obs_mask[i, j] || (X_cur[i, j] = v)
            end
        else
            push!(valid_preds, j)
            # Initialize missing entries by random draw from observed empirical distribution
            @inbounds for i in 1:n_obs
                obs_mask[i, j] || (X_cur[i, j] = vals[rand(rng, 1:length(vals))])
            end
        end
    end

    # Incomplete columns in ascending order of missing count (van Buuren & Groothuis-Oudshoorn 2011)
    inc_cols = Int[]
    inc_counts = Int[]
    for j in target_cols
        n_m = count(!, @view obs_mask[:, j])
        n_o = n_obs - n_m
        if n_m > 0 && n_o >= 1
            push!(inc_cols, j)
            push!(inc_counts, n_m)
        end
    end
    order_perm = sortperm(inc_counts)
    inc_cols = inc_cols[order_perm]
    isempty(inc_cols) && return X_cur, true, 0

    n_sweeps = method === :pmm ? (length(inc_cols) > 1 ? 3 : 1) : max_cycles
    col_kinds = Dict{Int,Symbol}()
    obs_rows_map = Dict{Int,Vector{Int}}()
    miss_rows_map = Dict{Int,Vector{Int}}()
    y_obs_map = Dict{Int,Vector{Float64}}()
    for j in inc_cols
        or = findall(@view obs_mask[:, j])
        mr = findall(!, @view obs_mask[:, j])
        yo = orig[or, j]
        obs_rows_map[j] = or
        miss_rows_map[j] = mr
        y_obs_map[j] = yo
        col_kinds[j] = _imp_column_kind(yo)
    end

    for _ in 1:n_sweeps
        for j in inc_cols
            or = obs_rows_map[j]
            mr = miss_rows_map[j]
            yo = y_obs_map[j]
            kind = col_kinds[j]
            if kind === :constant
                v = yo[1]
                @inbounds for r in mr
                    X_cur[r, j] = v
                end
                continue
            end
            preds = [c for c in valid_preds if c != j]
            if isempty(preds)
                @inbounds for r in mr
                    X_cur[r, j] = yo[rand(rng, 1:length(yo))]
                end
                continue
            end
            drawn = if method === :pmm
                _imp_pmm_column!(X_cur, or, mr, yo, preds, k_donors, rng; bayes_linear=false)
            elseif kind === :binary
                _imp_mice_logit_column(X_cur, or, mr, yo, preds, rng)
            elseif kind === :count
                _imp_mice_poisson_column(X_cur, or, mr, yo, preds, k_donors, rng)
            else
                use_bl = mice_continuous === :bayes_linear
                _imp_pmm_column!(X_cur, or, mr, yo, preds, k_donors, rng; bayes_linear=use_bl)
            end
            @inbounds for (k_i, r) in enumerate(mr)
                X_cur[r, j] = drawn[k_i]
            end
        end
    end

    # Ensure non-target columns stay strictly bit-exact to original input
    out = copy(orig)
    for j in target_cols
        @inbounds for i in 1:n_obs
            obs_mask[i, j] || (out[i, j] = X_cur[i, j])
        end
    end
    return out, true, n_sweeps
end

# =============================================================================
# Family D: Longitudinal Panel Two-Way FE EM-PCA & MC-NNM (Athey et al. 2021)
# =============================================================================

function _imp_twoway_fe!(α::Vector{Float64}, γ::Vector{Float64},
                        R::Matrix{Float64}, obs_mask::BitMatrix,
                        row_obs::Vector{Vector{Int}}, col_obs::Vector{Vector{Int}};
                        max_iter::Int=100, tol::Float64=1e-11)
    G, T_u = size(R)
    for _ in 1:max_iter
        max_chg = 0.0
        @inbounds for i in 1:G
            cols = row_obs[i]
            isempty(cols) && continue
            s = 0.0
            for t in cols
                s += R[i, t] - γ[t]
            end
            a_new = s / length(cols)
            max_chg = max(max_chg, abs(a_new - α[i]))
            α[i] = a_new
        end
        @inbounds for t in 1:T_u
            rows = col_obs[t]
            isempty(rows) && continue
            s = 0.0
            for i in rows
                s += R[i, t] - α[i]
            end
            g_new = s / length(rows)
            max_chg = max(max_chg, abs(g_new - γ[t]))
            γ[t] = g_new
        end
        # Identifiability centering on active columns
        active_cols = findall(!isempty, col_obs)
        if !isempty(active_cols)
            g_mean = sum(γ[t] for t in active_cols) / length(active_cols)
            @inbounds for t in active_cols
                γ[t] -= g_mean
            end
            @inbounds for i in 1:G
                isempty(row_obs[i]) || (α[i] += g_mean)
            end
        end
        max_chg < tol && break
    end
end

function _imp_panel_em_pca_matrix(Y::Matrix{Float64}, obs_mask::BitMatrix,
                                  r::Union{Nothing,Int};
                                  max_iter::Int=1000, tol::Float64=1e-11)::Tuple{Matrix{Float64},Bool,Int}
    G, T_u = size(Y)
    row_obs = [findall(@view obs_mask[i, :]) for i in 1:G]
    col_obs = [findall(@view obs_mask[:, t]) for t in 1:T_u]
    n_obs = count(obs_mask)
    n_obs == 0 && return copy(Y), true, 0
    n_obs == G * T_u && return copy(Y), true, 0

    α = zeros(Float64, G)
    γ = zeros(Float64, T_u)
    _imp_twoway_fe!(α, γ, Y, obs_mask, row_obs, col_obs; max_iter=200, tol=1e-11)

    max_rank = max(1, min(G, T_u) - 1)
    obs_vals = Y[obs_mask]
    y_scale = max(length(obs_vals) >= 2 ? std(obs_vals) : 1.0, 1.0)
    # Check if two-way FE alone already explains the matrix
    fe_resid_max = 0.0
    @inbounds for t in 1:T_u, i in 1:G
        obs_mask[i, t] || continue
        fe_resid_max = max(fe_resid_max, abs(Y[i, t] - α[i] - γ[t]))
    end
    if fe_resid_max < 1e-11 * y_scale
        out = copy(Y)
        @inbounds for t in 1:T_u, i in 1:G
            obs_mask[i, t] || (out[i, t] = α[i] + γ[t])
        end
        return out, true, 1
    end

    # Rank selection via deterministic masked-entry validation when r === nothing
    r_use = if r !== nothing
        clamp(r, 1, max_rank)
    elseif max_rank == 1
        1
    else
        rng_cv = Random.Xoshiro(20261125)
        obs_coords = Tuple{Int,Int}[]
        sizehint!(obs_coords, n_obs)
        for t in 1:T_u, i in 1:G
            obs_mask[i, t] && push!(obs_coords, (i, t))
        end
        n_val = max(1, min(div(n_obs, 5), 200))
        perm = randperm(rng_cv, n_obs)
        val_mask = falses(G, T_u)
        train_mask = copy(obs_mask)
        for idx in 1:n_val
            ii, tt = obs_coords[perm[idx]]
            # Never leave a row or column completely un-observed if avoidable
            if count(@view train_mask[ii, :]) > 1 && count(@view train_mask[:, tt]) > 1
                train_mask[ii, tt] = false
                val_mask[ii, tt] = true
            end
        end
        if any(val_mask)
            r_cand_max = min(5, max_rank)
            best_r = 1
            best_rmse = Inf
            for rc in 1:r_cand_max
                Y_hat_cv, _, _ = _imp_panel_em_pca_fit(Y, train_mask, rc; max_iter=150, tol=1e-7)
                se = 0.0
                nv = 0
                @inbounds for t in 1:T_u, i in 1:G
                    if val_mask[i, t]
                        e = Y_hat_cv[i, t] - Y[i, t]
                        se += e * e
                        nv += 1
                    end
                end
                rmse = sqrt(se / nv)
                if rmse < best_rmse * 0.99
                    best_rmse = rmse
                    best_r = rc
                end
                rmse < 1e-8 * y_scale && break
            end
            best_r
        else
            min(2, max_rank)
        end
    end

    return _imp_panel_em_pca_fit(Y, obs_mask, r_use; max_iter=max_iter, tol=tol)
end

function _imp_panel_em_pca_fit(Y::Matrix{Float64}, obs_mask::BitMatrix, r::Int;
                               max_iter::Int=1000, tol::Float64=1e-11)::Tuple{Matrix{Float64},Bool,Int}
    G, T_u = size(Y)
    row_obs = [findall(@view obs_mask[i, :]) for i in 1:G]
    col_obs = [findall(@view obs_mask[:, t]) for t in 1:T_u]
    α = zeros(Float64, G)
    γ = zeros(Float64, T_u)
    L = zeros(Float64, G, T_u)
    R_work = zeros(Float64, G, T_u)
    Z = zeros(Float64, G, T_u)
    miss_mask = .!obs_mask
    y_scale = max(maximum(abs, @view Y[obs_mask]), 1.0)
    converged = false
    iters = 0

    for it in 1:max_iter
        iters = it
        @inbounds for t in 1:T_u, i in 1:G
            if obs_mask[i, t]
                R_work[i, t] = Y[i, t] - L[i, t]
            end
        end
        _imp_twoway_fe!(α, γ, R_work, obs_mask, row_obs, col_obs;
                        max_iter=(it == 1 ? 150 : 25), tol=max(tol * 0.1, 1e-12))

        @inbounds for t in 1:T_u, i in 1:G
            Z[i, t] = obs_mask[i, t] ? (Y[i, t] - α[i] - γ[t]) : L[i, t]
        end
        F = svd(Z)
        r_eff = min(r, length(F.S))
        L_new = @view(F.U[:, 1:r_eff]) * Diagonal(@view(F.S[1:r_eff])) * @view(F.Vt[1:r_eff, :])
        max_chg = 0.0
        @inbounds for t in 1:T_u, i in 1:G
            d = abs(L_new[i, t] - L[i, t])
            d > max_chg && (max_chg = d)
        end
        L .= L_new
        if max_chg / y_scale < tol
            converged = true
            break
        end
    end

    # Final two-way FE polish consistent with converged L
    @inbounds for t in 1:T_u, i in 1:G
        obs_mask[i, t] && (R_work[i, t] = Y[i, t] - L[i, t])
    end
    _imp_twoway_fe!(α, γ, R_work, obs_mask, row_obs, col_obs; max_iter=100, tol=1e-12)

    out = copy(Y)
    @inbounds for t in 1:T_u, i in 1:G
        miss_mask[i, t] && (out[i, t] = α[i] + γ[t] + L[i, t])
    end
    return out, converged, iters
end

function _imp_mc_nnm_fit!(L::Matrix{Float64}, α::Vector{Float64}, γ::Vector{Float64},
                          Y::Matrix{Float64}, obs_mask::BitMatrix,
                          row_obs::Vector{Vector{Int}}, col_obs::Vector{Vector{Int}},
                          λ::Float64; max_iter::Int=600, tol::Float64=1e-10)::Tuple{Bool,Int}
    G, T_u = size(Y)
    n_obs = Float64(count(obs_mask))
    τ = max(λ, 0.0) * n_obs
    R_work = zeros(Float64, G, T_u)
    Z = zeros(Float64, G, T_u)
    L_prev = copy(L)
    L_mom = copy(L)
    t_fista = 1.0
    y_scale = max(maximum(abs, @view Y[obs_mask]), 1.0)
    converged = false
    iters = 0

    for it in 1:max_iter
        iters = it
        @inbounds for t in 1:T_u, i in 1:G
            obs_mask[i, t] && (R_work[i, t] = Y[i, t] - L_mom[i, t])
        end
        _imp_twoway_fe!(α, γ, R_work, obs_mask, row_obs, col_obs;
                        max_iter=(it == 1 ? 100 : 15), tol=max(tol * 0.1, 1e-12))

        @inbounds for t in 1:T_u, i in 1:G
            Z[i, t] = obs_mask[i, t] ? (Y[i, t] - α[i] - γ[t]) : L_mom[i, t]
        end
        F = svd(Z)
        s_thr = max.(F.S .- τ, 0.0)
        nz = findall(>(0.0), s_thr)
        if isempty(nz)
            fill!(L, 0.0)
        else
            k_nz = length(nz)
            L .= @view(F.U[:, 1:k_nz]) * Diagonal(@view(s_thr[1:k_nz])) * @view(F.Vt[1:k_nz, :])
        end

        max_chg = 0.0
        dot_restart = 0.0
        @inbounds for i in eachindex(L)
            dl = L[i] - L_prev[i]
            ad = abs(dl)
            ad > max_chg && (max_chg = ad)
            dot_restart += (L_mom[i] - L[i]) * dl
        end
        if dot_restart > 0.0
            # Adaptive FISTA momentum restart (O'Donoghue & Candès 2015)
            t_fista = 1.0
            L_mom .= L
        else
            t_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_fista * t_fista))
            beta = (t_fista - 1.0) / t_next
            @inbounds for i in eachindex(L)
                L_mom[i] = L[i] + beta * (L[i] - L_prev[i])
            end
            t_fista = t_next
        end
        L_prev .= L
        if max_chg / y_scale < tol
            converged = true
            break
        end
    end

    # Final two-way FE polish consistent with optimal L
    @inbounds for t in 1:T_u, i in 1:G
        obs_mask[i, t] && (R_work[i, t] = Y[i, t] - L[i, t])
    end
    _imp_twoway_fe!(α, γ, R_work, obs_mask, row_obs, col_obs; max_iter=100, tol=1e-12)
    return converged, iters
end

function _imp_mc_nnm_matrix(Y::Matrix{Float64}, obs_mask::BitMatrix,
                            lambda::Union{Nothing,Real};
                            max_iter::Int=600, tol::Float64=1e-10)::Tuple{Matrix{Float64},Bool,Int}
    G, T_u = size(Y)
    n_obs = count(obs_mask)
    n_obs == 0 && return copy(Y), true, 0
    n_obs == G * T_u && return copy(Y), true, 0

    row_obs = [findall(@view obs_mask[i, :]) for i in 1:G]
    col_obs = [findall(@view obs_mask[:, t]) for t in 1:T_u]
    α = zeros(Float64, G)
    γ = zeros(Float64, T_u)
    _imp_twoway_fe!(α, γ, Y, obs_mask, row_obs, col_obs; max_iter=200, tol=1e-11)

    Z0 = zeros(Float64, G, T_u)
    @inbounds for t in 1:T_u, i in 1:G
        obs_mask[i, t] && (Z0[i, t] = Y[i, t] - α[i] - γ[t])
    end
    s_max = svdvals(Z0)[1]
    λ_max = s_max / Float64(n_obs)

    if s_max <= 1e-12 * max(maximum(abs, @view Y[obs_mask]), 1.0)
        out = copy(Y)
        @inbounds for t in 1:T_u, i in 1:G
            obs_mask[i, t] || (out[i, t] = α[i] + γ[t])
        end
        return out, true, 1
    end

    L = zeros(Float64, G, T_u)
    conv = true
    iters = 0
    if lambda !== nothing
        λ_val = Float64(lambda)
        if λ_val < 0.1 * λ_max
            # Warm-start continuation from 0.5*λ_max avoids the τ≈0 cold-start identity fixed point
            path_mults = (0.5, 0.2, 0.08, 0.03, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-6, 1e-9)
            λ_path = Float64[m * λ_max for m in path_mults if m * λ_max > λ_val]
            push!(λ_path, λ_val)
            for (pi, λ_p) in enumerate(λ_path)
                is_last = (pi == length(λ_path))
                conv, it_p = _imp_mc_nnm_fit!(L, α, γ, Y, obs_mask, row_obs, col_obs, λ_p;
                                              max_iter=(is_last ? max_iter : 80),
                                              tol=(is_last ? tol : max(tol, 1e-5)))
                iters += it_p
            end
        else
            conv, iters = _imp_mc_nnm_fit!(L, α, γ, Y, obs_mask, row_obs, col_obs,
                                           λ_val; max_iter=max_iter, tol=tol)
        end
    else
        # K-fold masked-observation CV over descending warm-started λ grid
        K = G * T_u > 4000 ? 3 : 5
        grid_mults = G * T_u > 4000 ?
            (0.5, 0.2, 0.08, 0.03, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-6) :
            (0.5, 0.2, 0.08, 0.03, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-8, 1e-11)
        λ_grid = Float64[m * λ_max for m in grid_mults]
        n_g = length(λ_grid)

        rng_cv = Random.Xoshiro(20261125)
        obs_coords = Tuple{Int,Int}[]
        sizehint!(obs_coords, n_obs)
        for t in 1:T_u, i in 1:G
            obs_mask[i, t] && push!(obs_coords, (i, t))
        end
        perm = randperm(rng_cv, n_obs)
        fold_id = [((perm_idx - 1) % K) + 1 for perm_idx in 1:n_obs]
        cv_sse = zeros(Float64, n_g)
        cv_cnt = zeros(Int, n_g)

        for kf in 1:K
            tr_mask = copy(obs_mask)
            val_coords = Tuple{Int,Int}[]
            for p_i in 1:n_obs
                fold_id[p_i] == kf || continue
                ii, tt = obs_coords[perm[p_i]]
                tr_mask[ii, tt] = false
                push!(val_coords, (ii, tt))
            end
            tr_row = [findall(@view tr_mask[i, :]) for i in 1:G]
            tr_col = [findall(@view tr_mask[:, t]) for t in 1:T_u]
            L_k = zeros(Float64, G, T_u)
            α_k = zeros(Float64, G)
            γ_k = zeros(Float64, T_u)
            for (gi, λ_g) in enumerate(λ_grid)
                _imp_mc_nnm_fit!(L_k, α_k, γ_k, Y, tr_mask, tr_row, tr_col,
                                 λ_g; max_iter=80, tol=1e-5)
                @inbounds for (ii, tt) in val_coords
                    pred = α_k[ii] + γ_k[tt] + L_k[ii, tt]
                    e = pred - Y[ii, tt]
                    cv_sse[gi] += e * e
                    cv_cnt[gi] += 1
                end
            end
        end
        cv_mse = [cv_cnt[g] > 0 ? cv_sse[g] / cv_cnt[g] : Inf for g in 1:n_g]
        best_idx = argmin(cv_mse)
        # Warm-started continuation along λ_grid[1:best_idx] avoids the τ≈0 cold-start identity trap
        for gi in 1:best_idx
            is_last = (gi == best_idx)
            conv, it_g = _imp_mc_nnm_fit!(L, α, γ, Y, obs_mask, row_obs, col_obs, λ_grid[gi];
                                          max_iter=(is_last ? max_iter : 80),
                                          tol=(is_last ? tol : max(tol, 1e-5)))
            iters += it_g
        end
        # Debiased nuclear-norm polish when CV confirms effectively noiseless low-rank structure
        obs_std = max(length(obs_coords) >= 2 ? std(@view Y[obs_mask]) : 1.0, 1e-12)
        if sqrt(cv_mse[best_idx]) / obs_std < 1e-3
            sv = svdvals(L)
            if !isempty(sv) && sv[1] > 0.0
                sv2_sum = sum(abs2, sv)
                # Filter out tiny continuation-tolerance singular values (e.g. ~3e-5 * sv[1])
                r_eff = count(s -> s > 1e-2 * sv[1] && s * s > 1e-4 * sv2_sum, sv)
                if 1 <= r_eff < min(G, T_u)
                    out_db, conv_db, it_db = _imp_panel_em_pca_fit(Y, obs_mask, r_eff;
                                                                   max_iter=max_iter, tol=min(tol, 1e-11))
                    if conv_db
                        # Verify debiased observed-entry fit does not degrade relative to Soft-Impute
                        si_sse = 0.0
                        @inbounds for t in 1:T_u, i in 1:G
                            if obs_mask[i, t]
                                e = α[i] + γ[t] + L[i, t] - Y[i, t]
                                si_sse += e * e
                            end
                        end
                        si_rmse = sqrt(si_sse / n_obs)
                        α_db = zeros(Float64, G)
                        γ_db = zeros(Float64, T_u)
                        _imp_twoway_fe!(α_db, γ_db, out_db, trues(G, T_u),
                                        [collect(1:T_u) for _ in 1:G],
                                        [collect(1:G) for _ in 1:T_u];
                                        max_iter=20, tol=1e-12)
                        F_db = svd(out_db .- α_db .- γ_db')
                        L_db = @view(F_db.U[:, 1:r_eff]) * Diagonal(@view(F_db.S[1:r_eff])) * @view(F_db.Vt[1:r_eff, :])
                        db_sse = 0.0
                        @inbounds for t in 1:T_u, i in 1:G
                            if obs_mask[i, t]
                                e = α_db[i] + γ_db[t] + L_db[i, t] - Y[i, t]
                                db_sse += e * e
                            end
                        end
                        db_rmse = sqrt(db_sse / n_obs)
                        if db_rmse <= si_rmse + 1e-12 * obs_std
                            return out_db, conv_db, iters + it_db
                        end
                    end
                end
            end
        end
    end

    out = copy(Y)
    @inbounds for t in 1:T_u, i in 1:G
        obs_mask[i, t] || (out[i, t] = α[i] + γ[t] + L[i, t])
    end
    return out, conv, iters
end

function _imp_family_d(X::Matrix{Float64}, pd::PanelData, target_cols::Vector{Int},
                       method::Symbol, r::Union{Nothing,Int},
                       lambda::Union{Nothing,Real}, kwargs)::Tuple{Matrix{Float64},Bool,Int}
    G = pd.n_groups
    u_times = sort(unique(pd.time_id))
    T_u = length(u_times)
    t_map = Dict{Int,Int}(t => idx for (idx, t) in enumerate(u_times))
    out = copy(X)
    all_conv = true
    max_iters = 0
    max_it = Int(get(kwargs, :max_iter, method === :mc_nnm ? 600 : 1000))
    tol_p = Float64(get(kwargs, :tol, method === :mc_nnm ? 1e-10 : 1e-11))

    for j in target_cols
        col_obs = isfinite.(@view X[:, j])
        (!any(!, col_obs) || !any(col_obs)) && continue
        Y = fill(NaN, G, T_u)
        obs_grid = falses(G, T_u)
        @inbounds for row in 1:pd.T_obs
            col_obs[row] || continue
            g = pd.group_id[row]
            ti = t_map[pd.time_id[row]]
            Y[g, ti] = X[row, j]
            obs_grid[g, ti] = true
        end
        Y_imp, conv, iters = if method === :panel_em_pca
            _imp_panel_em_pca_matrix(Y, obs_grid, r; max_iter=max_it, tol=tol_p)
        else
            _imp_mc_nnm_matrix(Y, obs_grid, lambda; max_iter=max_it, tol=tol_p)
        end
        all_conv &= conv
        max_iters = max(max_iters, iters)
        @inbounds for row in 1:pd.T_obs
            col_obs[row] && continue
            g = pd.group_id[row]
            ti = t_map[pd.time_id[row]]
            out[row, j] = Y_imp[g, ti]
        end
    end
    return out, all_conv, max_iters
end

# =============================================================================
# Public API: impute_data
# =============================================================================

"""
    impute_data(d::D; method=:auto, vars=nothing, max_gap=nothing,
                fill_edges=false, preserve_domain=true, return_result=false,
                r=nothing, k=5, k_donors=5, max_cycles=10, lambda=nothing,
                tcode_transform=true, rng=Random.default_rng(), seed=nothing,
                kwargs...) -> D | ImputationResult{D,T}

Impute missing (`NaN` / `Inf`) observations across [`TimeSeriesData`](@ref),
[`PanelData`](@ref), and [`CrossSectionData`](@ref) containers while preserving
originally observed cells bit-exactly, enforcing domain constraints (binary
`{0, 1}`, integer counts, and strict positivity for log transformation codes),
and respecting temporal edge and gap guards.

# Arguments
- `d::D`: input data container (`TimeSeriesData{T}`, `PanelData{T}`, or `CrossSectionData{T}`).

# Keyword Arguments
- `method::Symbol=:auto`: imputation algorithm across four domain families:
  - **Family A** (univariate & seasonal time series; within-entity on `PanelData`):
    `:locf`, `:nocb`, `:linear`, `:pchip`, `:cubic_spline`, `:akima`,
    `:moving_median`, `:moving_mean`, `:kalman_level`, `:kalman_trend`,
    `:kalman_bsm`, `:kalman_arima`.
  - **Family B** (multivariate `TimeSeriesData`):
    `:dfm`, `:em_pca`, `:gdfm`, `:fhlz`.
  - **Family C** (`CrossSectionData`, `PanelData`, and basic/multivariate fills):
    `:mean`, `:median`, `:group_mean`, `:group_median`, `:hot_deck`, `:knn`,
    `:em_mvn`, `:pmm`, `:mice`.
  - **Family D** (longitudinal `PanelData`):
    `:panel_em_pca`, `:mc_nnm`.
  - `:auto` selects `:kalman_bsm` (seasonal univariate TS) or `:kalman_trend`
    (non-seasonal univariate TS), `:dfm` (multivariate TS), `:pmm`
    (`CrossSectionData`), or `:mc_nnm` (`PanelData`).
- `vars=nothing`: subset of variables to impute (integer indices, `Symbol`, or
  `String` vector). Unselected variables remain untouched (while still serving
  as predictors for multivariate methods).
- `max_gap::Union{Nothing,Int}=nothing`: maximum contiguous interior missing
  run length to fill on ordered `TimeSeriesData` (and within-entity on
  `PanelData`). Longer runs remain `NaN`. Invalid on `CrossSectionData`.
- `fill_edges::Bool=false`: when `false`, leading pre-inception and trailing
  ragged-edge missing runs are left as `NaN` on `TimeSeriesData` (and
  within-entity for Family A on `PanelData`). Set `fill_edges=true` to fill
  edges (note `:locf` cannot fill leading edges and `:nocb` cannot fill trailing
  edges). Family C and Family D cross-sectional/matrix-completion methods fill
  panel entry/exit edges unconditionally.
- `preserve_domain::Bool=true`: project imputed cells onto inferred column
  domains (`{0, 1}` for binary columns, rounded integers for integer columns,
  and strictly positive values for `tcode ∈ (4, 5, 6)` series).
- `return_result::Bool=false`: return the completed container `D` when `false`,
  or an [`ImputationResult`](@ref)`{D,T}` provenance wrapper when `true`.
- `r::Union{Nothing,Int}=nothing`: factor rank for `:dfm`, `:em_pca`, `:gdfm`,
  `:fhlz`, and `:panel_em_pca` (auto-selected when `nothing`).
- `k::Int=5`: neighbor count for `:knn` (or default window width for
  `:moving_mean` / `:moving_median`).
- `k_donors::Int=5`: candidate donor pool size for `:pmm` and continuous
  `:mice` updates.
- `max_cycles::Int=10`: number of chained-equations sweeps for `:mice`.
- `lambda::Union{Nothing,Real}=nothing`: nuclear-norm penalty for `:mc_nnm`
  (selected by `K`-fold masked-observation cross-validation when `nothing`).
- `tcode_transform::Bool=true`: for `:dfm`, stationarize `tcode ∈ 2:7` columns
  before Kalman factor smoothing and reconstruct anchored levels via bridge /
  least-squares inversion.
- `rng=Random.default_rng()`: random number generator for stochastic imputers
  (`:hot_deck`, `:pmm`, `:mice`, `:fhlz`).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`
  via `Xoshiro(seed)`.
- `kwargs...`: method-specific options (`window`, `s`, `seasonal`, `order`, `p`,
  `d`, `q`, `groups`, `bandwidth`, `p_max`, `n_perm`, `n_lags_proj`, `max_iter`,
  `tol`, `mice_continuous`).

# Returns
- `D` when `return_result=false`, or [`ImputationResult`](@ref)`{D,T}` when
  `return_result=true`.

# Throws
- `ArgumentError`: on unknown method names, incompatible container/method
  combinations, or invalid hyperparameter bounds.

# Examples
```julia
ts = TimeSeriesData([1.0, 2.0, NaN, 4.0, 5.0])
ts_imp = impute_data(ts; method=:linear)
res = impute_data(ts; method=:pchip, return_result=true)
res.n_imputed
```
"""
function impute_data(d::D;
                     method::Symbol=:auto,
                     vars=nothing,
                     max_gap::Union{Nothing,Int}=nothing,
                     fill_edges::Bool=false,
                     preserve_domain::Bool=true,
                     return_result::Bool=false,
                     r::Union{Nothing,Int}=nothing,
                     k::Int=5,
                     k_donors::Int=5,
                     max_cycles::Int=10,
                     lambda::Union{Nothing,Real}=nothing,
                     tcode_transform::Bool=true,
                     rng=Random.default_rng(),
                     seed::Union{Integer,Nothing}=nothing,
                     kwargs...) where {D<:AbstractMacroData}
    eff_method = _imp_resolve_method(d, method)
    k >= 1 || throw(ArgumentError("k must be >= 1, got $k"))
    k_donors >= 1 || throw(ArgumentError("k_donors must be >= 1, got $k_donors"))
    max_cycles >= 1 || throw(ArgumentError("max_cycles must be >= 1, got $max_cycles"))
    r === nothing || r >= 1 || throw(ArgumentError("r must be >= 1, got $r"))
    max_gap === nothing || max_gap >= 1 || throw(ArgumentError("max_gap must be >= 1, got $max_gap"))
    if lambda !== nothing && (!isfinite(lambda) || lambda < 0)
        throw(ArgumentError("lambda must be finite and >= 0, got $lambda"))
    end
    if d isa CrossSectionData && max_gap !== nothing
        throw(ArgumentError("max_gap is only defined for ordered TimeSeriesData and PanelData"))
    end

    target_cols = if vars === nothing
        collect(1:d.n_vars)
    elseif vars isa Union{Symbol,AbstractString,Integer}
        Int[_resolve_col_index(d, vars)]
    else
        collect(Int, _resolve_col_indices(d, vars))
    end
    rng_base = rng === nothing ? Random.default_rng() : rng
    rng_eff = _resolve_repro_rng(rng_base, seed)

    T = eltype(d.data)
    n_obs, n_vars = size(d.data)
    orig_T = copy(d.data)
    work = Matrix{Float64}(undef, n_obs, n_vars)
    @inbounds for j in 1:n_vars, i in 1:n_obs
        v = Float64(orig_T[i, j])
        work[i, j] = isfinite(v) ? v : NaN
    end

    has_target_miss = any(j -> any(i -> !isfinite(work[i, j]), 1:n_obs), target_cols)
    if !has_target_miss
        out_data = _imp_rebuild(d, copy(orig_T))
        return return_result ?
            ImputationResult{D,T}(out_data, orig_T, falses(n_obs, n_vars),
                                  zeros(Int, n_vars), zeros(Int, n_vars),
                                  eff_method, true, 0) : out_data
    end

    conv = true
    iters = 1
    out_f = copy(work)
    target_set = Set(target_cols)

    if eff_method in _IMPUTE_FAMILY_A
        if d isa TimeSeriesData
            times = _imp_column_times(d.time_index)
            all_conv = true
            max_it = 0
            for j in target_cols
                col_imp, c_j, it_j = _imp_family_a_vector(
                    work[:, j], times, eff_method, d.frequency,
                    fill_edges, max_gap, k, kwargs)
                out_f[:, j] .= col_imp
                all_conv &= c_j
                max_it = max(max_it, it_j)
            end
            conv = all_conv
            iters = max_it
        elseif d isa PanelData
            all_conv = true
            max_it = 0
            for g in 1:d.n_groups
                gidx = findall(==(g), d.group_id)
                isempty(gidx) && continue
                ord = sortperm(@view d.time_id[gidx])
                sidx = gidx[ord]
                times_g = _imp_column_times(@view d.time_id[sidx])
                for j in target_cols
                    col_imp, c_j, it_j = _imp_family_a_vector(
                        work[sidx, j], times_g, eff_method, d.frequency,
                        fill_edges, max_gap, k, kwargs)
                    @inbounds for (p_i, r_i) in enumerate(sidx)
                        out_f[r_i, j] = col_imp[p_i]
                    end
                    all_conv &= c_j
                    max_it = max(max_it, it_j)
                end
            end
            conv = all_conv
            iters = max_it
        end
    elseif eff_method in _IMPUTE_FAMILY_B
        tmp, conv, iters = _imp_family_b(
            work, d::TimeSeriesData, eff_method, r, tcode_transform, rng_eff, kwargs)
        for j in target_cols
            col_mask = Vector{Bool}(isfinite.(@view work[:, j]))
            col_v = tmp[:, j]
            _imp_apply_edge_and_gap_mask!(col_v, col_mask, fill_edges, max_gap)
            out_f[:, j] .= col_v
        end
    elseif eff_method in _IMPUTE_FAMILY_C
        groups_kw = get(kwargs, :groups, nothing)
        groups_eff = groups_kw !== nothing ? groups_kw : (d isa PanelData ? d.group_id : nothing)
        if eff_method === :mean || eff_method === :median
            use_med = eff_method === :median
            for j in target_cols
                obs = Float64[work[i, j] for i in 1:n_obs if isfinite(work[i, j])]
                isempty(obs) && continue
                fill_v = use_med ? median(obs) : mean(obs)
                @inbounds for i in 1:n_obs
                    isfinite(work[i, j]) || (out_f[i, j] = fill_v)
                end
            end
        elseif eff_method === :group_mean || eff_method === :group_median
            groups_eff === nothing && throw(ArgumentError(
                "Imputation method :$eff_method requires `groups=...` on CrossSectionData"))
            _imp_group_stat!(out_f, work, target_cols, groups_eff, eff_method === :group_median)
        elseif eff_method === :hot_deck
            _imp_hot_deck!(out_f, work, target_cols, groups_eff, rng_eff)
        elseif eff_method === :knn
            _imp_knn!(out_f, work, target_cols, k, preserve_domain)
        elseif eff_method === :em_mvn
            em_max_it = Int(get(kwargs, :max_iter, 500))
            em_tol = Float64(get(kwargs, :tol, 1e-8))
            tmp, conv, iters = _imp_em_mvn_core(work; max_iter=em_max_it, tol=em_tol)
            for j in target_cols
                out_f[:, j] .= tmp[:, j]
            end
        elseif eff_method === :pmm || eff_method === :mice
            mice_cont = Symbol(get(kwargs, :mice_continuous, :pmm))
            tmp, conv, iters = _imp_pmm_or_mice(
                work, target_cols, eff_method, k_donors, max_cycles, rng_eff, mice_cont)
            for j in target_cols
                out_f[:, j] .= tmp[:, j]
            end
        end
        # Honor fill_edges and max_gap on ordered TimeSeriesData / PanelData
        if (!fill_edges || max_gap !== nothing) && (d isa TimeSeriesData || d isa PanelData)
            if d isa TimeSeriesData
                for j in target_cols
                    col_mask = Vector{Bool}(isfinite.(@view work[:, j]))
                    col_v = out_f[:, j]
                    _imp_apply_edge_and_gap_mask!(col_v, col_mask, fill_edges, max_gap)
                    out_f[:, j] .= col_v
                end
            else
                for g in 1:d.n_groups
                    gidx = findall(==(g), d.group_id)
                    sidx = gidx[sortperm(@view d.time_id[gidx])]
                    for j in target_cols
                        col_mask = Vector{Bool}(isfinite.(@view work[sidx, j]))
                        col_v = out_f[sidx, j]
                        _imp_apply_edge_and_gap_mask!(col_v, col_mask, fill_edges, max_gap)
                        @inbounds for (p_i, r_i) in enumerate(sidx)
                            out_f[r_i, j] = col_v[p_i]
                        end
                    end
                end
            end
        end
    elseif eff_method in _IMPUTE_FAMILY_D
        out_f, conv, iters = _imp_family_d(work, d::PanelData, target_cols, eff_method, r, lambda, kwargs)
        if max_gap !== nothing
            pd = d::PanelData
            for g in 1:pd.n_groups
                gidx = findall(==(g), pd.group_id)
                sidx = gidx[sortperm(@view pd.time_id[gidx])]
                for j in target_cols
                    col_mask = Vector{Bool}(isfinite.(@view work[sidx, j]))
                    col_v = out_f[sidx, j]
                    _imp_apply_edge_and_gap_mask!(col_v, col_mask, true, max_gap)
                    @inbounds for (p_i, r_i) in enumerate(sidx)
                        out_f[r_i, j] = col_v[p_i]
                    end
                end
            end
        end
    end

    # Assemble output matrix with bit-exact preservation of all originally finite cells
    out_T = Matrix{T}(undef, n_obs, n_vars)
    imputed_mask = falses(n_obs, n_vars)
    @inbounds for j in 1:n_vars, i in 1:n_obs
        if isfinite(orig_T[i, j])
            out_T[i, j] = orig_T[i, j]
        elseif (j in target_set) && isfinite(out_f[i, j])
            out_T[i, j] = T(out_f[i, j])
            imputed_mask[i, j] = true
        else
            out_T[i, j] = T(NaN)
        end
    end

    if preserve_domain
        _imp_apply_domain!(out_T, orig_T, imputed_mask, target_cols, _imp_tcode_vec(d))
    end

    out_data = _imp_rebuild(d, out_T)
    if !return_result
        return out_data
    end
    n_imp = Int[count(@view imputed_mask[:, j]) for j in 1:n_vars]
    n_rem = Int[count(i -> !isfinite(out_T[i, j]), 1:n_obs) for j in 1:n_vars]
    return ImputationResult{D,T}(out_data, orig_T, imputed_mask, n_imp, n_rem,
                                 eff_method, conv, iters)
end
