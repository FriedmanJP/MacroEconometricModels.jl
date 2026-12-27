# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Binscatter (PLT-23): quantile-binned semi-linear conditional expectation estimator
(Cattaneo, Crump, Farrell & Feng 2024, *AER*), supporting additive linear controls
and within-group demeaning. Added as `view=:binscatter` to the TimeSeriesData /
PanelData / CrossSectionData `plot_result` methods, all routing through the shared
`_plot_binscatter` assembler here (plotrule A5). No renderer is defined here (plotrule A1).
"""

# =============================================================================
# Binscatter (Cattaneo et al. 2024 semi-linear estimator)
# =============================================================================

"""
    _binscatter_compute(xvec, yvec; n_bins=20, controls=nothing, group_id=nothing,
                        demean=:none)
        -> (; xbar, ybar, slope, x_plot, y_plot, n_used)

Bin-and-fit core implementing Cattaneo, Crump, Farrell & Feng (2024) semi-linear
covariate-adjusted binscatter:

    y_i = Σ_{b=1}^{k} 1{x_i ∈ B_b} γ_b + W_i' δ + ε_i

Drops rows non-finite in `x`, `y`, or any control column; optionally within-group
demeans (`demean=:within`, requires `group_id`); partitions observations into `n_bins`
equal-count quantile bins on the **un-residualized** `x`; estimates `(γ, δ)` jointly
by OLS (via within-bin demeaning FWL); and evaluates the binned conditional expectation
at the control sample mean `W̄`: `ybar[b] = γ̂_b + W̄'δ̂`.

`slope` is the multivariate OLS coefficient on `x` in `y ~ 1 + x + W` (for subtitle
reporting); `x_plot` is the un-residualized `x` and `y_plot = y - (W - W̄)'δ̂` is the
covariate-adjusted outcome aligned with `(xbar, ybar)`.
"""
function _binscatter_compute(xvec::AbstractVector, yvec::AbstractVector;
                             n_bins::Int=20,
                             controls::Union{AbstractMatrix,Nothing}=nothing,
                             group_id::Union{AbstractVector,Nothing}=nothing,
                             demean::Symbol=:none)
    n_bins >= 1 || throw(ArgumentError("n_bins must be ≥ 1, got $n_bins"))
    x0 = Float64[Float64(v) for v in xvec]
    y0 = Float64[Float64(v) for v in yvec]
    n = length(x0)
    C = controls === nothing ? nothing : Float64.(Matrix(controls))

    # Finite mask across x, y and all control columns.
    mask = trues(n)
    for i in 1:n
        (isfinite(x0[i]) && isfinite(y0[i])) || (mask[i] = false; continue)
        if C !== nothing
            @inbounds for k in 1:size(C, 2)
                isfinite(C[i, k]) || (mask[i] = false; break)
            end
        end
    end
    xs = x0[mask]; ys = y0[mask]
    Cs = C === nothing ? nothing : C[mask, :]
    gs = group_id === nothing ? nothing : Int[Int(g) for g in group_id[mask]]
    m = length(xs)
    m >= 2 || throw(ArgumentError("binscatter needs ≥ 2 complete observations, got $m"))

    # Within-group demeaning of x, y and controls (panel :within).
    if demean === :within
        gs === nothing && throw(ArgumentError("demean=:within needs group_id"))
        xs = _bs_within_demean(xs, gs); ys = _bs_within_demean(ys, gs)
        if Cs !== nothing
            for k in 1:size(Cs, 2)
                Cs[:, k] = _bs_within_demean(Cs[:, k], gs)
            end
        end
    end

    # Multivariate linear slope of y on x controlling for Cs (exact FWL == OLS coef on x)
    if Cs === nothing
        xm = sum(xs) / m; ym = sum(ys) / m
        xr = xs .- xm; yr = ys .- ym
    else
        xr = _fwl_residualize(xs, Cs); yr = _fwl_residualize(ys, Cs)
    end
    sxx = sum(abs2, xr)
    slope = sxx > 0 ? sum(xr .* yr) / sxx : NaN

    # Equal-count quantile bins on the ORIGINAL (un-residualized) xs
    perm = sortperm(xs)
    k = min(n_bins, m)
    bin_ranges = UnitRange{Int}[]
    for b in 1:k
        lo = floor(Int, (b - 1) * m / k) + 1
        hi = floor(Int, b * m / k)
        hi < lo && continue
        push!(bin_ranges, lo:hi)
    end
    nb = length(bin_ranges)
    xbar = Vector{Float64}(undef, nb)
    ybar = Vector{Float64}(undef, nb)

    if Cs === nothing
        @inbounds for (b, rng_b) in enumerate(bin_ranges)
            idxb = @view perm[rng_b]
            xbar[b] = sum(@view xs[idxb]) / length(idxb)
            ybar[b] = sum(@view ys[idxb]) / length(idxb)
        end
        x_plot = copy(xs)
        y_plot = copy(ys)
    else
        # Cattaneo et al. (2024) semi-linear estimator: y = B(x)γ + Wδ + ε.
        # Partial out bin indicators B(x) by exact within-bin demeaning to solve for δ̂,
        # then compute γ̂_b + W̄'δ̂ = ȳ_b - (W̄_b - W̄)'δ̂.
        p = size(Cs, 2)
        Wbar_all = vec(sum(Cs; dims=1)) ./ m
        y_tilde = Vector{Float64}(undef, m)
        W_tilde = Matrix{Float64}(undef, m, p)
        y_bin_means = Vector{Float64}(undef, nb)
        W_bin_means = Matrix{Float64}(undef, nb, p)
        @inbounds for (b, rng_b) in enumerate(bin_ranges)
            idxb = @view perm[rng_b]
            len_b = length(idxb)
            xb = sum(@view xs[idxb]) / len_b
            yb = sum(@view ys[idxb]) / len_b
            xbar[b] = xb
            y_bin_means[b] = yb
            for c in 1:p
                wb = sum(@view Cs[idxb, c]) / len_b
                W_bin_means[b, c] = wb
                for i in idxb
                    W_tilde[i, c] = Cs[i, c] - wb
                end
            end
            for i in idxb
                y_tilde[i] = ys[i] - yb
            end
        end
        WtW = Matrix{Float64}(W_tilde' * W_tilde)
        delta_hat = if maximum(abs, WtW) > 0.0
            Matrix{Float64}(robust_inv(Symmetric(WtW); silent=true)) * (W_tilde' * y_tilde)
        else
            zeros(Float64, p)
        end
        @inbounds for b in 1:nb
            adj = 0.0
            for c in 1:p
                adj += (W_bin_means[b, c] - Wbar_all[c]) * delta_hat[c]
            end
            ybar[b] = y_bin_means[b] - adj
        end
        x_plot = copy(xs)
        y_plot = Vector{Float64}(undef, m)
        @inbounds for i in 1:m
            adj = 0.0
            for c in 1:p
                adj += (Cs[i, c] - Wbar_all[c]) * delta_hat[c]
            end
            y_plot[i] = ys[i] - adj
        end
    end
    (; xbar, ybar, slope, x_plot, y_plot, n_used=m)
end

# Semi-linear polynomial fit overlay: fits y ~ 1 + x + ... + x^degree + W jointly and
# evaluates at W = W̄ across extrema(x), consistent with Cattaneo et al. (2024).
function _bs_adjusted_fit_line(x::AbstractVector, y::AbstractVector,
                               controls::Union{AbstractMatrix,Nothing};
                               degree::Int=1, color::String=_PLOT_ALERT,
                               dash::String="", n_seg::Int=60)
    controls === nothing && return _ols_fit_line(x, y; degree=degree, color=color,
                                                 dash=dash, n_seg=n_seg)
    n = length(x)
    p = size(controls, 2)
    mask = trues(n)
    for i in 1:n
        (isfinite(x[i]) && isfinite(y[i])) || (mask[i] = false; continue)
        @inbounds for c in 1:p
            isfinite(controls[i, c]) || (mask[i] = false; break)
        end
    end
    xv = Float64[Float64(x[i]) for i in 1:n if mask[i]]
    yv = Float64[Float64(y[i]) for i in 1:n if mask[i]]
    Wv = Float64.(controls[mask, :])
    m = length(xv)
    m < degree + p + 2 && return _ols_fit_line(xv, yv; degree=degree, color=color,
                                               dash=dash, n_seg=n_seg)
    Wbar = vec(sum(Wv; dims=1)) ./ m
    X = Matrix{Float64}(undef, m, degree + 1 + p)
    X[:, 1] .= 1.0
    for d in 1:degree
        @views X[:, d + 1] .= xv .^ d
    end
    @views X[:, (degree + 2):end] .= Wv .- Wbar'
    beta = Matrix{Float64}(robust_inv(Symmetric(Matrix{Float64}(X' * X)); silent=true)) * (X' * yv)
    xmn, xmx = extrema(xv)
    xmn == xmx && return "[]"
    fitval(xx) = sum(beta[d + 1] * xx^d for d in 0:degree)
    seg(a, b) = "{\"x1\":$(_json(a)),\"y1\":$(_json(fitval(a)))," *
                "\"x2\":$(_json(b)),\"y2\":$(_json(fitval(b)))," *
                "\"color\":$(_json(color)),\"dash\":$(_json(dash))}"
    parts = String[]
    if degree == 1
        push!(parts, seg(xmn, xmx))
    else
        xs_grid = range(xmn, xmx; length=n_seg + 1)
        for s in 1:n_seg
            push!(parts, seg(xs_grid[s], xs_grid[s + 1]))
        end
    end
    "[" * join(parts, ",") * "]"
end

# Subtract per-group means from `v` (parallel to `g`).
function _bs_within_demean(v::AbstractVector, g::Vector{Int})
    acc = Dict{Int,Tuple{Float64,Int}}()
    for i in eachindex(v)
        s, c = get(acc, g[i], (0.0, 0))
        acc[g[i]] = (s + v[i], c + 1)
    end
    means = Dict(k => s / c for (k, (s, c)) in acc)
    Float64[v[i] - means[g[i]] for i in eachindex(v)]
end

"""
    _plot_binscatter(data, varnames, x, y; n_bins=0, controls=nothing, fit=:auto,
                     demean=:none, group_id=nothing, title="", ncols=0, save_path=nothing)

Assemble the binscatter panel from a `data` matrix + `varnames`. `x`/`y` are required
variable selectors (String or Int, plotrule C3); `controls` a vector of selectors for
Cattaneo et al. (2024) semi-linear covariate adjustment; `fit` ∈ `:linear/:quadratic/:none`
(`:auto`/`:ols` ⇒ `:linear`).
"""
function _plot_binscatter(data::AbstractMatrix, varnames::Vector{String}, x, y;
                          n_bins::Int=0,
                          controls::Union{AbstractVector,Nothing}=nothing,
                          fit::Symbol=:auto, demean::Symbol=:none,
                          group_id::Union{AbstractVector,Nothing}=nothing,
                          title::String="", ncols::Int=0,
                          save_path::Union{AbstractString,Nothing}=nothing)
    (x === nothing || y === nothing) &&
        throw(ArgumentError("binscatter requires both x and y variable selectors"))
    fitn = fit === :auto || fit === :ols ? :linear : fit
    fitn in (:linear, :quadratic, :none) || throw(ArgumentError(
        "fit must be :linear, :quadratic or :none, got :$fit"))
    demean in (:none, :within) || throw(ArgumentError(
        "demean must be :none or :within for binscatter, got :$demean"))

    ix = _resolve_var(x, varnames); iy = _resolve_var(y, varnames)
    cidx = controls === nothing ? Int[] : Int[_resolve_var(c, varnames) for c in controls]
    Cm = isempty(cidx) ? nothing : data[:, cidx]

    nb = n_bins > 0 ? n_bins : 20
    res = _binscatter_compute(data[:, ix], data[:, iy];
                              n_bins=nb, controls=Cm, group_id=group_id, demean=demean)

    id = _next_plot_id("bins")
    data_json = _xy_scatter_json(res.xbar, res.ybar; group=varnames[iy])
    groups_json = _series_json([varnames[iy]], [_PLOT_SERIES[1]])
    overlays = if fitn === :none
        "[]"
    else
        if demean === :none
            _bs_adjusted_fit_line(data[:, ix], data[:, iy], Cm;
                                  degree=(fitn === :quadratic ? 2 : 1), color=_PLOT_ALERT)
        else
            _ols_fit_line(res.x_plot, res.y_plot;
                          degree=(fitn === :quadratic ? 2 : 1), color=_PLOT_ALERT)
        end
    end
    js = _render_scatter_js(id, data_json, groups_json;
                            line_overlays_json=overlays,
                            xlabel=varnames[ix], ylabel=varnames[iy])

    parts = String["$(length(res.xbar)) bins"]
    isempty(cidx) || push!(parts, "controls: " * join([varnames[c] for c in cidx], ", "))
    demean === :within && push!(parts, "within-group")
    fitn === :none || push!(parts, "slope=$(_fmt(res.slope))")
    ptitle = "$(varnames[iy]) vs $(varnames[ix]) — " * join(parts, "; ")

    isempty(title) && (title = "Binscatter")
    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=title, ncols=ncols, profile=:cross_section)
    save_path !== nothing && save_plot(p, save_path)
    p
end
