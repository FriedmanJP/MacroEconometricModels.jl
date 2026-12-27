# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — Regression discontinuity (Calonico-Cattaneo-Titiunik)
#
# References:
#   Calonico, S., Cattaneo, M. D. & Titiunik, R. (2014). Robust Nonparametric Confidence
#     Intervals for Regression-Discontinuity Designs. Econometrica 82(6), 2295–2326.
#   Calonico, S., Cattaneo, M. D., Farrell, M. H. & Titiunik, R. (2017). rdrobust:
#     Software for Regression-Discontinuity Designs. Stata Journal 17(2), 372–404.
#   Cattaneo, M. D., Idrobo, N. & Titiunik, R. (2020). A Practical Introduction to
#     Regression Discontinuity Designs. Cambridge University Press.


# =============================================================================
# Kernels
# =============================================================================

"""
    _rd_kernel(u, kernel) → T

Kernel weight at scaled distance `u = (x − c)/h`, zero outside `|u| ≤ 1`.

- `:triangular` — `1 − |u|`, the `rdrobust` default and MSE-optimal for boundary estimation
- `:epanechnikov` — `0.75(1 − u²)`
- `:uniform` — `1`
"""
@inline function _rd_kernel(u::T, kernel::Symbol) where {T<:AbstractFloat}
    au = abs(u)
    au > one(T) && return zero(T)
    if kernel === :triangular
        return one(T) - au
    elseif kernel === :epanechnikov
        return T(0.75) * (one(T) - u^2)
    else
        return one(T)
    end
end

# =============================================================================
# One-sided local polynomial pieces
# =============================================================================

"""
    _rd_side_weights(x, c, h, p, kernel, right) → (idx, W, Xd)

Observations inside the window on one side of the cutoff, their kernel weights, and the
polynomial design `[1, (x−c), …, (x−c)^p]`.

`right = true` takes `x ≥ c`, otherwise `x < c`. Returns empty arrays when the side has no
observations in the window.
"""
function _rd_side_weights(x::Vector{T}, c::T, h::T, p::Int, kernel::Symbol,
                          right::Bool) where {T<:AbstractFloat}
    idx = Int[]
    @inbounds for i in eachindex(x)
        d = x[i] - c
        inside = right ? (d >= zero(T)) : (d < zero(T))
        inside && abs(d) <= h && push!(idx, i)
    end
    m = length(idx)
    W = zeros(T, m)
    Xd = zeros(T, m, p + 1)
    @inbounds for (r, i) in enumerate(idx)
        d = x[i] - c
        W[r] = _rd_kernel(d / h, kernel)
        acc = one(T)
        for j in 0:p
            Xd[r, j + 1] = acc
            acc *= d
        end
    end
    return idx, W, Xd
end

"""
    _rd_side_linear(x, c, h, b, p, q, kernel, right, n) → (w_conv, w_bc)

Weight vectors (length `n`) making the one-sided intercept estimators **linear in `y`**:
`μ̂(c) = w_conv' y` and its bias-corrected counterpart `μ̂_bc(c) = w_bc' y`.

The conventional piece is the usual local-polynomial intercept
`e₁' Γ_p⁻¹ X_p' W_p`. Calonico, Cattaneo & Titiunik correct it by the leading bias term,
whose curvature is estimated by an order-`q = p+1` fit at the pilot bandwidth `b`:

```math
\\hat\\mu_{bc}(c) = e_1' \\Gamma_p^{-1}\\left[X_p' W_p - \\Lambda_p \\, e_{p+2}' \\Gamma_q^{-1} X_q' W_q\\right] y
```

with `Λ_p = X_p' W_p (x−c)^{p+1}`.

Writing both as explicit weights on `y` is what makes the **robust** variance exact: it is
just `w_bc' diag(σ²) w_bc`, with the sampling variability of the estimated bias already
inside `w_bc`. That is the entire point of CCT — the conventional interval is too narrow at
the MSE-optimal bandwidth precisely because it ignores that term.
"""
function _rd_side_linear(x::Vector{T}, c::T, h::T, b::T, p::Int, q::Int,
                         kernel::Symbol, right::Bool, n::Int) where {T<:AbstractFloat}
    idx_p, Wp, Xp = _rd_side_weights(x, c, h, p, kernel, right)
    n_pos_p = count(>(zero(T)), Wp)
    side_lbl = right ? "right (x >= c)" : "left (x < c)"
    n_pos_p > p + 1 || throw(ArgumentError(
        "estimate_rdd: $side_lbl side has only $n_pos_p positively-weighted observations " *
        "inside bandwidth h=$h; require > $(p + 1) for polynomial order p=$p."))
    n_distinct_p = length(unique(x[idx_p[r]] for r in eachindex(idx_p) if Wp[r] > zero(T)))
    n_distinct_p > p || throw(ArgumentError(
        "estimate_rdd: $side_lbl side has only $n_distinct_p distinct running-variable values " *
        "with positive weight inside bandwidth h=$h; require >= $(p + 1) for polynomial order p=$p."))

    Gp = Matrix{T}((Xp .* Wp)' * Xp)
    Gpi = Matrix{T}(robust_inv(Symmetric(Gp)))
    # e1' Γ_p^{-1} X_p' W_p  →  a length-m row of weights
    row_p = (Gpi[1, :]' * (Xp .* Wp)')          # 1 × m
    w_conv = zeros(T, n)
    @inbounds for (r, i) in enumerate(idx_p)
        w_conv[i] += row_p[r]
    end

    # Bias term: Λ_p = X_p' W_p (x−c)^{p+1}
    d_p = T[x[i] - c for i in idx_p]
    Lam = Matrix{T}((Xp .* Wp)') * (d_p .^ (p + 1))     # (p+1) vector
    scal = dot(Gpi[1, :], Lam)                          # e1' Γ_p^{-1} Λ_p  (a scalar)

    idx_q, Wq, Xq = _rd_side_weights(x, c, b, q, kernel, right)
    n_pos_q = count(>(zero(T)), Wq)
    n_distinct_q = n_pos_q > q + 1 ?
        length(unique(x[idx_q[r]] for r in eachindex(idx_q) if Wq[r] > zero(T))) : 0
    w_bc = copy(w_conv)
    ok = true
    if n_pos_q > q + 1 && n_distinct_q > q
        Gq = Matrix{T}((Xq .* Wq)' * Xq)
        Gqi = Matrix{T}(robust_inv(Symmetric(Gq)))
        # e_{p+2}' Γ_q^{-1} X_q' W_q  — the (p+1)-th derivative coefficient, times (p+1)!
        row_q = (Gqi[p + 2, :]' * (Xq .* Wq)')
        @inbounds for (r, i) in enumerate(idx_q)
            w_bc[i] -= scal * row_q[r]
        end
    else
        ok = false                                       # pilot window too thin
    end
    return w_conv, w_bc, ok
end

"""
    _rd_residuals(y, x, c, h, p, kernel) → Vector{T}

Signed heteroskedasticity-robust residuals from the one-sided order-`p` local-polynomial
fits inside `|x - c| <= h`. Observations outside `|x - c| <= h` receive zero.
"""
function _rd_residuals(y::Vector{T}, x::Vector{T}, c::T, h::T, p::Int,
                       kernel::Symbol) where {T<:AbstractFloat}
    n = length(y)
    res = zeros(T, n)
    for right in (false, true)
        idx, W, Xd = _rd_side_weights(x, c, h, p, kernel, right)
        count(>(zero(T)), W) > p + 1 || continue
        ys = y[idx]
        G = Matrix{T}((Xd .* W)' * Xd)
        beta = Matrix{T}(robust_inv(Symmetric(G); silent=true)) * ((Xd .* W)' * ys)
        r = ys .- Xd * beta
        @inbounds for (rr, i) in enumerate(idx)
            res[i] = r[rr]
        end
    end
    return res
end

"""
    _rd_residuals_pilot(y, x, c, h, b, p, q, kernel, e_conv) → Vector{T}

Signed residuals covering the full bias-corrected support `|x - c| <= max(h, b)` (including
the pilot annulus `h < |x - c| <= b`) using order-`q` local polynomials on each side.
Falls back per side to `e_conv` if the pilot window has too few observations.
"""
function _rd_residuals_pilot(y::Vector{T}, x::Vector{T}, c::T, h::T, b::T,
                             p::Int, q::Int, kernel::Symbol,
                             e_conv::Vector{T}) where {T<:AbstractFloat}
    n = length(y)
    h_rob = max(h, b)
    res = copy(e_conv)
    for right in (false, true)
        idx, W, Xd = _rd_side_weights(x, c, h_rob, q, kernel, right)
        count(>(zero(T)), W) > q + 1 || continue
        ys = y[idx]
        G = Matrix{T}((Xd .* W)' * Xd)
        beta = Matrix{T}(robust_inv(Symmetric(G); silent=true)) * ((Xd .* W)' * ys)
        r = ys .- Xd * beta
        @inbounds for (rr, i) in enumerate(idx)
            res[i] = r[rr]
        end
    end
    return res
end

"""
    _rd_sigma2(y, x, c, h, p, kernel) → Vector{T}

Heteroskedasticity-robust squared residuals `σ̂²_i` from one-sided order-`p`
local-polynomial fits at bandwidth `h`.
"""
function _rd_sigma2(y::Vector{T}, x::Vector{T}, c::T, h::T, p::Int,
                    kernel::Symbol) where {T<:AbstractFloat}
    _rd_residuals(y, x, c, h, p, kernel) .^ 2
end

# =============================================================================
# Bandwidth selection
# =============================================================================

# Exact boundary kernel moments ν_j = ∫_0^1 u^j K(u) du and ψ_j = ∫_0^1 u^j K(u)^2 du
# for one-sided local polynomial RD estimation (Imbens & Kalyanaraman 2012; CCT 2014).
function _rd_kernel_moments(j::Int, kernel::Symbol, ::Type{T}) where {T<:AbstractFloat}
    if kernel === :triangular
        nu = one(T) / (T(j + 1) * T(j + 2))
        psi = T(2) / (T(j + 1) * T(j + 2) * T(j + 3))
        return nu, psi
    elseif kernel === :epanechnikov
        nu = T(3) / (T(2) * T(j + 1) * T(j + 3))
        psi = T(9) / (T(2) * T(j + 1) * T(j + 3) * T(j + 5))
        return nu, psi
    else  # :uniform
        nu = one(T) / T(j + 1)
        return nu, nu
    end
end

# Exact CCT (2014) boundary bias constant B_K(p, nu) = e_{nu+1}' Γ_p^{-1} Λ_p and
# variance constant V_K(p, nu) = e_{nu+1}' Γ_p^{-1} Ψ_p Γ_p^{-1} e_{nu+1}.
function _rd_kernel_constants(p::Int, nu_ord::Int, kernel::Symbol, ::Type{T}) where {T<:AbstractFloat}
    m = p + 1
    Gamma = Matrix{T}(undef, m, m)
    Psi = Matrix{T}(undef, m, m)
    Lam = Vector{T}(undef, m)
    for r in 1:m, s in 1:m
        nu, psi = _rd_kernel_moments(r + s - 2, kernel, T)
        Gamma[r, s] = nu
        Psi[r, s] = psi
    end
    for r in 1:m
        nu, _ = _rd_kernel_moments(p + r, kernel, T)
        Lam[r] = nu
    end
    Ginv = Matrix{T}(robust_inv(Symmetric(Gamma); silent=true))
    e_row = Ginv[nu_ord + 1, :]
    Bk = dot(e_row, Lam)
    Vk = dot(e_row, Psi * e_row)
    return Bk, max(Vk, eps(T))
end

"""
    _rd_bandwidth(y, x, c, p, kernel) → (h, b)

Kernel-specific MSE-optimal bandwidth and bias-estimation pilot via the
Calonico-Cattaneo-Titiunik (2014) / Imbens-Kalyanaraman (2012) plug-in rule.

Fits separate global order-`(p + 2)` polynomials on the left (`x < c`) and right (`x >= c`)
sides of the cutoff to estimate the `(p + 1)`-th and `(p + 2)`-th derivative curvature
terms, regularization variances, and separate side conditional variances `σ²_- + σ²_+`
near the cutoff (completely invariant to the treatment jump `τ`). Combines them with exact
kernel-specific boundary constants `(B_K, V_K)` for `:triangular`, `:epanechnikov`, or
`:uniform`.
"""
function _rd_bandwidth(y::Vector{T}, x::Vector{T}, c::T, p::Int,
                       kernel::Symbol) where {T<:AbstractFloat}
    n = length(y)
    d = x .- c
    left = d .< zero(T)
    right = .!left
    range_l = maximum(abs, d[left]; init=zero(T))
    range_r = maximum(abs, d[right]; init=zero(T))
    span = max(min(range_l, range_r), T(1e-8))
    near_rad = max(span / T(4), T(1e-8))

    # Separate left/right order-(p+2) scaled global polynomial pre-fits:
    # strictly invariant to any treatment jump τ at x = c and well-conditioned at any x-scale.
    function side_prefit(mask, order)
        idx = findall(mask)
        m = length(idx)
        dm = d[idx]
        ym = y[idx]
        near_loc = abs.(dm) .<= near_rad
        v_raw = count(near_loc) > 2 ? Statistics.var(ym[near_loc]) :
                (m > 1 ? Statistics.var(ym) : zero(T))
        if m <= order + 2
            return zero(T), zero(T), max(v_raw, T(1e-12)), zero(T), zero(T)
        end
        u = dm ./ span
        Xg = Matrix{T}(undef, m, order + 1)
        @inbounds for i in 1:m
            acc = one(T)
            ui = u[i]
            for j in 0:order
                Xg[i, j + 1] = acc
                acc *= ui
            end
        end
        Ginv = Matrix{T}(robust_inv(Symmetric(Matrix{T}(Xg' * Xg)); silent=true))
        bg = Ginv * (Xg' * ym)
        r = ym .- Xg * bg
        # Residual variance near the cutoff (uncontaminated by jump τ or local slope)
        v_side = if count(near_loc) > order + 2
            sum(abs2, @view r[near_loc]) / T(count(near_loc))
        else
            sum(abs2, r) / T(max(m - (order + 1), 1))
        end
        v_side = max(v_side, zero(T))
        s2_glob = max(sum(abs2, r) / T(max(m - (order + 1), 1)), zero(T))
        # Rescale polynomial coefficients back to unscaled d = x - c units
        c_p1 = bg[p + 2] / span^(p + 1)
        c_p2 = bg[p + 3] / span^(p + 2)
        var_p1 = s2_glob * max(Ginv[p + 2, p + 2], zero(T)) / span^(2 * (p + 1))
        var_p2 = s2_glob * max(Ginv[p + 3, p + 3], zero(T)) / span^(2 * (p + 2))
        return c_p1, c_p2, v_side, var_p1, var_p2
    end

    c1_l, c2_l, v_l, vp1_l, vp2_l = side_prefit(left, p + 2)
    c1_r, c2_r, v_r, vp1_r, vp2_r = side_prefit(right, p + 2)

    near = abs.(d) .<= near_rad
    f_hat = max(count(near) / (T(n) * T(2) * near_rad), floatmin(T))
    v_sum = v_l + v_r

    # Main MSE-optimal bandwidth h for ν = 0 (IK 2012 / CCT 2014):
    # MSE(h) = V_h / (n h) + h^{2(p+1)} B2_h  ⇒  h = (V_h / (2(p+1) n B2_h))^{1/(2p+3)}
    # (for p = 1 this gives exact IK constants C_tri = 3.4375, C_epan = 3.200, C_unif = 2.702).
    Bk_h, Vk_h = _rd_kernel_constants(p, 0, kernel, T)
    sgn_p1 = isodd(p + 1) ? -one(T) : one(T)
    curv_diff = c1_r - sgn_p1 * c1_l
    reg_h = max(vp1_l + vp1_r, zero(T))
    V_h = Vk_h * v_sum / f_hat
    B2_h = Bk_h^2 * (curv_diff^2 + reg_h)
    h = if v_sum > zero(T) && B2_h > zero(T)
        (V_h / (T(2 * (p + 1)) * T(n) * B2_h))^(one(T) / T(2 * p + 3))
    else
        span / T(2)
    end
    h = clamp(h, span / T(50), span)

    # Pilot MSE-optimal bandwidth b for ν = q = p + 1 derivative using order q = p + 1:
    # MSE(b) = V_b / (n b^{2p+3}) + b^2 B2_b  ⇒  b = ((2p+3) V_b / (2 n B2_b))^{1/(2p+5)}
    q = p + 1
    Bk_b, Vk_b = _rd_kernel_constants(q, q, kernel, T)
    sgn_p2 = isodd(p + 2) ? -one(T) : one(T)
    curv3_diff = c2_r - sgn_p2 * c2_l
    reg_b = max(vp2_l + vp2_r, zero(T))
    V_b = Vk_b * v_sum / f_hat
    B2_b = Bk_b^2 * (curv3_diff^2 + reg_b)
    bpilot = if v_sum > zero(T) && B2_b > zero(T)
        (T(2 * p + 3) * V_b / (T(2) * T(n) * B2_b))^(one(T) / T(2 * p + 5))
    else
        max(h, span / T(2))
    end
    bpilot = clamp(bpilot, h, span)
    return h, bpilot
end

# =============================================================================
# Result type
# =============================================================================

"""
    RDDResult{T}

Regression-discontinuity estimate (Calonico, Cattaneo & Titiunik 2014).

Three estimates are reported, and the difference between them is the point of the method:

| Name | Estimate | Standard error |
|---|---|---|
| conventional | local polynomial of order `p` at `h` | its own variance |
| bias-corrected | conventional minus the estimated leading bias | conventional SE |
| **robust** | bias-corrected | variance that also accounts for estimating the bias |

The conventional interval under-covers at the MSE-optimal bandwidth, because that bandwidth
is deliberately large enough for the bias to matter. **Report the robust interval.**

# Fields
- `tau_conventional::T`: conventional local-polynomial jump estimate
- `tau_bias_corrected::T`: bias-corrected jump estimate
- `se_conventional::T`: conventional standard error
- `se_robust::T`: robust bias-corrected standard error
- `ci_conventional::Tuple{T,T}`: conventional `(lower, upper)` confidence interval at `level`
- `ci_robust::Tuple{T,T}`: robust `(lower, upper)` confidence interval at `level`
- `pvalue_robust::T`: two-sided robust p-value
- `z_robust::T`: robust z-statistic
- `h::T`: main local-polynomial bandwidth
- `b::T`: pilot bandwidth for bias estimation
- `n_left::Int`: effective observations inside the window below the cutoff
- `n_right::Int`: effective observations inside the window at or above the cutoff
- `cutoff::T`: running-variable threshold
- `p::Int`: local polynomial order
- `kernel::Symbol`: kernel function (`:triangular`, `:epanechnikov`, or `:uniform`)
- `level::T`: confidence level
- `design::Symbol`: RDD design (`:sharp` or `:fuzzy`)
- `first_stage::Union{Nothing,T}`: treatment jump for a fuzzy design (`nothing` when sharp)
"""
struct RDDResult{T<:AbstractFloat} <: AbstractFrequentistResult
    tau_conventional::T
    tau_bias_corrected::T
    se_conventional::T
    se_robust::T
    ci_conventional::Tuple{T,T}
    ci_robust::Tuple{T,T}
    pvalue_robust::T
    z_robust::T
    h::T
    b::T
    n_left::Int
    n_right::Int
    cutoff::T
    p::Int
    kernel::Symbol
    level::T
    design::Symbol
    first_stage::Union{Nothing,T}
end

# =============================================================================
# Estimation
# =============================================================================

"""
    estimate_rdd(y, running; cutoff=0.0, fuzzy=nothing, kernel=:triangular, p=1,
                 h=nothing, b=nothing, conf_level=DEFAULT_CI_MICRO) -> RDDResult

Sharp or fuzzy regression discontinuity by local polynomial regression, with
Calonico-Cattaneo-Titiunik (2014) robust bias-corrected inference.

Units just above and just below a cutoff in a **running variable** are comparable, so the
jump in the conditional mean of the outcome at that cutoff identifies a local treatment
effect. The estimator fits a weighted polynomial on each side and takes the difference of
the two intercepts.

Passing `fuzzy` (a treatment indicator that only *jumps* in probability at the cutoff rather
than switching deterministically) gives the **fuzzy** design: the estimate is the local Wald
ratio, the outcome jump divided by the treatment jump.

# Arguments
- `y::AbstractVector` — outcome
- `running::AbstractVector` — running (forcing) variable

# Keyword Arguments
- `cutoff::Real = 0.0` — threshold in the running variable
- `fuzzy` — treatment indicator for a fuzzy design; `nothing` for sharp
- `kernel::Symbol = :triangular` — `:triangular`, `:epanechnikov`, or `:uniform`
- `p::Int = 1` — polynomial order (1 = local linear, the standard choice)
- `h`, `b` — main and pilot bandwidths; omit for the MSE-optimal plug-in
- `conf_level::Real=DEFAULT_CI_MICRO` — confidence level (default `0.90`)

# Returns
An [`RDDResult`](@ref). **Use `ci_robust`**, not `ci_conventional` — see the type's docstring.

# Examples
```julia
rd = estimate_rdd(y, x; cutoff=0.0)
report(rd)
rd.ci_robust
```

# References
- Calonico, S., Cattaneo, M. D., & Titiunik, R. (2014). Robust Nonparametric Confidence
  Intervals for Regression-Discontinuity Designs. *Econometrica*, 82(6), 2295–2326.
"""
function estimate_rdd(y::AbstractVector{T}, running::AbstractVector{T};
                      cutoff::Real=zero(T),
                      fuzzy::Union{Nothing,AbstractVector}=nothing,
                      kernel::Symbol=:triangular, p::Int=1,
                      h::Union{Nothing,Real}=nothing,
                      b::Union{Nothing,Real}=nothing,
                      conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _validate_data(y, "y")
    _validate_data(running, "running")
    n = length(y)
    length(running) == n || throw(ArgumentError("running must have length $n"))
    kernel in (:triangular, :epanechnikov, :uniform) ||
        throw(ArgumentError("kernel must be :triangular, :epanechnikov, or :uniform; got :$kernel"))
    p >= 1 || throw(ArgumentError("p must be >= 1, got $p"))
    lv = _validate_conf_level(conf_level)
    if fuzzy !== nothing
        length(fuzzy) == n || throw(ArgumentError("fuzzy must have length $n"))
    end

    yv = Vector{T}(y)
    xv = Vector{T}(running)
    c = T(cutoff)
    q = p + 1

    any(xv .< c) || throw(ArgumentError("no observations below the cutoff $cutoff"))
    any(xv .>= c) || throw(ArgumentError("no observations at or above the cutoff $cutoff"))

    h_use, b_auto = _rd_bandwidth(yv, xv, c, p, kernel)
    h_use = h === nothing ? h_use : T(h)
    b_use = b === nothing ? max(b_auto, h_use) : T(b)
    (isfinite(h_use) && h_use > 0) || throw(ArgumentError("bandwidth h must be finite and positive"))
    (isfinite(b_use) && b_use > 0) || throw(ArgumentError("pilot bandwidth b must be finite and positive"))

    # Linear-in-y weights for each side, conventional and bias-corrected.
    wl_c, wl_bc, okl = _rd_side_linear(xv, c, h_use, b_use, p, q, kernel, false, n)
    wr_c, wr_bc, okr = _rd_side_linear(xv, c, h_use, b_use, p, q, kernel, true, n)
    (okl && okr) || @warn "estimate_rdd: the pilot window contains too few observations " *
                          "for the bias estimate on at least one side; the bias-corrected " *
                          "and robust results fall back to the conventional ones."

    w_conv = wr_c .- wl_c
    w_bc = wr_bc .- wl_bc

    # Signed residuals: order-p over |x-c| <= h for conventional, and order-q over full
    # pilot window |x-c| <= max(h, b) (including the outer annulus h < |x-c| <= b) for robust.
    ey_conv = _rd_residuals(yv, xv, c, h_use, p, kernel)
    ey_rob = (okl && okr) ? _rd_residuals_pilot(yv, xv, c, h_use, b_use, p, q, kernel, ey_conv) : ey_conv
    tau_conv = dot(w_conv, yv)
    tau_bc = dot(w_bc, yv)
    var_conv = sum(w_conv .^ 2 .* (ey_conv .^ 2))
    var_rob = sum(w_bc .^ 2 .* (ey_rob .^ 2))

    first_stage = nothing
    if fuzzy !== nothing
        dv = Vector{T}(fuzzy)
        _validate_data(dv, "fuzzy")
        fs_conv = dot(w_conv, dv)
        fs_bc = dot(w_bc, dv)
        abs(fs_conv) > T(1e-10) || throw(ArgumentError(
            "fuzzy RDD: the conventional treatment jump at the cutoff is numerically zero " *
            "($fs_conv); the local Wald ratio is not identified."))
        abs(fs_bc) > T(1e-10) || throw(ArgumentError(
            "fuzzy RDD: the bias-corrected treatment jump at the cutoff is numerically zero " *
            "($fs_bc); the local Wald ratio is not identified."))
        # Exact HC0 delta-method variance on the local Wald ratio using signed residuals:
        # Var(τ̂) = Σ_i w_i² (e_{y,i} - τ̂ e_{d,i})² / fs²  (preserves true Cov(e_y, e_d) sign
        # and is guaranteed non-negative).
        ed_conv = _rd_residuals(dv, xv, c, h_use, p, kernel)
        ed_rob = (okl && okr) ? _rd_residuals_pilot(dv, xv, c, h_use, b_use, p, q, kernel, ed_conv) : ed_conv

        ratio_c = tau_conv / fs_conv
        var_conv = sum(w_conv .^ 2 .* (ey_conv .- ratio_c .* ed_conv) .^ 2) / fs_conv^2

        ratio_r = tau_bc / fs_bc
        var_rob = sum(w_bc .^ 2 .* (ey_rob .- ratio_r .* ed_rob) .^ 2) / fs_bc^2

        first_stage = fs_bc
        tau_conv = ratio_c
        tau_bc = ratio_r
    end

    se_conv = sqrt(max(var_conv, zero(T)))
    se_rob = sqrt(max(var_rob, zero(T)))
    z = Distributions.quantile(Distributions.Normal(), (one(T) + T(lv)) / 2)
    ci_c = (tau_conv - z * se_conv, tau_conv + z * se_conv)
    ci_r = (tau_bc - z * se_rob, tau_bc + z * se_rob)
    zstat = se_rob > zero(T) ? tau_bc / se_rob : T(NaN)
    pval = se_rob > zero(T) ?
           2 * (one(T) - Distributions.cdf(Distributions.Normal(), abs(zstat))) : T(NaN)

    nl = count(i -> xv[i] < c && _rd_kernel((xv[i] - c) / h_use, kernel) > zero(T), 1:n)
    nr = count(i -> xv[i] >= c && _rd_kernel((xv[i] - c) / h_use, kernel) > zero(T), 1:n)

    return RDDResult{T}(tau_conv, tau_bc, se_conv, se_rob, ci_c, ci_r, pval, zstat,
                        h_use, b_use, nl, nr, c, p, kernel, T(lv),
                        fuzzy === nothing ? :sharp : :fuzzy, first_stage)
end

function estimate_rdd(y::AbstractVector, running::AbstractVector; kwargs...)
    estimate_rdd(Float64.(y), Float64.(running); kwargs...)
end

"""Confidence intervals (`2 × 2`, rows: conventional, robust bias-corrected) for RDDResult."""
function StatsAPI.confint(r::RDDResult{T}; level::Real=default_ci_level(r)) where {T}
    lv = _validate_conf_level(level)
    if isapprox(lv, Float64(r.level); atol=1e-12)
        return T[r.ci_conventional[1] r.ci_conventional[2];
                 r.ci_robust[1]       r.ci_robust[2]]
    end
    z = T(_conf_z(lv))
    est = T[r.tau_conventional, r.tau_bias_corrected]
    se = T[r.se_conventional, r.se_robust]
    return hcat(est .- z .* se, est .+ z .* se)
end

# =============================================================================
# Display
# =============================================================================

function Base.show(io::IO, r::RDDResult{T}) where {T}
    print(io, "RDDResult{$T}: $(r.design) RD, tau=$(_fmt(r.tau_bias_corrected; digits=4)), ",
              "robust SE=$(_fmt(r.se_robust; digits=4)), h=$(_fmt(r.h; digits=4))")
end

"""
    report(r::RDDResult; conf_level=default_ci_level(r))
    report(io::IO, r::RDDResult; conf_level=default_ci_level(r))

Print the conventional and robust bias-corrected estimates side by side, with the
bandwidths and effective sample sizes.

# Keyword Arguments
- `conf_level::Real=default_ci_level(r)`: confidence level in `(0, 1)` for reported intervals.
"""
function report(io::IO, r::RDDResult{T}; conf_level::Real=default_ci_level(r)) where {T}
    lv = _validate_conf_level(conf_level)
    rows = ["Design" => string(r.design),
            "Cutoff" => _fmt(r.cutoff; digits=4),
            "Polynomial order" => string(r.p),
            "Kernel" => string(r.kernel),
            "Bandwidth h" => _fmt(r.h; digits=5),
            "Pilot bandwidth b" => _fmt(r.b; digits=5),
            "Eff. obs (left)" => string(r.n_left),
            "Eff. obs (right)" => string(r.n_right)]
    r.first_stage === nothing ||
        push!(rows, "First-stage jump" => _fmt(r.first_stage; digits=5))
    _show_spec_table(io, "Regression Discontinuity (Calonico-Cattaneo-Titiunik)", rows)
    _coef_table(io, "RD treatment effect",
                ["Conventional", "Robust (bias-corrected)"],
                T[r.tau_conventional, r.tau_bias_corrected],
                T[r.se_conventional, r.se_robust];
                dist=:z, level=lv)
    return nothing
end
report(r::RDDResult; conf_level::Real=default_ci_level(r)) = report(stdout, r; conf_level=conf_level)
