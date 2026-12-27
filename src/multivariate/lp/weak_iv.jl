# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Weak-instrument-robust inference for LP-IV (T245 / #344).

External instruments for macro shocks — narrative series, high-frequency surprises — are
routinely weak, which invalidates the horizon-wise 2SLS confidence bands `irf(::LPIVModel)`
reports. Two tools address this:

- [`montiel_olea_pflueger_f`](@ref) — the effective first-stage `F`, the correct weak-
  instrument diagnostic under heteroskedasticity and autocorrelation
- [`lp_iv_ar_band`](@ref) — an Anderson-Rubin confidence set at every horizon, computed
  with HAR covariance whose lag length scales with the horizon, and therefore valid no
  matter how weak the instrument is

References:
- Montiel Olea, J. L. & Pflueger, C. (2013). A Robust Test for Weak Instruments.
  *Journal of Business & Economic Statistics*, 31(3), 358-369.
- Andrews, I., Stock, J. H. & Sun, L. (2019). Weak Instruments in Instrumental Variables
  Regression: Theory and Practice. *Annual Review of Economics*, 11, 727-753.
- Stock, J. H. & Watson, M. W. (2018). Identification and Estimation of Dynamic Causal
  Effects in Macroeconomics Using External Instruments. *Economic Journal*, 128, 917-948.
"""


# =============================================================================
# Montiel Olea-Pflueger effective F
# =============================================================================

"""
Montiel Olea-Pflueger **simplified** (nuisance-parameter-free) critical values for the
effective `F`, by worst-case relative bias of 2SLS, as tabulated in Andrews, Stock & Sun
(2019, Table 1). These are conservative upper bounds: the exact MOP critical values depend
on the estimated covariance structure and are weakly smaller.
"""
const _MOP_SIMPLIFIED_CV = Dict(0.05 => 37.42, 0.10 => 23.11, 0.20 => 15.06, 0.30 => 12.04)

"""
    MontielOleaPfluegerF{T}

Effective first-stage `F` for LP-IV.

# Fields
- `f_effective::T` — the effective `F` statistic
- `critical_value::T` — MOP simplified critical value at the requested bias target
- `tau::T` — the worst-case relative-bias target (`0.05`, `0.10`, `0.20`, `0.30`)
- `weak::Bool` — `true` when `f_effective < critical_value`
- `n_instruments::Int` — number of excluded instruments `q`
- `bandwidth::Int` — HAC lag length used for the first-stage covariance
- `f_naive::T` — the model's stored first-stage `F` at horizon 0, for comparison
"""
struct MontielOleaPfluegerF{T<:AbstractFloat}
    f_effective::T
    critical_value::T
    tau::T
    weak::Bool
    n_instruments::Int
    bandwidth::Int
    f_naive::T
end

function Base.show(io::IO, r::MontielOleaPfluegerF{T}) where {T}
    data = Any[
        "Effective F"            _fmt(r.f_effective; digits=2);
        "MOP critical value"     _fmt(r.critical_value; digits=2);
        "Worst-case bias target" "$(round(Int, 100 * r.tau))%";
        "Verdict"                r.weak ? "WEAK instruments" : "instruments adequate";
        "Excluded instruments"   r.n_instruments;
        "HAC bandwidth"          r.bandwidth;
        "First-stage F (h=0)"    _fmt(r.f_naive; digits=2)
    ]
    _pretty_table(io, data;
        title = "Montiel Olea-Pflueger Effective F",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    r.weak && println(io, "The effective F is below the critical value: 2SLS bands are " *
                          "unreliable. Use `lp_iv_ar_band(model)` for weak-instrument-" *
                          "robust bands.")
    return nothing
end

"""
    _lp_iv_horizon_pieces(model, h) -> (Y_h, endog, Z, W)

Rebuild the horizon-`h` estimation arrays — response, endogenous shock, instruments and
controls — exactly as `estimate_lp_iv` constructed them, so the weak-IV routines condition
on the same sample and the same controls the point estimates did.
"""
function _lp_iv_horizon_pieces(model::LPIVModel{T}, h::Int) where {T<:AbstractFloat}
    T_obs, nvar = size(model.Y)
    t_start, t_end = compute_horizon_bounds(T_obs, h, model.lags)
    Y_h = build_response_matrix(model.Y, h, t_start, t_end, model.response_vars)
    endog = T[model.Y[t, model.shock_var] for t in t_start:t_end]
    Z = Matrix{T}(model.instruments[t_start:t_end, :])
    W = ones(T, t_end - t_start + 1, 1 + nvar * model.lags)
    build_control_columns!(W, model.Y, t_start, t_end, model.lags, 2)
    return Y_h, endog, Z, W
end

"""
    montiel_olea_pflueger_f(model::LPIVModel; tau=0.10, bandwidth=0) -> MontielOleaPfluegerF

Montiel Olea & Pflueger (2013) **effective first-stage F** for an LP-IV model.

The classical first-stage `F` is only a valid weak-instrument diagnostic under
homoskedastic, serially uncorrelated errors — precisely what macro data violate. The
effective `F` replaces the homoskedastic scale with a HAR one:

```math
F_{\\text{eff}} = \\frac{\\tilde Y_2' P_{\\tilde Z} \\tilde Y_2}
                        {\\operatorname{tr}\\!\\big(\\hat V_{\\hat\\Pi}\\,\\tilde Z'\\tilde Z\\big)}
```

where:
- ``\\tilde Z = M_W Z`` are the excluded instruments with the LP controls partialled out
- ``\\tilde Y_2 = M_W x`` is the residualized endogenous shock
- ``\\hat V_{\\hat\\Pi}`` is the Newey-West sandwich covariance of the first-stage coefficients

Under homoskedasticity ``\\hat V_{\\hat\\Pi} = \\hat\\sigma_v^2 (\\tilde Z'\\tilde Z)^{-1}``, the
denominator collapses to ``q\\hat\\sigma_v^2`` and ``F_{\\text{eff}}`` **is** the classical
first-stage `F` — the reduction Montiel Olea and Pflueger establish.

The LP first stage is the same regression at every horizon (only the sample window
shrinks), so the effective `F` is computed once, at horizon 0.

# Keyword Arguments
- `tau::Real=0.10`: Worst-case relative bias of 2SLS to tolerate (`0.05`, `0.10`, `0.20`, or `0.30`).
- `bandwidth::Int=0`: HAC lag length (`0` selects it automatically from the data).

# Returns
[`MontielOleaPfluegerF`](@ref).
"""
function montiel_olea_pflueger_f(model::LPIVModel{T}; tau::Real=0.10,
                                 bandwidth::Int=0) where {T<:AbstractFloat}
    bandwidth >= 0 || throw(ArgumentError(
        "montiel_olea_pflueger_f: bandwidth must be non-negative, got bandwidth=$bandwidth."))
    haskey(_MOP_SIMPLIFIED_CV, Float64(tau)) || throw(ArgumentError(
        "montiel_olea_pflueger_f: tau must be one of $(sort(collect(keys(_MOP_SIMPLIFIED_CV)))), got tau=$tau — select a tabulated bias target."))

    _, endog, Z, W = _lp_iv_horizon_pieces(model, 0)
    Zt = _partial_out(Z, W)
    xt = _partial_out(endog, W)
    q = size(Z, 2)

    ZtZ = Zt' * Zt
    pi_hat = robust_inv(Symmetric(Matrix{T}(ZtZ))) * (Zt' * xt)
    resid = xt .- Zt * pi_hat

    bw = bandwidth > 0 ? bandwidth : optimal_bandwidth_andrews(resid)
    V_pi = newey_west(Matrix{T}(Zt), resid; bandwidth=bw)

    signal = dot(xt, Zt * pi_hat)                       # x̃'P_Z̃ x̃
    noise = tr(Matrix{T}(V_pi) * Matrix{T}(ZtZ))
    f_eff = noise > 0 ? T(signal / noise) : T(NaN)

    crit = T(_MOP_SIMPLIFIED_CV[Float64(tau)])
    return MontielOleaPfluegerF{T}(f_eff, crit, T(tau), isfinite(f_eff) && f_eff < crit,
                                   q, bw, model.first_stage_F[1])
end

# =============================================================================
# Horizon-wise Anderson-Rubin bands
# =============================================================================

"""
    LPIVARBand{T}

Anderson-Rubin confidence sets for the LP-IV impulse response, one per horizon and
response variable.

Because an AR set need not be an interval, the full component list is kept in `sets`;
`lower`/`upper` give the plottable envelope, carrying `±Inf` where a set is unbounded and
`NaN` where it is empty.

# Fields
- `lower::Matrix{T}` / `upper::Matrix{T}` — `(H+1) × n_resp` envelope of the AR set
- `sets::Matrix{Vector{Tuple{T,T}}}` — the connected components at each horizon/response
- `bounded::Matrix{Bool}` / `is_empty::Matrix{Bool}` — set shape flags
- `wald_lower::Matrix{T}` / `wald_upper::Matrix{T}` — the 2SLS Wald band, for comparison
- `point::Matrix{T}` — the LP-IV point estimates
- `bandwidths::Matrix{Int}` — HAC lag length used at each horizon/response (scales with `h`)
- `horizon::Int`, `level::T`, `critical_value::T`, `df1::Int`
- `response_names::Vector{String}`, `shock_name::String`
"""
struct LPIVARBand{T<:AbstractFloat}
    lower::Matrix{T}
    upper::Matrix{T}
    sets::Matrix{Vector{Tuple{T,T}}}
    bounded::Matrix{Bool}
    is_empty::Matrix{Bool}
    wald_lower::Matrix{T}
    wald_upper::Matrix{T}
    point::Matrix{T}
    bandwidths::Matrix{Int}
    horizon::Int
    level::T
    critical_value::T
    df1::Int
    response_names::Vector{String}
    shock_name::String
end

function Base.show(io::IO, b::LPIVARBand{T}) where {T}
    pct = round(Int, 100 * b.level)
    n_unb = count(!, b.bounded)
    spec = Any[
        "Shock"                 b.shock_name;
        "Horizon"               b.horizon;
        "Responses"             length(b.response_names);
        "Level"                 "$(pct)%";
        "Excluded instruments"  b.df1;
        "Critical value"        _fmt(b.critical_value);
        "Unbounded cells"       "$(n_unb) / $(length(b.bounded))"
    ]
    _pretty_table(io, spec;
        title = "LP-IV Anderson-Rubin Bands (weak-instrument robust)",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    for (j, name) in enumerate(b.response_names)
        data = Matrix{Any}(undef, b.horizon + 1, 6)
        for h in 0:b.horizon
            i = h + 1
            data[i, 1] = h
            data[i, 2] = _fmt(b.point[i, j])
            data[i, 3] = b.is_empty[i, j] ? "∅" : (isfinite(b.lower[i, j]) ? _fmt(b.lower[i, j]) : "-∞")
            data[i, 4] = b.is_empty[i, j] ? "∅" : (isfinite(b.upper[i, j]) ? _fmt(b.upper[i, j]) : "∞")
            data[i, 5] = _fmt(b.wald_lower[i, j])
            data[i, 6] = _fmt(b.wald_upper[i, j])
        end
        _pretty_table(io, data;
            title = "$(name)",
            column_labels = ["h", "IRF", "AR lo", "AR hi", "Wald lo", "Wald hi"],
            alignment = [:r, :r, :r, :r, :r, :r],
        )
    end
    n_unb > 0 && println(io, "Unbounded AR cells indicate horizons at which the " *
                             "instrument is too weak to bound the response; the Wald band " *
                             "there is over-confident.")
    return nothing
end

"""
    _ar_exact_quadratic_1d(yv, endog, W, zb, bw, crit_h) -> Vector{Tuple{T,T}}

Exact closed-form Anderson–Rubin confidence set for a single excluded instrument (`qh == 1`)
under Bartlett HAC covariance at bandwidth `bw`. Because `AR(θ) <= c` is identically the
quadratic inequality `A θ² + B θ + C <= 0`, solving it analytically eliminates finite-grid
ray truncation when `F_eff < c` (where the exact AR set is `(-∞, r₁] ∪ [r₂, +∞)` or `(-∞, +∞)`).
"""
function _ar_exact_quadratic_1d(yv::AbstractVector{T}, endog::AbstractVector{T},
                                W::AbstractMatrix{T}, zb::AbstractVector{T},
                                bw::Int, crit_h::T) where {T<:AbstractFloat}
    y_perp = isempty(W) ? Vector{T}(yv) : _partial_out(Vector{T}(yv), W)
    x_perp = isempty(W) ? Vector{T}(endog) : _partial_out(Vector{T}(endog), W)
    g_y = dot(zb, y_perp)
    g_x = dot(zb, x_perp)
    r_y = y_perp .- g_y .* zb
    r_x = x_perp .- g_x .* zb
    a = zb .* r_y
    b = zb .* r_x

    n_obs = length(a)
    V_aa = dot(a, a)
    V_bb = dot(b, b)
    V_ab = dot(a, b)
    for lag in 1:min(bw, n_obs - 1)
        wl = one(T) - T(lag) / T(bw + 1)
        s_aa = zero(T)
        s_bb = zero(T)
        s_ab = zero(T)
        @inbounds for t in (lag + 1):n_obs
            s_aa += a[t] * a[t - lag]
            s_bb += b[t] * b[t - lag]
            s_ab += a[t] * b[t - lag] + b[t] * a[t - lag]
        end
        V_aa += T(2) * wl * s_aa
        V_bb += T(2) * wl * s_bb
        V_ab += wl * s_ab
    end

    # Guard completely degenerate zero-residual system
    if g_x^2 <= eps(T)^2 && g_y^2 <= eps(T)^2 && V_aa <= eps(T)^2 && V_bb <= eps(T)^2
        return Tuple{T,T}[(T(-Inf), T(Inf))]
    end

    A = g_x^2 - crit_h * V_bb
    B = -T(2) * (g_x * g_y - crit_h * V_ab)
    C = g_y^2 - crit_h * V_aa
    tol_A = eps(T) * max(g_x^2, crit_h * abs(V_bb), one(T))

    if A > tol_A
        disc = B^2 - T(4) * A * C
        disc < zero(T) && return Tuple{T,T}[]
        sd = sqrt(max(disc, zero(T)))
        r1 = (-B - sd) / (T(2) * A)
        r2 = (-B + sd) / (T(2) * A)
        return Tuple{T,T}[(r1, r2)]
    elseif A < -tol_A
        disc = B^2 - T(4) * A * C
        disc <= zero(T) && return Tuple{T,T}[(T(-Inf), T(Inf))]
        sd = sqrt(disc)
        # Since A < 0, (-B + sd)/(2A) < (-B - sd)/(2A)
        r1 = (-B + sd) / (T(2) * A)
        r2 = (-B - sd) / (T(2) * A)
        return Tuple{T,T}[(T(-Inf), r1), (r2, T(Inf))]
    else
        if abs(B) <= eps(T) * max(abs(C), one(T))
            return C <= zero(T) ? Tuple{T,T}[(T(-Inf), T(Inf))] : Tuple{T,T}[]
        elseif B > zero(T)
            return Tuple{T,T}[(T(-Inf), -C / B)]
        else
            return Tuple{T,T}[(-C / B, T(Inf))]
        end
    end
end

"""
    lp_iv_ar_band(model::LPIVModel; conf_level=DEFAULT_CI_MACRO, n_grid=401, span=20,
                  bandwidth=0, responses=nothing) -> LPIVARBand

Anderson-Rubin confidence sets for the LP-IV impulse response, horizon by horizon.

At each horizon `h` and response `j`, the AR test of `H₀: θ_{h,j} = θ₀` regresses
`Y_{t+h,j} − θ₀ x_t` on the controls and instruments and tests the instruments' joint
irrelevance. Because that restriction holds under `H₀` whatever the first stage looks like,
the resulting set has correct coverage no matter how weak the instrument is.

The covariance uses **Newey-West with a lag length that scales with the horizon** —
`max(data-driven bandwidth, h+1)`, the same rule `estimate_lp_iv` applies to its own
standard errors — because the horizon-`h` LP residuals are MA(`h`) correlated by
construction. The data-driven part is taken from each cell's own LP-IV residuals, and the
bandwidth actually used is returned in `bandwidths` (`(H+1) × n_resp`).

Sets that reach the edge of the search range are reported as unbounded rather than
truncated; the search range spans `θ̂ ± span·se` around the 2SLS estimate at each cell.

# Keyword Arguments
- `conf_level::Real=DEFAULT_CI_MACRO`: Nominal coverage level (default `0.68`).
- `n_grid::Int=401`: Grid points per cell.
- `span::Real=20`: Half-width of the search range, in 2SLS standard errors.
- `bandwidth::Int=0`: Fixed HAC lag length (`0` uses `max(auto, h + 1)`).
- `responses::Union{Nothing,Vector{Int}}=nothing`: Subset of `model.response_vars` positions to compute.

# Returns
[`LPIVARBand`](@ref).
"""
function lp_iv_ar_band(model::LPIVModel{T}; conf_level::Real=DEFAULT_CI_MACRO,
                       n_grid::Int=401,
                       span::Real=20, bandwidth::Int=0,
                       responses::Union{Nothing,AbstractVector{<:Integer}}=nothing) where {T<:AbstractFloat}
    lv = _validate_conf_level(conf_level)
    n_grid >= 5 || throw(ArgumentError(
        "lp_iv_ar_band: n_grid must be at least 5, got n_grid=$n_grid — increase n_grid to ≥ 5."))
    span > 0 || throw(ArgumentError(
        "lp_iv_ar_band: span must be positive, got span=$span."))
    bandwidth >= 0 || throw(ArgumentError(
        "lp_iv_ar_band: bandwidth must be non-negative, got bandwidth=$bandwidth."))
    H = model.horizon
    n_resp_all = length(model.response_vars)
    resp_idx = responses === nothing ? collect(1:n_resp_all) : collect(Int, responses)
    all(1 .<= resp_idx .<= n_resp_all) || throw(ArgumentError(
        "lp_iv_ar_band: responses=$resp_idx contains indices outside 1:$n_resp_all — choose indices in 1:$n_resp_all."))
    nr = length(resp_idx)

    wald = irf(model; conf_level=lv)
    q = n_instruments(model)
    crit = T(quantile(Chisq(q), lv) / q)
    z = T(quantile(Normal(), (1 + lv) / 2))

    lower = Matrix{T}(undef, H + 1, nr)
    upper = Matrix{T}(undef, H + 1, nr)
    sets = Matrix{Vector{Tuple{T,T}}}(undef, H + 1, nr)
    bounded = Matrix{Bool}(undef, H + 1, nr)
    empty_f = Matrix{Bool}(undef, H + 1, nr)
    wlo = Matrix{T}(undef, H + 1, nr)
    whi = Matrix{T}(undef, H + 1, nr)
    point = Matrix{T}(undef, H + 1, nr)
    bws = Matrix{Int}(undef, H + 1, nr)

    for h in 0:H
        i = h + 1
        Y_h, endog, Z, W = _lp_iv_horizon_pieces(model, h)
        Zb, _, qh = _ar_excluded_basis(hcat(endog, W), hcat(Z, W), [1])
        # Match critical value to effective excluded-instrument rank qh (guards collinear Z)
        crit_h = qh == q ? crit : T(quantile(Chisq(qh), lv) / qh)
        Xen = reshape(endog, :, 1)
        resid_h = model.residuals[i]

        for (jj, j) in enumerate(resp_idx)
            # At h = 0 for the unit-normalized shock variable itself, Y_0[:, shock_var] === endog
            # identically, so the structural impact response is deterministically 1 without
            # grid inversion over a zero-residual auxiliary regression.
            if h == 0 && model.response_vars[j] == model.shock_var
                bws[i, jj] = bandwidth > 0 ? bandwidth : 1
                point[i, jj] = one(T)
                wlo[i, jj] = one(T)
                whi[i, jj] = one(T)
                lower[i, jj] = one(T)
                upper[i, jj] = one(T)
                sets[i, jj] = Tuple{T,T}[(one(T), one(T))]
                bounded[i, jj] = true
                empty_f[i, jj] = false
                continue
            end

            yv = Vector{T}(view(Y_h, :, j))

            # Horizon-scaled HAC lag, chosen PER RESPONSE from that equation's own LP-IV
            # residuals: the horizon-h residual is MA(h) by construction, so the h+1 floor
            # applies, and using the cell's own residuals makes a subset call agree
            # exactly with the corresponding column of a full call.
            bw_auto = optimal_bandwidth_andrews(Vector{T}(view(resid_h, :, j)))
            bw = bandwidth > 0 ? bandwidth : max(bw_auto, h + 1)
            bws[i, jj] = bw
            theta = T(wald.values[i, j])
            se = T(wald.se[i, j])
            point[i, jj] = theta
            wlo[i, jj] = theta - z * se
            whi[i, jj] = theta + z * se

            if qh == 1
                # Exact analytical quadratic AR inversion (zero finite-grid ray truncation)
                comps = _ar_exact_quadratic_1d(yv, endog, W, vec(Zb), bw, crit_h)
                if isempty(comps)
                    sets[i, jj] = Tuple{T,T}[]
                    empty_f[i, jj] = true
                    bounded[i, jj] = true
                    lower[i, jj] = T(NaN); upper[i, jj] = T(NaN)
                else
                    empty_f[i, jj] = false
                    sets[i, jj] = comps
                    bounded[i, jj] = all(t -> isfinite(t[1]) && isfinite(t[2]), comps)
                    lower[i, jj] = minimum(t[1] for t in comps)
                    upper[i, jj] = maximum(t[2] for t in comps)
                end
                continue
            end

            arstat(t0) = _ar_stat(yv, Xen, W, Zb, T[t0], :hac, size(Z, 2) + size(W, 2);
                                  bandwidth=bw)[1]

            # Asymptotic limit lim_{|θ|→∞} AR(θ): if <= crit_h, set is unbounded at both ±∞
            ar_inf = _ar_stat(endog, zeros(T, length(endog), 1), W, Zb, T[zero(T)], :hac,
                              size(Z, 2) + size(W, 2); bandwidth=bw)[1]

            half = isfinite(se) && se > 0 ? T(span) * se : T(span)
            gvec = collect(range(theta - half, theta + half; length=n_grid))
            inside = [arstat(g) <= crit_h for g in gvec]

            if !any(inside) && ar_inf > crit_h
                sets[i, jj] = Tuple{T,T}[]
                empty_f[i, jj] = true
                bounded[i, jj] = true
                lower[i, jj] = T(NaN); upper[i, jj] = T(NaN)
                continue
            elseif !any(inside) && ar_inf <= crit_h
                # Weak-IV exterior rays lie outside the finite search window
                sets[i, jj] = Tuple{T,T}[(T(-Inf), theta - half), (theta + half, T(Inf))]
                empty_f[i, jj] = false
                bounded[i, jj] = false
                lower[i, jj] = T(-Inf); upper[i, jj] = T(Inf)
                continue
            end
            empty_f[i, jj] = false

            function refine(a, b)
                for _ in 1:35
                    mid = (a + b) / 2
                    arstat(mid) <= crit_h ? (a = mid) : (b = mid)
                end
                return a
            end

            comps = Tuple{T,T}[]
            p = 1
            N = length(gvec)
            while p <= N
                if inside[p]
                    f_in = p
                    while p < N && inside[p+1]
                        p += 1
                    end
                    l_in = p
                    lo = f_in == 1 ? T(-Inf) : refine(gvec[f_in], gvec[f_in-1])
                    hi = l_in == N ? T(Inf) : refine(gvec[l_in], gvec[l_in+1])
                    push!(comps, (lo, hi))
                end
                p += 1
            end
            if ar_inf <= crit_h
                if first(comps)[1] > T(-Inf)
                    pushfirst!(comps, (T(-Inf), theta - half))
                end
                if last(comps)[2] < T(Inf)
                    push!(comps, (theta + half, T(Inf)))
                end
            end
            sets[i, jj] = comps
            bounded[i, jj] = all(t -> isfinite(t[1]) && isfinite(t[2]), comps)
            lower[i, jj] = minimum(t[1] for t in comps)
            upper[i, jj] = maximum(t[2] for t in comps)
        end
    end

    return LPIVARBand{T}(lower, upper, sets, bounded, empty_f, wlo, whi, point, bws,
                         H, T(lv), crit, q,
                         String[wald.response_vars[j] for j in resp_idx],
                         wald.shock_var)
end
