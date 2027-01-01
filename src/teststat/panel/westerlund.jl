# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Westerlund (2007) error-correction-based panel cointegration tests. For each unit
an ECM `Δy_it = δ_i d_t + α_i y_{i,t-1} + λ_i' x_{i,t-1} + short-run + e_it` is
estimated; the four statistics test `H0: α_i = 0` (no error correction ⇒ no
cointegration). Two group-mean statistics (`Gt`, `Ga`) average per-unit
quantities; two panel statistics (`Pt`, `Pa`) pool a common error-correction
coefficient. All are standardized to N(0,1) with moments from Westerlund (2007,
Table 1) — as tabulated in Persyn & Westerlund (2008) — and are
**left-tailed** (large negative rejects). An optional seeded bootstrap gives
p-values robust to cross-sectional dependence.

References:
- Westerlund, J. (2007). Testing for Error Correction in Panel Data. Oxford
  Bulletin of Economics and Statistics, 69(6), 709-748.
- Persyn, D. & Westerlund, J. (2008). Error-correction-based cointegration tests
  for panel data. Stata Journal, 8(2), 232-241.
"""

# =============================================================================
# Westerlund (2007) Table 1 standardization moments (mean μ, variance v).
# Transcribed VERBATIM from the `xtwest`/`Westerlund` reference implementation
# (DisplayWesterlund: gtmean/gamean/ptmean/pamean, gtvar/gavar/ptvar/pavar).
# Rows: deterministic case (1=:none, 2=:constant, 3=:trend); columns: number of
# regressors nox ∈ 1:6. Standardization (all left-tailed, p = Φ(z)):
#   Z(Gt) = (√N·Gt − √N·μ)/√v,  Z(Ga) = (√N·Ga − √N·μ)/√v,
#   Z(Pt) = (Pt   − √N·μ)/√v,   Z(Pa) = (√N·Pa − √N·μ)/√v.
# =============================================================================

const _WEST_GT_MU = [
    -0.9763 -1.3816 -1.7093 -1.9789 -2.1985 -2.4262;
    -1.7776 -2.0349 -2.2332 -2.4453 -2.6462 -2.8358;
    -2.3664 -2.5284 -2.7040 -2.8639 -3.0146 -3.1710]
const _WEST_GA_MU = [
    -3.8022  -5.8239  -7.8108  -9.8791 -11.7239 -13.8581;
    -7.1423  -9.1249 -10.9667 -12.9561 -14.9752 -17.0673;
    -12.0116 -13.6324 -15.5262 -17.3648 -19.2533 -21.2479]
const _WEST_PT_MU = [
    -0.5105 -0.9370 -1.3169 -1.6167 -1.8815 -2.1256;
    -1.4476 -1.7131 -1.9206 -2.1484 -2.3730 -2.5765;
    -2.1124 -2.2876 -2.4633 -2.6275 -2.7858 -2.9537]
const _WEST_PA_MU = [
    -1.0263  -2.4988  -4.2699  -6.1141  -8.0317 -10.0074;
    -4.2303  -5.8650  -7.4599  -9.3057 -11.3152 -13.3180;
    -8.9326 -10.4874 -12.1672 -13.8889 -15.6815 -17.6515]
const _WEST_GT_V = [
    1.0823 1.0981 1.0489 1.0576 1.0351 1.0409;
    0.8071 0.8481 0.8886 0.9119 0.9083 0.9236;
    0.6603 0.7070 0.7586 0.8228 0.8477 0.8599]
const _WEST_GA_V = [
    20.6868 29.9016 39.0109 50.5741 58.9595 69.5967;
    29.6336 39.3428 49.4880 58.7035 67.9499 79.1093;
    46.2420 53.7428 64.5591 74.7403 84.7990 94.0024]
const _WEST_PT_V = [
    1.3624 1.7657 1.7177 1.6051 1.4935 1.4244;
    0.9885 1.0663 1.1168 1.1735 1.1684 1.1589;
    0.7649 0.8137 0.8857 0.9985 0.9918 0.9898]
const _WEST_PA_V = [
    8.3827 24.0223 39.8827 53.4518 63.2406 76.6757;
    19.7090 31.2637 42.9975 57.4844 69.4374 81.0384;
    37.5948 45.6890 57.9985 74.1258 81.3934 91.2392]

# Positional lag (NaN-filled) and first difference for a balanced series.
_wlag(v::AbstractVector{T}, k::Int) where {T} =
    k == 0 ? collect(v) : T[i > k ? v[i-k] : T(NaN) for i in eachindex(v)]
_wdiff(v::AbstractVector{T}) where {T} =
    T[i > 1 ? v[i] - v[i-1] : T(NaN) for i in eachindex(v)]
# Positional lead (NaN at the tail).
_wlead(v::AbstractVector{T}, k::Int) where {T} =
    k == 0 ? collect(v) : T[i + k <= length(v) ? v[i+k] : T(NaN) for i in eachindex(v)]

_finite_mask(cols::Vector{Vector{T}}) where {T} =
    [all(c -> isfinite(c[t]), cols) for t in 1:length(cols[1])]

# OLS on the finite rows of [dep, cols...]; returns (coef, se, resid_full_vec,
# fitted_minus?). resid is defined only on the finite rows (NaN elsewhere).
function _wols(dep::Vector{T}, cols::Vector{Vector{T}}) where {T<:AbstractFloat}
    n = length(dep)
    mask = [isfinite(dep[t]) && all(c -> isfinite(c[t]), cols) for t in 1:n]
    idx = findall(mask)
    m = length(idx)
    k_cols = length(cols)
    m <= k_cols && throw(ArgumentError(
        "Westerlund ECM regression has insufficient observations: $m finite rows for $k_cols regressors."))
    W = Matrix{T}(undef, m, k_cols)
    for (jj, c) in enumerate(cols), (ii, t) in enumerate(idx)
        W[ii, jj] = c[t]
    end
    yv = dep[idx]
    WtW_inv = robust_inv(W'W)
    b = WtW_inv * (W'yv)
    res = yv - W * b
    dof = m - k_cols
    s2 = dot(res, res) / dof
    se = T[sqrt(max(s2 * WtW_inv[j, j], eps(T))) for j in 1:k_cols]
    resid_full = fill(T(NaN), n)
    resid_full[idx] .= res
    (b, se, resid_full, mask, dot(res, res))
end

# =============================================================================
# westerlund_test
# =============================================================================

"""
    test_westerlund(pd::PanelData, y, xs...; trend=:constant,
                    lags=1, leads=0, bandwidth=2, n_boot=0,
                    seed=nothing, rng=Random.default_rng()) -> WesterlundResult

Westerlund (2007) ECM panel cointegration test. Estimates a per-unit
error-correction model of `Δy` and reports the four statistics `Gt`, `Ga`, `Pt`,
`Pa` (H0: no cointegration).

# Keyword Arguments
- `trend::Symbol=:constant`: Deterministic specification (`:none`, `:constant`, or `:trend`) in the ECM.
- `lags::Int=1`: Short-run lag order `p`.
- `leads::Int=0`: Short-run lead order `q` of `Δx`.
- `bandwidth::Int=2`: Bartlett window for the long-run variances.
- `n_boot::Int=0`: Number of seeded bootstrap replications for CSD-robust p-values (stored alongside the asymptotic ones); `0` skips the bootstrap.
- `seed::Union{Integer,Nothing}=nothing`: Optional RNG seed for reproducible bootstrap draws.
- `rng::Random.AbstractRNG=Random.default_rng()`: Random number generator used when `seed === nothing`.

# Examples
```julia
pd = xtset(df, :country, :year)
res = test_westerlund(pd, :lny, :lnx; trend=:constant, lags=1, leads=0)
res.pvalues                 # asymptotic (Gt, Ga, Pt, Pa)
```

# References
- Westerlund (2007), OBES 69(6); Persyn & Westerlund (2008), Stata Journal 8(2).
"""
function test_westerlund(pd::PanelData{TT}, y::Union{Symbol,AbstractString},
                         xs::Union{Symbol,AbstractString}...;
                         trend::Symbol=:constant,
                         lags::Int=1, leads::Int=0, bandwidth::Int=2,
                         n_boot::Int=0,
                         seed::Union{Integer,Nothing}=nothing,
                         rng::Random.AbstractRNG=Random.default_rng()) where {TT}
    trend in (:none, :constant, :trend) || throw(ArgumentError(
        "trend must be :none, :constant, or :trend, got :$trend"))
    isempty(xs) && throw(ArgumentError("test_westerlund needs at least one regressor"))
    length(xs) <= 6 || throw(ArgumentError("Westerlund test supports at most 6 regressors"))
    lags >= 0 || throw(ArgumentError("lags must be ≥ 0, got $lags"))
    leads >= 0 || throw(ArgumentError("leads must be ≥ 0, got $leads"))
    bandwidth >= 0 || throw(ArgumentError("bandwidth must be ≥ 0, got $bandwidth"))
    n_boot >= 0 || throw(ArgumentError("n_boot must be ≥ 0, got $n_boot"))
    eff_rng = _resolve_repro_rng(rng, seed)
    eff_seed = seed !== nothing ? Int(seed) : Int(rand(eff_rng, UInt32))
    T = float(TT)
    Y, X = _panel_coint_data(pd, y, xs)
    return _westerlund_core(Y, X, trend, lags, leads, bandwidth, n_boot, eff_seed)
end

test_westerlund(pd::PanelData, y::Union{Symbol,AbstractString}, xs::AbstractVector; kwargs...) =
    test_westerlund(pd, y, xs...; kwargs...)

function _westerlund_core(Y::Matrix{T}, X::Array{T,3}, trend::Symbol,
                          p::Int, q::Int, lrwindow::Int,
                          bootstrap::Int, seed::Int) where {T<:AbstractFloat}
    Tobs, N = size(Y)
    k = size(X, 3)
    N < 2 && throw(ArgumentError("Westerlund test needs at least N=2 units, got N=$N"))
    (any(!isfinite, Y) || any(!isfinite, X)) && throw(ArgumentError(
        "Westerlund test does not allow NaN or Inf values"))
    has_c = trend != :none
    has_tr = trend == :trend
    nc = Int(has_c)
    ntr = Int(has_tr)
    kp = nc + ntr + k + p + k * (p + q + 1)
    tn_check = Tobs - p - q - 1 - kp - 1
    tn_check <= 0 && throw(ArgumentError(
        "Time dimension T=$Tobs is too short for Westerlund ECM with k=$k regressors, " *
        "lags=$p, leads=$q, trend=:$trend (residual DoF=$tn_check <= 0; need T >= $(p + q + kp + 3))."))
    row_idx = nc + ntr + 1

    gt, ga, pt, pa = _west_raw_stats(Y, X, trend, p, q, lrwindow)

    sqrtN = sqrt(T(N))
    zgt = (sqrtN * gt - sqrtN * T(_WEST_GT_MU[row_idx, k])) / sqrt(T(_WEST_GT_V[row_idx, k]))
    zga = (sqrtN * ga - sqrtN * T(_WEST_GA_MU[row_idx, k])) / sqrt(T(_WEST_GA_V[row_idx, k]))
    zpt = (pt - sqrtN * T(_WEST_PT_MU[row_idx, k])) / sqrt(T(_WEST_PT_V[row_idx, k]))
    zpa = (sqrtN * pa - sqrtN * T(_WEST_PA_MU[row_idx, k])) / sqrt(T(_WEST_PA_V[row_idx, k]))
    zs = T[zgt, zga, zpt, zpa]
    pvals = T[cdf(Normal(), z) for z in zs]           # left-tailed

    boot_p = fill(T(NaN), 4)
    if bootstrap > 0
        boot_p = _west_bootstrap(Y, X, trend, p, q, lrwindow, bootstrap, seed,
                                 T[gt, ga, pt, pa])
    end

    WesterlundResult{T}(["Gt", "Ga", "Pt", "Pa"], T[gt, ga, pt, pa], zs, pvals,
                        boot_p, trend, k, p, q, lrwindow, bootstrap, seed, Tobs, N)
end

# Raw Gt, Ga, Pt, Pa for a balanced panel (ports Westerlund/xtwest `WesterlundPlain`
# for fixed lags/leads, non-`westerlund` normalization).
function _west_raw_stats(Y::Matrix{T}, X::Array{T,3}, trend::Symbol,
                         p::Int, q::Int, lrwindow::Int) where {T<:AbstractFloat}
    Tobs, N = size(Y)
    k = size(X, 3)
    has_c = trend != :none
    has_tr = trend == :trend
    nc = Int(has_c)
    ntr = Int(has_tr)
    kp = nc + ntr + k + p + k * (p + q + 1)
    tn_global = Tobs - p - q - 1 - kp - 1
    tn_global <= 0 && throw(ArgumentError(
        "Time dimension T=$Tobs is too short for Westerlund ECM (residual DoF=$tn_global <= 0; " *
        "need T >= $(p + q + kp + 3))."))

    alphas = T[]; seas = T[]; aonesemis = T[]; tnorms = T[]

    for i in 1:N
        yi = @view Y[:, i]
        Xi = @view X[:, i, :]
        dy = _wdiff(yi)
        ly = _wlag(yi, 1)
        dyc, wysq, aonesemi = _west_unit_pieces(yi, Xi, trend, p, q, lrwindow, k,
                                                nc, ntr, false)
        # final individual regression
        cols, alpha_idx = _west_design(yi, Xi, trend, p, q, k, nc, ntr, true)
        b, se, _, _, _ = _wols(dy, cols)
        alpha = b[alpha_idx]; sea = max(se[alpha_idx], sqrt(eps(T)))
        push!(alphas, alpha); push!(seas, sea)
        push!(aonesemis, aonesemi); push!(tnorms, T(tn_global))
    end

    gt = mean(alphas ./ seas)
    ga = mean(tnorms .* alphas ./ aonesemis)

    # Loop 2: pooled Pt, Pa
    ptop = zero(T); pbot = zero(T); sum_sisq = zero(T)
    for i in 1:N
        yi = @view Y[:, i]
        Xi = @view X[:, i, :]
        dy = _wdiff(yi)
        ly = _wlag(yi, 1)
        # wysq (same convention as loop 1)
        dytmp = collect(dy)
        if has_c && has_tr
            fin = findall(isfinite, dytmp)
            mu = mean(dytmp[fin]); dytmp[fin] .-= mu
        end
        dy_fin = filter(isfinite, dytmp)
        dy_var = max(dot(dy_fin, dy_fin) / max(length(dy_fin), 1), eps(T))
        wysq = max(_stata_lrv(dy_fin, lrwindow), T(1e-8) * dy_var, eps(T))
        # Z_mat = design WITHOUT ly
        zcols, _ = _west_design(yi, Xi, trend, p, q, k, nc, ntr, false)
        _, _, dyresid, mdy, _ = _wols(dy, zcols)
        _, _, yresid, mly, _ = _wols(ly, zcols)
        # full_X = [ly, Z_mat]
        fullcols = vcat([ly], zcols)
        bf, _, residf, _, ssr_f = _wols(dy, fullcols)
        count_sub = 1 + nc + ntr + k + p
        # u = dy - full_X[:,1:count_sub] * cfs[1:count_sub]
        u = fill(T(NaN), Tobs)
        for t in 1:Tobs
            acc = dy[t]
            ok = isfinite(acc)
            for j in 1:count_sub
                v = fullcols[j][t]
                if !isfinite(v); ok = false; break; end
                acc -= bf[j] * v
            end
            u[t] = ok ? acc : T(NaN)
        end
        u_fin = filter(isfinite, u)
        u_var = max(dot(u_fin, u_fin) / max(length(u_fin), 1), eps(T))
        wusq = max(_stata_lrv(u_fin, lrwindow), T(1e-8) * u_var, eps(T))
        aonesemipool = sqrt(wusq / wysq)
        vp = [isfinite(dyresid[t]) && isfinite(yresid[t]) for t in 1:Tobs]
        for t in 1:Tobs
            if vp[t]
                ptop += (1 / aonesemipool) * yresid[t] * dyresid[t]
                pbot += yresid[t]^2
            end
        end
        sigmasqi = ssr_f
        sum_sisq += (sqrt(sigmasqi / tn_global) / aonesemipool)^2
    end
    pbot = max(pbot, eps(T))
    pooledalpha = ptop / pbot
    se_pooled = max(sqrt(sum_sisq / N) / sqrt(pbot), sqrt(eps(T)))
    pt = pooledalpha / se_pooled
    pa = T(tn_global) * pooledalpha
    (gt, ga, pt, pa)
end

# aonesemi and wysq for a single unit's ECM (loop-1 semiparametric scaling).
function _west_unit_pieces(yi, Xi, trend, p, q, lrwindow, k, nc, ntr, ::Bool)
    T = eltype(yi)
    Tobs = length(yi)
    has_c = nc == 1; has_tr = ntr == 1
    dy = _wdiff(yi); ly = _wlag(yi, 1)
    cols, alpha_idx = _west_design(yi, Xi, trend, p, q, k, nc, ntr, true)
    b, se, _, _, _ = _wols(dy, cols)
    # u = dy - (det + alpha*ly + lx + L.dy terms); NOT the dx terms.
    # cols order: [det..., ly, lx_1..k, L1..p dy, per-x(leads,dx,lags)]
    # count of "long-run + lagged dy" leading columns = nc+ntr + 1 + k + p
    count_sub = nc + ntr + 1 + k + p
    u = fill(T(NaN), Tobs)
    for t in 1:Tobs
        acc = dy[t]; ok = isfinite(acc)
        for j in 1:count_sub
            v = cols[j][t]
            if !isfinite(v); ok = false; break; end
            acc -= b[j] * v
        end
        u[t] = ok ? acc : T(NaN)
    end
    dytmp = collect(dy)
    if has_c && has_tr
        fin = findall(isfinite, dytmp); mu = mean(dytmp[fin]); dytmp[fin] .-= mu
    end
    dy_fin = filter(isfinite, dytmp)
    dy_var = max(dot(dy_fin, dy_fin) / max(length(dy_fin), 1), eps(T))
    wysq = max(_stata_lrv(dy_fin, lrwindow), T(1e-8) * dy_var, eps(T))
    u_fin = filter(isfinite, u)
    u_var = max(dot(u_fin, u_fin) / max(length(u_fin), 1), eps(T))
    wusq = max(_stata_lrv(u_fin, lrwindow), T(1e-8) * u_var, eps(T))
    aonesemi = sqrt(wusq / wysq)
    (dytmp, wysq, aonesemi)
end

# Build the ECM design column list. `include_ly` toggles the error-correction
# level `y_{t-1}` (present in the individual regression; partialled out in the
# pooled loop). Returns (cols, alpha_idx) where alpha_idx points at `ly` (0 if
# absent). Column order mirrors xtwest.
function _west_design(yi, Xi, trend, p, q, k, nc, ntr, include_ly::Bool)
    T = eltype(yi)
    Tobs = length(yi)
    cols = Vector{Vector{T}}()
    if nc == 1; push!(cols, ones(T, Tobs)); end
    if ntr == 1; push!(cols, T.(1:Tobs)); end
    alpha_idx = 0
    if include_ly
        push!(cols, _wlag(yi, 1)); alpha_idx = length(cols)
    end
    for j in 1:k
        push!(cols, _wlag(@view(Xi[:, j]), 1))         # l.x_j
    end
    dy = _wdiff(yi)
    for kk in 1:p
        push!(cols, _wlag(dy, kk))                      # L(kk) dy
    end
    for j in 1:k
        dxj = _wdiff(@view Xi[:, j])
        for kk in q:-1:1
            push!(cols, _wlead(dxj, kk))                # F(kk) dx_j
        end
        push!(cols, dxj)                                # L0 dx_j
        for kk in 1:p
            push!(cols, _wlag(dxj, kk))                 # L(kk) dx_j
        end
    end
    (cols, alpha_idx)
end

# Stabilize an estimated AR(p) polynomial so recursive bootstrap simulation stays stationary.
function _west_stabilize_ar(phi::Vector{T}) where {T<:AbstractFloat}
    p = length(phi)
    p == 0 && return phi
    if p == 1
        return abs(phi[1]) >= T(0.95) ? T[clamp(phi[1], T(-0.95), T(0.95))] : copy(phi)
    end
    C = zeros(T, p, p)
    C[1, :] .= phi
    @inbounds for j in 1:(p - 1)
        C[j + 1, j] = one(T)
    end
    rho_max = maximum(abs, eigvals(C))
    if !isfinite(rho_max) || rho_max >= T(0.95)
        scale = isfinite(rho_max) && rho_max > zero(T) ? T(0.95) / T(rho_max) : zero(T)
        return T[phi[l] * scale^l for l in 1:p]
    end
    return copy(phi)
end

# Westerlund (2007, Section 5) CSD-robust joint sieve bootstrap:
# 1. For each unit i, fit the null restricted short-run ECM for Δy_it (imposing α_i = 0,
#    λ_i = 0) and per-regressor AR(p) models for Δx_it, centering the residuals (ê_it, v̂_it).
# 2. Resample whole cross-sectional innovation vectors (ê_{·,s}, v̂_{·,s}) jointly across
#    all units and regressors using the SAME time index s_τ to preserve cross-sectional
#    dependence, Δy–Δx contemporaneous correlation, and shared common factors.
# 3. Recursively reconstruct BOTH Δx*_it and Δy*_it (with burn-in), cumulate to (Yb, Xb),
#    and recompute (Gt, Ga, Pt, Pa). p = (#{stat_b <= stat_obs} + 1) / (B + 1).
function _west_bootstrap(Y::Matrix{T}, X::Array{T,3}, trend, p, q, lrwindow,
                         B::Int, seed::Int, obs::Vector{T}) where {T<:AbstractFloat}
    Tobs, N = size(Y)
    k = size(X, 3)
    Td = Tobs - 1
    s_lo = p + 1
    s_hi = Td - q
    m_eff = s_hi - s_lo + 1
    has_drift = trend == :trend
    n_xblock = q + 1 + p

    # Per-unit null short-run parameters and joint centered residual pools
    phi_y = Vector{Vector{T}}(undef, N)
    beta_x = Vector{Matrix{T}}(undef, N)
    psi_x = Matrix{Vector{T}}(undef, N, k)
    E_res = Matrix{T}(undef, m_eff, N)
    V_res = Array{T,3}(undef, m_eff, N, k)

    for i in 1:N
        dyi = diff(@view Y[:, i])               # length Td
        dXi = Matrix{T}(undef, Td, k)
        @inbounds for j in 1:k, s in 1:Td
            dXi[s, j] = X[s + 1, i, j] - X[s, i, j]
        end

        # (a) Restricted null ECM: Δy_s = [c_i] + Σ_{l=1..p} φ_l Δy_{s-l} + Σ_{j=1..k} Σ_{l=-q..p} β_{jl} Δx_{j,s-l} + e_s
        n_reg = Int(has_drift) + p + k * n_xblock
        W_null = Matrix{T}(undef, m_eff, n_reg)
        dy_eff = dyi[s_lo:s_hi]
        for (r, s) in enumerate(s_lo:s_hi)
            col = 0
            if has_drift
                col += 1; W_null[r, col] = one(T)
            end
            for l in 1:p
                col += 1; W_null[r, col] = dyi[s - l]
            end
            for j in 1:k
                for l in q:-1:1
                    col += 1; W_null[r, col] = dXi[s + l, j]
                end
                col += 1; W_null[r, col] = dXi[s, j]
                for l in 1:p
                    col += 1; W_null[r, col] = dXi[s - l, j]
                end
            end
        end
        b_null = robust_inv(W_null' * W_null) * (W_null' * dy_eff)
        off = Int(has_drift)
        phi_raw = p > 0 ? b_null[(off + 1):(off + p)] : T[]
        phi_stab = _west_stabilize_ar(phi_raw)
        phi_y[i] = phi_stab
        bx = Matrix{T}(undef, k, n_xblock)
        idx_c = off + p
        for j in 1:k, c in 1:n_xblock
            idx_c += 1
            bx[j, c] = b_null[idx_c]
        end
        beta_x[i] = bx

        # Recompute centered residual using stabilized phi_stab
        ei = copy(dy_eff)
        for (r, s) in enumerate(s_lo:s_hi)
            for l in 1:p
                ei[r] -= phi_stab[l] * dyi[s - l]
            end
            for j in 1:k
                c = 0
                for l in q:-1:1
                    c += 1; ei[r] -= bx[j, c] * dXi[s + l, j]
                end
                c += 1; ei[r] -= bx[j, c] * dXi[s, j]
                for l in 1:p
                    c += 1; ei[r] -= bx[j, c] * dXi[s - l, j]
                end
            end
        end
        k_y = n_reg + Int(!has_drift)
        ei = _bootstrap_residual_pool(ei, k_y; center=true, dof_adjust=true)
        E_res[:, i] = ei

        # (b) Per-regressor AR(p) sieve on Δx_{i,j} over the same window s_lo:s_hi
        for j in 1:k
            dx_eff = dXi[s_lo:s_hi, j]
            if p == 0
                psi_x[i, j] = T[]
                V_res[:, i, j] = _bootstrap_residual_pool(dx_eff, 1; center=true, dof_adjust=true)
            else
                Wx = Matrix{T}(undef, m_eff, 1 + p)
                for (r, s) in enumerate(s_lo:s_hi)
                    Wx[r, 1] = one(T)
                    for l in 1:p
                        Wx[r, 1 + l] = dXi[s - l, j]
                    end
                end
                bx_ar = robust_inv(Wx' * Wx) * (Wx' * dx_eff)
                psi_stab = _west_stabilize_ar(bx_ar[2:(1 + p)])
                psi_x[i, j] = psi_stab
                vij = copy(dx_eff)
                for (r, s) in enumerate(s_lo:s_hi)
                    for l in 1:p
                        vij[r] -= psi_stab[l] * dXi[s - l, j]
                    end
                end
                vij = _bootstrap_residual_pool(vij, 1 + p; center=true, dof_adjust=true)
                V_res[:, i, j] = vij
            end
        end
    end

    rng = Xoshiro(seed)
    boot_seeds = rand(rng, UInt64, B)
    nw = _should_thread() ? max(1, min(B, Threads.nthreads())) : 1
    burn = min(20, Tobs)
    T_dy = burn + Td
    T_dx = T_dy + q
    Yb_pool = [Matrix{T}(undef, Tobs, N) for _ in 1:nw]
    Xb_pool = [Array{T,3}(undef, Tobs, N, k) for _ in 1:nw]
    dY_pool = [Vector{T}(undef, T_dy) for _ in 1:nw]
    dX_pool = [Matrix{T}(undef, T_dx, k) for _ in 1:nw]
    s_pool = [Vector{Int}(undef, T_dx) for _ in 1:nw]
    counts_pool = [zeros(Int, 4) for _ in 1:nw]

    _parallel_for_worksteal(B) do b, w
        local_rng = Xoshiro(boot_seeds[b])
        Yb = Yb_pool[w]
        Xb = Xb_pool[w]
        dY_sim = dY_pool[w]
        dX_sim = dX_pool[w]
        s_draw = s_pool[w]
        counts_w = counts_pool[w]

        # Draw a single shared sequence of time indices for joint (e, v) cross-section resampling
        @inbounds for tau in 1:T_dx
            s_draw[tau] = rand(local_rng, 1:m_eff)
        end

        for i in 1:N
            # 1. Recursively simulate Δx*_i
            for j in 1:k
                psij = psi_x[i, j]
                @inbounds for tau in 1:T_dx
                    val = V_res[s_draw[tau], i, j]
                    for l in 1:p
                        tau > l && (val += psij[l] * dX_sim[tau - l, j])
                    end
                    dX_sim[tau, j] = val
                end
            end

            # 2. Recursively simulate Δy*_i from null ECM using Δx*_i and joint residual ê*_i
            phii = phi_y[i]
            bxi = beta_x[i]
            @inbounds for tau in 1:T_dy
                val = E_res[s_draw[tau], i]
                for l in 1:p
                    tau > l && (val += phii[l] * dY_sim[tau - l])
                end
                for j in 1:k
                    c = 0
                    for l in q:-1:1
                        c += 1
                        val += bxi[j, c] * dX_sim[tau + l, j]
                    end
                    c += 1
                    val += bxi[j, c] * dX_sim[tau, j]
                    for l in 1:p
                        c += 1
                        tau > l && (val += bxi[j, c] * dX_sim[tau - l, j])
                    end
                end
                dY_sim[tau] = val
            end

            # 3. Discard burn-in and cumulate into (Yb, Xb)
            @inbounds begin
                Yb[1, i] = zero(T)
                for j in 1:k
                    Xb[1, i, j] = zero(T)
                end
                for t in 2:Tobs
                    tau = burn + t - 1
                    Yb[t, i] = Yb[t - 1, i] + dY_sim[tau]
                    for j in 1:k
                        Xb[t, i, j] = Xb[t - 1, i, j] + dX_sim[tau, j]
                    end
                end
            end
        end

        gt, ga, pt, pa = try
            _west_raw_stats(Yb, Xb, trend, p, q, lrwindow)
        catch _err
            (_is_recoverable_draw_error(_err) || _err isa ArgumentError || _err isa DataValidationError) || rethrow(_err)
            (T(NaN), T(NaN), T(NaN), T(NaN))
        end
        sb = (gt, ga, pt, pa)
        for j in 1:4
            isfinite(sb[j]) && sb[j] <= obs[j] && (counts_w[j] += 1)
        end
    end
    counts = zeros(Int, 4)
    for w in 1:nw
        counts .+= counts_pool[w]
    end
    T[(counts[j] + 1) / (B + 1) for j in 1:4]
end
