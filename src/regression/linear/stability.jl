# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Parameter-stability and influence diagnostics for a fitted `RegModel` (EV-32, #440):

- Brown–Durbin–Evans (1975) recursive least-squares residuals (`recursive_residuals`).
- The recursive-residual CUSUM (`test_cusum`) and CUSUM-of-squares (`test_cusumsq`)
  parameter-stability tests, returning a `StabilityResult`.
- Chow (1960) known-break-date tests (`test_chow`): the breakpoint F test (single or
  multiple breaks) and the predictive-failure/forecast F test.
- Observation-level influence statistics (`influence_stats` → `InfluenceStats`):
  leverage, internally/externally studentized residuals, DFFITS, Cook's D, DFBETAS.

For the *unknown* break-date sup-Wald problem use [`test_andrews`](@ref)
(Quandt–Andrews), which this module cross-links rather than duplicates.
"""


# =============================================================================
# Recursive residuals — Brown–Durbin–Evans (1975)
# =============================================================================

# Exact subspace-tracking Brown–Durbin–Evans (1975) recursive least-squares pass.
# Maintains an orthonormal basis Q (k × r) of span(X[1:t-1,:]), the projected inverse
# P = (Q' X_{t-1}' X_{t-1} Q)⁻¹ (r × r), and projected coefficients c = P Q' X_{t-1}' y_{t-1}.
# Whenever row x_t lies in span(Q), emits an exact recursive residual
#   w = (y_t − z'c) / √(1 + z'Pz),   z = Q'x_t
# and performs a rank-1 Sherman–Morrison update. Whenever x_t expands the row space
# (r → r + 1), updates (Q, P, c) via the exact Schur-complement block expansion with zero
# dropped observations — preserving Σ w² = SSR even when X[1:k, :] is singular (e.g., step dummies).
function _recursive_residuals(y::AbstractVector{T}, X::AbstractMatrix{T}) where {T<:AbstractFloat}
    n, k = size(X)
    n > k || throw(ArgumentError("recursive residuals need n > k (got n=$n, k=$k)"))

    Q = Matrix{T}(undef, k, 0)
    P = Matrix{T}(undef, 0, 0)
    c = Vector{T}(undef, 0)
    r = 0
    w = Vector{T}()
    sizehint!(w, n - k)

    x_scale = maximum(abs, X; init=one(T))
    x_scale = x_scale > zero(T) ? x_scale : one(T)

    for t in 1:n
        xt = Vector{T}(@view X[t, :])
        yt = T(y[t])
        if r == 0
            alpha = norm(xt)
            if alpha <= T(1e-12) * x_scale
                push!(w, yt)
            else
                Q = reshape(xt ./ alpha, k, 1)
                P = fill(one(T) / (alpha * alpha), 1, 1)
                c = T[yt / alpha]
                r = 1
            end
            continue
        end
        # Two-pass Gram-Schmidt orthogonalization against Q
        z1 = Q' * xt
        u = xt .- Q * z1
        z2 = Q' * u
        u .-= Q * z2
        z = z1 .+ z2
        alpha = norm(u)
        tol_sub = T(1e-10) * max(norm(xt), x_scale)

        if r < k && alpha > tol_sub
            # Row expands the column subspace: exact Schur-complement inverse expansion
            qnew = u ./ alpha
            g = P * z
            s = (one(T) + dot(z, g)) / (alpha * alpha)
            Pnew = Matrix{T}(undef, r + 1, r + 1)
            @inbounds begin
                Pnew[1:r, 1:r] .= P
                for a in 1:r
                    v = -g[a] / alpha
                    Pnew[a, r + 1] = v
                    Pnew[r + 1, a] = v
                end
                Pnew[r + 1, r + 1] = s
            end
            c_last = (yt - dot(z, c)) / alpha
            Q = hcat(Q, qnew)
            P = Pnew
            push!(c, c_last)
            r += 1
        else
            # Row lies in span(Q): emit exact standardized recursive residual & SM update
            Pz = P * z
            f = one(T) + dot(z, Pz)
            pred_err = yt - dot(z, c)
            push!(w, pred_err / sqrt(max(f, eps(T))))
            K = Pz ./ f
            c .+= K .* pred_err
            P .-= (Pz * Pz') ./ f
            P = T(0.5) .* (P .+ P')
        end
    end
    w
end

function _stability_design(m::RegModel{T}, fname::AbstractString) where {T<:AbstractFloat}
    _require_ols_wls(m, fname)
    if m.weights !== nothing
        sw = sqrt.(m.weights)
        return sw .* m.y, sw .* Matrix{T}(m.X), sw .* m.residuals
    end
    return Vector{T}(m.y), Matrix{T}(m.X), Vector{T}(m.residuals)
end

"""
    recursive_residuals(m::RegModel{T}) -> Vector{T}

Standardized Brown–Durbin–Evans (1975) recursive least-squares residuals of a fitted
OLS/WLS [`RegModel`](@ref). Processing observations `t = k+1 … n` with a growing-window
OLS fit `b_{t−1}` on the first `t−1` rows, the `t`-th standardized recursive residual is

```
w_t = (y_t − x_t' b_{t−1}) / √(1 + x_t' (X_{t−1}'X_{t−1})⁻¹ x_t)
```

which under a stable model is i.i.d. `N(0, σ²)`. Returns a vector of length `n − k`
(one per post-burn-in observation, in time order). Their sum of squares equals the
full-sample OLS SSR — the basis of the CUSUM-of-squares test.

The running `(X'X)⁻¹` and coefficient vector are updated by rank-one Sherman–Morrison
formulae, not recomputed each step. See [`test_cusum`](@ref), [`test_cusumsq`](@ref).

# References
- Brown, R. L., Durbin, J. & Evans, J. M. (1975). *JRSS-B* 37(2), 149–192.
"""
function recursive_residuals(m::RegModel{T}) where {T<:AbstractFloat}
    y, X, _ = _stability_design(m, "recursive_residuals")
    _recursive_residuals(y, X)
end

# =============================================================================
# CUSUM — Brown–Durbin–Evans (1975)
# =============================================================================

# BDE 5%/1%/10% line coefficient `a`: the boundary is
#   ± a √(n−k) · (1 + 2(t−k)/(n−k)).
# Values from Brown, Durbin & Evans (1975, p. 154).
function _cusum_a(level::Real)
    lv = round(Float64(level); digits=4)
    lv == 0.05 && return 0.948
    lv == 0.01 && return 1.143
    lv == 0.10 && return 0.850
    throw(ArgumentError("cusum level must be 0.01, 0.05, or 0.10 (got $level)"))
end

"""
    test_cusum(m::RegModel{T}; alpha=0.05) -> StabilityResult{T}

Brown–Durbin–Evans (1975) CUSUM test for parameter stability of a fitted OLS/WLS
[`RegModel`](@ref). Builds the cumulative sum of standardized recursive residuals

```
W_t = (1/σ̂_w) Σ_{j=k+1}^{t} w_j,   σ̂_w = √(Σ w_j² / (n−k)),
```

and compares it with the pair of significance lines

```
± a √(n−k) · (1 + 2(t−k)/(n−k)),
```

with `a = 0.948` (5%), `1.143` (1%), or `0.850` (10%) from Brown, Durbin & Evans
(1975, p. 154). The bounds are a **pair of straight lines in `t`**, not a flat band;
`W_t` wandering outside them signals coefficient instability (typically a slow drift).

For the CUSUM-of-squares variant see [`test_cusumsq`](@ref); for the unknown-break
sup-Wald test see [`test_andrews`](@ref).

# Keyword Arguments
- `alpha::Real=0.05`: two-sided significance level (`0.01`, `0.05`, or `0.10`).

# References
- Brown, R. L., Durbin, J. & Evans, J. M. (1975). *JRSS-B* 37(2), 149–192.
"""
function test_cusum(m::RegModel{T}; alpha::Real=0.05) where {T<:AbstractFloat}
    y, X, _ = _stability_design(m, "test_cusum")
    w = _recursive_residuals(y, X)
    n = length(y)
    k = size(X, 2)
    nr = length(w)
    k_eff = n - nr
    a = T(_cusum_a(alpha))
    sigma_w = sqrt(dot(w, w) / T(nr))
    sigma_w = max(sigma_w, T(1e-300))
    Wt = cumsum(w) ./ sigma_w
    tindex = collect((k_eff + 1):n)
    upper = Vector{T}(undef, nr)
    lower = Vector{T}(undef, nr)
    crossed = false
    first_cross = nothing
    sqrtnr = sqrt(T(nr))
    @inbounds for i in 1:nr
        t = tindex[i]
        bnd = a * sqrtnr * (one(T) + T(2) * T(t - k_eff) / T(nr))
        upper[i] = bnd
        lower[i] = -bnd
        if !crossed && abs(Wt[i]) > bnd
            crossed = true
            first_cross = t
        end
    end
    StabilityResult{T}(:cusum, tindex, Wt, upper, lower, crossed, first_cross,
                       T(alpha), w, n, k)
end

# =============================================================================
# CUSUM of squares — Brown–Durbin–Evans (1975) / Edgerton–Wells (1994)
# =============================================================================

# Edgerton–Wells (1994) approximation to the CUSUMSQ critical value c₀, as used by
# statsmodels' RecursiveLS. With m = (n−k)/2 − 1 and column `ix` selected by the
# two-sided level,
#   c₀ = s₀/√m + s₁/m + s₂/m^{3/2}.
# The band is (t−k)/(n−k) ± c₀. Scalars: Edgerton & Wells (1994, Table 1).
const _CUSUMSQ_SCALARS = [
    1.072983  1.2238734  1.3581015  1.5174271  1.6276236;
   -0.6698868 -0.6700069 -0.6701218 -0.6702672 -0.6703724;
   -0.5816458 -0.7351697 -0.8858694 -1.0847745 -1.2365861
]
# Column index by *two-sided* significance `level`. The five columns are the
# half-levels [0.10, 0.05, 0.025, 0.01, 0.005] (Edgerton–Wells / statsmodels),
# so a two-sided level `α` selects the column at half-level `α/2`:
#   α = 0.20→col1, 0.10→col2, 0.05→col3, 0.02→col4, 0.01→col5.
function _cusumsq_c0(nr::Int, level::Real)
    lv = round(Float64(level); digits=4)
    ix = lv == 0.20 ? 1 : lv == 0.10 ? 2 : lv == 0.05 ? 3 :
         lv == 0.02 ? 4 : lv == 0.01 ? 5 :
         throw(ArgumentError("cusumsq level must be 0.20/0.10/0.05/0.02/0.01 (got $level)"))
    nr >= 5 || throw(ArgumentError("CUSUMSQ needs n−k >= 5 (got n−k=$nr)"))
    mparam = 0.5 * nr - 1.0
    s = _CUSUMSQ_SCALARS[:, ix]
    s[1] / sqrt(mparam) + s[2] / mparam + s[3] / mparam^1.5
end

"""
    test_cusumsq(m::RegModel{T}; alpha=0.05) -> StabilityResult{T}

Brown–Durbin–Evans (1975) CUSUM-of-squares test for parameter/variance stability of a
fitted OLS/WLS [`RegModel`](@ref). Uses the normalized cumulative sum of squared
recursive residuals

```
S_t = Σ_{j=k+1}^{t} w_j² / Σ_{j=k+1}^{n} w_j²,
```

which rises monotonically from `0` to exactly `1` and has mean line `(t−k)/(n−k)` under
stability. The significance band is `(t−k)/(n−k) ± c₀`, where `c₀` is the
Edgerton–Wells (1994) approximation to Durbin's critical value

```
c₀ = s₀/√m + s₁/m + s₂/m^{3/2},   m = (n−k)/2 − 1,
```

(the same approximation used by statsmodels' `RecursiveLS`; scalars from Edgerton &
Wells 1994, Table 1). CUSUMSQ is sensitive to a *one-off* variance shift, complementing
the drift-sensitive [`test_cusum`](@ref).

# Keyword Arguments
- `alpha::Real=0.05`: two-sided significance level (`0.20`, `0.10`, `0.05`, `0.02`, or `0.01`).

# References
- Brown, R. L., Durbin, J. & Evans, J. M. (1975). *JRSS-B* 37(2), 149–192.
- Edgerton, D. & Wells, C. (1994). *Oxford Bull. Econ. Stat.* 56(3), 355–365.
"""
function test_cusumsq(m::RegModel{T}; alpha::Real=0.05) where {T<:AbstractFloat}
    y, X, _ = _stability_design(m, "test_cusumsq")
    w = _recursive_residuals(y, X)
    n = length(y)
    k = size(X, 2)
    nr = length(w)
    k_eff = n - nr
    c0 = T(_cusumsq_c0(nr, alpha))
    total = max(dot(w, w), T(1e-300))
    St = cumsum(w .^ 2) ./ total
    tindex = collect((k_eff + 1):n)
    upper = Vector{T}(undef, nr)
    lower = Vector{T}(undef, nr)
    crossed = false
    first_cross = nothing
    @inbounds for i in 1:nr
        t = tindex[i]
        mean_line = T(t - k_eff) / T(nr)
        upper[i] = mean_line + c0
        lower[i] = mean_line - c0
        if !crossed && (St[i] > upper[i] || St[i] < lower[i])
            crossed = true
            first_cross = t
        end
    end
    StabilityResult{T}(:cusumsq, tindex, St, upper, lower, crossed, first_cross,
                       T(alpha), w, n, k)
end

# =============================================================================
# Chow (1960) known-break-date tests
# =============================================================================

# OLS SSR of `y` on `X` (with the model's own columns), collinearity-guarded.
function _ols_ssr(y::AbstractVector{T}, X::AbstractMatrix{T}) where {T<:AbstractFloat}
    beta = robust_inv(X' * X) * (X' * y)
    resid = y .- X * beta
    dot(resid, resid)
end

"""
    test_chow(m::RegModel{T}, break_index; type=:breakpoint, alpha=0.05) -> RegDiagnosticResult{T}

Chow (1960) known-break-date structural-stability test on a fitted OLS
[`RegModel`](@ref). `break_index` is an observation index (or a sorted vector of
indices) that partitions the sample; each break index is the **last** observation of
the preceding segment.

# Keyword Arguments
- `type::Symbol=:breakpoint`: `:breakpoint` estimates the model separately on each of the
  `m+1` segments and tests coefficient equality (`F(k*m, n - k*(m+1))`, requiring at least
  `k` observations per segment); `:forecast` performs Chow's predictive-failure test on a
  single split at `n_1 = break_index` (`F(n_2, n_1 - k)`), valid even when the post-break
  segment has fewer than `k` observations.
- `alpha::Real=0.05`: significance level used for critical-value reporting.

For an *unknown* break date, use [`test_andrews`](@ref) (Quandt–Andrews sup-Wald),
which searches over candidate break points instead of testing a pre-specified one.

# References
- Chow, G. C. (1960). *Econometrica* 28(3), 591–605.
"""
function test_chow(m::RegModel{T}, break_index::Union{Integer,AbstractVector{<:Integer}};
                   type::Symbol=:breakpoint, alpha::Real=0.05) where {T<:AbstractFloat}
    (zero(T) < T(alpha) < one(T)) ||
        throw(ArgumentError("alpha must be in (0, 1); got $alpha"))
    y, X_full, _ = _stability_design(m, "test_chow")
    keep_idx = isempty(m.omitted) ? collect(1:size(X_full, 2)) : findall(.!m.omitted)
    X = X_full[:, keep_idx]
    n, k = size(X)
    breaks = sort(collect(Int, break_index isa Integer ? [break_index] : break_index))
    all(b -> 1 <= b < n, breaks) ||
        throw(ArgumentError("break index/indices must lie in 1:$(n-1) (got $breaks)"))
    ssr_r = _ols_ssr(y, X)

    if type == :breakpoint
        # Segment boundaries: 1..b1, b1+1..b2, …, bm+1..n.
        edges = vcat(0, breaks, n)
        nseg = length(edges) - 1
        df2 = n - k * nseg
        df2 >= 1 || throw(ArgumentError(
            "breakpoint Chow test needs n > k * $nseg = $(k * nseg) (got n=$n); use type=:forecast"))
        ssr_u = zero(T)
        for s in 1:nseg
            lo = edges[s] + 1
            hi = edges[s+1]
            (hi - lo + 1) >= k ||
                throw(ArgumentError("segment $s has $(hi-lo+1) < k=$k observations; use type=:forecast"))
            ssr_u += _ols_ssr(y[lo:hi], X[lo:hi, :])
        end
        mbreaks = length(breaks)
        df1 = k * mbreaks
        f = ssr_u > zero(T) ? ((ssr_r - ssr_u) / T(df1)) / (ssr_u / T(df2)) : zero(T)
        pval = _f_p(f, df1, df2)
        name = mbreaks == 1 ? "Chow breakpoint test (break=$(breaks[1]))" :
               "Chow breakpoint test (breaks=$(breaks))"
        h0 = "Coefficients constant across the $(nseg) sub-samples"
        return RegDiagnosticResult{T}(name, h0, f, pval, (df1, df2),
                                      nothing, nothing, nothing, zero(T), n)
    elseif type == :forecast
        length(breaks) == 1 ||
            throw(ArgumentError("forecast Chow test takes a single break index (got $breaks)"))
        n1 = breaks[1]
        n1 > k || throw(ArgumentError("forecast test needs break index > k=$k (got $n1)"))
        n2 = n - n1
        n2 >= 1 || throw(ArgumentError("forecast test needs at least one out-of-sample obs"))
        ssr1 = _ols_ssr(y[1:n1], X[1:n1, :])
        df1 = n2
        df2 = n1 - k
        f = (df2 >= 1 && ssr1 > zero(T)) ?
            ((ssr_r - ssr1) / T(n2)) / (ssr1 / T(df2)) : zero(T)
        pval = _f_p(f, df1, df2)
        name = "Chow forecast test (split=$(n1))"
        h0 = "No predictive failure in the $(n2)-observation forecast period"
        return RegDiagnosticResult{T}(name, h0, f, pval, (df1, df2),
                                      nothing, nothing, nothing, zero(T), n)
    else
        throw(ArgumentError("test_chow type must be :breakpoint or :forecast (got $type)"))
    end
end

# =============================================================================
# Influence statistics — Belsley, Kuh & Welsch (1980)
# =============================================================================

"""
    influence_stats(m::RegModel{T}) -> InfluenceStats{T}

Observation-level leverage and influence diagnostics for a fitted OLS
[`RegModel`](@ref), following Belsley, Kuh & Welsch (1980). Reuses the fitted `(X'X)⁻¹`
(from the model's OLS covariance) — it never recomputes an inverse per observation.

Per observation `i` (with residual `r_i`, `σ̂ = √(SSR/(n−k))`, and hat diagonal
`h_ii = x_i'(X'X)⁻¹x_i`):

- `hat` — leverage `h_ii ∈ (0,1)`.
- `student_internal` — internally studentized residual `r_i / (σ̂√(1−h_ii))` (R `rstandard`).
- `student_external` — externally studentized residual `t*_i` using the
  leave-one-out variance `σ̂_{(i)}` (R `rstudent`).
- `dffits` — `t*_i √(h_ii/(1−h_ii))`.
- `cooksd` — Cook's distance `(r_i²/(k σ̂²)) · (h_ii/(1−h_ii)²)` = `(t_i²/k)·(h_ii/(1−h_ii))`.
- `dfbetas` — `n × k` matrix; column `j` is the standardized change in `β̂_j` from
  deleting observation `i`.

`high_leverage` flags `h_ii > 2k/n` and `influential` flags `|DFFITS_i| > 2√(k/n)`
(the BKW size-adjusted cutoffs). A leverage-1 point is guarded so its denominators do
not blow up; it is still flagged in `high_leverage`.

For the *unknown* break-date sup-Wald test see [`test_andrews`](@ref).

# References
- Belsley, D. A., Kuh, E. & Welsch, R. E. (1980). *Regression Diagnostics*. Wiley.
- Cook, R. D. (1977). *Technometrics* 19(1), 15–18.
"""
function influence_stats(m::RegModel{T}) where {T<:AbstractFloat}
    _, X_full, resid = _stability_design(m, "influence_stats")
    keep_idx = isempty(m.omitted) ? collect(1:size(X_full, 2)) : findall(.!m.omitted)
    X = X_full[:, keep_idx]
    vn_use = isempty(m.omitted) ? copy(m.varnames) : m.varnames[keep_idx]
    n, k = size(X)
    ssr = dot(resid, resid)
    dfres = n - k
    dfres >= 1 || throw(ArgumentError("influence statistics need n > k (got n=$n, k=$k)"))
    sigma2 = ssr / T(dfres)
    sigma = sqrt(max(sigma2, T(0)))
    y_rms = sqrt(dot(m.y, m.y) / T(n))
    zero_sig_tol = T(1e-14) * y_rms
    exact_zero_fit = sigma <= zero_sig_tol

    XtXinv = robust_inv(Symmetric(X' * X))
    # Hat diagonals in one pass: h_ii = x_i' (X'X)⁻¹ x_i.
    H = X * XtXinv                     # n × k, row i = x_i'(X'X)⁻¹
    hat = Vector{T}(undef, n)
    @inbounds for i in 1:n
        hat[i] = clamp(dot(view(H, i, :), view(X, i, :)), zero(T), one(T))
    end

    student_int = Vector{T}(undef, n)
    student_ext = Vector{T}(undef, n)
    dffits = Vector{T}(undef, n)
    cooksd = Vector{T}(undef, n)
    dfbetas = zeros(T, n, k)

    tiny = T(1e-12)
    @inbounds for i in 1:n
        omh = one(T) - hat[i]
        if omh <= tiny
            # Exact-fit / leverage-1 point: influence measures undefined. Flag via
            # leverage and leave the standardized quantities at zero rather than ±Inf.
            student_int[i] = zero(T)
            student_ext[i] = zero(T)
            dffits[i] = zero(T)
            cooksd[i] = zero(T)
            continue
        end
        ri = resid[i]
        # Internally studentized residual and Cook's D (defined for dfres >= 1).
        if exact_zero_fit || ri == zero(T)
            student_int[i] = zero(T)
            cooksd[i] = zero(T)
        else
            s_int = ri / (sigma * sqrt(omh))
            student_int[i] = s_int
            cooksd[i] = (s_int^2 / T(k)) * (hat[i] / omh)
        end
        # Leave-one-out variance σ̂²_{(i)} requires dfres >= 2 (n >= k + 2).
        if dfres <= 1
            student_ext[i] = T(NaN)
            dffits[i] = T(NaN)
            dfbetas[i, :] .= T(NaN)
        elseif exact_zero_fit || ri == zero(T)
            student_ext[i] = zero(T)
            dffits[i] = zero(T)
        else
            s2_i = (T(dfres) * sigma2 - ri^2 / omh) / T(dfres - 1)
            s2_i = max(s2_i, T(0))
            sig_i = sqrt(s2_i)
            s_ext = sig_i > max(zero_sig_tol, zero(T)) ? ri / (sig_i * sqrt(omh)) : zero(T)
            student_ext[i] = s_ext
            dffits[i] = s_ext * sqrt(hat[i] / omh)
            # DFBETAS: column j = (X'X)⁻¹_{·,j}' x_i · r_i / (σ̂_{(i)} √((X'X)⁻¹_{jj} (1−h_ii))).
            if sig_i > max(zero_sig_tol, zero(T))
                ci = XtXinv * view(X, i, :)          # (X'X)⁻¹ x_i, length k
                denom_scale = ri / (sig_i * omh)
                for j in 1:k
                    gjj = XtXinv[j, j]
                    dfbetas[i, j] = gjj > tiny ? ci[j] * denom_scale / sqrt(gjj) : zero(T)
                end
            end
        end
    end

    hi_cut = T(2 * k) / T(n)
    inf_cut = T(2) * sqrt(T(k) / T(n))
    high_leverage = findall(h -> h > hi_cut, hat)
    influential = findall(d -> isfinite(d) && abs(d) > inf_cut, dffits)

    InfluenceStats{T}(hat, student_int, student_ext, dffits, cooksd, dfbetas,
                      sigma, high_leverage, influential, vn_use, n, k)
end

# =============================================================================
# Display — StabilityResult
# =============================================================================

function Base.show(io::IO, r::StabilityResult{T}) where {T}
    test_name = r.kind == :cusum ? "CUSUM test (recursive residuals)" :
                                    "CUSUM of squares test"
    lvl_pct = _fmt_pct(r.level; digits=0)
    decision = r.crossed ?
        "Reject H₀ at $(lvl_pct) significance level — path crosses bound" *
            (r.first_crossing === nothing ? "" : " at obs $(r.first_crossing)") :
        "Fail to reject H₀ at $(lvl_pct) significance level — path within bounds"
    max_abs = isempty(r.stat_path) ? zero(T) : maximum(abs, r.stat_path)
    extra = Pair{String,Any}["Crosses bound" => _yesno(r.crossed)]
    r.first_crossing !== nothing && push!(extra, "First crossing" => string("obs ", r.first_crossing))
    _hypothesis_test_table(io, test_name;
        h0 = (r.kind == :cusum ? "Regression coefficients are constant over time" :
                                 "Error variance is constant over time"),
        h1 = (r.kind == :cusum ? "Coefficient instability (parameter drift)" :
                                 "Variance / parameter instability"),
        spec_rows = Pair{String,Any}[
            "Recursive resid." => length(r.recursive_resid),
            "Observations" => r.n,
            "Regressors" => r.k,
            "Significance level" => lvl_pct,
        ],
        statistic = max_abs,
        stat_label = (r.kind == :cusum ? "max |W_t|" : "max |S_t|"),
        pvalue = nothing,
        stars = "",
        extra_rows = extra,
        conclusion = decision,
        note = "Brown–Durbin–Evans $(lvl_pct) boundary test",
    )
end

report(r::StabilityResult) = report(stdout, r)
report(io::IO, r::StabilityResult) = (show(io, r); nothing)

# =============================================================================
# Display — InfluenceStats
# =============================================================================

function Base.show(io::IO, s::InfluenceStats{T}) where {T}
    spec = Any[
        "Observations"    s.n;
        "Regressors"      s.k;
        "σ̂ (resid. s.e.)" _fmt(s.sigma);
        "Leverage cutoff" _fmt(T(2 * s.k) / T(s.n)) * " (2k/n)";
        "DFFITS cutoff"   _fmt(T(2) * sqrt(T(s.k) / T(s.n))) * " (2√(k/n))";
        "High-leverage"   length(s.high_leverage);
        "Influential"     length(s.influential);
    ]
    _pretty_table(io, spec; title = "Influence Diagnostics",
                  column_labels = ["Summary", ""], alignment = [:l, :r])

    # Rank the most influential observations by |DFFITS| and tabulate.
    order = sortperm(abs.(s.dffits); rev = true)
    top = order[1:min(length(order), 10)]
    data = Matrix{Any}(undef, length(top), 5)
    for (row, i) in enumerate(top)
        data[row, 1] = i
        data[row, 2] = _fmt(s.hat[i])
        data[row, 3] = _fmt(s.student_external[i])
        data[row, 4] = _fmt(s.dffits[i])
        data[row, 5] = _fmt(s.cooksd[i])
    end
    _pretty_table(io, data; title = "Most influential observations (top $(length(top)) by |DFFITS|)",
                  column_labels = ["Obs", "Leverage", "Stud.resid", "DFFITS", "Cook's D"],
                  alignment = [:r, :r, :r, :r, :r])
end

report(s::InfluenceStats) = report(stdout, s)
report(io::IO, s::InfluenceStats) = (show(io, s); nothing)
