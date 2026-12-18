# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Rambachan & Roth (2023) honest DiD sensitivity analysis.

Constructs confidence sets for post-treatment causal effects that remain valid
under bounded violations of parallel trends. The event-study coefficients are
modeled as `betahat ~ N(tau + delta, Sigma)` with `tau_pre = 0`, and the trend
violation `delta` is restricted to one of two sets:

- `Delta^RM(Mbar)` (relative magnitudes): post-treatment first differences of
  `delta` are no larger than `Mbar` times the largest observed pre-treatment
  first difference. `Mbar` is dimensionless.
- `Delta^SD(M)` (second differences / smoothness): consecutive slope changes of
  `delta` are bounded by `M`, in outcome units per period squared. Inference
  uses the Armstrong-Kolesár (2018) fixed-length confidence interval (FLCI)
  built from an affine estimator whose worst-case bias over `Delta^SD(M)` is
  traded off against its variance.

# References
- Rambachan, A. & Roth, J. (2023). A More Credible Approach to Parallel Trends.
  *Review of Economic Studies* 90(5), 2555-2591.
- Armstrong, T. & Kolesár, M. (2018). Optimal Inference in a Class of Regression
  Models. *Econometrica* 86(2), 655-683.
"""

import NLopt

# =============================================================================
# Small helpers
# =============================================================================

"""Basis vector e_i of length n."""
function _basis_vector(i::Int, n::Int, ::Type{T}=Float64) where {T<:AbstractFloat}
    v = zeros(T, n)
    v[i] = one(T)
    v
end

"""
    _fold_normal_cv(b, alpha) -> cv

(1-alpha) quantile of |N(b,1)| — the Armstrong-Kolesár FLCI critical value for
worst-case-bias-to-sd ratio `b`. Equals `quantile(Normal(), 1-alpha/2)` at b=0.
"""
function _fold_normal_cv(b::T, alpha::T) where {T<:AbstractFloat}
    babs = abs(b)
    if babs < T(1e-10)
        return T(quantile(Normal(), 1 - alpha / 2))
    elseif babs > T(20)
        # P(Z + b < 0) is negligible: quantile of |Z+b| = b + z_{1-alpha} to
        # machine precision (also avoids Rmath pnchisq non-convergence)
        return babs + T(quantile(Normal(), 1 - alpha))
    end
    T(sqrt(quantile(NoncentralChisq(1, Float64(babs)^2), 1 - Float64(alpha))))
end

# w -> l_pre map: l_pre = WtoL * w with WtoL unit diagonal and -1 subdiagonal
# (w_k = cumulative sum of pre-period weights l_{-p..-p+k-1} in RR's FLCI).
function _w_to_l_matrix(p::Int, ::Type{T}) where {T<:AbstractFloat}
    W = Matrix{T}(I, p, p)
    for c in 1:(p-1)
        W[c+1, c] = -one(T)
    end
    W
end

# =============================================================================
# Delta^SD(M) — fixed-length confidence interval (FLCI)
# =============================================================================

# Variance of the affine estimator theta_hat = l_pre'beta_pre + l_vec'beta_post
# as a quadratic in the w-parametrization: var(w) = w'Qw w + qw'w + c0.
function _flci_variance_terms(sigma::Matrix{T}, p::Int, q::Int,
                              l_vec::Vector{T}) where {T<:AbstractFloat}
    Sig_pre = sigma[1:p, 1:p]
    Sig_pp = sigma[1:p, (p+1):(p+q)]
    Sig_post = sigma[(p+1):(p+q), (p+1):(p+q)]
    WtoL = _w_to_l_matrix(p, T)
    Qw = WtoL' * Sig_pre * WtoL
    qw = 2 .* (WtoL' * (Sig_pp * l_vec))
    c0 = dot(l_vec, Sig_post * l_vec)
    (Qw, qw, c0, WtoL)
end

_flci_variance(w::AbstractVector{T}, Qw, qw, c0) where {T} =
    dot(w, Qw * w) + dot(qw, w) + c0

# Minimum-variance w subject to sum(w) = K (equality-constrained QP, closed form).
function _flci_min_variance_w(Qw::Matrix{T}, qw::Vector{T}, K::T, p::Int) where {T<:AbstractFloat}
    KKT = [2 .* Qw ones(T, p); ones(T, 1, p) zero(T)]
    rhs = vcat(-qw, K)
    sol = Matrix{T}(robust_inv(KKT; silent=true)) * rhs
    sol[1:p]
end

# Constant part of the worst-case bias over Delta^SD(1) for target l_vec
# (RR / HonestDiD .createObjectiveObjectForBias).
function _flci_bias_constant(l_vec::Vector{T}, q::Int) where {T<:AbstractFloat}
    con = zero(T)
    for s in 1:q
        acc = zero(T)
        for i in 1:s
            acc += T(i) * l_vec[q-s+i]
        end
        con += abs(acc)
    end
    con - abs(dot(T.(1:q), l_vec))
end

# Worst-case bias (M = 1 scale, before adding the constant) of the affine
# estimator subject to sd <= h: SLSQP over x = [U; w] with U_k >= |cumsum(w)_k|.
function _flci_worst_case_bias(h::T, Qw::Matrix{T}, qw::Vector{T}, c0::T,
                               K::T, p::Int, w0::Vector{T}) where {T<:AbstractFloat}
    n = 2p
    opt = NLopt.Opt(:LD_SLSQP, n)

    NLopt.min_objective!(opt, (x, g) -> begin
        if length(g) > 0
            for j in 1:p; g[j] = 1.0; end
            for j in (p+1):n; g[j] = 0.0; end
        end
        s = 0.0
        for j in 1:p; s += x[j]; end
        s
    end)

    # |cumsum(w)_k| <= U_k, cast as two linear inequalities per k
    for k in 1:p, sgn in (1.0, -1.0)
        let k = k, sgn = sgn
            NLopt.inequality_constraint!(opt, (x, g) -> begin
                if length(g) > 0
                    fill!(g, 0.0)
                    g[k] = -1.0
                    for j in 1:k; g[p+j] = sgn; end
                end
                cs = 0.0
                for j in 1:k; cs += x[p+j]; end
                -x[k] + sgn * cs
            end, 1e-10)
        end
    end

    # sum(w) = K (removes the unbounded linear-trend bias direction)
    NLopt.equality_constraint!(opt, (x, g) -> begin
        if length(g) > 0
            fill!(g, 0.0)
            for j in (p+1):n; g[j] = 1.0; end
        end
        s = 0.0
        for j in (p+1):n; s += x[j]; end
        s - Float64(K)
    end, 1e-10)

    # variance constraint: var(w) <= h^2
    Qw64 = Float64.(Qw); qw64 = Float64.(qw); c064 = Float64(c0); h64 = Float64(h)
    NLopt.inequality_constraint!(opt, (x, g) -> begin
        w = x[(p+1):n]
        Qwv = Qw64 * w
        if length(g) > 0
            for j in 1:p; g[j] = 0.0; end
            for j in 1:p; g[p+j] = 2.0 * Qwv[j] + qw64[j]; end
        end
        dot(w, Qwv) + dot(qw64, w) + c064 - h64^2
    end, 1e-10)

    NLopt.xtol_rel!(opt, 1e-10)
    NLopt.maxeval!(opt, 4000)

    x0 = vcat(abs.(cumsum(Float64.(w0))) .+ 1e-8, Float64.(w0))
    (fval, xopt, ret) = NLopt.optimize(opt, x0)
    (T(fval), T.(xopt[(p+1):n]), ret)
end

"""
    _flci_delta_sd(betahat, sigma, p, q; M, l_vec, alpha) -> NamedTuple

Armstrong-Kolesár fixed-length CI for `theta = l_vec'tau_post` under
`Delta^SD(M)` (port of HonestDiD `findOptimalFLCI`). Minimizes the half-length
`cv_alpha(M·bias(h)/h)·h` over the sd level `h` of affine estimators
`theta_hat = l_pre'beta_pre + l_vec'beta_post` whose weights satisfy the
slope-cancellation constraint. Returns the CI, half-length, and optimal weights.
"""
function _flci_delta_sd(betahat::Vector{T}, sigma::Matrix{T}, p::Int, q::Int;
                        M::T=zero(T), l_vec::Vector{T}=_basis_vector(1, q, T),
                        alpha::T=T(0.05)) where {T<:AbstractFloat}
    Qw, qw, c0, WtoL = _flci_variance_terms(sigma, p, q, l_vec)
    K = dot(T.(1:q), l_vec)
    bias_con = _flci_bias_constant(l_vec, q)

    w_min = _flci_min_variance_w(Qw, qw, K, p)
    h_min = sqrt(max(_flci_variance(w_min, Qw, qw, c0), zero(T)))
    w_h0 = vcat(zeros(T, p - 1), K)
    h0 = sqrt(max(_flci_variance(w_h0, Qw, qw, c0), zero(T)))

    halflen_at = function (h::T)
        bias_w, w_opt, _ = _flci_worst_case_bias(h, Qw, qw, c0, K, p, w_min)
        bias = M * (bias_w + bias_con)
        hl = _fold_normal_cv(h > zero(T) ? bias / h : zero(T), alpha) * h
        (hl, w_opt)
    end

    local hstar::T, w_star::Vector{T}, hl_star::T
    if h0 - h_min < T(1e-12) * max(h0, one(T)) || p == 1
        hstar = h_min
        hl_star, w_star = halflen_at(hstar)
    else
        # Golden-section search on the convex half-length over [h_min, h0]
        gr = T((sqrt(5) - 1) / 2)
        a, b = h_min, h0
        c = b - gr * (b - a)
        d = a + gr * (b - a)
        fc, _ = halflen_at(c)
        fd, _ = halflen_at(d)
        for _ in 1:60
            if b - a < T(1e-8) * max(h0, one(T))
                break
            end
            if fc < fd
                b, d, fd = d, c, fc
                c = b - gr * (b - a)
                fc, _ = halflen_at(c)
            else
                a, c, fc = c, d, fd
                d = a + gr * (b - a)
                fd, _ = halflen_at(d)
            end
        end
        hstar = (a + b) / 2
        hl_star, w_star = halflen_at(hstar)
        # Guard against endpoint minima
        hl_min, w_min_opt = halflen_at(h_min)
        hl_h0, w_h0_opt = halflen_at(h0)
        if hl_min <= hl_star && hl_min <= hl_h0
            hstar, hl_star, w_star = h_min, hl_min, w_min_opt
        elseif hl_h0 < hl_star
            hstar, hl_star, w_star = h0, hl_h0, w_h0_opt
        end
    end

    l_pre = WtoL * w_star
    theta = dot(l_pre, betahat[1:p]) + dot(l_vec, betahat[(p+1):(p+q)])

    (ci_lower = theta - hl_star, ci_upper = theta + hl_star,
     halflength = hl_star, theta = theta,
     optimal_l = vcat(l_pre, l_vec))
end

# =============================================================================
# Delta^RM(Mbar) — identified set and ARP hybrid (C-LF) uniform CI
# =============================================================================

# Pre-treatment first-difference matrix D_pre (p × p) mapping beta_pre -> Δbeta_pre
# (relative to the trailing normalized reference period 0: last row is -beta_pre[p]).
function _deltarm_pre_diff_matrix(p::Int, ::Type{T}) where {T<:AbstractFloat}
    D = zeros(T, p, p)
    @inbounds for r in 1:(p - 1)
        D[r, r] = -one(T)
        D[r, r + 1] = one(T)
    end
    @inbounds D[p, p] = -one(T)
    D
end

# Pre-treatment first differences of [beta_pre; 0] (the trailing 0 is the
# normalized reference period): p differences, the last being 0 - beta_pre[p].
function _deltarm_pre_diffs(beta_pre::Vector{T}) where {T<:AbstractFloat}
    p = length(beta_pre)
    d = Vector{T}(undef, p)
    for r in 1:(p-1)
        d[r] = beta_pre[r+1] - beta_pre[r]
    end
    d[p] = -beta_pre[p]
    d
end

"""
    _deltarm_identified_set(betahat, p, q; Mbar, l_vec) -> (lb, ub)

Identified set for `theta = l_vec'tau_post` under `Delta^RM(Mbar)`, matching the
union-of-polyhedra linear programs of HonestDiD `.compute_IDset_DeltaRM` in
closed form: with `c = max_s |Δdelta_s^pre|` (delta_pre = betahat_pre under
tau_pre = 0), post first differences are bounded by `Mbar·c`, so
`max/min l'delta_post = ± Mbar·c·G` with `G = Σ_i |Σ_{j>=i} l_j|`.
"""
function _deltarm_identified_set(betahat::Vector{T}, p::Int, q::Int;
                                 Mbar::T=one(T),
                                 l_vec::Vector{T}=_basis_vector(1, q, T)) where {T<:AbstractFloat}
    d = _deltarm_pre_diffs(betahat[1:p])
    c = maximum(abs, d)
    G = sum(abs(sum(@view l_vec[i:q])) for i in 1:q)
    theta = dot(l_vec, betahat[(p+1):(p+q)])
    (theta - Mbar * c * G, theta + Mbar * c * G)
end

# Log-space numerically stable upper-tail truncated-normal p-value:
#   P(Z > eta | v_lo <= Z <= c_lf) = (Φ(c_lf) - Φ(eta)) / (Φ(c_lf) - Φ(v_lo))
# for Z ~ N(0, 1). Avoids 0/0 catastrophic cancellation deep in either tail.
function _truncnorm_upper_pval(eta::T, v_lo::T, c_lf::T) where {T<:AbstractFloat}
    eta >= c_lf && return zero(T)
    eta <= v_lo && return one(T)
    c_lf <= v_lo + eps(T) * max(one(T), abs(c_lf)) && return zero(T)
    d = Normal()
    if v_lo > zero(T)
        # Upper tail: express via survival function logccdf
        lcc_c = logccdf(d, Float64(c_lf))
        lcc_e = logccdf(d, Float64(eta))
        lcc_v = logccdf(d, Float64(v_lo))
        d_num = lcc_c - lcc_e
        d_den = lcc_c - lcc_v
        (d_num >= 0.0 || d_den >= 0.0) && return zero(T)
        log_p = (lcc_e - lcc_v) + log(-expm1(d_num)) - log(-expm1(d_den))
        return T(clamp(exp(log_p), 0.0, 1.0))
    elseif c_lf < zero(T)
        # Lower tail: express via logcdf
        lc_c = logcdf(d, Float64(c_lf))
        lc_e = logcdf(d, Float64(eta))
        lc_v = logcdf(d, Float64(v_lo))
        d_num = lc_e - lc_c
        d_den = lc_v - lc_c
        (d_num >= 0.0 || d_den >= 0.0) && return one(T)
        p_val = (-expm1(d_num)) / (-expm1(d_den))
        return T(clamp(p_val, 0.0, 1.0))
    else
        # Straddles 0: Φ(c_lf) - Φ(v_lo) >= 0.5, direct CDF is cancellation-free
        cdf_c = cdf(d, Float64(c_lf))
        cdf_e = cdf(d, Float64(eta))
        cdf_v = cdf(d, Float64(v_lo))
        den = cdf_c - cdf_v
        den <= 0.0 && return zero(T)
        return T(clamp((cdf_c - cdf_e) / den, 0.0, 1.0))
    end
end

# Precompute scale-canonical sufficient-statistic reduction for Delta^RM(Mbar):
#   Y(θ) = [beta_pre; l_vec' beta_post - θ] ~ N(μ, Σ_Y)  in R^{p+1},
# along with PSD square-root C_Y (Sigma_Y = C_Y * C_Y') and antithetic standard normal draws
# Z_std ((p+1) × N_sim) so LF critical values are deterministic and exactly scale-covariant.
function _deltarm_arp_prep(sigma::Matrix{T}, p::Int, q::Int,
                           l_vec::Vector{T}; n_sim::Int=2000) where {T<:AbstractFloat}
    L = zeros(T, p + 1, p + q)
    @inbounds for i in 1:p
        L[i, i] = one(T)
    end
    @inbounds for j in 1:q
        L[p + 1, p + j] = l_vec[j]
    end
    Sigma_Y = L * sigma * L'
    Sigma_Y = Matrix{T}((Sigma_Y .+ Sigma_Y') ./ 2)

    # Scale-canonical eigendecomposition (exact scale covariance under sigma -> s^2 sigma)
    tr_scale = max(tr(Sigma_Y) / T(p + 1), floatmin(T))
    S_norm = Sigma_Y ./ tr_scale
    F = eigen(Symmetric(S_norm))
    vals = max.(F.values, zero(T))
    vecs = copy(F.vectors)
    # Canonicalize eigenvector signs so largest-magnitude entry is positive
    @inbounds for k in 1:(p + 1)
        best_idx = 1
        best_val = abs(vecs[1, k])
        for i in 2:(p + 1)
            av = abs(vecs[i, k])
            if av > best_val
                best_val = av
                best_idx = i
            end
        end
        if vecs[best_idx, k] < zero(T)
            for i in 1:(p + 1)
                vecs[i, k] = -vecs[i, k]
            end
        end
    end
    C_Y = vecs * Diagonal(sqrt.(vals .* tr_scale))

    # Deterministic antithetic standard-normal draws for LF quantile simulation
    n_half = max(div(n_sim, 2), 1)
    rng_arp = Random.Xoshiro(0x525241525001)
    Z_half = randn(rng_arp, T, p + 1, n_half)
    Z_std = hcat(Z_half, -Z_half)

    D_pre = _deltarm_pre_diff_matrix(p, T)
    G = sum(abs(sum(@view l_vec[i:q])) for i in 1:q)
    return (Sigma_Y=Sigma_Y, C_Y=C_Y, Z_std=Z_std, D_pre=D_pre, G=G)
end

# Evaluate ARP hybrid (C-LF) acceptance predicate for a single cone (r, s) at candidate θ:
# Given rows 1..m of standardized moments T(θ) where:
#   row 1 (optional): T_1(θ) = a_1 - θ / σ_1   (x - Mbar*G*v'δ_pre <= 0)
#   row 2 (optional): T_2(θ) = a_2 + θ / σ_2   (-x - Mbar*G*v'δ_pre <= 0)
#   rows >= 3:        T_j(θ) = t_pre[j]        (independent of θ)
function _arp_cone_accepts(theta_cand::T, a1::T, inv_s1::T, a2::T, inv_s2::T,
                           t_fixed::Vector{T}, R::Matrix{T},
                           c_lf::T, alpha_tilde::T,
                           T_buf::Vector{T}) where {T<:AbstractFloat}
    m = length(T_buf)
    @inbounds begin
        T_buf[1] = a1 - theta_cand * inv_s1
        T_buf[2] = a2 + theta_cand * inv_s2
        for j in 3:m
            T_buf[j] = t_fixed[j - 2]
        end
    end
    # Find argmax_j T_j
    jstar = 1
    eta = T_buf[1]
    @inbounds for j in 2:m
        if T_buf[j] > eta
            eta = T_buf[j]
            jstar = j
        end
    end
    # Step 1 (LF pre-test at size κ): reject if η > c_LF(κ)
    eta > c_lf && return false

    # Step 2 (Conditional truncated-normal test given j* and S = T - R[:, j*] * T[j*])
    v_lo = T(-Inf)
    @inbounds for j in 1:m
        j == jstar && continue
        rho = R[j, jstar]
        denom = one(T) - rho
        if denom > T(1e-10)
            cand = (T_buf[j] - rho * eta) / denom
            cand > v_lo && (v_lo = cand)
        end
    end
    p_hyb = _truncnorm_upper_pval(eta, v_lo, c_lf)
    return p_hyb >= alpha_tilde
end

"""
    _deltarm_arp_hybrid_ci(betahat, sigma, p, q; Mbar, l_vec, alpha, prep) -> NamedTuple

Uniformly valid Andrews-Roth-Pakes (2023) / Rambachan-Roth (2023) conditional-hybrid
(C-LF) confidence set for `theta = l_vec'tau_post` under `Delta^RM(Mbar)`.

Expresses `Delta^RM(Mbar)` as the union of `2p` convex cones (indexed by the maximizing
pre-period first difference `r ∈ 1:p` and sign `s ∈ {-1, +1}`), reduces each cone by exact
Fourier-Motzkin projection onto the `(p+1)`-dimensional sufficient statistic
`Y(θ) = (β̂_pre, l'β̂_post - θ)`, inverts the ARP hybrid test (`κ = α/10`,
`α̃ = (α - κ)/(1 - κ)`) per cone, and takes the union across all `2p` cones.

At `Mbar == 0`, collapses exactly to the conventional normal confidence interval.
"""
function _deltarm_arp_hybrid_ci(betahat::Vector{T}, sigma::Matrix{T}, p::Int, q::Int;
                                Mbar::T=one(T),
                                l_vec::Vector{T}=_basis_vector(1, q, T),
                                alpha::T=T(0.05),
                                prep=nothing) where {T<:AbstractFloat}
    id_lb, id_ub = _deltarm_identified_set(betahat, p, q; Mbar=Mbar, l_vec=l_vec)
    theta = dot(l_vec, betahat[(p + 1):(p + q)])
    sd_conv = sqrt(max(dot(l_vec, sigma[(p + 1):(p + q), (p + 1):(p + q)] * l_vec), zero(T)))

    # Exact conventional CI at Mbar == 0 (Δ^RM(0) sets δ_post = 0 with δ_pre unrestricted)
    if Mbar == zero(T)
        z = T(quantile(Normal(), 1 - alpha / 2))
        return (ci_lower = theta - z * sd_conv, ci_upper = theta + z * sd_conv,
                id_lb = theta, id_ub = theta, theta = theta)
    end

    # Degenerate zero-variance fallback
    if sd_conv <= T(1e-12)
        return (ci_lower = id_lb, ci_upper = id_ub, id_lb = id_lb, id_ub = id_ub, theta = theta)
    end

    pr = prep === nothing ? _deltarm_arp_prep(sigma, p, q, l_vec) : prep
    Sigma_Y = pr.Sigma_Y
    C_Y = pr.C_Y
    Z_std = pr.Z_std
    D_pre = pr.D_pre
    G = pr.G
    n_sim = size(Z_std, 2)

    beta_pre = betahat[1:p]
    kappa = alpha / T(10)
    alpha_tilde = (alpha - kappa) / (one(T) - kappa)
    m_full = 2p + 1
    A_full = zeros(T, m_full, p + 1)
    max_draws = Vector{T}(undef, n_sim)

    ci_lo = T(Inf)
    ci_hi = T(-Inf)
    mg = Mbar * G

    for r in 1:p, sgn in (one(T), -one(T))
        # Build (2p+1) × (p+1) constraint matrix Ã_{r, s} for cone (r, s):
        #   Row 1: [ -Mbar*G*v', +1 ]  (x - Mbar*G*v'δ_pre <= 0)
        #   Row 2: [ -Mbar*G*v', -1 ]  (-x - Mbar*G*v'δ_pre <= 0)
        #   Row 3: [ -v',         0 ]  (-v'δ_pre <= 0)
        #   Rows 4..2p+1: [ (±D_pre[r',:] - v)', 0 ] for r' != r
        fill!(A_full, zero(T))
        @inbounds for c in 1:p
            vc = sgn * D_pre[r, c]
            A_full[1, c] = -mg * vc
            A_full[2, c] = -mg * vc
            A_full[3, c] = -vc
        end
        A_full[1, p + 1] = one(T)
        A_full[2, p + 1] = -one(T)
        row_idx = 3
        @inbounds for rp in 1:p
            rp == r && continue
            row_idx += 1
            for c in 1:p
                vc = sgn * D_pre[r, c]
                A_full[row_idx, c] = D_pre[rp, c] - vc
            end
            row_idx += 1
            for c in 1:p
                vc = sgn * D_pre[r, c]
                A_full[row_idx, c] = -D_pre[rp, c] - vc
            end
        end

        # Row variances σ_j = sqrt((A_full * Σ_Y * A_full')[j, j])
        F_raw = A_full * C_Y                          # m_full × (p + 1)
        sig_raw = Vector{T}(undef, m_full)
        @inbounds for j in 1:m_full
            s2 = zero(T)
            for c in 1:(p + 1)
                s2 += F_raw[j, c]^2
            end
            sig_raw[j] = sqrt(max(s2, zero(T)))
        end
        s_scale = max(maximum(sig_raw), floatmin(T))
        tol_s = T(1e-12) * s_scale

        # Rows 1 and 2 must have positive variance (guaranteed when sd_conv > 0)
        (sig_raw[1] > tol_s && sig_raw[2] > tol_s) || continue

        # Keep active non-degenerate rows (always keeping rows 1 and 2 at positions 1, 2)
        keep = Int[1, 2]
        for j in 3:m_full
            if sig_raw[j] > tol_s
                push!(keep, j)
            end
        end
        m = length(keep)
        F_norm = Matrix{T}(undef, m, p + 1)
        @inbounds for (ki, j) in enumerate(keep)
            inv_s = one(T) / sig_raw[j]
            for c in 1:(p + 1)
                F_norm[ki, c] = F_raw[j, c] * inv_s
            end
        end
        R = F_norm * F_norm'
        @inbounds for j in 1:m
            R[j, j] = one(T)
            for k in (j + 1):m
                rk = clamp((R[j, k] + R[k, j]) / 2, -one(T), one(T))
                R[j, k] = rk
                R[k, j] = rk
            end
        end

        # Least-favorable (1 - κ) quantile c_LF(κ) of max_j (F_norm * Z)_j
        Z_cone = F_norm * Z_std                       # m × n_sim
        @inbounds for s_i in 1:n_sim
            mx = Z_cone[1, s_i]
            for j in 2:m
                v = Z_cone[j, s_i]
                v > mx && (mx = v)
            end
            max_draws[s_i] = mx
        end
        c_lf = T(quantile(max_draws, 1 - Float64(kappa)))

        # Standardized pre-period moments T_j (j >= 3, independent of θ)
        t_fixed = Vector{T}(undef, m - 2)
        t_pre_max = T(-Inf)
        @inbounds for ki in 3:m
            j = keep[ki]
            val = zero(T)
            for c in 1:p
                val += A_full[j, c] * beta_pre[c]
            end
            tj = val / sig_raw[j]
            t_fixed[ki - 2] = tj
            tj > t_pre_max && (t_pre_max = tj)
        end
        # Early exit: pre-period inequalities alone exceed c_LF(κ) => empty cone
        t_pre_max > c_lf && continue

        # Standardized θ-dependent rows: T_1(θ) = a1 - θ/σ_1, T_2(θ) = a2 + θ/σ_2
        inv_s1 = one(T) / sig_raw[1]
        inv_s2 = one(T) / sig_raw[2]
        v_dot = zero(T)
        @inbounds for c in 1:p
            v_dot += (sgn * D_pre[r, c]) * beta_pre[c]
        end
        a1 = (theta - mg * v_dot) * inv_s1
        a2 = (-theta - mg * v_dot) * inv_s2

        # Exact LF bounding box where both T_1(θ) <= c_lf and T_2(θ) <= c_lf
        th_lf_lo = (a1 - c_lf) * sig_raw[1]
        th_lf_hi = (c_lf - a2) * sig_raw[2]
        th_lf_lo <= th_lf_hi || continue

        # Evaluate hybrid acceptance across a grid inside [th_lf_lo, th_lf_hi] + center
        T_buf = Vector{T}(undef, m)
        th_mid = clamp((a1 - a2) / (inv_s1 + inv_s2), th_lf_lo, th_lf_hi)
        n_grid = 65
        grid = Vector{T}(undef, n_grid + 1)
        @inbounds for gi in 1:n_grid
            frac = T(gi - 1) / T(n_grid - 1)
            grid[gi] = th_lf_lo + frac * (th_lf_hi - th_lf_lo)
        end
        grid[n_grid + 1] = th_mid
        sort!(grid)

        first_acc = 0
        last_acc = 0
        for (gi, th) in enumerate(grid)
            if _arp_cone_accepts(th, a1, inv_s1, a2, inv_s2, t_fixed, R, c_lf, alpha_tilde, T_buf)
                first_acc == 0 && (first_acc = gi)
                last_acc = gi
            end
        end
        first_acc == 0 && continue

        # Refine lower endpoint via bisection
        cone_lo = grid[first_acc]
        if first_acc > 1
            lo_rej = grid[first_acc - 1]
            hi_acc = cone_lo
            for _ in 1:36
                mid = (lo_rej + hi_acc) / 2
                if _arp_cone_accepts(mid, a1, inv_s1, a2, inv_s2, t_fixed, R, c_lf, alpha_tilde, T_buf)
                    hi_acc = mid
                else
                    lo_rej = mid
                end
            end
            cone_lo = hi_acc
        end

        # Refine upper endpoint via bisection
        cone_hi = grid[last_acc]
        if last_acc < length(grid)
            lo_acc = cone_hi
            hi_rej = grid[last_acc + 1]
            for _ in 1:36
                mid = (lo_acc + hi_rej) / 2
                if _arp_cone_accepts(mid, a1, inv_s1, a2, inv_s2, t_fixed, R, c_lf, alpha_tilde, T_buf)
                    lo_acc = mid
                else
                    hi_rej = mid
                end
            end
            cone_hi = lo_acc
        end

        cone_lo < ci_lo && (ci_lo = cone_lo)
        cone_hi > ci_hi && (ci_hi = cone_hi)
    end

    # Safety guard (the maximizing cone (r*, s*) always accepts the sample identified set)
    if !isfinite(ci_lo) || !isfinite(ci_hi)
        ci_lo, ci_hi = id_lb, id_ub
    end

    (ci_lower = ci_lo, ci_upper = ci_hi,
     id_lb = id_lb, id_ub = id_ub, theta = theta)
end

# Retained alias for internal callers
_deltarm_robust_ci(betahat::Vector{T}, sigma::Matrix{T}, p::Int, q::Int;
                   Mbar::T=one(T), l_vec::Vector{T}=_basis_vector(1, q, T),
                   alpha::T=T(0.05)) where {T<:AbstractFloat} =
    _deltarm_arp_hybrid_ci(betahat, sigma, p, q; Mbar=Mbar, l_vec=l_vec, alpha=alpha)

# =============================================================================
# Breakdown values
# =============================================================================

# Smallest bound value at which the robust CI covers 0 (bisection; the CI is
# nested-increasing in the bound for both restrictions in practice).
function _honest_breakdown(ci_at::Function, ::Type{T}) where {T<:AbstractFloat}
    covers = function (m::T)
        lo, hi = ci_at(m)
        lo <= zero(T) <= hi
    end
    covers(zero(T)) && return zero(T)
    m_hi = one(T)
    n_expand = 0
    while !covers(m_hi) && n_expand < 60
        m_hi *= 2
        n_expand += 1
    end
    covers(m_hi) || return T(Inf)
    m_lo = zero(T)
    for _ in 1:48
        mid = (m_lo + m_hi) / 2
        if covers(mid)
            m_hi = mid
        else
            m_lo = mid
        end
    end
    (m_lo + m_hi) / 2
end

# =============================================================================
# Core API — (betahat, sigma)
# =============================================================================

"""
    sensitivity_honest_did(betahat, sigma; num_pre, num_post, restriction=:rm,
                           Mbar=1.0, M=0.0, l_vec=nothing,
                           conf_level=DEFAULT_CI_MICRO) -> NamedTuple

Rambachan-Roth (2023) robust confidence set for `theta = l_vec'tau_post` from
event-study coefficients `betahat = [beta_pre; beta_post]` (reference period
omitted) with joint covariance `sigma`.

# Arguments
- `betahat::AbstractVector{<:Real}`: `num_pre + num_post` event-study coefficients, pre first.
- `sigma::AbstractMatrix{<:Real}`: joint covariance matrix of `betahat`.

# Keyword Arguments
- `num_pre::Int`: number of pre-treatment coefficients in `betahat` (`>= 1`).
- `num_post::Int`: number of post-treatment coefficients in `betahat` (`>= 1`).
- `restriction::Symbol=:rm`: `:rm` (relative magnitudes ``\\Delta^{\\text{RM}}(\\bar{M})``) or `:sd` (second differences ``\\Delta^{\\text{SD}}(M)``).
- `Mbar::Real=1.0`: relative-magnitudes bound (dimensionless; used when `restriction=:rm`).
- `M::Real=0.0`: smoothness bound in outcome units (used when `restriction=:sd`).
- `l_vec::Union{Nothing,AbstractVector{<:Real}}=nothing`: weights on the post-period effects (defaults to `e_1`).
- `conf_level::Real=DEFAULT_CI_MICRO`: confidence level (default `0.90`).

# Returns
NamedTuple with `ci_lower`, `ci_upper`, `theta` (point estimate of the target),
`original_ci_lower/upper` (conventional CI ignoring trend violations),
`breakdown` (smallest bound at which the robust CI covers 0), `restriction`,
and `method` (`:flci` for `:sd`, `:arp_hybrid` for `:rm`).

For `:rm` the CI uses the uniformly valid Andrews-Roth-Pakes (2023) conditional-hybrid
(C-LF) moment-inequality confidence set across the union of relative-magnitude cones.
For `:sd` it is the Armstrong-Kolesár FLCI, matching the R package's `findOptimalFLCI`.

# References
- Rambachan, A. & Roth, J. (2023). *Review of Economic Studies* 90(5), 2555-2591.
- Armstrong, T. & Kolesár, M. (2018). *Econometrica* 86(2), 655-683.
"""
function sensitivity_honest_did(betahat::AbstractVector{<:Real}, sigma::AbstractMatrix{<:Real};
                    num_pre::Int, num_post::Int,
                    restriction::Symbol=:rm,
                    Mbar::Real=1.0, M::Real=0.0,
                    l_vec::Union{Nothing,AbstractVector{<:Real}}=nothing,
                    conf_level::Real=DEFAULT_CI_MICRO)
    _validate_conf_level(conf_level)
    T = float(promote_type(eltype(betahat), eltype(sigma)))
    p, q = num_pre, num_post
    length(betahat) == p + q ||
        throw(ArgumentError("betahat must have num_pre + num_post = $(p+q) elements"))
    size(sigma) == (p + q, p + q) ||
        throw(ArgumentError("sigma must be $(p+q)x$(p+q)"))
    p >= 1 || throw(ArgumentError("need at least one pre-treatment coefficient"))
    q >= 1 || throw(ArgumentError("need at least one post-treatment coefficient"))
    restriction in (:rm, :sd) ||
        throw(ArgumentError("restriction must be :rm or :sd; got :$restriction"))
    (isfinite(Mbar) && Mbar >= 0) ||
        throw(ArgumentError("Mbar must be finite and non-negative, got $Mbar"))
    (isfinite(M) && M >= 0) ||
        throw(ArgumentError("M must be finite and non-negative, got $M"))

    b = Vector{T}(betahat)
    S = Matrix{T}(sigma)
    lv = l_vec === nothing ? _basis_vector(1, q, T) : Vector{T}(l_vec)
    length(lv) == q || throw(ArgumentError("l_vec must have num_post = $q elements"))
    alpha = one(T) - T(conf_level)

    theta = dot(lv, b[(p+1):(p+q)])
    sd_conv = sqrt(max(dot(lv, S[(p+1):(p+q), (p+1):(p+q)] * lv), zero(T)))
    z = T(quantile(Normal(), 1 - alpha / 2))
    orig_lo = theta - z * sd_conv
    orig_hi = theta + z * sd_conv

    if restriction == :rm
        prep = _deltarm_arp_prep(S, p, q, lv)
        r = _deltarm_arp_hybrid_ci(b, S, p, q; Mbar=T(Mbar), l_vec=lv, alpha=alpha, prep=prep)
        bd = _honest_breakdown(T) do m
            rr = _deltarm_arp_hybrid_ci(b, S, p, q; Mbar=m, l_vec=lv, alpha=alpha, prep=prep)
            (rr.ci_lower, rr.ci_upper)
        end
        return (ci_lower = r.ci_lower, ci_upper = r.ci_upper, theta = theta,
                original_ci_lower = orig_lo, original_ci_upper = orig_hi,
                breakdown = bd, restriction = :rm, Mbar = T(Mbar), M = T(M),
                method = :arp_hybrid)
    else
        r = _flci_delta_sd(b, S, p, q; M=T(M), l_vec=lv, alpha=alpha)
        bd = _honest_breakdown(T) do m
            rr = _flci_delta_sd(b, S, p, q; M=m, l_vec=lv, alpha=alpha)
            (rr.ci_lower, rr.ci_upper)
        end
        return (ci_lower = r.ci_lower, ci_upper = r.ci_upper, theta = r.theta,
                original_ci_lower = orig_lo, original_ci_upper = orig_hi,
                breakdown = bd, restriction = :sd, Mbar = T(Mbar), M = T(M),
                method = :flci)
    end
end

# =============================================================================
# Dispatch — DIDResult / EventStudyLP
# =============================================================================

# Assemble (betahat, sigma, pre/post indices) from an event-study layout.
function _honest_assemble(att::Vector{T}, se::Vector{T}, event_times::Vector{Int},
                          reference_period::Int,
                          att_vcov::Union{Matrix{T},Nothing}) where {T<:AbstractFloat}
    valid = findall(i -> isfinite(att[i]) && event_times[i] != reference_period,
                    eachindex(att))
    pre_idx = [i for i in valid if event_times[i] < reference_period]
    post_idx = [i for i in valid if event_times[i] > reference_period]
    isempty(pre_idx) &&
        throw(ArgumentError("honest_did requires at least one pre-treatment coefficient " *
                            "(event time before the reference period $reference_period)"))
    isempty(post_idx) &&
        throw(ArgumentError("No post-treatment periods found. Cannot compute honest DiD."))

    ord = vcat(pre_idx, post_idx)
    betahat = att[ord]
    if att_vcov === nothing
        @warn "no joint event-study covariance available; using a diagonal Σ from the " *
              "per-period standard errors — cross-period covariance is ignored"
        sigma = Matrix{T}(Diagonal(se[ord] .^ 2))
    else
        sigma = att_vcov[ord, ord]
    end
    (betahat, sigma, length(pre_idx), length(post_idx), event_times[post_idx],
     att[post_idx], se[post_idx])
end

function _honest_did_eventstudy(att::Vector{T}, se::Vector{T}, event_times::Vector{Int},
                                reference_period::Int,
                                att_vcov::Union{Matrix{T},Nothing};
                                restriction::Symbol, Mbar::T, M::T,
                                conf_level::T) where {T<:AbstractFloat}
    betahat, sigma, p, q, post_times, post_att, post_se =
        _honest_assemble(att, se, event_times, reference_period, att_vcov)

    z = T(quantile(Normal(), 1 - (1 - conf_level) / 2))
    robust_lo = Vector{T}(undef, q)
    robust_hi = Vector{T}(undef, q)
    orig_lo = Vector{T}(undef, q)
    orig_hi = Vector{T}(undef, q)
    breakdown = T(Inf)

    for k in 1:q
        res = sensitivity_honest_did(betahat, sigma; num_pre=p, num_post=q,
                         restriction=restriction, Mbar=Mbar, M=M,
                         l_vec=_basis_vector(k, q, T), conf_level=conf_level)
        robust_lo[k] = res.ci_lower
        robust_hi[k] = res.ci_upper
        orig_lo[k] = res.original_ci_lower
        orig_hi[k] = res.original_ci_upper
        breakdown = min(breakdown, res.breakdown)
    end

    HonestDiDResult{T}(
        Mbar, robust_lo, robust_hi, orig_lo, orig_hi,
        breakdown, post_times, post_att, conf_level,
        restriction, M, restriction == :sd ? :flci : :arp_hybrid
    )
end

"""
    sensitivity_honest_did(result::DIDResult; restriction=:rm, Mbar=1.0, M=0.0, conf_level=DEFAULT_CI_MICRO) -> HonestDiDResult

Rambachan-Roth (2023) sensitivity analysis for a DiD event-study result. Runs
the robust confidence set for every post-treatment period (target `l_vec = e_k`)
and reports the per-period robust CIs plus the breakdown value (smallest bound
at which any post-period robust CI covers zero).

Uses the joint event-study covariance `result.att_vcov` when available;
otherwise falls back to a diagonal covariance built from the per-period
standard errors (with a warning).

!!! note "base_period=:varying excludes the adjacent-period placebo"
    Rambachan-Roth define `betahat = [beta_pre; beta_post]` relative to a **single
    normalized** reference period, and the ``\\Delta`` sets and FLCI construction are
    written against that normalization. Under `base_period=:universal` the `e = -1` cell is
    a structural zero and is correctly dropped. Under `:varying` it is an *estimated*
    adjacent-period placebo (each cell carries its own base period), so there is no common
    normalization and the RR transform does not apply to it unchanged — it is excluded here
    and a warning is issued. [`test_pretrend`](@ref) *does* include it, so the two report
    pre-period evidence on different coefficient sets by design. Re-run with
    `base_period=:universal` if you want the sensitivity analysis and the pre-trend test to
    use the same pre-periods.

# Examples
```julia
did = estimate_did(pd, :y, :treat)
h = sensitivity_honest_did(did; restriction=:rm, Mbar=1.0)
h.breakdown_value  # smallest Mbar that overturns significance
```
"""
function sensitivity_honest_did(result::DIDResult{T}; restriction::Symbol=:rm,
                    Mbar::Real=1.0, M::Real=0.0,
                    conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    if result.base_period == :varying &&
       any(e -> e == result.reference_period, result.event_times)
        @warn "base_period=:varying estimates ATT at e=$(result.reference_period) (the " *
              "adjacent-period placebo), but sensitivity_honest_did excludes it: Rambachan-Roth " *
              "normalize all pre-period coefficients against ONE reference period, which " *
              "a varying base does not provide. test_pretrend does include it, so the two " *
              "use different pre-periods. Use base_period=:universal for a common " *
              "normalization."
    end
    _honest_did_eventstudy(result.att, result.se, result.event_times,
                           result.reference_period, result.att_vcov;
                           restriction=restriction, Mbar=T(Mbar), M=T(M),
                           conf_level=T(conf_level))
end

"""
    sensitivity_honest_did(result::EventStudyLP; restriction=:rm, Mbar=1.0, M=0.0, conf_level=DEFAULT_CI_MICRO)

Rambachan-Roth (2023) sensitivity analysis for an event-study LP result. The
cross-horizon covariance is not stored for LP event studies, so a diagonal
covariance from the per-horizon standard errors is used (with a warning).
"""
function sensitivity_honest_did(result::EventStudyLP{T}; restriction::Symbol=:rm,
                    Mbar::Real=1.0, M::Real=0.0,
                    conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    _honest_did_eventstudy(result.coefficients, result.se, result.event_times,
                           result.reference_period, nothing;
                           restriction=restriction, Mbar=T(Mbar), M=T(M),
                           conf_level=T(conf_level))
end

"""
    sensitivity_honest_did(result::LPDiDResult; restriction=:rm, Mbar=1.0, M=0.0, conf_level=DEFAULT_CI_MICRO)

Rambachan-Roth (2023) sensitivity analysis for an LP-DiD result. Uses a diagonal
covariance from the per-horizon standard errors (with a warning).
"""
function sensitivity_honest_did(result::LPDiDResult{T}; restriction::Symbol=:rm,
                    Mbar::Real=1.0, M::Real=0.0,
                    conf_level::Real=DEFAULT_CI_MICRO) where {T<:AbstractFloat}
    _validate_conf_level(conf_level)
    _honest_did_eventstudy(result.coefficients, result.se, result.event_times,
                           result.reference_period, nothing;
                           restriction=restriction, Mbar=T(Mbar), M=T(M),
                           conf_level=T(conf_level))
end
