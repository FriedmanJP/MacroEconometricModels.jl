# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DGP-01 (#790) / DGP-10 (#799): one GARCH-family simulator plus SV,
# multivariate-GARCH and MIDAS simulators. Every simulator returns the
# conditional-variance path the old fixtures discarded.


"""
    dgp_garch_family(rng=Random.default_rng(); kind=:garch, omega=0.02,
                     alpha=0.08, beta=0.88, gamma=0.06, delta=1.5, d=0.4,
                     theta=-0.05, mu=0.0, dist=:normal, nu=8.0, T=3000,
                     burn=500, seed=nothing) -> NamedTuple

Simulate univariate conditional-heteroskedasticity processes across ARCH, GARCH, EGARCH,
GJR-GARCH, APARCH, IGARCH, CGARCH, FIGARCH, and FIEGARCH specifications, returning both
the return series and the exact latent conditional-variance path.

# Keyword Arguments
- `kind::Symbol=:garch`: volatility family (`:arch`, `:garch`, `:egarch`, `:gjr`, `:aparch`, `:igarch`, `:cgarch`, `:figarch`, or `:fiegarch`).
- `omega::Float64=0.02`: baseline variance (or log-variance for `:egarch`) intercept.
- `alpha::Float64=0.08`: ARCH / news-impact parameter.
- `beta::Float64=0.88`: GARCH persistence parameter (ignored when `kind == :arch`).
- `gamma::Float64=0.06`: asymmetry / leverage parameter for `:gjr`, `:egarch`, and `:aparch`.
- `delta::Float64=1.5`: power exponent for `:aparch`.
- `d::Float64=0.4`: fractional integration parameter for `:figarch` and `:fiegarch`.
- `theta::Float64=-0.05`: sign-asymmetry parameter for `:fiegarch`.
- `mu::Float64=0.0`: conditional mean return.
- `dist::Symbol=:normal`: standardized shock distribution (`:normal`, `:student_t`, or `:laplace`).
- `nu::Real=8.0`: degrees of freedom when `dist == :student_t`.
- `T::Int=3000`: retained sample length after burn-in.
- `burn::Int=500`: number of burn-in observations discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, h, eps)`.
"""
function dgp_garch_family(rng::AbstractRNG=Random.default_rng(); kind::Symbol=:garch,
                          omega::Float64=0.02, alpha::Float64=0.08,
                          beta::Float64=0.88, gamma::Float64=0.06,
                          delta::Float64=1.5, d::Float64=0.4,
                          theta::Float64=-0.05, mu::Float64=0.0,
                          dist::Symbol=:normal, nu::Real=8.0,
                          T::Int=3000, burn::Int=500,
                          seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    N = T + burn
    nu_f = Float64(nu)
    z = if dist === :normal
        randn(rng, N)
    elseif dist === :student_t
        rand(rng, TDist(nu_f), N) ./ sqrt(nu_f / (nu_f - 2))
    elseif dist === :laplace
        rand(rng, Laplace(0.0, 1 / sqrt(2)), N)
    else
        throw(ArgumentError("unknown dist :$dist (:normal|:student_t|:laplace)"))
    end
    y, h = zeros(N), zeros(N)
    # :arch has no beta term: neutralise it so the default beta=0.88 cannot
    # make a pure ARCH explosive (DGP-10 #799).
    beta_eff = kind === :arch ? 0.0 : beta
    h0 = omega / max(0.05, 1 - alpha - beta_eff)
    # All recursions floor the variance at 1e-8 (standard truncation: the
    # component-GARCH transient can otherwise dip below zero after a spike).
    if kind === :arch || kind === :garch || kind === :igarch || kind === :gjr
        h[1] = h0
        y[1] = mu + sqrt(h[1]) * z[1]
        for t in 2:N
            v = omega + alpha * (y[t - 1] - mu)^2 + beta_eff * h[t - 1]
            kind === :gjr && (v += gamma * (y[t - 1] < mu) * (y[t - 1] - mu)^2)
            h[t] = max(v, 1e-8)
            y[t] = mu + sqrt(h[t]) * z[t]
        end
    elseif kind === :egarch
        # omega is a log-variance intercept (often negative) and alpha+beta
        # routinely exceeds 1, so h0 is meaningless here: initialise at the
        # stationary log-variance mean (DGP-10 #799).
        lnh = beta < 1.0 ? omega / (1 - beta) : omega
        for t in 1:N
            h[t] = exp(lnh)
            y[t] = mu + sqrt(h[t]) * z[t]
            lnh = omega + alpha * (abs(z[t]) - sqrt(2 / pi)) +
                  gamma * z[t] + beta * lnh
        end
    elseif kind === :aparch
        s = h0^(delta / 2)
        for t in 1:N
            h[t] = s^(2 / delta)
            y[t] = mu + sqrt(h[t]) * z[t]
            s = omega + alpha * (abs(y[t] - mu) - gamma * (y[t] - mu))^delta +
                beta * s
        end
    elseif kind === :cgarch
        rho_p, phi_t = 0.99, 0.7  # permanent / transitory persistence
        q = h0
        h[1] = h0
        y[1] = mu + sqrt(h[1]) * z[1]
        for t in 2:N
            q = omega + rho_p * (q - omega) + phi_t * ((y[t - 1] - mu)^2 - h[t - 1])
            h[t] = max(q + alpha * ((y[t - 1] - mu)^2 - q) + beta * (h[t - 1] - q),
                       1e-8)
            y[t] = mu + sqrt(h[t]) * z[t]
        end
    elseif kind === :figarch || kind === :fiegarch
        # Truncated long-memory ARCH(∞): hyperbolic weights w_k ∝ k^-(1+d)
        # (right tail index of the FIGARCH expansion; summably truncated).
        trunc = 1000
        w = @. 1 / (1:trunc)^(1 + d)
        w ./= sum(w) * 2
        h[1] = h0
        y[1] = mu + sqrt(h[1]) * z[1]
        for t in 2:N
            m = min(t - 1, trunc)
            arch_inf = sum(w[1:m] .* (y[t - m:t - 1] .- mu) .^ 2)
            hh = omega / (1 - beta) + (kind === :figarch ? arch_inf :
                                       arch_inf * exp(theta * sign(y[t - 1] - mu)))
            h[t] = max(hh, 1e-8)
            y[t] = mu + sqrt(h[t]) * z[t]
        end
    else
        throw(ArgumentError("unknown kind :$kind"))
    end
    keep = (burn + 1):N
    return (y=y[keep], h=h[keep], eps=z[keep])
end

"""
    dgp_sv(rng=Random.default_rng(); mu=-0.5, phi=0.95, sigma_eta=0.2,
           rho_lev=0.0, nu=Inf, T=1500, burn=200, seed=nothing) -> NamedTuple

Simulate a univariate stochastic-volatility model ``y_t = \\exp(h_t / 2)\\varepsilon_t``,
``h_t = \\mu + \\phi(h_{t-1} - \\mu) + \\sigma_\\eta \\eta_t`` with optional leverage
and heavy-tailed return innovations.

# Keyword Arguments
- `mu::Float64=-0.5`: unconditional log-variance mean.
- `phi::Float64=0.95`: AR(1) persistence of log-volatility.
- `sigma_eta::Float64=0.2`: volatility-of-volatility standard deviation.
- `rho_lev::Float64=0.0`: leverage correlation ``\\operatorname{corr}(\\varepsilon_t, \\eta_t)`` (Gaussian shocks).
- `nu::Real=Inf`: Student-`t` degrees of freedom (`Inf` for Gaussian shocks).
- `T::Int=1500`: retained sample length after burn-in.
- `burn::Int=200`: number of burn-in observations discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, h)`.
"""
function dgp_sv(rng::AbstractRNG=Random.default_rng(); mu::Float64=-0.5, phi::Float64=0.95,
                sigma_eta::Float64=0.2, rho_lev::Float64=0.0,
                nu::Real=Inf, T::Int=1500, burn::Int=200,
                seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    nu_f = Float64(nu)
    N = T + burn
    h = zeros(N)
    h[1] = mu
    y = zeros(N)
    for t in 1:N
        eta = randn(rng)
        ep = rho_lev * eta + sqrt(1 - rho_lev^2) * randn(rng)
        if !isinf(nu_f)
            ep = rand(rng, TDist(nu_f)) / sqrt(nu_f / (nu_f - 2))
            eta = randn(rng)
        end
        t > 1 && (h[t] = mu + phi * (h[t - 1] - mu) + sigma_eta * eta)
        y[t] = exp(h[t] / 2) * ep
    end
    keep = (burn + 1):N
    return (y=y[keep], h=h[keep])
end

"""
    dgp_mgarch(rng=Random.default_rng(); kind=:ccc, n_vars=2, T=1000,
               R=[1.0 0.4; 0.4 1.0], a=0.05, b=0.9, C=nothing, A=nothing,
               B=nothing, burn=200, seed=nothing) -> NamedTuple

Simulate a multivariate GARCH process (`:ccc`, `:dcc`, or `:bekk`) returning both the
``T \\times n_{\\text{vars}}`` return matrix and the exact ``T \\times n_{\\text{vars}} \\times n_{\\text{vars}}``
conditional covariance path.

# Keyword Arguments
- `kind::Symbol=:ccc`: multivariate GARCH specification (`:ccc`, `:dcc`, or `:bekk`).
- `n_vars::Int=2`: number of return series.
- `T::Int=1000`: retained sample length after burn-in.
- `R=[1.0 0.4; 0.4 1.0]`: constant or unconditional correlation matrix for `:ccc` and `:dcc`.
- `a::Float64=0.05`: DCC news parameter for `:dcc`.
- `b::Float64=0.9`: DCC persistence parameter for `:dcc`.
- `C=nothing`: lower-triangular intercept matrix for `:bekk` (defaults to `0.3 I`).
- `A=nothing`: ARCH matrix for `:bekk` (defaults to `0.25 I`).
- `B=nothing`: GARCH persistence matrix for `:bekk` (defaults to `0.9 I`).
- `burn::Int=200`: number of burn-in observations discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(Y, H, R)`.
"""
function dgp_mgarch(rng::AbstractRNG=Random.default_rng(); kind::Symbol=:ccc, n_vars::Int=2,
                    T::Int=1000, R=[1.0 0.4; 0.4 1.0], a::Float64=0.05,
                    b::Float64=0.9, C=nothing, A=nothing, B=nothing,
                    burn::Int=200, seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    n = n_vars
    Rm = Matrix{Float64}(R)
    N = T + burn
    Y = zeros(N, n)
    H = zeros(N, n, n)
    if kind === :ccc
        gs = [dgp_garch_family(rng; T=N, burn=0) for _ in 1:n]
        Lr = cholesky(Symmetric(Rm)).L
        for t in 1:N
            Dt = Diagonal([sqrt(gs[j].h[t]) for j in 1:n])
            H[t, :, :] = Dt * Rm * Dt
            Y[t, :] = Dt * Lr * randn(rng, n)
        end
    elseif kind === :dcc
        gs = [dgp_garch_family(rng; T=N, burn=0) for _ in 1:n]
        Qb = copy(Rm)
        for t in 1:N
            Dt = Diagonal([sqrt(gs[j].h[t]) for j in 1:n])
            z = [gs[j].eps[t] for j in 1:n]
            Qb = (1 - a - b) * Rm + a * (z * z') + b * Qb
            dq = Diagonal(1 ./ sqrt.(diag(Qb)))
            Rt = dq * Qb * dq
            H[t, :, :] = Dt * Rt * Dt
            Y[t, :] = cholesky(Symmetric(H[t, :, :])).L * randn(rng, n)
        end
    elseif kind === :bekk
        Cm = C === nothing ? Matrix{Float64}(0.3 * I, n, n) : Matrix{Float64}(C)
        Am = A === nothing ? Matrix{Float64}(0.25 * I, n, n) : Matrix{Float64}(A)
        Bm = B === nothing ? Matrix{Float64}(0.9 * I, n, n) : Matrix{Float64}(B)
        Ht = Cm * Cm'
        for t in 1:N
            H[t, :, :] = Ht
            e = cholesky(Symmetric(Ht)).L * randn(rng, n)
            Y[t, :] = e
            Ht = Cm * Cm' + Am * (e * e') * Am' + Bm * Ht * Bm'
        end
    else
        throw(ArgumentError("unknown kind :$kind (ccc|dcc|bekk)"))
    end
    keep = (burn + 1):N
    return (Y=Y[keep, :], H=H[keep, :, :], R=Rm)
end

"""
    dgp_midas(rng=Random.default_rng(); m=3, K=12, T=200, theta=[-0.5],
              kind=:expalmon, beta=1.0, rho=0.5, sigma=0.5,
              seed=nothing) -> NamedTuple

Simulate a Mixed-Data Sampling (MIDAS) regression ``y_t = \\beta \\sum_{k=1}^{K} w_k x_{tm - k + 1} + e_t``
with high-frequency AR(1) regressor `x` and normalized parametric lag weights.

# Keyword Arguments
- `m::Int=3`: high-frequency observations per low-frequency period.
- `K::Int=12`: number of high-frequency lags in the MIDAS polynomial.
- `T::Int=200`: number of low-frequency observations.
- `theta=[-0.5]`: lag-weight shape parameter vector.
- `kind::Symbol=:expalmon`: weighting scheme (`:expalmon`, `:beta2`, or `:almon`).
- `beta::Float64=1.0`: overall MIDAS slope parameter.
- `rho::Float64=0.5`: high-frequency AR(1) persistence of `x`.
- `sigma::Float64=0.5`: low-frequency regression noise standard deviation.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, x_hf, w_true, beta)`.
"""
function dgp_midas(rng::AbstractRNG=Random.default_rng(); m::Int=3, K::Int=12, T::Int=200,
                   theta=[-0.5], kind::Symbol=:expalmon, beta::Float64=1.0,
                   rho::Float64=0.5, sigma::Float64=0.5,
                   seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    th = Vector{Float64}(theta)
    N = T * m
    x = zeros(N)
    for t in 2:N
        x[t] = rho * x[t - 1] + randn(rng)
    end
    ks = 1:K
    w = if kind === :expalmon
        exp.(th[1] .* ks .+ (length(th) > 1 ? th[2] .* ks .^ 2 : 0.0))
    elseif kind === :beta2
        a, b = exp(th[1]), exp(length(th) > 1 ? th[2] : 0.0)
        (ks ./ K) .^ (a - 1) .* (1 .- ks ./ K) .^ (b - 1)
    elseif kind === :almon
        v = zeros(K)
        Pp = length(th)
        for (j, kj) in enumerate(ks)
            v[j] = sum(th[i] * kj^(i - 1) for i in 1:Pp)
        end
        exp.(v)
    else
        throw(ArgumentError("unknown kind :$kind (expalmon|beta2|almon)"))
    end
    w ./= sum(w)
    y = zeros(T)
    for t in 1:T
        hi = t * m
        y[t] = beta * sum(w[k] * x[hi - k + 1] for k in 1:K if hi - k + 1 >= 1) +
               sigma * randn(rng)
    end
    return (y=y, x_hf=x, w_true=w, beta=beta)
end
