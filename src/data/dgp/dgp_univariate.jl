# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DGP-01 (#790) / DGP-09 (#798) / DGP-12 (#801): univariate, trend-cycle,
# state-space and hypothesis-test-pair simulators.


"""
    dgp_arima(rng=Random.default_rng(); phi=Float64[], theta=Float64[], d=0,
              Phi=Float64[], Theta=Float64[], s=0, c=0.0, sigma=1.0,
              T=500, burn=200, seed=nothing) -> NamedTuple

Simulate a univariate (seasonal) ARIMA process with Gaussian innovations
``e_t \\sim \\mathcal{N}(0, \\sigma^2)``, `d` integration orders, and optional seasonal
AR/MA polynomials at period `s`.

# Keyword Arguments
- `phi=Float64[]`: non-seasonal AR coefficients.
- `theta=Float64[]`: non-seasonal MA coefficients.
- `d::Int=0`: order of integration (cumulative sums applied after ARMA filtering).
- `Phi=Float64[]`: seasonal AR coefficients at multiples of lag `s`.
- `Theta=Float64[]`: seasonal MA coefficients at multiples of lag `s`.
- `s::Int=0`: seasonal period.
- `c::Float64=0.0`: constant drift/intercept in the stationary ARMA core.
- `sigma::Float64=1.0`: innovation standard deviation.
- `T::Int=500`: retained sample length after burn-in.
- `burn::Int=200`: number of burn-in observations discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, phi, theta, d, Phi, Theta, s, c, sigma)`.
"""
function dgp_arima(rng::AbstractRNG=Random.default_rng(); phi=Float64[], theta=Float64[], d::Int=0,
                   Phi=Float64[], Theta=Float64[], s::Int=0,
                   c::Float64=0.0, sigma::Float64=1.0,
                   T::Int=500, burn::Int=200,
                   seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    ph, th = Vector{Float64}(phi), Vector{Float64}(theta)
    PH, TH = Vector{Float64}(Phi), Vector{Float64}(Theta)
    p, q = length(ph), length(th)
    P, Q = length(PH), length(TH)
    maxlag = max(p, q, s * max(P, Q, 1))
    N = T + burn
    e = sigma .* randn(rng, N + maxlag)
    xb = zeros(maxlag)  # pre-sample buffer (burn-in discards its influence)
    x = zeros(N)
    for t in 1:N
        v = c + e[maxlag + t]
        for i in 1:p
            v += ph[i] * (t - i >= 1 ? x[t - i] : xb[maxlag + t - i])
        end
        for j in 1:q
            v += th[j] * e[maxlag + t - j]
        end
        for k in 1:P
            v += PH[k] * (t - k * s >= 1 ? x[t - k * s] : xb[maxlag + t - k * s])
        end
        for k in 1:Q
            v += TH[k] * e[maxlag + t - k * s]
        end
        x[t] = v
    end
    y = copy(x)
    for _ in 1:d
        y = cumsum(y)
    end
    return (y=y[(burn + 1):end], phi=ph, theta=th, d=d, Phi=PH, Theta=TH, s=s,
            c=c, sigma=sigma)
end

"""
    dgp_trend_cycle(rng=Random.default_rng(); trend=:rw, drift=0.1,
                    period=16.0, rho=0.9, sigma_trend=0.3, sigma_cycle=1.0,
                    sigma_noise=0.2, T=400, seed=nothing) -> NamedTuple

Simulate an additive trend-cycle-noise series with a random-walk-with-drift (`:rw`) or
linear (`:linear`) trend and an AR(2) stochastic cycle with complex roots
``\\phi_1 = 2\\rho\\cos(2\\pi/\\text{period})``, ``\\phi_2 = -\\rho^2``.

# Keyword Arguments
- `trend::Symbol=:rw`: trend component specification (`:rw` or `:linear`).
- `drift::Float64=0.1`: per-period trend drift or slope.
- `period::Float64=16.0`: cycle period in sample observations.
- `rho::Float64=0.9`: cycle damping modulus in `(0, 1)`.
- `sigma_trend::Float64=0.3`: trend innovation standard deviation for `:rw`.
- `sigma_cycle::Float64=1.0`: cycle innovation standard deviation.
- `sigma_noise::Float64=0.2`: measurement noise standard deviation.
- `T::Int=400`: sample length.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, trend, cycle, phi)`.
"""
function dgp_trend_cycle(rng::AbstractRNG=Random.default_rng(); trend::Symbol=:rw, drift::Float64=0.1,
                         period::Float64=16.0, rho::Float64=0.9,
                         sigma_trend::Float64=0.3, sigma_cycle::Float64=1.0,
                         sigma_noise::Float64=0.2, T::Int=400,
                         seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    phi1 = 2 * rho * cos(2 * pi / period)
    phi2 = -rho^2
    tr = zeros(T)
    if trend === :rw
        for t in 2:T
            tr[t] = tr[t - 1] + drift + sigma_trend * randn(rng)
        end
    elseif trend === :linear
        tr = @. drift * (1:T)
    else
        throw(ArgumentError("unknown trend :$trend (rw|linear)"))
    end
    cy = zeros(T)
    cy[1] = sigma_cycle * randn(rng)
    t2 = 2 <= T ? 2 : 1
    cy[t2] = phi1 * cy[1] + sigma_cycle * randn(rng)
    for t in 3:T
        cy[t] = phi1 * cy[t - 1] + phi2 * cy[t - 2] + sigma_cycle * randn(rng)
    end
    y = tr + cy + sigma_noise .* randn(rng, T)
    return (y=y, trend=tr, cycle=cy, phi=[phi1, phi2])
end

"""
    dgp_ar2_peak(rng=Random.default_rng(); period=8.0, modulus=0.9,
                 sigma=1.0, T=1000, burn=200, seed=nothing) -> NamedTuple

Simulate an AR(2) process with a spectral peak at angular frequency ``2\\pi/\\text{period}``
and return its exact population spectral density on a 256-point grid in ``[0, \\pi]``.

# Keyword Arguments
- `period::Float64=8.0`: cycle period locating the spectral peak.
- `modulus::Float64=0.9`: complex-root modulus in `(0, 1)` controlling peak sharpness.
- `sigma::Float64=1.0`: innovation standard deviation.
- `T::Int=1000`: retained sample length after burn-in.
- `burn::Int=200`: number of burn-in observations discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, phi, freqs, spectrum)`.
"""
function dgp_ar2_peak(rng::AbstractRNG=Random.default_rng(); period::Float64=8.0, modulus::Float64=0.9,
                      sigma::Float64=1.0, T::Int=1000, burn::Int=200,
                      seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    w0 = 2 * pi / period
    phi = [2 * modulus * cos(w0), -modulus^2]
    d = dgp_arima(rng; phi=phi, sigma=sigma, T=T, burn=burn)
    grid = range(0, pi; length=256)
    spec = @. sigma^2 / (2 * pi) /
        abs2(1 - phi[1] * exp(-im * grid) - phi[2] * exp(-im * 2 * grid))
    return (y=d.y, phi=phi, freqs=collect(grid), spectrum=collect(spec))
end

"""
    dgp_lagged_pair(rng=Random.default_rng(); d=3, gain=2.0, T=1000,
                    burn=200, seed=nothing) -> NamedTuple

Simulate a bivariate lagged-transfer pair ``y_t = \\text{gain} \\cdot x_{t-d} + 0.5\\varepsilon_t``
with AR(1) input ``x_t`` for cross-spectral phase (``-d\\omega``) and gain recovery.

# Keyword Arguments
- `d::Int=3`: integer delay lag between `x` and `y`.
- `gain::Float64=2.0`: amplitude gain multiplier on ``x_{t-d}``.
- `T::Int=1000`: retained sample length after burn-in.
- `burn::Int=200`: number of burn-in observations discarded.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(x, y, d, gain)`.
"""
function dgp_lagged_pair(rng::AbstractRNG=Random.default_rng(); d::Int=3, gain::Float64=2.0,
                         T::Int=1000, burn::Int=200,
                         seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    N = T + burn
    x = zeros(N)
    for t in 2:N
        x[t] = 0.6 * x[t - 1] + randn(rng)
    end
    y = zeros(N)
    for t in (d + 1):N
        y[t] = gain * x[t - d] + 0.5 * randn(rng)
    end
    keep = (burn + 1):N
    return (x=x[keep], y=y[keep], d=d, gain=gain)
end

"""
    dgp_state_space(rng=Random.default_rng(); Z=[1.0;;], H=[0.5;;], T_mat=[0.9;;],
                    Q=[0.5;;], d=nothing, c=nothing, a1=nothing, T=300,
                    seed=nothing) -> NamedTuple

Simulate a linear Gaussian state-space model in Durbin–Koopman notation:
``\\alpha_{t+1} = c + T_{\\text{mat}} \\alpha_t + \\eta_t``,
``y_t = d + Z \\alpha_t + \\varepsilon_t``, with ``\\eta_t \\sim \\mathcal{N}(0, Q)``
and ``\\varepsilon_t \\sim \\mathcal{N}(0, H)``.

# Keyword Arguments
- `Z=[1.0;;]`: ``n \\times k`` observation loading matrix.
- `H=[0.5;;]`: ``n \\times n`` observation noise covariance matrix.
- `T_mat=[0.9;;]`: ``k \\times k`` state transition matrix.
- `Q=[0.5;;]`: ``k \\times k`` state innovation covariance matrix.
- `d=nothing`: length-``n`` observation intercept vector (defaults to zeros).
- `c=nothing`: length-``k`` state intercept vector (defaults to zeros).
- `a1=nothing`: length-``k`` initial state vector (defaults to zeros).
- `T::Int=300`: number of simulated time periods.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, x, Z, H, T, Q, d, c)`.
"""
function dgp_state_space(rng::AbstractRNG=Random.default_rng();
                         Z=[1.0;;], H=[0.5;;], T_mat=[0.9;;], Q=[0.5;;],
                         d=nothing, c=nothing, a1=nothing, T::Int=300,
                         seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    Zm, Hm = Matrix{Float64}(Z), Matrix{Float64}(H)
    Tm, Qm = Matrix{Float64}(T_mat), Matrix{Float64}(Q)
    k, n = size(Tm, 1), size(Zm, 1)
    cv = c === nothing ? zeros(k) : Vector{Float64}(c)
    dv = d === nothing ? zeros(n) : Vector{Float64}(d)
    Lq = cholesky(Symmetric(Qm)).L
    Lh = cholesky(Symmetric(Hm)).L
    x = a1 === nothing ? zeros(k) : Vector{Float64}(a1)
    X = zeros(T, k)
    Y = zeros(T, n)
    for t in 1:T
        x = cv + Tm * x + Lq * randn(rng, k)
        X[t, :] .= x
        Y[t, :] .= dv + Zm * x + Lh * randn(rng, n)
    end
    return (y=Y, x=X, Z=Zm, H=Hm, T=Tm, Q=Qm, d=dv, c=cv)
end

"""
    dgp_unit_root_pair(rng=Random.default_rng(); kind=:adf, T=200, phi=0.5,
                       break_at=0.5, deterministic=:constant, rho=0.9,
                       N=20, csd=false, seed=nothing) -> NamedTuple

Generate a matched null/alternative pair `(h0, h1, truth)` for hypothesis-test size and
power verification across unit-root, structural-break, cointegration, causality, panel,
normality, and heteroskedasticity test families.

# Keyword Arguments
- `kind::Symbol=:adf`: test family (`:adf`, `:kpss`, `:trend`, `:break_level`, `:break_trend`, `:seasonal`, `:fourier`, `:explosive`, `:cointegrated_pair`, `:granger`, `:panel_ur`, `:nongaussian`, or `:heteroskedastic_groups`).
- `T::Int=200`: sample length.
- `phi::Float64=0.5`: stationary AR(1) persistence under the stationary arm.
- `break_at::Float64=0.5`: fractional structural-break or bubble-onset location.
- `deterministic::Symbol=:constant`: deterministic specification (`:none`, `:constant`, or `:trend`).
- `rho::Float64=0.9`: stationary panel AR(1) persistence for `:panel_ur`.
- `N::Int=20`: number of cross-sectional units for `:panel_ur`.
- `csd::Bool=false`: include a common cross-sectional factor for `:panel_ur` when `true`.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(h0, h1, truth)`.
"""
function dgp_unit_root_pair(rng::AbstractRNG=Random.default_rng(); kind::Symbol=:adf, T::Int=200,
                            phi::Float64=0.5, break_at::Float64=0.5,
                            deterministic::Symbol=:constant, rho::Float64=0.9,
                            N::Int=20, csd::Bool=false,
                            seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    br = round(Int, break_at * T)
    det = t -> deterministic === :trend ? 0.1 * t :
               deterministic === :constant ? 1.0 : 0.0
    rw(n) = cumsum(randn(rng, n))
    ar1(n, p) = (x = zeros(n); for t in 2:n
        x[t] = p * x[t - 1] + randn(rng); end; x)
    truth = (; kind=kind, break_at=br)
    if kind === :adf
        h0 = rw(T) .+ det.(1:T)
        h1 = ar1(T, phi) .+ det.(1:T)
    elseif kind === :kpss
        h1 = rw(T) .+ det.(1:T)
        h0 = ar1(T, phi) .+ det.(1:T)
    elseif kind === :trend
        h0 = cumsum(ones(T) .+ randn(rng, T))
        h1 = det.(1:T) .+ ar1(T, phi)
    elseif kind === :break_level
        h0 = rw(T); h0[(br + 1):end] .+= 3.0
        h1 = ar1(T, phi); h1[(br + 1):end] .+= 3.0
    elseif kind === :break_trend
        h0 = rw(T) + 0.05 * (1:T)
        h1 = 0.05 * (1:T) + ar1(T, phi)
        step = collect((br + 1):T) .- br  # (: binds tighter than .-; parenthesise)
        h1[(br + 1):end] .+= 0.1 .* step
    elseif kind === :seasonal
        seas = @. 2 * sin(2 * pi * (1:T) / 4)
        h0 = cumsum(randn(rng, T)) + seas
        h1 = seas + 0.5 * randn(rng, T)
    elseif kind === :fourier
        sm = @. 2 * sin(2 * pi * (1:T) / 200)
        h0 = rw(T)
        h1 = sm + ar1(T, phi)
    elseif kind === :explosive
        h0 = rw(T)
        h1 = rw(T); seg = br:min(T, br + round(Int, 0.2T))
        h1[seg] = h1[br] .+ cumsum(1.02 .^ (1:length(seg)) .* randn(rng, length(seg)))
    elseif kind === :cointegrated_pair
        x = rw(T)
        h0 = (x, rw(T))
        h1 = (x, x + 0.5 * randn(rng, T))
        truth = (; kind=kind, break_at=br, beta=[1.0, -1.0])
    elseif kind === :granger
        y1 = ar1(T, 0.6)
        h0 = (y1, ar1(T, 0.6))
        y2 = zeros(T)
        for t in 2:T
            y2[t] = 0.5 * y2[t - 1] + 0.7 * y1[t - 1] + randn(rng)
        end
        h1 = (y1, y2)
    elseif kind === :panel_ur
        F = csd ? randn(rng, T) : zeros(T)
        h0 = cumsum(randn(rng, T, N), dims=1) .+ F
        h1 = hcat([ar1(T, rho) for _ in 1:N]...) .+ 0.2 .* F
    elseif kind === :nongaussian
        h0 = randn(rng, T)
        h1 = rand(rng, TDist(3), T) ./ sqrt(3)
    elseif kind === :heteroskedastic_groups
        h0 = (randn(rng, T), randn(rng, T))
        h1 = (randn(rng, T), 2 .* randn(rng, T))
    else
        throw(ArgumentError("unknown kind :$kind"))
    end
    return (h0=h0, h1=h1, truth=truth)
end
