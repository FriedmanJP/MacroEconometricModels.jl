# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Mixed-frequency Bayesian VAR (T251 / #350).

Schorfheide & Song (2015) cast the VAR at the **high** frequency and treat the
low-frequency series as latent high-frequency processes observed only at reference
periods, linked to the latent path by a deterministic temporal-aggregation rule. That is a
linear Gaussian state-space model with a periodic observation matrix and missing rows in
between, so a two-block Gibbs sampler alternates between

1. the VAR parameters `(B, Σ)` given the completed high-frequency path — the same conjugate
   Normal-Inverse-Wishart draw the conjugate BVAR uses, Minnesota dummies included; and
2. the latent high-frequency path given `(B, Σ)` — a Durbin-Koopman simulation smoother on
   the companion state with the observation rows present at each date.

Provides:
- `MFVARPosterior` — parameter draws plus the latent high-frequency paths
- `estimate_mfvar` — the Gibbs sampler
- `latent_path` — posterior mean and bands of the interpolated low-frequency series

References:
- Schorfheide, F. & Song, D. (2015). Real-Time Forecasting with a Mixed-Frequency VAR.
  *Journal of Business & Economic Statistics*, 33(3), 366-380.
- Mariano, R. S. & Murasawa, Y. (2003). A New Coincident Index of Business Cycles Based on
  Monthly and Quarterly Series. *Journal of Applied Econometrics*, 18(4), 427-443.
- Durbin, J. & Koopman, S. J. (2002). A Simple and Efficient Simulation Smoother for
  State Space Time Series Analysis. *Biometrika*, 89(3), 603-616.
"""


# =============================================================================
# Temporal aggregation
# =============================================================================

"""
    _mf_agg_weights(kind, m, ::Type{T}) -> Vector{T}

Temporal-aggregation weights linking a latent high-frequency series to its observed
low-frequency counterpart at a frequency ratio `m`. The observation at a reference date `t`
is `Σⱼ w[j]·z_{t-j+1}`.

- `:stock` — `[1]`; the low-frequency observation is the end-of-period level.
- `:flow` — `ones(m)`; the observation is the sum over the reference period.
- `:average` — `ones(m)/m`; the observation is the within-period mean.
- `:growth` — the Mariano-Murasawa (2003) triangular weights `[1, 2, …, m, …, 2, 1]/m` over
  `2m-1` high-frequency lags. This is the standard approximation for the low-frequency
  growth rate of a variable whose high-frequency log-level growth is `z`: the quarterly
  growth of a quarterly average is, to first order, that triangular filter of monthly
  growth rates.
"""
function _mf_agg_weights(kind::Symbol, m::Int, ::Type{T}) where {T<:AbstractFloat}
    m >= 1 || throw(ArgumentError("frequency ratio must be ≥ 1, got $m"))
    if kind === :stock
        return T[one(T)]
    elseif kind === :flow
        return ones(T, m)
    elseif kind === :average
        return fill(one(T) / T(m), m)
    elseif kind === :growth
        w = Vector{T}(undef, 2m - 1)
        for j in 1:(2m-1)
            w[j] = T(min(j, 2m - j)) / T(m)
        end
        return w
    end
    throw(ArgumentError(
        "aggregation must be :stock, :flow, :average or :growth, got :$kind"))
end

# =============================================================================
# Posterior container
# =============================================================================

"""
    MFVARPosterior{T}

Posterior draws from a mixed-frequency Bayesian VAR.

# Fields
- `B_draws::Array{T,3}` — `n_draws × k × n` VAR coefficients, `k = 1 + np`
- `Sigma_draws::Array{T,3}` — `n_draws × n × n` innovation covariances
- `Z_draws::Array{T,3}` — `n_draws × T_hf × n` latent **high-frequency** paths; for the
  high-frequency series these reproduce the data, for the low-frequency ones they are the
  interpolated series
- `data::Matrix{T}` — the input `T_hf × n` panel, `NaN` where unobserved
- `p::Int`, `n::Int`, `T_hf::Int` — lag order, variables, high-frequency sample length
- `low_freq::Vector{Int}` — column indices treated as low frequency
- `freq_ratio::Int` — high-frequency periods per low-frequency period
- `aggregation::Vector{Symbol}` — aggregation rule per low-frequency series
- `varnames::Vector{String}` — variable names
- `manifest::Union{ReproManifest,Nothing}=nothing` — optional reproducibility manifest (also accepted as a keyword argument in the convenience constructor)
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Keyword Arguments
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).
"""
struct MFVARPosterior{T<:AbstractFloat} <: AbstractBayesianResult
    B_draws::Array{T,3}
    Sigma_draws::Array{T,3}
    Z_draws::Array{T,3}
    data::Matrix{T}
    p::Int
    n::Int
    T_hf::Int
    low_freq::Vector{Int}
    freq_ratio::Int
    aggregation::Vector{Symbol}
    varnames::Vector{String}
    dates::Union{Nothing,Vector{String}}
    manifest::Union{ReproManifest,Nothing}
end

MFVARPosterior{T}(B_draws, Sigma_draws, Z_draws, data, p, n, T_hf, low_freq,
                  freq_ratio, aggregation, varnames;
                  dates=nothing, manifest=nothing) where {T<:AbstractFloat} =
    MFVARPosterior{T}(B_draws, Sigma_draws, Z_draws, data, p, n, T_hf, low_freq,
                      freq_ratio, aggregation, varnames, dates, manifest)

MFVARPosterior{T}(B_draws, Sigma_draws, Z_draws, data, p, n, T_hf, low_freq,
                  freq_ratio, aggregation, varnames,
                  manifest::Union{ReproManifest,Nothing}) where {T<:AbstractFloat} =
    MFVARPosterior{T}(B_draws, Sigma_draws, Z_draws, data, p, n, T_hf, low_freq,
                      freq_ratio, aggregation, varnames, nothing, manifest)

n_draws(post::MFVARPosterior) = size(post.B_draws, 1)

function Base.show(io::IO, post::MFVARPosterior{T}) where {T}
    n_lf = length(post.low_freq)
    spec = Any[
        "Variables"             post.n;
        "Lags"                  post.p;
        "High-freq. obs."       post.T_hf;
        "Low-freq. series"      n_lf == 0 ? "none (single frequency)" :
                                join(post.varnames[post.low_freq], ", ");
        "Frequency ratio"       post.freq_ratio;
        "Aggregation"           n_lf == 0 ? "—" : join(string.(post.aggregation), ", ");
        "Posterior draws"       n_draws(post)
    ]
    _pretty_table(io, spec;
        title = "Mixed-Frequency VAR (Schorfheide-Song)",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    if n_lf > 0
        mu, qs = latent_path(post)
        idx = unique(clamp.([1, post.T_hf ÷ 3, 2 * post.T_hf ÷ 3, post.T_hf], 1, post.T_hf))
        data = Matrix{Any}(undef, length(idx), 1 + 3 * n_lf)
        for (r, t) in enumerate(idx)
            data[r, 1] = t
            for (c, j) in enumerate(post.low_freq)
                data[r, 1 + 3(c-1) + 1] = _fmt(qs[t, j, 1])
                data[r, 1 + 3(c-1) + 2] = _fmt(mu[t, j])
                data[r, 1 + 3(c-1) + 3] = _fmt(qs[t, j, 3])
            end
        end
        labels = ["t"]
        for j in post.low_freq
            push!(labels, "$(post.varnames[j]) lo", "$(post.varnames[j])", "$(post.varnames[j]) hi")
        end
        _pretty_table(io, data;
            title = "Interpolated high-frequency path (16%/mean/84%)",
            column_labels = labels,
            alignment = vcat(:r, fill(:r, 3 * n_lf)),
        )
    end
    _manifest_footer(io, post.manifest)
    return nothing
end

# =============================================================================
# Observation-equation construction
# =============================================================================

"""
    _mf_obs_rows(t, data, low_freq, weights, n, L) -> (Z_t, y_t)

Observation matrix and vector at high-frequency date `t`. High-frequency series contribute
a unit row on `z_t`; a low-frequency series contributes a row only at its reference dates,
carrying its aggregation weights across the state's lag blocks. Dates at which nothing is
observed return an empty system, which the filter handles by propagating the prediction.
"""
function _mf_obs_rows(t::Int, data::Matrix{T}, is_low::Vector{Bool},
                      weights::Vector{Vector{T}}, n::Int, L::Int) where {T<:AbstractFloat}
    rows = Int[]
    for i in 1:n
        isnan(data[t, i]) && continue
        push!(rows, i)
    end
    isempty(rows) && return (zeros(T, 0, n * L), zeros(T, 0))

    Z = zeros(T, length(rows), n * L)
    yv = Vector{T}(undef, length(rows))
    for (r, i) in enumerate(rows)
        yv[r] = data[t, i]
        if is_low[i]
            w = weights[i]
            for (j, wj) in enumerate(w)
                # lag j-1 lives in state block j, variable i
                Z[r, (j-1)*n + i] = wj
            end
        else
            Z[r, i] = one(T)
        end
    end
    return Z, yv
end

# =============================================================================
# Carter-Kohn FFBS on the VAR companion state
# =============================================================================

"""
    _mf_companion(B, Sigma, n, p, L) -> (Tm, drift, Q)

Companion-form transition for the state `s_t = [z_t; z_{t-1}; …; z_{t-L+1}]`, with the VAR
intercept carried as a known drift and the singular state-noise covariance (only the top
`n` rows carry innovations).
"""
function _mf_companion(B::Matrix{T}, Sigma::Matrix{T}, n::Int, p::Int,
                       L::Int) where {T<:AbstractFloat}
    sd = n * L
    Tm = zeros(T, sd, sd)
    for lag in 1:p
        Tm[1:n, ((lag-1)*n+1):(lag*n)] = transpose(@view B[(2 + (lag-1)*n):(1 + lag*n), :])
    end
    L > 1 && (Tm[(n+1):sd, 1:(sd-n)] = Matrix{T}(I, sd - n, sd - n))
    drift = zeros(T, sd)
    drift[1:n] = @view B[1, :]
    Q = zeros(T, sd, sd)
    Q[1:n, 1:n] = Sigma
    return Tm, drift, Q
end

"""
    _mf_smooth_mean(data, Tm, Q, is_low, weights, n, L, P0; jitter) -> Matrix

Kalman filter plus Rauch-Tung-Striebel mean smoother on the companion state, with the
observation rows present at each date (none at non-reference dates) and **no** drift — the
routine is used on a differenced series in which the drift cancels. Returns `E[s_t | y_{1:T}]`
as a `T × sd` matrix.

Only the smoothed mean is needed: the Durbin-Koopman construction supplies the sampling
variability separately, which is why no backward covariance recursion appears here.
"""
function _mf_smooth_mean(data::Matrix{T}, Tm::Matrix{T}, Q::Matrix{T},
                         is_low::Vector{Bool}, weights::Vector{Vector{T}},
                         n::Int, L::Int, P0::Matrix{T};
                         jitter::T=T(1e-8)) where {T<:AbstractFloat}
    T_hf = size(data, 1)
    sd = n * L
    a_filt = Matrix{T}(undef, T_hf, sd)
    P_filt = Array{T,3}(undef, T_hf, sd, sd)
    a_pred = Matrix{T}(undef, T_hf, sd)
    P_pred = Array{T,3}(undef, T_hf, sd, sd)

    a = zeros(T, sd)
    P = Matrix{T}(P0)
    for t in 1:T_hf
        ap = Tm * a
        Pp = Tm * P * Tm' + Q
        Pp = T(0.5) * (Pp + Pp')
        a_pred[t, :] = ap
        P_pred[t, :, :] = Pp

        Z, yv = _mf_obs_rows(t, data, is_low, weights, n, L)
        if isempty(yv)
            a = ap; P = Pp
        else
            PZ = Pp * Z'
            F = Z * PZ
            @inbounds for i in 1:size(F, 1)
                F[i, i] += jitter
            end
            F = T(0.5) * (F + F')
            K = PZ * robust_inv(Symmetric(F); silent=true)
            a = ap .+ K * (yv .- Z * ap)
            P = Pp .- K * (Z * Pp)
            P = T(0.5) * (P + P')
        end
        a_filt[t, :] = a
        P_filt[t, :, :] = P
    end

    out = Matrix{T}(undef, T_hf, sd)
    out[T_hf, :] = @view a_filt[T_hf, :]
    for t in (T_hf-1):-1:1
        Pf = Matrix{T}(@view P_filt[t, :, :])
        Pp = Matrix{T}(@view P_pred[t+1, :, :])
        @inbounds for i in 1:sd
            Pp[i, i] += jitter
        end
        J = (Pf * Tm') * robust_inv(Symmetric(Pp); silent=true)
        out[t, :] = a_filt[t, :] .+ J * (out[t+1, :] .- a_pred[t+1, :])
    end
    return out
end

"""
    _mf_draw_states(data, B, Sigma, is_low, weights, n, p, L, rng; jitter) -> Matrix

Draw the latent high-frequency path by the **Durbin & Koopman (2002) simulation smoother**.

A backward sampler on this model is not straightforward: the companion state noise is
singular, so the Kim-Nelson backward step conditions only on the top block `z_{t+1}` — but
a temporal-aggregation row links `z_t, z_{t-1}, …` across several lag blocks, and lags
redrawn at successive backward steps are then mutually inconsistent with that constraint.
The aggregation identity fails as a result.

Durbin-Koopman sidesteps this entirely. Simulate an unconditional path `s⁺` and the
observations `y⁺` it implies, smooth the difference `y − y⁺` (a linear operation, hence the
drift cancels and no intercept is needed), and set `s̃ = ŝ(y − y⁺) + s⁺`. Because the
temporal aggregation is noiseless, applying the observation map to `s̃` returns
`(y − y⁺) + y⁺ = y` **exactly** at every reference date, so the identity holds by
construction rather than approximately.
"""
function _mf_draw_states(data::Matrix{T}, B::Matrix{T}, Sigma::Matrix{T},
                         is_low::Vector{Bool}, weights::Vector{Vector{T}},
                         n::Int, p::Int, L::Int, rng::AbstractRNG;
                         a0::Union{Nothing,Vector{T}}=nothing,
                         P0::Union{Nothing,Matrix{T}}=nothing,
                         jitter::Union{Nothing,T}=nothing) where {T<:AbstractFloat}
    T_hf = size(data, 1)
    sd = n * L
    Tm, drift, Q = _mf_companion(B, Sigma, n, p, L)
    sig_scale = max(tr(Sigma) / T(n), eps(T))
    eff_jitter = jitter === nothing ? max(T(1e-8) * sig_scale, eps(T)) : jitter
    a0_use = a0 === nothing ? zeros(T, sd) : a0
    P0_use = if P0 !== nothing
        P0
    else
        diag_sig = T[max(Sigma[i, i], eps(T)) for i in 1:n]
        Matrix{T}(Diagonal(repeat(T(10) .* diag_sig, L)))
    end

    # 1. Unconditional draw of the state path (with initial mean a0 and drift) and implied observations
    L_S = safe_cholesky(Symmetric(Sigma))
    s = a0_use .+ _psd_sqrt(P0_use) * randn(rng, T, sd)
    s_plus = Matrix{T}(undef, T_hf, sd)
    y_plus = fill(T(NaN), T_hf, n)
    for t in 1:T_hf
        u = zeros(T, sd)
        u[1:n] = L_S * randn(rng, T, n)
        s = Tm * s .+ drift .+ u
        s_plus[t, :] = s
        for i in 1:n
            isnan(data[t, i]) && continue
            if is_low[i]
                w = weights[i]
                acc = zero(T)
                for (j, wj) in enumerate(w)
                    acc += wj * s[(j-1)*n + i]
                end
                y_plus[t, i] = acc
            else
                y_plus[t, i] = s[i]
            end
        end
    end

    # 2. Smooth the difference (zero initial mean & drift-free by construction) and recombine
    y_diff = data .- y_plus
    s_hat = _mf_smooth_mean(y_diff, Tm, Q, is_low, weights, n, L, P0_use; jitter=eff_jitter)
    return Matrix{T}(s_hat[:, 1:n] .+ s_plus[:, 1:n])
end

# =============================================================================
# Conditional NIW parameter draw
# =============================================================================

"""
    _mf_draw_niw(Z, p, prior, hyper, rng) -> (B, Sigma)

One conjugate Normal-Inverse-Wishart draw of `(B, Σ)` given a completed high-frequency
path, using the exact same flat diffuse prior or Minnesota dummy-observation prior as
`estimate_bvar` (no double-counting and strictly scale-equivariant).
"""
function _mf_draw_niw(Z::Matrix{T}, p::Int, prior::Symbol,
                      hyper::Union{Nothing,MinnesotaHyperparameters},
                      rng::AbstractRNG) where {T<:AbstractFloat}
    n = size(Z, 2)
    Y_eff, X = construct_var_matrices(Z, p)
    k = size(X, 2)

    Y_data, X_data = if prior === :minnesota
        h = hyper === nothing ? optimize_hyperparameters(Z, p) : hyper
        Yd, Xd = gen_dummy_obs(Z, p, h)
        (vcat(Y_eff, Yd), vcat(X, Xd))
    else
        (Y_eff, X)
    end

    T_data = size(Y_data, 1)
    nu_post = T_data - k
    nu_post >= n || throw(ArgumentError(
        "Insufficient observations for MF-VAR NIW step: need T_data - k >= n " *
        "(got T_data=$T_data, k=$k, n=$n). Increase sample length or use prior=:minnesota."))

    V_post_inv = X_data' * X_data
    V_post = Matrix{T}(robust_inv(Symmetric(V_post_inv); silent=true))
    V_post = T(0.5) * (V_post + V_post')
    B_post = V_post * (X_data' * Y_data)
    E_post = Y_data - X_data * B_post
    S_post = E_post' * E_post
    S_post = Matrix{T}(Symmetric(T(0.5) * (S_post + S_post')))

    Sigma = Matrix{T}(_draw_inverse_wishart(nu_post, S_post, rng))
    L_V = safe_cholesky(Symmetric(V_post))
    L_S = safe_cholesky(Symmetric(Sigma))
    B = B_post + L_V * randn(rng, T, k, n) * L_S'
    return B, Sigma
end

# =============================================================================
# Initialization
# =============================================================================

"""
    _mf_initial_path(data, is_low, weights) -> Matrix

Seed the latent path: high-frequency columns pass through, low-frequency columns are filled
by linear interpolation between reference dates, rescaled so the aggregation identity holds
approximately at the observed dates (dividing by the weight sum). Only the starting point
of the chain depends on this.
"""
function _mf_initial_path(data::Matrix{T}, is_low::Vector{Bool},
                          weights::Vector{Vector{T}}) where {T<:AbstractFloat}
    T_hf, n = size(data)
    Z = Matrix{T}(undef, T_hf, n)
    for i in 1:n
        col = @view data[:, i]
        obs = findall(!isnan, col)
        if isempty(obs)
            Z[:, i] .= zero(T)
            continue
        end
        scale = is_low[i] ? sum(weights[i]) : one(T)
        for t in 1:T_hf
            if !isnan(col[t])
                Z[t, i] = col[t] / scale
            else
                # nearest observed neighbours, linearly interpolated
                lo = findlast(o -> o < t, obs)
                hi = findfirst(o -> o > t, obs)
                if lo === nothing
                    Z[t, i] = col[obs[hi]] / scale
                elseif hi === nothing
                    Z[t, i] = col[obs[lo]] / scale
                else
                    t0, t1 = obs[lo], obs[hi]
                    w = T(t - t0) / T(t1 - t0)
                    Z[t, i] = ((1 - w) * col[t0] + w * col[t1]) / scale
                end
            end
        end
    end
    return Z
end

# =============================================================================
# Public API
# =============================================================================

"""
    estimate_mfvar(data, p; low_freq=Int[], freq_ratio=3, aggregation=:growth, kwargs...)
        -> MFVARPosterior

Mixed-frequency Bayesian VAR (Schorfheide & Song 2015).

`data` is a **high-frequency** `T × n` panel with `NaN` wherever a series is not observed:
a quarterly series in a monthly panel carries a value every third row and `NaN` elsewhere.
The VAR itself lives entirely at the high frequency; the low-frequency observations are
temporal aggregates of the latent high-frequency path,

```math
y^{lo}_{i,t} = \\sum_{j} w_j\\, z_{i,t-j+1}
```

with weights set by `aggregation` (see `_mf_agg_weights` for the exact rules;
`:growth` uses the Mariano-Murasawa triangular filter).

A two-block Gibbs sampler alternates between the conjugate NIW draw of `(B, Σ)` given the
completed path and a Durbin-Koopman simulation-smoother draw of the path given `(B, Σ)`. With `low_freq` empty the
first block is the only source of randomness in the parameters and the sampler reduces to
the conjugate BVAR.

# Arguments
- `data::AbstractMatrix` — `T × n` high-frequency panel, `NaN` where unobserved
- `p::Int` — lag order at the high frequency

# Keyword Arguments
- `low_freq::Vector{Int}=Int[]`: Column indices observed at the low frequency.
- `freq_ratio::Int=3`: High-frequency periods per low-frequency period (`3` = monthly/quarterly).
- `aggregation::Union{Symbol,Vector{Symbol}}=:growth`: Aggregation rule (`:growth`, `:flow`, `:average`, or `:stock`), either one rule for all low-frequency series or one per series.
- `n_draws::Int=1000`: Retained posterior draws.
- `burnin::Int=500`: Burn-in sweeps discarded before retaining draws.
- `prior::Symbol=:minnesota`: Prior specification (`:minnesota` dummy observations or `:diffuse`).
- `hyper::Union{Nothing,MinnesotaHyperparameters}=nothing`: Fixed Minnesota hyperparameters; `nothing` optimizes them once on the initial path.
- `varnames::Vector{String}=String[]`: Variable names.
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed for reproducible Gibbs sampling.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator used when `seed=nothing`.
- `dates`: optional calendar date labels aligned to the effective sample or forecast horizon (`nothing` when undated).

# Returns
[`MFVARPosterior`](@ref).

# References
- Schorfheide, F. & Song, D. (2015). *Journal of Business & Economic Statistics*, 33(3), 366-380.
"""
function estimate_mfvar(data::AbstractMatrix{T}, p::Int;
                        low_freq::Vector{Int}=Int[],
                        freq_ratio::Int=3,
                        aggregation::Union{Symbol,Vector{Symbol}}=:growth,
                        n_draws::Int=1000, burnin::Int=500,
                        prior::Symbol=:minnesota,
                        hyper::Union{Nothing,MinnesotaHyperparameters}=nothing,
                        varnames::Vector{String}=String[],
                        dates::Union{Nothing,AbstractVector}=nothing,
                        seed::Union{Integer,Nothing}=nothing,
                        rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    p >= 1 || throw(ArgumentError("p must be at least 1, got $p"))
    n_draws >= 1 || throw(ArgumentError("n_draws must be positive"))
    burnin >= 0 || throw(ArgumentError("burnin must be non-negative"))
    prior in (:minnesota, :diffuse) ||
        throw(ArgumentError("prior must be :minnesota or :diffuse, got :$prior"))
    freq_ratio >= 1 || throw(ArgumentError("freq_ratio must be ≥ 1, got $freq_ratio"))

    dm = Matrix{T}(data)
    any(isinf, dm) && throw(ArgumentError(
        "estimate_mfvar: data contains Inf or -Inf values — remove or replace non-finite entries before estimation."))
    T_hf, n = size(dm)
    n >= 1 || throw(ArgumentError("data must have at least one column"))
    all(1 .<= low_freq .<= n) || throw(ArgumentError(
        "low_freq indices must be in 1:$n, got $low_freq"))
    length(unique(low_freq)) == length(low_freq) ||
        throw(ArgumentError("low_freq must not repeat an index"))
    vn = isempty(varnames) ? ["y$i" for i in 1:n] : copy(varnames)
    length(vn) == n || throw(ArgumentError("varnames must have length $n"))

    aggs = aggregation isa Symbol ? fill(aggregation, length(low_freq)) : copy(aggregation)
    length(aggs) == length(low_freq) || throw(ArgumentError(
        "aggregation must be a Symbol or one Symbol per low_freq series " *
        "($(length(low_freq)) expected, got $(length(aggs)))"))

    is_low = fill(false, n)
    weights = [T[one(T)] for _ in 1:n]
    for (c, j) in enumerate(low_freq)
        is_low[j] = true
        weights[j] = _mf_agg_weights(aggs[c], freq_ratio, T)
    end

    # High-frequency columns must be fully observed; low-frequency ones must have some data
    for i in 1:n
        if is_low[i]
            any(!isnan, @view dm[:, i]) || throw(ArgumentError(
                "low-frequency series $(vn[i]) has no observations"))
        else
            any(isnan, @view dm[:, i]) && throw(ArgumentError(
                "high-frequency series $(vn[i]) contains NaN; either list it in low_freq " *
                "or supply a complete series"))
        end
    end

    L = max(p, maximum(length(w) for w in weights))
    T_hf > L + 1 || throw(ArgumentError(
        "need more than $(L + 1) high-frequency observations, got $T_hf"))

    Z = _mf_initial_path(dm, is_low, weights)
    # Calibrate a fixed, scale-equivariant initial-state prior s₀ ~ N(a₀, P₀) once from
    # the initial path so small-scale (e.g. decimal growth rates) and large-level series
    # are neither distorted toward zero nor ill-conditioned in the smoother.
    n_init = min(T_hf, max(L, 6))
    z_m0 = T[mean(@view Z[1:n_init, i]) for i in 1:n]
    z_v0 = T[let v = var(@view Z[:, i])
                 (isfinite(v) && v > eps(T)) ? v : max(z_m0[i]^2 * T(1e-2), T(1e-4))
             end for i in 1:n]
    a0_prior = repeat(z_m0, L)
    P0_prior = Matrix{T}(Diagonal(repeat(T(10) .* z_v0, L)))

    hyper_fixed = hyper
    if prior === :minnesota && hyper_fixed === nothing
        # Optimize once on the initial path rather than every sweep: re-optimizing inside
        # the loop would make the prior itself a function of the current state draw.
        hyper_fixed = optimize_hyperparameters(Z, p)
    end

    k = 1 + n * p
    if prior === :diffuse
        nu_diff = (T_hf - p) - k
        nu_diff >= n || throw(ArgumentError(
            "Insufficient observations for diffuse MF-VAR: need T_hf - p - (1 + n*p) >= n " *
            "(got T_hf=$T_hf, p=$p, n=$n). Increase sample length or use prior=:minnesota."))
        if nu_diff < n + 2
            @warn "estimate_mfvar(; prior=:diffuse): posterior Inverse-Wishart degrees of freedom ν_post=$nu_diff < n + 2 = $(n + 2); " *
                  "posterior mean E[Σ | Y] does not exist. Increase sample length or use prior=:minnesota."
        end
    end
    B_out = Array{T,3}(undef, n_draws, k, n)
    S_out = Array{T,3}(undef, n_draws, n, n)
    Z_out = Array{T,3}(undef, n_draws, T_hf, n)

    any_low = !isempty(low_freq)
    kept = 0
    for sweep in 1:(burnin + n_draws)
        B, Sigma = _mf_draw_niw(Z, p, prior, hyper_fixed, rng)
        if any_low
            Z = _mf_draw_states(dm, B, Sigma, is_low, weights, n, p, L, rng;
                                a0=a0_prior, P0=P0_prior)
            # The observed high-frequency series are data, not states: restore them exactly
            # so filter roundoff cannot drift them away from their observations.
            for i in 1:n
                is_low[i] || (Z[:, i] = @view dm[:, i])
            end
        end
        if sweep > burnin
            kept += 1
            B_out[kept, :, :] = B
            S_out[kept, :, :] = Sigma
            Z_out[kept, :, :] = Z
        end
    end

    _check_mcmc_health(_bvar_mcmc_draw_matrix(B_out, S_out), "estimate_mfvar")
    _bvar_check_boundary_roots("estimate_mfvar", B_out, n, p)

    dts = _coerce_model_dates(dates; len=T_hf)
    result = MFVARPosterior{T}(B_out, S_out, Z_out, dm, p, n, T_hf,
                              copy(low_freq), freq_ratio, aggs, vn; dates=dts)
    mf_settings = Dict{String,Any}("n_draws" => n_draws, "burnin" => burnin,
                                   "prior" => String(prior), "freq_ratio" => freq_ratio)
    if hyper !== nothing
        mf_settings["hyper_tau"] = Float64(hyper.tau)
        mf_settings["hyper_decay"] = Float64(hyper.decay)
        mf_settings["hyper_lambda"] = Float64(hyper.lambda)
        mf_settings["hyper_mu"] = Float64(hyper.mu)
        mf_settings["hyper_omega"] = Float64(hyper.omega)
    end
    return _with_manifest(result, capture_manifest(; seed=seed, settings=mf_settings))
end

estimate_mfvar(data::AbstractMatrix, p::Int; kwargs...) =
    estimate_mfvar(Float64.(data), p; kwargs...)

"""
    latent_path(post::MFVARPosterior; quantiles=DEFAULT_QUANTILES_MACRO) -> (mean, quantiles)

Posterior mean and credible bands of the latent high-frequency paths. Returns a
`T_hf × n` mean matrix and a `T_hf × n × n_q` quantile array. For high-frequency series the
path reproduces the data exactly, so its bands are degenerate.

# Arguments
- `post::MFVARPosterior{T}`: Mixed-frequency BVAR posterior from [`estimate_mfvar`](@ref).

# Keyword Arguments
- `quantiles::Vector{<:Real}=DEFAULT_QUANTILES_MACRO`: Posterior quantile levels (default `[0.16, 0.5, 0.84]`).

# Returns
- `(mean::Matrix{T}, qs::Array{T,3})`: Posterior mean path (`T_hf × n`) and quantile array (`T_hf × n × length(quantiles)`).
"""
function latent_path(post::MFVARPosterior{T};
                     quantiles::Vector{<:Real}=DEFAULT_QUANTILES_MACRO) where {T<:AbstractFloat}
    ql = T.(_validate_quantiles(quantiles))
    mu = dropdims(mean(post.Z_draws; dims=1); dims=1)
    qs = Array{T,3}(undef, post.T_hf, post.n, length(ql))
    for q in eachindex(ql), j in 1:post.n, t in 1:post.T_hf
        qs[t, j, q] = quantile(@view(post.Z_draws[:, t, j]), ql[q])
    end
    return mu, qs
end

"""
    _mf_as_bvar(post::MFVARPosterior) -> BVARPosterior

View the parameter draws as a `BVARPosterior` so the existing BVAR `irf`, `fevd`,
`historical_decomposition` and `forecast` dispatches apply unchanged. The data attached to
the view is the posterior-mean latent high-frequency path, which is the series those
routines should condition on.
"""
function _mf_as_bvar(post::MFVARPosterior{T}) where {T<:AbstractFloat}
    Zbar = dropdims(mean(post.Z_draws; dims=1); dims=1)
    return BVARPosterior{T}(post.B_draws, post.Sigma_draws, n_draws(post), post.p, post.n,
                            Matrix{T}(Zbar), :minnesota, :mfvar, copy(post.varnames))
end

"""
    irf(post::MFVARPosterior, horizon; n_draws=nothing, kwargs...)

Impulse responses at the **high** frequency, computed from the parameter draws exactly as
for a conjugate BVAR (see `irf(::BVARPosterior, ...)`). Pass `n_draws` to cap the number of
leading posterior draws processed (`1:min(n_draws, size(post.B_draws, 1))`).
"""
irf(post::MFVARPosterior, horizon::Int; kwargs...) = irf(_mf_as_bvar(post), horizon; kwargs...)

"""
    fevd(post::MFVARPosterior, horizon; n_draws=nothing, kwargs...)

Forecast error variance decomposition at the **high** frequency, forwarding the
high-frequency [`BVARPosterior`](@ref) parameter draws of `post` to `fevd(::BVARPosterior, ...)`.
"""
fevd(post::MFVARPosterior, horizon::Int; kwargs...) = fevd(_mf_as_bvar(post), horizon; kwargs...)

"""
    historical_decomposition(post::MFVARPosterior, horizon=0; n_draws=nothing, kwargs...)

Historical shock decomposition at the **high** frequency, forwarding the parameter draws
and posterior-mean latent path of `post` as a [`BVARPosterior`](@ref) to
`historical_decomposition(::BVARPosterior, ...)`.
"""
historical_decomposition(post::MFVARPosterior, horizon::Int=0; kwargs...) =
    historical_decomposition(_mf_as_bvar(post), horizon; kwargs...)

"""
    forecast(post::MFVARPosterior, h; n_draws=nothing, conf_level=DEFAULT_CI_MACRO,
             point_estimate=:mean, central=nothing, store_draws=false,
             rng=Random.default_rng(), seed=nothing) -> BVARForecast

High-frequency forecasts with posterior credible bands, iterating each posterior draw
`(B^(s), Σ^(s))` forward from its own filtered terminal latent state `Z^(s)_{T-p+1:T}` so
ragged-edge state uncertainty propagates into the forecast bands.
"""
function forecast(post::MFVARPosterior{T}, h::Int;
                  n_draws::Union{Nothing,Int}=nothing,
                  conf_level::Real=DEFAULT_CI_MACRO,
                  point_estimate::Symbol=:mean,
                  central::Union{Nothing,Symbol}=nothing,
                  store_draws::Bool=false,
                  rng::AbstractRNG=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    est_central = _resolve_bvar_central(point_estimate, central)
    rng = _resolve_repro_rng(rng, seed)
    h < 1 && throw(ArgumentError("Forecast horizon must be positive"))
    _validate_conf_level(conf_level)

    n, p = post.n, post.p
    n_avail = size(post.B_draws, 1)
    n_use = n_draws === nothing ? n_avail : min(n_draws, n_avail)

    sim = Array{T,3}(undef, n_use, h, n)
    valid_flags = fill(false, n_use)
    seeds = rand(rng, UInt64, n_use)
    nw = _should_thread() ? max(1, min(n_use, Threads.nthreads())) : 1
    companion_pool = [let c = zeros(T, n * p, n * p)
                          if p > 1
                              c[n+1:end, 1:n*(p-1)] = Matrix{T}(I, n*(p-1), n*(p-1))
                          end
                          c
                      end for _ in 1:nw]
    history_pool = [Matrix{T}(undef, p, n) for _ in 1:nw]

    _parallel_for_worksteal(n_use) do s, w
        companion = companion_pool[w]
        history = history_pool[w]
        B_s = post.B_draws[s, :, :]
        Sigma_s = post.Sigma_draws[s, :, :]

        A_list = extract_ar_coefficients(B_s, n, p)
        for lag in 1:p
            companion[1:n, (lag-1)*n+1:lag*n] = A_list[lag]
        end
        maximum(abs.(eigvals(companion))) >= one(T) && return nothing

        local_rng = Random.Xoshiro(seeds[s])
        intercept = @view B_s[1, :]
        @views copyto!(history, post.Z_draws[s, (end - p + 1):end, :])
        L = safe_cholesky(Sigma_s)

        @inbounds for step in 1:h
            y_hat = copy(intercept)
            for lag in 1:p
                y_hat .+= A_list[lag] * @view(history[end - lag + 1, :])
            end
            y_hat .+= L * randn(local_rng, T, n)
            sim[s, step, :] = y_hat
            for r in 1:(p - 1)
                @views history[r, :] .= history[r + 1, :]
            end
            @views history[p, :] .= y_hat
        end
        valid_flags[s] = true
    end

    valid_idx = findall(valid_flags)
    valid = length(valid_idx)
    valid == 0 && throw(ConvergenceError(
        "forecast(::MFVARPosterior): all $n_use posterior draws were non-stationary (companion max |λ| ≥ 1) — inspect MF-VAR stability or increase prior shrinkage.";
        iters=n_use))
    valid < n_use ÷ 2 && @warn "$(n_use - valid)/$n_use posterior draws non-stationary, skipped"

    sim_valid = @view sim[valid_idx, :, :]
    alpha_half = (1 - T(conf_level)) / 2
    _central = est_central == :median ? median : mean

    point = Matrix{T}(undef, h, n)
    ci_lower = Matrix{T}(undef, h, n)
    ci_upper = Matrix{T}(undef, h, n)
    @inbounds for hi in 1:h, j in 1:n
        d = @view sim_valid[:, hi, j]
        point[hi, j] = _central(d)
        ci_lower[hi, j] = quantile(d, alpha_half)
        ci_upper[hi, j] = quantile(d, 1 - alpha_half)
    end

    BVARForecast{T}(point, ci_lower, ci_upper, h, T(conf_level), est_central,
                    copy(post.varnames), store_draws ? copy(sim_valid) : nothing, post.dates)
end
