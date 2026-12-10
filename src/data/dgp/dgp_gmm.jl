# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DGP-01 (#790) / DGP-08 (#797) / DGP-17 (#806) / DGP-13 (#802): GMM, PCE
# band-draw and DSGE-observation simulators.


"""
    dgp_gmm(rng=Random.default_rng(); kind=:iv, beta=[1.0, 0.5], N=1000,
            hetero=true, overid_k=2, invalid_k=0, pi1=1.0, seed=nothing) -> NamedTuple

Simulate a linear OLS or overidentified IV/GMM dataset with optional heteroskedastic
errors (``\\sigma_i = 0.5 + |x_{i1}|``) and optional invalid overidentifying instruments
for Hansen J-test power evaluation.

# Keyword Arguments
- `kind::Symbol=:iv`: data-generating design (`:ols` or `:iv`).
- `beta=[1.0, 0.5]`: true structural parameter vector.
- `N::Int=1000`: number of cross-sectional observations.
- `hetero::Bool=true`: if `true`, generate heteroskedastic error variances so two-step GMM weighting is efficient.
- `overid_k::Int=2`: number of excluded instruments beyond the constant.
- `invalid_k::Int=0`: number of trailing overidentifying instruments correlated with the structural error.
- `pi1::Float64=1.0`: first-stage instrument relevance slope.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y, X, Z, beta, pi1)`.
"""
function dgp_gmm(rng::AbstractRNG=Random.default_rng(); kind::Symbol=:iv, beta=[1.0, 0.5],
                 N::Int=1000, hetero::Bool=true, overid_k::Int=2,
                 invalid_k::Int=0, pi1::Float64=1.0,
                 seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    n = N
    be = Vector{Float64}(beta)
    k = length(be)
    X = hcat(ones(n), randn(rng, n, k - 1))
    sig = hetero ? (0.5 .+ abs.(X[:, 2])) : ones(n)
    if kind === :ols
        y = X * be + sig .* randn(rng, n)
        return (y=y, X=X, Z=X, beta=be, pi1=pi1)
    elseif kind === :iv
        m = 1 + overid_k
        Z = hcat(ones(n), randn(rng, n, m - 1))
        v = randn(rng, n)
        u = sig .* (0.6 .* v + 0.8 .* randn(rng, n))
        if invalid_k > 0
            Z[:, (m - invalid_k + 1):m] .+= 0.8 .* u
        end
        x_endog = Z[:, 2] * pi1 + v
        XX = k > 2 ? hcat(ones(n), x_endog, X[:, 3:end]) : hcat(ones(n), x_endog)
        y = XX * be[1:size(XX, 2)] + u
        return (y=y, X=XX, Z=Z, beta=be[1:size(XX, 2)], pi1=pi1)
    else
        throw(ArgumentError("unknown kind :$kind (ols|iv)"))
    end
end

"""
    dgp_pce_draws([rng,] ce_point; sd=0.1, corr=0.0, n_draws=500, seed=nothing) -> NamedTuple

Generate a sampling distribution of policy-counterfactual draws around `ce_point` using
Gaussian perturbations with optional AR(1) correlation along the horizon axis.

# Arguments
- `rng::AbstractRNG=Random.default_rng()`: optional random number generator.
- `ce_point::AbstractArray`: baseline point estimate array.

# Keyword Arguments
- `sd=0.1`: perturbation standard deviation (scalar or array matching `size(ce_point)`).
- `corr::Float64=0.0`: AR(1) correlation across the first axis (horizon).
- `n_draws::Int=500`: number of Monte Carlo draws to generate.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(draws, point, sd)`.
"""
function dgp_pce_draws(rng::AbstractRNG, ce_point::AbstractArray;
                       sd=0.1, corr::Float64=0.0, n_draws::Int=500,
                       seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    p = Array{Float64}(ce_point)
    s = sd isa Real ? fill(Float64(sd), size(p)) : Array{Float64}(sd)
    draws = similar(p, (n_draws, size(p)...))
    for i in 1:n_draws
        e = randn(rng, size(p))
        if corr != 0.0  # AR(1) along the first axis (horizon)
            for t in 2:size(p, 1)
                selectdim(e, 1, t) .= corr .* selectdim(e, 1, t - 1) .+
                    sqrt(1 - corr^2) .* selectdim(e, 1, t)
            end
        end
        selectdim(draws, 1, i) .= p + s .* e
    end
    return (draws=draws, point=p, sd=s)
end

dgp_pce_draws(ce_point::AbstractArray; kwargs...) =
    dgp_pce_draws(Random.default_rng(), ce_point; kwargs...)

"""
    dgp_dsge_observed([rng,] y_clean; H=nothing, trends=nothing, seed=nothing) -> NamedTuple

Construct noisy DSGE observables via ``y_{\\text{obs}} = y_{\\text{clean}} + \\text{trends} + \\sqrt{H}\\,\\eta``
with matched measurement-error variances `H`.

# Arguments
- `rng::AbstractRNG=Random.default_rng()`: optional random number generator.
- `y_clean::AbstractMatrix`: ``T \\times n`` noise-free model-implied observables.

# Keyword Arguments
- `H=nothing`: length-``n`` vector of measurement-error variances (defaults to zeros).
- `trends=nothing`: ``T \\times n`` deterministic trend matrix added to `y_clean` (defaults to zeros).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(y_obs, H)`.
"""
function dgp_dsge_observed(rng::AbstractRNG, y_clean::AbstractMatrix;
                           H=nothing, trends=nothing,
                           seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    Y = Matrix{Float64}(y_clean)
    T, n = size(Y)
    Hv = H === nothing ? zeros(n) : Vector{Float64}(H)
    tr = trends === nothing ? zeros(T, n) : Matrix{Float64}(trends)
    Yobs = Y + tr + sqrt.(reshape(Hv, 1, n)) .* randn(rng, T, n)
    return (y_obs=Yobs, H=Hv)
end

dgp_dsge_observed(y_clean::AbstractMatrix; kwargs...) =
    dgp_dsge_observed(Random.default_rng(), y_clean; kwargs...)
