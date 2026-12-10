# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# DGP-01 (#790) / DGP-14 (#803) / DGP-15 (#804) / DGP-16 (#805): micro
# simulators — cross-section (14 kinds), linear/nonlinear panel with
# correlated effects, and staggered difference-in-differences.
#
# NOTE: uses the shared `_logistic` from src/garch/figarch.jl (same module);
# do not redefine it here — duplicate definitions fail precompilation
# (Julia ≥ 1.12 errors on method overwriting during precompile).


"""
    dgp_cross_section(rng=Random.default_rng(); kind=:ols, beta=[1.0, 0.5],
                      N=1000, hetero=false, cluster_rho=0.5, G=50,
                      endog_rho=0.6, pi1=1.0, overid_k=2, invalid_k=0,
                      cutpoints=[-0.5, 0.5, 1.5], dispersion=1.5, censor=0.0,
                      select_rho=0.5, iia_rho=0.0, seed=nothing) -> NamedTuple

Simulate a cross-sectional dataset for microeconometric estimation across 15 designs
(`:ols`, `:hc`, `:cluster`, `:iv`, `:logit`, `:probit`, `:ordered`, `:mlogit`,
`:poisson`, `:nb`, `:tobit`, `:truncreg`, `:heckman`, `:qreg`, `:rdd`), returning
`(y, X, beta, ...)` together with design-specific ground truth.

# Keyword Arguments
- `kind::Symbol=:ols`: cross-sectional DGP family.
- `beta=[1.0, 0.5]`: true regression slope vector (intercept first).
- `N::Int=1000`: number of observations.
- `hetero::Bool=false`: enable heteroskedastic errors/scale (`0.5 + |x_1|`).
- `cluster_rho::Float64=0.5`: intra-cluster correlation for `:cluster`.
- `G::Int=50`: number of clusters for `:cluster`.
- `endog_rho::Float64=0.6`: structural-first-stage error correlation for `:iv`.
- `pi1::Float64=1.0`: first-stage instrument relevance slope for `:iv`.
- `overid_k::Int=2`: number of excluded instruments for `:iv`.
- `invalid_k::Int=0`: number of excluded instruments correlated with the structural error for `:iv`.
- `cutpoints=[-0.5, 0.5, 1.5]`: ordered threshold cutpoints for `:ordered`.
- `dispersion::Float64=1.5`: negative-binomial dispersion parameter for `:nb`.
- `censor::Float64=0.0`: left-censoring or left-truncation threshold for `:tobit` and `:truncreg`.
- `select_rho::Float64=0.5`: selection-outcome error correlation for `:heckman`.
- `iia_rho::Float64=0.0`: cross-alternative utility correlation breaking IIA for `:mlogit`.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
"""
function dgp_cross_section(rng::AbstractRNG=Random.default_rng(); kind::Symbol=:ols,
                           beta=[1.0, 0.5], N::Int=1000,
                           hetero::Bool=false, cluster_rho::Float64=0.5,
                           G::Int=50, endog_rho::Float64=0.6,
                           pi1::Float64=1.0, overid_k::Int=2,
                           invalid_k::Int=0,
                           cutpoints=[-0.5, 0.5, 1.5],
                           dispersion::Float64=1.5, censor::Float64=0.0,
                           select_rho::Float64=0.5, iia_rho::Float64=0.0,
                           seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    n = N
    be = Vector{Float64}(beta)
    k = length(be)
    X = hcat(ones(n), randn(rng, n, k - 1))
    extras = Dict{Symbol,Any}()
    if kind === :ols || kind === :hc
        e = hetero ? (0.5 .+ abs.(X[:, 2])) .* randn(rng, n) : randn(rng, n)
        y = X * be + e
    elseif kind === :cluster
        cl = rand(rng, 1:G, n)
        ce = randn(rng, G)
        e = sqrt(cluster_rho) .* ce[cl] + sqrt(1 - cluster_rho) .* randn(rng, n)
        y = X * be + e
        extras[:clust] = cl
        extras[:rho] = cluster_rho
    elseif kind === :iv
        m = 1 + overid_k
        Z = hcat(ones(n), randn(rng, n, m - 1))
        v = randn(rng, n)
        u = endog_rho .* v + sqrt(1 - endog_rho^2) .* randn(rng, n)
        if invalid_k > 0  # first invalid_k (non-constant) instruments load on u
            Z[:, 2:(1 + invalid_k)] .+= 0.8 .* u
        end
        x_endog = Z[:, 2] * pi1 + v
        XX = k > 2 ? hcat(ones(n), x_endog, X[:, 3:end]) : hcat(ones(n), x_endog)
        y = XX * be[1:size(XX, 2)] + u
        extras[:Z] = Z
        extras[:pi1] = pi1
        return merge((y=y, X=XX, beta=be[1:size(XX, 2)]), extras)
    elseif kind === :logit || kind === :probit
        eta = X * be
        F = kind === :logit ? _logistic : x -> cdf(Normal(), x)
        sc = hetero ? (0.5 .+ abs.(X[:, 2])) : ones(n)
        p = F.(eta ./ sc)
        y = rand(rng, n) .< p
        f = kind === :logit ? (@. p * (1 - p)) : (@. pdf(Normal(), eta))
        extras[:ame] = fill(mean(f), length(be)) .* be
        extras[:hetero] = hetero
    elseif kind === :ordered
        cp = Vector{Float64}(cutpoints)
        eta = X * be + randn(rng, n)
        y = [searchsortedfirst(cp, eta[i]) for i in 1:n]
        extras[:cutpoints] = cp
    elseif kind === :mlogit
        J = 3
        Bj = [be, be .* 0.5 .+ (iia_rho != 0.0 ? iia_rho : 0.0), -be .* 0.5]
        U = hcat([X * Bj[j] + rand(rng, Gumbel(), n) for j in 1:J]...)
        if iia_rho != 0.0  # nested-logit-style correlated errors break IIA
            U[:, 2] += iia_rho * U[:, 1]
        end
        y = [argmax(U[i, :]) for i in 1:n]
        extras[:iia_rho] = iia_rho
    elseif kind === :poisson || kind === :nb
        lam = exp.(X * be)
        y = kind === :poisson ? rand.(rng, Poisson.(lam)) :
                                rand.(rng, NegativeBinomial.(dispersion,
                                    dispersion ./ (dispersion .+ lam)))
        extras[:dispersion] = dispersion
    elseif kind === :tobit || kind === :truncreg
        ystar = X * be + randn(rng, n)
        y = kind === :tobit ? max.(ystar, censor) : ystar[ystar .> censor]
        extras[:censor] = censor
        kind === :truncreg && (X = X[ystar .> censor, :])
    elseif kind === :heckman
        g = [0.3, 0.8]
        Zg = hcat(ones(n), X[:, 2])
        v = randn(rng, n)
        u = select_rho .* v + sqrt(1 - select_rho^2) .* randn(rng, n)
        s = (Zg * g + v) .> 0
        y = fill(NaN, n)
        y[s] = (X * be + u)[s]
        extras[:select_rho] = select_rho
        extras[:selected] = s
    elseif kind === :qreg
        e = (1 .+ 0.5 .* abs.(X[:, 2])) .* randn(rng, n)
        y = X * be + e
    elseif kind === :rdd
        r = 2 .* rand(rng, n) .- 1
        cutoff = 0.0
        tau = 1.0
        y = 0.5 .* r + tau .* (r .>= cutoff) + randn(rng, n)
        extras[:cutoff] = cutoff
        extras[:tau] = tau
        extras[:r] = r
    else
        throw(ArgumentError("unknown kind :$kind"))
    end
    return merge((y=y, X=X, beta=be), extras)
end

"""
    dgp_panel(rng=Random.default_rng(); N=200, T=20, beta=[1.0, 0.5],
              sigma_u=1.0, sigma_e=1.0, corr_alpha_x=0.0, rho_ar=0.0,
              common_shock=false, hetero=false, dynamic_rho=0.0,
              kind=:linear, seed=nothing) -> NamedTuple

Simulate a balanced panel ``y_{it} = \\alpha_i + x_{it}'\\beta + e_{it}`` with Mundlak
correlated effects, optional AR(1) idiosyncratic errors, common time shocks, lagged
dependent variable, or binary logit/probit outcome.

# Keyword Arguments
- `N::Int=200`: number of cross-sectional entities.
- `T::Int=20`: number of time periods per entity.
- `beta=[1.0, 0.5]`: structural slope vector on covariates.
- `sigma_u::Float64=1.0`: standard deviation of unit random effects.
- `sigma_e::Float64=1.0`: standard deviation of idiosyncratic errors.
- `corr_alpha_x::Float64=0.0`: Mundlak loading of unit effects on entity covariate means (`0.0` for pure random effects).
- `rho_ar::Float64=0.0`: within-entity AR(1) error persistence.
- `common_shock::Bool=false`: add a common time shock across all units when `true`.
- `hetero::Bool=false`: scale idiosyncratic errors by `0.5 + |x_{it,1}|` when `true`.
- `dynamic_rho::Float64=0.0`: lagged dependent variable coefficient for `:linear` panels.
- `kind::Symbol=:linear`: outcome link (`:linear`, `:logit`, or `:probit`).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(df, beta, sigma_u, sigma_e, alpha, mundlak, rho_ar, dynamic_rho)`.
"""
function dgp_panel(rng::AbstractRNG=Random.default_rng(); N::Int=200, T::Int=20, beta=[1.0, 0.5],
                   sigma_u::Float64=1.0, sigma_e::Float64=1.0,
                   corr_alpha_x::Float64=0.0, rho_ar::Float64=0.0,
                   common_shock::Bool=false, hetero::Bool=false,
                   dynamic_rho::Float64=0.0, kind::Symbol=:linear,
                   seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    be = Vector{Float64}(beta)
    k = length(be)
    id = repeat(1:N, inner=T)
    time = repeat(1:T, outer=N)
    X = randn(rng, N * T, k)
    xi = corr_alpha_x .* ones(k)
    alpha = zeros(N)
    lam = common_shock ? randn(rng, T) : zeros(T)
    y = zeros(N * T)
    e_prev = zeros(N)
    for i in 1:N
        rows = ((i - 1) * T + 1):(i * T)
        xbar = vec(mean(X[rows, :], dims=1))
        alpha[i] = dot(xbar, xi) + sigma_u * randn(rng)
        for (s, t) in enumerate(rows)
            e_prev[i] = rho_ar * e_prev[i] +
                        sqrt(1 - rho_ar^2) * sigma_e * randn(rng)
            sc = hetero ? (0.5 + abs(X[t, 1])) : 1.0
            idx = alpha[i] + dot(X[t, :], be) + lam[s] + sc * e_prev[i]
            if kind === :linear
                y[t] = idx + (dynamic_rho > 0 && s > 1 ? dynamic_rho * y[t - 1] : 0.0)
            else
                p = kind === :logit ? _logistic(idx) : cdf(Normal(), idx)
                y[t] = rand(rng) < p ? 1.0 : 0.0
            end
        end
    end
    df = DataFrame(id=id, time=time, y=y)
    for j in 1:k
        df[!, Symbol("x$j")] = X[:, j]
    end
    return (df=df, beta=be, sigma_u=sigma_u, sigma_e=sigma_e, alpha=alpha,
            mundlak=xi, rho_ar=rho_ar, dynamic_rho=dynamic_rho)
end

"""
    dgp_staggered_did(rng=Random.default_rng(); cohorts=[6, 11, 16],
                      tau=(g, e) -> 1.0 + 0.1 * e + 0.05 * (g - 6),
                      never_treated_share=0.3, N=300, T=25, violate_pt=0.0,
                      covariate_effect=0.0, cluster_rho=0.0,
                      seed=nothing) -> NamedTuple

Simulate a staggered-adoption difference-in-differences panel with cohort- and
event-time-heterogeneous treatment effects `tau(g, e)` and optional parallel-trends
violations.

# Keyword Arguments
- `cohorts=[6, 11, 16]`: adoption periods for treated cohorts.
- `tau=(g, e) -> 1.0 + 0.1 * e + 0.05 * (g - 6)`: treatment effect function of cohort `g` and event time `e = t - g`.
- `never_treated_share::Float64=0.3`: probability a unit is never treated (`cohort = 0`).
- `N::Int=300`: number of panel units.
- `T::Int=25`: number of time periods.
- `violate_pt::Float64=0.0`: pre-treatment linear trend slope added when `e < 0`.
- `covariate_effect::Float64=0.0`: cross-sectional trend loading proportional to `i / N`.
- `cluster_rho::Float64=0.0`: within-unit error correlation weight on unit effect ``\\alpha_i``.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.

# Returns
- `NamedTuple`: `(df, att_by_event_time, att_by_cohort, overall_att, cohort_of)`.
"""
function dgp_staggered_did(rng::AbstractRNG=Random.default_rng(); cohorts=[6, 11, 16],
                           tau=(g, e) -> 1.0 + 0.1 * e + 0.05 * (g - 6),
                           never_treated_share::Float64=0.3, N::Int=300,
                           T::Int=25, violate_pt::Float64=0.0,
                           covariate_effect::Float64=0.0,
                           cluster_rho::Float64=0.0,
                           seed::Union{Integer,Nothing}=nothing)
    rng = _resolve_repro_rng(rng, seed)
    G = length(cohorts)
    g_of = Vector{Union{Int,Nothing}}(undef, N)
    for i in 1:N
        g_of[i] = rand(rng) < never_treated_share ? nothing :
                  cohorts[rand(rng, 1:G)]
    end
    alpha = randn(rng, N)
    lambda = randn(rng, T)
    att_e = Dict{Int,Vector{Float64}}()
    att_c = Dict{Union{Int,Nothing},Float64}()
    num, den = 0.0, 0
    id, time, y, D = Int[], Int[], Float64[], Int[]
    for i in 1:N, t in 1:T
        g = g_of[i]
        e = g === nothing ? -999 : t - g
        te = (g === nothing || e < 0) ? 0.0 : tau(g, e)
        pre = (g !== nothing && e < 0) ? violate_pt * e : 0.0
        ce = covariate_effect * (i / N)
        ei = sqrt(cluster_rho) * alpha[i] + sqrt(1 - cluster_rho) * randn(rng)
        push!(id, i)
        push!(time, t)
        push!(y, alpha[i] + lambda[t] + te + pre + ce + ei)
        push!(D, (g !== nothing && t >= g) ? 1 : 0)
        if g !== nothing && e >= 0
            push!(get!(att_e, e, Float64[]), te)
            num += te
            den += 1
        end
    end
    att_by_e = Dict{Int,Float64}(e => mean(v) for (e, v) in att_e)
    for g in cohorts
        vals = Float64[]
        for i in 1:N
            g_of[i] == g || continue
            for t in g:T
                push!(vals, tau(g, t - g))
            end
        end
        att_c[g] = mean(vals)
    end
    df = DataFrame(id=id, time=time, y=y, D=D,
                   cohort=[g === nothing ? 0 : g for g in g_of[id]])
    return (df=df, att_by_event_time=att_by_e, att_by_cohort=att_c,
            overall_att=num / max(den, 1), cohort_of=g_of)
end
