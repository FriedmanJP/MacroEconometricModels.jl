# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — Leeper & Zha (2003, JME) modesty diagnostic (#1120)
#
# Evaluates whether a policy counterfactual remains "modest" relative to historical
# / population forecast-error uncertainty so linear Lucas-robust / Sims-Zha
# projections do not trigger regime shifts in private expectation formation:
#     η_{h, v} = (y_{cf, h, v} − y_{base, h, v}) / σ_v(h),    |η_{h, v}| ≤ threshold (default 2.0)
# paired with the joint shock-size Mahalanobis test  M_ν = ν*' Σ_ν^{-1} ν* ~ χ²_{n_s}.

function _modesty_forecast_se_from_wold(w::WoldRepresentation{T}, vars::Vector{Symbol},
                                        H::Int; var_map=nothing) where {T<:AbstractFloat}
    size(w.Theta, 1) >= H || throw(ArgumentError(
        "WoldRepresentation H = $(size(w.Theta, 1)) < counterfactual H = $H; rebuild wold_representation with H >= $H"))
    n_v = length(vars)
    col_idx = Vector{Int}(undef, n_v)
    if var_map === nothing
        for (i, s) in enumerate(vars)
            col_idx[i] = _cf_resolve(s, w.varnames, "variable")
        end
    else
        pairs = _cf_normalize_var_pairs(var_map)
        pmap = Dict{Symbol,Any}(Symbol(first(p)) => last(p) for p in pairs)
        for (i, s) in enumerate(vars)
            haskey(pmap, s) || throw(ArgumentError(
                "test_modesty: variable :$s missing from var_map"))
            col_idx[i] = _cf_resolve(pmap[s], w.varnames, "variable")
        end
    end
    se = Matrix{T}(undef, H, n_v)
    n_shk = size(w.Theta, 3)
    for (i, c) in enumerate(col_idx)
        acc = zero(T)
        @inbounds for h in 1:H
            for q in 1:n_shk
                acc += abs2(w.Theta[h, c, q])
            end
            se[h, i] = sqrt(max(acc, zero(T)))
        end
    end
    return se
end

function _modesty_forecast_se_from_dsge(sol::DSGESolution{T}, vars::Vector{Symbol},
                                        H::Int; var_map=nothing) where {T<:AbstractFloat}
    spec = sol.spec
    vn = String.(spec.endog)
    n_v = length(vars)
    col_idx = Vector{Int}(undef, n_v)
    if var_map === nothing
        for (i, s) in enumerate(vars)
            col_idx[i] = _cf_resolve(s, vn, "variable")
        end
    else
        pairs = _cf_normalize_var_pairs(var_map)
        pmap = Dict{Symbol,Any}(Symbol(first(p)) => last(p) for p in pairs)
        for (i, s) in enumerate(vars)
            haskey(pmap, s) || throw(ArgumentError(
                "test_modesty: variable :$s missing from var_map"))
            col_idx[i] = _cf_resolve(pmap[s], vn, "variable")
        end
    end
    n = size(sol.G1, 1)
    Q = sol.impact * sol.impact'
    acc = zeros(T, n, n)
    Al = Matrix{T}(I, n, n)
    se = Matrix{T}(undef, H, n_v)
    for h in 1:H
        acc .+= Al * Q * Al'
        @inbounds for (i, c) in enumerate(col_idx)
            se[h, i] = sqrt(max(acc[c, c], zero(T)))
        end
        Al = sol.G1 * Al
    end
    return se
end

function _modesty_forecast_se_from_ssj(sol::SSJEconomySolution{T}, vars::Vector{Symbol},
                                       H::Int; var_map=nothing) where {T<:AbstractFloat}
    H <= sol.T_horizon || throw(ArgumentError(
        "H = $H exceeds SSJEconomySolution.T_horizon = $(sol.T_horizon)"))
    n_v = length(vars)
    target_syms = Vector{Symbol}(undef, n_v)
    if var_map === nothing
        target_syms .= vars
    else
        pairs = _cf_normalize_dsge_pairs(var_map)
        pmap = Dict{Symbol,Symbol}(first(p) => last(p) for p in pairs)
        for (i, s) in enumerate(vars)
            haskey(pmap, s) || throw(ArgumentError(
                "test_modesty: variable :$s missing from var_map"))
            target_syms[i] = pmap[s]
        end
    end
    se = zeros(T, H, n_v)
    for (i, vsym) in enumerate(target_syms)
        acc = zeros(T, H)
        for zsym in sol.shocks
            J_vz = _ssj_ge_shock_jacobian(sol, zsym, vsym)
            # Forecast-error variance contribution from i.i.d. shock innovations
            cum_z = zero(T)
            @inbounds for h in 1:H
                cum_z += abs2(J_vz[h, 1])
                acc[h] += cum_z
            end
        end
        @inbounds for h in 1:H
            se[h, i] = sqrt(max(acc[h], zero(T)))
        end
    end
    return se
end

function _modesty_resolve_se(::Type{T}, pc::PolicyCounterfactual{T}, benchmark,
                             var_map) where {T<:AbstractFloat}
    H = pc.H
    n_x = length(pc.outcomes)
    vars_all = vcat(pc.outcomes, pc.instruments)
    n_v = length(vars_all)
    if benchmark isa AbstractMatrix{<:Real}
        nc = size(benchmark, 2)
        (size(benchmark, 1) == H && (nc == n_v || nc == n_x)) || throw(ArgumentError(
            "benchmark matrix: expected size (H, n_vars) = ($H, $n_v) or (H, n_outcomes) = ($H, $n_x), got $(size(benchmark))"))
        se = Matrix{T}(benchmark)
        all(x -> isfinite(x) && x >= zero(T), se) || throw(ArgumentError(
            "benchmark matrix: forecast standard errors must be finite and non-negative"))
        return se, (nc == n_v ? vars_all : copy(pc.outcomes))
    elseif benchmark isa AbstractVector{<:Real}
        nc = length(benchmark)
        (nc == n_v || nc == n_x) || throw(ArgumentError(
            "benchmark vector: expected length n_vars = $n_v or n_outcomes = $n_x, got $nc"))
        v = Vector{T}(benchmark)
        all(x -> isfinite(x) && x >= zero(T), v) || throw(ArgumentError(
            "benchmark vector: forecast standard errors must be finite and non-negative"))
        return Matrix{T}([v[j] * sqrt(T(h)) for h in 1:H, j in 1:nc]),
               (nc == n_v ? vars_all : copy(pc.outcomes))
    elseif benchmark isa WoldRepresentation
        wT = benchmark isa WoldRepresentation{T} ? benchmark :
             WoldRepresentation{T}(Array{T,3}(benchmark.Theta), Matrix{T}(benchmark.Sigma_u),
                                   benchmark.varnames, nothing)
        return _modesty_forecast_se_from_wold(wT, vars_all, H; var_map=var_map), vars_all
    elseif benchmark isa VARModel
        w = wold_representation(benchmark; H=H)
        return _modesty_resolve_se(T, pc, w, var_map)
    elseif benchmark isa BVARPosterior
        w = wold_representation(benchmark; H=H, max_draws=0)
        return _modesty_resolve_se(T, pc, w, var_map)
    elseif benchmark isa VECMModel
        w = wold_representation(to_var(benchmark); H=H)
        return _modesty_resolve_se(T, pc, w, var_map)
    elseif benchmark isa DSGESolution
        return T.(_modesty_forecast_se_from_dsge(benchmark, vars_all, H; var_map=var_map)), vars_all
    elseif benchmark isa HADSGESolution
        return T.(_modesty_forecast_se_from_dsge(benchmark.linear_solution, vars_all, H; var_map=var_map)), vars_all
    elseif benchmark isa SSJEconomySolution
        return T.(_modesty_forecast_se_from_ssj(benchmark, vars_all, H; var_map=var_map)), vars_all
    elseif benchmark isa Economy
        sol = any(b -> b isa AbstractAgentBlock, benchmark.blocks) ?
              solve(benchmark, SSJ(; T_horizon=max(H, 200))) : solve(benchmark)
        return _modesty_resolve_se(T, pc, sol, var_map)
    elseif benchmark isa PolicyCausalEffects
        se = Matrix{T}(undef, H, n_v)
        for (i, s) in enumerate(pc.outcomes)
            ci = findfirst(==(s), benchmark.outcomes)
            ci === nothing && throw(ArgumentError(
                "outcome :$s not found in PolicyCausalEffects benchmark outcomes $(benchmark.outcomes)"))
            M = benchmark.Theta_x[ci]
            acc = zero(T)
            for h in 1:H
                cols = is_square(benchmark) ? _cf_surprise_cols(benchmark) : (1:size(M, 2))
                for q in cols
                    acc += abs2(M[h, q])
                end
                se[h, i] = sqrt(max(acc, zero(T)))
            end
        end
        for (k, s) in enumerate(pc.instruments)
            ck = findfirst(==(s), benchmark.instruments)
            ck === nothing && throw(ArgumentError(
                "instrument :$s not found in PolicyCausalEffects benchmark instruments $(benchmark.instruments)"))
            M = benchmark.Theta_z[ck]
            acc = zero(T)
            for h in 1:H
                cols = is_square(benchmark) ? _cf_surprise_cols(benchmark) : (1:size(M, 2))
                for q in cols
                    acc += abs2(M[h, q])
                end
                se[h, n_x + k] = sqrt(max(acc, zero(T)))
            end
        end
        return se, vars_all
    else
        throw(ArgumentError(
            "test_modesty: benchmark must be a VARModel, BVARPosterior, VECMModel, WoldRepresentation, DSGESolution, SSJEconomySolution, Economy, PolicyCausalEffects, or H × n_vars forecast-SE matrix, got $(typeof(benchmark))"))
    end
end

"""
    test_modesty(pc::PolicyCounterfactual, benchmark;
                 threshold=2.0, shock_cov=nothing, var_map=nothing) -> ModestyDiagnostic
    test_modesty(base::BaselinePath, ce::PolicyCausalEffects,
                 policy::Union{PolicyRule,PolicyLoss}, benchmark=ce; kwargs...) -> ModestyDiagnostic

Leeper & Zha (2003, *JME*) modesty diagnostic testing whether a policy intervention
remains small relative to `h`-step forecast-error uncertainty (`|η_{h,v}| ≤ threshold`,
default `2.0` standard errors) together with the joint Mahalanobis shock-magnitude
statistic ``{\\nu^*}' \\Sigma_\\nu^{-1} \\nu^* \\sim \\chi^2_{n_s}``.

# Keyword Arguments
- `floor`: optional Hebden–Winkler sequence-space lower-bound floor (`Real` scalar or length-`H` vector, e.g. `0.0` for a ZLB/ELB) enforced via active-set LCP (`nothing` when unconstrained).
- `mode`: expectation regime (`:news` for anticipated McKay–Wolf sequence-space policy news, or `:surprise` for Sims–Zha sequential unanticipated shocks).
- `ridge`: non-negative McKay–Wolf (2023) ridge penalty scalar `λ_ν >= 0` stabilizing ill-conditioned policy-shock projections.
- `ridge_weights`: optional `(n_s, n_s)` symmetric positive-semidefinite penalty matrix `Ω_ν` weighting policy-shock ridge regularization.
- `rule_weights`: optional horizon/equation weighting vector or PSD matrix `W_rule` for over-identified policy-rule matching.
- `shock_cov`: optional `(n_s, n_s)` covariance matrix of the policy-news shock menu (defaults to `I`).
- `threshold`: Leeper–Zha (2003) modesty threshold (default `2.0` standard deviations).
- `var_map`: optional index or symbol mapping aligning counterfactual outcomes onto benchmark forecast columns.
"""
function test_modesty(pc::PolicyCounterfactual{T}, benchmark;
                      threshold::Real=2.0,
                      shock_cov::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                      var_map=nothing) where {T<:AbstractFloat}
    (isfinite(threshold) && threshold > 0) || throw(ArgumentError(
        "threshold: expected finite positive modesty cutoff, got $threshold"))
    H = pc.H
    n_x = length(pc.outcomes)
    se, vars = _modesty_resolve_se(T, pc, benchmark, var_map)
    n_v = length(vars)

    eta = Matrix{T}(undef, H, n_v)
    tiny = sqrt(floatmin(T))
    for i in 1:n_x
        dx = pc.x_cf[i] - pc.x_base[i]
        @inbounds for h in 1:H
            eta[h, i] = se[h, i] <= tiny ? (abs(dx[h]) <= tiny ? zero(T) : T(Inf) * sign(dx[h])) :
                        dx[h] / se[h, i]
        end
    end
    if n_v > n_x
        for k in 1:length(pc.instruments)
            dz = pc.z_cf[k] - pc.z_base[k]
            col = n_x + k
            @inbounds for h in 1:H
                eta[h, col] = se[h, col] <= tiny ? (abs(dz[h]) <= tiny ? zero(T) : T(Inf) * sign(dz[h])) :
                              dz[h] / se[h, col]
            end
        end
    end
    inst_syms = n_v > n_x ? copy(pc.instruments) : Symbol[]

    max_abs = T[maximum(abs, @view(eta[:, v])) for v in 1:n_v]
    ov_max = maximum(max_abs; init=zero(T))
    modest = ov_max <= T(threshold)

    nu = pc.nu
    n_s = length(nu)
    mah = if shock_cov === nothing
        T(sum(abs2, nu))
    else
        size(shock_cov) == (n_s, n_s) || throw(ArgumentError(
            "shock_cov: expected size ($n_s, $n_s), got $(size(shock_cov))"))
        S_cov = Symmetric((Matrix{T}(shock_cov) + Matrix{T}(shock_cov)') ./ T(2))
        F_c = cholesky(S_cov; check=false)
        issuccess(F_c) || throw(ArgumentError(
            "shock_cov: expected symmetric positive-definite covariance matrix"))
        max(zero(T), T(dot(nu, F_c \ nu)))
    end
    pval = n_s > 0 ? T(ccdf(Chisq(n_s), Float64(mah))) : one(T)

    return ModestyDiagnostic{T}(
        copy(pc.outcomes), inst_syms, vars,
        eta, max_abs, ov_max, T(threshold), modest,
        copy(nu), copy(pc.shock_labels), mah, n_s, pval, se,
        pc.rule_name, H, nothing)
end

function test_modesty(base::BaselinePath{T}, ce::PolicyCausalEffects{T},
                      policy::Union{PolicyRule{T},PolicyLoss{T}},
                      benchmark=ce;
                      threshold::Real=2.0,
                      shock_cov::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                      var_map=nothing,
                      mode::Symbol=:news,
                      floor=nothing,
                      ridge::Real=0.0,
                      ridge_weights=nothing,
                      rule_weights=nothing) where {T<:AbstractFloat}
    pc = _suppress_warnings() do
        if policy isa PolicyRule
            counterfactual_rule(base, ce, policy; mode=mode, floor=floor,
                                ridge=ridge, ridge_weights=ridge_weights,
                                rule_weights=rule_weights, draws=:off)
        else
            optimal_policy(base, ce, policy; mode=mode, floor=floor,
                           ridge=ridge, ridge_weights=ridge_weights, draws=:off)
        end
    end
    return test_modesty(pc, benchmark; threshold=threshold, shock_cov=shock_cov,
                        var_map=var_map)
end
