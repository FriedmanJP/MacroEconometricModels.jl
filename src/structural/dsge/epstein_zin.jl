# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Stochastic / risky steady state (`stochastic_steady_state`), deterministic
stochastic-steady-state impulse response functions (`irf(...; from=:stochastic_ss)`),
and macro-finance asset-pricing & term-structure diagnostics (`asset_pricing_moments`)
for higher-order perturbation and Epstein–Zin recursive-preference DSGE models
(`V2X-01`, #1003).

# References
- Andreasen, M. M., Fernández-Villaverde, J., & Rubio-Ramírez, J. F. (2018).
  The pruned state-space system for non-linear DSGE models: theory and empirical
  applications. *Review of Economic Studies*, 85(1), 1–49.
- Bansal, R., & Yaron, A. (2004). Risks for the long run: a potential resolution
  of asset pricing puzzles. *Journal of Finance*, 59(4), 1481–1509.
- Basu, S., & Bundick, B. (2017). Uncertainty shocks in a model of effective
  demand. *Econometrica*, 85(3), 937–958.
- Caldara, D., Fernández-Villaverde, J., Rubio-Ramírez, J. F., & Yao, W. (2012).
  Computing DSGE models with recursive preferences and stochastic volatility.
  *Review of Economic Dynamics*, 15(2), 188–206.
- Rudebusch, G. D., & Swanson, E. T. (2012). The bond premium in a DSGE model
  with long-run real and nominal risks. *American Economic Journal:
  Macroeconomics*, 4(1), 105–143.
"""

# =============================================================================
# Stochastic / Risky Steady State
# =============================================================================

"""
    StochasticSteadyState{T<:AbstractFloat}

Stochastic (risky) steady state of a higher-order [`PerturbationSolution`](@ref),
defined as the zero-shock fixed point where future shock uncertainty (``\\sigma > 0``)
remains active.

# Fields
- `values::Vector{T}`: stochastic steady-state levels for user-declared endogenous variables (aligned with `varnames`).
- `deterministic_ss::Vector{T}`: deterministic steady-state levels for user-declared endogenous variables.
- `deviations::Vector{T}`: precautionary / risk shifts `values .- deterministic_ss`.
- `full_values::Vector{T}`: full solver-scale stochastic steady-state vector including any compiler auxiliaries.
- `xf::Vector{T}`: first-order pruned state component at the stochastic steady state.
- `xs::Vector{T}`: second-order pruned state component at the stochastic steady state.
- `xrd::Vector{T}`: third-order pruned state component at the stochastic steady state.
- `order::Int`: perturbation order (`1`, `2`, or `3`).
- `method::Symbol`: fixed-point formulation (`:pruned` or `:fixed_point`).
- `residual_norm::T`: sup-norm of the fixed-point residual at convergence.
- `converged::Bool`: `true` if the fixed-point residual satisfies tolerance.
- `varnames::Vector{String}`: endogenous variable names aligned with `values`.

# See Also
[`stochastic_steady_state`](@ref), [`irf`](@ref), [`asset_pricing_moments`](@ref), [`PerturbationSolution`](@ref)
"""
struct StochasticSteadyState{T<:AbstractFloat}
    values::Vector{T}
    deterministic_ss::Vector{T}
    deviations::Vector{T}
    full_values::Vector{T}
    xf::Vector{T}
    xs::Vector{T}
    xrd::Vector{T}
    order::Int
    method::Symbol
    residual_norm::T
    converged::Bool
    varnames::Vector{String}
end

function Base.show(io::IO, sss::StochasticSteadyState{T}) where {T}
    max_shift = isempty(sss.deviations) ? zero(T) : maximum(abs, sss.deviations)
    print(io, "StochasticSteadyState{$T}(order=", sss.order,
          ", method=:", sss.method,
          ", n_vars=", length(sss.values),
          ", max|shift|=", round(max_shift; sigdigits=4),
          ", converged=", sss.converged, ")")
end

"""
    report(io::IO, sss::StochasticSteadyState; digits=6)
    report(sss::StochasticSteadyState; digits=6)

Print a formatted table comparing the deterministic steady state, stochastic
(risky) steady state, and precautionary shift for every endogenous variable.

# Arguments
- `io::IO`: output stream (defaults to `stdout` in the one-argument method).
- `sss::StochasticSteadyState`: stochastic steady-state result from [`stochastic_steady_state`](@ref).

# Keyword Arguments
- `digits::Int=6`: decimal digits formatted in the table.

# See Also
[`stochastic_steady_state`](@ref), [`StochasticSteadyState`](@ref)
"""
function report(io::IO, sss::StochasticSteadyState{T}; digits::Int=6) where {T}
    nv = length(sss.varnames)
    data = Matrix{Any}(undef, nv, 4)
    @inbounds for i in 1:nv
        data[i, 1] = sss.varnames[i]
        data[i, 2] = _fmt(sss.deterministic_ss[i]; digits=digits)
        data[i, 3] = _fmt(sss.values[i]; digits=digits)
        data[i, 4] = _fmt(sss.deviations[i]; digits=digits)
    end
    title = "Stochastic Steady State (Order $(sss.order), :$(sss.method), ||r||=$(_fmt(sss.residual_norm; digits=2)))"
    _pretty_table(io, data;
                  title=title,
                  column_labels=["Variable", "Det. SS", "Stoch. SS", "Risk Shift"],
                  alignment=[:l, :r, :r, :r])
    return nothing
end

report(sss::StochasticSteadyState; digits::Int=6) = report(stdout, sss; digits=digits)

# Evaluate the unpruned perturbation polynomial map at state deviation x (shock ε)
function _eval_unpruned_policy(pss::PrunedStateSpace{T}, x_dev::AbstractVector{S},
                               shock::AbstractVector{S}) where {T,S<:Real}
    nx, ny, nv, ord = pss.nx, pss.ny, pss.nv, pss.order
    v = Vector{S}(undef, nv)
    @inbounds for i in 1:nx
        v[i] = x_dev[i]
    end
    @inbounds for j in 1:pss.n_eps
        v[nx + j] = shock[j]
    end

    x_next = pss.hx_state * x_dev + pss.eta_x * shock
    y_dev  = pss.gx_state * x_dev + pss.eta_y * shock

    if ord >= 2
        kv = kron(v, v)
        x_next = x_next + T(0.5) * (pss.hxx * kv) + T(0.5) * pss.hss
        y_dev  = y_dev  + T(0.5) * (pss.gxx * kv) + T(0.5) * pss.gss
        if ord >= 3
            k3 = kron(v, kv)
            x_next = x_next + (one(T) / T(6)) * (pss.hxxx * k3) +
                     T(0.5) * (pss.hssx * v) + (one(T) / T(6)) * pss.hsss
            y_dev  = y_dev  + (one(T) / T(6)) * (pss.gxxx * k3) +
                     T(0.5) * (pss.gssx * v) + (one(T) / T(6)) * pss.gsss
        end
    end
    return x_next, y_dev
end

function _scatter_full_vec(pss::PrunedStateSpace{T}, x_dev::AbstractVector{T},
                           y_dev::AbstractVector{T}) where {T}
    full = copy(pss.steady_state)
    @inbounds for (k, si) in enumerate(pss.state_indices)
        full[si] += x_dev[k]
    end
    @inbounds for (k, ci) in enumerate(pss.control_indices)
        full[ci] += y_dev[k]
    end
    return full
end

"""
    stochastic_steady_state(sol::PerturbationSolution{T};
                            method=:pruned, tol=1e-10, max_iter=200) -> StochasticSteadyState{T}
    stochastic_steady_state(econ::Economy;
                            order=3, ss=nothing, method=:pruned,
                            tol=1e-10, max_iter=200, kwargs...) -> StochasticSteadyState

Compute the exact stochastic (risky) steady state of a higher-order
perturbation solution, where future shock realizations are zero
(``\\varepsilon_{t+h} = 0``) while agents continue to account for future
uncertainty (``\\sigma > 0``).

# Arguments
- `sol::PerturbationSolution{T}` or `econ::Economy`: perturbation solution or structural economy.

# Keyword Arguments
- `method::Symbol=:pruned`: `:pruned` computes the exact closed-form fixed point
  of the Andreasen et al. (2018) pruned state-space recursion; `:fixed_point`
  solves the unpruned polynomial fixed point ``x^* = h(x^*, 0; \\sigma)`` via
  Powell Dogleg trust-region iterations initialized from the pruned solution.
- `tol::Real=1e-10`: residual convergence tolerance.
- `max_iter::Int=200`: maximum nonlinear fixed-point iterations for `method=:fixed_point`.
- `order::Int=3`: perturbation order used when dispatching directly on `Economy`.
- `ss=nothing`: optional precomputed [`EconomySteadyState`](@ref) for `Economy` dispatch.

# Returns
- [`StochasticSteadyState{T}`](@ref): stochastic steady state, precautionary shifts,
  and pruned state components ready for [`irf`](@ref)`(sol, H; from=:stochastic_ss)`.

# Throws
- `ArgumentError`: if `method` is not `:pruned` or `:fixed_point`, or if `tol <= 0`.

# See Also
[`StochasticSteadyState`](@ref), [`irf`](@ref), [`pruned_state_space`](@ref), [`asset_pricing_moments`](@ref)
"""
function stochastic_steady_state(
    sol::PerturbationSolution{T};
    method::Symbol=:pruned,
    tol::Real=1e-10,
    max_iter::Int=200,
) where {T<:AbstractFloat}
    method in (:pruned, :fixed_point) || throw(ArgumentError(
        "stochastic_steady_state: `method` must be :pruned or :fixed_point, got :$method."))
    tol > 0 || throw(ArgumentError("stochastic_steady_state: `tol` must be strictly positive."))
    max_iter >= 1 || throw(ArgumentError("stochastic_steady_state: `max_iter` must be >= 1."))

    pss = pruned_state_space(sol)
    nx = pss.nx
    n_eps = pss.n_eps
    zero_eps = zeros(T, n_eps)

    xf = zeros(T, nx)
    xs = zeros(T, nx)
    xrd = zeros(T, nx)
    local x_obs::Vector{T}, y_obs::Vector{T}
    rnorm = zero(T)
    converged = true

    if sol.order == 1 || nx == 0
        xf1, xs1, xrd1, x_obs, y_obs = _pss_step(pss, xf, xs, xrd, zero_eps)
        rnorm = nx == 0 ? zero(T) : T(maximum(abs, (xf1 + xs1 + xrd1) - (xf + xs + xrd)))
    elseif method === :pruned
        I_hx = Matrix{T}(I, nx, nx) - pss.hx_state
        xs = Vector{T}(I_hx \ (T(0.5) .* pss.hss))
        if sol.order >= 3
            xrd = Vector{T}(I_hx \ ((one(T) / T(6)) .* pss.hsss))
        end
        xf1, xs1, xrd1, x_obs, y_obs = _pss_step(pss, xf, xs, xrd, zero_eps)
        rnorm = T(max(maximum(abs, xf1 - xf), maximum(abs, xs1 - xs), maximum(abs, xrd1 - xrd)))
        converged = isfinite(rnorm) && rnorm <= max(T(tol), T(1e-8))
    else
        # Unpruned nonlinear risky steady state: x* = h(x*, 0; σ)
        I_hx = Matrix{T}(I, nx, nx) - pss.hx_state
        x0 = Vector{Float64}(I_hx \ (T(0.5) .* pss.hss .+ (sol.order >= 3 ? (one(T) / T(6)) .* pss.hsss : zeros(T, nx))))
        z_eps_f = zeros(Float64, n_eps)
        f_fp! = (F, x) -> begin
            xn, _ = _eval_unpruned_policy(pss, x, z_eps_f)
            @inbounds for i in 1:nx
                F[i] = xn[i] - x[i]
            end
            return F
        end
        res = _solve_nonlinear_dogleg(f_fp!, x0; abstol=Float64(tol), maxiters=max_iter)
        x_star = Vector{T}(res.u)
        x_chk, y_obs = _eval_unpruned_policy(pss, x_star, zero_eps)
        x_obs = x_star
        xf = copy(x_star)
        rnorm = T(maximum(abs, x_chk - x_star))
        converged = res.converged && isfinite(rnorm) && rnorm <= max(T(tol) * T(10), T(1e-8))
    end

    full_vals = _scatter_full_vec(pss, x_obs, y_obs)
    if sol.spec.augmented
        orig_idx = _original_var_indices(sol.spec)
        det_ss = Vector{T}(sol.steady_state[orig_idx])
        vals = Vector{T}(full_vals[orig_idx])
        vnames = String[string(s) for s in sol.spec.original_endog]
    else
        det_ss = Vector{T}(sol.steady_state)
        vals = Vector{T}(full_vals)
        vnames = copy(sol.spec.varnames)
    end
    devs = vals .- det_ss

    return StochasticSteadyState{T}(
        vals, det_ss, devs, full_vals,
        xf, xs, xrd,
        sol.order, method, rnorm, converged, vnames,
    )
end

function _dsge_to_order1_perturbation(sol::DSGESolution{T}) where {T<:AbstractFloat}
    n = sol.spec.n_endog
    n_eps = sol.spec.n_exog
    nv = n + n_eps
    hx = hcat(Matrix{T}(sol.G1), Matrix{T}(sol.impact))
    gx = zeros(T, 0, nv)
    eta = vcat(zeros(T, n, n_eps), Matrix{T}(I, n_eps, n_eps))
    return PerturbationSolution{T}(
        1,
        gx, hx,
        nothing, nothing, nothing, nothing,
        nothing, nothing, nothing, nothing, nothing, nothing,
        eta, Vector{T}(sol.spec.steady_state), collect(1:n), Int[],
        copy(sol.eu), sol.method, sol.spec, sol.linear,
    )
end

function stochastic_steady_state(
    sol::DSGESolution{T};
    method::Symbol=:pruned,
    tol::Real=1e-10,
    max_iter::Int=200,
) where {T<:AbstractFloat}
    return stochastic_steady_state(_dsge_to_order1_perturbation(sol);
                                   method=method, tol=tol, max_iter=max_iter)
end

function stochastic_steady_state(
    econ::Economy;
    order::Int=3,
    ss=nothing,
    method::Symbol=:pruned,
    tol::Real=1e-10,
    max_iter::Int=200,
    kwargs...,
)
    sol = solve(econ; method=:perturbation, order=order, ss=ss, kwargs...)
    return stochastic_steady_state(sol; method=method, tol=tol, max_iter=max_iter)
end

# =============================================================================
# Deterministic Stochastic-Steady-State IRFs (Basu & Bundick 2017; Andreasen et al. 2018)
# =============================================================================

function _sss_irf(
    sol::PerturbationSolution{T},
    horizon::Int;
    shock_size::T=one(T),
    sss_method::Symbol=:pruned,
    ci_method::Symbol=:none,
) where {T<:AbstractFloat}
    horizon >= 1 || throw(ArgumentError("irf: horizon must be >= 1, got $horizon."))
    sss = stochastic_steady_state(sol; method=sss_method)
    pss = pruned_state_space(sol)
    n = pss.n
    n_eps = pss.n_eps
    zero_eps = zeros(T, n_eps)

    base_full = sss.full_values
    point_irf = zeros(T, horizon, n, n_eps)

    for j in 1:n_eps
        ej = zeros(T, n_eps)
        ej[j] = shock_size

        if sss_method === :pruned
            xf = copy(sss.xf)
            xs = copy(sss.xs)
            xrd = copy(sss.xrd)
            for h in 1:horizon
                sh = h == 1 ? ej : zero_eps
                xf, xs, xrd, x_obs, y_obs = _pss_step(pss, xf, xs, xrd, sh)
                cur_full = _scatter_full_vec(pss, x_obs, y_obs)
                @inbounds for i in 1:n
                    point_irf[h, i, j] = cur_full[i] - base_full[i]
                end
            end
        else
            x_cur = copy(sss.xf)
            for h in 1:horizon
                sh = h == 1 ? ej : zero_eps
                x_cur, y_obs = _eval_unpruned_policy(pss, x_cur, sh)
                cur_full = _scatter_full_vec(pss, x_cur, y_obs)
                @inbounds for i in 1:n
                    point_irf[h, i, j] = cur_full[i] - base_full[i]
                end
            end
        end
    end

    if sol.spec.augmented
        orig_idx = _original_var_indices(sol.spec)
        point_irf = point_irf[:, orig_idx, :]
        var_names = String[string(s) for s in sol.spec.original_endog]
        n_out = length(orig_idx)
    else
        var_names = copy(sol.spec.varnames)
        n_out = n
    end
    shock_names = String[string(s) for s in sol.spec.exog]

    return ImpulseResponse{T}(
        point_irf,
        zeros(T, horizon, n_out, n_eps),
        zeros(T, horizon, n_out, n_eps),
        horizon,
        var_names,
        shock_names,
        ci_method,
    )
end

# =============================================================================
# Macro-Finance Asset-Pricing Moments & Yield Curve / Term Premia
# =============================================================================

"""
    AssetPricingMoments{T<:AbstractFloat}

Macro-finance asset-pricing diagnostics and term-structure curves computed from
a higher-order [`PerturbationSolution`](@ref).

All rates, premia, volatilities, and yield curves are reported in annualized
percentage points (`100 * annualization * mean(...)`, `100 * sqrt(annualization) * std(...)`),
except `sdf_mean`, `sdf_std`, `hansen_jagannathan_bound`, and `sharpe_ratio`
which are dimensionless ratios (Sharpe ratio annualized by `sqrt(annualization)`).

# Fields
- `rf_mean::T`: annualized mean real risk-free rate (%).
- `rf_std::T`: annualized volatility of the real risk-free rate (%).
- `equity_return_mean::T`: annualized mean equity return (%).
- `equity_premium::T`: annualized equity risk premium ``\\mathbb{E}[r_e - r_f]`` (%).
- `equity_std::T`: annualized equity return volatility (%).
- `sharpe_ratio::T`: annualized equity Sharpe ratio.
- `sdf_mean::T`: unconditional mean of the one-period real stochastic discount factor ``\\mathbb{E}[M]``.
- `sdf_std::T`: unconditional standard deviation of the one-period real SDF ``\\sigma(M)``.
- `hansen_jagannathan_bound::T`: maximum attainable one-period Sharpe ratio ``\\sigma(M)/\\mathbb{E}[M]`` (annualized).
- `maturities::Vector{Int}`: bond maturities (in model periods) evaluated on the yield curve.
- `real_yield_curve::Vector{T}`: annualized mean real zero-coupon yields (%) at `maturities`.
- `term_premia::Vector{T}`: annualized real bond term premia (%) at `maturities`.
- `nominal_yield_curve::Union{Nothing,Vector{T}}`: annualized mean nominal zero-coupon yields (%) when an inflation series is available, else `nothing`.
- `nominal_term_premia::Union{Nothing,Vector{T}}`: annualized nominal bond term premia (%) when an inflation series is available, else `nothing`.
- `annualization::Int`: periods per year (`4` for quarterly, `12` for monthly).
- `order::Int`: perturbation order of the underlying solution.
- `method::Symbol`: quadrature / simulation integration method identifier.

# See Also
[`asset_pricing_moments`](@ref), [`stochastic_steady_state`](@ref), [`report`](@ref)
"""
struct AssetPricingMoments{T<:AbstractFloat}
    rf_mean::T
    rf_std::T
    equity_return_mean::T
    equity_premium::T
    equity_std::T
    sharpe_ratio::T
    sdf_mean::T
    sdf_std::T
    hansen_jagannathan_bound::T
    maturities::Vector{Int}
    real_yield_curve::Vector{T}
    term_premia::Vector{T}
    nominal_yield_curve::Union{Nothing,Vector{T}}
    nominal_term_premia::Union{Nothing,Vector{T}}
    annualization::Int
    order::Int
    method::Symbol
end

function Base.show(io::IO, apm::AssetPricingMoments{T}) where {T}
    print(io, "AssetPricingMoments{$T}(order=", apm.order,
          ", rf=", round(apm.rf_mean; digits=2), "%",
          ", eq_prem=", round(apm.equity_premium; digits=2), "%",
          ", sharpe=", round(apm.sharpe_ratio; digits=3),
          ", HJ=", round(apm.hansen_jagannathan_bound; digits=3), ")")
end

"""
    report(io::IO, apm::AssetPricingMoments; digits=4)
    report(apm::AssetPricingMoments; digits=4)

Print formatted macro-finance asset-pricing and term-structure summary tables.

# Arguments
- `io::IO`: output stream (defaults to `stdout` in the one-argument method).
- `apm::AssetPricingMoments`: diagnostics computed by [`asset_pricing_moments`](@ref).

# Keyword Arguments
- `digits::Int=4`: decimal digits formatted in the tables.

# See Also
[`asset_pricing_moments`](@ref), [`AssetPricingMoments`](@ref)
"""
function report(io::IO, apm::AssetPricingMoments{T}; digits::Int=4) where {T}
    summary_data = Any[
        "Real Risk-Free Rate (mean, % p.a.)"     _fmt(apm.rf_mean; digits=digits);
        "Real Risk-Free Rate (std, % p.a.)"      _fmt(apm.rf_std; digits=digits);
        "Equity Return (mean, % p.a.)"           _fmt(apm.equity_return_mean; digits=digits);
        "Equity Risk Premium (% p.a.)"           _fmt(apm.equity_premium; digits=digits);
        "Equity Volatility (% p.a.)"             _fmt(apm.equity_std; digits=digits);
        "Equity Sharpe Ratio (ann.)"             _fmt(apm.sharpe_ratio; digits=digits);
        "SDF Mean E[M]"                          _fmt(apm.sdf_mean; digits=digits);
        "SDF Std σ(M)"                           _fmt(apm.sdf_std; digits=digits);
        "Hansen-Jagannathan Bound (ann.)"        _fmt(apm.hansen_jagannathan_bound; digits=digits);
    ]
    _pretty_table(io, summary_data;
                  title="Asset-Pricing Moments (Order $(apm.order), $(apm.annualization)x p.a.)",
                  column_labels=["Metric", "Value"],
                  alignment=[:l, :r])

    if !isempty(apm.maturities)
        key_mats = Int[m for m in (1, 4, 8, 12, 20, 40) if m in apm.maturities]
        if isempty(key_mats)
            key_mats = apm.maturities[unique(round.(Int, range(1, length(apm.maturities); length=min(6, length(apm.maturities)))))]
        end
        has_nom = apm.nominal_yield_curve !== nothing && apm.nominal_term_premia !== nothing
        ncols = has_nom ? 5 : 3
        yc_data = Matrix{Any}(undef, length(key_mats), ncols)
        for (r, m) in enumerate(key_mats)
            idx = findfirst(==(m), apm.maturities)::Int
            yc_data[r, 1] = m
            yc_data[r, 2] = _fmt(apm.real_yield_curve[idx]; digits=digits)
            yc_data[r, 3] = _fmt(apm.term_premia[idx]; digits=digits)
            if has_nom
                yc_data[r, 4] = _fmt((apm.nominal_yield_curve::Vector{T})[idx]; digits=digits)
                yc_data[r, 5] = _fmt((apm.nominal_term_premia::Vector{T})[idx]; digits=digits)
            end
        end
        cols = has_nom ?
            ["Maturity", "Real Yield (%)", "Real TP (%)", "Nom. Yield (%)", "Nom. TP (%)"] :
            ["Maturity", "Real Yield (%)", "Real TP (%)"]
        align = has_nom ? [:r, :r, :r, :r, :r] : [:r, :r, :r]
        _pretty_table(io, yc_data; title="Zero-Coupon Yield Curve & Term Premia",
                      column_labels=cols, alignment=align)
    end
    return nothing
end

report(apm::AssetPricingMoments; digits::Int=4) = report(stdout, apm; digits=digits)

# Resolve variable index from explicit symbol or ordered candidate list
function _find_endog_var(endog::Vector{Symbol}, explicit::Union{Nothing,Symbol},
                         candidates::Tuple{Vararg{Symbol}})
    if explicit !== nothing
        idx = findfirst(==(explicit), endog)
        idx === nothing && throw(ArgumentError(
            "asset_pricing_moments: variable `:$explicit` not found in model endogenous variables."))
        return idx
    end
    for c in candidates
        idx = findfirst(==(c), endog)
        idx !== nothing && return idx
    end
    return nothing
end

# Build an O(1) lookup closure reading variable `vidx` from `(x_obs, y_obs)`
function _make_obs_reader(pss::PrunedStateSpace{T}, vidx::Int) where {T}
    ss_val = pss.steady_state[vidx]
    si = findfirst(==(vidx), pss.state_indices)
    if si !== nothing
        pos = si::Int
        return (x_obs, y_obs) -> ss_val + x_obs[pos]
    end
    ci = findfirst(==(vidx), pss.control_indices)::Int
    return (x_obs, y_obs) -> ss_val + y_obs[ci]
end

@inline function _logsumexp_weighted(weights::AbstractVector{T}, vals::AbstractVector{T}) where {T}
    m = maximum(vals)
    acc = zero(T)
    @inbounds for q in eachindex(weights)
        acc += weights[q] * exp(vals[q] - m)
    end
    return m + log(max(acc, T(1e-300)))
end

function _compute_bond_curve_sss(
    pss::PrunedStateSpace{T},
    sss::StochasticSteadyState{T},
    read_log_m::Function,
    gh_nodes::Matrix{T},
    gh_weights::Vector{T},
    maturities::Vector{Int},
    annualization::Int,
) where {T<:AbstractFloat}
    nx = pss.nx
    n_eps = pss.n_eps
    n_q = length(gh_weights)
    N_max = maximum(maturities)
    zero_xf = zeros(T, nx)
    zero_eps = zeros(T, n_eps)

    # Evaluate log SDF across Gauss-Hermite nodes at the pruned stochastic steady state
    m_sss_nodes = Vector{T}(undef, n_q)
    for q in 1:n_q
        eq_vec = n_eps > 0 ? Vector{T}(view(gh_nodes, q, :)) : zero_eps
        _, _, _, x_o, y_o = _pss_step(pss, zero_xf, sss.xs, sss.xrd, eq_vec)
        m_sss_nodes[q] = read_log_m(x_o, y_o)
    end

    # Exact local state and shock Jacobians around SSS in the pruned coordinates (xf, δxrd).
    # At order 3, xrd_{t+1} = hx_state * xrd_t + hxx*(vf ⊗ vs*) + 0.5*hssx*vf + ... has
    # non-zero linear loadings (H_rd_x, eta_rd) on (xf_t, ε_{t+1}) that must enter alongside
    # (hx_state, eta_x) so higher-order certainty-equivalent / SDF sensitivities stay exact.
    g_m_f = zeros(T, nx)
    g_m_rd = zeros(T, nx)
    H_rd_x = zeros(T, nx, nx)
    eta_rd = zeros(T, nx, n_eps)
    h_fd = T(1e-5)
    inv_2h = one(T) / (T(2) * h_fd)
    xf_p = zeros(T, nx)
    xf_m = zeros(T, nx)
    for i in 1:nx
        xf_p[i] = h_fd
        xf_m[i] = -h_fd
        _, _, xrd_p, x_op, y_op = _pss_step(pss, xf_p, sss.xs, sss.xrd, zero_eps)
        _, _, xrd_m, x_om, y_om = _pss_step(pss, xf_m, sss.xs, sss.xrd, zero_eps)
        g_m_f[i] = (read_log_m(x_op, y_op) - read_log_m(x_om, y_om)) * inv_2h
        if pss.order >= 3
            @inbounds for r in 1:nx
                H_rd_x[r, i] = (xrd_p[r] - xrd_m[r]) * inv_2h
            end
        end
        xf_p[i] = zero(T)
        xf_m[i] = zero(T)
    end
    if pss.order >= 3 && nx > 0
        xrd_p = copy(sss.xrd)
        xrd_m = copy(sss.xrd)
        for i in 1:nx
            xrd_p[i] = sss.xrd[i] + h_fd
            xrd_m[i] = sss.xrd[i] - h_fd
            _, _, _, x_op, y_op = _pss_step(pss, zero_xf, sss.xs, xrd_p, zero_eps)
            _, _, _, x_om, y_om = _pss_step(pss, zero_xf, sss.xs, xrd_m, zero_eps)
            g_m_rd[i] = (read_log_m(x_op, y_op) - read_log_m(x_om, y_om)) * inv_2h
            xrd_p[i] = sss.xrd[i]
            xrd_m[i] = sss.xrd[i]
        end
        if n_eps > 0
            eps_p = zeros(T, n_eps)
            eps_m = zeros(T, n_eps)
            for j in 1:n_eps
                eps_p[j] = h_fd
                eps_m[j] = -h_fd
                _, _, xrd_ep, _, _ = _pss_step(pss, zero_xf, sss.xs, sss.xrd, eps_p)
                _, _, xrd_em, _, _ = _pss_step(pss, zero_xf, sss.xs, sss.xrd, eps_m)
                @inbounds for r in 1:nx
                    eta_rd[r, j] = (xrd_ep[r] - xrd_em[r]) * inv_2h
                end
                eps_p[j] = zero(T)
                eps_m[j] = zero(T)
            end
        end
    end

    scale = T(100 * annualization)
    mean_yields = Vector{T}(undef, N_max)
    mean_tp = Vector{T}(undef, N_max)

    m_bar = dot(gh_weights, m_sss_nodes)
    logP1 = pss.order == 1 ? m_bar : _logsumexp_weighted(gh_weights, m_sss_nodes)
    rf_sss = -logP1

    A_p = logP1
    A_eh = logP1
    B_f = copy(g_m_f)
    B_rd = copy(g_m_rd)
    mean_yields[1] = scale * (-A_p)
    mean_tp[1] = zero(T)

    buf_p = Vector{T}(undef, n_q)
    buf_eh = Vector{T}(undef, n_q)

    for k in 2:N_max
        eta_P = if n_eps > 0 && nx > 0
            pss.order >= 3 ? (pss.eta_x' * B_f + eta_rd' * B_rd) : (pss.eta_x' * B_f)
        else
            zeros(T, n_eps)
        end
        if pss.order == 1
            A_p_new = m_bar + A_p
            A_eh_new = -rf_sss + A_eh
        else
            @inbounds for q in 1:n_q
                ep_q = n_eps > 0 ? dot(eta_P, @view(gh_nodes[q, :])) : zero(T)
                buf_p[q] = m_sss_nodes[q] + A_p + ep_q
                buf_eh[q] = A_eh + ep_q
            end
            A_p_new = _logsumexp_weighted(gh_weights, buf_p)
            A_eh_new = -rf_sss + _logsumexp_weighted(gh_weights, buf_eh)
        end
        if nx > 0
            if pss.order >= 3
                B_f_new = g_m_f + pss.hx_state' * B_f + H_rd_x' * B_rd
                B_rd_new = g_m_rd + pss.hx_state' * B_rd
                B_f = B_f_new
                B_rd = B_rd_new
            else
                B_f = g_m_f + pss.hx_state' * B_f
            end
        end
        A_p = A_p_new
        A_eh = A_eh_new
        yk = -A_p / T(k)
        yek = -A_eh / T(k)
        mean_yields[k] = scale * yk
        mean_tp[k] = pss.order == 1 ? zero(T) : scale * (yk - yek)
    end

    yc = T[mean_yields[m] for m in maturities]
    tp = T[mean_tp[m] for m in maturities]
    return yc, tp
end

"""
    asset_pricing_moments(sol::PerturbationSolution{T};
                          sdf=nothing, risk_free=nothing, equity_return=nothing,
                          consumption_growth=nothing, dividend_growth=nothing,
                          inflation=nothing, leverage=1.0, maturities=1:40,
                          annualization=4, n_gh=5, n_periods=10_000,
                          burnin=500, rng=Random.Xoshiro(42)) -> AssetPricingMoments{T}
    asset_pricing_moments(econ::Economy; order=3, ss=nothing, kwargs...) -> AssetPricingMoments

Compute macro-finance asset-pricing moments (risk-free rate, equity risk premium,
Sharpe ratio, Hansen–Jagannathan bound) and multi-maturity real and nominal
zero-coupon yield curves and term premia from a higher-order perturbation solution.

# Arguments
- `sol::PerturbationSolution{T}` or `econ::Economy`: perturbation solution or structural economy.

# Keyword Arguments
- `sdf::Union{Nothing,Symbol}=nothing`: endogenous variable representing the one-period real SDF (level or log); auto-detected among `:m_sdf`, `:m_real`, `:log_sdf`, `:M_sdf`, `:M`, `:sdf` when `nothing`.
- `risk_free::Union{Nothing,Symbol}=nothing`: optional risk-free rate variable (computed directly from `E_t[M_{t+1}]` via Gauss–Hermite quadrature when `nothing`).
- `equity_return::Union{Nothing,Symbol}=nothing`: optional equity/asset return variable (auto-detected among `:r_m`, `:r_eq`, `:r_equity`, `:r_c`, `:rk`; if absent, prices a levered claim on consumption/dividend growth).
- `consumption_growth::Union{Nothing,Symbol}=nothing`: optional log consumption growth variable used when pricing a synthetic levered equity claim.
- `dividend_growth::Union{Nothing,Symbol}=nothing`: optional log dividend growth variable used when pricing a synthetic equity claim.
- `inflation::Union{Nothing,Symbol}=nothing`: optional inflation variable (auto-detected among `:pi`, `:pinf`, `:inflation`, `:π`) enabling nominal yield curves and term premia via ``m_{t+1}^{\\\$} = m_{t+1} - \\pi_{t+1}``.
- `leverage::Real=1.0`: leverage multiplier applied to consumption growth when pricing a synthetic equity claim.
- `maturities::AbstractVector{<:Integer}=1:40`: zero-coupon bond maturities (in model periods).
- `annualization::Int=4`: periods per year (`4` for quarterly, `12` for monthly).
- `n_gh::Int=5`: Gauss–Hermite nodes per shock dimension (automatically capped for high shock dimensions).
- `n_periods::Int=10_000`: ergodic simulation length for unconditional moments.
- `burnin::Int=500`: burn-in periods discarded before computing moments.
- `rng::AbstractRNG=Random.Xoshiro(42)`: random number generator for antithetic ergodic simulation.

# Returns
- [`AssetPricingMoments{T}`](@ref): annualized asset-pricing moments and yield/term-premium curves.

# See Also
[`AssetPricingMoments`](@ref), [`stochastic_steady_state`](@ref), [`report`](@ref)
"""
function asset_pricing_moments(
    sol::PerturbationSolution{T};
    sdf::Union{Nothing,Symbol}=nothing,
    risk_free::Union{Nothing,Symbol}=nothing,
    equity_return::Union{Nothing,Symbol}=nothing,
    consumption_growth::Union{Nothing,Symbol}=nothing,
    dividend_growth::Union{Nothing,Symbol}=nothing,
    inflation::Union{Nothing,Symbol}=nothing,
    leverage::Real=1.0,
    maturities::AbstractVector{<:Integer}=1:40,
    annualization::Int=4,
    n_gh::Int=5,
    n_periods::Int=10_000,
    burnin::Int=500,
    rng::AbstractRNG=Random.Xoshiro(42),
) where {T<:AbstractFloat}
    annualization >= 1 || throw(ArgumentError("asset_pricing_moments: `annualization` must be >= 1."))
    n_periods >= 20 || throw(ArgumentError("asset_pricing_moments: `n_periods` must be >= 20."))
    burnin >= 0 || throw(ArgumentError("asset_pricing_moments: `burnin` must be >= 0."))
    mats = Int[Int(m) for m in maturities]
    all(>=(1), mats) || throw(ArgumentError("asset_pricing_moments: all `maturities` must be >= 1."))

    pss = pruned_state_space(sol)
    endog = sol.spec.endog
    n_eps = pss.n_eps
    nx = pss.nx

    sdf_idx = _find_endog_var(endog, sdf, (:m_sdf, :m_real, :log_sdf, :M_sdf, :M, :sdf))
    sdf_idx === nothing && throw(ArgumentError(
        "asset_pricing_moments: could not auto-detect real SDF variable; pass `sdf=:varname`."))
    sdf_ss = pss.steady_state[sdf_idx]
    sdf_is_log = sdf_ss <= T(0.25)
    read_sdf_raw = _make_obs_reader(pss, sdf_idx)
    read_log_sdf(x_o, y_o) = begin
        v = read_sdf_raw(x_o, y_o)
        sdf_is_log ? v : log(max(v, T(1e-12)))
    end

    eq_idx = _find_endog_var(endog, equity_return, (:r_m, :r_eq, :r_equity, :r_c, :rk))
    eq_is_log = eq_idx === nothing ? true : (pss.steady_state[eq_idx] <= T(0.5))
    read_eq_raw = eq_idx === nothing ? nothing : _make_obs_reader(pss, eq_idx)
    read_log_eq(x_o, y_o) = begin
        v = read_eq_raw(x_o, y_o)
        eq_is_log ? v : log(max(v, T(1e-12)))
    end

    rf_idx = _find_endog_var(endog, risk_free, ())
    rf_is_log = rf_idx === nothing ? true : (pss.steady_state[rf_idx] <= T(0.5))
    read_rf_raw = rf_idx === nothing ? nothing : _make_obs_reader(pss, rf_idx)

    inf_idx = _find_endog_var(endog, inflation, (:pi, :pinf, :inflation, :π))
    inf_is_log = inf_idx === nothing ? true : (pss.steady_state[inf_idx] <= T(0.5))
    read_inf_raw = inf_idx === nothing ? nothing : _make_obs_reader(pss, inf_idx)
    read_log_inf(x_o, y_o) = begin
        v = read_inf_raw(x_o, y_o)
        inf_is_log ? v : log(max(v, T(1e-12)))
    end

    dg_idx = _find_endog_var(endog, dividend_growth, (:dd, :g_d, :d_growth))
    cg_idx = _find_endog_var(endog, consumption_growth, (:dc, :g_c, :c_growth, :C, :c))

    # Antithetic ergodic simulation of pruned state space
    T_tot = burnin + n_periods
    shocks = zeros(T, T_tot, n_eps)
    if n_eps > 0
        half = div(T_tot, 2)
        raw_e = randn(rng, T, max(half, 1), n_eps)
        for t in 1:half
            shocks[t, :] = view(raw_e, t, :)
            shocks[half + t, :] = -view(raw_e, t, :)
        end
        if isodd(T_tot)
            shocks[T_tot, :] = randn(rng, T, n_eps)
        end
    end

    sss = stochastic_steady_state(sol; method=:pruned)
    xf = copy(sss.xf)
    xs = copy(sss.xs)
    xrd = copy(sss.xrd)

    n_cloud = min(n_periods, 300)
    stride = max(1, div(n_periods, n_cloud))
    cloud_xf = Matrix{T}(undef, n_cloud, nx)
    cloud_xs = Matrix{T}(undef, n_cloud, nx)
    cloud_xrd = Matrix{T}(undef, n_cloud, nx)
    c_pos = 0

    log_m_series = Vector{T}(undef, n_periods)
    log_eq_series = eq_idx === nothing ? T[] : Vector{T}(undef, n_periods)
    rf_series = rf_idx === nothing ? T[] : Vector{T}(undef, n_periods)
    c_series = (eq_idx === nothing && dg_idx === nothing && cg_idx !== nothing) ? Vector{T}(undef, n_periods) : T[]
    dg_series = (eq_idx === nothing && dg_idx !== nothing) ? Vector{T}(undef, n_periods) : T[]

    read_dg = dg_idx === nothing ? nothing : _make_obs_reader(pss, dg_idx)
    read_cg = cg_idx === nothing ? nothing : _make_obs_reader(pss, cg_idx)
    cg_is_level = cg_idx !== nothing && !(endog[cg_idx] in (:dc, :g_c, :c_growth)) && pss.steady_state[cg_idx] > T(0.25)

    for t in 1:T_tot
        sh_t = n_eps > 0 ? Vector{T}(view(shocks, t, :)) : zeros(T, 0)
        if t > burnin
            idx_p = t - burnin
            if c_pos < n_cloud && ((idx_p - 1) % stride == 0)
                c_pos += 1
                cloud_xf[c_pos, :] = xf
                cloud_xs[c_pos, :] = xs
                cloud_xrd[c_pos, :] = xrd
            end
        end
        xf, xs, xrd, x_obs, y_obs = _pss_step(pss, xf, xs, xrd, sh_t)
        if t > burnin
            idx_p = t - burnin
            log_m_series[idx_p] = read_log_sdf(x_obs, y_obs)
            if eq_idx !== nothing
                log_eq_series[idx_p] = read_log_eq(x_obs, y_obs)
            elseif read_dg !== nothing
                dg_series[idx_p] = read_dg(x_obs, y_obs)
            elseif read_cg !== nothing
                c_series[idx_p] = read_cg(x_obs, y_obs)
            end
            if read_rf_raw !== nothing
                rv = read_rf_raw(x_obs, y_obs)
                rf_series[idx_p] = rf_is_log ? rv : log(max(rv, T(1e-12)))
            end
        end
    end
    n_cloud = c_pos
    cloud_xf = cloud_xf[1:n_cloud, :]
    cloud_xs = cloud_xs[1:n_cloud, :]
    cloud_xrd = cloud_xrd[1:n_cloud, :]
    # Anchor the first cloud state at the exact stochastic steady state
    if n_cloud >= 1
        cloud_xf[1, :] = sss.xf
        cloud_xs[1, :] = sss.xs
        cloud_xrd[1, :] = sss.xrd
    end

    # Gauss-Hermite conditional expectations across ergodic cloud
    if n_eps == 0
        gh_nodes = zeros(T, 1, 0)
        gh_weights = T[one(T)]
    else
        n_gh_eff = n_eps <= 2 ? min(n_gh, 5) : (n_eps == 3 ? min(n_gh, 3) : 2)
        gh_nodes, gh_weights = _gauss_hermite_scaled(n_gh_eff, Matrix{T}(I, n_eps, n_eps))
    end
    n_q = length(gh_weights)

    cond_rf = Vector{T}(undef, n_cloud)
    m_buf = Vector{T}(undef, n_q)
    for t in 1:n_cloud
        xft = Vector{T}(view(cloud_xf, t, :))
        xst = Vector{T}(view(cloud_xs, t, :))
        xrdt = Vector{T}(view(cloud_xrd, t, :))
        for q in 1:n_q
            eq_vec = n_eps > 0 ? Vector{T}(view(gh_nodes, q, :)) : zeros(T, 0)
            _, _, _, x_o, y_o = _pss_step(pss, xft, xst, xrdt, eq_vec)
            m_buf[q] = read_log_sdf(x_o, y_o)
        end
        cond_rf[t] = sol.order == 1 ? -dot(gh_weights, m_buf) : -_logsumexp_weighted(gh_weights, m_buf)
    end

    # SDF moments & Hansen-Jagannathan bound
    M_series = exp.(log_m_series)
    sdf_mean = mean(M_series)
    sdf_std = std(M_series)
    hj_bound = sqrt(T(annualization)) * (sdf_std / max(sdf_mean, T(1e-12)))

    # Risk-free rate moments (annualized %)
    rf_src = rf_idx === nothing ? cond_rf : rf_series
    rf_mean = T(100 * annualization) * mean(rf_src)
    rf_std = T(100) * sqrt(T(annualization)) * std(rf_src)

    # Equity return & equity risk premium (annualized %)
    local eq_ret_mean::T, eq_prem::T, eq_std::T
    if eq_idx !== nothing
        # Compute simple-equivalent log-adjusted excess return (E[r_e - r_f] + 0.5 Var(r_e) at order >= 2)
        eq_std = T(100) * sqrt(T(annualization)) * std(log_eq_series)
        if sol.order == 1
            eq_ret_mean = rf_mean
            eq_prem = zero(T)
        else
            mean_re_ann = T(100 * annualization) * (mean(log_eq_series) + T(0.5) * var(log_eq_series))
            mean_rf_ann = rf_mean
            eq_ret_mean = mean_re_ann
            eq_prem = mean_re_ann - mean_rf_ann
        end
    else
        # Synthetic levered dividend/consumption claim priced via SDF covariance
        d_growth = if !isempty(dg_series)
            dg_series
        elseif !isempty(c_series)
            if cg_is_level
                log.(max.(c_series[2:end], T(1e-12))) .- log.(max.(c_series[1:end-1], T(1e-12)))
            else
                c_series
            end .* T(leverage)
        else
            zeros(T, n_periods)
        end
        m_align = length(d_growth) == n_periods ? log_m_series : log_m_series[2:end]
        if sol.order == 1 || isempty(d_growth)
            eq_ret_mean = rf_mean
            eq_prem = zero(T)
            eq_std = isempty(d_growth) ? zero(T) : T(100) * sqrt(T(annualization)) * std(d_growth)
        else
            cov_md = cov(m_align, d_growth)
            eq_prem = T(100 * annualization) * (-cov_md)
            eq_ret_mean = rf_mean + eq_prem
            eq_std = T(100) * sqrt(T(annualization)) * std(d_growth)
        end
    end
    sharpe = eq_std > T(1e-10) ? (eq_prem / eq_std) : zero(T)

    # Real & nominal zero-coupon yield curves and term premia (exact affine-SSS GH recursion)
    real_yc, real_tp = isempty(mats) ? (T[], T[]) :
        _compute_bond_curve_sss(pss, sss, read_log_sdf, gh_nodes, gh_weights, mats, annualization)
    nom_yc, nom_tp = if inf_idx !== nothing && !isempty(mats)
        read_log_nom = (x_o, y_o) -> read_log_sdf(x_o, y_o) - read_log_inf(x_o, y_o)
        _compute_bond_curve_sss(pss, sss, read_log_nom, gh_nodes, gh_weights, mats, annualization)
    else
        (nothing, nothing)
    end

    return AssetPricingMoments{T}(
        rf_mean, rf_std, eq_ret_mean, eq_prem, eq_std, sharpe,
        sdf_mean, sdf_std, hj_bound,
        mats, real_yc, real_tp, nom_yc, nom_tp,
        annualization, sol.order, :pruned_gh,
    )
end

function asset_pricing_moments(
    sol::DSGESolution{T};
    sdf::Union{Nothing,Symbol}=nothing,
    risk_free::Union{Nothing,Symbol}=nothing,
    equity_return::Union{Nothing,Symbol}=nothing,
    consumption_growth::Union{Nothing,Symbol}=nothing,
    dividend_growth::Union{Nothing,Symbol}=nothing,
    inflation::Union{Nothing,Symbol}=nothing,
    leverage::Real=1.0,
    maturities::AbstractVector{<:Integer}=1:40,
    annualization::Int=4,
    n_gh::Int=5,
    n_periods::Int=10_000,
    burnin::Int=500,
    rng::AbstractRNG=Random.Xoshiro(42),
) where {T<:AbstractFloat}
    return asset_pricing_moments(
        _dsge_to_order1_perturbation(sol);
        sdf=sdf, risk_free=risk_free, equity_return=equity_return,
        consumption_growth=consumption_growth, dividend_growth=dividend_growth,
        inflation=inflation, leverage=leverage, maturities=maturities,
        annualization=annualization, n_gh=n_gh, n_periods=n_periods,
        burnin=burnin, rng=rng,
    )
end

function asset_pricing_moments(
    econ::Economy;
    order::Int=3,
    ss=nothing,
    sdf::Union{Nothing,Symbol}=nothing,
    risk_free::Union{Nothing,Symbol}=nothing,
    equity_return::Union{Nothing,Symbol}=nothing,
    consumption_growth::Union{Nothing,Symbol}=nothing,
    dividend_growth::Union{Nothing,Symbol}=nothing,
    inflation::Union{Nothing,Symbol}=nothing,
    leverage::Real=1.0,
    maturities::AbstractVector{<:Integer}=1:40,
    annualization::Int=4,
    n_gh::Int=5,
    n_periods::Int=10_000,
    burnin::Int=500,
    rng::AbstractRNG=Random.Xoshiro(42),
    kwargs...,
)
    sol = solve(econ; method=:perturbation, order=order, ss=ss, kwargs...)
    return asset_pricing_moments(
        sol;
        sdf=sdf, risk_free=risk_free, equity_return=equity_return,
        consumption_growth=consumption_growth, dividend_growth=dividend_growth,
        inflation=inflation, leverage=leverage, maturities=maturities,
        annualization=annualization, n_gh=n_gh, n_periods=n_periods,
        burnin=burnin, rng=rng,
    )
end
