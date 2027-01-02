# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Analysis functions for Heterogeneous Agent DSGE models.

Provides:
- `irf`, `fevd`, `simulate` dispatch for `HADSGESolution` (delegates to linear_solution)
- `distribution_irf` — wealth distribution dynamics after an aggregate shock
- `inequality_irf` — Gini and percentile responses over time
- `simulate_panel` — individual-level panel simulation from steady-state policies

# References
- Reiter, M. (2009). Solving heterogeneous-agent models by projection and
  perturbation. *Journal of Economic Dynamics and Control*, 33(3), 649–665.
- Krusell, P., & Smith, A. A. (1998). Income and wealth heterogeneity in the
  macroeconomy. *Journal of Political Economy*, 106(5), 867–896.
"""


# =============================================================================
# Internal HA-DSGE Solve Dispatcher (_ha_solve)
# =============================================================================

function _ha_solve(spec::_CompiledSpec{T}; method::Symbol=:ssj,
                   ss::Union{Nothing,HASteadyState{T}}=nothing,
                   kwargs...) where {T<:AbstractFloat}
    if get(kwargs, :hh_solver, :egm) === :vfi && method === :krusell_smith
        throw(ArgumentError(
            "solve: hh_solver=:vfi is not implemented for method=:krusell_smith " *
            "(the KS household problem has aggregate (K, z) in the state). " *
            "Use hh_solver=:egm, or solve the stationary problem with " *
            "compute_steady_state(...; hh_solver=:vfi) separately."))
    end
    n_hh = count(a -> a isa HouseholdSystem, values(spec.agents))
    if n_hh > 0 && n_hh != length(spec.agents)
        throw(ArgumentError(
            "solve: mixed agent kinds (" *
            join(string.(keys(spec.agents)), ", ") *
            ") require an Economy multi-block DAG."))
    end
    if n_hh > 1
        method === :ssj || throw(ArgumentError(
            "solve: multiple HouseholdSystems only support method=:ssj; " *
            "Reiter / Krusell-Smith require a single household block."))
        return _ssj_solve_multipop(spec; ss=ss, kwargs...)
    end
    if ss === nothing
        ss_keys = (:K_init, :r_bounds, :max_iter, :tol, :verbose, :price_fn,
                   :n_moments, :n_quad, :grid_check, :winberry_tol, :hh_solver)
        ss_kwargs = Dict{Symbol,Any}()
        for k in ss_keys
            if haskey(kwargs, k)
                ss_kwargs[k] = kwargs[k]
            end
        end
        ss = compute_steady_state(spec; ss_kwargs...)
    end

    if method === :ssj
        T_horizon = get(kwargs, :T_horizon, 300)
        n_reduced = get(kwargs, :n_reduced, 30)
        cached_block_jacs = get(kwargs, :cached_block_jacs, nothing)
        return _ssj_solve(spec, ss; T_horizon=T_horizon, n_reduced=n_reduced,
                          cached_block_jacs=cached_block_jacs)

    elseif method === :reiter
        n_reduced = get(kwargs, :n_reduced, 30)
        reiter_params = merge(
            Dict{Symbol,T}(k => T(v) for (k, v) in spec.param_values),
            _hh(spec).het_params)
        reiter_res =
            if _hh(spec).distribution === :winberry
            _winberry_linearize(
                ss, _hh(spec).individual, _hh(spec).grid, _hh(spec).income;
                n_moments=get(kwargs, :n_moments, 3),
                n_quad=get(kwargs, :n_quad, 4),
                model=_hh(spec).model, het_params=reiter_params,
                hh_solver=get(kwargs, :hh_solver, :egm),
            )
        else
            _reiter_linearize(
                ss, _hh(spec).individual, _hh(spec).grid, _hh(spec).income;
                n_reduced=n_reduced,
                model=_hh(spec).model, het_params=reiter_params,
                hh_solver=get(kwargs, :hh_solver, :egm),
            )
        end
        G1, impact, n_red, explained, U_k, C_obs, D_obs = reiter_res[1:7]
        obs_names = length(reiter_res) >= 8 ? Vector{String}(reiter_res[8]) : String[]

        n_sys = size(G1, 1)
        endog_names = [Symbol("x_$i") for i in 1:n_sys]
        exog_names = [:epsilon]
        dummy_spec_inner = _CompiledSpec{T}(
            endog_names, exog_names, Symbol[], Dict{Symbol,T}(),
            [:(0 + 0) for _ in 1:n_sys],
            [((yt, yl, yle, eps, th) -> zero(T)) for _ in 1:n_sys],
            0, Int[], zeros(T, n_sys), nothing
        )
        C_sol = zeros(T, n_sys)
        eigenvalues = eigvals(G1)
        rho = maximum(abs, eigenvalues)
        eu = rho < one(T) + T(1e-8) ? [1, 1] : [0, 0]
        Gamma0 = Matrix{T}(I, n_sys, n_sys)
        linear = LinearDSGE{T}(Gamma0, copy(G1), zeros(T, n_sys), copy(impact),
                                zeros(T, n_sys, 0), dummy_spec_inner)
        dsge_sol = DSGESolution{T}(G1, impact, C_sol, eu, :reiter, eigenvalues,
                                    dummy_spec_inner, linear)
        reduction_basis = U_k
        return HADSGESolution{T}(ss, dsge_sol, :reiter, spec, reduction_basis,
                                  _hh(spec).grid.total_individual_states, n_red,
                                  explained, nothing, C_obs, D_obs;
                                  obs_names=obs_names)

    elseif method === :krusell_smith
        T_sim = get(kwargs, :T_sim, 11000)
        T_burn = get(kwargs, :T_burn, 1000)
        max_outer = get(kwargs, :max_outer, 20)
        rho_z = get(kwargs, :rho_z, 0.95)
        sigma_z = get(kwargs, :sigma_z, 0.007)
        rho_e = get(kwargs, :rho_e, get(_hh(spec).het_params, :rho_e, 0.9))
        sigma_e = get(kwargs, :sigma_e, get(_hh(spec).het_params, :sigma_e, 0.01))
        n_z = get(kwargs, :n_z, 3)
        n_K = get(kwargs, :n_K, 7)
        z_channel = Symbol(get(kwargs, :z_channel, :tfp))
        seed = get(kwargs, :seed, 1234)

        @info "Krusell–Smith: solving the PLM fixed point by simulation " *
              "(T_sim=$T_sim, max_outer=$max_outer) — this can take several minutes…"
        raw = _krusell_smith_solve(ss, _hh(spec).individual, _hh(spec).grid, _hh(spec).income,
                                    _default_cobb_douglas_price_fn,
                                    _hh(spec).het_params;
                                    T_sim=T_sim, T_burn=T_burn,
                                    max_outer=max_outer,
                                    rho_z=rho_z, sigma_z=sigma_z,
                                    model=_hh(spec).model, rho_e=rho_e, sigma_e=sigma_e,
                                    n_z=Int(n_z), n_K=Int(n_K),
                                    z_channel=z_channel,
                                    seed=Int(seed))
        ks_manifest = capture_manifest(; seed=Int(seed), settings=Dict{String,Any}(
            "method" => "krusell_smith", "T_sim" => Int(T_sim), "T_burn" => Int(T_burn),
            "max_outer" => Int(max_outer), "rho_z" => Float64(rho_z),
            "sigma_z" => Float64(sigma_z), "z_channel" => String(z_channel),
            "rho_e" => Float64(rho_e), "sigma_e" => Float64(sigma_e),
            "n_z" => Int(n_z), "n_K" => Int(n_K)))
        return KrusellSmithSolution{T}(ss, raw.plm_coefficients, raw.r_squared,
                                        spec, raw.converged, raw.iterations;
                                        manifest=ks_manifest)
    else
        throw(ArgumentError(
            "solve: unknown HA-DSGE solution method :$method — use :ssj, :reiter, or :krusell_smith."))
    end
end

# =============================================================================
# irf / fevd / simulate — delegate to linear_solution
# =============================================================================

# Names of the aggregate outputs carried by the Ho-Kalman observation map C_obs.
# SSJ realizes a single aggregate (the general r→K path reports K; Huggett clears
# and reports the rate r); Reiter uses the identity map over its reduced system
# (K and Z are explicit states), so its coordinate names are reported.
function _ha_obs_names(sol::HADSGESolution)
    n_out = size(sol.C_obs, 1)
    if !isempty(sol.obs_names) && length(sol.obs_names) == n_out
        return copy(sol.obs_names)
    end
    if sol.method in (:ssj, :reiter)
        hhs = HouseholdSystem[v for v in values(sol.spec.agents) if v isa HouseholdSystem]
        name = (!isempty(hhs) && all(hh -> hh.model === :huggett, hhs)) ? "r" : "K"
        return n_out == 1 ? [name] : ["obs_$i" for i in 1:n_out]
    else
        endog = sol.linear_solution.spec.endog
        return n_out == length(endog) ? [string(s) for s in endog] :
               ["x_$i" for i in 1:n_out]
    end
end

function Base.getproperty(sol::HADSGESolution, s::Symbol)
    if s === :variables
        return _ha_obs_names(sol)
    end
    return getfield(sol, s)
end

function Base.propertynames(sol::HADSGESolution, private::Bool=false)
    return (fieldnames(typeof(sol))..., :variables)
end


"""
    irf(sol::HADSGESolution{T}, horizon::Int; kwargs...) -> ImpulseResponse{T}

Impulse responses of the **aggregate outputs** of a linearized HA-DSGE solution.

The Ho-Kalman/Reiter reduced system is `x_{t+1} = A x_t + B ε_t`, `y_t = C_obs x_t
+ D_obs ε_t` (`x_0 = 0`). The reported aggregate response reproduces the realized
IRF sequence `h[k]` of the output: the impact (`h=0`, row 1) is the direct feed-through
`D_obs = h[0]`, and horizon `h ≥ 1` (row `h + 1`) is `C_obs · A^(h-1) · B = h[h]` — i.e. in
`(K, r, Y, …)` coordinates, not the abstract reduced state `x_1..x_n` the raw
`linear_solution` would return.
"""
function irf(sol::HADSGESolution{T}, horizon::Int;
             ci_method::Symbol=:none, kwargs...) where {T<:AbstractFloat}
    horizon <= 0 && throw(ArgumentError("horizon must be positive; got $horizon"))
    validate_option(ci_method, "ci_method", (:none,))
    lsol = sol.linear_solution
    G1 = lsol.G1
    B = lsol.impact
    n_state = size(G1, 1)
    n_shocks = size(B, 2)
    C = sol.C_obs
    D = sol.D_obs
    n_out = size(C, 1)

    point_irf = zeros(T, horizon, n_out, n_shocks)
    Gpow = Matrix{T}(I, n_state, n_state)   # at horizon h>=2, Gpow = G1^(h-2)
    for h in 1:horizon
        if h == 1
            Y_h = D                          # impact = h[0] = D_obs feed-through
        else
            Y_h = C * (Gpow * B)             # h[h-1] = C·A^(h-2)·B
            Gpow = Gpow * G1
        end
        for j in 1:n_shocks
            point_irf[h, :, j] = Y_h[:, j]
        end
    end

    var_names = _ha_obs_names(sol)
    shock_names = [string(s) for s in lsol.spec.exog]
    length(shock_names) == n_shocks || (shock_names = ["shock_$j" for j in 1:n_shocks])
    ci_lower = zeros(T, horizon, n_out, n_shocks)
    ci_upper = zeros(T, horizon, n_out, n_shocks)
    return ImpulseResponse{T}(point_irf, ci_lower, ci_upper, horizon,
                              var_names, shock_names, ci_method)
end

"""
    fevd(sol::HADSGESolution{T}, horizon::Int; kwargs...) -> FEVD{T}

Forecast error variance decomposition of the aggregate outputs (built from the
observation-mapped `irf`).
"""
function fevd(sol::HADSGESolution{T}, horizon::Int; kwargs...) where {T<:AbstractFloat}
    ir = irf(sol, horizon)
    decomp, props = _fevd_accumulate(ir)
    return FEVD{T}(decomp, props, ir.variables, ir.shocks)
end

"""
    simulate(sol::HADSGESolution{T}, T_periods::Int; kwargs...) -> Matrix{T}

Simulate the aggregate-output deviation path `y_t = C_obs x_t + D_obs ε_t` of the
reduced HA-DSGE system. Returns a `T_periods × n_out` matrix of aggregate
deviations. `shock_draws`/`rng` are forwarded.
"""
function simulate(sol::HADSGESolution{T}, T_periods::Int;
                  shock_draws::Union{Nothing,AbstractMatrix}=nothing,
                  rng=Random.default_rng(),
                  seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    lsol = sol.linear_solution
    G1 = lsol.G1
    B = lsol.impact
    n_state = size(G1, 1)
    n_shocks = size(B, 2)
    C = sol.C_obs
    D = sol.D_obs
    n_out = size(C, 1)

    if shock_draws !== nothing
        size(shock_draws) == (T_periods, n_shocks) || throw(DimensionMismatch(
            "simulate: shock_draws has size $(size(shock_draws)), expected ($T_periods, $n_shocks) — pass a T_periods × n_shocks matrix."))
        e = T.(shock_draws)
    else
        e = randn(rng, T, T_periods, n_shocks)
    end

    x = zeros(T, n_state)                      # x_0 = 0
    out = zeros(T, T_periods, n_out)
    for t in 1:T_periods
        e_t = e[t, :]
        out[t, :] = C * x .+ D * e_t           # y_t = C·x_t + D·ε_t (feed-through, x pre-shock)
        x = G1 * x .+ B * e_t                  # x_{t+1} = A·x_t + B·ε_t
    end
    return out
end

"""
    historical_decomposition(sol::HADSGESolution, data, observables; kwargs...)
        → HistoricalDecomposition

Decompose aggregate HA series through the Ho-Kalman / Reiter observation map
`(C_obs, D_obs)`, so the reported variables are `K` (Aiyagari / KS) or `r`
(Huggett), not the reduced state `x_1..x_n`.

`data` is `T_obs × n_obs` (columns in `observables` order) or `T_obs × n_out`
(all aggregate outputs) **in levels**. The state is augmented so contemporaneous
feed-through `D_obs` enters the Kalman observation equation.
"""
function historical_decomposition(sol::HADSGESolution{T}, data::AbstractMatrix,
                                   observables::Vector{Symbol};
                                   measurement_error=nothing,
                                   dates::Union{Nothing,AbstractVector}=nothing) where {T<:AbstractFloat}
    isempty(observables) && throw(ArgumentError("observables must be non-empty"))
    hd_dts = _coerce_model_dates(dates; len=size(data, 1))
    agg = _ha_obs_names(sol)
    rows = Vector{Int}(undef, length(observables))
    for (i, obs) in enumerate(observables)
        row = findfirst(==(string(obs)), agg)
        if row === nothing
            agg_keys = sort!(collect(keys(sol.steady_state.aggregates)))
            price_keys = sort!(collect(keys(sol.steady_state.prices)))
            throw(ArgumentError(
                "observable :$obs has no match in the reduced HA outputs $agg " *
                "(aggregates $agg_keys or prices $price_keys)"))
        end
        rows[i] = row
    end

    T_obs, n_col = size(data)
    n_obs = length(observables)
    n_out = length(agg)
    if n_col == n_obs
        data_obs = data
    elseif n_col == n_out
        data_obs = data[:, rows]
    else
        throw(ArgumentError(
            "data must be T×$n_obs (observables) or T×$n_out (all aggregates), got $(size(data))"))
    end

    C = sol.C_obs
    D = sol.D_obs
    A = sol.linear_solution.G1
    B = sol.linear_solution.impact
    n_x = size(A, 1)
    n_e = size(B, 2)
    C_sel = C[rows, :]
    D_sel = D[rows, :]

    # ξ_t = [x_t; ε_t], ξ_{t+1} = [A B; 0 0] ξ_t + [0; I] ε_{t+1}
    # y_t = [C D] ξ_t  ⇒  Θ_0 = D, Θ_s = C A^{s-1} B  (same as irf(::HADSGESolution))
    G_aug = [A B; zeros(T, n_e, n_x) zeros(T, n_e, n_e)]
    impact_aug = [zeros(T, n_x, n_e); Matrix{T}(I, n_e, n_e)]
    Z = [C_sel D_sel]
    d = zeros(T, n_obs)

    if measurement_error === nothing
        n_obs > n_e && throw(StochasticSingularityError(
            "$n_obs observables exceed $n_e aggregate structural shock(s) in the " *
            "reduced HA system; add measurement_error or drop observables."))
        H = zeros(T, n_obs, n_obs)
    else
        me = Vector{T}(measurement_error)
        length(me) == n_obs || throw(ArgumentError(
            "measurement_error length ($(length(me))) must match observables ($n_obs)"))
        H = diagm(me .^ 2)
    end

    Q = Matrix{T}(I, n_e, n_e)
    kss = DSGEStateSpace{T}(G_aug, impact_aug, Z, d, H, Q)

    ss_level = Vector{T}(undef, n_obs)
    for (i, obs) in enumerate(observables)
        s = obs
        if haskey(sol.steady_state.aggregates, s)
            ss_level[i] = sol.steady_state.aggregates[s]
        elseif haskey(sol.steady_state.prices, s)
            ss_level[i] = sol.steady_state.prices[s]
        else
            agg_keys = sort!(collect(keys(sol.steady_state.aggregates)))
            price_keys = sort!(collect(keys(sol.steady_state.prices)))
            throw(ArgumentError(
                "historical_decomposition: observable :$s has no steady-state " *
                "level in aggregates $(agg_keys) or prices $(price_keys). " *
                "Data are in levels; pass an observable that the HA SS reports."))
        end
    end
    data_dev = zeros(T, n_obs, T_obs)
    for i in 1:n_obs, t in 1:T_obs
        data_dev[i, t] = T(data_obs[t, i]) - ss_level[i]
    end

    smoother_result = _dsge_smoother_core(kss, data_dev)
    shocks_mat = Matrix{T}(smoother_result.smoothed_shocks')  # T_obs × n_e

    Theta = Vector{Matrix{T}}(undef, T_obs)
    Theta[1] = copy(D_sel)
    if T_obs >= 2
        Gpow = Matrix{T}(I, n_x, n_x)
        for s in 2:T_obs
            Theta[s] = C_sel * (Gpow * B)
            Gpow = Gpow * A
        end
    end

    contributions = zeros(T, T_obs, n_obs, n_e)
    @inbounds for t in 1:T_obs
        for i in 1:n_obs
            for j in 1:n_e
                val = zero(T)
                for s in 0:(t - 1)
                    val += Theta[s + 1][i, j] * shocks_mat[t - s, j]
                end
                contributions[t, i, j] = val
            end
        end
    end

    actual = Matrix{T}(data_dev')
    initial_conditions = _compute_initial_conditions(actual, contributions)
    shock_names = [string(s) for s in sol.linear_solution.spec.exog]
    length(shock_names) == n_e || (shock_names = ["shock_$j" for j in 1:n_e])
    var_names = [string(s) for s in observables]

    return HistoricalDecomposition{T}(
        contributions, initial_conditions, actual, shocks_mat, T_obs,
        var_names, shock_names, :ha_dsge; dates=hd_dts
    )
end

function historical_decomposition(sol::HADSGESolution{T}, d::TimeSeriesData,
                                   observables::Vector{Symbol}=Symbol[];
                                   dates::Union{Nothing,AbstractVector}=_ts_dates(d),
                                   kwargs...) where {T<:AbstractFloat}
    agg = _ha_obs_names(sol)
    obs_eff = if isempty(observables)
        Symbol[Symbol(v) for v in d.varnames if string(v) in agg]
    else
        observables
    end
    isempty(obs_eff) && throw(ArgumentError(
        "historical_decomposition: no observables specified and none of TimeSeriesData columns $(d.varnames) match HA outputs $agg"))
    col_names = string.(d.varnames)
    mat = if all(o -> string(o) in col_names, obs_eff)
        cols = Int[findfirst(==(string(o)), col_names) for o in obs_eff]
        d.data[:, cols]
    else
        to_matrix(d)
    end
    return historical_decomposition(sol, mat, obs_eff; dates=dates, kwargs...)
end

# =============================================================================
# distribution_irf — wealth distribution dynamics after an aggregate shock
# =============================================================================

function _resolve_ha_shock_idx(shock::Union{Int,Symbol,String}, sol::HADSGESolution,
                                n_shocks::Int, fname::AbstractString)
    if shock isa Int
        1 <= shock <= n_shocks || throw(ArgumentError(
            "$fname: shock=$shock out of bounds 1:$n_shocks — pass an integer index in 1:$n_shocks."))
        return shock
    end
    exog = sol.linear_solution.spec.exog
    sym = Symbol(shock)
    idx = findfirst(==(sym), exog)
    idx === nothing && throw(ArgumentError(
        "$fname: unknown shock :$sym; available shocks: $exog"))
    return idx
end

"""
    distribution_irf(sol::HADSGESolution{T}, horizon::Int;
                     shock=1, shock_size=1.0) -> Array{T,3}

Compute how the wealth distribution evolves after a one-standard-deviation
aggregate shock.

Returns an `N_a × N_e × horizon` array of distribution deviations from
steady state.

# Algorithm
Extracts the distribution dynamics from the SVD reduction basis:
`d_deviation_t = U_k * d_tilde_t`, where `d_tilde` evolves according to
the reduced system in `G1`.

# Arguments
- `sol::HADSGESolution{T}` — linearized HA-DSGE solution
- `horizon::Int` — number of periods to track

# Keyword Arguments
- `shock::Union{Int,Symbol,String}` — which aggregate shock to hit (default 1)
- `shock_size::Real` — shock magnitude in standard deviations (default 1.0)
"""
function distribution_irf(sol::HADSGESolution{T}, horizon::Int;
                           shock::Union{Int,Symbol,String}=1,
                           shock_size::Real=1.0) where {T<:AbstractFloat}
    # SSJ/Ho-Kalman has no distribution reduction basis — its reduced coordinates are
    # abstract minimal-realization states (reduction_basis is genuinely identity in
    # those coords), so there is no map back to the (asset × income) histogram.
    sol.method === :ssj && throw(ArgumentError(
        "distribution_irf: unavailable for method=:ssj (Ho-Kalman realization has no distribution basis) — solve with method=:reiter instead."))
    lsol = sol.linear_solution
    G1 = lsol.G1
    impact = lsol.impact
    n_state = size(G1, 1)
    n_shocks = size(impact, 2)

    s_idx = _resolve_ha_shock_idx(shock, sol, n_shocks, "distribution_irf")

    # Simulate the reduced state path after a one-time shock at t=1
    state = zeros(T, n_state)
    state .= impact[:, s_idx] .* T(shock_size)

    grid = sol.steady_state.grid
    n_a = grid.n_points[1]
    n_e = grid.n_income

    # The reduction_basis is U_k: maps from reduced distribution coordinates
    # back to full distribution space. The first n_reduced columns of the
    # state vector correspond to distribution deviations (in reduced form).
    U_k = sol.reduction_basis
    n_red = sol.n_reduced

    # Output array
    dist_irf = zeros(T, n_a, n_e, horizon)

    for h in 1:horizon
        # Extract the reduced distribution portion of the state vector
        # The reduced distribution coordinates occupy the first n_red elements
        n_dist_coords = min(n_red, n_state)
        d_tilde = state[1:n_dist_coords]

        # Project back to full distribution space
        n_full = size(U_k, 1)
        if n_full == n_a * n_e && size(U_k, 2) >= n_dist_coords
            d_deviation = U_k[:, 1:n_dist_coords] * d_tilde
            # Reshape into (n_a, n_e)
            dist_irf[:, :, h] = reshape(d_deviation[1:min(length(d_deviation), n_a * n_e)],
                                         n_a, n_e)
        end

        # Advance state one period (no further shocks)
        state = G1 * state
    end

    return dist_irf
end

# =============================================================================
# inequality_irf — Gini and percentile responses over time
# =============================================================================

"""
    inequality_irf(sol::HADSGESolution{T}, horizon::Int;
                   shock=1, shock_size=1.0) -> Dict{Symbol,Vector{T}}

Compute Gini coefficient and wealth percentile responses over time after
an aggregate shock.

Returns a Dict with keys:
- `:gini` — Gini coefficient at each horizon
- `:p10`, `:p25`, `:p50`, `:p75`, `:p90` — wealth percentiles at each horizon

# Arguments
- `sol::HADSGESolution{T}` — linearized HA-DSGE solution
- `horizon::Int` — number of periods

# Keyword Arguments
- `shock::Union{Int,Symbol,String}` — which aggregate shock (default 1)
- `shock_size::Real` — shock magnitude (default 1.0)
"""
function inequality_irf(sol::HADSGESolution{T}, horizon::Int;
                         shock::Union{Int,Symbol,String}=1,
                         shock_size::Real=1.0) where {T<:AbstractFloat}
    ss = sol.steady_state
    grid = ss.grid

    # Get distribution IRF deviations
    d_irf = distribution_irf(sol, horizon; shock=shock,
                              shock_size=shock_size)

    # Steady-state distribution (flattened)
    d_ss = vec(ss.distribution)
    d_ss_norm = d_ss ./ sum(d_ss)

    n_a = grid.n_points[1]
    n_e = grid.n_income

    gini_path = zeros(T, horizon)
    p10_path = zeros(T, horizon)
    p25_path = zeros(T, horizon)
    p50_path = zeros(T, horizon)
    p75_path = zeros(T, horizon)
    p90_path = zeros(T, horizon)

    for h in 1:horizon
        # Perturbed distribution = steady state + deviation
        d_dev = vec(d_irf[:, :, h])
        d_h = d_ss_norm .+ d_dev

        # Ensure non-negativity and normalization
        d_h .= max.(d_h, zero(T))
        s = sum(d_h)
        if s > zero(T)
            d_h ./= s
        else
            d_h .= d_ss_norm  # fallback to SS if degenerate
        end

        gini_path[h] = _gini_coefficient(d_h, grid)
        p10_path[h] = _wealth_percentile(d_h, grid, T(0.10))
        p25_path[h] = _wealth_percentile(d_h, grid, T(0.25))
        p50_path[h] = _wealth_percentile(d_h, grid, T(0.50))
        p75_path[h] = _wealth_percentile(d_h, grid, T(0.75))
        p90_path[h] = _wealth_percentile(d_h, grid, T(0.90))
    end

    return Dict{Symbol,Vector{T}}(
        :gini => gini_path,
        :p10 => p10_path,
        :p25 => p25_path,
        :p50 => p50_path,
        :p75 => p75_path,
        :p90 => p90_path
    )
end

"""
    inequality_irf(ss::HASteadyState{T}; n_periods=50) -> Dict{Symbol,Vector{T}}

Compute inequality measures at steady state over `n_periods` periods.

Since the steady state is stationary, the Gini and percentile values are
constant over time. This method is useful as a baseline or when no aggregate
dynamics have been solved.

# Arguments
- `ss::HASteadyState{T}` — stationary equilibrium

# Keyword Arguments
- `n_periods::Int` — number of periods to report (default 50)
"""
function inequality_irf(ss::HASteadyState{T}; n_periods::Int=50) where {T<:AbstractFloat}
    grid = ss.grid
    d_vec = vec(ss.distribution)
    d_vec_norm = d_vec ./ sum(d_vec)

    gini_val = _gini_coefficient(d_vec_norm, grid)
    p10_val = _wealth_percentile(d_vec_norm, grid, T(0.10))
    p25_val = _wealth_percentile(d_vec_norm, grid, T(0.25))
    p50_val = _wealth_percentile(d_vec_norm, grid, T(0.50))
    p75_val = _wealth_percentile(d_vec_norm, grid, T(0.75))
    p90_val = _wealth_percentile(d_vec_norm, grid, T(0.90))

    return Dict{Symbol,Vector{T}}(
        :gini => fill(gini_val, n_periods),
        :p10 => fill(p10_val, n_periods),
        :p25 => fill(p25_val, n_periods),
        :p50 => fill(p50_val, n_periods),
        :p75 => fill(p75_val, n_periods),
        :p90 => fill(p90_val, n_periods)
    )
end

# =============================================================================
# simulate_panel — individual-level panel simulation
# =============================================================================

"""
    simulate_panel(ss::HASteadyState{T}; N_agents=1000, n_periods=100,
                   rng=Random.default_rng()) -> Matrix{T}

Simulate individual-level panel data from the steady-state policy functions.

Returns an `N_agents × n_periods` matrix of asset holdings.

# Algorithm
1. Draw initial assets from the steady-state marginal asset distribution.
2. Draw income state paths from the Markov chain.
3. Apply the savings policy function at each period via interpolation.

# Arguments
- `ss::HASteadyState{T}` — stationary equilibrium

# Keyword Arguments
- `N_agents::Int=1000` — number of agents to simulate
- `n_periods::Int=100` — number of time periods
- `rng=Random.default_rng()` — random number generator
- `seed::Union{Integer,Nothing}=nothing` — optional integer seed overriding `rng`
- `block`: optional `Symbol` naming the target `@agent` block in a multi-agent `Economy` (`nothing` selects the unique agent block).
"""
function simulate_panel(ss::HASteadyState{T};
                         N_agents::Int=1000,
                         n_periods::Int=100,
                         rng=Random.default_rng(),
                         seed::Union{Integer,Nothing}=nothing) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    grid = ss.grid
    grid.n_dims == 1 || throw(ArgumentError(
        "simulate_panel: requires a 1-asset steady state (got grid.n_dims=$(grid.n_dims)) — pass a 1-asset HASteadyState."))

    a_grid = grid.grids[1]
    n_a = grid.n_points[1]
    n_e = grid.n_income
    a_min = a_grid[1]

    a_pol = ss.policies[:savings]  # n_a × n_e
    Pi = ss.income.transition      # n_e × n_e, row-stochastic

    # --- Step 1: Draw initial assets from marginal asset distribution ---
    d_vec = vec(ss.distribution)
    d_vec_pos = max.(d_vec, zero(T))
    total = sum(d_vec_pos)
    if total > zero(T)
        d_vec_pos ./= total
    else
        d_vec_pos .= one(T) / length(d_vec_pos)
    end

    # Build marginal asset distribution (sum over income states)
    d_mat = reshape(d_vec_pos, n_a, n_e)
    d_asset = vec(sum(d_mat; dims=2))
    d_asset ./= sum(d_asset)

    # Build cumulative distribution for sampling
    cdf_asset = cumsum(d_asset)
    cdf_asset[end] = one(T)  # ensure exact

    # Draw initial asset indices
    panel = zeros(T, N_agents, n_periods)
    income_states = zeros(Int, N_agents)

    for i in 1:N_agents
        u = rand(rng, T)
        idx = searchsortedfirst(cdf_asset, u)
        idx = clamp(idx, 1, n_a)
        panel[i, 1] = a_grid[idx]

        # Draw initial income state from stationary distribution
        cdf_inc = cumsum(ss.income.stationary_dist)
        cdf_inc[end] = one(T)
        u_inc = rand(rng, T)
        income_states[i] = clamp(searchsortedfirst(cdf_inc, u_inc), 1, n_e)
    end

    # --- Step 2–3: Simulate forward ---
    # Pre-compute cumulative transition rows for efficient sampling
    cdf_rows = zeros(T, n_e, n_e)
    for j in 1:n_e
        cdf_rows[j, :] = cumsum(Pi[j, :])
        cdf_rows[j, end] = one(T)
    end

    for t in 2:n_periods
        for i in 1:N_agents
            a_curr = panel[i, t-1]
            e_idx = income_states[i]

            # Apply savings policy via interpolation
            a_next = _linear_interp(a_grid, view(a_pol, :, e_idx), a_curr)
            a_next = max(a_next, a_min)
            panel[i, t] = a_next

            # Transition income state
            u = rand(rng, T)
            new_e = searchsortedfirst(view(cdf_rows, e_idx, :), u)
            income_states[i] = clamp(new_e, 1, n_e)
        end
    end

    return panel
end
