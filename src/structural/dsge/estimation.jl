# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
GMM estimation of DSGE model parameters.

Supports two methods:
- IRF matching (Christiano, Eichenbaum & Evans 2005)
- Euler equation GMM (Hansen & Singleton 1982)
"""

"""
    estimate_dsge(spec, data, param_names; method=:irf_matching, ...) -> DSGEEstimation

Estimate DSGE deep parameters via GMM.

# Arguments
- `spec::_CompiledSpec{T}` -- model specification (initial param values as starting point)
- `data::AbstractMatrix` -- T_obs x n_vars data matrix
- `param_names::Vector{Symbol}` -- which parameters to estimate

# Keyword Arguments
- `method::Symbol=:irf_matching`: estimation method (`:irf_matching`, `:euler_gmm`, `:smm`, or `:analytical_gmm`).
- `target_irfs::Union{Nothing,ImpulseResponse}=nothing`: pre-computed target IRFs (optional, for IRF matching).
- `var_lags::Int=4`: lag order for VAR when computing target IRFs.
- `irf_horizon::Int=20`: horizon for IRF matching.
- `weighting::Union{Nothing,Symbol}=nothing`: GMM weighting scheme (defaults to `:two_step` when `nothing`).
- `n_boot::Int=200`: number of bootstrap replications for target IRF covariance estimation.
- `n_lags_instruments::Int=4`: instrument lags for Euler equation GMM.
- `sim_ratio::Int=5`: simulation-to-sample length ratio for SMM.
- `burn::Int=100`: burn-in periods discarded in SMM simulation.
- `moments_fn::Function`: moment vector function for SMM (defaults to `d -> autocovariance_moments(d; lags=1)`).
- `contributions_fn::Function`: per-period moment contribution function for HAC weighting.
- `bounds::Union{Nothing,ParameterTransform,AbstractDict}=nothing`: optional parameter bounds.
- `lags::Int=1`: autocovariance lag order for analytical GMM.
- `rng=Random.default_rng()`: random number generator for reproducible estimation.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
- `solve_method::Symbol=:gensys`: DSGE solver (`:gensys` or `:perturbation`).
- `solve_order::Int=1`: perturbation order (1, 2, or 3).
- `auto_lags::AbstractVector{<:Integer}=[1]`: autocovariance lags for higher-order analytical GMM.
- `observable_indices::Union{Nothing,AbstractVector{<:Integer}}=nothing`: subset of model variables matched to `data`.

# References
- Christiano, L., Eichenbaum, M., & Evans, C. (2005). "Nominal Rigidities and the
  Dynamic Effects of a Shock to Monetary Policy." *Journal of Political Economy*, 113(1), 1-45.
- Hansen, L. P. & Singleton, K. J. (1982). "Generalized Instrumental Variables Estimation
  of Nonlinear Rational Expectations Models." *Econometrica*, 50(5), 1269-1286.
"""
function estimate_dsge(spec::_CompiledSpec{T}, data::AbstractMatrix,
                        param_names::Vector{Symbol};
                        method::Symbol=:irf_matching,
                        target_irfs::Union{Nothing,ImpulseResponse}=nothing,
                        var_lags::Int=4, irf_horizon::Int=20,
                        weighting::Union{Nothing,Symbol}=nothing,
                        n_boot::Int=200,
                        n_lags_instruments::Int=4,
                        sim_ratio::Int=5, burn::Int=100,
                        # Default moments stay in LEVELS (#562): correlations/autocorrelations
                        # are invariant to a common shock-scale change, so standardize=true as
                        # the default would make every σ-type parameter exactly unidentified
                        # (m(σ)=m(cσ) for all c) and zero out the k diagonal moments while they
                        # still count toward J-test df. Scale imbalance across level variables
                        # is what the two-step weighting matrix (built from contributions_fn)
                        # corrects — without discarding scale information. Opt in to
                        # standardize=true only when no scale parameter is being estimated.
                        moments_fn::Function=d -> autocovariance_moments(d; lags=1),
                        contributions_fn::Function=(
                            d -> autocovariance_moment_contributions(d; lags=1)
                        ),
                        bounds::Union{Nothing,ParameterTransform,AbstractDict}=nothing,
                        lags::Int=1,
                        rng=Random.default_rng(),
                        seed::Union{Integer,Nothing}=nothing,
                        # Perturbation-order GMM kwargs
                        solve_method::Symbol=:gensys,
                        solve_order::Int=1,
                        auto_lags::AbstractVector{<:Integer}=[1],
                        observable_indices::Union{
                            Nothing,
                            AbstractVector{<:Integer},
                        }=nothing,
) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    _require_estimable_spec(:estimate_dsge, spec)
    data_T = Matrix{T}(data)

    resolved_bounds = if bounds isa AbstractDict
        lowers = T[]
        uppers = T[]
        for p in param_names
            if haskey(bounds, p)
                lb, ub = bounds[p]
                push!(lowers, T(lb))
                push!(uppers, T(ub))
            else
                push!(lowers, T(-Inf))
                push!(uppers, T(Inf))
            end
        end
        ParameterTransform(lowers, uppers)
    else
        bounds
    end

    # `weighting=nothing` means "method default": :two_step for the sample-moment
    # methods, :identity for :analytical_gmm. The sentinel lets the
    # :analytical_gmm warning below fire only on an EXPLICIT non-identity
    # request, not on every default call (#561).
    w = something(weighting, :two_step)

    if method == :irf_matching
        return _estimate_irf_matching(spec, data_T, param_names;
                                       target_irfs=target_irfs,
                                       var_lags=var_lags,
                                       irf_horizon=irf_horizon,
                                       weighting=w,
                                       n_boot=n_boot)
    elseif method == :euler_gmm
        return _estimate_euler_gmm(spec, data_T, param_names;
                                    n_lags=n_lags_instruments,
                                    weighting=w)
    elseif method == :smm
        return _estimate_dsge_smm(spec, data_T, param_names;
                                    sim_ratio=sim_ratio, burn=burn,
                                    weighting=w, moments_fn=moments_fn,
                                    contributions_fn=contributions_fn,
                                    bounds=resolved_bounds, rng=rng)
    elseif method == :analytical_gmm
        # Analytical GMM matches deterministic model moments to a single data-moment
        # vector, so HAC / two-step weighting on the 1×q residual is degenerate.
        # Identity is the only supported choice; warn only on an explicit override.
        if weighting !== nothing && weighting !== :identity
            @warn "estimate_dsge(:analytical_gmm) uses identity weighting " *
                  "(single-observation moment residual; HAC/two-step are degenerate). " *
                  "Ignoring weighting=:$weighting."
        end
        return _estimate_dsge_analytical_gmm(spec, data_T, param_names;
                                              lags=lags,
                                              weighting=:identity,
                                              bounds=resolved_bounds,
                                              solve_method=solve_method,
                                              solve_order=solve_order,
                                              auto_lags=auto_lags,
                                              observable_indices=observable_indices)
    else
        throw(ArgumentError("method must be :irf_matching, :euler_gmm, :smm, or :analytical_gmm"))
    end
end

# Convenience method for Float64 data
function estimate_dsge(spec::_CompiledSpec{T}, data::AbstractMatrix{T},
                        param_names::Vector{Symbol};
                        kwargs...) where {T<:AbstractFloat}
    invoke(estimate_dsge, Tuple{_CompiledSpec{T}, AbstractMatrix, Vector{Symbol}},
           spec, data, param_names; kwargs...)
end

# =============================================================================
# IRF Matching (Christiano, Eichenbaum & Evans 2005)
# =============================================================================

"""
    _estimate_irf_matching(spec, data, param_names; ...) -> DSGEEstimation

Internal: IRF matching minimum-distance (GMM) estimation, Christiano, Eichenbaum &
Evans (2005). Matches model-implied IRFs `Ψ_model(θ)` to empirical VAR-Cholesky IRFs
`Ψ_VAR` by minimizing `g(θ)'W g(θ)` where `g(θ) = Ψ_model(θ) − Ψ_VAR`.

Inference uses the CEE sandwich with `Ω = Var(Ψ_VAR)`, the bootstrap covariance of
the empirical VAR IRF targets:

    Var(θ̂) = (G'WG)⁻¹ G'W Ω W G (G'WG)⁻¹,   G = ∂Ψ_model/∂θ'

Under efficient weighting `W = Ω⁻¹` this collapses to `(G'Ω⁻¹G)⁻¹` and the
overidentification statistic `J = g'Ω⁻¹g ~ χ²(dim g − dim θ)`. Under diagonal
(CEE `W = diag(Ω)⁻¹`) or identity weighting no χ² J is reported.

`weighting`: `:two_step`/`:efficient`/`:optimal` → `W = Ω⁻¹` (χ² J reported);
`:diagonal`/`:cee` → `W = diag(Ω)⁻¹`; `:identity` → `W = I`. If no valid bootstrap
draws are available, falls back to identity weighting with a warning (SEs not CEE-valid).
When `Ω` is near-singular (common at long horizons) the efficient path degrades
to the diagonal `W = diag(Ω)⁻¹` with a warning (#594): the sandwich above remains
valid for any `W`, but the χ² J-statistic is then suppressed because it requires
the full efficient weighting.

Shock units: both the model IRF (whose impact matrix embeds the structural-shock
standard deviations via the σ parameters) and the VAR Cholesky target use 1-s.d.
shock scaling, so for well-scaled models they align.
"""
function _estimate_irf_matching(spec::_CompiledSpec{T}, data::Matrix{T},
                                 param_names::Vector{Symbol};
                                 target_irfs=nothing, var_lags=4,
                                 irf_horizon=20, weighting=:two_step,
                                 n_boot::Int=200) where {T}
    n_est = length(param_names)

    # Step 1: Compute target IRFs from VAR if not provided (with bootstrap draws so
    # the sampling covariance Ω of the empirical IRF targets can be estimated).
    if target_irfs === nothing
        var_model = estimate_var(data, var_lags)
        target_irfs = irf(var_model, irf_horizon; method=:cholesky,
                          ci_method=:bootstrap, n_boot=n_boot)
    end
    target_vec = vec(target_irfs.values)
    n_moments = length(target_vec)

    # Extract initial parameter values as starting point
    theta0 = T[spec.param_values[p] for p in param_names]

    # Eager dimension check (#554): model IRF is H×n×n_shocks while the VAR-Cholesky
    # target is H×n×n. A silent penalty made the objective flat and returned θ₀ as the
    # "estimate". Fail fast before optimizing.
    begin
        try
            ss0 = compute_steady_state(spec)
            sol0 = solve(ss0; method=:gensys, silent=true)
            if is_determined(sol0)
                m0 = vec(irf(sol0, irf_horizon).values)
                length(m0) == n_moments || throw(DimensionMismatch(
                    "IRF matching: model IRF has $(length(m0)) elements " *
                    "(H×n_endog×n_shocks) but target has $n_moments " *
                    "(H×n_vars×n_vars from VAR-Cholesky). Align shock/variable " *
                    "dimensions (e.g. pass a target_irfs ImpulseResponse whose " *
                    "size matches irf(solve(spec), H).values), or subset both " *
                    "to a common set of shocks/variables."))
            end
        catch e
            (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError) || rethrow(e)
            # Unsolvable at θ₀ — leave the in-loop penalty path to handle it.
        end
    end

    # Compute model IRF distance for a given parameter vector
    function irf_distance(theta)
        new_pv = copy(spec.param_values)
        for (i, pn) in enumerate(param_names)
            new_pv[pn] = theta[i]
        end
        new_spec = _respec(spec, new_pv)
        try
            new_spec = compute_steady_state(new_spec)
            sol = solve(new_spec; method=:gensys, silent=true)
            if !is_determined(sol)
                return fill(T(1e6), n_moments)
            end
            model_irfs = irf(sol, irf_horizon)
            model_vec = vec(model_irfs.values)
            if length(model_vec) != n_moments
                # Should have been caught by the eager check; keep as hard error
                # so a mid-path dimension change cannot silently flatten the objective.
                throw(DimensionMismatch(
                    "IRF matching: model IRF length $(length(model_vec)) ≠ " *
                    "target length $n_moments at θ = $theta"))
            end
            model_vec .- target_vec
        catch e
            (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError) || rethrow(e)
            fill(T(1e6), n_moments)
        end
    end

    # IRF matching is a minimum-distance estimator: min_θ g(θ)' W g(θ).
    # Estimate Ω = Var(Ψ_VAR), the bootstrap covariance of the empirical IRF targets.
    draws = target_irfs._draws
    if draws === nothing
        vm = estimate_var(data, var_lags)
        draws = irf(vm, irf_horizon; method=:cholesky,
                    ci_method=:bootstrap, n_boot=n_boot)._draws
    end

    identity_fallback = false
    Omega = if draws !== nothing && size(draws, 1) >= 2 &&
               prod(size(draws)[2:end]) == n_moments
        R = size(draws, 1)
        D = Matrix{T}(undef, n_moments, R)
        for r in 1:R
            D[:, r] = vec(@view draws[r, :, :, :])
        end
        cov(D; dims=2)                       # columns = R bootstrap observations
    else
        identity_fallback = true
        @warn "IRF-matching: no valid bootstrap draws for target IRFs — falling back " *
              "to identity weighting; SEs are not CEE-valid."
        Matrix{T}(I, n_moments, n_moments)
    end

    # Near-singular Ω is common at long horizons (#594). Under efficient weighting
    # robust_inv falls back to pinv with a generic near-singular warning; instead
    # degrade cleanly to diagonal (CEE) weighting so the metric stays well-defined.
    Omega_near_singular = false
    if !identity_fallback
        sv = svdvals(Omega)
        Omega_near_singular = sv[end] < sqrt(eps(T)) * sv[1]
    end

    # Resolve the weighting matrix W and whether a χ² J is meaningful.
    W, report_J = if identity_fallback
        (Matrix{T}(I, n_moments, n_moments), false)
    elseif weighting in (:efficient, :optimal, :two_step)
        if Omega_near_singular
            @warn "IRF-matching: target IRF covariance Ω is near-singular (common at " *
                  "long horizons); falling back from weighting=:$weighting to " *
                  "diagonal (CEE) weighting so the metric stays well-defined. " *
                  "Pass weighting=:diagonal explicitly to silence this message, " *
                  "or reduce irf_horizon / n_boot."
            d = diag(Omega)
            d = map(x -> x > eps(T) ? x : one(T), d)
            (Matrix{T}(Diagonal(one(T) ./ d)), false)
        else
            (robust_inv(Omega), true)
        end
    elseif weighting in (:diagonal, :cee)
        d = diag(Omega)
        d = map(x -> x > eps(T) ? x : one(T), d)
        (Matrix{T}(Diagonal(one(T) ./ d)), false)
    elseif weighting === :identity
        (Matrix{T}(I, n_moments, n_moments), false)
    else
        throw(ArgumentError("IRF-matching weighting must be :efficient/:optimal/:two_step, " *
                            ":diagonal/:cee, or :identity; got :$weighting"))
    end

    result = minimize_gmm(
        (theta, _data) -> reshape(irf_distance(theta), 1, :),
        theta0, data, W; max_iter=100, tol=T(1e-8)
    )
    theta_hat = result.theta
    converged = result.converged

    # CEE minimum-distance sandwich covariance:
    #   Var(θ̂) = (G'WG)⁻¹ G'W Ω W G (G'WG)⁻¹,  G = ∂g/∂θ = ∂Ψ_model/∂θ'
    # (No 1/T_obs — Ω already carries the sampling scale of the targets.)
    g_hat = irf_distance(theta_hat)
    dg = numerical_gradient(irf_distance, theta_hat)  # n_moments x n_est (this is G)

    bread = dg' * W * dg
    bread_inv = robust_inv(bread)
    meat = dg' * W * Omega * W * dg
    vcov_hat = bread_inv * meat * bread_inv
    vcov_hat = (vcov_hat + vcov_hat') / 2

    # Overidentification test: valid χ² only under efficient weighting W = Ω⁻¹.
    J_stat, J_pvalue = if report_J && n_moments > n_est
        Omega_inv = robust_inv(Omega)
        J = g_hat' * Omega_inv * g_hat
        df = n_moments - n_est
        (T(J), T(one(T) - cdf(Chisq(df), J)))
    else
        (T(NaN), T(NaN))
    end

    # Build solution at estimated parameters
    final_pv = copy(spec.param_values)
    for (i, pn) in enumerate(param_names)
        final_pv[pn] = theta_hat[i]
    end
    final_spec = _respec(spec, final_pv)
    final_spec = compute_steady_state(final_spec)
    final_sol = solve(final_spec; method=:gensys)

    DSGEEstimation{T}(
        theta_hat, vcov_hat, param_names,
        :irf_matching, J_stat, J_pvalue,
        final_sol, converged, final_spec, size(data, 1)
    )
end

# =============================================================================
# Euler Equation GMM (Hansen & Singleton 1982)
# =============================================================================

"""
    _estimate_euler_gmm(spec, data, param_names; ...) -> DSGEEstimation

Internal: Euler equation GMM estimation.

Uses the structural Euler equations as moment conditions with lagged
variables as instruments.
"""
function _estimate_euler_gmm(spec::_CompiledSpec{T}, data::Matrix{T},
                              param_names::Vector{Symbol};
                              n_lags=4, weighting=:two_step) where {T}
    T_obs, n_vars = size(data)
    theta0 = T[spec.param_values[p] for p in param_names]

    # Need n_lags lags + 1 lead
    t_start = n_lags + 2
    T_eff = T_obs - t_start

    n_eq = spec.n_endog
    n_inst = n_vars * n_lags

    # Pre-transpose data (contiguous column views per period) and precompute
    # instrument matrix Z_mat (T_eff × n_inst) once outside the GMM loop (#1063).
    data_cols_base = Matrix{T}(permutedims(data))
    Z_mat_base = Matrix{T}(undef, T_eff, n_inst)
    @inbounds for (idx, t) in enumerate(t_start:(T_obs - 1))
        col = 1
        for lag in 1:n_lags
            for v in 1:n_vars
                Z_mat_base[idx, col] = data[t - lag, v]
                col += 1
            end
        end
    end

    use_kernel = _can_use_compiled_kernel(spec)
    ce = use_kernel ? spec.compiled::CompiledEconomy : nothing
    nfree = use_kernel ? length(ce.partition.free_params) : 0
    base_θ_free = if use_kernel
        v = Vector{T}(undef, nfree)
        @inbounds for i in 1:nfree
            p = ce.partition.free_params[i]
            v[i] = haskey(spec.param_values, p) ? spec.param_values[p] : T(ce.param_values[i])
        end
        v
    else
        T[]
    end
    free_map = if use_kernel
        Int[something(findfirst(==(pn), ce.partition.free_params), 0) for pn in param_names]
    else
        Int[]
    end
    full_map = if use_kernel
        Int[get(ce.param_index, pn, 0) for pn in param_names]
    else
        Int[]
    end
    has_nonfree = use_kernel && any(iszero, free_map)

    function moment_fn(theta, _data)
        S = promote_type(T, eltype(theta))
        data_cols, Z_mat = if _data === data
            (data_cols_base, Z_mat_base)
        else
            dc = Matrix{T}(permutedims(_data))
            zm = Matrix{T}(undef, T_eff, n_inst)
            @inbounds for (idx, t) in enumerate(t_start:(T_obs - 1))
                col = 1
                for lag in 1:n_lags
                    for v in 1:n_vars
                        zm[idx, col] = _data[t - lag, v]
                        col += 1
                    end
                end
            end
            (dc, zm)
        end

        moments = Matrix{S}(undef, T_eff, n_eq * n_inst)
        eps_zero = zeros(S, spec.n_exog)
        resids = Vector{S}(undef, n_eq)

        if use_kernel
            θ_free = Vector{S}(undef, nfree)
            @inbounds for i in 1:nfree
                θ_free[i] = S(base_θ_free[i])
            end
            @inbounds for i in eachindex(param_names)
                fi = free_map[i]
                fi > 0 && (θ_free[fi] = S(theta[i]))
            end
            θ_full = _build_full_params(ce, θ_free)
            if has_nonfree
                θ_full = S.(θ_full)
                @inbounds for i in eachindex(param_names)
                    if free_map[i] == 0
                        ai = full_map[i]
                        ai > 0 && (θ_full[ai] = S(theta[i]))
                    end
                end
            end
            kernel = ce.kernel
            if kernel isa TapeKernel
                regs = Vector{S}(undef, kernel.n_regs)
                @inbounds for (idx, t) in enumerate(t_start:(T_obs - 1))
                    y_t = @view data_cols[:, t]
                    y_lag = @view data_cols[:, t - 1]
                    y_lead = @view data_cols[:, t + 1]
                    residual!(resids, kernel, y_t, y_lag, y_lead, eps_zero, θ_full; regs=regs)
                    for i in 1:n_eq
                        ri = resids[i]
                        off = (i - 1) * n_inst
                        for j in 1:n_inst
                            moments[idx, off + j] = ri * Z_mat[idx, j]
                        end
                    end
                end
            else
                @inbounds for (idx, t) in enumerate(t_start:(T_obs - 1))
                    y_t = @view data_cols[:, t]
                    y_lag = @view data_cols[:, t - 1]
                    y_lead = @view data_cols[:, t + 1]
                    residual!(resids, kernel, y_t, y_lag, y_lead, eps_zero, θ_full)
                    for i in 1:n_eq
                        ri = resids[i]
                        off = (i - 1) * n_inst
                        for j in 1:n_inst
                            moments[idx, off + j] = ri * Z_mat[idx, j]
                        end
                    end
                end
            end
        else
            new_pv = Dict{Symbol,S}(k => S(v) for (k, v) in spec.param_values)
            for (i, pn) in enumerate(param_names)
                new_pv[pn] = S(theta[i])
            end
            @inbounds for (idx, t) in enumerate(t_start:(T_obs - 1))
                y_t = @view data_cols[:, t]
                y_lag = @view data_cols[:, t - 1]
                y_lead = @view data_cols[:, t + 1]
                _eval_spec_residuals!(resids, spec, y_t, y_lag, y_lead, eps_zero, new_pv)
                for i in 1:n_eq
                    ri = resids[i]
                    off = (i - 1) * n_inst
                    for j in 1:n_inst
                        moments[idx, off + j] = ri * Z_mat[idx, j]
                    end
                end
            end
        end
        return moments
    end

    gmm_result = estimate_gmm(moment_fn, theta0, data; weighting=weighting)

    # Build solution at estimated parameters
    final_pv = copy(spec.param_values)
    for (i, pn) in enumerate(param_names)
        final_pv[pn] = gmm_result.theta[i]
    end
    final_spec = _respec(spec, final_pv)
    final_spec = compute_steady_state(final_spec)
    final_sol = solve(final_spec; method=:gensys)

    DSGEEstimation{T}(
        gmm_result.theta, gmm_result.vcov, param_names,
        :euler_gmm, gmm_result.J_stat, gmm_result.J_pvalue,
        final_sol, gmm_result.converged, final_spec, size(data, 1)
    )
end

# =============================================================================
# SMM Estimation (Ruge-Murcia 2012)
# =============================================================================

"""
    _estimate_dsge_smm(spec, data, param_names; ...) -> DSGEEstimation

Internal: SMM estimation of DSGE parameters.

Builds a simulator from the DSGE spec: for each candidate θ, updates spec
parameters, solves the model, and simulates data.
"""
function _estimate_dsge_smm(spec::_CompiledSpec{T}, data::Matrix{T},
                              param_names::Vector{Symbol};
                              sim_ratio=5, burn=100, weighting=:two_step,
                              moments_fn=d -> autocovariance_moments(d; lags=1),
                              contributions_fn=d -> autocovariance_moment_contributions(d; lags=1),
                              bounds=nothing, rng=Random.default_rng()) where {T}
    theta0 = T[spec.param_values[p] for p in param_names]

    # Build DSGE simulator: for each candidate theta, update spec, solve, simulate.
    # The burn-in is handled here (using the captured `burn` kwarg from the outer
    # scope), so we pass burn=0 to estimate_smm below.
    #
    # Deterministic finite penalty matrix for solver/determinacy failures (#1063):
    # non-constant multi-frequency columns give large finite O(1e8) variance under
    # both demeaned and raw moment functions without injecting random noise.
    function _smm_penalty_matrix(T_periods::Int, n_endog::Int)
        M = Matrix{T}(undef, T_periods, n_endog)
        @inbounds for j in 1:n_endog
            w1 = T(0.7) * T(j) + T(1.3)
            w2 = T(0.31) * T(j) + T(0.5)
            for t in 1:T_periods
                M[t, j] = T(1e4) * (sin(w1 * T(t)) + cos(w2 * T(t)))
            end
        end
        return M
    end
    penalty_cache = Ref{Matrix{T}}(Matrix{T}(undef, 0, 0))
    function _get_smm_penalty(T_periods::Int)
        mat = penalty_cache[]
        if size(mat, 1) != T_periods || size(mat, 2) != spec.n_endog
            mat = _smm_penalty_matrix(T_periods, spec.n_endog)
            penalty_cache[] = mat
        end
        return mat
    end

    dsge_burn = burn
    function dsge_simulator(theta, T_periods, _burn_in; rng=Random.default_rng())
        new_pv = copy(spec.param_values)
        for (i, pn) in enumerate(param_names)
            new_pv[pn] = theta[i]
        end
        new_spec = _respec(spec, new_pv)
        try
            new_spec = compute_steady_state(new_spec)
            sol = solve(new_spec; method=:gensys, silent=true)
            if !is_determined(sol)
                return _get_smm_penalty(T_periods)
            end
            sim_full = simulate(sol, T_periods + dsge_burn; rng=rng)
            sim_full[(dsge_burn+1):end, :]
        catch e
            (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError) || rethrow(e)
            _get_smm_penalty(T_periods)
        end
    end

    smm_result = estimate_smm(dsge_simulator, moments_fn, theta0, data;
                               sim_ratio=sim_ratio, burn=0,  # burn handled inside simulator
                               weighting=weighting, contributions_fn=contributions_fn,
                               bounds=bounds, rng=rng)

    # Build solution at estimated parameters
    final_pv = copy(spec.param_values)
    for (i, pn) in enumerate(param_names)
        final_pv[pn] = smm_result.theta[i]
    end
    final_spec = _respec(spec, final_pv)
    final_spec = compute_steady_state(final_spec)
    final_sol = solve(final_spec; method=:gensys)

    DSGEEstimation{T}(
        smm_result.theta, smm_result.vcov, param_names,
        :smm, smm_result.J_stat, smm_result.J_pvalue,
        final_sol, smm_result.converged, final_spec, size(data, 1)
    )
end

# =============================================================================
# Data moment computation for GMM format
# =============================================================================

"""
    _compute_data_moments(data::Matrix{T}; lags::Vector{Int}=[1],
                           observable_indices::Union{Nothing,Vector{Int}}=nothing) → Vector{T}

Compute data moment vector matching the GMM format from model moments:
1. Means: E[y_i]
2. Product moments: E[y_i * y_j] for i ≤ j (upper triangle)
3. Diagonal autocovariances: E[y_i,t * y_i,t-k] for each lag k

This matches the moment ordering in `analytical_moments(...; format=:gmm)`.
"""
function _compute_data_moments(
    data::Matrix{T};
    lags::AbstractVector{<:Integer}=[1],
    observable_indices::Union{Nothing,AbstractVector{<:Integer}}=nothing,
) where {T}
    Y = if observable_indices === nothing
        data
    elseif size(data, 2) == length(observable_indices)
        if collect(observable_indices) == collect(1:size(data, 2))
            data
        else
            data[:, observable_indices]
        end
    else
        data[:, observable_indices]
    end
    T_obs, ny = size(Y)

    moments = T[]

    # 1. Means
    Ey = vec(sum(Y; dims=1)) / T_obs
    append!(moments, Ey)

    # 2. Product moments (upper triangle of Y'Y/T)
    Eyy = Y' * Y / T_obs
    for i in 1:ny
        for j in i:ny
            push!(moments, Eyy[i, j])
        end
    end

    # 3. Diagonal autocovariances at each lag
    num_lags = length(lags)
    for k in 1:num_lags
        lag = lags[k]
        autoEyy = Y[1+lag:T_obs, :]' * Y[1:T_obs-lag, :] / (T_obs - lag)
        for i in 1:ny
            push!(moments, autoEyy[i, i])
        end
    end

    return moments
end

# =============================================================================
# Analytical GMM Estimation (Lyapunov equation moments)
# =============================================================================

"""
    _estimate_dsge_analytical_gmm(spec, data, param_names; ...) -> DSGEEstimation

Internal: Analytical GMM estimation using Lyapunov equation moments.

Matches model-implied analytical moments to data moments. For first-order
solutions (gensys), uses covariance + autocovariance matching. For higher-order
perturbation solutions, uses the richer GMM format with means + product moments +
autocovariances.

# Keyword Arguments
- `lags=1` — autocovariance lags (used when solve_method=:gensys)
- `weighting=:identity` — GMM weighting
- `bounds=nothing` — parameter bounds
- `solve_method=:gensys` — solver (:gensys or :perturbation)
- `solve_order=1` — perturbation order (1, 2, or 3)
- `auto_lags=[1]` — autocovariance lags for GMM format
- `observable_indices=nothing` — which data columns to match
"""
function _estimate_dsge_analytical_gmm(
    spec::_CompiledSpec{T},
    data::Matrix{T},
    param_names::Vector{Symbol};
    lags=1,
    weighting=:identity,
    bounds=nothing,
    solve_method=:gensys,
    solve_order=1,
    auto_lags=[1],
    observable_indices=nothing,
) where {T}
    theta0 = T[spec.param_values[p] for p in param_names]

    use_perturbation = (solve_method == :perturbation && solve_order >= 2)

    data_obs = if observable_indices === nothing
        data
    elseif size(data, 2) == spec.n_endog
        if collect(observable_indices) == collect(1:spec.n_endog)
            data
        else
            data[:, observable_indices]
        end
    elseif size(data, 2) == length(observable_indices)
        data
    else
        throw(ArgumentError(
            "data has $(size(data, 2)) columns; expected $(length(observable_indices)) " *
            "(matching observable_indices) or $(spec.n_endog) (matching model variables)",
        ))
    end

    # Data moments
    if use_perturbation
        m_data = _compute_data_moments(data_obs; lags=auto_lags)
    else
        m_data = autocovariance_moments(data_obs; lags=lags)
    end
    n_moments = length(m_data)

    # GMM moment function: returns 1 × n_moments matrix
    function analytical_moment_fn(theta, _data)
        new_pv = copy(spec.param_values)
        for (i, pn) in enumerate(param_names)
            new_pv[pn] = theta[i]
        end
        new_spec = _respec(spec, new_pv)
        try
            new_spec = compute_steady_state(new_spec)
            if use_perturbation
                sol = _with_silent_determinacy() do
                    solve(new_spec; method=:perturbation, order=solve_order)
                end
                if !is_determined(sol) || !is_stable(sol)
                    return fill(T(1e6), 1, n_moments)
                end
                m_model = analytical_moments(
                    sol;
                    lags=auto_lags,
                    format=:gmm,
                    observable_indices=observable_indices,
                )
            else
                sol = _with_silent_determinacy() do
                    solve(new_spec; method=solve_method)
                end
                if !is_determined(sol) || !is_stable(sol)
                    return fill(T(1e6), 1, n_moments)
                end
                m_model = analytical_moments(
                    sol;
                    lags=lags,
                    observable_indices=observable_indices,
                )
            end
            g = reshape(m_data .- m_model, 1, n_moments)
            return g
        catch e
            (_benign_solve_error(e) || e isa DomainError || e isa SpecificationError) || rethrow(e)
            return fill(T(1e6), 1, n_moments)
        end
    end

    gmm_result = estimate_gmm(
        analytical_moment_fn, theta0, data_obs;
        weighting=weighting, bounds=bounds,
    )

    # Classical-minimum-distance variance (#561). The GMM residual here is a
    # single 1×q vector, so gmm_estimate has no valid Ω — and (G'G)⁻¹ alone is
    # not an asymptotic variance (it is not even invariant to rescaling the
    # moment vector). All sampling noise enters through m̂_data: m_model(θ) is
    # deterministic. Under W = I,
    #   V(θ̂) = (G'G)⁻¹ G' Ω̂ G (G'G)⁻¹ / T,
    # with Ω̂ the HAC long-run covariance of the per-observation data-moment
    # contributions and G = ∂g/∂θ at θ̂.
    vcov_cmd = if use_perturbation
        # No per-observation contributions exist for the perturbation moment
        # format — report NaN rather than a number that is not a variance.
        fill(T(NaN), length(gmm_result.theta), length(gmm_result.theta))
    else
        contribs = autocovariance_moment_contributions(data_obs; lags=lags)
        Omega = lrcov(contribs .- mean(contribs; dims=1); bandwidth=:andrews)
        Gj = numerical_gradient(
            t -> vec(analytical_moment_fn(t, data_obs)),
            gmm_result.theta,
        )
        bread = Matrix{T}(robust_inv(Hermitian(Gj' * Gj)))
        V = bread * (Gj' * Omega * Gj) * bread ./ T(size(data_obs, 1))
        T(0.5) .* (V .+ V')
    end

    # Build solution at estimated parameters
    final_pv = copy(spec.param_values)
    for (i, pn) in enumerate(param_names)
        final_pv[pn] = gmm_result.theta[i]
    end
    final_spec = _respec(spec, final_pv)
    final_spec = compute_steady_state(final_spec)
    if use_perturbation
        final_sol = solve(final_spec; method=:perturbation, order=solve_order)
    else
        final_sol = solve(final_spec; method=solve_method)
    end

    DSGEEstimation{T}(
        gmm_result.theta, vcov_cmd, param_names,
        :analytical_gmm, gmm_result.J_stat, gmm_result.J_pvalue,
        final_sol, gmm_result.converged, final_spec, size(data_obs, 1)
    )
end
