# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, Random, LinearAlgebra, SparseArrays, Distributions, MacroEconometricModels

if !@isdefined(_assert_roundtrip)
    include(joinpath((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end), "serialization_helpers.jl"))
end
const _suppress_warnings = _MEM._suppress_warnings
_nested_roundtrip(x) = _MEM._deser_field(_MEM._ser_field(x))

function _dser04_rbc()
    return @model Dser04RBC begin
        @parameters β=0.99 α=0.36 δ=0.025 ρ=0.9 σ=0.03
        @variables k, c, z
        @shocks ε ~ Normal(0, 1)
        @equations begin
            :tfp   => z[t] = ρ * z[t - 1] + σ * ε[t]
            :res   => k[t] = exp(z[t]) * k[t - 1]^α + (1 - δ) * k[t - 1] - c[t]
            :euler => 1 / c[t] = β * 𝔼[(1 / c[t + 1]) * (α * exp(z[t + 1]) * k[t]^(α - 1) + 1 - δ)]
        end
    end
end

function _dser04_ar1()
    return @model Dser04AR1 begin
        @parameters ρ=0.9 σ=0.01
        @variables y
        @shocks ε ~ Normal(0, 1)
        @equations begin
            :ar1 => y[t] = ρ * y[t - 1] + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
end

function _dser04_bellman_rbc()
    return @model Dser04BellmanRBC begin
        @parameters β=0.99 α=0.36 δ=0.025 ρ=0.95 σ=0.007
        @variables c, k, a
        @shocks ε ~ Normal(0, 1)
        @equations begin
            :tfp => a[t] = ρ * a[t - 1] + σ * ε[t]
        end
        @optimize begin
            @objective discount=β flow=log(c[t])
            @choose c, k
            @subject_to begin
                :resource => c[t] + k[t] = exp(a[t]) * k[t - 1]^α + (1 - δ) * k[t - 1]
            end
        end
    end
end

@testset "DSER-02 Economy / EconomyIR / TapeKernel zero-eval recompile" begin
    econ = _dser04_rbc()
    @test haskey(_MEM._SERIALIZABLE_TYPES, "Economy")
    @test haskey(_MEM._SERIALIZABLE_TYPES, "EconomyIR")
    @test !haskey(_MEM._SERIALIZABLE_TYPES, "ModelSpec")

    econ2 = _roundtrip(econ)
    @test econ2 isa Economy
    ce1 = econ.compiled
    ce2 = econ2.compiled
    @test ce1 !== nothing && ce2 !== nothing
    rng = Xoshiro(760)
    θ1 = ce1.param_values
    θ2 = ce2.param_values
    @test θ2 == θ1
    for _ in 1:10
        y = 0.5 .+ abs.(randn(rng, length(ce1.endog)))
        lag = 0.5 .+ abs.(randn(rng, length(ce1.endog)))
        lead = 0.5 .+ abs.(randn(rng, length(ce1.endog)))
        e = randn(rng, length(ce1.exog))
        @test residual(ce2.kernel, y, lag, lead, e, θ2) == residual(ce1.kernel, y, lag, lead, e, θ1)
    end

    sol = solve(econ)
    sol2 = solve(econ2)
    @test sol2.G1 == sol.G1
    @test sol2.impact == sol.impact

    mktempdir() do d
        p = joinpath(d, "rbc_econ.jld2")
        save_model(econ, p)
        econ3 = load_model(p)
        @test econ3 isa Economy
        sol3 = solve(econ3)
        @test sol3.G1 == sol.G1
        @test sol3.impact == sol.impact

        p_sol = joinpath(d, "rbc_sol.jld2")
        save_model(sol, p_sol)
        sol_disk = load_model(p_sol)
        sol_re = solve(sol_disk.spec)
        @test sol_re.G1 == sol.G1
        @test sol_re.impact == sol.impact
    end
end

@testset "DSER-03 @steady_state, linear=true, @optimize & SW07 IR round-trip" begin
    econ_ss = @model Dser03AnalyticSS begin
        @parameters α=0.33 δ=0.025
        @variables y, k
        @shocks ε ~ Normal(0, 1)
        @equations begin
            :prod => y[t] = k[t - 1]^α + ε[t]
            :cap  => k[t] = y[t] + (1 - δ) * k[t - 1]
        end
        @steady_state begin
            local k_ss = (1.0 / δ)^(1.0 / (1.0 - α))
            y = k_ss^α
            k = k_ss
        end
    end
    @test !isempty(econ_ss.ir.blocks[1].steady_state_exprs)
    econ_ss2 = _roundtrip(econ_ss)
    ss1 = steady_state(econ_ss)
    ss2 = steady_state(econ_ss2)
    @test ss2.values == ss1.values
    @test ss2.original == ss1.original
    @test !isempty(econ_ss2.ir.blocks[1].steady_state_exprs)

    econ_lin = @model Dser03Linear linear=true begin
        @parameters rho=0.9 sigma_y=0.5 kappa=0.3 phi_pi=1.5
        @variables y, pi_v, i_rate
        @shocks eps_y ~ Normal(0, 1)
        @equations begin
            :is     => y[t] = 𝔼[y[t + 1]] - sigma_y * (i_rate[t] - 𝔼[pi_v[t + 1]])
            :nkpc   => pi_v[t] = 0.99 * 𝔼[pi_v[t + 1]] + kappa * y[t]
            :taylor => i_rate[t] = phi_pi * pi_v[t] + eps_y[t]
        end
    end
    @test _MEM._is_linear_economy(econ_lin)
    econ_lin2 = _roundtrip(econ_lin)
    @test _MEM._is_linear_economy(econ_lin2)
    @test steady_state(econ_lin2).values == zeros(3)
    @test solve(econ_lin2).G1 == solve(econ_lin).G1

    bell = _dser04_bellman_rbc()
    bell2 = _roundtrip(bell)
    @test bell2.ir.blocks[1].optimize !== nothing
    @test bell2.ir.blocks[1].optimize.choices == bell.ir.blocks[1].optimize.choices
    @test solve(bell2).G1 == solve(bell).G1

    sw = Presets.smets_wouters_2007(; include_observables=false)
    sw2 = _roundtrip(sw)
    @test sw2 isa Economy
    sol_sw1 = solve(sw)
    sol_sw2 = solve(sw2)
    @test sol_sw2.eu == sol_sw1.eu
    @test sol_sw2.G1 ≈ sol_sw1.G1 atol=1e-12
    @test sol_sw2.impact ≈ sol_sw1.impact atol=1e-12
end

# =============================================================================
# DSER-04 — RA solution family (#762)
# =============================================================================

const _DSER04_TYPES = (
    "LinearDSGE", "DSGESolution", "PerturbationSolution", "ProjectionSolution",
    "PerfectForesightPath", "PrunedStateSpace", "DeterminacyMap",
    "KalmanSmootherResult", "DSGEEstimation", "OccBinConstraint",
    "OccBinRegime", "OccBinSolution", "OccBinIRF",
)

@testset "DSER-04 RA family registered" begin
    for name in _DSER04_TYPES
        @test haskey(_MEM._SERIALIZABLE_TYPES, name)
        @test string(nameof(_MEM._SERIALIZABLE_TYPES[name])) == name
    end
    if isdefined(_MEM, :_SERIALIZATION_EXCLUDED)
        for name in _DSER04_TYPES
            @test !haskey(_MEM._SERIALIZATION_EXCLUDED, name)
        end
    end
    F = cholesky(Matrix{Float64}(I, 2, 2))
    @test _MEM._ser_field(F) === nothing
end

@testset "DSER-04 LinearDSGE / DSGESolution solvers" begin
    spec = _dser04_rbc()
    ld = linearize(spec)
    @test ld isa LinearDSGE
    _assert_roundtrip(ld)
    ld2 = _roundtrip(ld)
    @test ld2.Gamma0 == ld.Gamma0 && ld2.Gamma1 == ld.Gamma1
    @test ld2.Psi == ld.Psi && ld2.Pi == ld.Pi && ld2.C == ld.C

    for method in (:gensys, :klein, :blanchard_kahn)
        sol = solve(spec; method=method)
        @test sol isa DSGESolution
        sol2 = _roundtrip(sol)
        @test sol2.G1 ≈ sol.G1 atol=0
        @test sol2.impact ≈ sol.impact atol=0
        @test sol2.C_sol ≈ sol.C_sol atol=0
        @test sol2.eu == sol.eu
        @test sol2.method == sol.method
        @test sol2.eigenvalues == sol.eigenvalues
        @test eltype(sol2.eigenvalues) <: Complex
        @test is_determined(sol2) == is_determined(sol)
        @test is_stable(sol2) == is_stable(sol)
        @test irf(sol2, 20).values == irf(sol, 20).values
        @test fevd(sol2, 20).proportions == fevd(sol, 20).proportions
        @test simulate(sol2, 50; rng=Xoshiro(1)) == simulate(sol, 50; rng=Xoshiro(1))
        @test analytical_moments(sol2) == analytical_moments(sol)
        @test sprint(show, sol2) == sprint(show, sol)
    end

    sol = solve(spec)
    mktemp() do p, _
        save_model(sol, p)
        sol3 = load_model(p)
        @test sol3 isa DSGESolution
        @test sol3.G1 ≈ sol.G1 atol=0
        @test sol3.impact ≈ sol.impact atol=0
        @test sol3.eigenvalues == sol.eigenvalues
    end
end

@testset "DSER-04 PerturbationSolution orders 1-3 + pruned" begin
    spec = _dser04_rbc()
    for order in 1:3
        psol = perturbation_solver(spec; order=order)
        @test psol isa PerturbationSolution
        @test psol.order == order
        p2 = _roundtrip(psol)
        @test p2.order == order
        @test p2.gx ≈ psol.gx atol=0
        @test p2.hx ≈ psol.hx atol=0
        @test p2.eta == psol.eta
        @test p2.steady_state == psol.steady_state
        if order >= 2
            @test p2.gxx == psol.gxx && p2.hxx == psol.hxx
        else
            @test p2.gxx === nothing && psol.gxx === nothing
        end
        if order == 3
            @test p2.gxxx == psol.gxxx
        end
    end
    pss = pruned_state_space(perturbation_solver(spec; order=2))
    @test pss isa PrunedStateSpace
    pss2 = _roundtrip(pss)
    @test pss2.hx_state == pss.hx_state
    @test pss2.gx_state == pss.gx_state
    @test pss2.hxx == pss.hxx && pss2.gxx == pss.gxx
    @test pss2.spec.n_endog == pss.spec.n_endog
end

@testset "DSER-04 ProjectionSolution tensor / Smolyak / PFI / VFI" begin
    ar1 = _dser04_ar1()
    tens = collocation_solver(ar1; grid=:tensor, degree=5, verbose=false)
    @test tens isa ProjectionSolution
    t2 = _roundtrip(tens)
    @test t2.coefficients == tens.coefficients
    @test t2.grid_type == :tensor
    @test t2.method == tens.method
    x = [0.01]
    @test evaluate_policy(t2, x) == evaluate_policy(tens, x)
    @test max_euler_error(t2; n_test=50, rng=Xoshiro(762)) ==
          max_euler_error(tens; n_test=50, rng=Xoshiro(762))
    mktemp() do p, _
        save_model(tens, p)
        t3 = load_model(p)
        @test t3 isa ProjectionSolution
        @test t3.coefficients == tens.coefficients
        @test evaluate_policy(t3, x) == evaluate_policy(tens, x)
    end

    rbc_col = _dser04_rbc()
    ss_rbc_col = steady_state(rbc_col)
    smol = collocation_solver(rbc_col; ss=ss_rbc_col, grid=:smolyak, smolyak_mu=1, max_iter=40, verbose=false)
    @test smol.grid_type == :smolyak
    s2 = _roundtrip(smol)
    @test s2.smolyak_levels == smol.smolyak_levels
    @test s2.coefficients == smol.coefficients
    xss = ss_rbc_col.values[smol.state_indices]
    @test evaluate_policy(s2, xss) == evaluate_policy(smol, xss)

    pfi = pfi_solver(ar1; next_state=:linear, degree=4, max_iter=40, verbose=false)
    @test pfi isa ProjectionSolution
    p2 = _roundtrip(pfi)
    @test p2.coefficients == pfi.coefficients
    @test evaluate_policy(p2, [0.01]) == evaluate_policy(pfi, [0.01])

    rbc = _dser04_bellman_rbc()
    vfi = _suppress_warnings() do
        vfi_solver(rbc; degree=2, n_grid=6, max_iter=80,
                   howard_steps=5, n_choice=9, verbose=false)
    end
    @test vfi isa ProjectionSolution
    @test !isempty(vfi.value_fn) && !isempty(vfi.value_coefficients)
    v2 = _roundtrip(vfi)
    @test v2.value_fn == vfi.value_fn
    @test v2.value_coefficients == vfi.value_coefficients
    @test v2.method === vfi.method
end

@testset "DSER-04 PerfectForesightPath" begin
    spec = _dser04_ar1()
    shocks = zeros(30, 1); shocks[1, 1] = 1.0
    pf = _suppress_warnings() do
        solve(spec; method=:perfect_foresight, n_periods=30, shock_path=shocks)
    end
    @test pf isa PerfectForesightPath
    pf2 = _roundtrip(pf)
    @test pf2.path == pf.path && pf2.deviations == pf.deviations
    @test pf2.converged == pf.converged && pf2.iterations == pf.iterations
    p = plot_result(pf2)
    @test p isa PlotOutput
end

@testset "DSER-04 OccBin family" begin
    _suppress_warnings() do
        spec = @model Dser04OccBin linear=true begin
            @parameters rho=0.9 phi=1.5
            @variables y, i
            @shocks e ~ Normal(0, 1)
            @equations begin
                :y_eq => y[t] = rho * y[t - 1] + e[t]
                :i_eq => i[t] = phi * y[t]
            end
        end
        constraint = parse_constraint(:(i[t] >= 0), spec)
        @test constraint isa OccBinConstraint
        c2 = _roundtrip(constraint)
        @test c2.variable == constraint.variable
        @test c2.bound == constraint.bound
        @test c2.direction == constraint.direction
        @test _deep_equal(c2.expr, constraint.expr)
        @test _deep_equal(c2.bind_expr, constraint.bind_expr)

        A = [1.0 0.0; 0.0 1.0]; B = [0.5 0.1; 0.2 0.6]
        C = [0.3 0.0; 0.0 0.4]; D = [1.0 0.0; 0.0 1.0]
        regime = OccBinRegime{Float64}(A, B, C, D)
        r2 = _roundtrip(regime)
        @test r2.A == A && r2.B == B && r2.C == C && r2.D == D

        shock_path = zeros(20, 1); shock_path[1, 1] = -2.0
        osol = occbin_solve(spec, constraint; shock_path=shock_path, n_periods=20)
        @test osol isa OccBinSolution
        o2 = _roundtrip(osol)
        @test o2.linear_path == osol.linear_path
        @test o2.piecewise_path == osol.piecewise_path
        @test o2.regime_history == osol.regime_history
        @test length(o2.constraints) == length(osol.constraints)
        @test o2.constraints[1].variable == osol.constraints[1].variable

        oirf = occbin_irf(spec, constraint, 1, 20; shock_size=-2.0)
        @test oirf isa OccBinIRF
        i2 = _roundtrip(oirf)
        @test i2.linear == oirf.linear && i2.piecewise == oirf.piecewise
        @test i2.regime_history == oirf.regime_history
        @test i2.shock_name == oirf.shock_name
        @test plot_result(i2) isa PlotOutput
    end
end

@testset "DSER-04 DeterminacyMap" begin
    nk = @model Dser04Determinacy linear=true begin
        @parameters β=0.99 σ_c=1.0 κ=0.3 φ_π=1.5 φ_y=0.5 ρ_d=0.8 σ_d=0.01
        @variables y, π, R, d
        @shocks ε_d ~ Normal(0, 1)
        @equations begin
            :is     => y[t] = 𝔼[y[t + 1]] - (1 / σ_c) * (R[t] - 𝔼[π[t + 1]]) + d[t]
            :taylor => R[t] = φ_π * π[t] + φ_y * y[t]
            :nkpc   => π[t] = β * 𝔼[π[t + 1]] + κ * y[t]
            :demand => d[t] = ρ_d * d[t - 1] + σ_d * ε_d[t]
        end
    end
    grid = range(0.5, 2.0; length=5)
    m = determinacy_region(nk; params=:φ_π, grids=grid)
    @test m isa DeterminacyMap
    m2 = _roundtrip(m)
    @test m2.params == m.params
    @test m2.axes == m.axes
    @test m2.verdict == m.verdict
    @test m2.eu == m.eu
    @test m2.failures == m.failures
    @test m2.base_values == m.base_values
    @test m2.div == m.div && m2.method == m.method
    @test plot_result(m2) isa PlotOutput
    # Nested Vector{Vector{T}} is enough to infer the float parameter.
    @test _MEM._infer_float_param(([:φ_π], [[0.5, 1.0], [1.5]])) === Float64
end

@testset "DSER-04 KalmanSmootherResult (HD path)" begin
    spec = _dser04_ar1()
    sol = solve(spec)
    rng = Xoshiro(762)
    sim = simulate(sol, 40; rng=rng)
    Z, d, H = _MEM._build_observation_equation(sol.spec, [:y], nothing)
    ss = _MEM._build_state_space(sol, Z, d, H)
    data_dev = Matrix{Float64}(sim' .- sol.spec.steady_state)
    sm = smoother(ss, Matrix(data_dev'))
    @test sm isa KalmanSmootherResult
    sm2 = _roundtrip(sm)
    @test sm2.smoothed_states == sm.smoothed_states
    @test sm2.smoothed_shocks == sm.smoothed_shocks
    @test sm2.filtered_states == sm.filtered_states
    @test sm2.predicted_states == sm.predicted_states
    @test sm2.log_likelihood == sm.log_likelihood
    @test sm2.smoothed_covariances == sm.smoothed_covariances
end

@testset "DSER-04 DSGEEstimation Union variants" begin
    spec = _dser04_ar1()
    lin = solve(spec)
    pert = perturbation_solver(spec; order=1)
    proj = collocation_solver(spec; grid=:tensor, degree=3, verbose=false)
    theta = [0.9]; vcov = [0.01;;]; names = [:ρ]
    variants = (
        DSGEEstimation{Float64}(theta, vcov, names, :irf_matching, 0.0, 1.0, lin, true, lin.spec),
        DSGEEstimation{Float64}(theta, vcov, names, :analytical_gmm, 0.0, 1.0, pert, true, lin.spec),
        DSGEEstimation{Float64}(theta, vcov, names, :smm, 0.0, 1.0, proj, true, lin.spec),
    )
    expected = (DSGESolution, PerturbationSolution, ProjectionSolution)
    for (est, S) in zip(variants, expected)
        @test est.solution isa S
        e2 = _roundtrip(est)
        @test e2 isa DSGEEstimation
        @test e2.solution isa S
        @test e2.theta == est.theta && e2.vcov == est.vcov
        @test e2.param_names == est.param_names
        @test e2.method == est.method
        @test e2.converged == est.converged
    end
    mktemp() do p, _
        save_model(variants[1], p)
        e3 = load_model(p)
        @test e3 isa DSGEEstimation
        @test e3.solution isa DSGESolution
        @test e3.theta == variants[1].theta
        @test e3.solution.G1 == lin.G1
    end

    _suppress_warnings() do
        rng = Xoshiro(762)
        y = zeros(60)
        for t in 2:60
            y[t] = 0.8 * y[t-1] + 0.01 * randn(rng)
        end
        est = estimate_dsge(spec, reshape(y, :, 1), [:ρ];
                            method=:irf_matching, irf_horizon=4, var_lags=1, n_boot=5)
        @test est isa DSGEEstimation
        @test est.solution isa DSGESolution
        e2 = _roundtrip(est)
        @test e2.theta == est.theta
        @test e2.solution.G1 == est.solution.G1
    end
end

# =============================================================================
# DSER-05 — Bayesian DSGE + Distribution codec (#763)
# =============================================================================

const _DSER05_TYPES = (
    "DSGEPrior", "DSGEStateSpace", "NonlinearStateSpace", "ProjectionStateSpace",
    "BayesianDSGE", "PosteriorMode", "BayesianDSGESimulation", "MCMCDiagnostics",
    "IdentificationDiagnostics", "LearningRateCheck", "PriorPosteriorOverlap",
    "PriorPredictiveResult", "PosteriorPredictiveCheck", "PrefilterSpec",
    "ObservationTrends",
)

function _dser05_test_points(d)
    lo = minimum(d); hi = maximum(d)
    finite_lo = isfinite(lo) ? Float64(lo) : -5.0
    finite_hi = isfinite(hi) ? Float64(hi) : 5.0
    if finite_hi <= finite_lo
        finite_hi = finite_lo + 1.0
    end
    # Interior of the support so logpdf is finite for truncated / bounded priors.
    span = finite_hi - finite_lo
    return [finite_lo + span * f for f in (0.15, 0.30, 0.50, 0.70, 0.85)]
end

function _dser05_assert_dist(d1, d2)
    @test nameof(typeof(d1)) == nameof(typeof(d2))
    if d1 isa InverseGamma1
        @test d2 isa InverseGamma1
        @test d1.s == d2.s && d1.nu == d2.nu
    else
        @test collect(params(d1)) == collect(params(d2))
    end
    @test minimum(d1) == minimum(d2)
    @test maximum(d1) == maximum(d2)
    for x in _dser05_test_points(d1)
        @test logpdf(d1, x) == logpdf(d2, x)
    end
end

struct DSER05DummyDist <: Distribution{Univariate, Continuous} end

@testset "DSER-05 family registered" begin
    for name in _DSER05_TYPES
        @test haskey(_MEM._SERIALIZABLE_TYPES, name)
        @test string(nameof(_MEM._SERIALIZABLE_TYPES[name])) == name
    end
    if isdefined(_MEM, :_SERIALIZATION_EXCLUDED)
        for name in _DSER05_TYPES
            @test !haskey(_MEM._SERIALIZATION_EXCLUDED, name)
        end
    end
end

@testset "DSER-05 Distribution codec" begin
    ser, deser = _MEM._ser_field, _MEM._deser_field

    kinds = Any[
        NormalMS(0.0, 1.0),
        GammaMS(1.5, 0.25),
        BetaMS(0.7, 0.1),
        InvGamma1MS(0.02, 0.05),
        InvGamma2MS(0.02, 0.05),
        UniformMS(; mean=0.5, std=0.1),
        BetaMS(0.5, 0.1; lower=0.0, upper=0.9),
        InverseGamma(2, 3),
        truncated(Normal(0, 1), 0, 1),
        0.2 + 0.7 * Beta(2, 3),
        LogNormal(0.0, 1.0),
        Exponential(2.0),
        TDist(5.0),
        Cauchy(0.0, 1.0),
    ]
    for d in kinds
        enc = ser(d)
        @test enc isa AbstractDict
        @test haskey(enc, "__distribution__")
        _MEM._assert_plain_payload(enc)
        d2 = deser(enc)
        _dser05_assert_dist(d, d2)
    end

    mvn = MvNormal([0.5, 0.2], [0.04 0.01; 0.01 0.09])
    enc_mvn = ser(mvn)
    @test enc_mvn isa AbstractDict && enc_mvn["__distribution__"] == "MvNormal"
    _MEM._assert_plain_payload(enc_mvn)
    mvn2 = deser(enc_mvn)
    @test mvn2 isa MvNormal
    @test Distributions.mean(mvn2) == Distributions.mean(mvn)
    @test Distributions.cov(mvn2) ≈ Distributions.cov(mvn) atol=1e-14
    @test logpdf(mvn2, [0.4, 0.3]) ≈ logpdf(mvn, [0.4, 0.3]) atol=1e-13

    # INFRA-01 (#1008): MixtureModel is now supported; user-defined <: Distribution still rejected
    mix = MixtureModel([Normal(), Normal(1, 1)])
    mix2 = deser(ser(mix))
    @test mix2 isa MixtureModel && probs(mix2) ≈ probs(mix) && length(components(mix2)) == 2
    err = try
        ser(DSER05DummyDist())
        nothing
    catch e
        e
    end
    @test err isa SerializationError
    @test occursin("DSER05DummyDist", sprint(showerror, err))
end

@testset "DSER-05 DSGEPrior + state spaces" begin
    prior = _MEM.DSGEPrior(Dict(
        :ρ => BetaMS(0.7, 0.1),
        :σ => InvGamma1MS(0.02, 0.05),
        :α => NormalMS(0.3, 0.05),
        :φ => InverseGamma(2, 3),
        :ψ => truncated(Normal(0.5, 0.2), 0.0, 1.0),
        :θ => 0.2 + 0.7 * Beta(2, 3),
    ))
    @test prior isa _MEM.DSGEPrior
    p2 = _assert_roundtrip(prior)
    @test p2 isa _MEM.DSGEPrior
    @test p2.param_names == prior.param_names
    for (d1, d2) in zip(prior.distributions, p2.distributions)
        _dser05_assert_dist(d1, d2)
    end

    spec = _dser04_ar1()
    sol = solve(spec)
    Z, d, H = _MEM._build_observation_equation(sol.spec, [:y], [0.01])
    ss = _MEM._build_state_space(sol, Z, d, H)
    @test ss isa _MEM.DSGEStateSpace
    ss2 = _roundtrip(ss)
    @test ss2.G1 == ss.G1 && ss2.impact == ss.impact
    @test ss2.Z == ss.Z && ss2.d == ss.d && ss2.H == ss.H && ss2.Q == ss.Q
    @test ss2.H_inv ≈ ss.H_inv
    @test ss2.log_det_H ≈ ss.log_det_H

    psol = perturbation_solver(spec; order=2)
    nss = _MEM._build_nonlinear_state_space(psol, Z, d, H)
    @test nss isa _MEM.NonlinearStateSpace
    nss2 = _roundtrip(nss)
    @test nss2.hx == nss.hx && nss2.gx == nss.gx && nss2.order == 2
    @test nss2.H_inv ≈ nss.H_inv
    @test nss2.log_det_H ≈ nss.log_det_H

    proj = collocation_solver(spec; grid=:tensor, degree=3, verbose=false)
    pss = _MEM._build_projection_state_space(proj, Z, d, H)
    @test pss isa _MEM.ProjectionStateSpace
    pss2 = _roundtrip(pss)
    @test pss2.coefficients == pss.coefficients
    @test pss2.H_inv ≈ pss.H_inv
    @test pss2.log_det_H ≈ pss.log_det_H
end

@testset "DSER-05 companion types" begin
    pm = PosteriorMode{Float64}([0.5], [0.01;;], [100.0;;], -1.2, -0.8, -3.0,
                                [:ρ], true, 12)
    _assert_roundtrip(pm)

    diag = MCMCDiagnostics{Float64}([:ρ], [1.01], [50.0], [40.0], [0.1], [0.9],
                                    [0.5], [0.1], 30, :smc)
    _assert_roundtrip(diag)

    idd = IdentificationDiagnostics{Float64}([:ρ], [0.5], 1, 1, 3, 2,
                                             [1.0], 1e-8, zeros(1, 0), true)
    _assert_roundtrip(idd)

    lrc = LearningRateCheck{Float64}([:ρ], [50, 100], [0.1 0.05], [0.9], [false], 0.2)
    _assert_roundtrip(lrc)

    ppo = PriorPosteriorOverlap{Float64}([:ρ], [0.3], [false], 0.8)
    _assert_roundtrip(ppo)

    ppr = PriorPredictiveResult{Float64}(["mean_y"], reshape([0.1], 1, 1), 10, 8, 50)
    _assert_roundtrip(ppr)

    ppc = PosteriorPredictiveCheck{Float64}(["mean_y"], [0.1], reshape([0.0], 1, 1),
                                            [0.5], 10, 8)
    _assert_roundtrip(ppc)

    bsim = BayesianDSGESimulation{Float64}(
        zeros(5, 1, 4), zeros(5, 1), 5, ["y"],
        Float64[0.05, 0.16, 0.84, 0.95], zeros(3, 5, 1))
    _assert_roundtrip(bsim)

    Y = randn(Xoshiro(763), 1, 20)
    _, pf = apply_prefilter(Y, :demean; observables=[:y])
    @test pf isa PrefilterSpec
    pf2 = _assert_roundtrip(pf)
    @test pf2.transform === :demean
    @test invert_prefilter(pf2, zeros(1, 2); time_offset=20) ==
          invert_prefilter(pf, zeros(1, 2); time_offset=20)

    tr = observation_trends(Dict(:y => (constant=1.0, linear=:g, quadratic=0.0)), [:y])
    @test tr.constants[1] == 1.0 && tr.linears[1] === :g
    tr2 = _assert_roundtrip(tr)
    @test tr2.constants[1] == 1.0
    @test tr2.linears[1] === :g
    mktemp() do p, _
        save_model(tr, p)
        tr3 = load_model(p)
        @test tr3 isa ObservationTrends
        @test tr3.constants[1] == 1.0
        @test tr3.linears[1] === :g
        @test eltype(tr3.constants) <: Union{AbstractFloat,Symbol}
    end
end

@testset "DSER-05 BayesianDSGE Kalman SMC + consumers" begin
    b = _suppress_warnings() do
        spec = _dser04_ar1()
        rng = Xoshiro(763)
        sim = simulate(solve(spec), 40; rng=rng)
        priors = Dict(:ρ => Beta(2, 2))
        estimate_dsge_bayes(spec, sim, [0.5];
            priors=priors, method=:smc, observables=[:y],
            n_draws=30, n_mh_steps=1, ess_target=0.5,
            measurement_error=[0.01],
            rng=Xoshiro(7631))
    end
    @test b isa BayesianDSGE
    @test b.state_space isa _MEM.DSGEStateSpace
    b2 = _assert_roundtrip(b; skip=[:state_space])
    @test b2.state_space.H_inv ≈ b.state_space.H_inv
    @test b2.state_space.log_det_H ≈ b.state_space.log_det_H
    @test b2.solver_kwargs == b.solver_kwargs

    @test posterior_summary(b2) == posterior_summary(b)
    @test marginal_likelihood(b2) == marginal_likelihood(b)
    @test bayes_factor(b2, b2) == 0.0
    @test prior_posterior_table(b2) == prior_posterior_table(b)
    @test mcmc_trace(b2, :ρ) == mcmc_trace(b, :ρ)
    @test sprint(show, b2) == sprint(show, b)

    rng = Xoshiro(1)
    @test posterior_predictive(b2, 5; n_periods=8, rng=Xoshiro(1)) ==
          posterior_predictive(b, 5; n_periods=8, rng=Xoshiro(1))

    d1 = mcmc_diagnostics(b)
    d2 = mcmc_diagnostics(b2)
    @test d2.rhat == d1.rhat && d2.ess_bulk == d1.ess_bulk

    hd = historical_decomposition(b2, Matrix(b.data'), [:y]; mode_only=true, n_draws=5)
    @test hd isa HistoricalDecomposition

    birf = irf(b2, 5; n_draws=5, rng=Xoshiro(2))
    @test birf isa BayesianImpulseResponse
    bsim = simulate(b2, 8; n_draws=5, rng=Xoshiro(3))
    @test bsim isa BayesianDSGESimulation
    ppc = posterior_predictive_check(b2; n_draws=5, rng=Xoshiro(4))
    @test ppc isa PosteriorPredictiveCheck
    idd = identification_diagnostics(b2.spec, b2.param_names; observables=b2.observables)
    @test idd isa IdentificationDiagnostics
    ppo = prior_posterior_overlap(b2)
    @test ppo isa PriorPosteriorOverlap
    @test plot_result(b2) isa PlotOutput

    mktemp() do p, _
        save_model(b, p)
        b3 = load_model(p)
        @test b3 isa BayesianDSGE
        @test sprint(show, b3) == sprint(show, b)
        @test b3.state_space.H_inv ≈ b.state_space.H_inv
        proj = dirname(Base.active_project())
        cmd = `$(Base.julia_cmd()) --project=$proj -e "using MacroEconometricModels; m = load_model(raw\"$p\"); print(sprint(show, m))"`
        loaded = read(cmd, String)
        @test loaded == sprint(show, b)
    end
end

@testset "DSER-05 NonlinearStateSpace / ProjectionStateSpace BayesianDSGE" begin
    _suppress_warnings() do
        spec = _dser04_ar1()
        data_obs = randn(Xoshiro(42), 1, 24) .* 0.02
        priors = Dict(:ρ => Normal(0.5, 0.2))
        θ0 = [0.5]

        bp = estimate_dsge_bayes(spec, data_obs, θ0;
            priors=priors, method=:smc2, observables=[:y],
            n_draws=8, n_particles=20, n_mh_steps=1, ess_target=0.5,
            measurement_error=[0.005],
            solver=:perturbation, solver_kwargs=(order=2,),
            rng=Xoshiro(7632))
        @test bp.state_space isa _MEM.NonlinearStateSpace
        bp2 = _assert_roundtrip(bp; skip=[:state_space])
        @test bp2.state_space isa _MEM.NonlinearStateSpace
        @test bp2.state_space.H_inv ≈ bp.state_space.H_inv
        @test bp2.solver_kwargs == bp.solver_kwargs

        bj = estimate_dsge_bayes(spec, data_obs, θ0;
            priors=priors, method=:smc2, observables=[:y],
            n_draws=8, n_particles=20, n_mh_steps=1, ess_target=0.5,
            measurement_error=[0.005],
            solver=:projection, solver_kwargs=(degree=3, scale=5.0),
            rng=Xoshiro(7633))
        @test bj.state_space isa _MEM.ProjectionStateSpace
        bj2 = _assert_roundtrip(bj; skip=[:state_space])
        @test bj2.state_space isa _MEM.ProjectionStateSpace
        @test bj2.state_space.H_inv ≈ bj.state_space.H_inv
    end
end

@testset "DSER-05 prefilter= and trends= on BayesianDSGE" begin
    _suppress_warnings() do
        spec = _dser04_ar1()
        rng = Xoshiro(7634)
        sim = simulate(solve(spec), 50; rng=rng)
        y_level = sim .+ 0.5 .+ 0.01 .* collect(1.0:50)
        priors = Dict(:ρ => Beta(2, 2))

        bpf = estimate_dsge_bayes(spec, y_level, [0.5];
            priors=priors, method=:rwmh, n_draws=40, burnin=10,
            observables=[:y], prefilter=:linear_detrend,
            warn_trends=false, rng=Xoshiro(7635))
        @test bpf.prefilter isa PrefilterSpec
        bpf2 = _assert_roundtrip(bpf; skip=[:state_space])
        @test bpf2.prefilter isa PrefilterSpec
        @test bpf2.prefilter.transform === :linear_detrend
        @test bpf2.prefilter.slopes == bpf.prefilter.slopes

        btr = estimate_dsge_bayes(spec, y_level, [0.5];
            priors=priors, method=:rwmh, n_draws=40, burnin=10,
            observables=[:y],
            observation_trends=Dict(:y => (constant=0.5, linear=0.01)),
            warn_trends=false, rng=Xoshiro(7636))
        @test btr.trends isa ObservationTrends
        btr2 = _assert_roundtrip(btr; skip=[:state_space])
        @test btr2.trends isa ObservationTrends
        @test btr2.trends.constants == btr.trends.constants
        @test btr2.trends.linears == btr.trends.linears
    end
end

# =============================================================================
# DSER-06 — CRRAUtility callable structs (#764)
# =============================================================================

# Named `Main` budget so the Function codec round-trips in this session.
function _dser06_named_budget(a::Float64, e::Float64, prices::Dict{Symbol,Float64})
    (1.0 + prices[:r]) * a + prices[:w] * e
end

const _DSER06_TYPES = ("HouseholdSystem", "IndividualProblem")

function _dser06_prices(hh)
    Dict{Symbol,Float64}(:r => 0.02, :w => 1.1, :div => 0.05,
                         :r_b => 0.01, :tau => 0.0)
end

function _dser06_assert_callables(hh, hh2)
    ip, ip2 = hh.individual, hh2.individual
    @test ip2.utility(1.3) == ip.utility(1.3)
    @test ip2.utility_prime(1.3) == ip.utility_prime(1.3)
    @test ip2.utility_prime_inv(0.7) == ip.utility_prime_inv(0.7)
    prices = _dser06_prices(hh)
    if ip.n_asset_dims == 1
        @test ip2.budget_fn(1.0, 1.0, prices) == ip.budget_fn(1.0, 1.0, prices)
    else
        @test ip2.budget_fn(1.0, 1.0, 1.0, prices) == ip.budget_fn(1.0, 1.0, 1.0, prices)
        @test ip2.adjustment_cost(0.1, 2.0) == ip.adjustment_cost(0.1, 2.0)
    end
    @test ip2.budget_fn === ip.budget_fn
    return hh2
end

@testset "DSER-06 CRRAUtility structs and household round-trip" begin
    @testset "registry" begin
        for name in _DSER06_TYPES
            @test haskey(_MEM._SERIALIZABLE_TYPES, name)
            @test string(nameof(_MEM._SERIALIZABLE_TYPES[name])) == name
        end
        if isdefined(_MEM, :_SERIALIZATION_EXCLUDED)
            for name in _DSER06_TYPES
                @test !haskey(_MEM._SERIALIZATION_EXCLUDED, name)
            end
        end
        @test CRRAUtility isa Type
        @test CRRAMarginalUtility isa Type
        @test CRRAInverseMarginalUtility isa Type
    end

    @testset "CRRA values match the 1e-15 floor and sigma==1 log branch" begin
        u, up, upi = _MEM._crra_utility(1.0)
        @test u isa CRRAUtility
        @test up isa CRRAMarginalUtility
        @test upi isa CRRAInverseMarginalUtility
        @test u(1.3) == log(1.3)
        @test up(1.3) == 1.0 / 1.3
        @test upi(0.7) == 1.0 / 0.7
        @test u(0.0) == log(1e-15)
        @test up(0.0) == 1.0 / 1e-15
        @test upi(0.0) == 1.0 / 1e-15

        u2, up2, upi2 = _MEM._crra_utility(2.0)
        @test u2(1.3) == 1.3^(1.0 - 2.0) / (1.0 - 2.0)
        @test up2(1.3) == 1.3^(-2.0)
        @test upi2(0.7) == 0.7^(-1.0 / 2.0)
        @test u2(0.0) == (1e-15)^(1.0 - 2.0) / (1.0 - 2.0)
        enc = _MEM._ser_field(u)
        @test enc isa AbstractDict && enc["__struct__"] == "CRRAUtility"
        _MEM._assert_plain_payload(enc)
        @test _MEM._deser_field(enc).sigma == u.sigma
    end

    @testset "HAGrid / IncomeProcess / LaborSupply are generic" begin
        grid = HAGrid(; assets=(0.0, 10.0, 5), income_states=2, grid_type=:linear)
        g2 = _MEM._deser_field(_MEM._ser_field(grid))
        @test g2 isa HAGrid
        @test g2.grids == grid.grids && g2.bounds == grid.bounds
        @test g2.total_individual_states == grid.total_individual_states

        inc = rouwenhorst(0.9, 0.1, 3)
        i2 = _MEM._deser_field(_MEM._ser_field(inc))
        @test i2 isa IncomeProcess
        @test i2.states == inc.states && i2.transition == inc.transition

        ls = LaborSupply(; kind=:ghh, psi=3.0, frisch=0.5)
        ls2 = _MEM._deser_field(_MEM._ser_field(ls))
        @test ls2 isa LaborSupply
        @test ls2.kind === :ghh && ls2.psi == ls.psi && ls2.frisch == ls.frisch
    end

    @testset "example households round-trip" begin
        for name in (:krusell_smith, :one_asset_hank, :two_asset_hank, :huggett)
            spec = load_ha_example(name)
            hh = first(values(spec.agents))
            hh2 = _assert_roundtrip(hh)
            _dser06_assert_callables(hh, hh2)
        end
        spec_el = _MEM._endogenous_labor_example()
        hh = first(values(spec_el.agents))
        hh2 = _assert_roundtrip(hh)
        _dser06_assert_callables(hh, hh2)
        @test hh2.individual.labor isa LaborSupply
        @test hh2.individual.labor.kind === hh.individual.labor.kind
    end

    @testset "reloaded household reproduces KS steady state" begin
        spec = load_ha_example(:krusell_smith)
        hh = first(values(spec.agents))
        hh2 = _roundtrip(hh)
        spec2 = _MEM._copy_compiled_spec(spec; agents=(household=hh2,))
        ss = compute_steady_state(spec)
        ss2 = compute_steady_state(spec2)
        @test ss2.converged && ss.converged
        for k in keys(ss.prices)
            @test ss2.prices[k] ≈ ss.prices[k] atol=1e-12
        end
        for k in keys(ss.aggregates)
            @test ss2.aggregates[k] ≈ ss.aggregates[k] atol=1e-12
        end
        @test ss2.distribution ≈ ss.distribution atol=1e-12
    end

    @testset "anonymous IndividualProblem is a SerializationError" begin
        ip = IndividualProblem{Float64}(
            c -> log(max(c, 1e-15)), c -> 1.0 / max(c, 1e-15),
            m -> 1.0 / max(m, 1e-15), 0.99,
            (a, e, prices) -> (1 + prices[:r]) * a + prices[:w] * e,
            [0.0], nothing, 1)
        err = try
            _MEM._ser_field(ip)
            nothing
        catch e
            e
        end
        @test err isa SerializationError
        msg = sprint(showerror, err)
        @test occursin("IndividualProblem.utility", msg)
        @test occursin("anonymous function", msg)
        @test occursin("CRRAUtility", msg)
    end

    @testset "Main-named budget function round-trips" begin
        u, up, upi = _MEM._crra_utility(1.0)
        ip = IndividualProblem{Float64}(u, up, upi, 0.99, _dser06_named_budget,
                                        [0.0], nothing, 1)
        ip2 = _assert_roundtrip(ip)
        prices = Dict{Symbol,Float64}(:r => 0.02, :w => 1.1)
        @test ip2.budget_fn === _dser06_named_budget
        @test ip2.budget_fn(1.0, 1.0, prices) == ip.budget_fn(1.0, 1.0, prices)
        @test ip2.utility(1.3) == ip.utility(1.3)
    end
end

# =============================================================================
# DSER-07 — HA results (#765)
# =============================================================================

const _DSER07_TYPES = (
    "HASteadyState", "HADSGESolution", "KrusellSmithSolution",
    "WinberryFamily", "DenHaanAccuracy", "HAGridDiagnostics",
    "HAGrid", "IncomeProcess",
    "HouseholdSystem", "IndividualProblem",
)

_dser07_huggett() = _MEM._huggett_example(; credit_limit=-2.0, a_max=8.0, n_a=40)

function _dser07_two_huggett()
    s1 = _MEM._huggett_example(; credit_limit=-2.0, a_max=6.0, n_a=20, beta=0.96)
    s2 = _MEM._huggett_example(; credit_limit=-2.0, a_max=6.0, n_a=20, beta=0.985)
    hh_u = only(values(s1.agents))
    hh_h = only(values(s2.agents))
    return _MEM._CompiledSpec{Float64}(
        Symbol[], Symbol[], s1.params, copy(s1.param_values),
        _MEM._NamedEquation[], Function[], 0, Int[], Float64[];
        agents=(unconstrained=hh_u, htm=hh_h))
end

function _dser07_assert_ss_types(ss)
    T = eltype(ss.distribution)
    @test ss.policies isa Dict{Symbol,Array{T}}
    @test ss.prices isa Dict{Symbol,T}
    @test ss.aggregates isa Dict{Symbol,T}
    @test ss.grid isa HAGrid{T}
    @test ss.income isa IncomeProcess{T}
    for v in values(ss.policies)
        @test v isa Array{T}
    end
end

@testset "DSER-07 HA results registered" begin
    for name in _DSER07_TYPES
        @test haskey(_MEM._SERIALIZABLE_TYPES, name)
        @test string(nameof(_MEM._SERIALIZABLE_TYPES[name])) == name
    end
    if isdefined(_MEM, :_SERIALIZATION_EXCLUDED)
        for name in _DSER07_TYPES
            @test !haskey(_MEM._SERIALIZATION_EXCLUDED, name)
        end
    end
end

@testset "DSER-07 HAGrid / IncomeProcess standalone save_model" begin
    grid = HAGrid(; assets=(0.0, 10.0, 5), income_states=2, grid_type=:linear)
    g2 = _assert_roundtrip(grid)
    @test g2.total_individual_states == grid.total_individual_states
    mktemp() do p, _
        save_model(grid, p)
        g3 = load_model(p)
        @test g3 isa HAGrid
        @test g3.grids == grid.grids
    end

    inc = rouwenhorst(0.9, 0.1, 3)
    i2 = _assert_roundtrip(inc)
    @test i2.states == inc.states && i2.transition == inc.transition
    mktemp() do p, _
        save_model(inc, p)
        i3 = load_model(p)
        @test i3 isa IncomeProcess
        @test i3.labels === inc.labels
    end
end

@testset "DSER-07 WinberryFamily / DenHaanAccuracy / HAGridDiagnostics" begin
    pd = ParametricDensity{Float64}([0.1, 0.2], [1.0, 0.5], 1.0, 0.5, 0.0, true, 3, 1e-8)
    wf = WinberryFamily{Float64}([pd, pd], [0.6, 0.4], 2, [0.0, 1.0], [0.5, 0.5],
                                 (0.0, 1.0), true)
    wf2 = _assert_roundtrip(wf)
    @test wf2.densities isa Vector{<:ParametricDensity}
    @test wf2.n_moments == 2
    @test wf2.bounds == (0.0, 1.0)
    @test wf2.densities[1].lambda == pd.lambda

    dh = DenHaanAccuracy{Float64}(:K, 0.02, 0.01, 0.1, 0.09,
                                  [1.0, 1.1, 1.05], [1.0, 1.08, 1.04],
                                  3, 1; source=:plm)
    dh2 = _assert_roundtrip(dh)
    @test dh2.aggregate === :K
    @test dh2.source === :plm
    @test dh2.ref_path == dh.ref_path
    @test dh2.dh_max == dh.dh_max
    report(dh2)

    gd = HAGridDiagnostics{Float64}(0.0, 10.0, 5, 2, 0.0, 0.1, 0, 0,
                                    0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 9.0,
                                    1e-6, 1e-6, true)
    gd2 = _assert_roundtrip(gd)
    @test gd2.adequate && gd2.n_a == 5
    @test gd2.a_max == 10.0
end

@testset "DSER-07 _CompiledSpec.agents round-trip" begin
    for name in (:krusell_smith, :one_asset_hank, :two_asset_hank, :huggett)
        spec = load_ha_example(name)
        spec2 = _nested_roundtrip(spec)
        @test any(a -> a isa HouseholdSystem, values(spec2.agents))
        @test keys(spec2.agents) == keys(spec.agents)
        hh = first(values(spec.agents))
        hh2 = first(values(spec2.agents))
        @test hh2 isa HouseholdSystem
        @test hh2.model === hh.model
        @test hh2.individual.beta == hh.individual.beta
    end

    spec_w = load_ha_example(:krusell_smith; distribution=:winberry)
    spec_w2 = _nested_roundtrip(spec_w)
    @test first(values(spec_w2.agents)).distribution === :winberry

    mp = _dser07_two_huggett()
    mp2 = _nested_roundtrip(mp)
    @test keys(mp2.agents) == keys(mp.agents)
    @test collect(keys(mp2.agents)) == [:unconstrained, :htm]
    @test any(a -> a isa HouseholdSystem, values(mp2.agents))
    @test count(a -> a isa HouseholdSystem, values(mp2.agents)) == 2
end

@testset "DSER-07 HASteadyState round-trip" begin
    _suppress_warnings() do
        for name in (:krusell_smith, :one_asset_hank, :two_asset_hank, :huggett)
            spec = if name === :two_asset_hank
                _MEM._two_asset_hank_example(; n_liquid=6, n_illiquid=5, n_e=2, B_supply=1.0)
            elseif name === :huggett
                _dser07_huggett()
            else
                load_ha_example(name)
            end
            ss_kw = name === :two_asset_hank ?
                (max_iter=15, tol=5e-2, grid_check=:none) :
                (max_iter=80, tol=1e-4, grid_check=:none)
            ss = compute_steady_state(spec; ss_kw...)
            @test ss isa HASteadyState
            ss2 = _assert_roundtrip(ss)
            _dser07_assert_ss_types(ss2)
            @test typeof(ss2.policies) === typeof(ss.policies)
            @test typeof(ss2.prices) === typeof(ss.prices)
            @test typeof(ss2.aggregates) === typeof(ss.aggregates)
            @test ss2.converged == ss.converged
            report(ss2)
            if ss.grid.n_dims == 1
                @test plot_result(ss2; view=:distribution) isa PlotOutput
                @test plot_result(ss2; view=:lorenz) isa PlotOutput
                @test plot_result(ss2; view=:policy) isa PlotOutput
                gd = ha_grid_diagnostics(ss)
                gd2 = _assert_roundtrip(gd)
                @test gd2.n_a == gd.n_a
            end
        end

        spec_w = _MEM._replace_household(_dser07_huggett(); distribution=:winberry)
        ss_w = compute_steady_state(spec_w; max_iter=40, tol=1e-4, grid_check=:none)
        @test ss_w.parametric isa WinberryFamily
        ss_w2 = _assert_roundtrip(ss_w)
        @test ss_w2.parametric isa WinberryFamily
        @test ss_w2.parametric.n_moments == ss_w.parametric.n_moments
        @test ss_w2.parametric.mass == ss_w.parametric.mass
    end
end

@testset "DSER-07 reloaded spec reproduces SS and SSJ G1" begin
    _suppress_warnings() do
        spec = _dser07_huggett()
        spec2 = _nested_roundtrip(spec)
        @test any(a -> a isa HouseholdSystem, values(spec2.agents))
        @test keys(spec2.agents) == keys(spec.agents)
        ss = compute_steady_state(spec; max_iter=40, tol=1e-6, grid_check=:none)
        ss2 = compute_steady_state(spec2; max_iter=40, tol=1e-6, grid_check=:none)
        @test ss2.converged && ss.converged
        for k in keys(ss.prices)
            @test ss2.prices[k] ≈ ss.prices[k] atol=1e-12
        end
        for k in keys(ss.aggregates)
            @test ss2.aggregates[k] ≈ ss.aggregates[k] atol=1e-12
        end
        @test ss2.distribution ≈ ss.distribution atol=1e-12

        sol = solve(spec; method=:ssj, ss=ss, T_horizon=12, n_reduced=4)
        sol_from_spec2 = solve(spec2; method=:ssj, ss=ss2, T_horizon=12, n_reduced=4)
        @test sol_from_spec2.linear_solution.G1 ≈ sol.linear_solution.G1 atol=1e-10
    end
end

@testset "DSER-07 HADSGESolution ssj/reiter + consumers" begin
    _suppress_warnings() do
        spec = _dser07_huggett()
        ss = compute_steady_state(spec; max_iter=40, tol=1e-4, grid_check=:none)
        for method in (:ssj, :reiter)
            sol = if method === :ssj
                solve(spec; method=:ssj, ss=ss, T_horizon=12, n_reduced=4)
            else
                solve(spec; method=:reiter, ss=ss, n_reduced=4)
            end
            @test sol isa HADSGESolution
            sol2 = _assert_roundtrip(sol)
            @test sol2.method === sol.method
            @test sol2.linear_solution.G1 == sol.linear_solution.G1
            @test sol2.C_obs == sol.C_obs && sol2.D_obs == sol.D_obs
            ir = irf(sol, 20)
            ir2 = irf(sol2, 20)
            @test ir2.values == ir.values
            @test ir2.variables == ir.variables
            fv = fevd(sol, 12)
            fv2 = fevd(sol2, 12)
            @test fv2.proportions == fv.proportions
            sim = simulate(sol, 8; shock_draws=zeros(8, nshocks(sol)))
            sim2 = simulate(sol2, 8; shock_draws=zeros(8, nshocks(sol2)))
            @test sim2 == sim
        end

        sol = solve(spec; method=:ssj, ss=ss, T_horizon=12, n_reduced=4)
        mktemp() do p, _
            save_model(sol, p)
            sol3 = load_model(p)
            @test sol3 isa HADSGESolution
            @test sol3.linear_solution.G1 == sol.linear_solution.G1
            @test irf(sol3, 20).values == irf(sol, 20).values
            report(sol3)
        end
    end
end

@testset "DSER-07 KrusellSmithSolution round-trip" begin
    _suppress_warnings() do
        spec = _dser07_huggett()
        ss = compute_steady_state(spec; max_iter=40, tol=1e-4, grid_check=:none)
        ks = solve(spec; method=:krusell_smith, ss=ss, T_sim=40, T_burn=8, max_outer=1)
        @test ks isa KrusellSmithSolution
        ks2 = _assert_roundtrip(ks)
        @test ks2.plm_coefficients isa Dict{Symbol,Vector{Float64}}
        @test ks2.r_squared isa Dict{Symbol,Float64}
        @test ks2.plm_coefficients == ks.plm_coefficients
        @test ks2.r_squared == ks.r_squared
        @test ks2.converged == ks.converged
        report(ks2)
    end
end

# =============================================================================
# DSER-08 — SSJ block objects (#766)
# =============================================================================

const _DSER08_TYPES = (
    "SSJModel", "SimpleBlock", "HetBlock", "MitBlock",
    "SSJGEJacobian", "SSJImpulseResponse",
)

# Named Main callables so SimpleBlock / MitBlock round-trip (Function codec).
_dser08_identity(x) = [x[1]]
_dser08_asset_mkt(x) = [x[1] - x[2]]
function _dser08_ks_firm(x)
    α, δ = 0.36, 0.025
    K, Z = x[1], x[2]
    [α * Z * K^(α - 1) - δ, (1 - α) * Z * K^α, Z * K^α]
end
function _dser08_mit_eval(paths, Th)
    r = paths[:r]
    Dict(:A => copy(r), :C => 0.5 .* r)
end

_dser08_report_text(obj) = sprint(report, obj)

function _dser08_plot_ir(r::SSJImpulseResponse)
    vars = sort(collect(keys(r.paths)); by=string)
    H = r.T_horizon
    n = length(vars)
    T = eltype(first(values(r.paths)))
    vals = Array{T}(undef, H, n, 1)
    for (j, v) in enumerate(vars)
        vals[:, j, 1] = r.paths[v]
    end
    shock = isempty(r.shocks) ? "shock" : string(first(sort(collect(keys(r.shocks)); by=string)))
    ir = ImpulseResponse{T}(vals, zeros(T, H, n, 1), zeros(T, H, n, 1),
                            H, string.(vars), [shock], :none)
    return plot_result(ir)
end

@testset "DSER-08 SSJ types registered" begin
    for name in _DSER08_TYPES
        @test haskey(_MEM._SERIALIZABLE_TYPES, name)
        @test string(nameof(_MEM._SERIALIZABLE_TYPES[name])) == name
    end
    if isdefined(_MEM, :_SERIALIZATION_EXCLUDED)
        for name in _DSER08_TYPES
            @test !haskey(_MEM._SERIALIZATION_EXCLUDED, name)
        end
    end
end

@testset "DSER-08 lambda SimpleBlock is a SerializationError" begin
    blk = SimpleBlock(x -> [x[1]]; inputs=[:a], outputs=[:b],
                      ss_inputs=Dict(:a => 1.0), name=:firm)
    err = try
        _MEM._ser_field(blk)
        nothing
    catch e
        e
    end
    @test err isa SerializationError
    msg = sprint(showerror, err)
    @test occursin("SimpleBlock :firm", msg)
    @test occursin("anonymous", msg)
end

@testset "DSER-08 SimpleBlock / MitBlock named functions" begin
    sb = SimpleBlock(_dser08_identity; inputs=[:a], outputs=[:b],
                     ss_inputs=Dict(:a => 1.5), name=:id)
    sb2 = _assert_roundtrip(sb)
    @test sb2 isa SimpleBlock
    @test sb2.f === _dser08_identity
    @test sb2.ss_outputs[:b] == sb.ss_outputs[:b]
    @test sb2.arg_order == sb.arg_order
    @test sb2.f([2.0]) == sb.f([2.0])

    mb = MitBlock(_dser08_mit_eval, Float64;
                  inputs=[:r, :w], outputs=[:A, :C],
                  ss_inputs=Dict(:r => 0.02, :w => 1.0),
                  ss_outputs=Dict(:A => 0.02, :C => 0.01),
                  name=:lc)
    mb2 = _assert_roundtrip(mb)
    @test mb2 isa MitBlock
    @test mb2.evaluate === _dser08_mit_eval
    @test mb2.ss_outputs[:A] == mb.ss_outputs[:A]
    Th = 3
    paths = Dict(:r => fill(0.02, Th), :w => fill(1.0, Th))
    @test mb2.evaluate(paths, Th)[:A] == mb.evaluate(paths, Th)[:A]
end

@testset "DSER-08 SSJModel / Jacobian / IRF named DAG" begin
    _suppress_warnings() do
        b1 = SimpleBlock(_dser08_identity; inputs=[:u], outputs=[:y],
                         ss_inputs=Dict(:u => 1.0), name=:one)
        b2 = SimpleBlock(_dser08_asset_mkt; inputs=[:y, :z], outputs=[:q],
                         ss_inputs=Dict(:y => 1.0, :z => 1.0), name=:two)
        model = combine_blocks(b1, b2; name=:toy)
        @test model.blocks isa Vector{AbstractSSJBlock}
        model2 = _assert_roundtrip(model)
        @test model2.blocks isa Vector{AbstractSSJBlock}
        @test eltype(model2.blocks) === AbstractSSJBlock
        @test [b.name for b in model2.blocks] == [b.name for b in model.blocks]
        @test _dser08_report_text(model2) == _dser08_report_text(model)

        gej = ssj_jacobian(model; unknowns=[:u], targets=[:q], shocks=[:z],
                           T_horizon=8)
        gej2 = _assert_roundtrip(gej; skip=[:H_U_fact])
        @test gej2.H_U == gej.H_U
        @test gej2.H_Z == gej.H_Z
        @test typeof(gej2.curlyJ) === typeof(gej.curlyJ)
        rng = Xoshiro(766)
        v = randn(rng, size(gej.H_U, 1))
        @test gej2.H_U_fact \ v ≈ gej.H_U_fact \ v atol=1e-12

        dz = Dict(:z => [0.01 * 0.9^(t - 1) for t in 1:8])
        ir = ssj_irf(gej, dz; residual=false)
        ir_from2 = ssj_irf(gej2, dz; residual=false)
        @test ir_from2.paths[:u] ≈ ir.paths[:u] atol=1e-12
        @test ir_from2.paths[:y] ≈ ir.paths[:y] atol=1e-12
        ir2 = _assert_roundtrip(ir)
        @test ir2.paths[:u] == ir.paths[:u]
        @test ir2.order == ir.order
        @test _dser08_plot_ir(ir2) isa PlotOutput
    end
end

@testset "DSER-08 Huggett HetBlock DAG (named bond market)" begin
    _suppress_warnings() do
        spec = _dser07_huggett()
        ss = compute_steady_state(spec; max_iter=40, tol=1e-4, grid_check=:none)
        hh = HetBlock(spec, ss; inputs=[:r, :w], outputs=[:A], name=:household)
        hh2 = _assert_roundtrip(hh)
        @test hh2 isa HetBlock
        @test hh2.ss_outputs[:A] ≈ hh.ss_outputs[:A] atol=1e-12

        bond = SimpleBlock(_dser08_identity;
                           inputs=[:A], outputs=[:bond_mkt],
                           ss_inputs=Dict(:A => hh.ss_outputs[:A]),
                           name=:bond_market)
        model = combine_blocks(hh, bond; name=:huggett)
        gej = ssj_jacobian(model; unknowns=[:r], targets=[:bond_mkt], shocks=[:w],
                           T_horizon=12, target_tol=1e-2)
        gej2 = _assert_roundtrip(gej; skip=[:H_U_fact])
        @test gej2.model.blocks isa Vector{AbstractSSJBlock}
        @test gej2.H_U ≈ gej.H_U atol=1e-12
        rng = Xoshiro(7661)
        v = randn(rng, size(gej.H_U, 1))
        @test gej2.H_U_fact \ v ≈ gej.H_U_fact \ v atol=1e-10
        dw = Dict(:w => [0.02 * 0.9^(t - 1) for t in 1:12])
        ir = ssj_irf(gej, dw; residual=false)
        ir2 = ssj_irf(gej2, dw; residual=false)
        @test ir2.paths[:r] ≈ ir.paths[:r] atol=1e-10
        @test _dser08_report_text(model) == _dser08_report_text(_roundtrip(model))
    end
end

# =============================================================================
# DSER-10 — DCEGM, Khan–Thomas, intermediary (#768)
# =============================================================================

const _DSER10_TYPES = (
    "DCEGMProblem", "DCEGMSolution", "DCEGMDistribution",
    "DCEGMFirm", "DCEGMEquilibrium", "DCEGMTransition",
    "FirmSystem", "KhanThomasSteadyState", "KhanThomasTransition",
    "IntermediarySystem", "IntermediaryPE", "IntermediarySteadyState",
    "IntermediaryTransition",
)

@testset "DSER-10 types registered" begin
    for name in _DSER10_TYPES
        @test haskey(_MEM._SERIALIZABLE_TYPES, name)
        @test string(nameof(_MEM._SERIALIZABLE_TYPES[name])) == name
    end
    if isdefined(_MEM, :_SERIALIZATION_EXCLUDED)
        for name in _DSER10_TYPES
            @test !haskey(_MEM._SERIALIZATION_EXCLUDED, name)
        end
    end
end

@testset "DSER-10 DCEGMProblem callables and anonymous error" begin
    prob = dcegm_retirement_model(; n_a=20, n_periods=4, a_max=40.0)
    @test prob.utility isa DCEGMUtility
    @test prob.utility_prime isa CRRAMarginalUtility
    @test prob.income isa DCEGMIncome
    prob2 = _assert_roundtrip(prob)
    @test prob2.utility(1.3, 1) == prob.utility(1.3, 1)
    @test prob2.utility(1.3, 2) == prob.utility(1.3, 2)
    @test prob2.utility_prime(1.3, 2) == prob.utility_prime(1.3, 2)
    @test prob2.utility_prime_inv(0.7, 1) == prob.utility_prime_inv(0.7, 1)
    @test prob2.income(2, 1) == prob.income(2, 1)
    @test prob2.income(1, 1) == prob.income(1, 1)
    @test prob2.beta == prob.beta

    inc = IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :income)
    anon = DCEGMProblem(; beta=0.96, R=1.0,
                        utility=(c, d) -> (c > 0 ? log(c) : -Inf),
                        utility_prime=(c, d) -> (c > 0 ? 1 / c : Inf),
                        utility_prime_inv=(m, d) -> (m > 0 ? 1 / m : Inf),
                        income=(d, j) -> 1.0,
                        options=[:work], absorbing=[false],
                        asset_grid=[0.0, 1.0, 2.0],
                        income_process=inc)
    err = try
        _MEM._ser_field(anon)
        nothing
    catch e
        e
    end
    @test err isa SerializationError
    msg = sprint(showerror, err)
    @test occursin("DCEGMProblem.utility", msg)
    @test occursin("anonymous", msg)
end

@testset "DSER-10 DCEGMSolution ragged arrays + plot/report" begin
    _suppress_warnings() do
        prob = dcegm_retirement_model(; n_a=20, n_periods=4, a_max=40.0)
        sol = dcegm_solve(prob)
        @test sol isa DCEGMSolution
        sol2 = _assert_roundtrip(sol)
        @test typeof(sol2.M) === Array{Vector{Float64},3}
        @test typeof(sol2.c) === Array{Vector{Float64},3}
        @test typeof(sol2.v) === Array{Vector{Float64},3}
        @test size(sol2.M) == size(sol.M)
        for I in eachindex(sol.M)
            @test sol2.M[I] == sol.M[I]
            @test sol2.c[I] == sol.c[I]
        end
        @test sprint(report, sol2) == sprint(report, sol)
        @test plot_result(sol2) isa PlotOutput
        @test plot_result(sol2; view=:threshold) isa PlotOutput
    end
end

@testset "DSER-10 DCEGM equilibrium / MIT on reload" begin
    _suppress_warnings() do
        firm = DCEGMFirm(; alpha=0.36, delta=0.08, Z=1.0, L=1.0)
        firm2 = _assert_roundtrip(firm)
        @test firm2.alpha == firm.alpha && firm2.L == firm.L

        prob = dcegm_retirement_model(; n_periods=6, n_a=30, a_max=40.0, beta=0.96,
                                        wage=20.0, pension=2.0, disutility=0.5)
        eq = dcegm_steady_state(prob, firm; r_bounds=(0.06, 0.14), tol=1e-3, max_iter=30)
        @test eq isa DCEGMEquilibrium
        eq2 = _assert_roundtrip(eq)
        @test eq2.r ≈ eq.r atol=0
        @test eq2.K ≈ eq.K atol=0
        @test typeof(eq2.solution.M) === Array{Vector{Float64},3}
        @test sprint(report, eq2) == sprint(report, eq)

        Z = [firm.Z * (1 + 0.03 * 0.6^(n - 1)) for n in 1:6]
        tr = dcegm_mit(eq, Z)
        tr2 = dcegm_mit(eq2, Z)
        @test tr2.K ≈ tr.K atol=1e-10
        @test tr2.r ≈ tr.r atol=1e-10
        tr_rt = _assert_roundtrip(tr)
        @test tr_rt.method === :mit
        @test tr_rt.K == tr.K
    end
end

@testset "DSER-10 FirmSystem / KhanThomas MIT on reload" begin
    _suppress_warnings() do
        fs = khan_thomas_example(; n_k=8, n_eps=2)
        fs2 = _assert_roundtrip(fs)
        @test fs2 isa FirmSystem
        @test fs2.k_grid == fs.k_grid
        @test fs2.alpha == fs.alpha

        ss = khan_thomas_steady_state(fs; max_iter=12, tol=2e-3,
                                      vfi_tol=1e-4, vfi_max_iter=40)
        ss_from2 = khan_thomas_steady_state(fs2; max_iter=12, tol=2e-3,
                                           vfi_tol=1e-4, vfi_max_iter=40)
        @test ss_from2.K ≈ ss.K atol=1e-10
        @test ss_from2.Y ≈ ss.Y atol=1e-10
        ss2 = _assert_roundtrip(ss)
        @test ss2.K == ss.K
        @test ss2.method === ss.method
        report(ss2)

        Z = [ss.firm.Z * (1 + 0.02 * ss.firm.rho_z^(t - 1)) for t in 1:6]
        tr = khan_thomas_mit(ss, Z)
        tr2 = khan_thomas_mit(ss2, Z)
        @test tr2.Y ≈ tr.Y atol=1e-10
        @test tr2.K ≈ tr.K atol=1e-10
        tr_rt = _assert_roundtrip(tr)
        @test tr_rt.method === :mit
        @test tr_rt.Y == tr.Y
    end
end

@testset "DSER-10 IntermediarySystem / MIT on reload" begin
    _suppress_warnings() do
        sys = IntermediarySystem(; n_min=0.08, n_max=6.0, n_n=11,
                                 n_xi=2, rho_xi=0.55, sigma_xi=0.08,
                                 kappa=1.0, beta=0.99, sigma=0.94, lambda=0.20,
                                 zeta1=0.02, zeta2=2.0,
                                 R=1.01, rk=0.05, Z=0.25, alpha=0.33)
        @test sys.aggregation[1].second === _MEM._intermediary_agg_mass
        sys2 = _assert_roundtrip(sys)
        @test sys2.aggregation[1].second === _MEM._intermediary_agg_mass
        @test sys2.lambda == sys.lambda

        ss = intermediary_steady_state(sys; tol=2e-3, max_iter=12,
                                       pe_max_iter=80, pe_tol=1e-4)
        sol2 = solve(sys2; tol=2e-3, max_iter=12, pe_max_iter=80, pe_tol=1e-4)
        @test sol2 isa IntermediarySteadyState
        @test sol2.aggregates[:L] ≈ ss.aggregates[:L] atol=1e-8
        ss2 = _assert_roundtrip(ss)
        @test ss2.prices isa Dict{Symbol,Float64}
        @test ss2.aggregates[:L] == ss.aggregates[:L]
        report(ss2)

        pe = intermediary_pe(sys; R=1.01, rk=0.06, max_iter=80, tol=1e-5)
        pe2 = _assert_roundtrip(pe)
        @test pe2.V == pe.V
        @test pe2.prices[:rk] == pe.prices[:rk]

        Z = [ss.system.Z * (1 + 0.02 * 0.5^(t - 1)) for t in 1:6]
        tr = intermediary_mit(ss, Z; pe_max_iter=40, pe_tol=1e-4)
        tr2 = intermediary_mit(ss2, Z; pe_max_iter=40, pe_tol=1e-4)
        @test tr2.L ≈ tr.L atol=1e-8
        @test tr2.Y ≈ tr.Y atol=1e-8
        tr_rt = _assert_roundtrip(tr)
        @test tr_rt.method === tr.method
        @test tr_rt.L == tr.L
    end
end

# =============================================================================
# DSER-09 — OLG / continuous-time families (#767)
# =============================================================================

const _DSER09_TYPES = (
    "BlanchardOLG", "BlanchardOLGSteadyState", "BlanchardOLGSolution",
    "LifeCycleOLG", "LifeCycleSteadyState", "LifeCycleTransition",
    "CTPoissonIncome", "CTAiyagari", "CTSteadyState", "CTTransition",
    "CTTwoAsset", "CTTwoAssetSolution", "CTTwoAssetGE", "CTTwoAssetTransition",
)

function _assert_sparse_eq(A, B)
    @test A isa SparseMatrixCSC
    @test B isa SparseMatrixCSC
    @test A == B
    @test nnz(A) == nnz(B)
    @test A.colptr == B.colptr
    @test A.rowval == B.rowval
    @test A.nzval == B.nzval
    d = _MEM._ser_field(A)
    @test d isa AbstractDict
    @test d["__sparse__"] === true
    @test d["colptr"] == A.colptr
    @test _MEM._deser_field(d) == A
end

_dser09_det_income() = IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :income)

function _dser09_plot_lct(tr::LifeCycleTransition)
    vals = hcat(tr.K, tr.r, tr.w, tr.Y, tr.C)
    ir = _MEM._path_to_irf(vals, ("K", "r", "w", "Y", "C"), "Z")
    return plot_result(ir)
end

@testset "DSER-09 types registered" begin
    for name in _DSER09_TYPES
        @test haskey(_MEM._SERIALIZABLE_TYPES, name)
        @test string(nameof(_MEM._SERIALIZABLE_TYPES[name])) == name
    end
    if isdefined(_MEM, :_SERIALIZATION_EXCLUDED)
        for name in _DSER09_TYPES
            @test !haskey(_MEM._SERIALIZATION_EXCLUDED, name)
        end
    end
end

@testset "DSER-09 Blanchard OLG round-trip + blanchard_nk_spec" begin
    m = BlanchardOLG(; gamma=0.98, beta=0.96, alpha=0.36, delta=0.08, Z=1.0, b=0.05)
    m2 = _assert_roundtrip(m)
    @test m2 isa BlanchardOLG{Float64}
    @test m2.gamma == m.gamma && m2.b == m.b

    ss = blanchard_steady_state(m)
    ss2 = _assert_roundtrip(ss)
    @test sprint(report, ss2) == sprint(report, ss)

    sol = blanchard_solve(m, ss)
    sol2 = _assert_roundtrip(sol)
    @test sol2.eigenvalues == sol.eigenvalues
    @test sol2.M == sol.M
    @test sol2.policy_slope == sol.policy_slope
    @test plot_result(sol2) isa PlotOutput
    @test sprint(report, sol2.ss) == sprint(report, sol.ss)

    # Pure-IR Blanchard-NK Economy round-trips losslessly without closures.
    econ_m = blanchard_nk_spec(m; rho_z=0.9, sigma_z=0.01)
    @test econ_m isa Economy
    econ_m2 = _roundtrip(econ_m)
    @test econ_m2 isa Economy
    econ_from_m2 = blanchard_nk_spec(m2; rho_z=0.9, sigma_z=0.01)
    sol_spec = solve(econ_m)
    sol_spec2 = solve(econ_m2)
    sol_from_m2 = solve(econ_from_m2)
    @test sol_spec2 isa DSGESolution
    @test sol_spec2.G1 ≈ sol_spec.G1 atol=0
    @test sol_spec2.impact ≈ sol_spec.impact atol=0
    @test sol_from_m2.G1 ≈ sol_spec.G1 atol=0
    ir = irf(sol_spec, 8)
    ir2 = irf(sol_spec2, 8)
    @test ir2.values == ir.values
    @test plot_result(ir2) isa PlotOutput
end

@testset "DSER-09 LifeCycle OLG round-trip + direct solve" begin
    _suppress_warnings() do
        m = LifeCycleOLG(; J=16, J_retire=12, survival=0.995,
                         income=_dser09_det_income(), a_max=40.0, n_a=40,
                         beta=0.97, sigma=2.0, replacement=0.0, n_pop=0.0)
        m2 = _assert_roundtrip(m)
        @test m2.J == m.J && m2.grid.n_points == m.grid.n_points
        @test m2.income.states == m.income.states

        ss = solve(m; r_bounds=(-0.01, 0.15), tol=1e-4, max_iter=30)
        ss_from2 = solve(m2; r_bounds=(-0.01, 0.15), tol=1e-4, max_iter=30)
        @test ss isa LifeCycleSteadyState
        @test ss_from2.r ≈ ss.r atol=1e-12
        @test ss_from2.K ≈ ss.K atol=1e-12
        ss2 = _assert_roundtrip(ss)
        @test ss2.spec isa LifeCycleOLG
        @test ss2.dist == ss.dist
        @test sprint(report, ss2) == sprint(report, ss)
        @test plot_result(ss2) isa PlotOutput

        ir = irf(ss, 4; shock_size=0.01, persist=0.0)
        ir2 = irf(ss2, 4; shock_size=0.01, persist=0.0)
        @test ir2.values ≈ ir.values atol=1e-10

        tr = lifecycle_transition(m, 0.9 * ss.K; H=5, ss=ss, tol=1e-4, max_iter=20)
        tr2 = _assert_roundtrip(tr)
        @test tr2.K == tr.K
        @test tr2.ss.r == tr.ss.r
        @test _dser09_plot_lct(tr2) isa PlotOutput
    end
end

@testset "DSER-09 CT Aiyagari round-trip + sparse generator + direct solve" begin
    _suppress_warnings() do
        inc = CTPoissonIncome{Float64}([0.1, 0.2], [0.5, 0.5])
        inc2 = _assert_roundtrip(inc)
        @test inc2.z == inc.z && inc2.lambda == inc.lambda

        m = CTAiyagari(; I=40, a_max=15.0, sigma=2.0, rho=0.05, delta=0.05,
                       z=[0.1, 0.2], lambda=[0.5, 0.5])
        m2 = _assert_roundtrip(m)
        @test m2.I == m.I && m2.income.z == m.income.z

        ss = solve(m; tol=1e-4, max_iter=40)
        ss_from2 = solve(m2; tol=1e-4, max_iter=40)
        @test ss isa CTSteadyState
        @test ss_from2.r ≈ ss.r atol=1e-12
        @test ss_from2.K ≈ ss.K atol=1e-12
        ss2 = _assert_roundtrip(ss)
        _assert_sparse_eq(ss2.A, ss.A)
        @test sprint(report, ss2) == sprint(report, ss)
        @test plot_result(ss2) isa PlotOutput

        Z = [m.Z * (1 + 0.02 * 0.5^(n - 1)) for n in 1:8]
        tr = ct_mit_shock(m, ss, Z; dt=0.5, max_iter=40, tol=1e-4, damping=0.5)
        tr2 = _assert_roundtrip(tr)
        @test tr2.K == tr.K && tr2.r == tr.r
        @test plot_result(tr2) isa PlotOutput
        ir = irf(m, 4; ss=ss, shock_size=0.01, persist=0.0, dt=0.5, max_iter=30, tol=1e-3)
        ir2 = irf(m2, 4; ss=ss2, shock_size=0.01, persist=0.0, dt=0.5, max_iter=30, tol=1e-3)
        @test ir2.values ≈ ir.values atol=1e-8
    end
end

@testset "DSER-09 CT two-asset round-trip + JLD2 GE" begin
    _suppress_warnings() do
        m = CTTwoAsset(; Ib=8, Ia=8, a_max=4.0, b_max=3.0, rho=0.08, sigma=2.0,
                       r_a=0.05, r_b=0.02, chi=2.0)
        m2 = _assert_roundtrip(m)
        @test m2.Ib == m.Ib && m2.cost === m.cost
        @test m2.income.z == m.income.z

        pe = ct_two_asset_solve(m; tol=1e-5, max_iter=80, check_stationarity=false)
        pe2 = _assert_roundtrip(pe)
        _assert_sparse_eq(pe2.gen, pe.gen)
        @test pe2.V == pe.V && pe2.g == pe.g
        @test pe2.bdelta == pe.bdelta && pe2.adelta == pe.adelta
        @test sprint(report, pe2) == sprint(report, pe)
        @test plot_result(pe2) isa PlotOutput

        ge = solve(m; max_iter=2, tol=1.0, hjb_max_iter=20, hjb_tol=1e-4)
        ge_from2 = solve(m2; max_iter=2, tol=1.0, hjb_max_iter=20, hjb_tol=1e-4)
        @test ge isa CTTwoAssetGE
        @test ge_from2.K ≈ ge.K atol=1e-10
        @test ge_from2.r_a ≈ ge.r_a atol=1e-10
        ge2 = _assert_roundtrip(ge)
        _assert_sparse_eq(ge2.solution.gen, ge.solution.gen)
        @test ge2.solution isa CTTwoAssetSolution
        @test sprint(report, ge2) == sprint(report, ge)

        mktempdir() do d
            p = joinpath(d, "ct2ge.jld2")
            save_model(ge, p)
            ge_disk = load_model(p)
            @test ge_disk isa CTTwoAssetGE
            @test ge_disk.K == ge.K
            @test ge_disk.solution.B == ge.solution.B
            _assert_sparse_eq(ge_disk.solution.gen, ge.solution.gen)
        end

        Z = [m.Z * (1 + 0.02 * 0.5^(n - 1)) for n in 1:6]
        tr = ct_two_asset_mit(m, ge, Z; dt=0.5, max_iter=20, tol=1e-3,
                              relax_K=0.3, relax_rb=0.05)
        tr2 = _assert_roundtrip(tr)
        @test tr2.K == tr.K && tr2.r_a == tr.r_a
    end
end

# =============================================================================
# DSER-12 remainder — Presets/HA solve-equality, zero-eval security, fixtures (#770)
# =============================================================================

if !@isdefined(_DSER12_FAST)
    const _DSER12_FAST = get(ENV, "MACRO_FAST_TESTS", "") == "1"
end

const _DSER12_FIXTURE_DIR = joinpath((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end), "fixtures", "serialization", "v2")

_dser12_load_and_solve(p) = solve(load_model(p))
_dser12_load_and_ss(p) = steady_state(load_model(p))

function _dser12_patch_symexpr(container; kind=nothing, val=nothing)
    c = deepcopy(container)
    blocks = c["payload"]["ir"]["blocks"]
    blk = blocks isa AbstractDict ? blocks["data"][1] : blocks[1]
    eqs = blk["equations"]
    eq = eqs isa AbstractDict ? eqs["data"][1] : eqs[1]
    lhs = eq["lhs"]
    if kind !== nothing
        lhs["kind"] = kind
    end
    if val !== nothing
        lhs["val"] = val
    end
    return c
end

@testset "DSER-12 Presets, scale=:log & news-shock solve-equality after round-trip" begin
    rbc_log = @model Dser12RBCLog begin
        @parameters β=0.99 α=0.36 δ=0.025 ρ=0.9 σ=0.01
        @variables begin
            @var k > 0 scale=:log
            @var c > 0 scale=:log
            @var z
        end
        @shocks ε ~ Normal(0, σ)
        @equations begin
            :tfp   => z[t] = ρ * z[t - 1] + ε[t]
            :res   => k[t] = exp(z[t]) * k[t - 1]^α + (1 - δ) * k[t - 1] - c[t]
            :euler => 1 / c[t] = β * 𝔼[(1 / c[t + 1]) * (α * exp(z[t + 1]) * k[t]^(α - 1) + 1 - δ)]
        end
    end
    news_ar = @model Dser12News linear=true begin
        @parameters ρ=0.8 σ=0.01
        @variables y, a
        @shocks ε_news ~ Normal(0, σ)
        @equations begin
            :a_eq => a[t] = ρ * a[t - 1] + ε_news[t - 2]
            :y_eq => y[t] = a[t] + 0.5 * 𝔼[a[t + 1] | t - 1]
        end
    end
    models = [
        ("rbc", _dser04_rbc()),
        ("rbc_log", rbc_log),
        ("news_ar", news_ar),
        ("sw07", Presets.smets_wouters_2007(; include_observables=false)),
    ]
    rng = Xoshiro(770)
    for (nm, econ) in models
        @testset "$nm" begin
            econ2 = _roundtrip(econ)
            ce1 = econ.compiled
            ce2 = econ2.compiled
            y0 = steady_state(econ).values
            for _ in 1:5
                y = y0 .+ 0.005 .* randn(rng, length(ce1.endog))
                lag = y0 .+ 0.005 .* randn(rng, length(ce1.endog))
                lead = y0 .+ 0.005 .* randn(rng, length(ce1.endog))
                e = 0.005 .* randn(rng, length(ce1.exog))
                r1 = residual(ce1.kernel, y, lag, lead, e, ce1.param_values)
                r2 = residual(ce2.kernel, y, lag, lead, e, ce2.param_values)
                if all(isfinite, r1)
                    @test r2 == r1
                end
            end
            sol = solve(econ)
            sol2 = solve(econ2)
            @test sol2.G1 == sol.G1
            @test sol2.impact == sol.impact
            @test sol2.C_sol == sol.C_sol
            @test sol2.eu == sol.eu
            @test sol2.eigenvalues == sol.eigenvalues
            @test sol2.spec.steady_state == sol.spec.steady_state
            @test sprint(show, sol2) == sprint(show, sol)
        end
    end
end

@testset "DSER-12 RBC extras after spec round-trip" begin
    spec = _dser04_rbc()
    spec2 = _roundtrip(spec)
    for order in 2:3
        p1 = perturbation_solver(spec; order=order)
        p2 = perturbation_solver(spec2; order=order)
        @test p2.gx == p1.gx && p2.hx == p1.hx
    end
    ar1 = _dser04_ar1()
    ar1b = _roundtrip(ar1)
    t1 = collocation_solver(ar1; grid=:tensor, degree=5, verbose=false)
    t2 = collocation_solver(ar1b; grid=:tensor, degree=5, verbose=false)
    @test t2.coefficients == t1.coefficients
    pfi1 = pfi_solver(ar1; next_state=:linear, degree=4, max_iter=40, verbose=false)
    pfi2 = pfi_solver(ar1b; next_state=:linear, degree=4, max_iter=40, verbose=false)
    @test pfi2.coefficients == pfi1.coefficients
    rbc = _dser04_bellman_rbc()
    rbc2 = _roundtrip(rbc)
    v1 = _suppress_warnings() do
        vfi_solver(rbc; degree=2, n_grid=6, max_iter=80,
                   howard_steps=5, n_choice=9, verbose=false)
    end
    v2 = _suppress_warnings() do
        vfi_solver(rbc2; degree=2, n_grid=6, max_iter=80,
                   howard_steps=5, n_choice=9, verbose=false)
    end
    @test v2.coefficients == v1.coefficients
    shocks = zeros(20, 1); shocks[1, 1] = 1.0
    pf1 = _suppress_warnings() do
        solve(ar1; method=:perfect_foresight, n_periods=20, shock_path=shocks)
    end
    pf2 = _suppress_warnings() do
        solve(ar1b; method=:perfect_foresight, n_periods=20, shock_path=shocks)
    end
    @test pf1.converged && pf2.converged
    # Round-trip-vs-original solve agreement at solver precision: Newton abstol is
    # 1e-8, so 1e-10 over-constrains (ubuntu CI round-trip ulps hit 1.03e-10).
    @test pf2.path ≈ pf1.path atol=1e-6
    nk = @model Dser12OccBin linear=true begin
        @parameters rho=0.9 phi=1.5
        @variables y, i
        @shocks e ~ Normal(0, 1)
        @equations begin
            :y_eq => y[t] = rho * y[t - 1] + e[t]
            :i_eq => i[t] = phi * y[t]
        end
    end
    nk2 = _roundtrip(nk)
    cons = parse_constraint(:(i[t] >= 0), nk)
    shock_path = zeros(16, 1); shock_path[1, 1] = -2.0
    o1 = occbin_solve(nk, cons; shock_path=shock_path, n_periods=16)
    o2 = occbin_solve(nk2, parse_constraint(:(i[t] >= 0), nk2);
                      shock_path=shock_path, n_periods=16)
    @test o2.piecewise_path ≈ o1.piecewise_path atol=1e-8
end

@testset "DSER-12 HA sweep" begin
    _suppress_warnings() do
        spec = _dser07_huggett()
        spec2 = _nested_roundtrip(spec)
        ss = compute_steady_state(spec; max_iter=40, tol=1e-4, grid_check=:none)
        ss2 = compute_steady_state(spec2; max_iter=40, tol=1e-4, grid_check=:none)
        for method in (:ssj, :reiter)
            sol = if method === :ssj
                solve(spec; method=:ssj, ss=ss, T_horizon=12, n_reduced=4)
            else
                solve(spec; method=:reiter, ss=ss, n_reduced=4)
            end
            sol_b = if method === :ssj
                solve(spec2; method=:ssj, ss=ss2, T_horizon=12, n_reduced=4)
            else
                solve(spec2; method=:reiter, ss=ss2, n_reduced=4)
            end
            @test sol_b.linear_solution.G1 ≈ sol.linear_solution.G1 atol=1e-10
            @test irf(sol_b, 8).values == irf(sol, 8).values
        end
        ks = solve(spec; method=:krusell_smith, ss=ss, T_sim=40, T_burn=8, max_outer=1, seed=1)
        ks2 = _assert_roundtrip(ks)
        @test ks2.plm_coefficients == ks.plm_coefficients
        if !_DSER12_FAST
            spec_el = _MEM._endogenous_labor_example(; n_a=20, a_max=40.0)
            spec_el2 = _nested_roundtrip(spec_el)
            @test any(a -> a isa HouseholdSystem, values(spec_el2.agents))
            spec_w = load_ha_example(:krusell_smith; distribution=:winberry)
            spec_w2 = _nested_roundtrip(spec_w)
            @test first(values(spec_w2.agents)).distribution === :winberry
        end
    end
end

@testset "DSER-12 zero-invokelatest same-world-age load & parallel solve" begin
    econ = _dser04_ar1()
    ss_ref = steady_state(econ)
    mktempdir() do d
        p = joinpath(d, "ar1.jld2")
        save_model(econ, p)
        sol = _dser12_load_and_solve(p)
        @test sol isa DSGESolution
        @test is_determined(sol)
        ss = _dser12_load_and_ss(p)
        @test ss.values == ss_ref.values
        results = Vector{Any}(undef, 2)
        # JLD2 mmap is not thread-safe on one file; load sequentially, solve in parallel.
        econs = [load_model(p) for _ in 1:2]
        Threads.@threads for i in 1:2
            results[i] = solve(econs[i])
        end
        @test results[1].G1 == results[2].G1
        @test results[1].impact == results[2].impact
    end
end

@testset "DSER-12 malicious SymExpr payload rejected at deserialization" begin
    econ = _dser04_ar1()
    c0 = _MEM._build_container(econ)
    # Invalid SymExpr kind
    c_bad_kind = _dser12_patch_symexpr(c0; kind=:evil_node)
    @test_throws SerializationError _MEM._reconstruct_from_container(c_bad_kind)
    # Disallowed call operators
    for bad_op in (:eval, :ccall, :include, :run)
        c_bad_op = _dser12_patch_symexpr(c0; kind=:call, val=bad_op)
        @test_throws SerializationError _MEM._reconstruct_from_container(c_bad_op)
    end
end

@testset "DSER-12 committed v2 fixtures" begin
    rbc_path = joinpath(_DSER12_FIXTURE_DIR, "dsge_rbc.jld2")
    hh_path = joinpath(_DSER12_FIXTURE_DIR, "ha_ks.jld2")
    @test isfile(rbc_path) && isfile(hh_path)
    sol = load_model(rbc_path)
    @test sol isa DSGESolution
    @test sol.eu == [1, 1]
    @test sol.G1[1, 1] ≈ 0.9652763987036223 atol=1e-8
    @test sol.G1[3, 3] ≈ 0.9 atol=1e-12
    @test sol.impact[3, 1] ≈ 0.03 atol=1e-12
    @test sol.spec.steady_state[1] ≈ 37.98925353815139 atol=1e-6
    sol2 = solve(sol.spec)
    @test sol2.G1 ≈ sol.G1 atol=1e-8
    hh = load_model(hh_path)
    @test hh isa HouseholdSystem
    @test hh.model === :huggett
    @test hh.individual.beta == 0.99322
    @test hh.grid.n_points == [20]
end

@testset "DSER-12 ABCDSystem round-trip (#909)" begin
    sol = solve(_dser04_rbc(); method=:gensys)
    sys = to_abcd(sol)
    @test sys isa ABCDSystem
    @test haskey(_MEM._SERIALIZABLE_TYPES, "ABCDSystem")
    @test _from_serializable_is_generic(ABCDSystem)
    sys2 = _cover(sys)
    @test irf(sys2, 10).values == irf(sys, 10).values

    sys0 = ABCDSystem(zeros(0, 0), zeros(0, 1), ones(1, 0), [1.0;;])
    @test sys0 isa ABCDSystem{Float64}
    sys0_2 = _assert_roundtrip(sys0)
    @test nstates(sys0_2) == 0

    mktempdir() do d
        p = joinpath(d, "abcd.jld2")
        save_model(sys, p)
        sys3 = load_model(p)
        @test sys3 isa ABCDSystem
        @test sys3.A == sys.A && sys3.D == sys.D
        _assert_report_equal(sys, sys3)
    end
end

@testset "DSER-12 InvertibilityResult & InnovationsRepresentation round-trip (#910, #911)" begin
    sys_sq = ABCDSystem([0.5;;], [1.0;;], [0.2;;], [1.0;;])
    inv_sq = check_invertibility(sys_sq)
    @test inv_sq isa InvertibilityResult
    @test !isempty(inv_sq.var_lag_matrices)
    @test haskey(_MEM._SERIALIZABLE_TYPES, "InvertibilityResult")
    @test _from_serializable_is_generic(InvertibilityResult)
    inv_sq2 = _cover(inv_sq)
    @test inv_sq2.invertible == inv_sq.invertible
    @test inv_sq2.var_lag_matrices == inv_sq.var_lag_matrices

    sys_tall = ABCDSystem([0.5;;], [1.0;;], [1.0; 0.3;;], [1.0; 0.0;;])
    inv_tall = check_invertibility(sys_tall)
    @test inv_tall isa InvertibilityResult
    @test isempty(inv_tall.var_lag_matrices)
    inv_tall2 = _assert_roundtrip(inv_tall)
    _assert_report_equal(inv_tall, inv_tall2)

    sys_nf = ABCDSystem([0.5;;], [1.0;;], [2.0;;], [1.0;;])
    innov = innovations_representation(sys_nf)
    @test innov isa InnovationsRepresentation
    @test haskey(_MEM._SERIALIZABLE_TYPES, "InnovationsRepresentation")
    @test _from_serializable_is_generic(InnovationsRepresentation)
    innov2 = _cover(innov)
    @test innov2.K == innov.K && innov2.Sigma_u == innov.Sigma_u
    mktempdir() do d
        p = joinpath(d, "innov.jld2")
        save_model(innov, p)
        innov3 = load_model(p)
        @test innov3 isa InnovationsRepresentation
        @test innov3.K == innov.K
        _assert_report_equal(innov, innov3)
    end
end

@testset "DSER-12 Wave-4 ABCD diagnostics round-trip (#912, #913)" begin
    sys_w4 = ABCDSystem([0.5;;], [1.0;;], [2.0;;], [1.0;;])
    rec = shock_recoverability(sys_w4)
    @test rec isa ShockRecoverabilityResult
    @test haskey(_MEM._SERIALIZABLE_TYPES, "ShockRecoverabilityResult")
    @test _from_serializable_is_generic(ShockRecoverabilityResult)
    rec2 = _cover(rec)
    @test rec2.r2_contemp == rec.r2_contemp && rec2.is_invertible == rec.is_invertible

    audit = compare_dsge_svar_irf(sys_w4, 2, 8)
    @test audit isa DSGEVARIRFAudit
    @test haskey(_MEM._SERIALIZABLE_TYPES, "DSGEVARIRFAudit")
    @test _from_serializable_is_generic(DSGEVARIRFAudit)
    audit2 = _cover(audit)
    @test audit2.p == audit.p && audit2.total_rmse == audit.total_rmse

    sys_obs = ABCDSystem(
        [0.5 0.0; 0.0 0.3],
        [1.0 0.0; 0.0 1.0],
        [1.0 0.0; 2.0 0.5; 0.0 1.0],
        [1.0 0.0; 0.0 1.0; 0.5 0.5];
        obs_names=["y1", "y2", "y3"],
        shock_names=["e1", "e2"],
    )
    obs_sr = search_invertible_observables(sys_obs, 2)
    @test obs_sr isa ObservableSearchResult
    @test haskey(_MEM._SERIALIZABLE_TYPES, "ObservableSearchResult")
    @test _from_serializable_is_generic(ObservableSearchResult)
    obs_sr2 = _cover(obs_sr)
    @test obs_sr2.is_invertible == obs_sr.is_invertible && obs_sr2.observables == obs_sr.observables

    mktempdir() do d
        for (nm, obj) in (("rec.jld2", rec), ("audit.jld2", audit), ("obs_sr.jld2", obs_sr))
            p = joinpath(d, nm)
            save_model(obj, p)
            loaded = load_model(p)
            @test typeof(loaded).name === typeof(obj).name
            _assert_report_equal(obj, loaded)
        end
    end
end

@testset "DSER-12 Wave-5 DSGE-VAR round-trip (#914)" begin
    nk_w5 = @model Dser12NKW5 linear=true begin
        @parameters begin
            beta = 0.99
            kappa = 0.15
            psi1 = 1.5
            psi2 = 0.125
            rho_r = 0.75
            rho_d = 0.80
            rho_pi = 0.50
            sigma_r = 0.01
            sigma_d = 0.02
            sigma_pi = 0.01
        end
        @variables y, pi, r, xd, xpi
        @shocks begin
            e_r ~ Normal(0, 1)
            e_d ~ Normal(0, 1)
            e_pi ~ Normal(0, 1)
        end
        @equations begin
            :is   => y[t] = 𝔼[y[t + 1]] - (r[t] - 𝔼[pi[t + 1]]) + xd[t]
            :nkpc => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * y[t] + xpi[t]
            :tr   => r[t] = rho_r * r[t - 1] + (1 - rho_r) * (psi1 * pi[t] + psi2 * y[t]) + sigma_r * e_r[t]
            :xd   => xd[t] = rho_d * xd[t - 1] + sigma_d * e_d[t]
            :xpi  => xpi[t] = rho_pi * xpi[t - 1] + sigma_pi * e_pi[t]
        end
    end
    sol_w5 = solve(nk_w5)
    obs_w5 = [:y, :pi, :r]
    Y_w5 = simulate(sol_w5, 120; seed=914)[:, 1:3]

    dvar_prior = dsge_var_prior(sol_w5, 1, 1.5, 119; observables=obs_w5)
    @test dvar_prior isa DSGEVARPrior
    @test haskey(_MEM._SERIALIZABLE_TYPES, "DSGEVARPrior")
    @test _from_serializable_is_generic(DSGEVARPrior)
    dvar_prior2 = _cover(dvar_prior)
    @test dvar_prior2.Phi_star == dvar_prior.Phi_star
    @test dvar_prior2.Sigma_u_star == dvar_prior.Sigma_u_star

    dvar_prof = select_dsge_var_lambda(sol_w5, Y_w5, 1; observables=obs_w5,
                                       lambda_grid=[0.5, 1.5, 5.0, Inf], refine=false)
    @test dvar_prof isa DSGEVARLambdaProfile
    @test haskey(_MEM._SERIALIZABLE_TYPES, "DSGEVARLambdaProfile")
    @test _from_serializable_is_generic(DSGEVARLambdaProfile)
    dvar_prof2 = _cover(dvar_prof)
    @test dvar_prof2.lambda_hat == dvar_prof.lambda_hat
    @test dvar_prof2.log_marginal_likelihoods == dvar_prof.log_marginal_likelihoods

    dvar_direct = estimate_dsge_var(sol_w5, Y_w5, 1; lambda=1.5, observables=obs_w5,
                                    n_draws=30, seed=914)
    @test dvar_direct isa DSGEVARPosterior
    @test haskey(_MEM._SERIALIZABLE_TYPES, "DSGEVARPosterior")
    @test _from_serializable_is_generic(DSGEVARPosterior)
    dvar_direct2 = _cover(dvar_direct)
    @test dvar_direct2.B_draws == dvar_direct.B_draws
    @test dvar_direct2.B0_draws == dvar_direct.B0_draws
    @test dvar_direct2.log_marginal_likelihood == dvar_direct.log_marginal_likelihood

    priors_w5 = Dict{Symbol,Distribution}(
        :psi1 => Uniform(1.15, 2.50),
        :rho_r => Beta(4.0, 4.0),
    )
    dvar_rwmh = estimate_dsge_var(nk_w5, Y_w5, 1; priors=priors_w5, lambda=1.5,
                                  method=:rwmh, observables=obs_w5,
                                  n_draws=30, burnin=15, step_scale=0.05, seed=915)
    @test dvar_rwmh isa DSGEVARPosterior
    dvar_rwmh2 = _cover(dvar_rwmh)
    @test dvar_rwmh2.theta_draws == dvar_rwmh.theta_draws
    @test dvar_rwmh2.B_draws == dvar_rwmh.B_draws
    @test dvar_rwmh2.B0_draws == dvar_rwmh.B0_draws

    mktempdir() do d
        for (nm, obj) in (("dvar_prior.jld2", dvar_prior),
                          ("dvar_prof.jld2", dvar_prof),
                          ("dvar_direct.jld2", dvar_direct),
                          ("dvar_rwmh.jld2", dvar_rwmh))
            p = joinpath(d, nm)
            save_model(obj, p)
            loaded = load_model(p)
            @test typeof(loaded).name === typeof(obj).name
            _assert_report_equal(obj, loaded)
        end
    end
end

@testset "BayesianDSGE multi-chain n_chains round-trip & v2 schema (#948, #993)" begin
    spec_mc = @model Dser12MultiChain linear=true begin
        @parameters rho=0.7 sig=0.05
        @variables y
        @shocks eps ~ Normal(0, 1)
        @equations begin
            :ar1 => y[t] = rho * y[t - 1] + sig * eps[t]
        end
    end
    Y_mc = simulate(solve(spec_mc), 30; seed=94820)
    res_mc = _suppress_warnings() do
        estimate_dsge_bayes(spec_mc, Y_mc, Dict(:rho => 0.7);
            priors=Dict(:rho => Beta(6, 2)), observables=[:y],
            measurement_error=[0.02], method=:rwmh,
            n_draws=40, burnin=15, n_chains=2, seed=94821)
    end
    @test res_mc.n_chains == 2
    res_mc2 = _cover(res_mc)
    @test res_mc2.n_chains == 2
    @test res_mc2.theta_draws == res_mc.theta_draws
    @test mcmc_diagnostics(res_mc2).rhat == mcmc_diagnostics(res_mc).rhat

    # v2 schema requires "n_chains" (no v1 missing-key fallback)
    payload = _MEM._to_serializable(res_mc)
    delete!(payload, "n_chains")
    @test_throws _MEM.SerializationError _MEM._from_serializable(BayesianDSGE, payload, 2)
end

@testset "DSL-05 v2.0 IR / ObservationModel / PriorSpec / EstimationProblem / RI / AgentBlock JLD2 round-trip" begin
    # 1. Information channels & @information @model round-trip
    for ch in (
        FullInformation(),
        Shannon(; capacity=1.5, units=:bits),
        StickyInformation(0.25),
        CognitiveDiscounting(0.85),
        NoisyChannel(; precision=4.0),
    )
        ch2 = _assert_roundtrip(ch)
        @test typeof(ch2) === typeof(ch)
    end

    # RI Presets: Sims (2003) single-channel & Mackowiak-Wiederholt (2009) multi-block
    sims = Presets.sims_2003(; capacity=1.5)
    sims2 = _roundtrip(sims)
    sol_sims1 = solve(sims)
    sol_sims2 = solve(sims2)
    @test sol_sims1 isa SimsKalmanSolution
    @test sol_sims2.K_gain ≈ sol_sims1.K_gain atol=1e-12
    @test sol_sims2.Omega_benefit ≈ sol_sims1.Omega_benefit atol=1e-12
    sol_sims_rt = _roundtrip(sol_sims1)
    @test sol_sims_rt isa SimsKalmanSolution
    @test sol_sims_rt.K_gain == sol_sims1.K_gain

    # DynamicRISolution (Afrouzi-Yang transition) round-trip
    dyn_ri = solve_ri_transition(sol_sims1.problem, 2.0 .* sol_sims1.Sigma_prior; n_periods=8)
    @test dyn_ri isa DynamicRISolution
    dyn_ri_rt = _roundtrip(dyn_ri)
    @test dyn_ri_rt isa DynamicRISolution
    @test dyn_ri_rt.K_path == dyn_ri.K_path

    mw = Presets.mackowiak_wiederholt_2009(; capacity=2.0)
    mw2 = _roundtrip(mw)
    sol_mw1 = solve(mw)
    sol_mw2 = solve(mw2)
    @test sol_mw1 isa MultiBlockRISolution
    @test sol_mw2.block_capacities ≈ sol_mw1.block_capacities atol=1e-10
    sol_mw_rt = _roundtrip(sol_mw1)
    @test sol_mw_rt isa MultiBlockRISolution
    @test sol_mw_rt.block_capacities == sol_mw1.block_capacities

    # StickyInformation & CognitiveDiscounting @model round-trip
    sticky_nk = @model Dsl05StickyNK linear=true begin
        @parameters β=0.99 κ=0.15 φ=1.5 ρ=0.8 σ=0.01
        @variables y, π_v, i_v, a
        @shocks ε ~ Normal(0, σ)
        @information :firms => StickyInformation(0.3)
        @equations begin
            :is   => y[t] = 𝔼[y[t + 1]] - (i_v[t] - 𝔼[π_v[t + 1]]) + a[t]
            :nkpc => π_v[t] = β * 𝔼[π_v[t + 1] | :firms] + κ * y[t]
            :tr   => i_v[t] = φ * π_v[t]
            :tfp  => a[t] = ρ * a[t - 1] + ε[t]
        end
    end
    sticky_nk2 = _roundtrip(sticky_nk)
    @test solve(sticky_nk2).G1 == solve(sticky_nk).G1

    cog_nk = @model Dsl05CogNK linear=true begin
        @parameters β=0.99 κ=0.15 φ=1.5 ρ=0.8 σ=0.01
        @variables y, π_v, i_v, a
        @shocks ε ~ Normal(0, σ)
        @information :hh => CognitiveDiscounting(0.85)
        @equations begin
            :is   => y[t] = 𝔼[y[t + 1] | :hh] - (i_v[t] - 𝔼[π_v[t + 1] | :hh]) + a[t]
            :nkpc => π_v[t] = β * 𝔼[π_v[t + 1]] + κ * y[t]
            :tr   => i_v[t] = φ * π_v[t]
            :tfp  => a[t] = ρ * a[t - 1] + ε[t]
        end
    end
    cog_nk2 = _roundtrip(cog_nk)
    @test solve(cog_nk2).G1 == solve(cog_nk).G1

    # 2. @observe (ObservationModel), @priors (PriorSpec + JointPrior), EstimationProblem
    obs = @observe Dsl05Obs begin
        @parameters begin
            mu_y = 0.1
            sigma_me = 0.02
        end
        y_obs[t] ~ y[t] + mu_y + Normal(0, sigma_me)
    end
    obs2 = _roundtrip(obs)
    @test obs2 isa ObservationModel
    @test obs2.name === obs.name
    @test length(obs2.equations) == length(obs.equations)
    @test length(obs2.params) == length(obs.params)

    Sigma_p = [0.04 0.01; 0.01 0.04]
    pri = @priors begin
        ρ ~ BetaMS(0.8, 0.1) in (0.05, 0.99)
        (σ, sigma_me) ~ MvNormal([0.02, 0.02], Sigma_p) in (1e-4, 1.0)
    end
    pri2 = _roundtrip(pri)
    @test pri2 isa PriorSpec
    @test pri2.param_names == pri.param_names
    @test length(pri2.joints) == 1
    @test logprior(pri2, [0.8, 0.02, 0.02]) ≈ logprior(pri, [0.8, 0.02, 0.02]) atol=1e-12

    ar1 = _dser04_ar1()
    Y_ep = simulate(solve(ar1), 25; rng=Xoshiro(1001))
    ep = EstimationProblem(ar1, obs, Y_ep; priors=pri)
    mktempdir() do d
        p = joinpath(d, "est_prob.jld2")
        save_model(ep, p)
        ep2 = load_model(p)
        @test ep2 isa EstimationProblem
        @test ep2.param_names == ep.param_names
        @test ep2.data == ep.data
        @test ep2.theta0 == ep.theta0
        @test logprior(ep2.priors, [0.8, 0.02, 0.02]) ≈ logprior(ep.priors, [0.8, 0.02, 0.02]) atol=1e-12
    end

    # 3. EconomySteadyState, AgentBlock presets, MultiBlockSteadyState, SSJEconomySolution, EconomyTransition
    ss_ar = steady_state(ar1)
    ss_ar2 = _roundtrip(ss_ar)
    @test ss_ar2 isa EconomySteadyState
    @test ss_ar2.values == ss_ar.values

    for preset_econ in (
        Presets.huggett(; n_a=20, a_max=6.0),
        Presets.continuous_aiyagari(; I=20, a_max=10.0),
        Presets.lifecycle_olg(; J=8, J_retire=6, n_a=15, a_max=20.0),
        Presets.dcegm_retirement(; n_a=15, n_periods=4),
        Presets.khan_thomas(; n_k=8, n_eps=2),
        Presets.bewley_banks(; n_n=9, n_xi=2),
    )
        e_rt = _roundtrip(preset_econ)
        @test e_rt isa Economy
        @test e_rt.name === preset_econ.name
        @test length(e_rt.blocks) == length(preset_econ.blocks)
    end

    _suppress_warnings() do
        hug_e = Presets.huggett(; n_a=25, a_max=6.0)
        mb_ss = steady_state(hug_e; tol=1e-3, max_iter=30)
        @test mb_ss isa MultiBlockSteadyState
        mb_ss2 = _roundtrip(mb_ss)
        @test mb_ss2 isa MultiBlockSteadyState
        @test mb_ss2.prices == mb_ss.prices
        @test mb_ss2.aggregates == mb_ss.aggregates

        ssj_sol = solve(hug_e; ss=mb_ss, T_horizon=10, n_reduced=4)
        @test ssj_sol isa SSJEconomySolution
        ssj_sol2 = _roundtrip(ssj_sol)
        @test ssj_sol2 isa SSJEconomySolution
        @test ssj_sol2.G1 == ssj_sol.G1
        @test ssj_sol2.H_U == ssj_sol.H_U

        tr_e = transition(hug_e, [1.0 + 0.01 * 0.5^(t - 1) for t in 1:6]; ss=mb_ss)
        @test tr_e isa EconomyTransition
        tr_e2 = _roundtrip(tr_e)
        @test tr_e2 isa EconomyTransition
        @test tr_e2.paths == tr_e.paths
    end

    # 4. :bayes RIEstimationResult (with draws & manifest) JLD2 round-trip
    _suppress_warnings() do
        prob_ri = RationalInattentionProblem([0.8;;], [0.05;;], [1.0;;];
                                             capacity=1.0, beta=0.99, units=:bits)
        sol_ri = solve_ri_kalman(prob_ri)
        sim_ri = simulate(sol_ri, 25; seed=1002)
        Y_ri = hcat(sim_ri.states, sim_ri.actions)
        res_ri = estimate_ri(prob_ri, Y_ri; method=:bayes, estimate_param=:capacity,
                             priors=Dict("capacity" => Gamma(2.0, 0.5)),
                             n_draws=20, burnin=10, seed=1003)
        @test res_ri isa RIEstimationResult
        @test res_ri.draws !== nothing && res_ri.manifest !== nothing
        mktempdir() do d
            p = joinpath(d, "ri_bayes.jld2")
            save_model(res_ri, p)
            res_ri2 = load_model(p)
            @test res_ri2 isa RIEstimationResult
            @test res_ri2.params == res_ri.params
            @test res_ri2.draws == res_ri.draws
            @test res_ri2.manifest !== nothing
        end
    end
end

@testset "DSL-05 static zero Core.eval & zero Base.invokelatest audit" begin
    src_root = joinpath(dirname((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end)), "src")
    hits = String[]
    for sub in ("structural", joinpath("core", "serial"))
        dir = joinpath(src_root, sub)
        for (root, _, files) in walkdir(dir)
            for fn in files
                endswith(fn, ".jl") || continue
                path = joinpath(root, fn)
                in_doc = false
                for (ln, raw) in enumerate(eachline(path))
                    s = strip(raw)
                    # Toggle triple-quoted docstring blocks
                    n_tq = length(collect(eachmatch(r"\"\"\"", s)))
                    if isodd(n_tq)
                        in_doc = !in_doc
                        continue
                    end
                    in_doc && continue
                    startswith(s, "#") && continue
                    code = split(s, "#"; limit=2)[1]
                    if occursin("Core.eval", code) || occursin("Base.invokelatest", code)
                        push!(hits, "$(relpath(path, src_root)):$ln: $code")
                    end
                end
            end
        end
    end
    @test isempty(hits)
end
