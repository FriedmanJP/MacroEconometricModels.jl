# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# T148 / #247 & INFRA-05 / #1012 — central tolerance constants + Float32/Float64 solver wiring
using Test
using MacroEconometricModels
using Random

const _TOL_MEM = MacroEconometricModels

@testset "T148 & INFRA-05: central tolerance constants & precision-generic solvers" begin
    # --- Constants: Float64 pinned to the historical 1e-8; others eps-derived ---
    @test default_abstol(Float64) == 1e-8
    @test default_abstol() == 1e-8
    @test default_abstol(1.0) == 1e-8                       # value dispatch
    @test default_abstol(Int) == 1e-8                       # integer dispatch -> float(Int)
    @test default_abstol(Float32) == sqrt(eps(Float32))
    @test default_abstol(1.0f0) == sqrt(eps(Float32))
    @test default_abstol(Float16) == sqrt(eps(Float16))     # eps-genericity, no eps(Float64) hardcode
    @test default_abstol(Float32) > default_abstol(Float64) # lower precision loosens

    @test default_reltol(Float64) == sqrt(eps(Float64))
    @test default_reltol() == sqrt(eps(Float64))
    @test default_reltol(0.5) == sqrt(eps(Float64))         # Float64 value dispatch
    @test default_reltol(Int) == sqrt(eps(Float64))
    @test default_reltol(Float32) == sqrt(eps(Float32))
    @test default_reltol(0.5f0) == sqrt(eps(Float32))       # Float32 value dispatch
    @test default_reltol(Float32) > default_reltol(Float64)

    # --- Core math kernels converge cleanly under both Float64 and Float32 ---
    @testset "Core math kernels (Float64 & Float32)" begin
        function f_nl!(F, x)
            F[1] = x[1]^2 + x[2] - 2
            F[2] = x[1] + x[2]^2 - 2
        end
        for T in (Float64, Float32)
            r_nl = _TOL_MEM._solve_nonlinear_dogleg(f_nl!, T[2.0, 2.0])
            @test r_nl.converged
            @test r_nl.u isa Vector{T}
            @test isapprox(r_nl.u, T[1.0, 1.0]; atol=T(1e-3))

            r_opt = _TOL_MEM._minimize_unconstrained(
                x -> (x[1] - T(1.5))^2 + (x[2] + T(2.0))^2, T[0.0, 0.0]; method=:lbfgs)
            @test r_opt.converged
            @test r_opt.minimizer isa Vector{T}
            @test isapprox(r_opt.minimizer, T[1.5, -2.0]; atol=T(1e-3))

            r_nm = _TOL_MEM._minimize_unconstrained(
                x -> (x[1] - T(1.0))^2 + (x[2] - T(2.0))^2, T[0.0, 0.0]; method=:nelder_mead)
            @test r_nm.converged
            @test isapprox(r_nm.minimizer, T[1.0, 2.0]; atol=T(1e-2))

            r_1d = _TOL_MEM._minimize_1d(x -> (x - T(0.3))^2, T(-1.0), T(1.0))
            @test r_1d.converged
            @test r_1d.minimizer isa T
            @test isapprox(r_1d.minimizer, T(0.3); atol=T(1e-3))
        end
    end

    # --- Estimators converge cleanly on Float32 & Float64 with default tolerances ---
    @testset "Estimators (Float64 & Float32)" begin
        rng = Xoshiro(20260401)
        n = 120
        X64 = hcat(ones(n), randn(rng, n, 2))
        y_lin64 = 1.0 .+ 1.5 .* X64[:, 2] .- 0.8 .* X64[:, 3] .+ 0.3 .* randn(rng, n)
        p_bin = 1.0 ./ (1.0 .+ exp.(-(0.2 .+ 1.0 .* X64[:, 2] .- 0.6 .* X64[:, 3])))
        y_bin64 = Float64.(rand(rng, n) .< p_bin)

        for T in (Float64, Float32)
            XT = Matrix{T}(X64)
            ml = estimate_logit(Vector{T}(y_bin64), XT)
            @test ml.converged
            @test eltype(ml.beta) === T

            mr = estimate_robust(Vector{T}(y_lin64), XT)
            @test mr.converged
            @test eltype(mr.beta) === T

            dataT = hcat(Vector{T}(y_lin64), XT)
            gmm_fn(theta, d) = d[:, 2:end] .* (d[:, 1] .- d[:, 2:end] * theta)
            mg = estimate_gmm(gmm_fn, zeros(T, 3), dataT; weighting=:two_step, hac=false)
            @test mg.converged
            @test eltype(mg.theta) === T

            A0 = T[10 20; 30 40]
            r_ras = ras(A0, T[35, 75], T[45, 65])
            @test r_ras.converged
            @test eltype(r_ras.X) === T
        end
    end

    # --- perfect_foresight exposes an abstol gate wired to the solver ---
    spec = @model TolTestAR1 begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + σ * ε[t]
        end
    end
    spec = compute_steady_state(spec)
    T_periods = 50
    shocks = zeros(T_periods, 1); shocks[1, 1] = 1.0

    pf_default  = solve(spec; method=:perfect_foresight, n_periods=T_periods, shock_path=shocks)
    pf_explicit = solve(spec; method=:perfect_foresight, n_periods=T_periods, shock_path=shocks, abstol=1e-8)
    pf_loose    = solve(spec; method=:perfect_foresight, n_periods=T_periods, shock_path=shocks, abstol=1e-1)
    @test pf_default.converged
    @test pf_loose.converged
    # Wiring the default through default_abstol(Float64) is byte-identical to the literal 1e-8.
    @test pf_default.path == pf_explicit.path

    # A sub-roundoff abstol on a nonlinear model proves the kwarg genuinely
    # reaches the solver's convergence test (a linear AR(1) can hit exact 0.0
    # in 1 step under exact TapeKernel AD + Block-Thomas, whereas a nonlinear
    # step cannot satisfy abstol=1e-30 in max_iter=1).
    spec_nl = @model TolTestNL begin
        @parameters ρ = 0.9 σ = 1.0
        @variables y
        @shocks ε
        @equations begin
            y[t] = ρ * y[t-1] + 0.05 * y[t]^2 + σ * ε[t]
        end
        @steady_state begin
            y = 0.0
        end
    end
    spec_nl = compute_steady_state(spec_nl)
    pf_tight = solve(spec_nl; method=:perfect_foresight, n_periods=T_periods, shock_path=shocks,
                     abstol=1e-30, max_iter=1)
    @test !pf_tight.converged
end
