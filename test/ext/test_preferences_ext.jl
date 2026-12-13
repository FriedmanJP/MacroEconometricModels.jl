# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Downstream GPL-3.0 LocalPreferences.toml & extension-load contract (TEST-05 #1022).
# Verifies that resolving optional weakdeps (NonlinearSolve, LinearSolve, JuMP, Ipopt,
# PATHSolver, XLSX, ZipFile, KLU, ParU_jll) with `LocalPreferences.toml` pins
# `LoadMKL_JLL = false` and `FFTW.provider = "fftw"`, loads all 5 package extensions,
# and preserves exact numerical parity with the built-in `:native` core solvers.

using Test
using MacroEconometricModels
using LinearAlgebra
import Distributed
import FFTW
import LinearSolve
import NonlinearSolve
import KLU
import ParU_jll
import JuMP
import Ipopt
import PATHSolver
import XLSX
import ZipFile

@testset "Downstream Preferences & Extension Activation Contract (#1022)" begin
    @testset "LocalPreferences.toml pins GPL-compatible FFTW and blocks MKL_jll" begin
        @test FFTW.fftw_provider == "fftw"
        @test LinearSolve.Preferences.load_preference(LinearSolve, "LoadMKL_JLL", nothing) === false
        @test !LinearSolve.usemkl
        @test !any(k -> k.name == "MKL_jll", keys(Base.loaded_modules))
    end

    @testset "All 6 package extensions load cleanly" begin
        for ext_sym in (
            :MacroEconometricModelsDistributedExt,
            :MacroEconometricModelsIpoptExt,
            :MacroEconometricModelsPATHExt,
            :MacroEconometricModelsNonlinearSolveExt,
            :MacroEconometricModelsXLSXExt,
            :MacroEconometricModelsZipFileExt,
        )
            @test Base.get_extension(MacroEconometricModels, ext_sym) !== nothing
        end
        @test MacroEconometricModels._distributed_available()
        @test MacroEconometricModels._ipopt_available()
        @test MacroEconometricModels._path_available()
        @test MacroEconometricModels._nonlinearsolve_available()
    end

    @testset "NonlinearSolve + LinearSolve (QR / KLU) parity vs :native on nonlinear RBC" begin
        econ = @model PrefExtRBC begin
            @parameters α = 0.36 β = 0.99 δ = 0.025 ρ = 0.95 σ = 0.01
            @variables k, c, z
            @shocks ε
            @equations begin
                z[t] = ρ * z[t - 1] + σ * ε[t]
                k[t] = exp(z[t]) * k[t - 1]^α + (1 - δ) * k[t - 1] - c[t]
                1 / c[t] = β * (1 / c[t + 1]) * (α * exp(z[t + 1]) * k[t]^(α - 1) + 1 - δ)
            end
        end

        ss_nat = steady_state(econ)
        ss_qr = steady_state(econ;
            algorithm=NonlinearSolve.TrustRegion(;
                linsolve=LinearSolve.QRFactorization(LinearAlgebra.ColumnNorm())))
        ss_klu = steady_state(econ; solver=:nonlinearsolve)
        @test ss_qr.values ≈ ss_nat.values rtol=1e-7
        @test ss_klu.values ≈ ss_nat.values rtol=1e-7

        shocks = zeros(40, 1)
        shocks[1, 1] = 1.0
        pf_nat = solve(ss_nat; method=:perfect_foresight, n_periods=40, shock_path=shocks)
        pf_klu = solve(ss_nat; method=:perfect_foresight, n_periods=40, shock_path=shocks,
                       algorithm=NonlinearSolve.NewtonRaphson(;
                           linsolve=LinearSolve.KLUFactorization()))
        @test pf_nat.converged
        @test pf_klu.converged
        @test pf_klu.path ≈ pf_nat.path rtol=1e-6 atol=1e-8
    end
end
