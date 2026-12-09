# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra

@testset "Impact scenario API" begin
    io = load_example(:wiot)
    L = leontief_inverse(io)

    # Unit final-demand shock to Agriculture → column 1 of L.
    r = io_impact(io, [1.0, 0.0]; kind=:output)
    @test r isa ImpactResult{Float64} && r isa AbstractIOResult
    @test r.by_sector ≈ L[:, 1] atol=1e-10
    @test r.total ≈ sum(L[:, 1]) atol=1e-10
    @test r.kind === :output
    @test r.type === :open
    @test isempty(r.fixed)

    # Dict API by name.
    rn = io_impact(io, Dict("Agriculture" => 1.0); kind=:output)
    @test rn.by_sector ≈ r.by_sector atol=1e-12

    # Income impact: h' Δx with h = va/x; open income multiplies to 1 on unit FD.
    ri = io_impact(io, [1.0, 0.0]; kind=:income)
    @test ri.total ≈ 1.0 atol=1e-8
    @test ri.kind === :income

    # Employment requires the satellite account (present on :wiot).
    re = io_impact(io, [1.0, 0.0]; kind=:employment)
    @test re.total > 0
    @test re.kind === :employment

    # Extension name as kind (CO2 on :wiot).
    rc = io_impact(io, [1.0, 0.0]; kind=:CO2)
    @test rc.total > 0

    # Closed ≥ Open for output (household closure adds induced demand).
    r2 = io_impact(io, [1.0, 0.0]; kind=:output, closed=true)
    @test r2.total >= r.total - 1e-8
    @test r2.type === :closed

    # Mixed model: fix Manufacturing output at baseline → Agriculture-only demand
    # shock should not change Manufacturing output.
    x2 = io.x[2]
    rm = io_impact(io, [10.0, 0.0]; kind=:output, fix=Dict(2 => x2))
    @test rm.type === :mixed
    @test rm.fixed == [2]
    # Manufacturing impact (Δx₂) ≈ 0 under fixed x₂.
    @test abs(rm.by_sector[2]) < 1e-8
    # Agriculture still expands.
    @test rm.by_sector[1] > 0

    @test_throws ArgumentError io_impact(io, [1.0]; kind=:output)
    @test_throws ArgumentError io_impact(io, [1.0, 0.0]; kind=:bogus)
end
