# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels

@testset "Multipliers" begin
    io = load_example(:wiot)
    om = io_multipliers(io; kind=:output, closed=false)
    @test om isa IOMultipliers{Float64} && om isa AbstractIOResult
    @test om.type === :open
    @test om.values ≈ [1.518152, 1.452145] atol=1e-5   # column sums of L

    # Value-added (income) multipliers sum to 1 per sector when VA is the only
    # primary input — a clean accounting identity.
    vm = io_multipliers(io; kind=:income, closed=false)
    @test vm.values ≈ [1.0, 1.0] atol=1e-8

    em = io_multipliers(io; kind=:employment, closed=false)
    @test length(em.values) == 2
    @test em.kind == :employment

    # Household-closed ≥ Open (household closure adds induced effects)
    om2 = io_multipliers(io; kind=:output, closed=true)
    @test om2.type === :closed
    @test all(om2.values .>= om.values .- 1e-8)

    # Float32 parameterization propagation (API-05)
    io32 = IOData(Float32.(io.Z), Float32.(io.Y), Float32.(io.va); sectors=io.sectors)
    @test io32 isa IOData{Float32} && io32 isa AbstractMacroData
    @test io_multipliers(io32) isa IOMultipliers{Float32}
end
