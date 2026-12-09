# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels

@testset "Baqaee-Farhi first-order (Hulten)" begin
    io = load_example(:wiot)
    λ = domar_weights(io)
    gdp = sum(io.va)
    @test λ ≈ io.x ./ gdp                              # sales / GDP
    @test sum(λ) ≈ sum(io.x) / gdp

    bf = baqaee_farhi(production_network(io))
    # Hulten: first-order output elasticity to productivity = Domar weight
    @test bf.first_order ≈ λ atol=1e-10
    @test length(bf.first_order) == 2
end
