# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, Statistics

@testset "Linkages & Rasmussen" begin
    io = load_example(:wiot)
    lk = io_linkages(io)
    @test length(lk.backward) == 2
    # Rasmussen indices are normalized so their mean is ≈ 1
    @test isapprox(mean(lk.Ui), 1.0; atol=1e-8)
    @test isapprox(mean(lk.Uj), 1.0; atol=1e-8)
    @test all(c -> c in (:key, :forward, :backward, :weak), lk.classification)
    @test key_sectors(io) == lk.classification
    @test !isdefined(MacroEconometricModels, :rasmussen)

    # forward=:leontief uses row sums of L instead of Ghosh G
    lk2 = io_linkages(io; forward=:leontief)
    @test lk2.forward ≈ vec(sum(leontief_inverse(io), dims=2))
end
