# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels
using MacroEconometricModels: IO_SOURCES, list_io_sources

@testset "Source registry" begin
    for s in (:icio, :wiod, :exiobase3, :gloria)
        @test haskey(IO_SOURCES, s)
        @test IO_SOURCES[s].name isa String
    end
    @test !haskey(IO_SOURCES, :eora26)
    @test IO_SOURCES[:icio].needs_credentials == false
    t = list_io_sources()
    @test t isa IOSourceTable
    buf = IOBuffer(); show(buf, t)
    out = String(take!(buf))
    @test occursin("OECD", out)
    @test occursin("WIOD", out)
end
