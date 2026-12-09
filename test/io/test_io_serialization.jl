# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

if !@isdefined(_assert_roundtrip)
    include(joinpath((isdefined(Main, :TEST_ROOT) ? Main.TEST_ROOT : let d = @__DIR__; while !isfile(joinpath(d, "runtests.jl")) && dirname(d) != d; d = dirname(d); end; d; end), "serialization_helpers.jl"))
end

const _RSER11_IO = ("FootprintResult", "IOExtension", "IOMultipliers", "LinkageResult")

@testset "RSER-11 IO leftovers serialization (#784)" begin
    @testset "registry" begin
        for name in _RSER11_IO
            @test haskey(_MEM._SERIALIZABLE_TYPES, name)
            @test !haskey(_MEM._SERIALIZATION_EXCLUDED, name)
        end
        @test _MEM._SERIALIZATION_EXCLUDED["LeontiefModel"] == "internal IO coefficient wrapper"
        @test _MEM._SERIALIZATION_EXCLUDED["GhoshModel"] == "internal IO coefficient wrapper"
        @test _MEM._SERIALIZATION_EXCLUDED["IOSourceTable"] == "download registry, not a result"
        # Underscore-prefixed X-13 internals are skipped by completeness (RSER-08);
        # they are neither save targets nor exported, so they stay out of both dicts.
        @test !any(startswith(k, "_X13") for k in keys(_MEM._SERIALIZABLE_TYPES))
        @test !any(startswith(k, "_X13") for k in keys(_MEM._SERIALIZATION_EXCLUDED))
        @test :IOMultipliers in names(MacroEconometricModels)
        @test :LinkageResult in names(MacroEconometricModels)
    end

    io = load_example(:wiot)

    @testset "FootprintResult" begin
        @test _from_serializable_is_generic(FootprintResult)
        fp = io_footprint(io, "CO2")
        @test fp isa FootprintResult
        fp2 = _assert_roundtrip(fp)
        _assert_consumers(fp, fp2)
        @test fp2.name == "CO2"
        @test sum(fp2.total) ≈ sum(fp.total)
    end

    @testset "IOExtension standalone and nested in IOData" begin
        @test _from_serializable_is_generic(IOExtension)
        ext = io.extensions["CO2"]
        @test ext isa IOExtension
        ext2 = _assert_roundtrip(ext)
        @test ext2.stressors == ext.stressors
        @test ext2.unit == ext.unit
        io2 = _assert_roundtrip(io)
        @test io2.extensions["CO2"] isa IOExtension
        @test io2.extensions["CO2"].S == ext.S
    end

    @testset "IOMultipliers" begin
        @test _from_serializable_is_generic(IOMultipliers)
        om = io_multipliers(io; kind=:output, closed=false)
        @test om isa IOMultipliers
        om2 = _assert_roundtrip(om)
        _assert_consumers(om, om2)
        @test om2.kind === :output
        @test om2.type === :open
        @test om2.values == om.values
    end

    @testset "LinkageResult" begin
        @test _from_serializable_is_generic(LinkageResult)
        lk = io_linkages(io)
        @test lk isa LinkageResult
        lk2 = _assert_roundtrip(lk)
        _assert_consumers(lk, lk2)
        @test lk2.classification == lk.classification
        @test lk2.Ui == lk.Ui
    end

    @testset "disk round-trip FootprintResult / IOMultipliers" begin
        fp = io_footprint(io, "CO2")
        om = io_multipliers(io; kind=:income, closed=false)
        dir = mktempdir()
        save_model(fp, joinpath(dir, "fp.jld2"))
        save_model(om, joinpath(dir, "om.jld2"))
        @test load_model(joinpath(dir, "fp.jld2")) isa FootprintResult
        @test load_model(joinpath(dir, "om.jld2")).values == om.values
    end
end

@testset "RSER-14 IO classical/B&F report-plot coverage (#787)" begin
    io = load_example(:wiot)
    n = length(io.x)
    net = production_network(io)
    loc = baqaee_farhi(net)
    fixtures = Pair{String,Any}[
        "ExtractionResult" => hypothetical_extraction(io, 1),
        "PriceModelResult" => io_price_model(io; dva=fill(0.01, n)),
        "ImpactResult" => io_impact(io, [1.0, 0.0]),
        "NetworkStatsResult" => io_network_stats(io),
        "VerticalSpecialization" => vertical_specialization(io),
        "ExportDecomposition" => export_decomposition(io),
        "RegionalFootprintResult" => io_footprint(io, "CO2"; by=:region),
        "SDAResult" => sda(io, io),
        "RASResult" => ras(Matrix(io.Z), vec(sum(io.Z; dims=2)), vec(sum(io.Z; dims=1))),
        "ProductionNetwork" => net,
        "BFElasticities" => loc.elasticities,
        "BFLocal" => loc,
        "BFShockCurve" => bf_shock_curve(net, 1; n_points=3),
        "BFEquilibrium" => bf_equilibrium(net),
        "BFWedgeDecomp" => bf_wedge_decomp(net),
        "BFMisallocation" => bf_misallocation(net),
    ]
    @testset "$name" for (name, r) in fixtures
        @test string(nameof(typeof(r))) == name
        _assert_consumers(r, _assert_roundtrip(r))
    end
end
