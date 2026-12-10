# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra, Statistics
using MacroEconometricModels: nsectors, nregions, _invdiag, _classify, _household_coeffs

@testset "IO module loads" begin
    @test isdefined(MacroEconometricModels, :IOData)
end

@testset "IOData construction & validation" begin
    Z = [150.0 500.0; 200.0 100.0]
    Y = reshape([350.0, 1700.0], 2, 1)
    va = [300.0 1000.0; 350.0 400.0]          # 2 va categories × 2 sectors
    io = IOData(Z, Y, va; sectors=["Agriculture", "Manufacturing"],
                fd_cats=["final_demand"], va_cats=["compensation", "other_va"])
    @test nsectors(io) == 2
    @test nregions(io) == 1
    @test io.x ≈ [1000.0, 2000.0]              # x = rowsum(Z)+rowsum(Y)
    @test _invdiag([2.0, 0.0]) == [0.5, 0.0]   # guarded reciprocal

    # accounting identity violation is rejected
    @test_throws ArgumentError IOData([1.0 2.0; 3.0 4.0], reshape([1.0, 1.0], 2, 1),
                                      reshape([0.0, 0.0], 1, 2); check=true)

    # x-form constructor derives a single value-added row
    io2 = IOData(Z, Y, [1000.0, 2000.0])
    @test io2.x ≈ [1000.0, 2000.0]
    @test size(io2.va) == (1, 2)
end

@testset "Leontief & Ghosh on Miller & Blair 2-sector table" begin
    Z = [150.0 500.0; 200.0 100.0]
    Y = reshape([350.0, 1700.0], 2, 1)
    io = IOData(Z, Y, [650.0 1400.0]; sectors=["Agr", "Man"])

    A = technical_coefficients(io)
    @test A ≈ [0.15 0.25; 0.20 0.05]

    L = leontief_inverse(io)
    @test L ≈ [0.95 0.25; 0.20 0.85] ./ 0.7575 atol=1e-6

    m = leontief(io)
    @test m.A ≈ A
    @test m.L ≈ L

    # Output reproduces from final demand: x = L * y
    y = vec(sum(io.Y, dims=2))
    @test leontief_inverse(io) * y ≈ io.x atol=1e-8

    B = allocation_coefficients(io)
    @test B ≈ Diagonal(1 ./ io.x) * Z
    G = ghosh_inverse(io)
    @test G ≈ inv(I - B) atol=1e-10
    @test ghosh(io).G ≈ G
    # Ghosh and Leontief inverses are linked: G = x̂⁻¹ L x̂
    @test G ≈ Diagonal(1 ./ io.x) * L * Diagonal(io.x) atol=1e-8
end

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

@testset "Price model (Leontief cost-push)" begin
    # Miller & Blair Table 2.3 (load_example :wiot):
    #   A = [0.15 0.25; 0.20 0.05],  v = [0.65, 0.70]
    # Base prices: p = (I − A')⁻¹ v = 1  (value table identity).
    io = load_example(:wiot)
    A = technical_coefficients(io)
    v = vec(sum(io.va, dims=1)) ./ io.x
    @test v ≈ [0.65, 0.70] atol=1e-12

    # Zero shock → zero price change, base p = ones.
    r0 = io_price_model(io)
    @test r0.dp ≈ zeros(2) atol=1e-12
    @test r0.p ≈ ones(2) atol=1e-12
    @test r0.mode === :leontief

    # Oracle: Δv = [0.10, 0.0]  ⇒  Δp = L' Δv
    # L ≈ [1.2541254  0.3300330;  0.2640264  1.1221122]
    # Δp ≈ [0.12541254, 0.03300330]
    L = leontief_inverse(io)
    dv = [0.10, 0.0]
    r = io_price_model(io; dva=dv)
    @test r.dv ≈ dv
    @test r.dp ≈ L' * dv atol=1e-10
    @test r.dp ≈ [0.1254125412541254, 0.033003300330033] atol=1e-8
    @test r.p ≈ ones(2) .+ r.dp atol=1e-12

    # Dict / name API for the same shock on Agriculture.
    rn = io_price_model(io; dva=Dict("Agriculture" => 0.10))
    @test rn.dp ≈ r.dp atol=1e-12

    # Tax shock adds to dva.
    rtax = io_price_model(io; dva=[0.05, 0.0], dtax=[0.05, 0.0])
    @test rtax.dv ≈ [0.10, 0.0]
    @test rtax.dp ≈ r.dp atol=1e-12

    # Manufacturing VA shock: Δv = [0, 0.1] ⇒ Δp = 0.1 · L[2, :]'
    r2 = io_price_model(io; dva=[0.0, 0.10])
    @test r2.dp ≈ 0.10 .* vec(L[2, :]) atol=1e-10

    # Ghosh dual runs and differs from Leontief under a non-symmetric A.
    rg = io_price_model(io; dva=dv, mode=:ghosh)
    @test rg.mode === :ghosh
    @test length(rg.dp) == 2
    @test !(rg.dp ≈ r.dp)

    @test_throws ArgumentError io_price_model(io; mode=:foo)
    @test_throws ArgumentError io_price_model(io; dva=[1.0])   # wrong length
end

@testset "Environmental extensions" begin
    io = load_example(:wiot)
    S = intensities(io, "CO2")
    @test S ≈ [100.0/1000 300.0/2000]               # F x̂⁻¹
    M = emission_multipliers(io, "CO2")
    @test M ≈ S * leontief_inverse(io) atol=1e-10
    fp = io_footprint(io, "CO2")
    # total consumption-based footprint equals total direct emissions
    @test sum(fp.total) ≈ sum(io.extensions["CO2"].F) atol=1e-6
    @test sum(fp.by_sector) ≈ sum(fp.total) atol=1e-6

    add_extension!(io, "water", [10.0 20.0]; stressors=["H2O"], unit=["Ml"])
    @test haskey(io.extensions, "water")
    @test intensities(io, "water") ≈ [10.0/1000 20.0/2000]

    @test_throws ArgumentError intensities(io, "nonexistent")
end

@testset "Hypothetical extraction" begin
    io = load_example(:wiot)
    r = hypothetical_extraction(io, 1)
    @test r.extracted == [1]
    @test r.total_loss > 0
    @test r.total_loss ≈ sum(r.sector_loss) atol=1e-8
    @test r.mode === :complete
    @test r.share ≈ 1.0
    # Legacy oracle (Miller & Blair 2-sector complete extraction of Agriculture).
    @test r.total_loss ≈ 1210.5263157894735 atol=1e-6
    @test r.sector_loss ≈ [1000.0, 210.52631578947353] atol=1e-6
    @test r.loss_pct_go ≈ r.total_loss / sum(io.x) atol=1e-12
    @test r.loss_pct_gdp ≈ r.total_loss / sum(io.va) atol=1e-12

    # extracting by name matches extracting by index
    rn = hypothetical_extraction(io, "Agriculture")
    @test rn.total_loss ≈ r.total_loss
    # extracting multiple sectors loses at least as much as extracting one
    rall = hypothetical_extraction(io, [1, 2])
    @test rall.total_loss >= r.total_loss - 1e-8
    # Full extraction of all sectors ≈ total gross output.
    @test rall.total_loss ≈ sum(io.x) atol=1e-6
end

@testset "Extraction variants (Dietzenbacher–Lahr)" begin
    io = load_example(:wiot)
    rc = hypothetical_extraction(io, 1; mode=:complete)
    rb = hypothetical_extraction(io, 1; mode=:backward)
    rf = hypothetical_extraction(io, 1; mode=:forward)
    rp = hypothetical_extraction(io, 1; mode=:partial, share=0.5)

    # All modes report positive losses for a real sector.
    @test rc.total_loss > 0
    @test rb.total_loss > 0
    @test rf.total_loss > 0
    @test rp.total_loss > 0

    # Backward / forward sever only one side → weakly smaller loss than complete.
    @test rb.total_loss <= rc.total_loss + 1e-8
    @test rf.total_loss <= rc.total_loss + 1e-8

    # Partial share=0.5 is strictly between zero and complete.
    @test rp.total_loss < rc.total_loss - 1e-8
    @test rp.share ≈ 0.5
    @test rp.mode === :partial

    # share=1 under :partial equals :complete.
    rp1 = hypothetical_extraction(io, 1; mode=:partial, share=1.0)
    @test rp1.total_loss ≈ rc.total_loss atol=1e-8

    # share=1 under :complete is the legacy path (already pinned above).
    @test rc.mode === :complete

    @test_throws ArgumentError hypothetical_extraction(io, 1; mode=:foo)
    @test_throws ArgumentError hypothetical_extraction(io, 1; share=0.0)
    @test_throws ArgumentError hypothetical_extraction(io, 1; share=1.5)
end

@testset "Extraction of a whole MRIO region" begin
    # Balanced 2-region × 2-sector toy table (column orientation).
    # Regions North, South; sectors A, B within each (block layout).
    Z = [10.0  4.0  1.0  0.0;
          3.0 12.0  0.0  2.0;
          1.0  0.0  8.0  3.0;
          0.0  2.0  2.0 10.0]
    Y = reshape([12.0, 13.0, 11.0, 14.0], 4, 1)
    # Column VA so x = colsum(Z)+va = rowsum(Z)+Y.
    x_row = vec(sum(Z, dims=2)) .+ vec(sum(Y, dims=2))
    va = reshape(x_row .- vec(sum(Z, dims=1)), 1, 4)
    io = IOData(Z, Y, va;
                sectors=["A", "B", "A", "B"],
                regions=["North", "South"],
                fd_cats=["fd"], va_cats=["va"])
    @test length(io.x) == 4

    rN = hypothetical_extraction(io, nothing; region="North")
    @test rN.extracted == [1, 2]
    @test rN.total_loss > 0

    # Bare region name (not a sector label) also works.
    rS = hypothetical_extraction(io, "South")
    @test rS.extracted == [3, 4]
end

@testset "Network statistics" begin
    io = load_example(:wiot)
    ns = io_network_stats(io)

    # Domar weights and Herfindahl.
    λ = domar_weights(io)
    @test ns.domar ≈ λ atol=1e-12
    @test ns.herfindahl ≈ sum(abs2, λ) atol=1e-12
    @test ns.herfindahl > 0

    # Multipliers match Type I output multipliers; dispersion is their sd.
    om = io_multipliers(io; kind=:output, closed=false)
    @test ns.multipliers ≈ om.values atol=1e-10
    @test ns.multiplier_dispersion ≈ std(om.values; corrected=true) atol=1e-12

    # Downstreamness matches Type I output multipliers.
    @test length(ns.upstreamness) == 2
    @test ns.downstreamness ≈ ns.multipliers atol=1e-12

    # APL identities: diagonal entries ≥ 1 when self-linkages exist;
    # off-diagonals positive when L_ij > 0; H = L(L−I) recovers num.
    L = leontief_inverse(io)
    H = L * (L - I)
    for i in 1:2, j in 1:2
        denom = L[i, j] - (i == j ? 1.0 : 0.0)
        if abs(denom) > 1e-14
            @test ns.apl[i, j] ≈ H[i, j] / denom atol=1e-10
            @test ns.apl[i, j] > 0
        else
            @test ns.apl[i, j] == 0
        end
    end

    # Weighted degrees of A.
    A = technical_coefficients(io)
    @test ns.in_degree ≈ vec(sum(A, dims=2)) atol=1e-12
    @test ns.out_degree ≈ vec(sum(A, dims=1)) atol=1e-12

    @test length(ns.sectors) == 2
end

@testset "IO coverage — types & accessors" begin
    io = load_example(:wiot)
    @test labels(io) == io.sectors
    @test size(io) == (2, 1)
    @test io isa AbstractMacroData
    @test nobs(io) == 2 && nvars(io) == 2 && varnames(io) == io.sectors
    # x-form constructor with explicit va
    io2 = IOData(io.Z, io.Y, [1000.0, 2000.0]; va=[650.0 1400.0])
    @test size(io2.va) == (1, 2)
    # constructor validation errors
    @test_throws ArgumentError IOData([1.0 2.0 3.0; 4.0 5.0 6.0], reshape([1.0, 1.0], 2, 1),
                                      [0.0 0.0]; check=false)               # Z not square
    @test_throws ArgumentError IOData([1.0 2.0; 3.0 4.0], reshape([1.0], 1, 1),
                                      [0.0 0.0]; check=false)               # Y rows ≠ n
    @test_throws ArgumentError IOData([1.0 2.0; 3.0 4.0], reshape([1.0, 1.0], 2, 1),
                                      reshape([0.0], 1, 1); check=false)    # va cols ≠ n
end

@testset "IO coverage — multipliers branches" begin
    io = load_example(:wiot)
    @test_throws ArgumentError _household_coeffs(io, :bogus)
    @test io_multipliers(io; kind=:income, closed=true) isa IOMultipliers
    @test io_multipliers(io; kind=:employment, closed=true) isa IOMultipliers
    # employment multiplier without an employment extension errors
    bare = IOData(io.Z, io.Y, io.va; sectors=io.sectors)
    @test_throws ArgumentError io_multipliers(bare; kind=:employment)
end

@testset "IO coverage — linkages, sda, extraction" begin
    io = load_example(:wiot)
    @test _classify(1.5, 1.5) == :key
    @test _classify(1.5, 0.5) == :backward
    @test _classify(0.5, 1.5) == :forward
    @test _classify(0.5, 0.5) == :weak
    @test_throws ArgumentError io_linkages(io; forward=:bogus)
    @test_throws ArgumentError sda(io, io; method=:bogus)
    @test_throws ArgumentError hypothetical_extraction(io, "Nonexistent")
    r = hypothetical_extraction(io, ["Agriculture", "Manufacturing"])
    @test r.extracted == [1, 2]
end

@testset "IO coverage — environmental branches" begin
    io = load_example(:wiot)
    @test_throws ArgumentError add_extension!(io, "bad", [1.0 2.0 3.0];
                                              stressors=["s"], unit=["u"])
    add_extension!(io, "land", [5.0 7.0]; stressors=["ha"], unit=["kha"],
                   F_Y=reshape([1.0], 1, 1))         # F_Y non-nothing branch
    fp = io_footprint(io, "land")
    @test sum(fp.total) ≈ sum(io.extensions["land"].F) + sum(io.extensions["land"].F_Y) atol=1e-6
end
