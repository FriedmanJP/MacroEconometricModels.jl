# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra
using MacroEconometricModels: nsectors, nregions

@testset "MRIO Trade Accounting, KWW (2014) & Aggregation (6-Pillar Rigor)" begin
    # ── Hard-coded MRIO fixtures ─────────────────────────────────────────────

    # KWW (2014) Section 2.4 Example 1: A exports intermediates; B re-exports as final (no VA)
    io_kww1 = IOData([50.0 50.0; 0.0 0.0], [30.0 20.0; 50.0 0.0],
                     reshape([100.0, 0.0], 1, 2);
                     sectors=["A_goods", "B_goods"], regions=["A", "B"],
                     fd_cats=["A_fd", "B_fd"], va_cats=["VA"], check=true)

    # KWW (2014) Section 2.4 Example 2: USA exports intermediates; CHN exports finals w/ US VA
    io_kww2 = IOData([100.0 50.0; 0.0 50.0], [30.0 20.0; 70.0 80.0],
                     reshape([100.0, 100.0], 1, 2);
                     sectors=["USA_e", "CHN_e"], regions=["USA", "CHN"],
                     fd_cats=["USA_fd", "CHN_fd"], va_cats=["VA"], check=true)

    # Symmetric 3-country 1-sector MRIO (activates third-country DVA term 3)
    io_3c = IOData([20.0 10.0 10.0; 10.0 20.0 10.0; 10.0 10.0 20.0],
                   [40.0 10.0 10.0; 10.0 40.0 10.0; 10.0 10.0 40.0],
                   reshape([60.0, 60.0, 60.0], 1, 3);
                   sectors=["R1_s", "R2_s", "R3_s"], regions=["R1", "R2", "R3"],
                   fd_cats=["R1_fd", "R2_fd", "R3_fd"], va_cats=["VA"], check=true)

    # Asymmetric 3-region × 2-sector MRIO (exposes IO-H5 by_sector/labels & M-1 double-prefix!)
    io_3r2s = let
        Z = [15.0  8.0  3.0  1.0  2.0  1.0;
              4.0 12.0  1.0  2.0  0.5  1.5;
              2.0  1.0 14.0  6.0  3.0  1.0;
              1.0  2.0  5.0 10.0  1.0  2.0;
              3.0  0.5  2.0  1.0 12.0  5.0;
              0.5  1.5  1.0  2.0  4.0 11.0]
        Y = [30.0  4.0  3.0;
             25.0  3.0  2.0;
              3.0 28.0  4.0;
              2.0 22.0  3.0;
              4.0  2.0 26.0;
              2.0  3.0 20.0]
        x = vec(sum(Z; dims=2)) .+ vec(sum(Y; dims=2))
        va = reshape(x .- vec(sum(Z; dims=1)), 1, 6)
        IOData(Z, Y, va;
               sectors=["USA_Goods", "USA_Services", "EUR_Goods", "EUR_Services",
                        "JPN_Goods", "JPN_Services"],
               regions=["USA", "EUR", "JPN"],
               fd_cats=["USA_FD", "EUR_FD", "JPN_FD"],
               va_cats=["VA"], check=true)
    end

    @testset "1. Region blocks, bilateral trade & FD layout edge cases (M-7)" begin
        @test nregions(io_kww1) == 2 && nsectors(io_kww1) == 1
        @test region_block(io_kww1, "A", "A") ≈ [50.0] atol=1e-12
        @test region_block(io_kww1, "A", "B") ≈ [50.0] atol=1e-12
        @test region_block(io_kww1, 1, 2) ≈ region_block(io_kww1, "A", "B")
        @test region_indices(io_kww1, "A") == [1] && region_indices(io_kww1, 2) == [2]

        bt = bilateral_trade(io_kww1, "A", "B")
        @test bt.intermediate ≈ 50.0 && bt.final ≈ 20.0 && bt.total ≈ 70.0
        @test bilateral_trade(io_kww1, "A", "B"; kind=:intermediate).total ≈ 50.0
        @test bilateral_trade(io_kww1, "A", "B"; kind=:final).total ≈ 20.0
        @test gross_exports(io_kww1, "A") ≈ [70.0] && gross_exports(io_kww1, "B") ≈ [50.0]

        # M-7 (a): Trailing ALL_DISC column does NOT zero out final-goods exports!
        Y_disc = hcat(io_kww2.Y, zeros(2, 1))
        io_disc = IOData(io_kww2.Z, Y_disc, io_kww2.va;
                         sectors=io_kww2.sectors, regions=io_kww2.regions,
                         fd_cats=["USA_fd", "CHN_fd", "ALL_DISC"], va_cats=["VA"], check=true)
        @test bilateral_trade(io_disc, "USA", "CHN").final ≈ 20.0 atol=1e-12
        ed_disc = export_decomposition(io_disc, "USA")
        @test ed_disc.gross_exports ≈ 70.0 atol=1e-10
        @test ed_disc.dva + ed_disc.rdv + ed_disc.fva + ed_disc.pdc ≈ 70.0 atol=1e-10
        @test ed_disc.terms[1] > 0

        # M-7 (b): Global FD categories (non-region-prefixed distinct labels) NOT misclassified
        io_glob = IOData(io_kww2.Z, io_kww2.Y, io_kww2.va;
                         sectors=io_kww2.sectors, regions=io_kww2.regions,
                         fd_cats=["Consumption", "Investment"], va_cats=["VA"], check=true)
        @test bilateral_trade(io_glob, "USA", "CHN"; kind=:final).final == 0.0
        @test bilateral_trade(io_glob, "USA", "CHN"; kind=:intermediate).intermediate ≈ 50.0

        @test_throws ArgumentError region_block(io_kww1, "Z", "A")
        @test_throws ArgumentError region_indices(io_kww1, 99)
        @test_throws ArgumentError bilateral_trade(io_kww1, "A", "B"; kind=:bogus)
    end

    @testset "2. KWW (2014) Examples 1 & 2 exact oracles + Vertical Specialization" begin
        edA = export_decomposition(io_kww1, "A")
        edB = export_decomposition(io_kww1, "B")
        @test edA.gross_exports ≈ 70.0 && edA.dva ≈ 20.0 && edA.rdv ≈ 50.0
        @test edA.fva ≈ 0.0 && edA.pdc ≈ 0.0 && edA.vax_ratio ≈ 20.0 / 70.0
        @test edB.gross_exports ≈ 50.0 && edB.dva ≈ 0.0 && edB.fva ≈ 50.0
        @test edA.sectors == ["A_goods"] && edB.sectors == ["B_goods"]

        vsA = vertical_specialization(io_kww1, "A")
        vsB = vertical_specialization(io_kww1, "B")
        @test vsA.vs ≈ 0.0 && vsA.vs_share ≈ 0.0 && vsA.domestic_content ≈ 70.0
        @test vsB.vs ≈ 50.0 && vsB.vs_share ≈ 1.0 && vsB.domestic_content ≈ 0.0

        edU = export_decomposition(io_kww2, "USA")
        edC = export_decomposition(io_kww2, "CHN")
        @test edU.dva ≈ 140 / 3 && edC.dva ≈ 140 / 3
        @test edU.rdv ≈ 70 / 3 && edC.rdv ≈ 0.0
        @test edU.fva ≈ 0.0 && edC.fva ≈ 70 / 3
        @test edU.pdc ≈ 0.0 && edC.pdc ≈ 0.0
        @test edU.vax_ratio ≈ edC.vax_ratio atol=1e-12
        @test vertical_specialization(io_kww2, "CHN").vs ≈ 70 / 3 atol=1e-10
    end

    @testset "3. KWW multi-sector exporting-sector adding-up & region labels (IO-H5)" begin
        # 3-country 1-sector: third-country DVA term 3 active
        for r in io_3c.regions
            ed = export_decomposition(io_3c, r)
            @test ed.dva + ed.rdv + ed.fva + ed.pdc ≈ ed.gross_exports atol=1e-10
            @test ed.gross_exports ≈ 40.0 atol=1e-10
            @test ed.terms[3] > 0.0
        end

        # IO-H5: 3-region × 2-sector asymmetric MRIO
        for r in ("USA", "EUR", "JPN")
            ed = export_decomposition(io_3r2s, r)
            ge_sec = gross_exports(io_3r2s, r)
            # Each region gets its OWN sector labels (not USA's!)
            @test ed.sectors == ["$(r)_Goods", "$(r)_Services"]
            # Exact exporting-sector adding-up: row sums of by_sector == gross_exports!
            @test vec(sum(ed.by_sector; dims=2)) ≈ ge_sec atol=1e-10
            # Exact column sums match scalar aggregates DVA, RDV, FVA, PDC!
            @test vec(sum(ed.by_sector; dims=1)) ≈ [ed.dva, ed.rdv, ed.fva, ed.pdc] atol=1e-10
            @test ed.dva + ed.rdv + ed.fva + ed.pdc ≈ ed.gross_exports atol=1e-10
            @test sum(ed.terms) ≈ ed.gross_exports atol=1e-10
            @test all(ed.by_sector .>= -1e-12)
            # Active two-way trade => positive PDC and FVA
            @test ed.pdc > 0.0 && ed.fva > 0.0 && ed.terms[3] > 0.0
        end

        # Adversarial corner: purely domestic upstream sector (zero direct exports) MUST have 0 row!
        Z_dom = [10.0 20.0  0.0  0.0;
                  0.0 10.0  5.0 10.0;
                  0.0  5.0 12.0  8.0;
                  0.0  3.0  6.0 15.0]
        Y_dom = [20.0  0.0;
                 30.0 15.0;
                  5.0 25.0;
                  4.0 30.0]
        x_dom = vec(sum(Z_dom; dims=2)) .+ vec(sum(Y_dom; dims=2))
        io_dom = IOData(Z_dom, Y_dom, reshape(x_dom .- vec(sum(Z_dom; dims=1)), 1, 4);
                        sectors=["H_Dom", "H_Exp", "F_S1", "F_S2"],
                        regions=["H", "F"], fd_cats=["H_fd", "F_fd"], va_cats=["VA"])
        ed_h = export_decomposition(io_dom, "H")
        @test gross_exports(io_dom, "H")[1] == 0.0
        @test all(abs.(ed_h.by_sector[1, :]) .< 1e-12)
        @test sum(ed_h.by_sector[2, :]) ≈ gross_exports(io_dom, "H")[2] atol=1e-10

        # Pillar 2: scale equivariance (100x flows => 100x aggregates, invariant VAX & VS shares)
        io_s100 = IOData(100.0 .* io_3r2s.Z, 100.0 .* io_3r2s.Y, 100.0 .* io_3r2s.va;
                         sectors=io_3r2s.sectors, regions=io_3r2s.regions,
                         fd_cats=io_3r2s.fd_cats, va_cats=io_3r2s.va_cats)
        ed1 = export_decomposition(io_3r2s, "EUR")
        ed100 = export_decomposition(io_s100, "EUR")
        @test ed100.by_sector ≈ 100.0 .* ed1.by_sector atol=1e-8
        @test ed100.vax_ratio ≈ ed1.vax_ratio atol=1e-12
        @test vertical_specialization(io_s100, "EUR").vs_share ≈
              vertical_specialization(io_3r2s, "EUR").vs_share atol=1e-12
    end

    @testset "4. io_aggregate: clean labels, unprefixed sector_map & conservation (M-1)" begin
        # M-1: Aggregating EUR+JPN -> RoW must NOT double-prefix sectors or duplicate USA_FD!
        agg = io_aggregate(io_3r2s; region_map=Dict("EUR" => "RoW", "JPN" => "RoW"))
        @test agg.regions == ["USA", "RoW"]
        @test agg.sectors == ["USA_Goods", "USA_Services", "RoW_Goods", "RoW_Services"]
        @test agg.fd_cats == ["USA_FD", "RoW_FD"]
        @test sum(agg.x) ≈ sum(io_3r2s.x) atol=1e-10
        @test sum(agg.Z) ≈ sum(io_3r2s.Z) atol=1e-10
        @test sum(agg.Y) ≈ sum(io_3r2s.Y) atol=1e-10
        @test sum(agg.va) ≈ sum(io_3r2s.va) atol=1e-10

        # M-1: Unprefixed sector_map works directly on REGION_SECTOR MRIOs
        agg_s = io_aggregate(io_3r2s; sector_map=Dict("Goods" => "All", "Services" => "All"))
        @test nsectors(agg_s) == 1 && nregions(agg_s) == 3
        @test agg_s.sectors == ["USA_All", "EUR_All", "JPN_All"]
        @test sum(agg_s.x) ≈ sum(io_3r2s.x) atol=1e-10

        # Backward compatibility: legacy region-1 prefixed keys also work
        agg_leg = io_aggregate(io_3r2s; sector_map=Dict("USA_Goods" => "All", "USA_Services" => "All"))
        @test agg_leg.Z ≈ agg_s.Z atol=1e-12

        # Collapse to single region strips prefixes cleanly
        agg_1 = io_aggregate(io_3r2s; region_map=Dict("USA" => "W", "EUR" => "W", "JPN" => "W"))
        @test agg_1.regions == ["W"] && agg_1.sectors == ["Goods", "Services"]
        @test agg_1.fd_cats == ["FD"]

        # Extensions (F and F_Y) aggregated conservatively
        io_ext = IOData(copy(io_3c.Z), copy(io_3c.Y), copy(io_3c.va);
                        sectors=io_3c.sectors, regions=io_3c.regions,
                        fd_cats=io_3c.fd_cats, va_cats=io_3c.va_cats)
        add_extension!(io_ext, "CO2", [1.0 2.0 3.0]; stressors=["CO2"], unit=["kt"],
                       F_Y=[0.5 1.0 1.5])
        agg_e = io_aggregate(io_ext; region_map=Dict("R2" => "ROW", "R3" => "ROW"))
        @test sum(agg_e.extensions["CO2"].F) ≈ 6.0 atol=1e-12
        @test agg_e.extensions["CO2"].F_Y ≈ [0.5 2.5] atol=1e-12

        # No-op returns unchanged
        @test io_aggregate(io_3r2s).Z == io_3r2s.Z

        # EMP-143: Region aggregation with unassigned FD column ("ALL_DISC") remaps fd_cats cleanly
        Z_eu = [10.0 2.0 1.0; 3.0 12.0 2.0; 4.0 5.0 15.0]
        Y_eu = [20.0  4.0  3.0 1.0;
                 5.0 22.0  4.0 2.0;
                11.0 15.0 30.0 0.5]
        x_eu = vec(sum(Z_eu; dims=2)) .+ vec(sum(Y_eu; dims=2))
        va_eu = reshape(x_eu .- vec(sum(Z_eu; dims=1)), 1, 3)
        io_eu = IOData(Z_eu, Y_eu, va_eu;
                       sectors=["DEU_S", "FRA_S", "USA_S"],
                       regions=["DEU", "FRA", "USA"],
                       fd_cats=["DEU_HFCE", "FRA_HFCE", "USA_HFCE", "ALL_DISC"],
                       va_cats=["VA"], check=true)
        add_extension!(io_eu, "CO2", [1.0 2.0 3.0]; stressors=["CO2"], unit=["kt"],
                       F_Y=[0.2 0.3 0.5 0.1])
        io_agg_eu = io_aggregate(io_eu; region_map=Dict("DEU" => "EU", "FRA" => "EU"))
        @test io_agg_eu.regions == ["EU", "USA"]
        @test io_agg_eu.fd_cats == ["EU_HFCE", "USA_HFCE", "ALL_DISC"]
        @test bilateral_trade(io_agg_eu, "USA", "EU"; kind=:final).final ≈ 26.0 atol=1e-12
        @test bilateral_trade(io_agg_eu, "USA", "EU"; kind=:intermediate).intermediate ≈ 9.0 atol=1e-12
        @test gross_exports(io_agg_eu, "USA") ≈ [35.0] atol=1e-12
        ed_eu = export_decomposition(io_agg_eu, "USA")
        @test ed_eu.dva + ed_eu.rdv + ed_eu.fva + ed_eu.pdc ≈ 35.0 atol=1e-10
        @test io_agg_eu.extensions["CO2"].F_Y ≈ [0.5 0.5 0.1] atol=1e-12

        # Suffix-style FD labels with unassigned column + collapse to 1 region
        io_suff = IOData(Z_eu, Y_eu, va_eu;
                         sectors=["DEU_S", "FRA_S", "USA_S"],
                         regions=["DEU", "FRA", "USA"],
                         fd_cats=["HFCE_DEU", "HFCE_FRA", "HFCE_USA", "ALL_DISC"],
                         va_cats=["VA"], check=true)
        agg_suff = io_aggregate(io_suff; region_map=Dict("DEU" => "EU", "FRA" => "EU"))
        @test agg_suff.fd_cats == ["HFCE_EU", "HFCE_USA", "ALL_DISC"]
        @test bilateral_trade(agg_suff, "USA", "EU"; kind=:final).final ≈ 26.0 atol=1e-12
        agg_w = io_aggregate(io_eu; region_map=Dict("DEU" => "W", "FRA" => "W", "USA" => "W"))
        @test agg_w.fd_cats == ["HFCE", "ALL_DISC"]
        @test sum(agg_w.Y) ≈ sum(io_eu.Y) atol=1e-12

        # 1-to-1 region rename (G2 == G) remaps fd_cats for both blocked and unassigned layouts
        io_ren = io_aggregate(io_eu; region_map=Dict("DEU" => "GER"))
        @test io_ren.regions == ["GER", "FRA", "USA"]
        @test io_ren.fd_cats == ["GER_HFCE", "FRA_HFCE", "USA_HFCE", "ALL_DISC"]
        @test bilateral_trade(io_ren, "USA", "GER"; kind=:final).final ≈ 11.0 atol=1e-12
        @test io_ren.extensions["CO2"].F_Y ≈ [0.2 0.3 0.5 0.1] atol=1e-12

        io_ren_blk = io_aggregate(io_3r2s; region_map=Dict("EUR" => "EU"))
        @test io_ren_blk.regions == ["USA", "EU", "JPN"]
        @test io_ren_blk.fd_cats == ["USA_FD", "EU_FD", "JPN_FD"]
        @test bilateral_trade(io_ren_blk, "USA", "EU"; kind=:final).final ≈ 7.0 atol=1e-12
    end

    @testset "5. Regional footprints & single-region edge cases" begin
        io_fp = IOData(copy(io_3c.Z), copy(io_3c.Y), copy(io_3c.va);
                       sectors=io_3c.sectors, regions=io_3c.regions,
                       fd_cats=io_3c.fd_cats, va_cats=io_3c.va_cats)
        add_extension!(io_fp, "CO2", [10.0 20.0 30.0]; stressors=["CO2"], unit=["kt"])
        fp = io_footprint(io_fp, "CO2"; by=:region)
        @test fp isa RegionalFootprintResult
        @test fp.production[1, :] ≈ [10.0, 20.0, 30.0] atol=1e-12
        @test sum(fp.production) ≈ sum(fp.consumption) atol=1e-10

        # Single-region closed economy: production == consumption, zero exports
        wiot = load_example(:wiot)
        fp1 = io_footprint(wiot, "CO2"; by=:region)
        @test size(fp1.production, 2) == 1
        @test sum(fp1.production) ≈ sum(fp1.consumption) atol=1e-10
        ed1 = export_decomposition(wiot)
        @test ed1.gross_exports == 0.0 && ed1.dva == 0.0 && ed1.sectors == wiot.sectors
        @test vertical_specialization(wiot).vs == 0.0
        @test region_block(wiot, "total", "total") == wiot.Z

        # Multi-region requires explicit region argument
        @test_throws ArgumentError export_decomposition(io_kww1)
        @test_throws ArgumentError vertical_specialization(io_kww1)
        @test_throws ArgumentError export_decomposition(wiot, "nope")
    end
end
