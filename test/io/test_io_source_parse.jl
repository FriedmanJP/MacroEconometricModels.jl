# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels, LinearAlgebra
using MacroEconometricModels: nsectors, nregions, _parse_icio_csv_text, _parse_wiod_matrix

const FIX = joinpath(@__DIR__, "fixtures")

@testset "Official MRIO Parsers: OECD ICIO & WIOD (6-Pillar Rigor)" begin
    # ── Helper: 2-region × 2-sector WIOT matrix (pymrio header layout) ───────
    function _wiod_toy_matrix(; include_rom::Bool=false, include_totals::Bool=false, drop_va::Bool=false)
        nr = 11 + (include_totals ? 2 : 0) - (drop_va ? 1 : 0)
        nc = 11
        A = Array{Any}(missing, nr, nc)
        r1 = include_rom ? "ROM" : "USA"

        A[3, 2] = "code"; A[3, 3] = "code"; A[3, 4] = "code"
        A[3, 5] = "AtB"; A[3, 6] = "MtB"; A[3, 7] = "AtB"; A[3, 8] = "MtB"
        A[3, 9] = "CONS"; A[3, 10] = "CONS"; A[3, 11] = "TOT"

        A[4, 2] = "sector"; A[4, 3] = "sector"; A[4, 4] = "sector"
        A[4, 5] = "Agriculture"; A[4, 6] = "Manufacturing"
        A[4, 7] = "Agriculture"; A[4, 8] = "Manufacturing"
        A[4, 9] = "Consumption"; A[4, 10] = "Consumption"; A[4, 11] = "Total"

        A[5, 2] = "region"; A[5, 3] = "region"; A[5, 4] = "region"
        A[5, 5] = r1; A[5, 6] = r1; A[5, 7] = "CHN"; A[5, 8] = "CHN"
        A[5, 9] = r1; A[5, 10] = "CHN"; A[5, 11] = "TOT"

        A[6, 2] = "c_code"; A[6, 3] = "c_code"; A[6, 4] = "c_code"
        A[6, 5] = "c1"; A[6, 6] = "c2"; A[6, 7] = "c1"; A[6, 8] = "c2"
        A[6, 9] = "c37"; A[6, 10] = "c37"; A[6, 11] = "TOTAL"

        A[1, 1] = "WIOT for 2010"
        A[3, 1] = "(industry-by-industry)"
        A[4, 1] = "(millions of US\$)"

        labs = [
            ("AtB", "Agriculture", r1, "c1", [10, 5, 1, 0, 20, 2, 38]),
            ("MtB", "Manufacturing", r1, "c2", [3, 15, 0, 1, 25, 1, 45]),
            ("AtB", "Agriculture", "CHN", "c1", [0, 1, 12, 4, 1, 30, 48]),
            ("MtB", "Manufacturing", "CHN", "c2", [1, 0, 3, 10, 2, 20, 36]),
        ]
        for (r, (code, name, reg, cc, vals)) in enumerate(labs)
            i = 6 + r
            A[i, 1] = code; A[i, 2] = name; A[i, 3] = reg; A[i, 4] = cc
            for (k, v) in enumerate(vals)
                A[i, 4 + k] = Float64(v)
            end
        end
        next_row = 11
        if !drop_va
            A[next_row, 1] = "VA"; A[next_row, 2] = "Value added"; A[next_row, 3] = ""; A[next_row, 4] = "r45"
            for (k, v) in enumerate([24, 24, 32, 21, 0, 0, 101])
                A[next_row, 4 + k] = Float64(v)
            end
            next_row += 1
        end
        if include_totals
            A[next_row, 2] = "Total intermediate"; A[next_row, 4] = "r60"
            A[next_row + 1, 2] = "Total output"; A[next_row + 1, 4] = "r69"
            for k in 1:7
                A[next_row, 4 + k] = 1.0; A[next_row + 1, 4 + k] = 2.0
            end
        end
        return A
    end

    @testset "1. parse_icio CSV labeled MRIO & CN/MX aggregation" begin
        io = parse_icio(joinpath(FIX, "icio_toy_2010.csv"); year=2010, check=true)
        @test io.source == "OECD ICIO" && io.year == 2010
        @test nregions(io) == 2 && nsectors(io) == 2
        @test io.regions == ["USA", "CHN"]
        @test io.sectors == ["USA_S1", "USA_S2", "CHN_S1", "CHN_S2"]
        @test io.fd_cats == ["USA_HFCE", "CHN_HFCE"] && io.va_cats == ["VA"]
        @test io.x ≈ [38.0, 45.0, 48.0, 36.0] atol=1e-12
        @test io.va ≈ reshape([24.0, 24.0, 32.0, 21.0], 1, 4) atol=1e-12
        @test region_block(io, "USA", "USA") ≈ [10.0 5.0; 3.0 15.0] atol=1e-12
        bt = bilateral_trade(io, "USA", "CHN")
        @test bt.intermediate ≈ 2.0 && bt.final ≈ 3.0

        # CN1/CN2 aggregation into CHN preserves destination-blocked FD & KWW accounting
        io_cn = parse_icio(joinpath(FIX, "icio_cnmx_2010.csv"); year=2010, aggregate_cn_mx=true, check=false)
        @test io_cn.regions == ["USA", "CHN"] && io_cn.sectors == ["USA_S1", "CHN_S1"]
        @test io_cn.Z[2, 1] ≈ 1.0 && io_cn.Z[2, 2] ≈ 17.0
        @test io_cn.fd_cats == ["USA_HFCE", "CHN_HFCE"] && io_cn.Y ≈ [20.0 4.0; 3.0 30.0]
        ed = export_decomposition(io_cn, "USA")
        @test ed.gross_exports ≈ 7.0 atol=1e-10
        @test ed.dva + ed.rdv + ed.fva + ed.pdc ≈ 7.0 atol=1e-10
        @test ed.terms[1] > 0.0
        @test nregions(parse_icio(joinpath(FIX, "icio_cnmx_2010.csv"); aggregate_cn_mx=false)) == 3
    end

    @testset "2. parse_icio real-world edge labels: TXS_INT_FNL, *_TLS & DISC (IO-H2, M-7)" begin
        # Real OECD ICIO v2018 rows (TXS_INT_FNL, USA_TLS, CHN_TLS, VALU) + DISC column
        csv_v18 = """
        "","USA_S1","USA_S2","CHN_S1","CHN_S2","USA_HFCE","CHN_HFCE","DISC","OUT"
        "USA_S1",10,5,1,0,20,2,0,38
        "USA_S2",3,15,0,1,25,1,0,45
        "CHN_S1",0,1,12,4,1,30,0,48
        "CHN_S2",1,0,3,10,2,20,0,36
        "USA_TLS",2,2,0,0,0,0,0,4
        "CHN_TLS",0,0,2,1,0,0,0,3
        "TXS_INT_FNL",2,2,2,2,0,0,0,8
        "VALU",20,20,28,18,0,0,0,86
        "OUT",38,45,48,36,48,53,0,268
        """
        io_v18 = _parse_icio_csv_text(csv_v18; year=2018, check=true)
        @test nregions(io_v18) == 2 && nsectors(io_v18) == 2
        @test size(io_v18.Z) == (4, 4) && size(io_v18.Y) == (4, 3)
        @test io_v18.va_cats == ["USA_TLS", "CHN_TLS", "TXS_INT_FNL", "VALU"]
        @test io_v18.fd_cats == ["USA_HFCE", "CHN_HFCE", "ALL_DISC"]
        # M-7 parity: DISC column must NOT zero out bilateral final exports or KWW term 1!
        bt = bilateral_trade(io_v18, "USA", "CHN")
        @test bt.intermediate ≈ 2.0 atol=1e-12
        @test bt.final ≈ 3.0 atol=1e-12
        ed = export_decomposition(io_v18, "USA")
        @test ed.gross_exports ≈ 5.0 atol=1e-10
        @test ed.terms[1] > 0.0
        @test vec(sum(ed.by_sector; dims=2)) ≈ gross_exports(io_v18, "USA") atol=1e-10

        # Missing VA row derives single VA row from column balance
        csv_nova = """
        ,USA_S1,USA_S2,USA_HFCE,OUT
        USA_S1,10,5,25,40
        USA_S2,4,10,36,50
        OUT,40,50,61,151
        """
        io_nv = _parse_icio_csv_text(csv_nova; check=true)
        @test io_nv.va_cats == ["VA"]
        @test io_nv.va ≈ [26.0 35.0] atol=1e-12

        # Year inference & directory selection + errors
        @test MacroEconometricModels._icio_year_from_name("ICIO2023_2016.csv") == 2016
        @test MacroEconometricModels._icio_year_from_name("no_year.csv") === nothing
        mktempdir() do dir
            cp(joinpath(FIX, "icio_toy_2010.csv"), joinpath(dir, "ICIO2016_2010.csv"))
            @test parse_icio(dir; year=2010, check=true).year == 2010
            @test_throws ArgumentError parse_icio(dir)
            @test_throws ArgumentError parse_icio(joinpath(dir, "missing.csv"))
            @test_throws ArgumentError parse_icio(joinpath(dir, "x.foo"))
        end
    end

    @testset "3. parse_wiod matrix core, ROM->ROU, naming modes & error stubs (M-5)" begin
        A = _wiod_toy_matrix(; include_rom=true, include_totals=true)
        io = _parse_wiod_matrix(A; year=nothing, last_interind_code="c2", check=true)
        @test io.source == "WIOD 2013" && io.year == 2010
        @test io.regions == ["ROU", "CHN"] # ROM normalized to ROU
        @test io.sectors == ["ROU_AtB", "ROU_MtB", "CHN_AtB", "CHN_MtB"]
        @test io.x ≈ [38.0, 45.0, 48.0, 36.0] atol=1e-12
        @test io.va_cats == ["Value added"] # r60/r69 totals dropped

        # names=:full and names=:c_codes modes
        io_f = _parse_wiod_matrix(A; year=2010, last_interind_code="c2", names=:full)
        @test io_f.sectors == ["ROU_Agriculture", "ROU_Manufacturing", "CHN_Agriculture", "CHN_Manufacturing"]
        io_c = _parse_wiod_matrix(A; year=2010, last_interind_code="c2", names=:c_codes)
        @test io_c.sectors == ["ROU_c1", "ROU_c2", "CHN_c1", "CHN_c2"]

        # Missing VA row fallback
        io_nv = _parse_wiod_matrix(_wiod_toy_matrix(; drop_va=true); year=2010,
                                   last_interind_code="c2", check=true)
        @test io_nv.va_cats == ["VA"]
        @test io_nv.va ≈ [24.0 24.0 32.0 21.0] atol=1e-12

        @test_throws ArgumentError _parse_wiod_matrix(A; last_interind_code="c2", names=:bogus)
        @test_throws ArgumentError _parse_wiod_matrix(A; last_interind_code="c99")
        @test_throws ArgumentError _parse_wiod_matrix(fill(missing, 4, 4))
        @test MacroEconometricModels._wiod_year_from_name("wiot09_row_apr12.xlsx") == 2009
        @test MacroEconometricModels._wiod_year_from_name("wiot95_row_apr12.xlsx") == 1995

        # Extension-absent empty generic hooks (L-05) + string sheet= accepted without MethodError (M-5) + .xls error
        @test Base.get_extension(MacroEconometricModels, :MacroEconometricModelsZipFileExt) === nothing
        @test Base.get_extension(MacroEconometricModels, :MacroEconometricModelsXLSXExt) === nothing
        @test isempty(methods(MacroEconometricModels._parse_zip_io_ext))
        @test isempty(methods(MacroEconometricModels._zip_member_text_ext))
        @test isempty(methods(MacroEconometricModels._zip_member_names_ext))
        @test isempty(methods(MacroEconometricModels._parse_xlsx_io_ext))
        @test isempty(methods(MacroEconometricModels._xlsx_sheet_matrix_ext))
        mktempdir() do dir
            zp = joinpath(dir, "t.zip"); touch(zp)
            e_z = try parse_icio(zp); nothing catch e; e end
            @test e_z isa ArgumentError && occursin("ZipFile", sprint(showerror, e_z))
            e_zg = try parse_io(zp); nothing catch e; e end
            @test e_zg isa ArgumentError && occursin("ZipFile", sprint(showerror, e_zg))

            xp = joinpath(dir, "t.xlsx"); touch(xp)
            e_x1 = try parse_wiod(xp); nothing catch e; e end
            @test e_x1 isa ArgumentError && occursin("XLSX", sprint(showerror, e_x1))
            e_x2 = try parse_wiod(xp; sheet="WIOT"); nothing catch e; e end
            @test e_x2 isa ArgumentError && occursin("XLSX", sprint(showerror, e_x2))
            e_xg = try parse_io(xp); nothing catch e; e end
            @test e_xg isa ArgumentError && occursin("XLSX", sprint(showerror, e_xg))

            xls = joinpath(dir, "old.xls"); touch(xls)
            e_xls = try parse_wiod(xls); nothing catch e; e end
            @test e_xls isa ArgumentError && occursin(".xls", sprint(showerror, e_xls))
        end
    end
end
