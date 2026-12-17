# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Optional IO parser extension tests (`MacroEconometricModelsZipFileExt` &
# `MacroEconometricModelsXLSXExt`), isolated in `test/ext/Project.toml` (#1022).

using Test
using MacroEconometricModels
using LinearAlgebra
using ZipFile
using XLSX
using MacroEconometricModels: nsectors, nregions

const _EXT_IO_FIX = joinpath(@__DIR__, "..", "io", "fixtures")

function _ext_wiod_toy_matrix()
    nr, nc = 11, 11
    A = Array{Any}(missing, nr, nc)

    A[3, 2] = "code"; A[3, 3] = "code"; A[3, 4] = "code"
    A[3, 5] = "AtB"; A[3, 6] = "MtB"; A[3, 7] = "AtB"; A[3, 8] = "MtB"
    A[3, 9] = "CONS"; A[3, 10] = "CONS"; A[3, 11] = "TOT"

    A[4, 2] = "sector"; A[4, 3] = "sector"; A[4, 4] = "sector"
    A[4, 5] = "Agriculture"; A[4, 6] = "Manufacturing"
    A[4, 7] = "Agriculture"; A[4, 8] = "Manufacturing"
    A[4, 9] = "Consumption"; A[4, 10] = "Consumption"; A[4, 11] = "Total"

    A[5, 2] = "region"; A[5, 3] = "region"; A[5, 4] = "region"
    A[5, 5] = "USA"; A[5, 6] = "USA"; A[5, 7] = "CHN"; A[5, 8] = "CHN"
    A[5, 9] = "USA"; A[5, 10] = "CHN"; A[5, 11] = "TOT"

    A[6, 2] = "c_code"; A[6, 3] = "c_code"; A[6, 4] = "c_code"
    A[6, 5] = "c1"; A[6, 6] = "c2"; A[6, 7] = "c1"; A[6, 8] = "c2"
    A[6, 9] = "c37"; A[6, 10] = "c37"; A[6, 11] = "TOTAL"

    A[1, 1] = "WIOT for 2010"
    A[3, 1] = "(industry-by-industry)"
    A[4, 1] = "(millions of US\$)"

    labs = [
        ("AtB", "Agriculture", "USA", "c1", [10, 5, 1, 0, 20, 2, 38]),
        ("MtB", "Manufacturing", "USA", "c2", [3, 15, 0, 1, 25, 1, 45]),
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
    A[11, 1] = "VA"; A[11, 2] = "Value added"; A[11, 3] = ""; A[11, 4] = "r45"
    for (k, v) in enumerate([24, 24, 32, 21, 0, 0, 101])
        A[11, 4 + k] = Float64(v)
    end
    return A
end

@testset "IO Extensions (ZipFile & XLSX)" begin
    @testset "Core _parse_zip_io & _parse_xlsx_io + zip-bomb guard (#254)" begin
        ext_zip = Base.get_extension(MacroEconometricModels, :MacroEconometricModelsZipFileExt)
        @test ext_zip !== nothing
        # L-05: Empty generic hooks registered by extension (zero method overwrites)
        @test hasmethod(MacroEconometricModels._parse_zip_io_ext, Tuple{AbstractString})
        @test hasmethod(MacroEconometricModels._zip_member_text_ext, Tuple{AbstractString})
        @test hasmethod(MacroEconometricModels._zip_member_names_ext, Tuple{AbstractString})
        mktempdir() do dir
            zp = joinpath(dir, "t.zip")
            w = ZipFile.Writer(zp)
            f = ZipFile.addfile(w, "io.csv")
            print(f, "150.0,500.0,350.0\n200.0,100.0,1700.0\n")
            close(w)
            io = MacroEconometricModels._parse_zip_io(zp; n_sectors=2, n_fd=1, member="io.csv")
            @test io.x ≈ [1000.0, 2000.0]
            # Default n_sectors=0 & first-member auto-selection
            io_def = parse_io(zp; source=:generic, n_fd=1)
            @test io_def.x ≈ [1000.0, 2000.0]
            @test_throws DataValidationError MacroEconometricModels._parse_zip_io(
                zp; n_sectors=2, n_fd=1, member="io.csv", max_uncompressed=3)
            # Honest error when calling parse_io with downloader-only source even with ZipFile loaded
            @test_throws ArgumentError parse_io(zp; source=:exiobase3)
            @test_throws ArgumentError parse_io(zp; source=:gloria)
        end

        ext_xlsx = Base.get_extension(MacroEconometricModels, :MacroEconometricModelsXLSXExt)
        @test ext_xlsx !== nothing
        @test hasmethod(MacroEconometricModels._parse_xlsx_io_ext, Tuple{AbstractString})
        @test hasmethod(MacroEconometricModels._xlsx_sheet_matrix_ext, Tuple{AbstractString})
        mktempdir() do dir
            xp = joinpath(dir, "t.xlsx")
            XLSX.openxlsx(xp, mode="w") do xf
                s = xf[1]
                s["A1"] = 150.0; s["B1"] = 500.0; s["C1"] = 350.0
                s["A2"] = 200.0; s["B2"] = 100.0; s["C2"] = 1700.0
            end
            io = MacroEconometricModels._parse_xlsx_io(xp; n_sectors=2, n_fd=1)
            @test io.x ≈ [1000.0, 2000.0]
            @test parse_io(xp; source=:generic, n_fd=1).x ≈ [1000.0, 2000.0]
        end
    end

    @testset "parse_icio zip (ZipFile extension)" begin
        ext = Base.get_extension(MacroEconometricModels, :MacroEconometricModelsZipFileExt)
        @test ext !== nothing
        mktempdir() do dir
            zp = joinpath(dir, "ICIO_v2023_2010-2011.zip")
            csv = read(joinpath(_EXT_IO_FIX, "icio_toy_2010.csv"), String)
            w = ZipFile.Writer(zp)
            f1 = ZipFile.addfile(w, "ICIO2023_2010.csv"); print(f1, csv)
            f2 = ZipFile.addfile(w, "ICIO2023_2011.csv"); print(f2, csv)
            close(w)

            io = parse_icio(zp; year=2010, check=true)
            @test nregions(io) == 2 && nsectors(io) == 2 && io.year == 2010
            @test io.x ≈ [38.0, 45.0, 48.0, 36.0]

            # Multi-year member auto-selection by year= and explicit member=
            io11 = parse_icio(zp; year=2011, check=true)
            @test io11.year == 2011 && io11.Z ≈ io.Z
            io2 = parse_icio(zp; member="ICIO2023_2010.csv", check=false)
            @test io2.Z ≈ io.Z
            @test_throws ArgumentError parse_icio(zp; member="nope.csv")
            @test_throws ArgumentError parse_icio(zp; year=1999)
        end
    end

    @testset "parse_wiod xlsx (XLSX extension, numeric & string sheet M-5)" begin
        ext = Base.get_extension(MacroEconometricModels, :MacroEconometricModelsXLSXExt)
        @test ext !== nothing
        mktempdir() do dir
            xp = joinpath(dir, "wiot10_row_toy.xlsx")
            A = _ext_wiod_toy_matrix()
            XLSX.openxlsx(xp, mode="w") do xf
                s = xf[1]
                XLSX.rename!(s, "WIOT")
                for i in 1:size(A, 1), j in 1:size(A, 2)
                    v = A[i, j]
                    (v === missing || v === nothing) && continue
                    s[i, j] = v
                end
            end

            io = parse_wiod(xp; year=2010, last_interind_code="c2", check=true)
            @test nregions(io) == 2
            @test io.x ≈ [38.0, 45.0, 48.0, 36.0] atol=1e-12

            # M-5: String sheet name supported (no MethodError!)
            io_str = parse_wiod(xp; year=2010, sheet="WIOT", last_interind_code="c2", check=true)
            @test io_str.Z ≈ io.Z && io_str.x ≈ io.x

            io2 = parse_wiod(dir; year=2010, last_interind_code="c2", check=false)
            @test io2.Z ≈ io.Z

            @test MacroEconometricModels._wiod_year_from_name("wiot09_row_apr12.xlsx") == 2009
            @test MacroEconometricModels._wiod_year_from_name("wiot10.xlsx") == 2010
            @test_throws ArgumentError parse_wiod(dir)
            @test_throws ArgumentError parse_wiod(joinpath(dir, "nope.xlsx"))
        end
    end
end
