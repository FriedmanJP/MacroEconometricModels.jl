# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

using Test, MacroEconometricModels
using ZipFile, XLSX

@testset "Parser extensions" begin
    begin
        ext = Base.get_extension(MacroEconometricModels, :MacroEconometricModelsZipFileExt)
        @test ext !== nothing
        # build a tiny zip with one csv and parse it
        dir = mktempdir(); zp = joinpath(dir, "t.zip")
        w = ZipFile.Writer(zp); f = ZipFile.addfile(w, "io.csv")
        print(f, "150.0,500.0,350.0\n200.0,100.0,1700.0\n"); close(w)
        io = MacroEconometricModels._parse_zip_io(zp; n_sectors=2, n_fd=1, member="io.csv")
        @test io.x ≈ [1000.0, 2000.0]
        # G-15 (#254): zip-bomb guard — a member declaring more than max_uncompressed
        # bytes is refused before it is read into memory.
        @test_throws DataValidationError MacroEconometricModels._parse_zip_io(
            zp; n_sectors=2, n_fd=1, member="io.csv", max_uncompressed=3)
    end

    begin
        ext = Base.get_extension(MacroEconometricModels, :MacroEconometricModelsXLSXExt)
        @test ext !== nothing
        dir = mktempdir(); xp = joinpath(dir, "t.xlsx")
        XLSX.openxlsx(xp, mode="w") do xf
            s = xf[1]
            s["A1"] = 150.0; s["B1"] = 500.0; s["C1"] = 350.0
            s["A2"] = 200.0; s["B2"] = 100.0; s["C2"] = 1700.0
        end
        io = MacroEconometricModels._parse_xlsx_io(xp; n_sectors=2, n_fd=1)
        @test io.x ≈ [1000.0, 2000.0]
    end
end
