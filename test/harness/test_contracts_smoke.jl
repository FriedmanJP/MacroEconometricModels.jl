# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# :unit tier contract smoke gate (TEST-02, #1019): verifies 100% registry
# membership across the 442 serializable types and exercises all 6 universal
# parametric contract gates on cached worker fixtures (keeps :unit < 60 s).

using Tables

@testset "TEST-02 (#1019): Universal Contract Harnesses Smoke Gate" begin
    @testset "Registry completeness (100% of _SERIALIZABLE_TYPES)" begin
        reg = Set(keys(MacroEconometricModels._SERIALIZABLE_TYPES))
        cat_names = [e.name for e in all_contract_entries() if e.serial]
        @test length(cat_names) == length(unique(cat_names))
        cat = Set(cat_names)
        @test isempty(setdiff(reg, cat))
        @test isempty(setdiff(cat, reg))
    end

    @testset "All 6 contract gates on cached worker fixtures" begin
        # 1. RegModel: StatsAPI + Tables + Serial v2 (:full) + Reporting + Plotting
        reg = fixture_reg()
        contract_statsapi(reg)
        contract_tables(reg)
        contract_serialization_v2(reg; mode=:full)
        contract_reporting(reg; expect_table=true)
        contract_plotting(reg)

        # 2. VARModel: StatsAPI + O(1) Tables + Serial v2 + Reporting
        vm = fixture_var()
        contract_statsapi(vm)
        contract_tables(vm; check_o1_schema=true)
        contract_serialization_v2(vm)
        contract_reporting(vm; expect_table=true)

        # 3. BVARPosterior: Serial v2 + Repro v2 with reproduce()
        bv = fixture_bvar()
        contract_serialization_v2(bv)
        contract_repro(bv; check_reproduce=true)

        # 4. O(1)-in-rows Tables.schema on large bundled FRED-MD dataset (804 x 114)
        fred = fixture_fred_md()
        Tables.schema(fred)
        @test (@allocated Tables.schema(fred)) <= 512 + 256 * (size(fred.data, 2) + 1)

        # 5. Seeded bootstrap ImpulseResponse: Repro v2 + 1T == NT parallel invariance + Plotting
        boot_fn = () -> irf(vm, 6; ci_method=:bootstrap, seed=77, n_boot=16)
        ir = boot_fn()
        contract_repro(ir, vm; check_reproduce=true, parallel_fn=boot_fn)
        contract_plotting(ir)
    end
end
