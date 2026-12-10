# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

@testset "Contracts: Structural DSL, RA DSGE, RI & Counterfactual" begin
    for e in contract_entries(:structural_dsl_ra)
        run_contract_entry(e)
    end
end
