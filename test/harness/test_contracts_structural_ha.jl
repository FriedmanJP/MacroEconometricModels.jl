# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

@testset "Contracts: Heterogeneous-Agent, SSJ, DCEGM, OLG & CT" begin
    for e in contract_entries(:structural_ha)
        run_contract_entry(e)
    end
end
