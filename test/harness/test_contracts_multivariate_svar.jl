# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

@testset "Contracts: Multivariate (Part 2: Factor/Nowcast/SVAR/NG)" begin
    entries = contract_entries(:multivariate)
    mid = cld(length(entries), 2)
    for e in entries[(mid + 1):end]
        run_contract_entry(e)
    end
end
