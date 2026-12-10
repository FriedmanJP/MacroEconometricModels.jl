# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

@testset "Contracts: Data, Math & TimeSeries" begin
    for e in contract_entries(:data, :math, :timeseries)
        run_contract_entry(e)
    end
end
