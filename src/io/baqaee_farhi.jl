# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# baqaee_farhi.jl — Domar weights helper (generalized Baqaee-Farhi lives on ProductionNetwork in bf_*.jl)

"""
    domar_weights(io) -> Vector

Domar weights `λ_i = sales_i / GDP` (gross output over GDP).
"""
domar_weights(io::IOData) = io.x ./ sum(io.va)
