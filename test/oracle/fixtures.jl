# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# test/oracle/fixtures.jl — Julia-side loader for the shared CSV fixtures.
using DelimitedFiles
const ORACLE_DATA = joinpath(@__DIR__, "_data")
load_fixture(name::AbstractString) = readdlm(joinpath(ORACLE_DATA, name * ".csv"), ',', Float64)
