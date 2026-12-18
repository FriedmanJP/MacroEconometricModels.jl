# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Pure-Julia X-13ARIMA-SEATS seasonal adjustment engine (isolated internal submodule).

"""
    X13

Pure-Julia X-13ARIMA-SEATS seasonal adjustment submodule implementing regARIMA
estimation, automatic model selection, outlier detection, X-11 moving-average
filtering, and SEATS canonical ARIMA model-based decomposition.

# See Also
[`filter_x13`](@ref MacroEconometricModels.filter_x13), [`X13FilterResult`](@ref MacroEconometricModels.X13FilterResult)
"""
module X13

using LinearAlgebra
using Statistics
using Dates
using StatsAPI
import .._is_optimizer_fallback_error, ..DataValidationError, ..SpecificationError

include("types.jl")
include("linalg.jl")
include("lmdif.jl")
include("armafilter.jl")
include("likelihood.jl")
include("henderson.jl")
include("seasonalma.jl")
include("polynomials.jl")
include("spectrum.jl")
include("estimate.jl")
include("automodel.jl")
include("regression.jl")
include("transform.jl")
include("outliers.jl")
include("forecast.jl")
include("x11.jl")
include("seats.jl")
include("api.jl")

end # module X13
