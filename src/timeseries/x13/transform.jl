# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Automatic transformation selection (log vs level)

function _x13_auto_transform(y::Vector{Float64}, frequency::Int;
                              aicc_threshold::Float64=2.0)
    n = length(y)
    any(v -> v <= 0.0, y) && return (_X13_NONE, 1.0)
    spec = _X13ARIMASpec(0, 1, 1, 0, 1, 1, frequency)
    X = Matrix{Float64}(undef, n, 0)
    model_none = _X13ARIMAModel(spec)
    _x13_estimate!(model_none, y, X)
    aicc_none = model_none.aicc
    logy = log.(y)
    model_log = _X13ARIMAModel(spec)
    _x13_estimate!(model_log, logy, X)
    # Jacobian must sum over the EXACT same trailing `na` observations scored in `model_log.aicc`
    _, _, na, _, info = _x13_armafl!(copy(logy), model_log, copy(X))
    na_eff = (info == 0 && 0 < na <= n) ? na : n
    jacobian = 2.0 * sum(@view logy[(n - na_eff + 1):n])
    aicc_log = model_log.aicc + jacobian
    if aicc_log + aicc_threshold < aicc_none
        return (_X13_LOG, 0.0)
    else
        return (_X13_NONE, 1.0)
    end
end
