# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
VAR model stationarity check via companion matrix eigenvalues.
"""


"""
    stationarity_summary(model::VARModel) -> VARStationarityResult

Compute companion-matrix eigenvalues and stationarity diagnostics for an estimated `VARModel`.

A VAR(p) is stationary if and only if all eigenvalues of the companion matrix
have modulus strictly less than 1. For a boolean check, use [`is_stationary`](@ref).
"""
function stationarity_summary(model::VARModel{T}) where {T}
    F = companion_matrix(model.B, nvars(model), model.p)
    eigs = eigvals(F)
    max_mod = T(maximum(abs.(eigs)))
    VARStationarityResult(max_mod < one(T), eigs, max_mod, F)
end

"""
    is_stationary(model::VARModel) -> Bool

Return `true` if all eigenvalues of the companion matrix of `model` lie strictly
inside the unit circle (`stationarity_summary(model).is_stationary`).
"""
is_stationary(model::VARModel) = stationarity_summary(model).is_stationary

"""Publication-style report for [`VARStationarityResult`](@ref) (issue #585)."""
function report(io::IO, r::VARStationarityResult)
    show(io, r)
    return r
end
report(r::VARStationarityResult) = report(stdout, r)
