# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.
#
# EV-39 (#447): Forecast combination.
#
# References: Bates & Granger (1969, ORQ) inverse-MSE weights;
# Granger & Ramanathan (1984, J. Forecasting) constrained least squares.

"""
    combine_forecasts(actual, F; method=:equal, model_names=nothing) -> ForecastCombination

Combine the columns of a `T×M` forecast matrix `F` against realized series `actual`
into a single combined series.

# Arguments
- `actual::AbstractVector{<:Real}`: Realized target series of length `T`.
- `F::AbstractMatrix{<:Real}`: `T × M` matrix whose columns are competing forecasts.

# Keyword Arguments
- `method::Symbol=:equal`: Weighting scheme — `:equal` (simple average `wᵢ = 1/M`),
  `:bates_granger` (inverse-MSE weights `wᵢ ∝ 1/MSEᵢ`, normalized to sum to one), or
  `:granger_ramanathan` (constrained least squares minimizing `‖actual − F·w‖²` subject
  to `1'w = 1`; weights may be negative).
- `model_names::Union{Nothing,AbstractVector{<:AbstractString}}=nothing`: Optional labels for the `M` forecast columns (defaults to `"Model 1"`, ..., `"Model M"`).

# Returns
- [`ForecastCombination`](@ref): Combination weights, combined series `F·w`, method, individual-model MSEs, and model names.

# Examples
```julia
comb = combine_forecasts(y, hcat(f1, f2, f3); method=:bates_granger)
comb.weights
```

# References
- Bates, J. M., & Granger, C. W. J. (1969). The Combination of Forecasts. *Operational Research Quarterly*, 20(4), 451–468.
- Granger, C. W. J., & Ramanathan, R. (1984). Improved Methods of Combining Forecasts. *Journal of Forecasting*, 3(2), 197–204.
"""
function combine_forecasts(actual::AbstractVector{<:Real}, F::AbstractMatrix{<:Real};
                           method::Symbol=:equal,
                           model_names::Union{Nothing,AbstractVector{<:AbstractString}}=nothing)
    T = float(promote_type(eltype(actual), eltype(F)))
    n, M = size(F)
    n == length(actual) || throw(DimensionMismatch("F rows must match length(actual)"))
    M >= 1 || throw(ArgumentError("need at least one forecast"))
    Fm = Matrix{T}(F)
    a = collect(T, actual)
    _validate_data(a, "actual")
    _validate_data(Fm, "F")

    mse = T[mean(abs2, a .- @view Fm[:, j]) for j in 1:M]

    w = if method === :equal
        fill(one(T) / M, M)
    elseif method === :bates_granger
        any(mse .<= 0) && throw(ArgumentError(":bates_granger requires strictly positive MSEs"))
        inv_mse = one(T) ./ mse
        inv_mse ./ sum(inv_mse)
    elseif method === :granger_ramanathan
        # min ‖a − F w‖²  s.t. 1'w = 1 via exact nullspace parameterization:
        # write w = w₀ + Z u where w₀ = (1/M)1 and columns of Z span 1⊥, so 1'w = 1
        # identically and u = pinv(F * Z) * (a - F * w₀) handles zero or collinear
        # forecast matrices cleanly with minimum-norm finite weights (zero NaN/Inf).
        if M == 1
            T[one(T)]
        else
            w0 = fill(one(T) / T(M), M)
            # Explicit orthonormal Helmert basis Z (M × (M-1)) spanning 1⊥ (1'Z = 0, Z'Z = I)
            Z = zeros(T, M, M - 1)
            @inbounds for j in 1:(M - 1)
                s = sqrt(T(j * (j + 1)))
                for i in 1:j
                    Z[i, j] = one(T) / s
                end
                Z[j + 1, j] = -T(j) / s
            end
            FZ = Fm * Z
            tol_fz = T(max(size(Fm)...)) * eps(T) * T(16) * norm(Fm)
            u = pinv(FZ; atol=tol_fz) * (a .- Fm * w0)
            w0 .+ Z * u
        end
    else
        throw(ArgumentError("method must be :equal, :bates_granger, or :granger_ramanathan; got :$method"))
    end

    combined = Fm * w
    names = model_names === nothing ? ["Model $j" for j in 1:M] : String.(model_names)
    length(names) == M || throw(ArgumentError("model_names must have $M entries"))
    ForecastCombination{T}(w, combined, method, mse, names)
end

# --- Display -----------------------------------------------------------------

function Base.show(io::IO, c::ForecastCombination{T}) where {T}
    M = length(c.weights)
    data = Matrix{Any}(undef, M, 3)
    for j in 1:M
        data[j, 1] = c.models[j]
        data[j, 2] = _fmt(c.weights[j])
        data[j, 3] = _fmt(c.mse[j])
    end
    _pretty_table(io, data;
        title = "Forecast Combination (method = :$(c.method))",
        column_labels = ["", "Weight", "MSE"],
        alignment = [:l, :r, :r])
    return nothing
end

Base.show(io::IO, ::MIME"text/plain", c::ForecastCombination) = show(io, c)
report(c::ForecastCombination) = show(stdout, c)
report(io::IO, c::ForecastCombination) = show(io, c)
