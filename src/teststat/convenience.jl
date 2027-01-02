# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Convenience functions: unit_root_summary(), test_all_variables().
"""


"""
    unit_root_summary(y; tests=[:adf, :kpss, :pp], trend=:constant) -> NamedTuple

Run multiple unit root and stationarity tests and return a summary.

Note on null-hypothesis directions and deterministic specifications:
- Unit-root null (H₀: unit root; low p-value rejects in favor of stationarity):
  `:adf`, `:pp`, `:za`, `:ng_perron`, `:fourier_adf`, `:dfgls`.
- Stationarity null (H₀: stationary; low p-value rejects in favor of a unit root):
  `:kpss`.
- When `trend=:none`, tests that lack a no-constant specification (`:kpss`, `:za`,
  `:ng_perron`, `:fourier_adf`, `:dfgls`) fall back to `trend=:constant`. Inspect
  `metadata(r)` on each returned result for its exact `h0`, `h1`, `tail`, and
  `deterministic` specification.

# Arguments
- `y::AbstractVector`: Time series vector

# Keyword Arguments
- `tests::Vector{Symbol}=[:adf, :kpss, :pp]`: Vector of test symbols to run (`:adf`, `:kpss`, `:pp`, `:za`, `:ng_perron`, `:fourier_adf`, `:dfgls`)
- `trend::Symbol=:constant`: Deterministic specification (`:none`, `:constant`, `:trend`) passed to each test

# Returns
NamedTuple with test results, conclusion, and summary table.

# Examples
```julia
y = cumsum(randn(200))
summary = unit_root_summary(y)
summary.conclusion  # Overall conclusion
```
"""
function unit_root_summary(y::AbstractVector{T};
                           tests::Vector{Symbol}=[:adf, :kpss, :pp],
                           trend::Symbol=:constant) where {T<:AbstractFloat}

    results = Dict{Symbol,AbstractUnitRootTest}()

    for test in tests
        if test == :adf
            results[:adf] = test_adf(y; trend=trend)
        elseif test == :kpss
            reg = trend == :none ? :constant : trend
            results[:kpss] = test_kpss(y; trend=reg)
        elseif test == :pp
            results[:pp] = test_pp(y; trend=trend)
        elseif test == :za
            reg = trend == :none ? :constant : trend
            results[:za] = test_za(y; trend=reg)
        elseif test == :ng_perron || test == :ngperron
            reg = trend == :none ? :constant : trend
            results[test] = test_ng_perron(y; trend=reg)
        elseif test == :fourier_adf
            reg = trend == :none ? :constant : trend
            results[:fourier_adf] = test_fourier_adf(y; trend=reg)
        elseif test == :dfgls
            reg = trend == :none ? :constant : trend
            results[:dfgls] = test_dfgls(y; trend=reg)
        end
    end

    # Conclusion only references tests that actually ran (issue #579: previously
    # always mentioned KPSS even when tests=[:adf,:pp]).
    has_adf  = haskey(results, :adf)
    has_kpss = haskey(results, :kpss)
    has_pp   = haskey(results, :pp)

    # Mixed H₀ directions: unit-root tests reject when p <= 0.05; KPSS flips H₀
    # (stationarity null) and rejects stationarity when p <= 0.05.
    ur_adf  = has_adf  && results[:adf].pvalue  > 0.05   # fail to reject unit root
    ur_pp   = has_pp   && results[:pp].pvalue   > 0.05
    st_kpss = has_kpss && results[:kpss].pvalue > 0.05   # fail to reject stationarity

    conclusion = if has_adf && has_kpss
        if ur_adf && !st_kpss
            "Unit root detected (ADF fails to reject, KPSS rejects stationarity)"
        elseif !ur_adf && st_kpss
            "Series appears stationary (ADF rejects unit root, KPSS fails to reject)"
        elseif ur_adf && st_kpss
            "Inconclusive (ADF and KPSS both fail to reject)"
        else
            "Conflicting results (ADF rejects unit root, KPSS rejects stationarity)"
        end
    elseif has_adf && has_pp
        if ur_adf && ur_pp
            "Unit root detected (ADF and PP both fail to reject)"
        elseif !ur_adf && !ur_pp
            "Series appears stationary (ADF and PP both reject unit root)"
        else
            "Conflicting results (ADF and PP disagree)"
        end
    elseif has_adf
        ur_adf ? "Unit root detected (ADF fails to reject)" :
                 "Series appears stationary (ADF rejects unit root)"
    elseif has_pp
        ur_pp ? "Unit root detected (PP fails to reject)" :
                "Series appears stationary (PP rejects unit root)"
    elseif has_kpss
        st_kpss ? "Series appears stationary (KPSS fails to reject)" :
                  "Unit root / non-stationarity (KPSS rejects stationarity)"
    else
        "See individual test results"
    end

    (results=results, conclusion=conclusion)
end

unit_root_summary(y::AbstractVector; kwargs...) = unit_root_summary(Float64.(y); kwargs...)

"""
    test_all_variables(Y; test=:adf, kwargs...) -> Vector

Apply unit root test to each column of Y.

# Arguments
- `Y::AbstractMatrix`: Data matrix (T × n)

# Keyword Arguments
- `test::Symbol=:adf`: Test to apply (`:adf`, `:kpss`, `:pp`, `:za`, `:ng_perron`, `:fourier_adf`, `:dfgls`, `:lm_unitroot`)
- `kwargs...`: Additional keyword arguments forwarded to the selected test

# Returns
Vector of test results, one per variable.

# Examples
```julia
Y = randn(200, 3)
Y[:, 1] = cumsum(Y[:, 1])  # Make first column non-stationary
results = test_all_variables(Y; test=:adf)
[r.pvalue for r in results]  # P-values for each variable
```
"""
function test_all_variables(Y::AbstractMatrix{T};
                            test::Symbol=:adf,
                            kwargs...) where {T<:AbstractFloat}

    n = size(Y, 2)
    results = Vector{AbstractUnitRootTest}(undef, n)

    test_func = if test == :adf
        test_adf
    elseif test == :kpss
        test_kpss
    elseif test == :pp
        test_pp
    elseif test == :za
        test_za
    elseif test == :ng_perron || test == :ngperron
        test_ng_perron
    elseif test == :fourier_adf
        test_fourier_adf
    elseif test == :dfgls
        test_dfgls
    elseif test == :lm_unitroot
        test_lm_unitroot
    else
        throw(ArgumentError("Unknown test: $test. Use :adf, :kpss, :pp, :za, :ng_perron, :fourier_adf, :dfgls, or :lm_unitroot"))
    end

    for i in 1:n
        results[i] = test_func(Y[:, i]; kwargs...)
    end

    results
end

test_all_variables(Y::AbstractMatrix; kwargs...) = test_all_variables(Float64.(Y); kwargs...)
