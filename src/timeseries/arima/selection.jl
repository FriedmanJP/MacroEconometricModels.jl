# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Automatic order selection for ARMA/ARIMA models via information criteria.
"""


# =============================================================================
# Order Selection
# =============================================================================

"""
    select_arima_order(y, max_p, max_q; criterion=:bic, d=0, method=:css_mle, include_intercept=true)

Automatically select ARMA/ARIMA order via grid search over information criteria.

Searches over p ∈ 0:max_p and q ∈ 0:max_q, fits each model, and selects the
order that minimizes the specified information criterion.

# Arguments
- `y`: Time series vector
- `max_p`: Maximum AR order to consider
- `max_q`: Maximum MA order to consider

# Keyword Arguments
- `criterion::Symbol=:bic`: Selection criterion (`:aic`, `:aicc`, or `:bic`)
- `d::Int=0`: Integration order for ARIMA (`0` = ARMA)
- `method::Symbol=:css_mle`: Estimation method (`:css`, `:mle`, or `:css_mle`)
- `include_intercept::Bool=true`: Whether to include constant term

# Returns
`ARIMAOrderSelection` with `criterion`-selected `best_p`, `best_q`, `best_model`,
plus AIC/AICc/BIC matrices and best AIC/BIC models.

# Examples
```julia
y = randn(200)
result = select_arima_order(y, 3, 3; criterion=:bic)
println("Best order: p=\$(result.best_p), q=\$(result.best_q)")
best_model = result.best_model
```
"""
function select_arima_order(y::AbstractVector{T}, max_p::Int, max_q::Int;
                            criterion::Symbol=:bic, d::Int=0, method::Symbol=:css_mle,
                            include_intercept::Bool=true) where {T<:AbstractFloat}
    _validate_data(y, "y")
    max_p < 0 && throw(ArgumentError("max_p must be non-negative"))
    max_q < 0 && throw(ArgumentError("max_q must be non-negative"))
    d < 0 && throw(ArgumentError("d must be non-negative"))
    criterion ∉ (:aic, :aicc, :bic) && throw(ArgumentError("criterion must be :aic, :aicc, or :bic, got :$criterion"))

    y_vec = Vector{T}(y)

    # Difference if needed
    y_work = d > 0 ? _difference(y_vec, d) : y_vec

    # Initialize IC matrices with Inf
    aic_matrix = fill(T(Inf), max_p + 1, max_q + 1)
    aicc_matrix = fill(T(Inf), max_p + 1, max_q + 1)
    bic_matrix = fill(T(Inf), max_p + 1, max_q + 1)
    m_max = max(max_p, max_q)   # common CSS conditioning bound across all candidate orders

    # Store fitted models
    models = Dict{Tuple{Int,Int}, AbstractARIMAModel}()

    # Grid search
    for p in 0:max_p
        for q in 0:max_q
            try
                # Fit model (suppress candidate-search diagnostics)
                model = _suppress_warnings() do
                    if d == 0
                        estimate_arma(y_work, p, q; method=method, include_intercept=include_intercept)
                    else
                        estimate_arima(y_vec, p, d, q; method=method, include_intercept=include_intercept)
                    end
                end

                # Store IC values (matrix is 1-indexed, p and q are 0-indexed)
                if method == :css
                    # Score every order on the common window so IC differences reflect fit +
                    # penalty only, not the order-dependent effective sample.
                    aic_matrix[p + 1, q + 1] = _css_ic(model, m_max, :aic, include_intercept)
                    aicc_matrix[p + 1, q + 1] = _css_ic(model, m_max, :aicc, include_intercept)
                    bic_matrix[p + 1, q + 1] = _css_ic(model, m_max, :bic, include_intercept)
                else
                    aic_matrix[p + 1, q + 1] = model.aic
                    aicc_matrix[p + 1, q + 1] = _arima_ic(model, :aicc)
                    bic_matrix[p + 1, q + 1] = model.bic
                end
                models[(p, q)] = model

            catch e
                (_is_optimizer_fallback_error(e) || e isa DataValidationError || e isa SpecificationError) || rethrow(e)
                # Model failed to fit - leave as Inf
                @debug "Failed to fit ARMA($p,$q): $e"
                continue
            end
        end
    end

    # Guard: if no models fitted successfully, throw informative error
    if isempty(models)
        throw(ArgumentError(
            "All ARMA(p,q) fits failed for p ∈ 0:$max_p, q ∈ 0:$max_q. " *
            "Check that the input series has sufficient length, no NaN/Inf values, " *
            "and adequate variation."))
    end

    # Find best orders
    aic_idx = argmin(aic_matrix)
    bic_idx = argmin(bic_matrix)
    aicc_idx = argmin(aicc_matrix)

    best_p_aic = aic_idx[1] - 1  # Convert back to 0-indexed
    best_q_aic = aic_idx[2] - 1
    best_p_bic = bic_idx[1] - 1
    best_q_bic = bic_idx[2] - 1

    # Get best models
    best_model_aic = models[(best_p_aic, best_q_aic)]
    best_model_bic = models[(best_p_bic, best_q_bic)]

    if criterion === :aic
        best_p, best_q, best_model = best_p_aic, best_q_aic, best_model_aic
    elseif criterion === :aicc
        if isinf(aicc_matrix[aicc_idx])
            throw(ArgumentError(
                "No candidate ARMA(p,q) model had sufficient effective observations for finite AICc."))
        end
        best_p, best_q = aicc_idx[1] - 1, aicc_idx[2] - 1
        best_model = models[(best_p, best_q)]
    else
        best_p, best_q, best_model = best_p_bic, best_q_bic, best_model_bic
    end

    ARIMAOrderSelection(best_p_aic, best_q_aic, best_p_bic, best_q_bic,
                        aic_matrix, bic_matrix, best_model_aic, best_model_bic,
                        criterion, best_p, best_q, best_model, aicc_matrix)
end

select_arima_order(y::AbstractVector, max_p::Int, max_q::Int; kwargs...) =
    select_arima_order(Float64.(y), max_p, max_q; kwargs...)

"""
    _css_ic(model, m_max, criterion, include_intercept) -> ic

Recompute a CSS information criterion on a COMMON conditioning window `t = m_max+1 … n` so it
is comparable across candidate orders. The `:css` conditional log-likelihood is evaluated over
`n - max(p,q)` observations, a window that varies by order; scoring every candidate on the
same `n - m_max` window (with `m_max = max(max_p, max_q)`) removes the changing-sample
contamination from the AIC/BIC differences. Falls back to the model's own IC if the common
window would be empty.
"""
function _css_ic(model::AbstractARIMAModel, m_max::Int, criterion::Symbol, include_intercept::Bool)
    res = model.residuals
    T = eltype(res)
    n = length(res)
    k = _count_params(model.p, model.q; include_intercept=include_intercept)
    if m_max + 1 > n
        return _arima_ic(model, criterion)
    end
    r = @view res[(m_max + 1):end]
    N = length(r)
    sigma2 = sum(abs2, r) / N
    sigma2 <= zero(T) && return T(Inf)
    loglik = -T(N) / 2 * (log(T(2π) * sigma2) + one(T))
    if criterion === :aic
        return -2 * loglik + 2 * k
    elseif criterion === :aicc
        return N > k + 1 ? (-2 * loglik + 2 * k + T(2 * k * (k + 1)) / T(N - k - 1)) : T(Inf)
    else
        return -2 * loglik + k * log(T(N))
    end
end

"""Evaluate `:aic`, `:aicc`, or `:bic` for an already-estimated ARIMA model."""
function _arima_ic(model::AbstractARIMAModel, criterion::Symbol)
    T = eltype(model.residuals)
    if criterion === :aic
        return T(model.aic)
    elseif criterion === :bic
        return T(model.bic)
    elseif criterion === :aicc
        k = dof(model)
        N = max(length(model.residuals) - _arima_css_offset(model), 0)
        return N > k + 1 ? T(model.aic) + T(2 * k * (k + 1)) / T(N - k - 1) : T(Inf)
    else
        throw(ArgumentError("criterion must be :aic, :aicc, or :bic, got :$criterion"))
    end
end

# =============================================================================
# Convenience Functions
# =============================================================================

"""
    auto_arima(y; max_p=5, max_q=5, max_d=2, criterion=:bic, method=:css_mle,
               include_intercept=true, stepwise=true)

Automatically select and fit the best ARIMA model.

Performs order selection over p, d, and q using the specified criterion.
For integration order d, uses unit root test heuristics.

# Arguments
- `y`: Time series vector

# Keyword Arguments
- `max_p::Int=5`: Maximum AR order
- `max_q::Int=5`: Maximum MA order
- `max_d::Int=2`: Maximum integration order
- `criterion::Symbol=:bic`: Selection criterion (`:aic`, `:aicc`, or `:bic`)
- `method::Symbol=:css_mle`: Estimation method (`:css`, `:mle`, or `:css_mle`)
- `include_intercept::Bool=true`: Whether to include a constant term
- `stepwise::Bool=true`: If `true`, use Hyndman-Khandakar (2008) stepwise search;
  if `false`, use exhaustive grid search over all `(p, q)` combinations.

# Returns
Best fitted ARIMAModel or ARMAModel.

# Examples
```julia
y = cumsum(randn(200))
model = auto_arima(y)
println(model)
```

# References
- Hyndman, R. J., & Khandakar, Y. (2008). Automatic time series forecasting:
  the forecast package for R. *Journal of Statistical Software* 27(3): 1–22.
"""
function auto_arima(y::AbstractVector{T}; max_p::Int=5, max_q::Int=5, max_d::Int=2,
                    criterion::Symbol=:bic, method::Symbol=:css_mle,
                    include_intercept::Bool=true, stepwise::Bool=true) where {T<:AbstractFloat}
    _validate_data(y, "y")
    max_p < 0 && throw(ArgumentError("max_p must be non-negative"))
    max_q < 0 && throw(ArgumentError("max_q must be non-negative"))
    max_d < 0 && throw(ArgumentError("max_d must be non-negative"))
    criterion in (:aic, :aicc, :bic) ||
        throw(ArgumentError("criterion must be :aic, :aicc, or :bic, got :$criterion"))
    y_vec = Vector{T}(y)

    # Simple heuristic for d: difference until series appears stationary
    # (based on variance reduction)
    d_best = _select_d_heuristic(y_vec, max_d)

    if stepwise
        return _stepwise_arima(y_vec, max_p, max_q, d_best; criterion=criterion,
                               method=method, include_intercept=include_intercept)
    end

    # Exhaustive grid search honors :aic, :aicc, and :bic directly via select_arima_order
    result = select_arima_order(y_vec, max_p, max_q; criterion=criterion, d=d_best,
                                method=method, include_intercept=include_intercept)

    result.best_model
end

auto_arima(y::AbstractVector; kwargs...) = auto_arima(Float64.(y); kwargs...)

# =============================================================================
# Stepwise Search (Hyndman & Khandakar, 2008)
# =============================================================================

"""
    _stepwise_arima(y, max_p, max_q, d; criterion, method, include_intercept) -> AbstractARIMAModel

Stepwise model selection following Hyndman & Khandakar (2008).

Starts from seed models (0,0), (1,0), (0,1), (2,2), then iteratively explores
neighbors that differ by ±1 in p or q until no improvement is found.
"""
function _stepwise_arima(y::Vector{T}, max_p::Int, max_q::Int, d::Int;
                         criterion::Symbol=:bic, method::Symbol=:css_mle,
                         include_intercept::Bool=true) where {T<:AbstractFloat}
    y_work = d > 0 ? _difference(y, d) : y
    m_max = max(max_p, max_q)   # common CSS conditioning bound across all candidate orders

    # Cache: (p,q) => (ic_value, model)
    cache = Dict{Tuple{Int,Int}, Tuple{T, AbstractARIMAModel}}()

    function _fit_and_cache(p::Int, q::Int)
        haskey(cache, (p, q)) && return cache[(p, q)]
        # Parenthesize: && binds tighter than ||, so without the parens `return nothing`
        # only fired when q > max_q, not for the earlier disjuncts (audit R-23 / #117).
        (p < 0 || q < 0 || p > max_p || q > max_q) && return nothing
        try
            model = _suppress_warnings() do
                if d == 0
                    estimate_arma(y_work, p, q; method=method, include_intercept=include_intercept)
                else
                    estimate_arima(y, p, d, q; method=method, include_intercept=include_intercept)
                end
            end
            ic = method == :css ? _css_ic(model, m_max, criterion, include_intercept) :
                                  _arima_ic(model, criterion)
            cache[(p, q)] = (ic, model)
            return (ic, model)
        catch _err
            (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err)
            return nothing
        end
    end

    # Seed models: (0,0), (1,0), (0,1), (2,2)
    seeds = [(0, 0), (1, 0), (0, 1), (2, 2)]
    # Filter seeds within bounds
    filter!(s -> s[1] <= max_p && s[2] <= max_q, seeds)

    best_ic = T(Inf)
    best_model = nothing
    best_pq = (0, 0)

    for (p, q) in seeds
        result = _fit_and_cache(p, q)
        if result !== nothing && result[1] < best_ic
            best_ic = result[1]
            best_model = result[2]
            best_pq = (p, q)
        end
    end

    if best_model === nothing
        throw(ArgumentError(
            "All seed ARMA models failed to fit. " *
            "Check that the input series has sufficient length, no NaN/Inf values, " *
            "and adequate variation."))
    end

    # Stepwise search: explore ±1 neighbors until convergence
    improved = true
    while improved
        improved = false
        p0, q0 = best_pq

        neighbors = [
            (p0 - 1, q0), (p0 + 1, q0),     # vary p
            (p0, q0 - 1), (p0, q0 + 1),     # vary q
            (p0 - 1, q0 - 1), (p0 + 1, q0 + 1),  # vary both
        ]

        for (p, q) in neighbors
            (p < 0 || q < 0 || p > max_p || q > max_q) && continue
            result = _fit_and_cache(p, q)
            if result !== nothing && result[1] < best_ic
                best_ic = result[1]
                best_model = result[2]
                best_pq = (p, q)
                improved = true
            end
        end
    end

    best_model
end

"""
    _select_d_heuristic(y, max_d) -> Int

Select the integration order `d` by iterating an Augmented Dickey-Fuller unit-root
test: difference while ADF fails to reject a unit root (p > 0.05), up to `max_d`.
Falls back to a variance-decrease rule when the (differenced) series is too short
for a reliable ADF test (< 20 observations) or the test errors.
"""
function _select_d_heuristic(y::Vector{T}, max_d::Int) where {T<:AbstractFloat}
    max_d == 0 && return 0

    y_curr = copy(y)
    for d in 0:(max_d - 1)
        length(y_curr) < 20 && return d          # too short for a reliable ADF test
        has_unit_root = try
            test_adf(y_curr; trend=:constant).pvalue > T(0.05)
        catch _err
            (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err)
            # Degenerate series → variance rule: a unit root shrinks the variance.
            var(diff(y_curr)) < T(0.9) * var(y_curr)
        end
        has_unit_root || return d                 # stationary at this order
        y_curr = diff(y_curr)
    end
    max_d
end

# =============================================================================
# IC Table Display
# =============================================================================

"""
    ic_table(result::ARIMAOrderSelection; criterion=result.criterion) -> String

Format the `(p, q)` information-criterion grid of an [`ARIMAOrderSelection`](@ref)
result as a human-readable plain-text table.

# Arguments
- `result::ARIMAOrderSelection`: Grid-search output from [`select_arima_order`](@ref).

# Keyword Arguments
- `criterion::Symbol=result.criterion`: Information criterion matrix to format (`:aic`, `:aicc`, or `:bic`).

# Returns
- `String`: Formatted multi-line table of AIC, AICc, or BIC values indexed by `p` (rows) and `q` (columns).

# See Also
[`select_arima_order`](@ref), [`ARIMAOrderSelection`](@ref)
"""
function ic_table(result::ARIMAOrderSelection{T}; criterion::Symbol=result.criterion) where {T}
    criterion in (:aic, :aicc, :bic) ||
        throw(ArgumentError("criterion must be :aic, :aicc, or :bic, got :$criterion"))
    matrix = criterion === :aic ? result.aic_matrix :
             (criterion === :aicc ? result.aicc_matrix : result.bic_matrix)
    max_p, max_q = size(matrix) .- 1

    # Build table as string
    lines = String[]
    push!(lines, "$(uppercase(string(criterion))) values for ARMA(p,q):")
    push!(lines, "")

    # Helper for formatting
    _fmt(x::Real) = isinf(x) ? "     Inf" : lpad(string(round(x, digits=2)), 8)
    _fmtint(x::Int) = lpad(string(x), 3)

    # Header
    header = "p\\q |" * join([lpad(string(q), 8) for q in 0:max_q], "")
    push!(lines, header)
    push!(lines, "-"^length(header))

    # Rows
    for p in 0:max_p
        row_vals = [_fmt(matrix[p+1, q+1]) for q in 0:max_q]
        push!(lines, _fmtint(p) * " |" * join(row_vals, ""))
    end

    join(lines, "\n")
end

