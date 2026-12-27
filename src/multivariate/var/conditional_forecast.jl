# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Conditional forecasting / scenario analysis for VAR and BVAR models (T241 / #340).

Implements Waggoner & Zha (1999): constrain selected variables to specified paths over
the forecast horizon, and draw the future **structural** shocks from the conditional
distribution those constraints imply. The remaining (unconstrained) shock directions
stay random, so the conditional forecast carries genuine uncertainty rather than a
single deterministic path.

Provides:
- `ForecastCondition` / `forecast_condition` — one constraint on (variable, horizon)
- `ConditionalForecast` — the result container (an `AbstractForecastResult`)
- `conditional_forecast(::VARModel, ...)` / `conditional_forecast(::BVARPosterior, ...)`

References:
- Waggoner, D. F. & Zha, T. (1999). Conditional Forecasts in Dynamic Multivariate Models.
  *Review of Economics and Statistics*, 81(4), 639-651.
- Antolín-Díaz, J., Petrella, I. & Rubio-Ramírez, J. F. (2021). Structural Scenario
  Analysis with SVARs. *Journal of Monetary Economics*, 117, 798-815.
"""


# =============================================================================
# ForecastCondition
# =============================================================================

"""
    ForecastCondition{T}

One conditioning restriction: `variable` takes `value` at forecast `horizon`.

`sd == 0` is a **hard** condition (the path is hit exactly). `sd > 0` is a **soft**
condition — the restriction is treated as a noisy observation with standard deviation
`sd`, so the conditional shock distribution shrinks toward the target instead of
pinning it, and `sd → 0` recovers the hard case.

# Fields
- `variable::Union{Int,String,Symbol}`: Column index, name string, or symbol identifying the conditioned variable.
- `horizon::Int`: Forecast horizon step (`>= 1`) at which the condition applies.
- `value::T`: Target value imposed on `variable` at `horizon`.
- `sd::T`: Conditioning standard deviation (`0` for a hard condition, `> 0` for a soft condition).

# See Also
[`forecast_condition`](@ref), [`conditional_forecast`](@ref)
"""
struct ForecastCondition{T<:AbstractFloat}
    variable::Union{Int,String,Symbol}
    horizon::Int
    value::T
    sd::T

    function ForecastCondition{T}(variable, horizon::Integer, value::Real,
                                  sd::Real=zero(T)) where {T<:AbstractFloat}
        horizon >= 1 || throw(ArgumentError("condition horizon must be ≥ 1, got $horizon"))
        sd >= 0 || throw(ArgumentError("condition sd must be non-negative, got $sd"))
        new{T}(variable, Int(horizon), T(value), T(sd))
    end
end

"""
    forecast_condition(variable, horizon, value; sd=0.0) -> ForecastCondition

Build one conditioning restriction for [`conditional_forecast`](@ref).

`variable` is a column index, name `String`, or `Symbol`. `sd=0` (the default) makes the
condition hard; a positive `sd` makes it soft (a target with tolerance).

```julia
conds = [forecast_condition("INFL", 1, 2.0),
         forecast_condition("INFL", 2, 2.0; sd=0.25)]
```
"""
forecast_condition(variable::Union{Int,String,Symbol}, horizon::Integer, value::Real;
                   sd::Real=0.0) =
    ForecastCondition{Float64}(variable, horizon, value, sd)

Base.show(io::IO, c::ForecastCondition) =
    print(io, "ForecastCondition(", repr(c.variable), ", h=", c.horizon,
          ", value=", c.value, c.sd > 0 ? ", sd=$(c.sd)" : "", ")")

# =============================================================================
# ConditionalForecast
# =============================================================================

"""
    ConditionalForecast{T} <: AbstractForecastResult{T}

Waggoner–Zha conditional forecast result with bands and implied structural shocks.

# Fields
- `forecast::Matrix{T}`: `h × n` conditional mean path.
- `ci_lower::Matrix{T}`: `h × n` lower band bounds.
- `ci_upper::Matrix{T}`: `h × n` upper band bounds.
- `horizon::Int`: Forecast horizon.
- `conf_level::T`: Nominal band coverage level.
- `varnames::Vector{String}`: Variable names.
- `conditions::Vector{ForecastCondition{T}}`: Conditioning restrictions imposed (indices resolved).
- `unconditional::Matrix{T}`: `h × n` unconditional forecast for comparison.
- `shocks::Matrix{T}`: `h × n_shocks` mean structural shocks implied by the conditions.
- `identification::Symbol`: Structural identification used (`:cholesky` or `:custom`).
- `n_draws::Int`: Number of simulation or posterior draws used for the bands.
- `manifest::Union{ReproManifest,Nothing}=nothing`: Optional reproducibility manifest (also accepted as a keyword argument in the convenience constructor).

The standard accessors `point_forecast`, `lower_bound`, `upper_bound` and
`forecast_horizon` work on this type.
- `driving_shocks`: optional subset of structural shock indices or names permitted to drive the conditional forecast path.
- `kl_divergence`: Antolín-Díaz, Petrella, and Rubio-Ramírez (2021) Kullback–Leibler divergence of the conditional shock distribution from the unconditional Gaussian prior (`NaN` when not computed).
- `kl_plausibility`: calibrated plausibility index in `[0.5, 1.0]` mapping `kl_divergence` onto an equivalent univariate Gaussian shift (`NaN` when not computed).
"""
struct ConditionalForecast{T<:AbstractFloat} <: AbstractForecastResult{T}
    forecast::Matrix{T}
    ci_lower::Matrix{T}
    ci_upper::Matrix{T}
    horizon::Int
    conf_level::T
    varnames::Vector{String}
    conditions::Vector{ForecastCondition{T}}
    unconditional::Matrix{T}
    shocks::Matrix{T}
    identification::Symbol
    n_draws::Int
    driving_shocks::Vector{Int}
    kl_divergence::T
    kl_plausibility::T
    manifest::Union{ReproManifest,Nothing}
end

ConditionalForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, varnames,
                       conditions, unconditional, shocks, identification, n_draws,
                       manifest::Union{ReproManifest,Nothing}) where {T<:AbstractFloat} =
    ConditionalForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, varnames,
                           conditions, unconditional, shocks, identification, n_draws,
                           collect(1:size(shocks, 2)), T(NaN), T(NaN), manifest)

ConditionalForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, varnames,
                       conditions, unconditional, shocks, identification, n_draws;
                       manifest=nothing) where {T<:AbstractFloat} =
    ConditionalForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, varnames,
                           conditions, unconditional, shocks, identification, n_draws,
                           collect(1:size(shocks, 2)), T(NaN), T(NaN), manifest)

ConditionalForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, varnames,
                       conditions, unconditional, shocks, identification, n_draws,
                       driving_shocks::Vector{Int}, kl_divergence::Real, kl_plausibility::Real;
                       manifest=nothing) where {T<:AbstractFloat} =
    ConditionalForecast{T}(forecast, ci_lower, ci_upper, horizon, conf_level, varnames,
                           conditions, unconditional, shocks, identification, n_draws,
                           driving_shocks, T(kl_divergence), T(kl_plausibility), manifest)

function Base.show(io::IO, fc::ConditionalForecast{T}) where {T}
    n_vars = length(fc.varnames)
    ci_pct = round(Int, 100 * fc.conf_level)
    n_hard = count(c -> c.sd == 0, fc.conditions)

    spec = Any[
        "Horizon"        fc.horizon;
        "Variables"      n_vars;
        "Conditions"     "$(length(fc.conditions)) ($(n_hard) hard)";
        "Identification" string(fc.identification);
        "Driving shocks" (length(fc.driving_shocks) == n_vars ? "all ($n_vars)" : string(fc.driving_shocks));
        "KL divergence"  (isnan(fc.kl_divergence) ? "—" : _fmt(fc.kl_divergence));
        "KL plausibility" (isnan(fc.kl_plausibility) ? "—" : _fmt(fc.kl_plausibility));
        "Draws"          fc.n_draws;
        "Conf. level"    "$(ci_pct)%"
    ]
    _pretty_table(io, spec;
        title = "Conditional Forecast (Waggoner-Zha)",
        column_labels = ["Specification", ""],
        alignment = [:l, :r],
    )

    cond = Matrix{Any}(undef, length(fc.conditions), 4)
    for (i, c) in enumerate(fc.conditions)
        cond[i, 1] = fc.varnames[c.variable]
        cond[i, 2] = c.horizon
        cond[i, 3] = _fmt(c.value)
        cond[i, 4] = c.sd == 0 ? "hard" : "soft (sd=$(_fmt(c.sd)))"
    end
    isempty(fc.conditions) || _pretty_table(io, cond;
        title = "Conditions",
        column_labels = ["Variable", "Horizon", "Value", "Type"],
        alignment = [:l, :r, :r, :l],
    )

    lo_label = _fmt_pct((1 - fc.conf_level) / 2)
    hi_label = _fmt_pct((1 + fc.conf_level) / 2)
    for vi in 1:n_vars
        data = Matrix{Any}(undef, fc.horizon, 5)
        for h in 1:fc.horizon
            data[h, 1] = h
            data[h, 2] = _fmt(fc.forecast[h, vi])
            data[h, 3] = _fmt(fc.ci_lower[h, vi])
            data[h, 4] = _fmt(fc.ci_upper[h, vi])
            data[h, 5] = _fmt(fc.unconditional[h, vi])
        end
        _pretty_table(io, data;
            title = "$(fc.varnames[vi])",
            column_labels = ["h", "Conditional", lo_label, hi_label, "Unconditional"],
            alignment = [:r, :r, :r, :r, :r],
        )
    end
    _manifest_footer(io, fc.manifest)
    return nothing
end

# =============================================================================
# Internal helpers
# =============================================================================

"""
    _cf_resolve_var(v, varnames) -> Int

Resolve a condition's variable (index, `String`, or `Symbol`) to a column index.
"""
function _cf_resolve_var(v::Union{Int,String,Symbol}, varnames::Vector{String})
    if v isa Int
        1 <= v <= length(varnames) || throw(ArgumentError(
            "condition variable index $v out of range 1:$(length(varnames))"))
        return v
    end
    name = string(v)
    idx = findfirst(==(name), varnames)
    idx === nothing && throw(ArgumentError(
        "condition variable '$name' not found. Available: $varnames"))
    return idx
end

"""
    _cf_normalize_conditions(conditions, varnames, h, ::Type{T}) -> Vector{ForecastCondition{T}}

Accept either a vector of [`ForecastCondition`](@ref) or a `Dict` keyed by
`(variable, horizon)` whose values are `value` or `(value, sd)`, and return the
resolved, horizon-validated, horizon-sorted condition list.
"""
function _cf_normalize_conditions(conditions, varnames::Vector{String}, h::Int,
                                  ::Type{T}) where {T<:AbstractFloat}
    out = ForecastCondition{T}[]
    if conditions isa AbstractDict
        for (k, v) in conditions
            (k isa Tuple && length(k) == 2) || throw(ArgumentError(
                "condition Dict keys must be (variable, horizon) tuples, got $(repr(k))"))
            var, hh = k
            val, sd = if v isa Tuple || v isa AbstractVector
                length(v) == 2 || throw(ArgumentError(
                    "condition value must be `value` or `(value, sd)`, got $(repr(v))"))
                (v[1], v[2])
            else
                (v, zero(T))
            end
            push!(out, ForecastCondition{T}(var, hh, val, sd))
        end
    elseif conditions isa AbstractVector
        for c in conditions
            c isa ForecastCondition || throw(ArgumentError(
                "condition vectors must hold ForecastCondition values, got $(typeof(c))"))
            push!(out, ForecastCondition{T}(c.variable, c.horizon, c.value, c.sd))
        end
    else
        throw(ArgumentError(
            "conditions must be a Vector{ForecastCondition} or a Dict keyed by " *
            "(variable, horizon), got $(typeof(conditions))"))
    end
    isempty(out) && throw(ArgumentError("conditions must be non-empty"))

    resolved = ForecastCondition{T}[]
    for c in out
        c.horizon <= h || throw(ArgumentError(
            "condition horizon $(c.horizon) exceeds the forecast horizon $h"))
        push!(resolved, ForecastCondition{T}(_cf_resolve_var(c.variable, varnames),
                                             c.horizon, c.value, c.sd))
    end
    # Deterministic order (horizon, then variable) so R is reproducible across runs
    sort!(resolved; by=c -> (c.horizon, c.variable::Int))

    # Reject conflicting hard constraints on the same (variable, horizon) and deduplicate exact repeats
    cleaned = ForecastCondition{T}[]
    for c in resolved
        if !isempty(cleaned)
            prev = cleaned[end]
            if prev.horizon == c.horizon && prev.variable == c.variable &&
               prev.sd == zero(T) && c.sd == zero(T)
                tol_val = max(T(1e-12), sqrt(eps(T))) * max(one(T), abs(prev.value), abs(c.value))
                if abs(prev.value - c.value) > tol_val
                    vname = varnames[c.variable::Int]
                    throw(ArgumentError(
                        "Conflicting hard conditions on variable '$vname' at horizon $(c.horizon): " *
                        "$(prev.value) vs $(c.value)"))
                end
                continue  # identical duplicate hard condition
            end
        end
        push!(cleaned, c)
    end
    return cleaned
end

"""Validate optional orthogonal rotation matrix `Q` for conditional forecasting."""
function _cf_validate_Q(Q::Union{Nothing,AbstractMatrix}, n::Int, ::Type{T}) where {T<:AbstractFloat}
    Q === nothing && return Matrix{T}(I, n, n), :cholesky
    Qm = Matrix{T}(Q)
    size(Qm) == (n, n) || throw(ArgumentError("Q must be $n×$n, got $(size(Qm))"))
    all(isfinite, Qm) || throw(ArgumentError("Q must contain only finite entries"))
    orth_err = norm(Qm' * Qm - Matrix{T}(I, n, n))
    tol = max(T(1e-8), sqrt(eps(T)) * T(n))
    orth_err <= tol || throw(ArgumentError(
        "Q must be orthogonal (‖Q'Q - I‖_F = $orth_err > $tol)"))
    return Qm, :custom
end

"""
    _cf_uncond_path(intercept, A, history, h) -> Matrix

Iterate the VAR forward `h` periods from `history` (the last `p` observations, oldest
first) with zero shocks. Returns an `h × n` matrix.
"""
function _cf_uncond_path(intercept::AbstractVector{T}, A::Vector{Matrix{T}},
                         history::AbstractMatrix{T}, h::Int) where {T<:AbstractFloat}
    p = length(A)
    n = length(intercept)
    hist = Matrix{T}(history)
    out = Matrix{T}(undef, h, n)
    y_hat = Vector{T}(undef, n)
    @inbounds for step in 1:h
        copyto!(y_hat, intercept)
        for lag in 1:p
            y_hat .+= A[lag] * @view(hist[end-lag+1, :])
        end
        out[step, :] = y_hat
        for r in 1:(p-1)
            @views hist[r, :] .= hist[r+1, :]
        end
        @views hist[p, :] .= y_hat
    end
    return out
end

"""
    _cf_structural_ma(A, P, h) -> Array{T,3}

Structural moving-average coefficients `Ψ_s = Φ_s · P` for `s = 0 … h-1`, returned as an
`h × n × n_shocks` array with `Ψ[s+1]` at index `s+1` (so `Ψ[1] == P`). This is the same
recursion `compute_irf` runs, expressed on raw `(A, P)` so it can be reused per posterior
draw without building a `VARModel`.
"""
function _cf_structural_ma(A::Vector{Matrix{T}}, P::AbstractMatrix{T},
                           h::Int) where {T<:AbstractFloat}
    n = size(P, 1)
    p = length(A)
    Psi = zeros(T, h, n, size(P, 2))
    Phi = [zeros(T, n, n) for _ in 1:h]
    copyto!(Phi[1], I(n))
    Psi[1, :, :] = P
    temp = zeros(T, n, n)
    scratch = zeros(T, n, n)
    @inbounds for s in 2:h
        fill!(temp, zero(T))
        for j in 1:min(p, s - 1)
            mul!(scratch, A[j], Phi[s-j])
            temp .+= scratch
        end
        Phi[s] .= temp
        Psi[s, :, :] = temp * P
    end
    return Psi
end

"""
    _cf_build_R(conds, Psi, uncond, h, n_shocks) -> (R, r, Omega)

Stack the Waggoner-Zha restriction system `R ε = r` over the vectorized future shocks
`ε = (ε_{T+1}', …, ε_{T+h}')'`.

Condition `(i, k, v)` contributes the row whose block `j ≤ k` is `Ψ_{k-j}[i, :]`, and the
right-hand side `v − ŷ_{T+k,i}` — the gap between the target and the unconditional path.
`Omega` is the diagonal soft-condition variance (zero for hard conditions).
"""
function _cf_build_R(conds::Vector{ForecastCondition{T}}, Psi::Array{T,3},
                     uncond::AbstractMatrix{T}, h::Int,
                     n_shocks::Int) where {T<:AbstractFloat}
    m = length(conds)
    R = zeros(T, m, n_shocks * h)
    r = Vector{T}(undef, m)
    om = Vector{T}(undef, m)
    @inbounds for (row, c) in enumerate(conds)
        i, k = c.variable::Int, c.horizon
        for j in 1:k
            s = k - j + 1                     # Ψ_{k-j} lives at index k-j+1
            for q in 1:n_shocks
                R[row, (j-1)*n_shocks+q] = Psi[s, i, q]
            end
        end
        r[row] = c.value - uncond[k, i]
        om[row] = c.sd^2
    end
    return R, r, om
end

"""SVD solver for pure hard conditions `R ε = r`: returns `(mu, V2, loglik)` and throws on inconsistency."""
function _cf_svd_hard(R::Matrix{T}, r::Vector{T}) where {T<:AbstractFloat}
    m, K = size(R)
    F = svd(R; full=true)
    s_max = isempty(F.S) ? zero(T) : F.S[1]
    tol_rank = max(T(m), T(K)) * eps(T) * max(s_max, one(T))
    q = count(>(tol_rank), F.S)

    u_rhs = F.U' * r
    if q < m
        res_perp = norm(@view u_rhs[(q + 1):m])
        tol_cons = max(T(1e-8), sqrt(eps(T)) * T(m)) * max(one(T), norm(r))
        res_perp <= tol_cons || throw(ArgumentError(
            "Inconsistent or conflicting hard forecast conditions: R ε = r has no solution " *
            "(residual norm = $res_perp)"))
    end

    if q == 0
        return zeros(T, K), Matrix{T}(I, K, K), zero(T)
    end
    s1 = @view F.S[1:q]
    V1 = @view F.V[:, 1:q]
    V2 = Matrix{T}(@view F.V[:, (q + 1):K])
    y1 = (@view u_rhs[1:q]) ./ s1
    mu = V1 * y1
    logdet_rr = T(2) * sum(log, s1)
    quad = dot(y1, y1)
    loglik = -T(0.5) * (T(q) * log(T(2π)) + logdet_rr + quad)
    return mu, V2, loglik
end

"""SVD solver for pure soft conditions `R ε = r + η`, `η ~ N(0, diag(om))` (`om > 0`): returns `(mu, sqrtV, loglik)`."""
function _cf_svd_soft(R::Matrix{T}, r::Vector{T}, om::Vector{T}) where {T<:AbstractFloat}
    m, K = size(R)
    inv_sd = one(T) ./ sqrt.(om)
    R_tilde = inv_sd .* R
    r_tilde = inv_sd .* r

    F = svd(R_tilde; full=true)
    p = length(F.S)  # min(m, K)
    u_rhs = F.U' * r_tilde

    # μ = V_p * diag(s / (s² + 1)) * (U_p' r̃)
    s_sq_p1 = F.S .^ 2 .+ one(T)
    coeff = (F.S ./ s_sq_p1) .* (@view u_rhs[1:p])
    mu = p > 0 ? (@view(F.V[:, 1:p]) * coeff) : zeros(T, K)

    # Σ_ε^{1/2} = V * diag(1/√(s² + 1), 1, …, 1) * V'
    d_sqrt = ones(T, K)
    @inbounds for j in 1:p
        d_sqrt[j] = one(T) / sqrt(s_sq_p1[j])
    end
    sqrtV = F.V * (d_sqrt .* F.Vt)

    # Marginal log-likelihood log N(r; 0, R R' + Ω)
    logdet_M = sum(log, om) + sum(log, s_sq_p1)
    quad = zero(T)
    @inbounds for j in 1:p
        quad += (u_rhs[j]^2) / s_sq_p1[j]
    end
    @inbounds for j in (p + 1):m
        quad += u_rhs[j]^2
    end
    loglik = -T(0.5) * (T(m) * log(T(2π)) + logdet_M + quad)
    return mu, sqrtV, loglik
end

"""
    _cf_shock_distribution_ll(R, r, om) -> (mu, sqrtV, loglik)

SVD-based Waggoner-Zha conditional shock distribution `ε ~ N(μ, V)` and exact marginal
log-likelihood `log N(r; 0, RR' + Ω)` without forming `R R'`.

Handles pure hard (`om == 0`), pure soft (`om > 0`), and mixed hard/soft conditions,
throwing `ArgumentError` if hard constraints are mutually inconsistent.
"""
function _cf_shock_distribution_ll(R::Matrix{T}, r::Vector{T},
                                   om::Vector{T}) where {T<:AbstractFloat}
    K = size(R, 2)
    hard_idx = findall(iszero, om)
    soft_idx = findall(>(zero(T)), om)

    if isempty(soft_idx)
        mu, V2, loglik = _cf_svd_hard(R, r)
        sqrtV = isempty(V2) ? zeros(T, K, K) : V2 * V2'
        return mu, sqrtV, loglik
    elseif isempty(hard_idx)
        return _cf_svd_soft(R, r, om)
    else
        # Exact two-step conditioning: hard subspace first, then soft within null(R_hard)
        mu_H, V2, ll_H = _cf_svd_hard(R[hard_idx, :], r[hard_idx])
        R_S = R[soft_idx, :]
        r_S = r[soft_idx] - R_S * mu_H
        om_S = om[soft_idx]
        d = size(V2, 2)
        if d == 0
            quad_S = sum((r_S[i]^2) / om_S[i] for i in eachindex(om_S))
            ll_S = -T(0.5) * (T(length(om_S)) * log(T(2π)) + sum(log, om_S) + quad_S)
            return mu_H, zeros(T, K, K), ll_H + ll_S
        end
        R_S_bar = R_S * V2
        mu_eta, sqrtV_eta, ll_S = _cf_svd_soft(R_S_bar, r_S, om_S)
        mu = mu_H + V2 * mu_eta
        sqrtV = V2 * sqrtV_eta * V2'
        return mu, sqrtV, ll_H + ll_S
    end
end

"""
    _cf_shock_distribution(R, r, om) -> (mu, sqrtV)

SVD-based Waggoner-Zha conditional shock distribution `ε ~ N(μ, V)` with
`μ = R'(RR' + Ω)⁻¹ r` and `V = I − R'(RR' + Ω)⁻¹ R` computed via SVD of `R`
(no `RR'` condition-number squaring).
"""
function _cf_shock_distribution(R::Matrix{T}, r::Vector{T},
                                om::Vector{T}) where {T<:AbstractFloat}
    mu, sqrtV, _ = _cf_shock_distribution_ll(R, r, om)
    return mu, sqrtV
end

# Resolve optional `driving_shocks` subset (Int, String, or Symbol) against
# `shock_names` (defaulting to `varnames`), returning sorted unique indices in `1:n`.
function _cf_resolve_driving_shocks(driving_shocks, varnames::Vector{String},
                                    shock_names::Union{Nothing,AbstractVector{<:AbstractString}}=nothing)
    n = length(varnames)
    snames = shock_names === nothing ? varnames : String.(collect(shock_names))
    length(snames) == n || throw(ArgumentError(
        "shock_names: expected $n names, got $(length(snames))"))
    driving_shocks === nothing && return collect(1:n)
    isempty(driving_shocks) && throw(ArgumentError(
        "driving_shocks must be non-empty when specified"))
    idxs = Int[]
    for s in driving_shocks
        idx = if s isa Integer
            ii = Int(s)
            1 <= ii <= n || throw(ArgumentError(
                "driving_shocks index $ii out of range 1:$n"))
            ii
        elseif s isa AbstractString || s isa Symbol
            nm = string(s)
            k = findfirst(==(nm), snames)
            k === nothing && (k = findfirst(==(nm), varnames))
            k === nothing && throw(ArgumentError(
                "driving_shocks '$nm' not found in shock names $snames"))
            k
        else
            throw(ArgumentError(
                "driving_shocks entries must be Int, String, or Symbol, got $(typeof(s))"))
        end
        idx in idxs || push!(idxs, idx)
    end
    sort!(idxs)
    return idxs
end

# Pseudoinverse gain G_S = R_S' (R_S R_S' + diag(om))^+ via SVD without forming R_S R_S'.
function _cf_gain_matrix(R_S::Matrix{T}, om::Vector{T}) where {T<:AbstractFloat}
    m, K_S = size(R_S)
    hard_idx = findall(iszero, om)
    soft_idx = findall(>(zero(T)), om)
    if isempty(soft_idx)
        F = svd(R_S; full=true)
        s_max = isempty(F.S) ? zero(T) : F.S[1]
        tol = max(T(m), T(K_S)) * eps(T) * max(s_max, one(T))
        q = count(>(tol), F.S)
        q == 0 && return zeros(T, K_S, m)
        return (@view F.V[:, 1:q]) * ((one(T) ./ (@view F.S[1:q])) .* (@view F.U[:, 1:q])')
    elseif isempty(hard_idx)
        inv_sd = one(T) ./ sqrt.(om)
        R_tilde = inv_sd .* R_S
        F = svd(R_tilde; full=true)
        p = length(F.S)
        p == 0 && return zeros(T, K_S, m)
        s_sq_p1 = F.S .^ 2 .+ one(T)
        G_tilde = (@view F.V[:, 1:p]) * ((F.S ./ s_sq_p1) .* (@view F.U[:, 1:p])')
        return G_tilde .* inv_sd'
    else
        # Two-step hard-then-soft gain matching `_cf_shock_distribution_ll`
        G = zeros(T, K_S, m)
        F_H = svd(R_S[hard_idx, :]; full=true)
        mH = length(hard_idx)
        s_max = isempty(F_H.S) ? zero(T) : F_H.S[1]
        tol = max(T(mH), T(K_S)) * eps(T) * max(s_max, one(T))
        q = count(>(tol), F_H.S)
        G_H = q == 0 ? zeros(T, K_S, mH) :
              (@view F_H.V[:, 1:q]) * ((one(T) ./ (@view F_H.S[1:q])) .* (@view F_H.U[:, 1:q])')
        V2 = Matrix{T}(@view F_H.V[:, (q + 1):K_S])
        if size(V2, 2) == 0
            G[:, hard_idx] = G_H
            return G
        end
        R_S_soft = R_S[soft_idx, :]
        G_soft_sub = _cf_gain_matrix(R_S_soft * V2, om[soft_idx])
        G[:, soft_idx] = V2 * G_soft_sub
        G[:, hard_idx] = G_H - (V2 * G_soft_sub) * (R_S_soft * G_H)
        return G
    end
end

# Structural scenario shock distribution when only `drv_shocks` actively adjust to
# meet `conditions` while non-driving shocks retain their unconditional N(0, I) law
# (Antolín-Díaz, Petrella & Rubio-Ramírez 2021, §2.2).
function _cf_scenario_distribution_ll(R::Matrix{T}, r::Vector{T}, om::Vector{T},
                                      drv_shocks::Vector{Int}, n_shocks::Int,
                                      h::Int) where {T<:AbstractFloat}
    K = n_shocks * h
    if length(drv_shocks) == n_shocks
        return _cf_shock_distribution_ll(R, r, om)
    end
    non_drv = setdiff(1:n_shocks, drv_shocks)
    act_cols = Int[(j - 1) * n_shocks + q for j in 1:h for q in drv_shocks]
    inact_cols = Int[(j - 1) * n_shocks + q for j in 1:h for q in non_drv]
    K_S = length(act_cols)
    K_Sc = length(inact_cols)

    R_S = R[:, act_cols]
    R_Sc = R[:, inact_cols]

    # Exact hard-condition feasibility check (ADPRR 2021 §2.2):
    # With non-driving shocks remaining unconditional N(0, I), a hard row
    # R_S,H * ε_S + R_Sc,H * ε_Sc = r_H has zero residual variance iff BOTH r_H
    # and col(R_Sc,H) lie in col(R_S,H).
    hard_idx = findall(iszero, om)
    if !isempty(hard_idx)
        R_SH = R_S[hard_idx, :]
        R_ScH = R_Sc[hard_idx, :]
        r_H = r[hard_idx]
        mH = length(hard_idx)
        F_H = svd(R_SH; full=true)
        s_max = isempty(F_H.S) ? zero(T) : F_H.S[1]
        tol_rank = max(T(mH), T(K_S)) * eps(T) * max(s_max, one(T))
        q = count(>(tol_rank), F_H.S)
        if q < mH
            U_perp = @view F_H.U[:, (q + 1):mH]
            tol_cons = max(T(1e-8), sqrt(eps(T)) * T(mH))
            res_r = norm(U_perp' * r_H)
            res_r <= tol_cons * max(one(T), norm(r_H)) || throw(ArgumentError(
                "Infeasible hard forecast condition under driving_shocks=$drv_shocks: " *
                "target lies outside the column space of the selected driving shocks (residual = $res_r)."))
            if K_Sc > 0
                res_sc = norm(U_perp' * R_ScH)
                res_sc <= tol_cons * max(one(T), norm(R_ScH)) || throw(ArgumentError(
                    "Infeasible hard forecast condition under driving_shocks=$drv_shocks: " *
                    "selected driving shocks cannot offset unconditional non-driving shocks (residual = $res_sc)."))
            end
        end
    end

    # Marginal likelihood of r under unconditional ε = (ε_S, ε_Sc) ~ N(0, I)
    # includes the non-driving covariance R_Sc * R_Sc' (i.e. R R' + Ω).
    _, _, ll_full = _cf_shock_distribution_ll(R, r, om)
    mu_S, sqrtV_S, _ = _cf_shock_distribution_ll(R_S, r, om)
    G_S = _cf_gain_matrix(R_S, om)

    mu = zeros(T, K)
    mu[act_cols] = mu_S

    L_tot = zeros(T, K, K)
    L_tot[act_cols, 1:K_S] = sqrtV_S
    L_tot[act_cols, (K_S + 1):K] = -(G_S * R_Sc)
    @inbounds for (idx, col) in enumerate(inact_cols)
        L_tot[col, K_S + idx] = one(T)
    end
    return mu, L_tot, ll_full
end

# Analytical KL divergence D_KL(N(mu, Sigma) || N(0, I_K)) (restricted to active
# positive-variance subspaces on hard-pinned directions per ADPRR 2021 §3.1) and
# calibrated coin-flip plausibility q in [0.5, 1.0] (ADPRR 2021, eq. 22).
function _cf_kl_metrics(mu::AbstractVector{T}, L_tot::AbstractMatrix{T}) where {T<:AbstractFloat}
    K = length(mu)
    Sigma = Symmetric(Matrix{T}(L_tot * L_tot'))
    vals = eigvals(Sigma)
    vmax = maximum(vals; init=zero(T))
    tol = T(100) * eps(T) * max(one(T), vmax)
    var_kl = zero(T)
    @inbounds for lam in vals
        if lam > tol
            var_kl += lam - one(T) - log(lam)
        end
    end
    kl_div = max(zero(T), T(0.5) * (dot(mu, mu) + var_kl))
    q = T(0.5) * (one(T) + sqrt(max(zero(T), one(T) - exp(-T(2) * kl_div / T(max(K, 1))))))
    return kl_div, clamp(q, T(0.5), one(T))
end

"""
    _cf_path(uncond, Psi, shocks, h) -> Matrix

Map a drawn shock path back through the structural MA representation:
`y_{T+s} = ŷ_{T+s} + Σ_{j=1}^{s} Ψ_{s-j} ε_{T+j}`.
"""
function _cf_path(uncond::AbstractMatrix{T}, Psi::Array{T,3}, shocks::AbstractMatrix{T},
                  h::Int) where {T<:AbstractFloat}
    n = size(uncond, 2)
    out = Matrix{T}(uncond)
    @inbounds for s in 1:h, j in 1:s
        idx = s - j + 1
        for i in 1:n
            acc = zero(T)
            for q in 1:size(shocks, 2)
                acc += Psi[idx, i, q] * shocks[j, q]
            end
            out[s, i] += acc
        end
    end
    return out
end

_cf_reshape_shocks(v::AbstractVector{T}, h::Int, n_shocks::Int) where {T} =
    Matrix{T}(reshape(v, n_shocks, h)')

function _cf_bands(sim::Array{T,3}, conf_level::Real) where {T<:AbstractFloat}
    n_draws, h, n = size(sim)
    alpha = (1 - T(conf_level)) / 2
    lo = Matrix{T}(undef, h, n)
    hi = Matrix{T}(undef, h, n)
    @inbounds for v in 1:n, s in 1:h
        col = @view sim[:, s, v]
        lo[s, v] = quantile(col, alpha)
        hi[s, v] = quantile(col, 1 - alpha)
    end
    return lo, hi
end

# =============================================================================
# Public API — VAR
# =============================================================================

"""
    conditional_forecast(model::VARModel, conditions, h; kwargs...) -> ConditionalForecast

Waggoner-Zha (1999) conditional forecast: project the VAR `h` periods ahead subject to
`conditions` on the paths of selected variables.

Write the forecast as the unconditional path plus the structural moving average of the
future shocks,

```math
y_{T+s} = \\hat y_{T+s} + \\sum_{j=1}^{s} \\Psi_{s-j}\\, \\varepsilon_{T+j},
\\qquad \\Psi_s = \\Phi_s P,
```

where ``P`` is the structural impact matrix. Each condition is linear in
``\\varepsilon``, so stacking them gives ``R\\varepsilon = r`` and the shocks are drawn
from the implied conditional distribution

```math
\\varepsilon \\sim N\\big(R'(RR')^{-1}r,\\; I - R'(RR')^{-1}R\\big),
```

the minimum-norm mean plus randomness in the null space of the restrictions. The point
forecast uses the conditional mean; the bands come from `n_sim` draws.

!!! note "Identification and conditional forecasts"
    For conditions on **observable paths**, the conditional forecast is *invariant* to the
    rotation ``Q``: replacing ``P = L Q`` by ``L`` leaves ``R'(RR')^{-1}r`` mapped through
    the moving average unchanged, because ``Q`` cancels between the restriction matrix and
    the impact matrix. Identification therefore does **not** change the forecast; it
    changes only the *interpretation* of the implied shocks in `result.shocks`, which
    rotate as ``\\varepsilon_L = Q\\,\\varepsilon_{LQ}``. Pass `Q` when the implied
    structural shocks are themselves of interest, or as the basis for restrictions on
    shocks rather than observables (structural scenario analysis, Antolín-Díaz, Petrella
    & Rubio-Ramírez 2021). The default is a Cholesky factorization in variable order.

# Arguments
- `model::VARModel{T}` — estimated VAR
- `conditions` — a `Vector{ForecastCondition}` (see [`forecast_condition`](@ref)) or a
  `Dict` keyed by `(variable, horizon)` with values `value` or `(value, sd)`
- `h::Int` — forecast horizon

# Keyword Arguments
- `Q::Union{Nothing,AbstractMatrix}=nothing`: Rotation matrix (`nothing` uses Cholesky). Only
  affects the reported `shocks` (the forecast itself is rotation-invariant, see above).
- `n_sim::Int=1000`: Simulation draws used to compute uncertainty bands.
- `conf_level::Real=DEFAULT_CI_MACRO`: Band coverage level (default `0.68`).
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.
- `driving_shocks`: optional subset of structural shock indices or names permitted to drive the conditional forecast path.
- `shock_names`: optional structural shock names used to resolve `driving_shocks` and label output diagnostics.

# Returns
[`ConditionalForecast`](@ref).

# References
- Waggoner, D. F. & Zha, T. (1999). Conditional Forecasts in Dynamic Multivariate Models.
  *Review of Economics and Statistics*, 81(4), 639-651.
"""
function conditional_forecast(model::VARModel{T}, conditions, h::Int;
                              Q::Union{Nothing,AbstractMatrix}=nothing,
                              driving_shocks::Union{Nothing,AbstractVector}=nothing,
                              shock_names::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                              n_sim::Int=1000,
                              conf_level::Real=DEFAULT_CI_MACRO,
                              seed::Union{Integer,Nothing}=nothing,
                              rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    h < 1 && throw(ArgumentError("Forecast horizon must be positive"))
    n_sim < 1 && throw(ArgumentError("n_sim must be positive"))
    _validate_conf_level(conf_level)

    n, p = nvars(model), model.p
    varnames = model.varnames
    conds = _cf_normalize_conditions(conditions, varnames, h, T)
    drv = _cf_resolve_driving_shocks(driving_shocks, varnames, shock_names)

    Qm, ident = _cf_validate_Q(Q, n, T)

    P = safe_cholesky(model.Sigma) * Qm
    A = extract_ar_coefficients(model.B, n, p)
    intercept = Vector{T}(@view model.B[1, :])
    history = Matrix{T}(model.Y[(end-p+1):end, :])

    uncond = _cf_uncond_path(intercept, A, history, h)
    Psi = _cf_structural_ma(A, P, h)
    R, r, om = _cf_build_R(conds, Psi, uncond, h, n)
    mu, sqrtV, _ = _cf_scenario_distribution_ll(R, r, om, drv, n, h)
    kl_div, kl_plaus = _cf_kl_metrics(mu, sqrtV)

    shock_mean = _cf_reshape_shocks(mu, h, n)
    point = _cf_path(uncond, Psi, shock_mean, h)

    sim = Array{T,3}(undef, n_sim, h, n)
    seeds = rand(rng, UInt64, n_sim)
    nw = _should_thread(n_sim >= 32) ? min(n_sim, max(1, Threads.nthreads())) : 1
    z_pool = [Vector{T}(undef, length(mu)) for _ in 1:nw]
    _parallel_for_worksteal(n_sim; n_workers=nw, threaded=(n_sim >= 32)) do rep, w_slot
        local_rng = Random.Xoshiro(seeds[rep])
        z = z_pool[w_slot]
        randn!(local_rng, z)
        eps_draw = mu .+ sqrtV * z
        @inbounds sim[rep, :, :] = _cf_path(uncond, Psi, _cf_reshape_shocks(eps_draw, h, n), h)
    end
    lo, hi = _cf_bands(sim, conf_level)

    result = ConditionalForecast{T}(point, lo, hi, h, T(conf_level), varnames, conds,
                                    uncond, shock_mean, ident, n_sim,
                                    drv, kl_div, kl_plaus, nothing)
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("n_sim" => n_sim, "conf_level" => Float64(conf_level),
                                  "driving_shocks" => drv)))
end

# =============================================================================
# Public API — BVAR
# =============================================================================

"""
    conditional_forecast(post::BVARPosterior, conditions, h; kwargs...) -> ConditionalForecast

Waggoner-Zha conditional forecast integrating over the BVAR posterior. Each stationary
posterior draw supplies its own coefficients, structural impact matrix, unconditional path,
restriction system, conditional shock draw, and exact Gaussian condition likelihood weight
`p(C | Y, θ^{(s)}) = N(r_s; 0, R_s R_s' + Ω)` (Waggoner & Zha 1999, §III), so posterior
summaries and credible bands target the joint conditional distribution `p(θ, y_f | Y, C)`.

Non-stationary posterior draws are skipped (as in `forecast(::BVARPosterior, h)`).

# Keyword Arguments
- `Q::Union{Nothing,AbstractMatrix}=nothing`: Rotation matrix (`nothing` uses Cholesky). Only
  affects the reported `shocks` (the forecast itself is rotation-invariant, see above).
- `n_draws::Union{Nothing,Int}=nothing`: Number of posterior draws used (`nothing` uses all).
- `conf_level::Real=DEFAULT_CI_MACRO`: Credible-band coverage level (default `0.68`).
- `central::Union{Nothing,Symbol}=nothing`: Canonical central tendency summary across draws (`:mean` or `:median`, overrides `point_estimate` when specified).
- `point_estimate::Symbol=:mean`: Central tendency summary across draws (`:mean` or `:median`).
- `seed::Union{Integer,Nothing}=nothing`: Optional integer seed overriding `rng`.
- `rng::AbstractRNG=Random.default_rng()`: Random number generator.
"""
function conditional_forecast(post::BVARPosterior{T}, conditions, h::Int;
                              Q::Union{Nothing,AbstractMatrix}=nothing,
                              driving_shocks::Union{Nothing,AbstractVector}=nothing,
                              shock_names::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                              n_draws::Union{Nothing,Int}=nothing,
                              conf_level::Real=DEFAULT_CI_MACRO,
                              point_estimate::Symbol=:mean,
                              central::Union{Nothing,Symbol}=nothing,
                              seed::Union{Integer,Nothing}=nothing,
                              rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    h < 1 && throw(ArgumentError("Forecast horizon must be positive"))
    _validate_conf_level(conf_level)
    est_central = _resolve_bvar_central(point_estimate, central)

    n, p = post.n, post.p
    varnames = post.varnames
    conds = _cf_normalize_conditions(conditions, varnames, h, T)
    drv = _cf_resolve_driving_shocks(driving_shocks, varnames, shock_names)

    Qm, ident = _cf_validate_Q(Q, n, T)

    n_use = n_draws === nothing ? post.n_draws : min(n_draws, post.n_draws)
    history0 = Matrix{T}(post.data[(end-p+1):end, :])

    sim_all = Array{T,3}(undef, n_use, h, n)
    uncond_all = Array{T,3}(undef, n_use, h, n)
    shock_all = Array{T,3}(undef, n_use, h, n)
    kl_all = fill(zero(T), n_use)
    logw_all = fill(T(-Inf), n_use)
    valid_flags = fill(false, n_use)
    err_slots = Vector{Union{Nothing,Exception}}(nothing, n_use)

    seeds = rand(rng, UInt64, n_use)
    nw = _should_thread() ? max(1, min(n_use, Threads.nthreads())) : 1
    companion_pool = [let c = zeros(T, n * p, n * p)
                          if p > 1
                              c[n+1:end, 1:n*(p-1)] = Matrix{T}(I, n * (p - 1), n * (p - 1))
                          end
                          c
                      end for _ in 1:nw]

    _parallel_for_worksteal(n_use; n_workers=nw) do s, w
        companion = companion_pool[w]
        B_s = post.B_draws[s, :, :]
        Sigma_s = post.Sigma_draws[s, :, :]
        A = extract_ar_coefficients(B_s, n, p)
        for lag in 1:p
            companion[1:n, (lag-1)*n+1:lag*n] = A[lag]
        end
        maximum(abs.(eigvals(companion))) >= one(T) && return nothing

        local_rng = Random.Xoshiro(seeds[s])
        intercept = Vector{T}(@view B_s[1, :])
        uncond = _cf_uncond_path(intercept, A, history0, h)
        Psi = _cf_structural_ma(A, safe_cholesky(Sigma_s) * Qm, h)
        R, r, om = _cf_build_R(conds, Psi, uncond, h, n)
        mu, sqrtV, ll = try
            _cf_scenario_distribution_ll(R, r, om, drv, n, h)
        catch e
            err_slots[s] = e
            return nothing
        end

        eps_draw = mu .+ sqrtV * randn(local_rng, T, length(mu))
        sim_all[s, :, :] = _cf_path(uncond, Psi, _cf_reshape_shocks(eps_draw, h, n), h)
        uncond_all[s, :, :] = uncond
        shock_all[s, :, :] = _cf_reshape_shocks(mu, h, n)
        kl_all[s], _ = _cf_kl_metrics(mu, sqrtV)
        logw_all[s] = ll
        valid_flags[s] = true
    end

    first_err = findfirst(!isnothing, err_slots)
    first_err !== nothing && throw(err_slots[first_err])

    valid_idx = findall(valid_flags)
    valid = length(valid_idx)
    valid == 0 && throw(ConvergenceError("All posterior draws are non-stationary"))
    valid < n_use ÷ 2 && @warn "$(n_use - valid)/$n_use posterior draws non-stationary, skipped"

    # Waggoner & Zha (1999) conditional likelihood importance weights p(C | Y, θ^{(s)})
    lw = logw_all[valid_idx]
    lw_max = maximum(lw)
    weights = if isfinite(lw_max)
        w_raw = exp.(lw .- lw_max)
        w_sum = sum(w_raw)
        (isfinite(w_sum) && w_sum > zero(T)) ? (w_raw ./ w_sum) : fill(one(T) / T(valid), valid)
    else
        fill(one(T) / T(valid), valid)
    end

    sim = sim_all[valid_idx, :, :]
    uncond_sub = uncond_all[valid_idx, :, :]
    shock_sub = shock_all[valid_idx, :, :]
    kl_sub = kl_all[valid_idx]
    kl_div = max(zero(T), est_central == :median ? _weighted_quantile(kl_sub, weights, T(0.5)) : sum(weights .* kl_sub))
    K_eff = max(n * h, 1)
    kl_plaus = clamp(T(0.5) * (one(T) + sqrt(max(zero(T), one(T) - exp(-T(2) * kl_div / T(K_eff))))), T(0.5), one(T))

    point = Matrix{T}(undef, h, n)
    lo = Matrix{T}(undef, h, n)
    hi = Matrix{T}(undef, h, n)
    uncond_pt = Matrix{T}(undef, h, n)
    shock_pt = Matrix{T}(undef, h, n)
    alpha = (one(T) - T(conf_level)) / T(2)
    @inbounds for v in 1:n, s in 1:h
        col = @view sim[:, s, v]
        point[s, v] = est_central == :median ? _weighted_quantile(col, weights, T(0.5)) : sum(weights .* col)
        lo[s, v] = _weighted_quantile(col, weights, alpha)
        hi[s, v] = _weighted_quantile(col, weights, one(T) - alpha)

        ucol = @view uncond_sub[:, s, v]
        uncond_pt[s, v] = est_central == :median ? median(ucol) : mean(ucol)

        scol = @view shock_sub[:, s, v]
        shock_pt[s, v] = est_central == :median ? _weighted_quantile(scol, weights, T(0.5)) : sum(weights .* scol)
    end

    result = ConditionalForecast{T}(point, lo, hi, h, T(conf_level), varnames, conds,
                                    uncond_pt, shock_pt, ident, valid,
                                    drv, kl_div, kl_plaus, nothing)
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("n_draws" => valid, "conf_level" => Float64(conf_level),
                                  "driving_shocks" => drv)))
end
