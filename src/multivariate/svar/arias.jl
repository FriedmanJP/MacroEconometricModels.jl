# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# =============================================================================
# Arias, Rubio-Ramírez, Waggoner (2018) - Zero + Sign Restrictions
# =============================================================================

# Errors that legitimately indicate a *rejectable* random draw / failed optimization
# (numerical degeneracy), as opposed to a genuine bug (BoundsError, MethodError,
# DimensionMismatch, ...) which must propagate rather than be silently swallowed.
# Shared by the Arias and Uhlig identification loops.
_is_rejectable_draw_error(err) =
    err isa LinearAlgebra.SingularException ||
    err isa LinearAlgebra.PosDefException ||
    err isa LinearAlgebra.LAPACKException ||
    err isa DomainError

"""
    AbstractSVARRestriction

Abstract supertype for all typed structural VAR identification restrictions used by
[`SVARRestrictions`](@ref), [`identify_arias`](@ref), [`identify_uhlig`](@ref), and
[`identify_robust_bayes`](@ref).

Subtypes partition into linear equality (null-space) restrictions (`is_linear_zero(r) == true`)
and nonlinear or inequality rejection restrictions (`is_linear_zero(r) == false`).

# See Also
[`SVARRestrictions`](@ref), [`is_linear_zero`](@ref)
"""
abstract type AbstractSVARRestriction end

"""
    is_linear_zero(r::AbstractSVARRestriction) -> Bool

Return `true` if `r` imposes a linear equality constraint on a column of the
orthogonal rotation matrix ``Q`` (enforced via null-space projection), and `false`
for inequality, bound, or narrative rejection restrictions.

# Arguments
- `r::AbstractSVARRestriction`: restriction instance to classify.

# Returns
- `Bool`: `true` for [`ZeroRestriction`](@ref), [`LongRunZeroRestriction`](@ref), [`A0ZeroRestriction`](@ref), and [`AplusZeroRestriction`](@ref); `false` otherwise.
"""
is_linear_zero(::AbstractSVARRestriction) = false

"""
    ZeroRestriction <: AbstractSVARRestriction

Finite-horizon zero restriction imposing that endogenous `variable` has zero impulse
response to structural `shock` at forecast `horizon`.

# Fields
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.
- `horizon::Int`: non-negative impulse-response horizon (`0` for contemporaneous impact).

# See Also
[`zero_restriction`](@ref), [`LongRunZeroRestriction`](@ref)
"""
struct ZeroRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
    horizon::Int
end
is_linear_zero(::ZeroRestriction) = true

"""
    LongRunZeroRestriction <: AbstractSVARRestriction

Blanchard–Quah long-run zero restriction ``e_v' C(1) L q_s = 0`` with
``C(1) = (I - \\sum_i A_i)^{-1}``, restricting the cumulative long-run response of
`variable` to `shock` to zero.

# Fields
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.

# See Also
[`zero_restriction`](@ref), [`ZeroRestriction`](@ref)
"""
struct LongRunZeroRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
end
is_linear_zero(::LongRunZeroRestriction) = true

"""
    A0ZeroRestriction <: AbstractSVARRestriction

Contemporaneous zero restriction on entry ``A_0[\\mathrm{variable}, \\mathrm{shock}]`` in
the Rubio-Ramírez–Waggoner–Zha structural form ``y_t' A_0 = \\ldots`` where
``A_0 = L^{-T} Q``.

# Fields
- `variable::Int`: 1-based row index (variable/equation entering the structural relation).
- `shock::Int`: 1-based column index (structural shock).

# See Also
[`a0_zero_restriction`](@ref), [`A0SignRestriction`](@ref)
"""
struct A0ZeroRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
end
is_linear_zero(::A0ZeroRestriction) = true

"""
    AplusZeroRestriction <: AbstractSVARRestriction

Zero restriction on an entry of the lagged structural coefficient matrix
``A_+ = B A_0`` in the Rubio-Ramírez–Waggoner–Zha form.

# Fields
- `variable::Int`: 1-based row index within the lag block (`1` when `lag == 0`).
- `shock::Int`: 1-based column index (structural shock).
- `lag::Int`: lag order (`0` selects the intercept row of `B`; `1..p` selects lag blocks).

# See Also
[`aplus_zero_restriction`](@ref), [`AplusSignRestriction`](@ref)
"""
struct AplusZeroRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
    lag::Int
end
is_linear_zero(::AplusZeroRestriction) = true

"""
    SignRestriction <: AbstractSVARRestriction

Finite-horizon sign restriction requiring the impulse response of `variable` to
`shock` at `horizon` to carry the specified `sign`.

# Fields
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.
- `horizon::Int`: non-negative impulse-response horizon (`0` for impact).
- `sign::Int`: required sign (`+1` for positive, `-1` for negative).

# See Also
[`sign_restriction`](@ref), [`CumulativeRestriction`](@ref)
"""
struct SignRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
    horizon::Int
    sign::Int  # +1 or -1
end

"""
    A0SignRestriction <: AbstractSVARRestriction

Contemporaneous sign restriction on entry ``A_0[\\mathrm{variable}, \\mathrm{shock}]`` in
the Rubio-Ramírez–Waggoner–Zha structural form ``y_t' A_0 = \\ldots`` where
``A_0 = L^{-T} Q``.

# Fields
- `variable::Int`: 1-based row index (variable/equation entering the structural relation).
- `shock::Int`: 1-based column index (structural shock).
- `sign::Int`: required sign (`+1` for positive, `-1` for negative).

# See Also
[`a0_sign_restriction`](@ref), [`A0ZeroRestriction`](@ref)
"""
struct A0SignRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
    sign::Int
end

"""
    AplusSignRestriction <: AbstractSVARRestriction

Sign restriction on an entry of the lagged structural coefficient matrix ``A_+ = B A_0``
in the Rubio-Ramírez–Waggoner–Zha structural form.

# Fields
- `variable::Int`: 1-based row index within the lag block (`1` when `lag == 0`).
- `shock::Int`: 1-based column index (structural shock).
- `lag::Int`: lag order (`0` for the intercept row; `1..p` for lag blocks).
- `sign::Int`: required sign (`+1` for positive, `-1` for negative).

# See Also
[`aplus_sign_restriction`](@ref), [`AplusZeroRestriction`](@ref)
"""
struct AplusSignRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
    lag::Int
    sign::Int
end

"""
    ElasticityBound <: AbstractSVARRestriction

Kilian–Murphy elasticity bound restricting the impulse-response ratio
``\\mathrm{IRF}_{\\mathrm{numerator\\_var}} / \\mathrm{IRF}_{\\mathrm{denominator\\_var}} \\in [\\mathrm{lower}, \\mathrm{upper}]``.

# Fields
- `numerator_var::Int`: 1-based index of the numerator response variable.
- `denominator_var::Int`: 1-based index of the denominator response variable.
- `shock::Int`: 1-based index of the structural shock.
- `horizon::Int`: non-negative impulse-response horizon (`0` for impact).
- `lower::Float64`: finite lower bound on the elasticity ratio.
- `upper::Float64`: finite upper bound on the elasticity ratio (`lower < upper`).

# See Also
[`elasticity_bound`](@ref), [`MagnitudeBound`](@ref)
"""
struct ElasticityBound <: AbstractSVARRestriction
    numerator_var::Int
    denominator_var::Int
    shock::Int
    horizon::Int
    lower::Float64
    upper::Float64
end

"""
    MagnitudeBound <: AbstractSVARRestriction

Box-bound restriction requiring an impulse-response entry to lie within
``[\\mathrm{lower}, \\mathrm{upper}]`` at the specified horizon.

# Fields
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.
- `horizon::Int`: non-negative impulse-response horizon (`0` for impact).
- `lower::Float64`: finite lower bound on the impulse response.
- `upper::Float64`: finite upper bound on the impulse response (`lower < upper`).

# See Also
[`magnitude_bound`](@ref), [`ElasticityBound`](@ref)
"""
struct MagnitudeBound <: AbstractSVARRestriction
    variable::Int
    shock::Int
    horizon::Int
    lower::Float64
    upper::Float64
end

"""
    FEVDShareRestriction <: AbstractSVARRestriction

Forecast error variance decomposition share restriction (Ben Zeev / Volpicella)
requiring `shock`'s share of `variable`'s forecast-error MSE at `horizon` to lie in
``[\\mathrm{lower}, \\mathrm{upper}] \\subseteq [0, 1]``.

# Fields
- `variable::Int`: 1-based index of the target endogenous variable.
- `shock::Int`: 1-based index of the structural shock.
- `horizon::Int`: non-negative forecast horizon.
- `lower::Float64`: lower bound on the FEVD share in `[0, 1]`.
- `upper::Float64`: upper bound on the FEVD share in `[0, 1]` (`lower < upper`).

# See Also
[`fevd_share_restriction`](@ref)
"""
struct FEVDShareRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
    horizon::Int
    lower::Float64
    upper::Float64
end

"""
    CumulativeRestriction <: AbstractSVARRestriction

Cumulative impulse-response sign restriction requiring
``\\sum_{h \\in \\mathrm{horizons}} \\Theta_h[\\mathrm{variable}, \\mathrm{shock}]`` to carry
the specified `sign`.

# Fields
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.
- `horizons::UnitRange{Int}`: inclusive range of non-negative horizons over which IRFs are summed.
- `sign::Int`: required sign (`+1` for positive, `-1` for negative).

# See Also
[`cumulative_restriction`](@ref), [`SignRestriction`](@ref)
"""
struct CumulativeRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
    horizons::UnitRange{Int}
    sign::Int
end

"""
    NarrativeShockRestriction <: AbstractSVARRestriction

Antolín-Díaz & Rubio-Ramírez (2018) narrative shock-sign restriction requiring the
recovered structural shock `ε[t, shock]` to carry the specified `sign` on all `dates`.

# Fields
- `shock::Int`: 1-based index of the structural shock.
- `dates::Vector{Int}`: 1-based residual-sample observation indices where the sign holds.
- `sign::Int`: required sign (`+1` for positive, `-1` for negative).
- `date_labels`: optional calendar date strings stored before lag-adjusted residual index resolution (`nothing` when integer indices are supplied).

# See Also
[`narrative_shock_restriction`](@ref), [`NarrativeContributionRestriction`](@ref)
"""
struct NarrativeShockRestriction <: AbstractSVARRestriction
    shock::Int
    dates::Vector{Int}
    sign::Int
    date_labels::Union{Nothing,Vector{String}}
end
NarrativeShockRestriction(shock::Int, dates::Vector{Int}, sign::Int) =
    NarrativeShockRestriction(shock, dates, sign, nothing)

"""
    NarrativeContributionRestriction <: AbstractSVARRestriction

Antolín-Díaz & Rubio-Ramírez (2018) narrative historical-decomposition restriction over
an event `window`.

ADRR Type A (`kind=:most_important`): ``|H_j| > \\max_{k \\neq j}|H_k|``.
Type B (`kind=:overwhelming`): ``|H_j| > \\sum_{k \\neq j}|H_k|``.
`kind=:least_important`: ``|H_j| < \\min_{k \\neq j}|H_k|``.

# Fields
- `variable::Int`: 1-based index of the endogenous variable whose historical decomposition is constrained.
- `shock::Int`: 1-based index of the structural shock.
- `window::UnitRange{Int}`: inclusive range of 1-based residual-sample time indices for the historical episode.
- `kind::Symbol`: dominance criterion (`:most_important`, `:overwhelming`, or `:least_important`).

# See Also
[`narrative_contribution_restriction`](@ref), [`NarrativeShockRestriction`](@ref)
"""
struct NarrativeContributionRestriction <: AbstractSVARRestriction
    variable::Int
    shock::Int
    window::UnitRange{Int}
    kind::Symbol
end
NarrativeContributionRestriction(variable::Int, shock::Int, window::AbstractUnitRange{<:Integer}) =
    NarrativeContributionRestriction(variable, shock, UnitRange{Int}(window), :most_important)

const _NARRATIVE_CONTRIBUTION_KINDS = (:most_important, :overwhelming, :least_important)

function _check_contribution_kind(kind::Symbol)
    kind in _NARRATIVE_CONTRIBUTION_KINDS || throw(ArgumentError(
        "kind must be :most_important (Type A), :overwhelming (Type B), or :least_important"))
    nothing
end

"""
    SVARRestrictions(n_vars::Int; zeros=ZeroRestriction[], signs=SignRestriction[])

Typed restriction container partitioning linear zero constraints and rejection
restrictions. Nested vectors from `sign_restriction(...; horizons=0:K)` are flattened
automatically. FEVD is computed during sampling only when an
[`FEVDShareRestriction`](@ref) is present.

# Fields
- `zeros::Vector{AbstractSVARRestriction}`: linear equality restrictions enforced as null-space rows on columns of `Q`.
- `signs::Vector{AbstractSVARRestriction}`: sign, bound, elasticity, FEVD-share, cumulative, and narrative rejection restrictions.
- `n_vars::Int`: number of endogenous VAR variables.
- `n_shocks::Int`: number of structural shocks (`n_vars` by default).

# Constructors / Accessors
- `SVARRestrictions(n_vars::Int; zeros=ZeroRestriction[], signs=SignRestriction[])`: validates indices and partitions restrictions via [`is_linear_zero`](@ref).

# See Also
[`identify_arias`](@ref), [`identify_uhlig`](@ref), [`check_identification`](@ref)
"""
struct SVARRestrictions
    zeros::Vector{AbstractSVARRestriction}
    signs::Vector{AbstractSVARRestriction}
    n_vars::Int
    n_shocks::Int
    function SVARRestrictions(zeros, signs, n_vars::Int, n_shocks::Int)
        all_r = AbstractSVARRestriction[]
        append!(all_r, _flatten_restrictions(zeros))
        append!(all_r, _flatten_restrictions(signs))
        z = AbstractSVARRestriction[r for r in all_r if is_linear_zero(r)]
        s = AbstractSVARRestriction[r for r in all_r if !is_linear_zero(r)]
        new(z, s, n_vars, n_shocks)
    end
end

function _flatten_restrictions(rs)
    out = AbstractSVARRestriction[]
    if rs isa AbstractSVARRestriction
        push!(out, rs)
        return out
    end
    for item in rs
        if item isa AbstractVector
            append!(out, _flatten_restrictions(item))
        else
            push!(out, item)
        end
    end
    out
end

function SVARRestrictions(n_vars::Int; zeros=ZeroRestriction[], signs=SignRestriction[])
    n_vars > 0 || throw(ArgumentError("n_vars must be positive"))
    z = _flatten_restrictions(zeros)
    s = _flatten_restrictions(signs)
    for r in Iterators.flatten((z, s))
        _validate_restriction(r, n_vars)
    end
    SVARRestrictions(z, s, n_vars, n_vars)
end

_parse_sign(sign::Symbol) =
    sign === :positive ? 1 : sign === :negative ? -1 :
        throw(ArgumentError("sign must be :positive or :negative"))

function _check_index(i::Int, n::Int, label::AbstractString)
    (1 <= i <= n) || throw(ArgumentError("$label $i out of 1:$n"))
end

function _check_finite_bounds(lower, upper)
    (isfinite(lower) && isfinite(upper)) ||
        throw(ArgumentError("bounds must be finite"))
    lower < upper || throw(ArgumentError("lower bound must be < upper bound"))
    nothing
end

function _check_horizon_range(horizons::AbstractUnitRange{<:Integer})
    first(horizons) >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    nothing
end

function _validate_restriction(r::ZeroRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    r.horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
end
function _validate_restriction(r::LongRunZeroRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
end
function _validate_restriction(r::A0ZeroRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
end
function _validate_restriction(r::AplusZeroRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    _check_aplus_lag_equation(r.lag, r.variable)
end
function _validate_restriction(r::SignRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    r.horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    r.sign in (-1, 1) || throw(ArgumentError("sign must be -1 or +1"))
end
function _validate_restriction(r::A0SignRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    r.sign in (-1, 1) || throw(ArgumentError("sign must be -1 or +1"))
end
function _validate_restriction(r::AplusSignRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    _check_aplus_lag_equation(r.lag, r.variable)
    r.sign in (-1, 1) || throw(ArgumentError("sign must be -1 or +1"))
end
function _validate_restriction(r::ElasticityBound, n_vars::Int)
    _check_index(r.numerator_var, n_vars, "numerator variable")
    _check_index(r.denominator_var, n_vars, "denominator variable")
    _check_index(r.shock, n_vars, "shock")
    r.horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    _check_finite_bounds(r.lower, r.upper)
end
function _validate_restriction(r::MagnitudeBound, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    r.horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    _check_finite_bounds(r.lower, r.upper)
end
function _validate_restriction(r::FEVDShareRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    r.horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    _check_finite_bounds(r.lower, r.upper)
    (0 <= r.lower && r.upper <= 1) ||
        throw(ArgumentError("FEVD share bounds must lie in [0, 1]"))
end
function _validate_restriction(r::CumulativeRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    _check_horizon_range(r.horizons)
    r.sign in (-1, 1) || throw(ArgumentError("sign must be -1 or +1"))
end
function _validate_restriction(r::NarrativeShockRestriction, n_vars::Int)
    _check_index(r.shock, n_vars, "shock")
    r.sign in (-1, 1) || throw(ArgumentError("sign must be -1 or +1"))
    has_lbls = r.date_labels !== nothing && !isempty(r.date_labels)
    (isempty(r.dates) && !has_lbls) && throw(ArgumentError("narrative dates must be nonempty"))
    all(d -> d >= 1, r.dates) || throw(ArgumentError("narrative dates must be ≥ 1"))
end
function _validate_restriction(r::NarrativeContributionRestriction, n_vars::Int)
    _check_index(r.variable, n_vars, "variable")
    _check_index(r.shock, n_vars, "shock")
    isempty(r.window) && throw(ArgumentError("narrative contribution window must be nonempty"))
    first(r.window) >= 1 || throw(ArgumentError("narrative dates must be ≥ 1"))
    _check_contribution_kind(r.kind)
end
_validate_restriction(::AbstractSVARRestriction, ::Int) = nothing

_restriction_horizon(r::ZeroRestriction) = r.horizon
_restriction_horizon(::LongRunZeroRestriction) = 0
_restriction_horizon(::A0ZeroRestriction) = 0
_restriction_horizon(::AplusZeroRestriction) = 0
_restriction_horizon(r::SignRestriction) = r.horizon
_restriction_horizon(r::ElasticityBound) = r.horizon
_restriction_horizon(r::MagnitudeBound) = r.horizon
_restriction_horizon(r::FEVDShareRestriction) = r.horizon
_restriction_horizon(r::CumulativeRestriction) = last(r.horizons)
_restriction_horizon(r::NarrativeContributionRestriction) = max(0, last(r.window) - first(r.window))
_restriction_horizon(::AbstractSVARRestriction) = 0

function _check_aplus_lag_equation(lag::Int, equation::Int)
    lag >= 0 || throw(ArgumentError("A+ lag must be ≥ 0"))
    if lag == 0 && equation != 1
        throw(ArgumentError(
            "A+ intercept (lag=0) is the first row of B; equation must be 1, got $equation"))
    end
    nothing
end

_aplus_row(lag::Int, variable::Int, n::Int) = lag <= 0 ? 1 : 1 + (lag - 1) * n + variable
_aplus_row(r::AplusZeroRestriction, n::Int) = _aplus_row(r.lag, r.variable, n)
_aplus_row(r::AplusSignRestriction, n::Int) = _aplus_row(r.lag, r.variable, n)

function _C1_from_B(B::AbstractMatrix{T}, n::Int, p::Int) where {T}
    A_sum = sum(extract_ar_coefficients(B, n, p))
    robust_inv(Matrix{T}(I(n) - A_sum); silent=true)
end

"""
    AriasSVARResult{T<:AbstractFloat}

Result from Arias, Rubio-Ramírez & Waggoner (2018) zero-, sign-, and narrative-restriction
SVAR importance sampling.

Under pure sign restrictions the importance weights are uniform and `ess_fraction == 1`;
with zero or narrative restrictions a low `ess_fraction` indicates that a small subset of
draws carries most of the posterior weight.

# Fields
- `Q_draws::Vector{Matrix{T}}`: accepted ``n \\times n`` orthogonal rotation matrices.
- `irf_draws::Array{T,4}`: accepted structural impulse responses `(n_accepted × horizon × n × n)`.
- `weights::Vector{T}`: importance weights (normalized to sum to 1 unless `normalize_weights=false`).
- `acceptance_rate::T`: fraction of candidate rotation attempts accepted.
- `restrictions::SVARRestrictions`: imposed zero, sign, bound, and narrative restrictions.
- `ess::T`: Kish's effective sample size of `weights`.
- `ess_fraction::T`: ratio `ess / length(weights)` in ``(0, 1]``.
- `varnames::Vector{String}`: endogenous VAR variable names.
- `shock_names::Vector{String}`: structural shock names.
- `n_degenerate_weights::Int`: count of candidate draws rejected due to non-finite importance log-weights.
- `n_narrative_sims::Int`: Monte Carlo size used for ADRR ``\\hat{\\omega}`` (`0` when no narrative restriction is present).
- `elapsed::T`: wall-clock seconds spent in the acceptance and weighting loop.
- `weights_elapsed::T`: cumulative seconds spent evaluating volume-element importance weights.

# See Also
[`identify_arias`](@ref), [`irf_bounds`](@ref), [`irf_percentiles`](@ref), [`irf_mean`](@ref)
"""
struct AriasSVARResult{T<:AbstractFloat}
    Q_draws::Vector{Matrix{T}}
    irf_draws::Array{T,4}
    weights::Vector{T}
    acceptance_rate::T
    restrictions::SVARRestrictions
    ess::T
    ess_fraction::T
    varnames::Vector{String}
    shock_names::Vector{String}
    n_degenerate_weights::Int
    n_narrative_sims::Int
    elapsed::T
    weights_elapsed::T
end

_synth_names(prefix::AbstractString, n::Integer) = String["$(prefix) $i" for i in 1:n]

"""
    BayesianSetIdentifiedSVAR{T<:AbstractFloat}

Bayesian set-identified SVAR result applying Arias, Rubio-Ramírez & Waggoner (2018)
importance sampling across reduced-form posterior draws from a `BVARPosterior`.

Virtual property `total_accepted` returns `size(irf_draws, 1)`.

# Fields
- `Q_draws::Vector{Matrix{T}}`: accepted ``n \\times n`` orthogonal rotation matrices pooled across posterior draws.
- `irf_draws::Array{T,4}`: pooled accepted structural impulse responses `(total_accepted × horizon × n × n)`.
- `weights::Vector{T}`: pooled normalized importance weights across all accepted draws.
- `ess::T`: Kish's effective sample size of the pooled importance weights.
- `restrictions::SVARRestrictions`: imposed identification restrictions.
- `varnames::Vector{String}`: endogenous VAR variable names.
- `n_unidentified::Int`: number of reduced-form posterior draws for which no admissible rotation was found.
- `n_degenerate_weights::Int`: count of draws skipped because the importance log-weight was non-finite.
- `irf_quantiles::Array{T,4}`: weighted pointwise IRF quantiles `(horizon × n × n × n_quantiles)`.
- `irf_mean::Array{T,3}`: weighted pointwise posterior mean IRF `(horizon × n × n)`.
- `acceptance_rates::Vector{T}`: per-posterior-draw rotation acceptance rates.
- `ess_fraction::T`: ratio `ess / length(weights)`.
- `n_narrative_sims::Int`: Monte Carlo size used for ADRR ``\\hat{\\omega}`` (`0` when narrative restrictions are absent).
- `_draw_indices::Vector{Int}`: internal reduced-form posterior draw index paired with each accepted rotation.
- `_post::Any`: optional internal reference to the parent `BVARPosterior` for downstream historical decomposition.

# See Also
[`identify_arias_bayesian`](@ref), [`AriasSVARResult`](@ref)
"""
struct BayesianSetIdentifiedSVAR{T<:AbstractFloat}
    Q_draws::Vector{Matrix{T}}
    irf_draws::Array{T,4}
    weights::Vector{T}
    ess::T
    restrictions::SVARRestrictions
    varnames::Vector{String}
    n_unidentified::Int
    n_degenerate_weights::Int
    irf_quantiles::Array{T,4}
    irf_mean::Array{T,3}
    acceptance_rates::Vector{T}
    ess_fraction::T
    n_narrative_sims::Int
    _draw_indices::Vector{Int}
    _post::Union{Nothing, BVARPosterior{T}}
end

function BayesianSetIdentifiedSVAR{T}(Q_draws, irf_draws, weights, ess, restrictions,
        varnames, n_unidentified, n_degenerate_weights, irf_quantiles, irf_mean,
        acceptance_rates, ess_fraction, n_narrative_sims::Int;
        _draw_indices::Vector{Int}=Int[],
        _post::Union{Nothing, BVARPosterior{T}}=nothing) where {T<:AbstractFloat}
    BayesianSetIdentifiedSVAR{T}(Q_draws, irf_draws, weights, ess, restrictions,
        varnames, n_unidentified, n_degenerate_weights, irf_quantiles, irf_mean,
        acceptance_rates, ess_fraction, n_narrative_sims, _draw_indices, _post)
end

function BayesianSetIdentifiedSVAR{T}(Q_draws, irf_draws, weights, ess, restrictions,
        varnames, n_unidentified, n_degenerate_weights, irf_quantiles, irf_mean,
        acceptance_rates, ess_fraction) where {T<:AbstractFloat}
    BayesianSetIdentifiedSVAR{T}(Q_draws, irf_draws, weights, ess, restrictions,
        varnames, n_unidentified, n_degenerate_weights, irf_quantiles, irf_mean,
        acceptance_rates, ess_fraction, 0, Int[], nothing)
end

function Base.getproperty(r::BayesianSetIdentifiedSVAR, s::Symbol)
    s === :total_accepted && return size(getfield(r, :irf_draws), 1)
    getfield(r, s)
end

function Base.propertynames(::BayesianSetIdentifiedSVAR, private::Bool=false)
    (fieldnames(BayesianSetIdentifiedSVAR)..., :total_accepted)
end

Base.haskey(::BayesianSetIdentifiedSVAR, s::Symbol) =
    s === :total_accepted || hasfield(BayesianSetIdentifiedSVAR, s)
Base.getindex(r::BayesianSetIdentifiedSVAR, s::Symbol) = getproperty(r, s)

"""
Fraction of the nominal draw count below which importance weights are reported
as degenerate. Matches the conventional SMC resampling trigger.
"""
const _ARIAS_ESS_WARN_FRACTION = 0.1

"""
    _warn_low_ess(ess, ess_fraction, n, label)

Emit the degeneracy warning when the effective sample size has collapsed. Silent
when the weights are uniform (`ess_fraction == 1`), which is the sign-only case.
"""
function _warn_low_ess(ess::Real, ess_fraction::Real, n::Integer, label::AbstractString)
    (n > 0 && ess_fraction < _ARIAS_ESS_WARN_FRACTION) || return nothing
    @warn "$label: importance weights are degenerate — effective sample size " *
          "$(round(ess; digits=1)) of $n draws " *
          "($(round(100 * ess_fraction; digits=1))% < " *
          "$(round(Int, 100 * _ARIAS_ESS_WARN_FRACTION))%). A few draws carry almost all " *
          "the posterior mass, so weighted IRF summaries are far less precise than the " *
          "draw count suggests. Consider loosening the zero/sign/narrative restrictions or raising n_draws."
    nothing
end

# --- MA Coefficients (wrappers around the shared kernels in irf.jl) ---

"""Compute MA coefficients Φ_0, ..., Φ_horizon (length horizon+1)."""
function _compute_ma_coefficients(model::VARModel{T}, horizon::Int) where {T<:AbstractFloat}
    ma_coefficients(model.B, nvars(model), model.p, horizon + 1)
end

"""Compute structural IRF for rotation Q."""
function _compute_irf_for_Q(model::VARModel{T}, Q::Matrix{T}, Phi::Vector{Matrix{T}},
                            L::LowerTriangular{T,<:AbstractMatrix{T}}, horizon::Int) where {T<:AbstractFloat}
    structural_irf(Phi, L, Q, horizon)
end

# --- Restriction Checking ---

"""
    check(r, irf, A0, Aplus, fevd, shocks=nothing, hd=nothing) -> Bool

Rejection test for restriction `r`. Linear zeros are enforced as null-space rows
on `Q` rather than here. Narrative types evaluate on structural shocks ``ε``
and historical-decomposition contributions over the restricted dates.
"""
check(::AbstractSVARRestriction, irf, A0, Aplus, fevd) = true
check(r::AbstractSVARRestriction, irf, A0, Aplus, fevd, shocks, hd=nothing) =
    check(r, irf, A0, Aplus, fevd)

function check(r::SignRestriction, irf, A0, Aplus, fevd)
    val = irf[r.horizon + 1, r.variable, r.shock]
    r.sign > 0 ? val > 0 : val < 0
end

function check(r::A0SignRestriction, irf, A0, Aplus, fevd)
    A0 === nothing && return false
    val = A0[r.variable, r.shock]
    r.sign > 0 ? val > 0 : val < 0
end

function check(r::AplusSignRestriction, irf, A0, Aplus, fevd)
    Aplus === nothing && return false
    n = size(Aplus, 2)
    val = Aplus[_aplus_row(r, n), r.shock]
    r.sign > 0 ? val > 0 : val < 0
end

function check(r::ElasticityBound, irf, A0, Aplus, fevd)
    T = eltype(irf)
    num = irf[r.horizon + 1, r.numerator_var, r.shock]
    den = irf[r.horizon + 1, r.denominator_var, r.shock]
    abs(den) <= eps(T) && return false
    e = num / den
    T(r.lower) <= e <= T(r.upper)
end

function check(r::MagnitudeBound, irf, A0, Aplus, fevd)
    T = eltype(irf)
    val = irf[r.horizon + 1, r.variable, r.shock]
    T(r.lower) <= val <= T(r.upper)
end

function check(r::FEVDShareRestriction, irf, A0, Aplus, fevd)
    fevd === nothing && return false
    T = eltype(irf)
    share = fevd[r.variable, r.shock, r.horizon + 1]
    T(r.lower) <= share <= T(r.upper)
end

function check(r::CumulativeRestriction, irf, A0, Aplus, fevd)
    s = zero(eltype(irf))
    @inbounds for h in r.horizons
        s += irf[h + 1, r.variable, r.shock]
    end
    r.sign > 0 ? s > 0 : s < 0
end

check(::NarrativeShockRestriction, irf, A0, Aplus, fevd) = false
check(::NarrativeContributionRestriction, irf, A0, Aplus, fevd) = false

function check(r::NarrativeShockRestriction, irf, A0, Aplus, fevd, shocks, hd=nothing)
    shocks === nothing && return false
    T_eff, n = size(shocks)
    (1 <= r.shock <= n) || return false
    @inbounds for d in r.dates
        (1 <= d <= T_eff) || return false
        val = shocks[d, r.shock]
        r.sign > 0 ? (val > 0 || return false) : (val < 0 || return false)
    end
    true
end

function check(r::NarrativeContributionRestriction, irf, A0, Aplus, fevd, shocks, hd=nothing)
    H = if hd isa AbstractVector
        hd
    elseif irf !== nothing && shocks !== nothing
        _narrative_window_contributions(irf, shocks, r.variable, r.window)
    else
        return false
    end
    H === nothing && return false
    (1 <= r.shock <= length(H)) || return false
    _is_leading_contributor(H, r.shock, r.kind)
end

_is_narrative(::NarrativeShockRestriction) = true
_is_narrative(::NarrativeContributionRestriction) = true
_is_narrative(::AbstractSVARRestriction) = false
_has_narrative(r::SVARRestrictions) = any(_is_narrative, r.signs)

"""ADRR contribution of each shock to variable `i` over `window` (eq. 6–8)."""
function _narrative_window_contributions(irf::AbstractArray{T,3}, shocks::AbstractMatrix,
                                         variable::Int, window::UnitRange{Int}) where {T}
    t0, t1 = first(window), last(window)
    h = t1 - t0
    n = size(irf, 3)
    (1 <= t0 && t1 <= size(shocks, 1) && 0 <= h < size(irf, 1) &&
     1 <= variable <= size(irf, 2)) || return nothing
    H = zeros(T, n)
    @inbounds for j in 1:n
        s = zero(T)
        for ℓ in 0:h
            s += irf[ℓ + 1, variable, j] * shocks[t1 - ℓ, j]
        end
        H[j] = s
    end
    H
end

function _is_leading_contributor(H::AbstractVector{T}, shock::Int, kind::Symbol) where {T}
    abs_j = abs(H[shock])
    if kind === :overwhelming
        others = zero(T)
        @inbounds for k in eachindex(H)
            k == shock && continue
            others += abs(H[k])
        end
        return abs_j > others
    elseif kind === :least_important
        @inbounds for k in eachindex(H)
            k == shock && continue
            abs(H[k]) <= abs_j && return false
        end
        return true
    end
    @inbounds for k in eachindex(H)
        k == shock && continue
        abs(H[k]) >= abs_j && return false
    end
    true
end

function _narrative_dates(restrictions::SVARRestrictions)
    dates = Int[]
    for r in restrictions.signs
        if r isa NarrativeShockRestriction
            append!(dates, r.dates)
        elseif r isa NarrativeContributionRestriction
            append!(dates, collect(r.window))
        end
    end
    unique!(sort!(dates))
end

function _narrative_restrictions_hold(restrictions::SVARRestrictions, irf, shocks)
    all(restrictions.signs) do r
        _is_narrative(r) || return true
        check(r, irf, nothing, nothing, nothing, shocks, nothing)
    end
end

"""Analytical probability for pure shock-sign narrative restrictions (`nothing` if contribution restrictions exist)."""
function _exact_narrative_shock_omega(restrictions::SVARRestrictions, ::Type{T}) where {T<:AbstractFloat}
    seen = Dict{Tuple{Int,Int}, Int}()
    for r in restrictions.signs
        if r isa NarrativeContributionRestriction
            return nothing
        elseif r isa NarrativeShockRestriction
            for d in r.dates
                key = (r.shock, d)
                prev = get(seen, key, 0)
                if prev == 0
                    seen[key] = r.sign
                elseif prev != r.sign
                    return zero(T)  # contradictory signs at same (shock, date)
                end
            end
        end
    end
    isempty(seen) && return one(T)
    T(2.0)^(-length(seen))
end

"""Monte Carlo estimate of ADRR ``ω̂``: fraction of ``ε* ~ N(0,I)`` paths that satisfy the narrative restrictions.

When all narrative restrictions are pure `NarrativeShockRestriction`s across ``K``
distinct `(shock, date)` pairs, returns the exact analytical value ``2^{-K}``
(or `0` on contradictory restrictions) with zero Monte Carlo noise.
"""
function _omega_hat(restrictions::SVARRestrictions, irf::AbstractArray{T,3}, n::Int, ::Type{T};
                    n_sims::Int, rng::AbstractRNG) where {T<:AbstractFloat}
    exact = _exact_narrative_shock_omega(restrictions, T)
    exact !== nothing && return exact
    dates = _narrative_dates(restrictions)
    isempty(dates) && return one(T)
    tmax = last(dates)
    ε = zeros(T, tmax, n)
    n_ok = 0
    @inbounds for _ in 1:n_sims
        for t in dates, j in 1:n
            ε[t, j] = randn(rng, T)
        end
        _narrative_restrictions_hold(restrictions, irf, ε) && (n_ok += 1)
    end
    T(n_ok) / T(n_sims)
end

function _resolve_narrative_date_idx(lbl::AbstractString, post_lag_dates::Vector{String})::Int
    st = strip(lbl)
    idx = findfirst(==(st), post_lag_dates)
    idx !== nothing && return idx
    dt = tryparse(Dates.Date, st)
    if dt !== nothing
        for freq in (Quarterly, Monthly, Yearly, SemiAnnual, Daily)
            fmt = _format_date(dt, freq)
            idx = findfirst(==(fmt), post_lag_dates)
            idx !== nothing && return idx
        end
    else
        for freq in (Quarterly, Monthly, Yearly, SemiAnnual)
            idx = findfirst(d -> _format_date(d, freq) == st, post_lag_dates)
            idx !== nothing && return idx
        end
    end
    throw(ArgumentError(
        "Narrative calendar date '$st' not found in post-lag residual sample ($(first(post_lag_dates)) – $(last(post_lag_dates)))"))
end

function _resolve_narrative_restrictions(restrictions::SVARRestrictions,
                                         model_dates::Union{Nothing,Vector{String}},
                                         p::Int,
                                         T_eff::Int)::SVARRestrictions
    needs_res = any(r -> r isa NarrativeShockRestriction && isempty(r.dates) &&
                         r.date_labels !== nothing && !isempty(r.date_labels),
                    restrictions.signs)
    needs_res || return restrictions
    (model_dates === nothing || isempty(model_dates)) && throw(ArgumentError(
        "Cannot resolve calendar narrative restriction dates: model has no attached `dates`"))
    post_lag = if length(model_dates) == p + T_eff
        model_dates[(p + 1):end]
    elseif length(model_dates) == T_eff
        model_dates
    elseif length(model_dates) > T_eff
        model_dates[(end - T_eff + 1):end]
    else
        throw(ArgumentError(
            "Model dates length ($(length(model_dates))) cannot cover residual sample (T_eff=$T_eff, p=$p)"))
    end
    new_signs = AbstractSVARRestriction[
        if r isa NarrativeShockRestriction && isempty(r.dates) && r.date_labels !== nothing
            idxs = Int[_resolve_narrative_date_idx(lbl, post_lag) for lbl in r.date_labels]
            NarrativeShockRestriction(r.shock, idxs, r.sign, r.date_labels)
        else
            r
        end for r in restrictions.signs
    ]
    return SVARRestrictions(restrictions.zeros, new_signs, restrictions.n_vars, restrictions.n_shocks)
end

function _validate_narrative_sample(restrictions::SVARRestrictions, T_eff::Int)
    T_eff >= 1 || throw(ArgumentError("narrative restrictions require VAR residuals"))
    for r in restrictions.signs
        if r isa NarrativeShockRestriction
            isempty(r.dates) && r.date_labels !== nothing && throw(ArgumentError(
                "Unresolved calendar narrative dates $(r.date_labels); pass a dated model with `dates`"))
            for d in r.dates
                (1 <= d <= T_eff) || throw(ArgumentError(
                    "narrative date $d out of residual sample 1:$T_eff"))
            end
        elseif r isa NarrativeContributionRestriction
            w = r.window
            (1 <= first(w) && last(w) <= T_eff) || throw(ArgumentError(
                "narrative window $w out of residual sample 1:$T_eff"))
        end
    end
    nothing
end

"""Check finite-horizon IRF zeros (long-run / A0 / A+ zeros are enforced in the null space)."""
_check_zero_restrictions(irf::Array{T,3}, r::SVARRestrictions; tol::T=T(1e-10)) where {T} =
    all(r.zeros) do zr
        zr isa ZeroRestriction || return true
        abs(irf[zr.horizon + 1, zr.variable, zr.shock]) <= tol
    end

"""Check IRF sign restrictions only (pure-sign containers)."""
_check_sign_restrictions(irf::Array{T,3}, r::SVARRestrictions) where {T} =
    all(r.signs) do sr
        sr isa SignRestriction || return true
        sr.sign > 0 ? irf[sr.horizon + 1, sr.variable, sr.shock] > 0 :
                      irf[sr.horizon + 1, sr.variable, sr.shock] < 0
    end

_check_rejections(r::SVARRestrictions, irf, A0, Aplus, fevd) =
    all(r.signs) do sr
        _is_narrative(sr) && return true
        check(sr, irf, A0, Aplus, fevd)
    end

"""
    sign_check(r::SVARRestrictions) -> Function

Return `irf -> Bool` for `identify_sign`, SDFM, and counterfactuals. Computes FEVD
only when an FEVD-share restriction is present.

Throws `ArgumentError` if `r` contains [`A0SignRestriction`](@ref) or
[`AplusSignRestriction`](@ref): those `check` methods need the structural
matrices `A0`/`A₊`, which this IRF-only closure does not have. Use
[`identify_arias`](@ref) instead.
"""
function sign_check(r::SVARRestrictions)
    if any(s -> s isa Union{A0SignRestriction, AplusSignRestriction}, r.signs)
        throw(ArgumentError(
            "sign_check cannot evaluate A0/A+ sign restrictions (needs A0/A₊); " *
            "use identify_arias"))
    end
    if any(_is_narrative, r.signs)
        throw(ArgumentError(
            "sign_check cannot evaluate narrative restrictions (needs shocks); " *
            "use identify_arias"))
    end
    has_fevd = any(s -> s isa FEVDShareRestriction, r.signs)
    function (irf)
        fevd = nothing
        if has_fevd
            fevd = _compute_fevd(irf, size(irf, 2), size(irf, 1))[2]
        end
        _check_rejections(r, irf, nothing, nothing, fevd)
    end
end

# --- Zero Restriction Algorithm ---

"""Build constraint matrix for zero restrictions on shock j."""
function _build_zero_constraint_matrix(r::SVARRestrictions, shock::Int, Phi::Vector{Matrix{T}},
                                       L::LowerTriangular{T,<:AbstractMatrix{T}};
                                       B=nothing, C1=nothing) where {T<:AbstractFloat}
    ZF = _compute_ZF(r, Phi, L, shock; B=B, C1=C1)
    [Vector{T}(ZF[i, :]) for i in axes(ZF, 1)]
end

"""Draw unit vector from null space of constraints."""
function _draw_null_space_vector(constraints::Vector{Vector{T}}, n::Int; rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    isempty(constraints) && return (x = randn(rng, T, n); x / norm(x))

    F = reduce(vcat, [c' for c in constraints])
    svd_result = svd(F, full=true)
    V = transpose(svd_result.Vt)
    tol = max(size(F)...) * eps(T) * (isempty(svd_result.S) ? one(T) : maximum(svd_result.S))
    rank_F = sum(svd_result.S .> tol)
    null_dim = n - rank_F
    null_dim <= 0 && throw(IdentificationError("Zero restrictions over-constrain shock"))

    N = V[:, (rank_F + 1):n]
    z = randn(rng, T, null_dim)
    q = N * z
    q / norm(q)
end

"""Shock processing order for RWZ (2010) Thm 1: decreasing count of zero restrictions (stable on ties)."""
function _rwz_shock_order(restrictions::SVARRestrictions, n::Int)
    orders = _zeros_per_shock(restrictions, n)
    sortperm(orders; rev=true)
end

"""Draw orthogonal Q satisfying zero restrictions (Algorithm 2, Arias et al. 2018)."""
function _draw_Q_with_zero_restrictions(r::SVARRestrictions, Phi::Vector{Matrix{T}},
                                         L::LowerTriangular{T,<:AbstractMatrix{T}};
                                         rng::AbstractRNG=Random.default_rng(),
                                         B=nothing, C1=nothing) where {T<:AbstractFloat}
    n = r.n_vars
    perm = _rwz_shock_order(r, n)
    Q = zeros(T, n, n)
    ortho_constraints = Vector{Vector{T}}()
    for k in 1:n
        s = perm[k]
        zero_constraints = _build_zero_constraint_matrix(r, s, Phi, L; B=B, C1=C1)
        q = _draw_null_space_vector(vcat(zero_constraints, ortho_constraints), n; rng=rng)
        Q[:, s] = q
        push!(ortho_constraints, q)
    end
    ortho_tol = max(T(1e-10), T(100) * eps(T))
    norm(Q' * Q - I) < ortho_tol || throw(IdentificationError(
        "identify_arias: orthogonal draw Q failed orthogonality tolerance (‖Q'Q - I‖ = $(norm(Q' * Q - I)))."))
    Q
end

# --- Arias et al. (2018) Setup & Volume Element Helpers ---

function _zr_dedup_key(zr::AbstractSVARRestriction)
    if zr isa ZeroRestriction
        return (:zero, zr.variable, zr.shock, zr.horizon)
    elseif zr isa LongRunZeroRestriction
        return (:lr, zr.variable, zr.shock, -1)
    elseif zr isa A0ZeroRestriction
        return (:a0, zr.variable, zr.shock, -1)
    elseif zr isa AplusZeroRestriction
        return (:aplus, zr.variable, zr.shock, zr.lag)
    end
    return (typeof(zr), 0, 0, 0)
end

function _zeros_per_shock_effective(restrictions::SVARRestrictions, n::Int;
                                    Phi=nothing, L=nothing, B=nothing, C1=nothing)
    if Phi !== nothing && L !== nothing
        return Int[_matrix_rank(_compute_ZF(restrictions, Phi, L, s; B=B, C1=C1)) for s in 1:n]
    end
    seen = [Set{Tuple{Symbol,Int,Int,Int}}() for _ in 1:n]
    for zr in restrictions.zeros
        if 1 <= zr.shock <= n
            push!(seen[zr.shock], _zr_dedup_key(zr))
        end
    end
    return Int[length(seen[s]) for s in 1:n]
end

"""Precomputed auxiliary data for Arias et al. (2018) importance weight computation."""
struct _AriasSVARSetup{T<:AbstractFloat}
    W::Vector{Matrix{T}}          # Auxiliary matrices W_k (s_k × n) in shock_order
    zeros_per_shock::Vector{Int}  # z_s per shock (original shock index 1..n)
    sphere_dims::Vector{Int}      # s_k = n - (k-1) - z_{perm[k]} in shock_order
    dim::Int                      # total sphere dimension = Σ s_k
    shock_order::Vector{Int}      # perm: shocks sorted by decreasing z_s
end

function _AriasSVARSetup(restrictions::SVARRestrictions, n::Int, ::Type{T};
                        rng::AbstractRNG=Random.default_rng(),
                        Phi=nothing, L=nothing, B=nothing, C1=nothing) where {T<:AbstractFloat}
    zeros_per_shock = _zeros_per_shock_effective(restrictions, n; Phi=Phi, L=L, B=B, C1=C1)
    perm = sortperm(zeros_per_shock; rev=true)
    sphere_dims = [n - (k - 1) - zeros_per_shock[perm[k]] for k in 1:n]
    any(<=(0), sphere_dims) && throw(IdentificationError(
        "Zero restrictions over-constrain Q (sphere_dims=$sphere_dims, shock_order=$perm)"))
    W = [randn(rng, T, s, n) for s in sphere_dims]
    _AriasSVARSetup{T}(W, zeros_per_shock, sphere_dims, sum(sphere_dims), perm)
end

"""Safe log|det(A)| — returns -Inf for singular matrices."""
function _log_abs_det(A::AbstractMatrix{T}) where {T}
    lad = logabsdet(A)
    isfinite(lad[1]) ? lad[1] : T(-Inf)
end

"""Central finite-difference Jacobian of f at x."""
function _numerical_jacobian(f, x::AbstractVector{T}; fd_eps::T=T(1e-7)) where {T}
    n = length(x)
    f0 = f(x)
    m = length(f0)
    J = zeros(T, m, n)
    xp = copy(x)
    xm = copy(x)
    for i in 1:n
        xp[i] = x[i] + fd_eps
        xm[i] = x[i] - fd_eps
        fp = f(xp)
        fm = f(xm)
        J[:, i] = (fp - fm) / (2 * fd_eps)
        xp[i] = x[i]
        xm[i] = x[i]
    end
    J
end

"""
Log volume element of f restricted to manifold {h(x)=0}.
Computes 0.5 * log|det(N'*N)| where N = Df * nullspace(Dh).
"""
function _volume_from_jacobians(Df::AbstractMatrix, Dh::AbstractMatrix, ::Type{T}) where {T}
    Ns = nullspace(Dh)
    size(Ns, 2) == 0 && return T(-Inf)
    Nproj = Df * Ns
    G = Nproj' * Nproj
    T(0.5) * _log_abs_det(G)
end

function _log_volume_element(f, x::AbstractVector{T}, h) where {T}
    Df = ForwardDiff.jacobian(f, x)
    Dh = ForwardDiff.jacobian(h, x)
    _volume_from_jacobians(Df, Dh, T)
end

"""Central-difference volume element (FD pin / SID-27 comparison)."""
function _log_volume_element_fd(f, x::AbstractVector{T}, h) where {T}
    Df = _numerical_jacobian(f, x)
    Dh = _numerical_jacobian(h, x)
    _volume_from_jacobians(Df, Dh, T)
end

"""Pack (A0, Aplus) into a single vector."""
_pack_structural(A0::Matrix{T}, Aplus::Matrix{T}) where {T} = vcat(vec(A0), vec(Aplus))

"""Unpack vector into (A0 n×n, Aplus m×n)."""
function _unpack_structural(x::AbstractVector{T}, n::Int, m::Int) where {T}
    A0 = reshape(x[1:n*n], n, n)
    Aplus = reshape(x[n*n+1:end], m, n)
    (A0, Aplus)
end

# --- Structural ↔ Reduced-Form Mappings ---

"""Structural → reduced-form: (A0, Aplus) → (B, Σ).

Under RWZ row convention ``y_t' A_0 = x_t' A_+ + ε_t'`` with ``A_0 = L^{-T} Q``,
``A_0^{-1} = Q' L'`` so ``B_0 = A_0^{-T} = L Q`` and ``Σ = B_0 B_0' = (A_0^{-1})' A_0^{-1}``.
"""
function _struct_to_rf(A0::AbstractMatrix, Aplus::AbstractMatrix)
    A0m = A0 isa Matrix ? A0 : Matrix(A0)
    A0_inv = robust_inv(A0m)
    B = Aplus * A0_inv
    Sigma = transpose(A0_inv) * A0_inv
    (B, Sigma)
end

"""Reduced-form → structural: (B, L, Q) → (A0, Aplus).

RWZ row convention ``y_t' A_0``: ``A_0 = L^{-T} Q``. The column-convention
impact matrix is ``A_0^{-1} = L Q``, the transpose-inverse of this `A0`.
"""
function _rf_to_struct(B::Matrix{T}, L::LowerTriangular{T,<:AbstractMatrix{T}}, Q::Matrix{T}) where {T}
    A0 = Matrix{T}(L') \ Q   # A0 = inv(L') * Q  (y'A0, not A0^{-1}=LQ)
    Aplus = B * A0
    (A0, Aplus)
end

# --- Sphere Coordinate Mappings ---

"""Compute zero-restriction constraint rows for shock j.

Finite-horizon zeros use ``e_v' Φ_h L``. Long-run zeros use ``e_v' C(1) L``
with ``C(1) = (I - \\sum A_i)^{-1}``. ``A_0`` zeros use ``e_v' L^{-T}``
(``A_0 = L^{-T} Q``). ``A_+`` zeros use the corresponding row of ``B L^{-T}``.
"""
function _compute_ZF(restrictions::SVARRestrictions, Phi::Vector{<:AbstractMatrix},
                     L::LowerTriangular, shock_j::Int;
                     B::Union{Nothing,AbstractMatrix}=nothing,
                     C1::Union{Nothing,AbstractMatrix}=nothing)
    T = eltype(L)
    n = size(L, 1)
    rows = Vector{Vector{T}}()
    C1_local = C1
    LinvT = nothing
    for zr in restrictions.zeros
        zr.shock == shock_j || continue
        if zr isa ZeroRestriction
            push!(rows, Vector{T}((Phi[zr.horizon + 1] * L)[zr.variable, :]))
        elseif zr isa LongRunZeroRestriction
            if C1_local === nothing
                B === nothing && throw(ArgumentError("identify_arias: long-run zero restrictions require reduced-form VAR coefficient matrix B."))
                p = (size(B, 1) - 1) ÷ n
                C1_local = _C1_from_B(B, n, p)
            end
            push!(rows, Vector{T}((C1_local * L)[zr.variable, :]))
        elseif zr isa A0ZeroRestriction
            e = zeros(T, n)
            e[zr.variable] = one(T)
            push!(rows, Vector{T}(L \ e))
        elseif zr isa AplusZeroRestriction
            B === nothing && throw(ArgumentError("identify_arias: A+ zero restrictions require reduced-form VAR coefficient matrix B."))
            if LinvT === nothing
                LinvT = Matrix{T}(L' \ I(n))
            end
            row_idx = _aplus_row(zr, n)
            (1 <= row_idx <= size(B, 1)) || throw(ArgumentError(
                "A+ restriction lag=$(zr.lag) equation=$(zr.variable) is outside B ($(size(B, 1)) rows)"))
            push!(rows, Vector{T}((B * LinvT)[row_idx, :]))
        end
    end
    isempty(rows) ? zeros(T, 0, n) : reduce(vcat, [rw' for rw in rows])
end

# =============================================================================
# RWZ rank / order condition (Rubio-Ramírez, Waggoner & Zha 2010, Theorem 1)
# =============================================================================

"""
    IdentificationStatus

Rubio-Ramírez, Waggoner & Zha (2010) rank/order diagnostic for linear zero
restrictions. `status` is `:exact`, `:over`, `:under`, or `:set`.

# Fields
- `status::Symbol`: classification of the restriction pattern
- `ranks::Vector{Int}`: ``\\mathrm{rank}(M_j)`` for shock ``j = 1:n``, where
  ``M_j`` stacks the linear zero-restriction rows of shock ``j``
- `orders::Vector{Int}`: number of linear zeros on shock ``j``
- `n_overidentifying::Int`: ``\\sum_j \\max(\\mathrm{rank}_j - (n-j), 0)``
"""
struct IdentificationStatus
    status::Symbol
    ranks::Vector{Int}
    orders::Vector{Int}
    n_overidentifying::Int
    function IdentificationStatus(status::Symbol, ranks::Vector{Int},
                                  orders::Vector{Int}, n_overidentifying::Int)
        status in (:exact, :over, :under, :set) || throw(ArgumentError(
            "status must be :exact, :over, :under, or :set, got :$status"))
        length(ranks) == length(orders) ||
            throw(ArgumentError("ranks and orders must have the same length"))
        n_overidentifying >= 0 || throw(ArgumentError("n_overidentifying must be ≥ 0"))
        new(status, ranks, orders, n_overidentifying)
    end
end

function Base.:(==)(a::IdentificationStatus, b::IdentificationStatus)
    return a.status == b.status &&
           a.ranks == b.ranks &&
           a.orders == b.orders &&
           a.n_overidentifying == b.n_overidentifying
end

function Base.hash(s::IdentificationStatus, h::UInt)
    return hash(s.status, hash(s.ranks, hash(s.orders, hash(s.n_overidentifying, h))))
end

Base.Bool(st::IdentificationStatus) = st.status !== :under

function Base.convert(::Type{Bool}, st::IdentificationStatus)
    return st.status !== :under
end

function _zeros_per_shock(restrictions::SVARRestrictions, n::Int)
    orders = zeros(Int, n)
    for zr in restrictions.zeros
        (1 <= zr.shock <= n) && (orders[zr.shock] += 1)
    end
    return orders
end

function _matrix_rank(A::AbstractMatrix{T}) where {T<:AbstractFloat}
    (size(A, 1) == 0 || size(A, 2) == 0) && return 0
    svals = svdvals(A)
    isempty(svals) && return 0
    tol = max(size(A)...) * Base.eps(T) * maximum(svals)
    return count(>(tol), svals)
end

function _rwz_phi_length(restrictions::SVARRestrictions)
    h = 0
    for zr in restrictions.zeros
        h = max(h, _restriction_horizon(zr))
    end
    return h + 1
end

function _rwz_classify(ranks::Vector{Int}, orders::Vector{Int}, n::Int, has_signs::Bool;
                       perm::Vector{Int}=sortperm(orders; rev=true))
    short = false
    extra = false
    n_over = 0
    @inbounds for k in 1:n
        s = perm[k]
        need = n - k
        ranks[s] < need && (short = true)
        ranks[s] > need && (extra = true)
        n_over += max(ranks[s] - need, 0)
    end
    status = if !short && !extra
        :exact
    elseif !short && extra
        :over
    else
        drawable = true
        @inbounds for k in 1:n
            s = perm[k]
            if ranks[s] > n - k
                drawable = false
                break
            end
        end
        (has_signs && drawable) ? :set : :under
    end
    (status, n_over)
end

function _draw_generic_structural(n::Int, m::Int, ::Type{T};
                                  rng::AbstractRNG) where {T<:AbstractFloat}
    A0 = randn(rng, T, n, n)
    @inbounds for i in 1:n
        A0[i, i] += T(2n)
    end
    Aplus = randn(rng, T, m, n)
    (A0, Aplus)
end

function _accumulate_zf_ranks!(ranks::Vector{Int}, restrictions::SVARRestrictions,
                               B::AbstractMatrix{T}, Sigma::AbstractMatrix{T},
                               n::Int, p::Int, phi_len::Int;
                               perm::Vector{Int}=_rwz_shock_order(restrictions, n),
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    L = safe_cholesky(Matrix{T}(Sigma))
    Phi = ma_coefficients(Matrix{T}(B), n, p, phi_len)
    C1 = any(z -> z isa LongRunZeroRestriction, restrictions.zeros) ?
         _C1_from_B(B, n, p) : nothing
    # Sequential RWZ (2010) Thm 1 rank check: shock perm[k] must add independent
    # linear restrictions beyond orthogonality to previously drawn columns q_{perm[1..k-1]}.
    Q_prev = Matrix{T}(undef, 0, n)
    for k in 1:n
        s = perm[k]
        ZF = _compute_ZF(restrictions, Phi, L, s; B=B, C1=C1)
        r_prev = size(Q_prev, 1)
        M = if r_prev == 0
            ZF
        elseif size(ZF, 1) == 0
            Q_prev
        else
            vcat(Q_prev, ZF)
        end
        r_M = _matrix_rank(M)
        eff_rank = max(r_M - r_prev, 0)
        ranks[s] = max(ranks[s], eff_rank)
        if r_M < n
            q = if size(M, 1) == 0
                x = randn(rng, T, n)
                x / norm(x)
            else
                F = svd(M; full=true)
                V = transpose(F.Vt)
                N = V[:, (r_M + 1):n]
                z = randn(rng, T, n - r_M)
                qv = N * z
                qv / norm(qv)
            end
            Q_prev = vcat(Q_prev, reshape(q, 1, n))
        end
    end
    nothing
end

"""
    check_identification(model::VARModel, restrictions::SVARRestrictions;
                         n_points=10, rng) -> IdentificationStatus
    check_identification(n::Integer, restrictions::SVARRestrictions) -> IdentificationStatus

Rubio-Ramírez, Waggoner & Zha (2010) Theorem 1: with zeros ordered so shock
``j`` has ``q_j`` linear restrictions, the SVAR is globally identified almost
everywhere if and only if ``\\mathrm{rank}(M_j(f(A_0, A_+))) = n - j`` for
``j = 1,\\ldots,n`` at a generic point. ``M_j`` is the stack of SID-14
zero-restriction rows for shock ``j``.

The `model` method evaluates those ranks at the estimated reduced form and at
`n_points` random ``(A_0, A_+)``, taking the maximum (generic rank). The `n`
method checks the order condition only, treating the zeros as independent.

Sign (rejection) restrictions do not enter the rank: a shortfall of zeros with
a drawable null space and at least one sign is classified `:set`. `:under`
means the equalities cannot identify the rotation. `:over` means some shock
has more independent zeros than the null space admits; `identify_arias` and
`identify_uhlig` throw [`IdentificationError`](@ref) for both `:under` and
`:over`.

# Returns
[`IdentificationStatus`](@ref) with `status ∈ (:exact, :over, :under, :set)`.
"""
function check_identification(model::VARModel{T}, restrictions::SVARRestrictions;
                              n_points::Int=10,
                              rng::AbstractRNG=Random.default_rng(),
                              seed::Union{Integer,Nothing}=nothing,
                              kwargs...) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(model)
    n_points >= 1 || throw(ArgumentError("n_points must be ≥ 1, got $n_points"))
    restrictions.n_vars == n || throw(ArgumentError(
        "Restriction dimension ($(restrictions.n_vars)) must match model ($n)"))
    orders = _zeros_per_shock(restrictions, n)
    perm = _rwz_shock_order(restrictions, n)
    ranks = zeros(Int, n)
    phi_len = _rwz_phi_length(restrictions)
    p = model.p
    mrow = size(model.B, 1)
    try
        _accumulate_zf_ranks!(ranks, restrictions, model.B, model.Sigma, n, p, phi_len;
                              perm=perm, rng=rng)
    catch err
        _is_rejectable_draw_error(err) || rethrow(err)
    end
    _suppress_warnings() do
        for _ in 1:n_points
            try
                A0, Aplus = _draw_generic_structural(n, mrow, T; rng=rng)
                B_rf, Sigma_rf = _struct_to_rf(A0, Aplus)
                _accumulate_zf_ranks!(ranks, restrictions, B_rf, Sigma_rf, n, p, phi_len;
                                      perm=perm, rng=rng)
            catch err
                _is_rejectable_draw_error(err) || rethrow(err)
                continue
            end
        end
    end
    status, n_over = _rwz_classify(ranks, orders, n, !isempty(restrictions.signs); perm=perm)
    return IdentificationStatus(status, ranks, orders, n_over)
end

function check_identification(n::Integer, restrictions::SVARRestrictions)
    n_int = Int(n)
    n_int >= 1 || throw(ArgumentError("n must be positive"))
    restrictions.n_vars == n_int || throw(ArgumentError(
        "Restriction dimension ($(restrictions.n_vars)) must match n=$n_int"))
    orders = _zeros_per_shock(restrictions, n_int)
    perm = _rwz_shock_order(restrictions, n_int)
    ranks = copy(orders)
    status, n_over = _rwz_classify(ranks, orders, n_int, !isempty(restrictions.signs); perm=perm)
    return IdentificationStatus(status, ranks, orders, n_over)
end

"""
    add_zero!(restr::SVARRestrictions, mat::Symbol, var::Integer, shock::Integer;
              horizon=0) -> SVARRestrictions

Validate and append a linear zero restriction to `restr.zeros` in place.

# Arguments
- `restr::SVARRestrictions`: restriction container mutated in place.
- `mat::Symbol`: target matrix — `:A` / `:A0` (contemporaneous structural `A₀`), `:Ap` / `:Aplus` (lag-1 structural `A₊`), or `:B` / `:L` / `:C` (impulse response or long-run impact).
- `var::Integer`: 1-based variable or equation index.
- `shock::Integer`: 1-based structural shock index.

# Keyword Arguments
- `horizon=0`: impulse-response horizon (`Int >= 0` or `:long_run`) when `mat` is `:B`, `:L`, or `:C`.

# Returns
- `SVARRestrictions`: the updated container `restr`.
"""
function add_zero!(restr::SVARRestrictions, mat::Symbol, var::Integer, shock::Integer;
                   horizon=0)
    r = if mat in (:A, :A0)
        A0ZeroRestriction(Int(var), Int(shock))
    elseif mat in (:Ap, :Aplus)
        AplusZeroRestriction(Int(var), Int(shock), 1)
    elseif mat in (:B, :L, :C)
        zero_restriction(Int(var), Int(shock); horizon=horizon)
    else
        throw(ArgumentError("Unknown restriction matrix: :$mat"))
    end
    _validate_restriction(r, restr.n_vars)
    push!(restr.zeros, r)
    return restr
end

function _assert_rwz_identified(restrictions::SVARRestrictions, model::VARModel;
                                rng::AbstractRNG=Random.default_rng())
    # Copy so generic (A₀, A₊) probes do not advance the caller's Q-draw stream.
    st = check_identification(model, restrictions; rng=copy(rng))
    if st.status === :under || st.status === :over
        n = nvars(model)
        perm = _rwz_shock_order(restrictions, n)
        needed = zeros(Int, n)
        for k in 1:n
            needed[perm[k]] = n - k
        end
        kind = st.status === :over ? "overidentified" : "underidentified"
        throw(IdentificationError(
            "SVAR is $kind by the RWZ rank/order condition " *
            "(status=:$(st.status); ranks=$(st.ranks), orders=$(st.orders), " *
            "need rank(M_j)=$needed)."))
    end
    st
end

"""
Compute QR sign patterns for each shock's M_k matrix (in `setup.shock_order`).
Returns Vector{Vector{Int}} where signs[k][col] is +1 or -1.
Used to fix the sign convention across finite-difference perturbations.
"""
function _compute_qr_signs(Q::AbstractMatrix{T}, setup::_AriasSVARSetup,
                           restrictions::SVARRestrictions,
                           Phi::Vector{<:AbstractMatrix}, L::LowerTriangular;
                           B=nothing, C1=nothing) where {T}
    n = size(Q, 1)
    signs = Vector{Vector{Int}}(undef, n)
    perm = setup.shock_order

    for k in 1:n
        s = perm[k]
        parts = Matrix{T}[]
        k > 1 && push!(parts, Matrix{T}(Q[:, perm[1:(k - 1)]]'))
        ZF_s = _compute_ZF(restrictions, Phi, L, s; B=B, C1=C1)
        size(ZF_s, 1) > 0 && push!(parts, Matrix{T}(ZF_s))
        push!(parts, Matrix{T}(setup.W[k]))

        M_k = vcat(parts...)
        F = qr(M_k')
        R_diag = diag(F.R)
        signs[k] = [R_diag[col] < zero(T) ? -1 : 1 for col in 1:length(R_diag)]
    end

    signs
end

"""Convert orthogonal matrix Q to sphere coordinates w using setup's W matrices.

When `ref_signs` is provided, uses the fixed sign convention from a reference point
instead of re-evaluating `sign(diag(R))`. This eliminates discontinuities in the
QR sign correction that cause unreliable finite-difference Jacobians.
"""
function _Q_to_spheres(Q::AbstractMatrix, setup::_AriasSVARSetup, restrictions::SVARRestrictions,
                       Phi::Vector{<:AbstractMatrix}, L::LowerTriangular;
                       ref_signs::Union{Nothing, Vector{Vector{Int}}}=nothing,
                       B=nothing, C1=nothing)
    T = eltype(Q)
    n = size(Q, 1)
    w_parts = Vector{Vector{T}}()
    perm = setup.shock_order

    for k in 1:n
        s = perm[k]
        s_k = setup.sphere_dims[k]
        s_k <= 0 && continue

        # Build M_k: stack [Q[:, perm[1:k-1]]'; ZF_s; W_k]
        parts = Matrix{T}[]
        k > 1 && push!(parts, Matrix{T}(Q[:, perm[1:(k - 1)]]'))
        ZF_s = _compute_ZF(restrictions, Phi, L, s; B=B, C1=C1)
        size(ZF_s, 1) > 0 && push!(parts, Matrix{T}(ZF_s))
        push!(parts, Matrix{T}(setup.W[k]))

        M_k = vcat(parts...)
        # QR of M_k' with sign correction
        F = qr(M_k')
        K = Matrix{T}(F.Q)
        R_diag = diag(F.R)
        if ref_signs !== nothing
            for col in 1:size(K, 2)
                ref_signs[k][col] < 0 && (K[:, col] = -K[:, col])
            end
        else
            for col in 1:size(K, 2)
                R_diag[col] < 0 && (K[:, col] = -K[:, col])
            end
        end

        # Last s_k columns form null-space basis
        K_k = K[:, end-s_k+1:end]
        w_k = K_k' * Q[:, s]
        push!(w_parts, w_k)
    end

    vcat(w_parts...)
end

"""Convert sphere coordinates w back to orthogonal matrix Q."""
function _spheres_to_Q(w::AbstractVector{T}, setup::_AriasSVARSetup, restrictions::SVARRestrictions,
                       Phi::Vector{<:AbstractMatrix}, L::LowerTriangular;
                       B=nothing, C1=nothing) where {T}
    n = length(setup.sphere_dims)
    Q = zeros(T, n, n)
    offset = 0
    perm = setup.shock_order

    for k in 1:n
        s = perm[k]
        s_k = setup.sphere_dims[k]
        if s_k <= 0
            throw(IdentificationError("Zero restrictions over-constrain shock $s"))
        end

        w_k = w[offset+1:offset+s_k]
        offset += s_k

        # Build same M_k as in _Q_to_spheres
        parts = Matrix{T}[]
        k > 1 && push!(parts, Matrix{T}(Q[:, perm[1:(k - 1)]]'))
        ZF_s = _compute_ZF(restrictions, Phi, L, s; B=B, C1=C1)
        size(ZF_s, 1) > 0 && push!(parts, Matrix{T}(ZF_s))
        push!(parts, Matrix{T}(setup.W[k]))

        M_k = vcat(parts...)
        F = qr(M_k')
        K = Matrix{T}(F.Q)
        R_diag = diag(F.R)
        for col in 1:size(K, 2)
            R_diag[col] < 0 && (K[:, col] = -K[:, col])
        end

        K_k = K[:, end-s_k+1:end]
        Q[:, s] = K_k * w_k
    end

    Q
end

"""Draw w from product of unit spheres S^{s_1-1} × ... × S^{s_n-1}."""
function _draw_w(setup::_AriasSVARSetup{T}; rng::AbstractRNG=Random.default_rng()) where {T}
    w_parts = Vector{T}()
    for s_j in setup.sphere_dims
        x = randn(rng, T, s_j)
        append!(w_parts, x / norm(x))
    end
    Vector{T}(w_parts)
end

# --- Volume Element Closures ---

"""
Build closure ff_h: structural_vec → (B, Σ, w) for volume element computation.
Maps structural parameters to reduced-form parameters + sphere coordinates.

QR column signs use `R_diag < 0` on the current input. For `ForwardDiff.Dual`
that comparison is on the primal value, so the sign pattern is frozen at the
seed point (the Issue #37 FD discontinuity does not arise under AD). The
closure is stateless and thread-safe.
"""
function _build_ff_h(setup::_AriasSVARSetup, restrictions::SVARRestrictions,
                     n::Int, m::Int, p::Int, max_h::Int)
    function ff_h(x::AbstractVector)
        A0, Aplus = _unpack_structural(x, n, m)
        A0m = A0 isa Matrix ? A0 : Matrix(A0)
        Aplusm = Aplus isa Matrix ? Aplus : Matrix(Aplus)
        B_rf, Sigma_rf = _struct_to_rf(A0m, Aplusm)

        L_rf = safe_cholesky(Sigma_rf)
        Q_rf = Matrix(L_rf') * A0m

        Phi_rf = ma_coefficients(B_rf isa Matrix ? B_rf : Matrix(B_rf), n, p, max_h + 1)

        w_rf = _Q_to_spheres(Q_rf, setup, restrictions, Phi_rf, L_rf; B=B_rf)

        vcat(vec(B_rf), _vech(Sigma_rf), w_rf)
    end
    ff_h
end

"""FD companion of `_build_ff_h` with QR signs frozen at the first (primal) call."""
function _build_ff_h_fd(setup::_AriasSVARSetup{T}, restrictions::SVARRestrictions,
                        n::Int, m::Int, p::Int, max_h::Int) where {T}
    ref_signs_storage = Ref{Union{Nothing, Vector{Vector{Int}}}}(nothing)
    first_call = Ref(true)
    function ff_h(x::AbstractVector)
        A0, Aplus = _unpack_structural(x, n, m)
        B_rf, Sigma_rf = _struct_to_rf(Matrix{T}(A0), Matrix{T}(Aplus))
        L_rf = safe_cholesky(Sigma_rf)
        Q_rf = Matrix{T}(L_rf') * A0
        Phi_rf = ma_coefficients(Matrix{T}(B_rf), n, p, max_h + 1)
        if first_call[]
            ref_signs_storage[] = _compute_qr_signs(Q_rf, setup, restrictions, Phi_rf, L_rf; B=B_rf)
            first_call[] = false
        end
        w_rf = _Q_to_spheres(Q_rf, setup, restrictions, Phi_rf, L_rf;
                              ref_signs=ref_signs_storage[], B=B_rf)
        vcat(vec(B_rf), _vech(Sigma_rf), w_rf)
    end
    ff_h
end

"""Extract lower triangle of symmetric matrix (vectorize unique elements)."""
function _vech(A::AbstractMatrix{T}) where {T}
    n = size(A, 1)
    v = Vector{T}(undef, n * (n + 1) ÷ 2)
    k = 0
    for j in 1:n, i in j:n
        k += 1
        v[k] = A[i, j]
    end
    v
end

"""Build closure for zero restriction evaluation at structural params."""
function _build_zero_restrictions_fn(restrictions::SVARRestrictions, n::Int, m::Int, p::Int, max_h::Int,
                                      ::Type{T}=Float64) where {T}
    isempty(restrictions.zeros) && return x -> T[]

    function zero_fn(x::AbstractVector)
        Tx = eltype(x)
        A0, Aplus = _unpack_structural(x, n, m)
        A0m = A0 isa Matrix ? A0 : Matrix(A0)
        Aplusm = Aplus isa Matrix ? Aplus : Matrix(Aplus)
        A0_inv = robust_inv(A0m)
        B_rf = Aplusm * A0_inv

        Phi = ma_coefficients(B_rf, n, p, max(max_h + 1, 1))

        vals = Vector{Tx}(undef, length(restrictions.zeros))
        for (idx, zr) in enumerate(restrictions.zeros)
            vals[idx] = _zero_residual(zr, Phi, A0m, Aplusm, A0_inv, B_rf, n, p)
        end
        vals
    end
    zero_fn
end

_zero_residual(zr::ZeroRestriction, Phi, A0, Aplus, A0_inv, B_rf, n, p) =
    (Phi[zr.horizon + 1] * transpose(A0_inv))[zr.variable, zr.shock]

function _zero_residual(zr::LongRunZeroRestriction, Phi, A0, Aplus, A0_inv, B_rf, n, p)
    C1 = _C1_from_B(B_rf, n, p)
    (C1 * transpose(A0_inv))[zr.variable, zr.shock]
end

_zero_residual(zr::A0ZeroRestriction, Phi, A0, Aplus, A0_inv, B_rf, n, p) =
    A0[zr.variable, zr.shock]

_zero_residual(zr::AplusZeroRestriction, Phi, A0, Aplus, A0_inv, B_rf, n, p) =
    Aplus[_aplus_row(zr, n), zr.shock]

# --- Importance Weights (Proposition 4, Arias et al. 2018) ---

"""
Compute draw-dependent importance weight for Q.

For zero+sign restrictions, the weight corrects for the non-uniform proposal
distribution on Q induced by the zero-restriction constraint manifold.
Uses the volume element formula from Proposition 4 of Arias et al. (2018, Econometrica).

The weight is: w = exp(log|v_e(f_h)| - log|v_e(ff_h|Z=0)|)
where f_h is the structural-to-reduced-form map and ff_h includes sphere coordinates.
"""
function _compute_importance_weight(Q::Matrix{T}, model::VARModel{T},
                                     setup::_AriasSVARSetup{T}, restrictions::SVARRestrictions,
                                     Phi::Vector{Matrix{T}}, L::LowerTriangular{T,<:AbstractMatrix{T}},
                                     ff_h, zero_fn) where {T}
    isempty(restrictions.zeros) && return one(T)

    n = nvars(model)
    m = size(model.B, 1)  # 1 + n*p

    A0, Aplus = _rf_to_struct(model.B, L, Q)
    structpara = _pack_structural(A0, Aplus)

    # Analytical numerator: log|v_e(f_h)|
    # From Proposition 4: n(n+1)/2 * log(2) - (2n + m + 1) * log|det(A0)|
    log_ve_fh = T(n * (n + 1)) / 2 * log(T(2)) - T(2n + m + 1) * _log_abs_det(A0)

    log_ve_gfhZ = _log_volume_element(ff_h, structpara, zero_fn)

    # Guard against numerical issues: caller skips non-finite log-weights
    # (do not substitute unit weight — SID-19).
    log_w = log_ve_fh - log_ve_gfhZ
    isfinite(log_w) || return T(NaN)

    exp(log_w)
end

function _compute_importance_weight(Q::Matrix{T}, model::VARModel{T},
                                     setup::_AriasSVARSetup{T}, restrictions::SVARRestrictions,
                                     Phi::Vector{Matrix{T}}, L::LowerTriangular{T,<:AbstractMatrix{T}}) where {T}
    isempty(restrictions.zeros) && return one(T)
    n = nvars(model)
    p = model.p
    m = size(model.B, 1)
    max_h = maximum(_restriction_horizon(zr) for zr in restrictions.zeros)
    ff_h = _build_ff_h(setup, restrictions, n, m, p, max_h)
    zero_fn = _build_zero_restrictions_fn(restrictions, n, m, p, max_h, T)
    _compute_importance_weight(Q, model, setup, restrictions, Phi, L, ff_h, zero_fn)
end

"""FD importance weight (SID-27 pin): freeze-QR finite differences, new closures."""
function _compute_importance_weight_fd(Q::Matrix{T}, model::VARModel{T},
                                       setup::_AriasSVARSetup{T}, restrictions::SVARRestrictions,
                                       Phi::Vector{Matrix{T}}, L::LowerTriangular{T,<:AbstractMatrix{T}}) where {T}
    isempty(restrictions.zeros) && return one(T)
    n = nvars(model)
    p = model.p
    m = size(model.B, 1)
    max_h = maximum(_restriction_horizon(zr) for zr in restrictions.zeros)
    A0, Aplus = _rf_to_struct(model.B, L, Q)
    structpara = _pack_structural(A0, Aplus)
    log_ve_fh = T(n * (n + 1)) / 2 * log(T(2)) - T(2n + m + 1) * _log_abs_det(A0)
    ff_h = _build_ff_h_fd(setup, restrictions, n, m, p, max_h)
    zero_fn = _build_zero_restrictions_fn(restrictions, n, m, p, max_h, T)
    log_ve_gfhZ = _log_volume_element_fd(ff_h, structpara, zero_fn)
    log_w = log_ve_fh - log_ve_gfhZ
    isfinite(log_w) || return T(NaN)
    exp(log_w)
end

# --- Main Arias Identification ---

"""
    identify_arias(model::VARModel, restrictions::SVARRestrictions, horizon::Int;
                   n_draws::Int=1000, n_rotations::Int=1000,
                   compute_weights::Bool=true, normalize_weights::Bool=true,
                   setup=nothing, rng::AbstractRNG=Random.default_rng(),
                   seed::Union{Integer,Nothing}=nothing, check_id::Bool=true,
                   n_narrative_sims::Int=1000, shock_names=nothing) -> AriasSVARResult

Identify SVAR using Arias et al. (2018) with zero and sign restrictions.

Uses importance sampling with draw-dependent weights (Proposition 4) for zero+sign restriction
combinations. For pure sign restrictions, draws uniformly from O(n) with unit weights.

Calls [`check_identification`](@ref) first. An `:under` or non-drawable `:over`
RWZ rank/order diagnosis throws [`IdentificationError`](@ref). Sign-only
patterns are `:set` and sampled as usual.

The result reports Kish's **effective sample size** of those weights (`ess`,
`ess_fraction`). Uneven weights mean the weighted IRF summaries rest on fewer
effective draws than `n_draws`; below 10% of the nominal count the sampler is
reported as degenerate and a warning is emitted.

# Keyword Arguments
- `n_draws::Int=1000`: target number of accepted draws.
- `n_rotations::Int=1000`: maximum attempts per target draw.
- `compute_weights::Bool=true`: compute importance weights (set `false` for faster exploratory analysis).
- `normalize_weights::Bool=true`: scale the stored weights to sum to 1. Pass `false`
  to keep them on the raw volume-element scale, which is required when pooling
  across draws of `(B, Σ)` — see [`identify_arias_bayesian`](@ref). `ess` is
  scale-invariant and unaffected either way.
- `setup::Union{Nothing,_AriasSVARSetup}=nothing`: optional pre-built zero-restriction setup sharing fixed `W` matrices across posterior draws.
- `rng::AbstractRNG=Random.default_rng()`: random number generator (thread through for reproducible `ess`).
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
- `check_id::Bool=true`: run the RWZ identification rank/order check before sampling.
- `n_narrative_sims::Int=1000`: Monte Carlo draws of ``ε* ~ N(0,I)`` used to
  estimate ADRR ``ω̂`` when narrative restrictions are present. The importance
  weight is multiplied by ``1/ω̂``. Unused (and stored as 0) when they are absent.
- `shock_names::Union{Nothing,Vector{String}}=nothing`: optional length-`n` vector of structural shock labels.

Draws are assigned to pre-seeded slots (`seeds = rand(rng, UInt64, n_draws)`,
per-slot `Xoshiro`) and filled with `Threads.@threads`, so the accepted
rotations are invariant to `JULIA_NUM_THREADS`. The result stores wall-clock
`elapsed` for the accept loop and `weights_elapsed` as the summed time spent
in the volume-element weight.
"""
function identify_arias(model::VARModel{T}, restrictions::SVARRestrictions, horizon::Int;
                        n_draws::Int=1000, n_rotations::Int=1000,
                        compute_weights::Bool=true,
                        normalize_weights::Bool=true,
                        setup::Union{Nothing,_AriasSVARSetup}=nothing,
                        rng::AbstractRNG=Random.default_rng(),
                        seed::Union{Integer,Nothing}=nothing,
                        check_id::Bool=true,
                        n_narrative_sims::Int=1000,
                        shock_names::Union{Nothing,Vector{String}}=nothing,
                        ) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n = nvars(model)
    restrictions.n_vars == n || throw(DimensionMismatch(
        "identify_arias: restriction variable count ($(restrictions.n_vars)) does not match model variable count ($n)."))
    check_id && _assert_rwz_identified(restrictions, model; rng=rng)

    has_narrative = _has_narrative(restrictions)
    n_nar_sims = 0
    if has_narrative
        n_narrative_sims >= 1 || throw(ArgumentError("n_narrative_sims must be ≥ 1"))
        restrictions = _resolve_narrative_restrictions(restrictions, model.dates, model.p, size(model.U, 1))
        _validate_narrative_sample(restrictions, size(model.U, 1))
        n_nar_sims = n_narrative_sims
    end

    max_h = max(horizon,
        isempty(restrictions.zeros) ? 0 : maximum(_restriction_horizon(zr) for zr in restrictions.zeros) + 1,
        isempty(restrictions.signs) ? 0 : maximum(_restriction_horizon(sr) for sr in restrictions.signs) + 1)

    Phi, L = _compute_ma_coefficients(model, max_h), safe_cholesky(model.Sigma)
    has_zeros = !isempty(restrictions.zeros)
    has_fevd = any(s -> s isa FEVDShareRestriction, restrictions.signs)
    needs_struct = any(s -> s isa Union{A0SignRestriction, AplusSignRestriction}, restrictions.signs)
    C1 = any(z -> z isa LongRunZeroRestriction, restrictions.zeros) ?
         first(_long_run_multiplier(model.B, model.Sigma, n, model.p)) : nothing

    # Create setup once for zero restrictions (W matrices fixed for all draws),
    # or reuse a caller-supplied setup (Bayesian pooling).
    if has_zeros && setup === nothing
        setup = _AriasSVARSetup(restrictions, n, T; rng=rng, Phi=Phi, L=L, B=model.B, C1=C1)
    end

    max_h_zeros = isempty(restrictions.zeros) ? 0 :
                  maximum(_restriction_horizon(zr) for zr in restrictions.zeros)
    mrow = size(model.B, 1)
    ff_h = has_zeros && compute_weights ?
           _build_ff_h(setup, restrictions, n, mrow, model.p, max_h_zeros) : nothing
    zero_fn = has_zeros && compute_weights ?
              _build_zero_restrictions_fn(restrictions, n, mrow, model.p, max_h_zeros, T) : nothing

    seeds = rand(rng, UInt64, n_draws)
    Q_store = Vector{Matrix{T}}(undef, n_draws)
    irf_store = Vector{Array{T,3}}(undef, n_draws)
    w_store = fill(T(NaN), n_draws)
    accepted = fill(false, n_draws)
    n_att_slot = zeros(Int, n_draws)
    n_degen_slot = zeros(Int, n_draws)
    last_err_slot = Vector{Any}(nothing, n_draws)
    fatal_slot = Vector{Any}(nothing, n_draws)
    wtime_slot = zeros(Float64, n_draws)

    t0 = time_ns()
    _parallel_for(n_draws; greedy=true) do d
        local_rng = Random.Xoshiro(seeds[d])
        try
            for _rot in 1:n_rotations
                n_att_slot[d] += 1
                try
                    Q = if has_zeros
                        _draw_Q_with_zero_restrictions(restrictions, Phi, L; rng=local_rng,
                                                       B=model.B, C1=C1)
                    else
                        generate_Q(n, T; rng=local_rng)
                    end
                    irf_full = _compute_irf_for_Q(model, Q, Phi, L, max_h)
                    A0 = Aplus = nothing
                    fevd_props = nothing
                    if needs_struct
                        A0, Aplus = _rf_to_struct(model.B, L, Q)
                    end
                    if has_fevd
                        fevd_props = _compute_fevd(irf_full, n, size(irf_full, 1))[2]
                    end
                    (has_zeros && !_check_zero_restrictions(irf_full, restrictions)) && continue
                    !_check_rejections(restrictions, irf_full, A0, Aplus, fevd_props) && continue
                    if has_narrative
                        shocks = structural_shocks(model, Q)
                        !_narrative_restrictions_hold(restrictions, irf_full, shocks) && continue
                    end
                    irf = irf_full[1:horizon, :, :]

                    w = one(T)
                    if has_zeros && compute_weights
                        tw = time_ns()
                        w = _compute_importance_weight(Q, model, setup, restrictions, Phi, L,
                                                       ff_h, zero_fn)
                        wtime_slot[d] += (time_ns() - tw) / 1e9
                    end
                    if has_narrative
                        ω = _omega_hat(restrictions, irf_full, n, T; n_sims=n_nar_sims, rng=local_rng)
                        if !(ω > 0) || !isfinite(ω)
                            n_degen_slot[d] += 1
                            continue
                        end
                        w *= 1 / ω
                    end
                    if !isfinite(w)
                        n_degen_slot[d] += 1
                        continue
                    end

                    Q_store[d] = Q
                    irf_store[d] = irf
                    w_store[d] = w
                    accepted[d] = true
                    break
                catch err
                    _is_rejectable_draw_error(err) || rethrow(err)
                    last_err_slot[d] = err
                    continue
                end
            end
        catch err
            fatal_slot[d] = err
        end
    end
    elapsed = T((time_ns() - t0) / 1e9)
    weights_elapsed = T(sum(wtime_slot))

    for d in 1:n_draws
        fatal_slot[d] === nothing && continue
        throw(fatal_slot[d])
    end

    kept = findall(accepted)
    n_attempts = sum(n_att_slot)
    n_degenerate = sum(n_degen_slot)
    last_err = nothing
    for d in n_draws:-1:1
        if last_err_slot[d] !== nothing
            last_err = last_err_slot[d]
            break
        end
    end

    isempty(kept) && throw(IdentificationError("No valid identification after $n_attempts attempts" *
        (last_err === nothing ? "" :
         "; last rejectable failure: $(typeof(last_err)): $(sprint(showerror, last_err))")))

    n_acc = length(kept)
    Q_draws = Q_store[kept]
    weights = w_store[kept]
    irf_array = zeros(T, n_acc, horizon, n, n)
    for (i, idx) in enumerate(kept)
        irf_array[i, :, :, :] = irf_store[idx]
    end

    n_degenerate > 0 && @warn "identify_arias: $n_degenerate draw(s) skipped because the importance log-weight was non-finite"

    # ESS is scale-invariant, so it is identical before and after normalization.
    ess = T(_effective_sample_size(weights))
    ess_frac = ess / T(n_acc)
    _warn_low_ess(ess, ess_frac, n_acc, "identify_arias")

    w_out = normalize_weights ? weights ./ sum(weights) : weights
    vnames = copy(model.varnames)
    snames = if shock_names !== nothing
        length(shock_names) == n || throw(ArgumentError(
            "shock_names length ($(length(shock_names))) must match n ($n)",
        ))
        Vector{String}(shock_names)
    else
        _default_shock_names(n)
    end
    return AriasSVARResult{T}(
        Q_draws, irf_array, w_out, T(n_acc / n_attempts), restrictions,
        ess, ess_frac, vnames, snames, n_degenerate, n_nar_sims,
        elapsed, weights_elapsed,
    )
end

# --- Bayesian Integration ---

"""
    identify_arias_bayesian(post::BVARPosterior, restrictions::SVARRestrictions, horizon::Int;
                            data=nothing, n_rotations::Int=100,
                            quantiles::Vector{Float64}=[0.16, 0.5, 0.84],
                            compute_weights::Bool=true,
                            rng::AbstractRNG=Random.default_rng(),
                            seed::Union{Integer,Nothing}=nothing,
                            n_narrative_sims::Int=1000) -> BayesianSetIdentifiedSVAR

Apply Arias, Rubio-Ramírez & Waggoner (2018) identification across reduced-form draws
in a `BVARPosterior`.

Creates the `_AriasSVARSetup` once (`W` matrices fixed across all posterior draws) for consistency.
The RWZ restriction-pattern check also runs once on the first posterior draw.

Importance weights are pooled across posterior draws on the **raw volume-element
scale** and normalized once at the end. Each per-draw call accepts a single
rotation, so normalizing there would force every weight to 1 and reduce the
weighted summaries to unweighted ones.

# Keyword Arguments
- `data::Union{Nothing,AbstractMatrix}=nothing`: optional observed data matrix overriding `post.data` when evaluating narrative restrictions.
- `n_rotations::Int=100`: maximum candidate rotation attempts per posterior draw.
- `quantiles::Vector{Float64}=[0.16, 0.5, 0.84]`: quantile levels stored in `irf_quantiles`.
- `compute_weights::Bool=true`: compute Proposition 4 volume-element importance weights.
- `rng::AbstractRNG=Random.default_rng()`: random number generator.
- `seed::Union{Integer,Nothing}=nothing`: optional integer seed overriding `rng`.
- `n_narrative_sims::Int=1000`: Monte Carlo draw count for ADRR narrative importance weights when narrative restrictions are present.

# Returns
- [`BayesianSetIdentifiedSVAR`](@ref): draws, pooled weights, ESS, `n_unidentified`,
  `n_degenerate_weights`, `n_narrative_sims`, `irf_quantiles`, `irf_mean`, and `acceptance_rates`.
"""
function identify_arias_bayesian(post::BVARPosterior, restrictions::SVARRestrictions, horizon::Int;
    data::Union{Nothing,AbstractMatrix}=nothing, n_rotations::Int=100,
    quantiles::Vector{Float64}=[0.16, 0.5, 0.84], compute_weights::Bool=true,
    rng::AbstractRNG=Random.default_rng(),
    seed::Union{Integer,Nothing}=nothing,
    n_narrative_sims::Int=1000)
    rng = _resolve_repro_rng(rng, seed)

    use_data = isnothing(data) ? (isempty(post.data) ? nothing : post.data) : data
    p, n = post.p, post.n
    T = eltype(post.Sigma_draws)
    b_vecs, sigmas = extract_chain_parameters(post)
    n_samples = size(b_vecs, 1)
    all_irfs, all_weights = Vector{Array{T,3}}(), T[]
    all_Qs = Matrix{T}[]
    all_draw_indices = Int[]
    acc_rates = zeros(T, n_samples)
    n_unidentified = 0
    n_degenerate = 0

    has_zeros = !isempty(restrictions.zeros)
    has_signs = !isempty(restrictions.signs)
    has_narrative = _has_narrative(restrictions)
    has_fevd = any(s -> s isa FEVDShareRestriction, restrictions.signs)
    needs_struct = any(s -> s isa Union{A0SignRestriction, AplusSignRestriction}, restrictions.signs)
    has_lr_zero = any(z -> z isa LongRunZeroRestriction, restrictions.zeros)
    n_rotations >= 1 || throw(ArgumentError("n_rotations must be ≥ 1"))
    if has_narrative
        n_narrative_sims >= 1 || throw(ArgumentError("n_narrative_sims must be ≥ 1"))
    end
    max_h = max(horizon,
        isempty(restrictions.zeros) ? 0 : maximum(_restriction_horizon(zr) for zr in restrictions.zeros) + 1,
        isempty(restrictions.signs) ? 0 : maximum(_restriction_horizon(sr) for sr in restrictions.signs) + 1)
    max_h_zeros = isempty(restrictions.zeros) ? 0 :
                  maximum(_restriction_horizon(zr) for zr in restrictions.zeros)

    # Restriction-pattern diagnosis is a property of the zeros, not of each
    # posterior reduced form. Probe once on the first draw; inner calls skip RNG use.
    m1_opt = nothing
    if n_samples >= 1
        m1 = parameters_to_model(b_vecs[1, :], sigmas[1, :], p, n, use_data)
        m1_opt = m1
        _assert_rwz_identified(restrictions, m1; rng=rng)
        if has_narrative
            restrictions = _resolve_narrative_restrictions(restrictions, post.dates, p, size(m1.U, 1))
            _validate_narrative_sample(restrictions, size(m1.U, 1))
        end
    end

    setup = if has_zeros
        if m1_opt !== nothing
            Phi1 = _compute_ma_coefficients(m1_opt, max_h)
            L1 = safe_cholesky(m1_opt.Sigma)
            C1_1 = has_lr_zero ? first(_long_run_multiplier(m1_opt.B, m1_opt.Sigma, n, p)) : nothing
            _AriasSVARSetup(restrictions, n, T; rng=rng, Phi=Phi1, L=L1, B=m1_opt.B, C1=C1_1)
        else
            _AriasSVARSetup(restrictions, n, T; rng=rng)
        end
    else
        nothing
    end

    mrow = size(b_vecs, 2) ÷ n
    ff_h = has_zeros && compute_weights ?
           _build_ff_h(setup, restrictions, n, mrow, p, max_h_zeros) : nothing
    zero_fn = has_zeros && compute_weights ?
              _build_zero_restrictions_fn(restrictions, n, mrow, p, max_h_zeros, T) : nothing

    sample_seeds = rand(rng, UInt64, n_samples)
    slot_Qs = Vector{Vector{Matrix{T}}}(undef, n_samples)
    slot_irfs = Vector{Vector{Array{T,3}}}(undef, n_samples)
    slot_ws = Vector{Vector{T}}(undef, n_samples)
    slot_degen = zeros(Int, n_samples)
    slot_unid = fill(false, n_samples)
    slot_fatal = Vector{Any}(nothing, n_samples)
    # When no expensive per-rotation importance weights are needed (pure signs),
    # retain up to 16 accepted rotations per posterior draw with equal split weight
    # (n_acc / (n_rotations * k_keep)), reducing MC variance while bounding memory.
    # Otherwise keep 1 uniformly chosen accepted rotation weighted by (n_acc / n_rotations) * w_imp,
    # which is Rao-Blackwellized and unbiased for E[w_imp * 1{S} * g | B, Σ] at EVERY n_rotations ≥ 1.
    max_keep_per_draw = (!has_zeros && !has_narrative) ? 16 : 1

    _parallel_for(n_samples; greedy=true) do s
        local_rng = Random.Xoshiro(sample_seeds[s])
        slot_Qs[s] = Matrix{T}[]
        slot_irfs[s] = Array{T,3}[]
        slot_ws[s] = T[]
        m = parameters_to_model(b_vecs[s, :], sigmas[s, :], p, n, use_data)
        try
            Phi = _compute_ma_coefficients(m, max_h)
            L = safe_cholesky(m.Sigma)
            C1 = has_lr_zero ? first(_long_run_multiplier(m.B, m.Sigma, n, m.p)) : nothing

            if !has_signs
                # Pure zero restrictions: acceptance probability α_s = 1 identically.
                accepted_one = false
                for _rot in 1:n_rotations
                    try
                        Q = _draw_Q_with_zero_restrictions(restrictions, Phi, L; rng=local_rng,
                                                           B=m.B, C1=C1)
                        irf_full = _compute_irf_for_Q(m, Q, Phi, L, max_h)
                        !_check_zero_restrictions(irf_full, restrictions) && continue
                        w = compute_weights ? _compute_importance_weight(Q, m, setup, restrictions,
                                                                         Phi, L, ff_h, zero_fn) : one(T)
                        if !isfinite(w)
                            slot_degen[s] += 1
                            continue
                        end
                        push!(slot_Qs[s], Q)
                        push!(slot_irfs[s], irf_full[1:horizon, :, :])
                        push!(slot_ws[s], w)
                        acc_rates[s] = one(T)
                        accepted_one = true
                        break
                    catch err
                        _is_rejectable_draw_error(err) || rethrow(err)
                    end
                end
                if !accepted_one
                    slot_unid[s] = true
                    acc_rates[s] = zero(T)
                end
                return nothing
            end

            # Evaluate all `n_rotations` independent candidates so the posterior weight
            # on (B^(s), Σ^(s)) is proportional to the exact Bayes factor α_s = P(S | B^(s), Σ^(s)),
            # NEVER 1 - (1 - α_s)^{n_rotations}.
            cand_Qs = Matrix{T}[]
            cand_irfs = Array{T,3}[]
            n_acc_s = 0
            for _rot in 1:n_rotations
                try
                    Q = if has_zeros
                        _draw_Q_with_zero_restrictions(restrictions, Phi, L; rng=local_rng,
                                                       B=m.B, C1=C1)
                    else
                        generate_Q(n, T; rng=local_rng)
                    end
                    irf_full = _compute_irf_for_Q(m, Q, Phi, L, max_h)
                    A0 = Aplus = nothing
                    fevd_props = nothing
                    if needs_struct
                        A0, Aplus = _rf_to_struct(m.B, L, Q)
                    end
                    if has_fevd
                        fevd_props = _compute_fevd(irf_full, n, size(irf_full, 1))[2]
                    end
                    (has_zeros && !_check_zero_restrictions(irf_full, restrictions)) && continue
                    !_check_rejections(restrictions, irf_full, A0, Aplus, fevd_props) && continue
                    if has_narrative
                        shocks = structural_shocks(m, Q)
                        !_narrative_restrictions_hold(restrictions, irf_full, shocks) && continue
                    end
                    n_acc_s += 1
                    # Reservoir-sample up to max_keep_per_draw accepted candidates uniformly
                    if length(cand_Qs) < max_keep_per_draw
                        push!(cand_Qs, Q)
                        push!(cand_irfs, irf_full)
                    else
                        j_rep = rand(local_rng, 1:n_acc_s)
                        if j_rep <= max_keep_per_draw
                            cand_Qs[j_rep] = Q
                            cand_irfs[j_rep] = irf_full
                        end
                    end
                catch err
                    _is_rejectable_draw_error(err) || rethrow(err)
                end
            end

            alpha_hat = T(n_acc_s) / T(n_rotations)
            acc_rates[s] = alpha_hat
            if n_acc_s == 0
                slot_unid[s] = true
                return nothing
            end

            k_kept = length(cand_Qs)
            kept_Qs = Matrix{T}[]
            kept_irfs = Array{T,3}[]
            kept_ws = T[]
            for idx in 1:k_kept
                Q = cand_Qs[idx]
                irf_full = cand_irfs[idx]
                w = one(T)
                if has_zeros && compute_weights
                    w = _compute_importance_weight(Q, m, setup, restrictions, Phi, L, ff_h, zero_fn)
                end
                if has_narrative
                    ω = _omega_hat(restrictions, irf_full, n, T; n_sims=n_narrative_sims, rng=local_rng)
                    if !(ω > zero(T)) || !isfinite(ω)
                        slot_degen[s] += 1
                        continue
                    end
                    w *= one(T) / ω
                end
                if !isfinite(w)
                    slot_degen[s] += 1
                    continue
                end
                push!(kept_Qs, Q)
                push!(kept_irfs, irf_full[1:horizon, :, :])
                push!(kept_ws, w)
            end
            if isempty(kept_ws)
                slot_unid[s] = true
                acc_rates[s] = zero(T)
            else
                scale_s = alpha_hat / T(length(kept_ws))
                for idx in eachindex(kept_ws)
                    push!(slot_Qs[s], kept_Qs[idx])
                    push!(slot_irfs[s], kept_irfs[idx])
                    push!(slot_ws[s], scale_s * kept_ws[idx])
                end
            end
        catch err
            if err isa IdentificationError
                slot_unid[s] = true
                acc_rates[s] = zero(T)
                return nothing
            end
            if !_is_rejectable_draw_error(err)
                slot_fatal[s] = err
                return nothing
            end
            acc_rates[s] = zero(T)
        end
        return nothing
    end

    for s in 1:n_samples
        slot_fatal[s] !== nothing && throw(slot_fatal[s])
    end
    for s in 1:n_samples
        slot_unid[s] && (n_unidentified += 1)
        n_degenerate += slot_degen[s]
        for idx in eachindex(slot_ws[s])
            push!(all_irfs, slot_irfs[s][idx])
            push!(all_weights, slot_ws[s][idx])
            push!(all_Qs, slot_Qs[s][idx])
            push!(all_draw_indices, s)
        end
    end

    isempty(all_irfs) && throw(IdentificationError(
        "No valid identifications across posterior " *
        "(unidentified=$n_unidentified, n_samples=$n_samples)"))
    frac_u = n_unidentified / n_samples
    frac_u > 0.5 && @warn "$n_unidentified/$n_samples posterior draws unidentified"
    n_degenerate > 0 && @warn "identify_arias_bayesian: $n_degenerate draw(s) skipped because the importance log-weight was non-finite"

    n_acc = length(all_irfs)
    irf_array = zeros(T, n_acc, horizon, n, n)
    for (i, irf) in enumerate(all_irfs)
        irf_array[i, :, :, :] = irf
    end
    ess = T(_effective_sample_size(all_weights))
    ess_frac = ess / T(n_acc)
    _warn_low_ess(ess, ess_frac, n_acc, "identify_arias_bayesian")
    w_norm = all_weights ./ sum(all_weights)

    irf_q = zeros(T, horizon, n, n, length(quantiles))
    irf_m = zeros(T, horizon, n, n)
    for h in 1:horizon, i in 1:n, j in 1:n
        vals = irf_array[:, h, i, j]
        irf_m[h, i, j] = sum(w_norm .* vals)
        for (qi, q) in enumerate(quantiles)
            irf_q[h, i, j, qi] = _weighted_quantile(vals, w_norm, q)
        end
    end

    vnames = copy(post.varnames)
    n_nar = _has_narrative(restrictions) ? n_narrative_sims : 0
    post_ref = post isa BVARPosterior{T} ? post : nothing
    BayesianSetIdentifiedSVAR{T}(all_Qs, irf_array, Vector{T}(w_norm), ess, restrictions,
                                 vnames, n_unidentified, n_degenerate,
                                 irf_q, irf_m, acc_rates, ess_frac, n_nar,
                                 all_draw_indices, post_ref)
end

const _ARIAS_FREQ_ALLOWED_KW = (
    :compute_weights, :normalize_weights, :setup, :check_id, :n_narrative_sims, :shock_names,
)

"""Parse Arias kwargs from `irf`/`fevd` on `BVARPosterior` (rejects unrecognized keys)."""
function _arias_posterior_kwargs(max_draws::Int; rng::AbstractRNG=Random.default_rng(),
                                 seed::Union{Integer,Nothing}=nothing,
                                 n_rotations::Union{Nothing,Integer}=nothing,
                                 compute_weights::Bool=true,
                                 n_narrative_sims::Int=1000, kwargs...)
    _check_unknown_kwargs("method=:arias (Bayesian)", kwargs, ())
    rng = _resolve_repro_rng(rng, seed)
    (rng, Int(something(n_rotations, max_draws)), compute_weights, Int(n_narrative_sims))
end

"""Peel `n_draws`/`n_rotations` before splatting into `identify_arias` (frequentist `irf`/`fevd`/`hd`/`compute_Q`).

`default_n_draws` is used when the caller does not pass `n_draws` (`compute_Q` uses a weighted pool).
Rejects unrecognized keyword arguments with `ArgumentError`.
"""
function _arias_freq_kwargs(max_draws::Int; rng::AbstractRNG=Random.default_rng(),
                            n_rotations::Union{Nothing,Integer}=nothing,
                            n_draws::Union{Nothing,Integer}=nothing,
                            default_n_draws::Integer=max_draws,
                            kwargs...)
    _check_unknown_kwargs("method=:arias", kwargs, _ARIAS_FREQ_ALLOWED_KW)
    (; n_draws=Int(something(n_draws, default_n_draws)),
       n_rotations=Int(something(n_rotations, max_draws)),
       rng, kwargs...)
end

"""Weighted Arias identified-set from a BVAR posterior (`irf`/`fevd` `method=:arias`)."""
function _arias_from_bvar_posterior(post::BVARPosterior, restrictions, horizon;
                                    data=nothing, n_rotations::Int=100,
                                    quantiles::AbstractVector=[0.16, 0.5, 0.84],
                                    rng::AbstractRNG=Random.default_rng(),
                                    compute_weights::Bool=true,
                                    n_narrative_sims::Int=1000)
    isnothing(restrictions) && throw(ArgumentError("arias requires restrictions"))
    restrictions isa SVARRestrictions || throw(ArgumentError(
        ":arias requires restrictions::SVARRestrictions"))
    identify_arias_bayesian(post, restrictions, horizon;
        data=data, n_rotations=n_rotations, quantiles=collect(Float64.(quantiles)),
        compute_weights=compute_weights, rng=rng, n_narrative_sims=n_narrative_sims)
end

# `_weighted_quantile` lives in `src/core/utils.jl` (shared with SignIdentifiedSet summaries).

# --- Convenience Functions ---

"""
    zero_restriction(variable::Int, shock::Int; horizon::Union{Int,Symbol}=0) -> Union{ZeroRestriction,LongRunZeroRestriction}

Construct a zero restriction specifying that `variable` does not respond to `shock`
at the given `horizon`.

# Arguments
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.

# Keyword Arguments
- `horizon::Union{Int,Symbol}=0`: non-negative integer horizon (`0` for impact) returning a [`ZeroRestriction`](@ref), or `:long_run` returning a Blanchard–Quah [`LongRunZeroRestriction`](@ref) (``e_v' C(1) L q_s = 0``).

# Returns
- `ZeroRestriction` or `LongRunZeroRestriction`.
"""
function zero_restriction(variable::Int, shock::Int; horizon::Union{Int,Symbol}=0)
    if horizon === :long_run
        return LongRunZeroRestriction(variable, shock)
    end
    horizon isa Integer || throw(ArgumentError("horizon must be ≥ 0 or :long_run"))
    h = Int(horizon)
    h >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    ZeroRestriction(variable, shock, h)
end

"""
    sign_restriction(variable::Int, shock::Int, sign::Symbol;
                     horizon::Int=0, horizons=nothing) -> Union{SignRestriction,Vector{SignRestriction}}

Construct one or more finite-horizon impulse-response sign restrictions requiring the
response of `variable` to `shock` to have the given `sign`.

# Arguments
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.
- `sign::Symbol`: `:positive` or `:negative`.

# Keyword Arguments
- `horizon::Int=0`: single non-negative horizon when `horizons === nothing`.
- `horizons::Union{Nothing,AbstractUnitRange{<:Integer}}=nothing`: optional inclusive range of horizons expanding to `length(horizons)` [`SignRestriction`](@ref) objects.

# Returns
- `SignRestriction` (when `horizons === nothing`) or `Vector{SignRestriction}`.
"""
function sign_restriction(variable::Int, shock::Int, sign::Symbol;
                          horizon::Int=0,
                          horizons::Union{Nothing,AbstractUnitRange{<:Integer}}=nothing)
    s = _parse_sign(sign)
    if horizons !== nothing
        _check_horizon_range(horizons)
        return [SignRestriction(variable, shock, Int(h), s) for h in horizons]
    end
    horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    SignRestriction(variable, shock, horizon, s)
end

"""
    a0_zero_restriction(equation, shock)

Zero restriction on `A0[equation, shock]` in the Rubio-Ramírez–Waggoner–Zha
row convention ``y_t' A_0 = \\ldots``, where the identified matrix is
``A_0 = L^{-T} Q``.

`equation` is the row (the variable entering that structural equation) and
`shock` is the column. This is **not** an entry of the column-convention
impact matrix ``A_0^{-1} = L Q``: `a0_zero_restriction(i, j)` zeros
`(L^{-T} Q)[i, j]`, not `(L Q)[i, j]`.
"""
a0_zero_restriction(equation::Int, shock::Int) = A0ZeroRestriction(equation, shock)

"""
    a0_sign_restriction(equation, shock, sign)

Sign restriction on `A0[equation, shock]` in the same RWZ ``y'A_0`` convention
as [`a0_zero_restriction`](@ref) (`A_0 = L^{-T} Q`, not ``A_0^{-1} = L Q``).
`sign` is `:positive` or `:negative`.
"""
a0_sign_restriction(equation::Int, shock::Int, sign::Symbol) =
    A0SignRestriction(equation, shock, _parse_sign(sign))

"""
    aplus_zero_restriction(equation::Int, shock::Int; lag::Int=1) -> AplusZeroRestriction

Construct a zero restriction on the `lag`-th block of the lagged structural coefficient
matrix ``A_+ = B A_0``.

# Arguments
- `equation::Int`: 1-based variable/equation row within the lag block (must be `1` when `lag == 0`).
- `shock::Int`: 1-based structural shock column.

# Keyword Arguments
- `lag::Int=1`: lag order (`0` selects the intercept row of `B`; `1..p` selects lag blocks).

# Returns
- [`AplusZeroRestriction`](@ref).
"""
function aplus_zero_restriction(equation::Int, shock::Int; lag::Int=1)
    _check_aplus_lag_equation(lag, equation)
    AplusZeroRestriction(equation, shock, lag)
end

"""
    aplus_sign_restriction(equation::Int, shock::Int, sign::Symbol; lag::Int=1) -> AplusSignRestriction

Construct a sign restriction on the `lag`-th block of the lagged structural coefficient
matrix ``A_+ = B A_0``.

# Arguments
- `equation::Int`: 1-based variable/equation row within the lag block (must be `1` when `lag == 0`).
- `shock::Int`: 1-based structural shock column.
- `sign::Symbol`: `:positive` or `:negative`.

# Keyword Arguments
- `lag::Int=1`: lag order (`0` selects the intercept row of `B`; `1..p` selects lag blocks).

# Returns
- [`AplusSignRestriction`](@ref).
"""
function aplus_sign_restriction(equation::Int, shock::Int, sign::Symbol; lag::Int=1)
    _check_aplus_lag_equation(lag, equation)
    AplusSignRestriction(equation, shock, lag, _parse_sign(sign))
end

"""
    elasticity_bound(numerator_var::Int, denominator_var::Int, shock::Int;
                     horizon::Int=0, lower::Real, upper::Real) -> ElasticityBound

Construct a Kilian–Murphy elasticity bound requiring
``\\mathrm{IRF}_{\\mathrm{numerator\\_var}} / \\mathrm{IRF}_{\\mathrm{denominator\\_var}} \\in [\\mathrm{lower}, \\mathrm{upper}]``.

# Arguments
- `numerator_var::Int`: 1-based index of the numerator variable.
- `denominator_var::Int`: 1-based index of the denominator variable.
- `shock::Int`: 1-based index of the structural shock.

# Keyword Arguments
- `horizon::Int=0`: non-negative impulse-response horizon (`0` for impact).
- `lower::Real`: finite lower bound on the elasticity ratio.
- `upper::Real`: finite upper bound on the elasticity ratio (`lower < upper`).

# Returns
- [`ElasticityBound`](@ref).
"""
function elasticity_bound(numerator_var::Int, denominator_var::Int, shock::Int;
                          horizon::Int=0, lower::Real, upper::Real)
    horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    _check_finite_bounds(lower, upper)
    ElasticityBound(numerator_var, denominator_var, shock, horizon, Float64(lower), Float64(upper))
end

"""
    magnitude_bound(variable::Int, shock::Int;
                    horizon::Int=0, lower::Real, upper::Real) -> MagnitudeBound

Construct a magnitude bound requiring the impulse response of `variable` to `shock`
at `horizon` to lie inside ``[\\mathrm{lower}, \\mathrm{upper}]``.

# Arguments
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.

# Keyword Arguments
- `horizon::Int=0`: non-negative impulse-response horizon (`0` for impact).
- `lower::Real`: finite lower bound on the impulse response.
- `upper::Real`: finite upper bound on the impulse response (`lower < upper`).

# Returns
- [`MagnitudeBound`](@ref).
"""
function magnitude_bound(variable::Int, shock::Int; horizon::Int=0, lower::Real, upper::Real)
    horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    _check_finite_bounds(lower, upper)
    MagnitudeBound(variable, shock, horizon, Float64(lower), Float64(upper))
end

"""
    fevd_share_restriction(variable::Int, shock::Int;
                           horizon::Int=0, lower::Real, upper::Real) -> FEVDShareRestriction

Construct a forecast error variance decomposition share restriction requiring
`shock`'s contribution to the forecast-error MSE of `variable` at `horizon` to lie in
``[\\mathrm{lower}, \\mathrm{upper}] \\subseteq [0, 1]``.

# Arguments
- `variable::Int`: 1-based index of the target endogenous variable.
- `shock::Int`: 1-based index of the structural shock.

# Keyword Arguments
- `horizon::Int=0`: non-negative forecast horizon.
- `lower::Real`: lower bound on the variance share in `[0, 1]`.
- `upper::Real`: upper bound on the variance share in `[0, 1]` (`lower < upper`).

# Returns
- [`FEVDShareRestriction`](@ref).
"""
function fevd_share_restriction(variable::Int, shock::Int;
                                horizon::Int=0, lower::Real, upper::Real)
    horizon >= 0 || throw(ArgumentError("restriction horizon must be ≥ 0"))
    _check_finite_bounds(lower, upper)
    (0 <= lower && upper <= 1) ||
        throw(ArgumentError("FEVD share bounds must lie in [0, 1]"))
    FEVDShareRestriction(variable, shock, horizon, Float64(lower), Float64(upper))
end

"""
    cumulative_restriction(variable::Int, shock::Int, sign::Symbol;
                           horizons::AbstractUnitRange{<:Integer}) -> CumulativeRestriction

Construct a cumulative impulse-response sign restriction requiring
``\\sum_{h \\in \\mathrm{horizons}} \\Theta_h[\\mathrm{variable}, \\mathrm{shock}]`` to carry
the specified `sign`.

# Arguments
- `variable::Int`: 1-based index of the responding endogenous variable.
- `shock::Int`: 1-based index of the structural shock.
- `sign::Symbol`: `:positive` or `:negative`.

# Keyword Arguments
- `horizons::AbstractUnitRange{<:Integer}`: inclusive range of non-negative horizons to sum over.

# Returns
- [`CumulativeRestriction`](@ref).
"""
function cumulative_restriction(variable::Int, shock::Int, sign::Symbol;
                                horizons::AbstractUnitRange{<:Integer})
    _check_horizon_range(horizons)
    CumulativeRestriction(variable, shock, UnitRange{Int}(horizons), _parse_sign(sign))
end

"""
    narrative_shock_restriction(shock::Int, dates, sign::Symbol) -> NarrativeShockRestriction

Construct an Antolín-Díaz & Rubio-Ramírez (2018) narrative shock-sign restriction
requiring the structural shock `shock` to have `sign` at each observation index in `dates`.

# Arguments
- `shock::Int`: 1-based index of the structural shock.
- `dates`: non-empty iterable of 1-based residual-sample date indices.
- `sign::Symbol`: `:positive` or `:negative`.

# Keyword Arguments
- `dates_ref`: reference calendar date vector used to resolve string or `Date` period selectors.
- `lags`: number of VAR lags trimmed from the start of `dates_ref` when resolving post-lag residual indices.
- `model`: optional estimated `VARModel` or `BVARPosterior` supplying `dates` and `p` lags for calendar restriction resolution.

# Returns
- [`NarrativeShockRestriction`](@ref).
"""
function narrative_shock_restriction(shock::Int, dates, sign::Symbol;
                                     model=nothing,
                                     dates_ref::Union{Nothing,AbstractVector}=nothing,
                                     lags::Int=0)
    sgn = _parse_sign(sign)
    items = (dates isa Union{Integer,AbstractString,Dates.Date,Dates.DateTime} && !(dates isa Bool)) ?
            Any[dates] : collect(dates)
    isempty(items) && throw(ArgumentError("narrative dates must be nonempty"))
    if all(x -> x isa Integer && !(x isa Bool), items)
        ds = Int[Int(x) for x in items]
        all(d -> d >= 1, ds) || throw(ArgumentError("narrative dates must be ≥ 1"))
        return NarrativeShockRestriction(shock, ds, sgn, nothing)
    elseif all(x -> x isa Union{AbstractString,Dates.Date,Dates.DateTime}, items)
        lbls = String[x isa Union{Dates.Date,Dates.DateTime} ? Dates.format(Dates.Date(x), "yyyy-mm-dd") : String(strip(x)) for x in items]
        if model !== nothing
            mdts = hasfield(typeof(model), :dates) ? getfield(model, :dates) : nothing
            mp = hasfield(typeof(model), :p) ? getfield(model, :p) : lags
            mTeff = hasfield(typeof(model), :U) ? size(model.U, 1) :
                    (hasfield(typeof(model), :data) ? size(model.data, 1) - mp : length(mdts) - mp)
            tmp = SVARRestrictions(max(shock, 1);
                                   zeros=AbstractSVARRestriction[],
                                   signs=AbstractSVARRestriction[NarrativeShockRestriction(shock, Int[], sgn, lbls)])
            return _resolve_narrative_restrictions(tmp, mdts, mp, mTeff).signs[1]::NarrativeShockRestriction
        elseif dates_ref !== nothing
            ref_strs = _coerce_model_dates(dates_ref)
            ref_strs === nothing && throw(ArgumentError("dates_ref must be non-empty"))
            post_lag = lags > 0 ? ref_strs[(lags + 1):end] : ref_strs
            ds = Int[_resolve_narrative_date_idx(lbl, post_lag) for lbl in lbls]
            return NarrativeShockRestriction(shock, ds, sgn, lbls)
        end
        return NarrativeShockRestriction(shock, Int[], sgn, lbls)
    else
        throw(ArgumentError(
            "narrative dates must be 1-based integer indices or calendar strings / Dates.Date values"))
    end
end

"""
    narrative_contribution_restriction(variable, shock, window; kind=:most_important)

ADRR historical-decomposition restriction over `window`.

- `kind=:most_important` (Type A, default): ``|H_j| > \\max_{k \\neq j}|H_k|``
- `kind=:overwhelming` (Type B): ``|H_j| > \\sum_{k \\neq j}|H_k|``
- `kind=:least_important`: ``|H_j| < \\min_{k \\neq j}|H_k|``
"""
function narrative_contribution_restriction(variable::Int, shock::Int,
                                            window::AbstractUnitRange{<:Integer};
                                            kind::Symbol=:most_important)
    _check_contribution_kind(kind)
    w = UnitRange{Int}(window)
    isempty(w) && throw(ArgumentError("narrative contribution window must be nonempty"))
    first(w) >= 1 || throw(ArgumentError("narrative dates must be ≥ 1"))
    NarrativeContributionRestriction(variable, shock, w, kind)
end

"""
    identify_narrative(model, restrictions::SVARRestrictions, horizon; kwargs...)

Thin wrapper around [`identify_arias`](@ref) for ADRR narrative restrictions.
Closure-based `identify_narrative(model, sign_check, narrative_check, horizon)`
remains the set-aware path used by `compute_Q(:narrative)`.
"""
identify_narrative(model::VARModel, restrictions::SVARRestrictions, horizon::Int; kwargs...) =
    identify_arias(model, restrictions, horizon; kwargs...)

"""
    irf_bounds(r::AriasSVARResult{T}; quantiles=[0.16, 0.84]) -> Tuple{Array{T,3},Array{T,3}}

Compute pointwise importance-weighted identified-set quantile bounds from an
[`AriasSVARResult`](@ref).

# Arguments
- `r::AriasSVARResult{T}`: importance-sampled Arias identification result.

# Keyword Arguments
- `quantiles=[0.16, 0.84]`: two-element `[lower, upper]` quantile levels in `(0, 1)`.

# Returns
- `(lower, upper)`: pair of `(horizon × n × n)` arrays giving the lower and upper quantile bands.
"""
function irf_bounds(r::AriasSVARResult{T}; quantiles=[0.16, 0.84]) where {T<:AbstractFloat}
    qv = Float64[quantiles[1], quantiles[2]]
    pct = irf_percentiles(r; quantiles=qv)
    (pct[:, :, :, 1], pct[:, :, :, 2])
end

"""
    irf_percentiles(result::AriasSVARResult{T};
                    quantiles::Vector{Float64}=[0.16, 0.5, 0.84]) -> Array{T,4}

Compute pointwise importance-weighted impulse-response percentiles across accepted
draws in an [`AriasSVARResult`](@ref).

# Arguments
- `result::AriasSVARResult{T}`: importance-sampled Arias identification result.

# Keyword Arguments
- `quantiles::Vector{Float64}=[0.16, 0.5, 0.84]`: quantile probability levels in `(0, 1)`.

# Returns
- `Array{T,4}`: `(horizon × n × n × length(quantiles))` array of weighted IRF percentiles.
"""
function irf_percentiles(result::AriasSVARResult{T}; quantiles::Vector{Float64}=[0.16, 0.5, 0.84]) where {T}
    _irf_percentiles_from_draws(result.irf_draws, result.weights, quantiles; uniform_unweighted=false)
end

"""
    irf_mean(result::AriasSVARResult{T}) -> Array{T,3}

Compute the pointwise importance-weighted mean impulse response function across
accepted draws in an [`AriasSVARResult`](@ref).

# Arguments
- `result::AriasSVARResult{T}`: importance-sampled Arias identification result.

# Returns
- `Array{T,3}`: `(horizon × n × n)` array of weighted mean impulse responses.
"""
function irf_mean(result::AriasSVARResult{T}) where {T}
    n_draws, horizon, n_vars, n_shocks = size(result.irf_draws)
    wsum = sum(result.weights)
    wsum > zero(T) || throw(ArgumentError("irf_mean: sum of weights must be positive"))
    mean_irf = zeros(T, horizon, n_vars, n_shocks)
    for h in 1:horizon, i in 1:n_vars, j in 1:n_shocks
        mean_irf[h, i, j] = sum(result.weights .* @view(result.irf_draws[:, h, i, j])) / wsum
    end
    mean_irf
end

function irf_mean(result::BayesianSetIdentifiedSVAR{T}) where {T}
    size(result.irf_draws, 1) == 0 && return copy(result.irf_mean)
    wsum = sum(result.weights)
    wsum > zero(T) || return copy(result.irf_mean)
    _, horizon, n_vars, n_shocks = size(result.irf_draws)
    mean_irf = zeros(T, horizon, n_vars, n_shocks)
    for h in 1:horizon, i in 1:n_vars, j in 1:n_shocks
        mean_irf[h, i, j] = sum(result.weights .* @view(result.irf_draws[:, h, i, j])) / wsum
    end
    mean_irf
end

function irf_percentiles(result::BayesianSetIdentifiedSVAR{T};
                         quantiles::Vector{Float64}=[0.16, 0.5, 0.84]) where {T}
    _irf_percentiles_from_draws(result.irf_draws, result.weights, quantiles; uniform_unweighted=false)
end

function irf_bounds(result::BayesianSetIdentifiedSVAR{T};
                    quantiles=[0.16, 0.84]) where {T<:AbstractFloat}
    qv = Float64[quantiles[1], quantiles[2]]
    pct = irf_percentiles(result; quantiles=qv)
    (pct[:, :, :, 1], pct[:, :, :, 2])
end

function irf_median(result::BayesianSetIdentifiedSVAR{T}) where {T}
    irf_percentiles(result; quantiles=[0.5])[:, :, :, 1]
end
