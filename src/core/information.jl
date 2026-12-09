# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pure-data information-structure primitives shared across Pillar 6 (discrete-choice
rational inattention) and Pillar 8 (structural DSGE / HA / LQG rational inattention).

Provides open abstract types [`AbstractInformationStructure`](@ref) and
[`AbstractInformationCost`](@ref), together with concrete structures
[`FullInformation`](@ref), [`Shannon`](@ref), [`StickyInformation`](@ref),
[`CognitiveDiscounting`](@ref), and [`NoisyChannel`](@ref).

# References
- Sims, C. A. (2003). Implications of rational inattention. *Journal of Monetary Economics*, 50(3), 665–690.
- Mankiw, N. G., & Reis, R. (2002). Sticky information versus sticky prices. *Quarterly Journal of Economics*, 117(4), 1295–1328.
- Gabaix, X. (2020). A behavioral New Keynesian model. *American Economic Review*, 110(8), 2271–2327.
- Maćkowiak, B., & Wiederholt, M. (2009). Optimal sticky prices under rational inattention. *American Economic Review*, 99(3), 769–803.
- Miao, J., Wu, J., & Young, E. R. (2022). Multivariate rational inattention. *Econometrica*, 90(2), 907–945.
"""

# =============================================================================
# Open Abstract Supertypes
# =============================================================================

"""
    AbstractInformationStructure

Abstract supertype for all agent information structures (full information,
rational inattention, sticky information, cognitive discounting, noisy channels,
or user-defined external extensions).
"""
abstract type AbstractInformationStructure end

"""
    AbstractInformationCost

Abstract supertype for information-cost functionals used by rational inattention
channels.

Subtypes define the divergence or mutual-information penalty evaluated when solving
optimal attention allocation problems (default: [`ShannonEntropy`](@ref)).

# See Also
[`ShannonEntropy`](@ref), [`Shannon`](@ref), [`AbstractInformationStructure`](@ref)
"""
abstract type AbstractInformationCost end

"""
    ShannonEntropy <: AbstractInformationCost

Shannon mutual-information cost functional ``I(X; S)`` for rational inattention models.

Used as the default `cost_fn` in [`Shannon`](@ref) information structures to measure
expected entropy reduction between prior and posterior beliefs.

# See Also
[`AbstractInformationCost`](@ref), [`Shannon`](@ref)
"""
struct ShannonEntropy <: AbstractInformationCost end

# =============================================================================
# Concrete Information Structures
# =============================================================================

"""
    FullInformation <: AbstractInformationStructure

Full-information rational expectations (FIRE) benchmark in which agents observe all
state variables and realized shocks without processing friction.

Acts as the identity operator under [`apply_information`](@ref) and the default
information structure for structural model blocks.

# See Also
[`AbstractInformationStructure`](@ref), [`Shannon`](@ref), [`StickyInformation`](@ref), [`apply_information`](@ref)
"""
struct FullInformation <: AbstractInformationStructure end

"""
    Shannon{T<:AbstractFloat, C<:AbstractInformationCost} <: AbstractInformationStructure

Rational inattention channel parameterized by either an information capacity
bound `capacity` (``\\kappa \\ge 0``, including `0.0` and `Inf`) or a marginal
shadow information cost `cost` (``\\omega \\ge 0``), expressed in `units`
(`:bits` or `:nats`, with ``1\\text{ bit} = \\ln(2)\\text{ nats}`` and
``\\omega_{\\text{bit}} = \\omega_{\\text{nat}} \\ln 2``).

# Fields
- `capacity::Union{Nothing,T}`: mutual-information capacity ``\\kappa \\ge 0`` (mutually exclusive with `cost`).
- `cost::Union{Nothing,T}`: marginal information cost ``\\omega \\ge 0`` in `units` (mutually exclusive with `capacity`).
- `units::Symbol`: `:bits` (default) or `:nats`.
- `noise::Symbol`: `:common` (default) or `:idiosyncratic`.
- `cost_fn::C`: information cost functional (default `ShannonEntropy()`).
- `rho_news::T`: persistence parameter in ``(-1, 1)`` for sequence-space news decay (default `0.8`).
"""
struct Shannon{T<:AbstractFloat, C<:AbstractInformationCost} <: AbstractInformationStructure
    capacity::Union{Nothing,T}
    cost::Union{Nothing,T}
    units::Symbol
    noise::Symbol
    cost_fn::C
    rho_news::T

    function Shannon{T,C}(
        capacity::Union{Nothing,T},
        cost::Union{Nothing,T},
        units::Symbol,
        noise::Symbol,
        cost_fn::C,
        rho_news::T,
    ) where {T<:AbstractFloat, C<:AbstractInformationCost}
        units ∈ (:bits, :nats) || throw(ArgumentError(
            "Shannon: `units` must be `:bits` or `:nats`, got `:$units`."))
        noise ∈ (:common, :idiosyncratic) || throw(ArgumentError(
            "Shannon: `noise` must be `:common` or `:idiosyncratic`, got `:$noise`."))
        if capacity !== nothing && cost !== nothing
            throw(ArgumentError(
                "Shannon: `capacity` and `cost` are mutually exclusive; supply exactly one."))
        end
        if capacity === nothing && cost === nothing
            throw(ArgumentError(
                "Shannon: must supply either `capacity` or `cost`."))
        end
        if capacity !== nothing
            (!isnan(capacity) && capacity >= zero(T)) || throw(ArgumentError(
                "Shannon: `capacity` must be non-negative (0.0 and Inf allowed), got $capacity."))
        end
        if cost !== nothing
            (!isnan(cost) && cost >= zero(T)) || throw(ArgumentError(
                "Shannon: `cost` must be non-negative (0.0 and Inf allowed), got $cost."))
        end
        (isfinite(rho_news) && abs(rho_news) < one(T)) || throw(ArgumentError(
            "Shannon: `rho_news` must be finite with |rho_news| < 1, got $rho_news."))
        new{T,C}(capacity, cost, units, noise, cost_fn, rho_news)
    end
end

Shannon(capacity::Union{Nothing,T}, cost::Union{Nothing,T}, units::Symbol,
        noise::Symbol, cost_fn::C, rho_news::T) where {T<:AbstractFloat, C<:AbstractInformationCost} =
    Shannon{T,C}(capacity, cost, units, noise, cost_fn, rho_news)

function Shannon(;
    capacity::Union{Nothing,Real}=nothing,
    cost::Union{Nothing,Real}=nothing,
    units::Symbol=:bits,
    noise::Symbol=:common,
    cost_fn::C=ShannonEntropy(),
    rho_news::Real=0.8,
) where {C<:AbstractInformationCost}
    T = Float64
    if capacity !== nothing
        T = float(promote_type(typeof(capacity), typeof(rho_news)))
    elseif cost !== nothing
        T = float(promote_type(typeof(cost), typeof(rho_news)))
    else
        T = float(typeof(rho_news))
    end
    cap_t = capacity === nothing ? nothing : T(capacity)
    cost_t = cost === nothing ? nothing : T(cost)
    return Shannon{T,C}(cap_t, cost_t, units, noise, cost_fn, T(rho_news))
end

"""
    StickyInformation{T<:AbstractFloat} <: AbstractInformationStructure

Mankiw–Reis (2002) sticky-information structure in which each period a fraction
``\\lambda \\in [0, 1]`` of agents updates to the full current information set
(``\\lambda = 1`` reduces to [`FullInformation`](@ref)).

# Fields
- `lambda::T`: per-period updating probability ``\\lambda \\in [0, 1]``.
- `noise::Symbol`: `:idiosyncratic` (default) or `:common`.
"""
struct StickyInformation{T<:AbstractFloat} <: AbstractInformationStructure
    lambda::T
    noise::Symbol

    function StickyInformation{T}(lambda::T, noise::Symbol) where {T<:AbstractFloat}
        (!isnan(lambda) && zero(T) <= lambda <= one(T)) || throw(ArgumentError(
            "StickyInformation: `lambda` must lie in [0, 1], got $lambda."))
        noise ∈ (:common, :idiosyncratic) || throw(ArgumentError(
            "StickyInformation: `noise` must be `:common` or `:idiosyncratic`, got `:$noise`."))
        new{T}(lambda, noise)
    end
end

function StickyInformation(lambda::Real; noise::Symbol=:idiosyncratic)
    T = float(typeof(lambda))
    return StickyInformation{T}(T(lambda), noise)
end

StickyInformation(; lambda::Real=0.25, noise::Symbol=:idiosyncratic) =
    StickyInformation(lambda; noise=noise)

"""
    CognitiveDiscounting{T<:AbstractFloat} <: AbstractInformationStructure

Gabaix (2020) cognitive-discounting structure with behavioral attention factor
``m \\in [0, 1]`` (``m = 1`` reduces to [`FullInformation`](@ref)).

# Fields
- `m::T`: cognitive discounting factor ``m \\in [0, 1]``.
- `noise::Symbol`: `:common` (default) or `:idiosyncratic`.
"""
struct CognitiveDiscounting{T<:AbstractFloat} <: AbstractInformationStructure
    m::T
    noise::Symbol

    function CognitiveDiscounting{T}(m::T, noise::Symbol) where {T<:AbstractFloat}
        (!isnan(m) && zero(T) <= m <= one(T)) || throw(ArgumentError(
            "CognitiveDiscounting: `m` must lie in [0, 1], got $m."))
        noise ∈ (:common, :idiosyncratic) || throw(ArgumentError(
            "CognitiveDiscounting: `noise` must be `:common` or `:idiosyncratic`, got `:$noise`."))
        new{T}(m, noise)
    end
end

function CognitiveDiscounting(m::Real; noise::Symbol=:common)
    T = float(typeof(m))
    return CognitiveDiscounting{T}(T(m), noise)
end

CognitiveDiscounting(; m::Real=0.85, noise::Symbol=:common) =
    CognitiveDiscounting(m; noise=noise)

"""
    NoisyChannel{T<:AbstractFloat} <: AbstractInformationStructure
    NoisyChannel(H, Sigma_v; noise=:idiosyncratic)
    NoisyChannel(; precision=1.0, noise=:idiosyncratic)

Exogenous linear-Gaussian noisy signal channel ``s_t = H x_t + v_t``,
``v_t \\sim \\mathcal{N}(0, \\Sigma_v)``.

# Fields
- `H::Matrix{T}`: ``k \\times n`` signal loading matrix.
- `Sigma_v::Matrix{T}`: ``k \\times k`` signal noise covariance matrix.
- `noise::Symbol`: `:idiosyncratic` (default) or `:common`.

# Keyword Arguments
- `precision::Real=1.0`: scalar signal precision ``\\tau > 0`` for the convenience
  1-dimensional constructor (`H = [1;;]`, `Sigma_v = [1/precision;;]`).
- `noise::Symbol=:idiosyncratic`: noise correlation mode (`:idiosyncratic` or `:common`).

# See Also
[`AbstractInformationStructure`](@ref), [`Shannon`](@ref), [`apply_information`](@ref)
"""
struct NoisyChannel{T<:AbstractFloat} <: AbstractInformationStructure
    H::Matrix{T}
    Sigma_v::Matrix{T}
    noise::Symbol

    function NoisyChannel{T}(H::Matrix{T}, Sigma_v::Matrix{T}, noise::Symbol) where {T<:AbstractFloat}
        k = size(H, 1)
        size(Sigma_v) == (k, k) || throw(DimensionMismatch(
            "NoisyChannel: `Sigma_v` must be $(k)×$(k) to match `size(H, 1) = $k`, got $(size(Sigma_v))."))
        k > 0 && size(H, 2) > 0 || throw(ArgumentError(
            "NoisyChannel: `H` must be non-empty, got $(size(H))."))
        all(isfinite, H) || throw(ArgumentError("NoisyChannel: `H` must be finite."))
        all(isfinite, Sigma_v) || throw(ArgumentError("NoisyChannel: `Sigma_v` must be finite."))
        noise ∈ (:common, :idiosyncratic) || throw(ArgumentError(
            "NoisyChannel: `noise` must be `:common` or `:idiosyncratic`, got `:$noise`."))
        new{T}(H, Sigma_v, noise)
    end
end

function NoisyChannel(H::AbstractMatrix{<:Real}, Sigma_v::AbstractMatrix{<:Real};
                      noise::Symbol=:idiosyncratic)
    T = float(promote_type(eltype(H), eltype(Sigma_v)))
    return NoisyChannel{T}(Matrix{T}(H), Matrix{T}(Sigma_v), noise)
end

function NoisyChannel(; precision::Real=1.0, noise::Symbol=:idiosyncratic)
    T = float(typeof(precision))
    (isfinite(precision) && precision > zero(T)) || throw(ArgumentError(
        "NoisyChannel: `precision` must be finite and strictly positive, got $precision."))
    return NoisyChannel{T}(ones(T, 1, 1), fill(inv(T(precision)), 1, 1), noise)
end

function Base.:(==)(a::NoisyChannel, b::NoisyChannel)
    return a.noise === b.noise && a.H == b.H && a.Sigma_v == b.Sigma_v
end

function Base.hash(a::NoisyChannel, h::UInt)
    return hash(a.noise, hash(a.Sigma_v, hash(a.H, hash(:NoisyChannel, h))))
end

# =============================================================================
# Unit Conversion & Noise Helpers
# =============================================================================

"""
    information_capacity_nats(s::Shannon) -> Union{Nothing, AbstractFloat}

Return the mutual-information capacity of `s` converted to nats
(``\\kappa_{\\text{nat}} = \\kappa_{\\text{bit}} \\ln 2``), or `nothing` if `s`
is parameterized by marginal cost.
"""
function information_capacity_nats(s::Shannon{T}) where {T<:AbstractFloat}
    s.capacity === nothing && return nothing
    return s.units === :bits ? s.capacity * T(log(2)) : s.capacity
end

"""
    information_cost_per_nat(s::Shannon) -> Union{Nothing, AbstractFloat}

Return the marginal information cost of `s` converted to cost per nat
(``\\omega_{\\text{nat}} = \\omega_{\\text{bit}} / \\ln 2``), or `nothing` if
`s` is parameterized by capacity.
"""
function information_cost_per_nat(s::Shannon{T}) where {T<:AbstractFloat}
    s.cost === nothing && return nothing
    return s.units === :bits ? s.cost / T(log(2)) : s.cost
end

"""
    information_capacity_bits(s::Shannon) -> Union{Nothing, AbstractFloat}

Return the mutual-information capacity of `s` converted to bits
(``\\kappa_{\\text{bit}} = \\kappa_{\\text{nat}} / \\ln 2``), or `nothing` if `s`
is parameterized by marginal cost.
"""
function information_capacity_bits(s::Shannon{T}) where {T<:AbstractFloat}
    s.capacity === nothing && return nothing
    return s.units === :bits ? s.capacity : s.capacity / T(log(2))
end

"""
    information_cost_per_bit(s::Shannon) -> Union{Nothing, AbstractFloat}

Return the marginal information cost of `s` converted to cost per bit
(``\\omega_{\\text{bit}} = \\omega_{\\text{nat}} \\ln 2``), or `nothing` if
`s` is parameterized by capacity.
"""
function information_cost_per_bit(s::Shannon{T}) where {T<:AbstractFloat}
    s.cost === nothing && return nothing
    return s.units === :bits ? s.cost : s.cost * T(log(2))
end

@inline _info_cap_to_nats(x::T, units::Symbol) where {T<:AbstractFloat} =
    units === :bits ? x * log(T(2)) : x

@inline _info_nats_to_units(x::T, units::Symbol) where {T<:AbstractFloat} =
    units === :bits ? x / log(T(2)) : x

@inline _info_cost_to_per_nat(x::T, units::Symbol) where {T<:AbstractFloat} =
    units === :bits ? x / log(T(2)) : x

"""
    information_noise(s::AbstractInformationStructure) -> Symbol

Return the noise correlation mode (`:common` or `:idiosyncratic`) configured on an
information structure `s`.

# Arguments
- `s::AbstractInformationStructure`: information-friction specification (`FullInformation`,
  `Shannon`, `StickyInformation`, `CognitiveDiscounting`, or `NoisyChannel`).

# Returns
- `Symbol`: `:common` for aggregate/common signal noise or `:idiosyncratic` for agent-specific noise.

# See Also
[`AbstractInformationStructure`](@ref), [`Shannon`](@ref), [`NoisyChannel`](@ref)
"""
information_noise(::AbstractInformationStructure) = :common
information_noise(::FullInformation) = :common
information_noise(s::Shannon) = s.noise
information_noise(s::StickyInformation) = s.noise
information_noise(s::CognitiveDiscounting) = s.noise
information_noise(s::NoisyChannel) = s.noise

# =============================================================================
# Display
# =============================================================================

Base.show(io::IO, ::FullInformation) = print(io, "FullInformation()")

function Base.show(io::IO, s::Shannon)
    param_str = s.capacity !== nothing ? "capacity=$(s.capacity)" : "cost=$(s.cost)"
    print(io, "Shannon(", param_str, ", units=:", s.units, ", noise=:", s.noise, ")")
end

function Base.show(io::IO, s::StickyInformation)
    print(io, "StickyInformation(lambda=", s.lambda, ", noise=:", s.noise, ")")
end

function Base.show(io::IO, s::CognitiveDiscounting)
    print(io, "CognitiveDiscounting(m=", s.m, ", noise=:", s.noise, ")")
end

function Base.show(io::IO, s::NoisyChannel)
    print(io, "NoisyChannel(", size(s.H, 1), "×", size(s.H, 2), ", noise=:", s.noise, ")")
end

# =============================================================================
# Generic Information Operator & Block Decorator Interfaces
# =============================================================================

"""
    apply_information(J::AbstractMatrix, info::AbstractInformationStructure) -> Matrix
    apply_information(J::AbstractMatrix, sol::SimsKalmanSolution) -> Matrix
    apply_information(J::AbstractMatrix, sol::MultiBlockRISolution; block=1) -> Matrix

Apply a sequence-space information-friction operator (`FullInformation`,
`CognitiveDiscounting`, `StickyInformation`, `Shannon`, `NoisyChannel`,
`SimsKalmanSolution`, or `MultiBlockRISolution`) to a square ``T \\times T``
rational-expectations sequence-space Jacobian ``J`` in ``O(T^2)`` time.

# Arguments
- `J::AbstractMatrix`: square ``T \\times T`` sequence-space Jacobian matrix.
- `info` / `sol`: information structure or solved rational-inattention operator.

# Keyword Arguments
- `block::Union{Int,Symbol}=1`: block index or block name selecting which agent block's
  operator to apply when dispatching on a `MultiBlockRISolution`.

# Returns
- `Matrix`: attenuated ``T \\times T`` sequence-space Jacobian under the specified information friction.

# See Also
[`with_information`](@ref), [`AbstractInformationStructure`](@ref)
"""
function apply_information end

"""
    with_information(block, info::AbstractInformationStructure)
    with_information(econ::Economy, pairs::Pair{Symbol,<:AbstractInformationStructure}...)

Decorate a block (or named blocks within an [`Economy`](@ref)) with an
[`AbstractInformationStructure`](@ref) so sequence-space Jacobians are attenuated
by [`apply_information`](@ref) **before** general-equilibrium closure while
leaving deterministic steady states unchanged by first-order certainty
equivalence.
"""
function with_information end
