# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Open-world extension protocols, capability traits, and block-DAG validation for
the v2.0 structural macro compiler (`DSL-01`, #997).

External packages and user extensions can define custom subtypes of
[`AbstractBlock`](@ref), [`AbstractAgentBlock`](@ref),
[`AbstractStochasticProcess`](@ref), [`AbstractGrid`](@ref),
[`AbstractSolver`](@ref), [`AbstractEstimator`](@ref), and
[`AbstractIRPass`](@ref) that compose inside [`Economy`](@ref) with zero edits
to core package source.
"""

# =============================================================================
# Open-World Abstract Supertypes
# =============================================================================

"""
    AbstractBlock

Abstract supertype for composable macroeconomic model blocks.

A custom subtype participates in [`Economy`](@ref) DAG assembly, steady-state
evaluation, transition paths, and sequence-space general-equilibrium Jacobians
by implementing the 6-method protocol:

1. [`block_name`](@ref)`(blk) -> Symbol`
2. [`block_ports`](@ref)`(blk) -> (inputs::Vector{Symbol}, outputs::Vector{Symbol})`
3. [`block_parameters`](@ref)`(blk) -> Dict{Symbol,Float64}`
4. [`block_capabilities`](@ref)`(blk) -> Tuple` of [`AbstractBlockCapability`](@ref)
5. [`block_steady_state`](@ref)`(blk, inputs, params) -> Dict{Symbol,Float64}`
6. [`block_transition`](@ref)`(blk, input_paths, ss, params, T) -> Dict{Symbol,Vector{Float64}}`

[`block_jacobian`](@ref) defaults to a generic central-difference MIT-shock
sequence-space Jacobian over `block_transition`, so third-party blocks
immediately participate in general-equilibrium sequence-space solves.
"""
abstract type AbstractBlock end

"""
    AbstractAgentBlock <: AbstractBlock

Abstract supertype for heterogeneous-agent population blocks (discrete-time HA,
two-asset, continuous-time HJB-KFE, finite-age OLG, discrete-continuous choice,
firm/intermediary populations, or external custom agent types).
"""
abstract type AbstractAgentBlock <: AbstractBlock end

"""
    AbstractStochasticProcess

Abstract supertype for exogenous idiosyncratic or aggregate stochastic processes
(Markov chains, continuous-time Poisson jumps, continuous distributions, or
user-defined processes).
"""
abstract type AbstractStochasticProcess end

"""
    AbstractGrid

Abstract supertype for state-space discretization grids used in heterogeneous-agent
and dynamic-programming blocks.

Built-in concrete subtypes include [`DoubleExpGrid`](@ref), [`GeometricGrid`](@ref),
[`UniformGrid`](@ref), and [`PowerGrid`](@ref); custom subtypes implement
[`build_grid`](@ref) to plug into [`@agent`](@ref) specifications.

# See Also
[`build_grid`](@ref), [`DoubleExpGrid`](@ref), [`GeometricGrid`](@ref), [`UniformGrid`](@ref), [`PowerGrid`](@ref)
"""
abstract type AbstractGrid end

"""
    AbstractSolver

Abstract supertype for structural model equilibrium, policy, and dynamics solvers.

Concrete solver descriptor types configure agent-level or economy-wide solution
algorithms passed to `solve` and related structural entry points.

# See Also
[`EGM`](@ref), [`SSJ`](@ref), [`Perturbation`](@ref), [`Projection`](@ref), [`VFI`](@ref)
"""
abstract type AbstractSolver end

"""
    AbstractEstimator

Abstract supertype for structural model estimation algorithms.

Concrete estimator types define objective, likelihood, or moment-matching
configurations for structural economies compiled through the DSL pipeline.

# See Also
[`AbstractSolver`](@ref), [`Economy`](@ref)
"""
abstract type AbstractEstimator end

"""
    AbstractIRPass

Abstract supertype for composable compiler passes transforming [`EconomyIR`](@ref)
during [`compile`](@ref).

Built-in passes are assembled by `MacroEconometricModels.default_passes` and execute sequentially
to validate ports, lift expectations, transform log-scaled variables, augment
lags/leads, and compute structural sparsity.

# See Also
[`compile`](@ref), `MacroEconometricModels.default_passes`, [`EconomyIR`](@ref)
"""
abstract type AbstractIRPass end

# =============================================================================
# Capability Traits (Holy Trait Pattern)
# =============================================================================

"""
    AbstractBlockCapability

Abstract supertype for capability traits advertised by [`block_capabilities`](@ref).

Solvers and compiler passes query traits via [`has_capability`](@ref) to select
compatible equilibrium, transition, and Jacobian algorithms without hard-coding
concrete block types.

# See Also
[`block_capabilities`](@ref), [`has_capability`](@ref), [`AbstractBlock`](@ref)
"""
abstract type AbstractBlockCapability end

"""
    HasFlatResiduals <: AbstractBlockCapability

Capability trait indicating that a block exposes flat algebraic residual
equations ``F(y_t, y_{t-1}, y_{t+1}, \\varepsilon_t, \\theta) = 0``.

Blocks advertising `HasFlatResiduals` can be lowered into `MacroEconometricModels.TapeKernel`
residual evaluators during [`compile`](@ref).

# See Also
[`AbstractBlockCapability`](@ref), [`block_capabilities`](@ref), [`EquationBlock`](@ref)
"""
struct HasFlatResiduals <: AbstractBlockCapability end

"""
    HasFakeNewsSSJ <: AbstractBlockCapability

Capability trait indicating that a block supports fast fake-news sequence-space
Jacobian evaluation.

Blocks advertising `HasFakeNewsSSJ` compute full ``T \\times T`` Jacobians in
``O(T)`` backward/forward passes rather than ``T`` separate transition solves.

# See Also
[`AbstractBlockCapability`](@ref), [`HasMitSSJ`](@ref), [`block_jacobian`](@ref)
"""
struct HasFakeNewsSSJ <: AbstractBlockCapability end

"""
    HasMitSSJ <: AbstractBlockCapability

Capability trait indicating that a block supports sequence-space Jacobian
evaluation via MIT-shock transition perturbations.

Used by [`block_jacobian`](@ref) and [`economy_ssj_jacobian`](@ref) when
direct fake-news differentiation is unavailable.

# See Also
[`AbstractBlockCapability`](@ref), [`HasFakeNewsSSJ`](@ref), [`block_jacobian`](@ref)
"""
struct HasMitSSJ <: AbstractBlockCapability end

"""
    HasMITTransition <: AbstractBlockCapability

Capability trait indicating that a block supports deterministic
perfect-foresight and MIT-shock transition paths via [`block_transition`](@ref).

Blocks advertising `HasMITTransition` participate in nonlinear and sequence-space
economy transition simulations.

# See Also
[`AbstractBlockCapability`](@ref), [`block_transition`](@ref), [`HasMitSSJ`](@ref)
"""
struct HasMITTransition <: AbstractBlockCapability end

"""
    HasPerturbation <: AbstractBlockCapability

Capability trait indicating that a block supports local perturbation solutions
(first-, second-, and third-order state-space approximations).

Queried by perturbation dispatchers to verify that all blocks in an
[`Economy`](@ref) admit local Taylor expansion around steady state.

# See Also
[`AbstractBlockCapability`](@ref), [`Perturbation`](@ref), [`linearize`](@ref)
"""
struct HasPerturbation <: AbstractBlockCapability end

"""
    HasGlobalVFI <: AbstractBlockCapability

Capability trait indicating that a block supports global value-function or
policy-function iteration on a discretized state space.

Queried by global nonlinear solvers ([`VFI`](@ref), [`PFI`](@ref), and
[`Projection`](@ref)) before constructing global grids.

# See Also
[`AbstractBlockCapability`](@ref), [`VFI`](@ref), [`PFI`](@ref)
"""
struct HasGlobalVFI <: AbstractBlockCapability end

"""
    HasReiter <: AbstractBlockCapability

Capability trait indicating that a block supports Reiter-style state-space
projection and linearization of cross-sectional distributions.

Queried by [`Reiter`](@ref) when solving heterogeneous-agent economies with
aggregate shocks.

# See Also
[`AbstractBlockCapability`](@ref), [`Reiter`](@ref), [`AbstractAgentBlock`](@ref)
"""
struct HasReiter <: AbstractBlockCapability end

"""
    HasWinberry <: AbstractBlockCapability

Capability trait indicating that a block supports parametric-density
distribution dynamics following Winberry (2018).

Enables low-dimensional exponential-family approximations of the cross-sectional
wealth and productivity distribution in perturbation solvers.

# See Also
[`AbstractBlockCapability`](@ref), [`HasReiter`](@ref), [`AbstractAgentBlock`](@ref)
"""
struct HasWinberry <: AbstractBlockCapability end

"""
    HasInformationFriction <: AbstractBlockCapability

Capability trait indicating that a block carries an
[`AbstractInformationStructure`](@ref) friction (`StickyInformation`,
`CognitiveDiscounting`, `NoisyChannel`, or `Shannon`).

Advertised automatically by [`InformationDecoratedBlock`](@ref) and
[`AgentInformationBlock`](@ref) when wrapping a block with a non-trivial
information structure.

# See Also
[`AbstractBlockCapability`](@ref), [`HasRationalInattention`](@ref), [`InformationDecoratedBlock`](@ref)
"""
struct HasInformationFriction <: AbstractBlockCapability end

"""
    HasRationalInattention <: AbstractBlockCapability

Capability trait indicating that a block carries a [`Shannon`](@ref) rational
inattention channel.

Queried by [`RationalInattention`](@ref) and [`extract_lqg_ri`](@ref) to
identify blocks with endogenous attention allocation.

# See Also
[`AbstractBlockCapability`](@ref), [`HasInformationFriction`](@ref), [`RationalInattention`](@ref)
"""
struct HasRationalInattention <: AbstractBlockCapability end

"""
    has_capability(blk::AbstractBlock, ::Type{C}) where {C<:AbstractBlockCapability} -> Bool
    has_capability(blk::AbstractBlock, cap::AbstractBlockCapability) -> Bool

Return `true` if `blk` advertises capability `C` in [`block_capabilities`](@ref)`(blk)`.

# Arguments
- `blk::AbstractBlock`: model block to inspect.
- `C::Type{<:AbstractBlockCapability}` or `cap::AbstractBlockCapability`: capability trait type or instance to test.

# Returns
- `Bool`: `true` if any capability returned by `block_capabilities(blk)` is an instance of `C`, `false` otherwise.

# See Also
[`block_capabilities`](@ref), [`AbstractBlockCapability`](@ref)
"""
has_capability(blk::AbstractBlock, ::Type{C}) where {C<:AbstractBlockCapability} =
    any(c -> c isa C, block_capabilities(blk))
has_capability(blk::AbstractBlock, cap::AbstractBlockCapability) =
    has_capability(blk, typeof(cap))

# =============================================================================
# 6-Method AbstractBlock Protocol + Generic block_jacobian Fallback
# =============================================================================

"""
    block_name(blk::AbstractBlock) -> Symbol

Return the unique identifier `Symbol` of `blk` within an [`Economy`](@ref) DAG.

# Arguments
- `blk::AbstractBlock`: model block instance.

# Returns
- `Symbol`: block name used for DAG validation and diagnostics.

# Throws
- `SpecificationError`: if `block_name` is not implemented for `typeof(blk)`.

# See Also
[`AbstractBlock`](@ref), [`block_ports`](@ref), [`validate_block_dag`](@ref)
"""
function block_name(blk::AbstractBlock)
    throw(SpecificationError(
        "block_name is not implemented for $(typeof(blk)).";
        context="AbstractBlock"))
end

"""
    block_ports(blk::AbstractBlock) -> NamedTuple{(:inputs, :outputs), Tuple{Vector{Symbol}, Vector{Symbol}}}

Return the declared input and output aggregate variable ports of `blk`.

# Arguments
- `blk::AbstractBlock`: model block instance.

# Returns
- `NamedTuple{(:inputs, :outputs)}`: vectors of aggregate input and output port symbols.

# Throws
- `SpecificationError`: if `block_ports` is not implemented for `typeof(blk)`.

# See Also
[`AbstractBlock`](@ref), [`block_name`](@ref), [`validate_block_dag`](@ref)
"""
function block_ports(blk::AbstractBlock)
    throw(SpecificationError(
        "block_ports is not implemented for $(typeof(blk)).";
        context="AbstractBlock"))
end

"""
    block_parameters(blk::AbstractBlock) -> Dict{Symbol,Float64}

Return the default parameter values owned by `blk`.

# Arguments
- `blk::AbstractBlock`: model block instance.

# Returns
- `Dict{Symbol,Float64}`: mapping from parameter symbols to default numeric values (empty by default).

# See Also
[`AbstractBlock`](@ref), [`block_steady_state`](@ref), [`block_transition`](@ref)
"""
block_parameters(::AbstractBlock) = Dict{Symbol,Float64}()

"""
    block_capabilities(blk::AbstractBlock) -> Tuple

Return a tuple of [`AbstractBlockCapability`](@ref) traits supported by `blk`.

# Arguments
- `blk::AbstractBlock`: model block instance.

# Returns
- `Tuple`: tuple of capability trait instances advertised by `blk` (empty tuple by default).

# See Also
[`AbstractBlockCapability`](@ref), [`has_capability`](@ref), [`AbstractBlock`](@ref)
"""
block_capabilities(::AbstractBlock) = ()

"""
    block_information(blk::AbstractBlock) -> AbstractInformationStructure
    block_information(blk::AbstractBlock, params::AbstractDict) -> AbstractInformationStructure

Return the [`AbstractInformationStructure`](@ref) attached to `blk`
(default: [`FullInformation`](@ref)`()`).
"""
block_information(::AbstractBlock) = FullInformation()
block_information(blk::AbstractBlock, ::AbstractDict) = block_information(blk)

# =============================================================================
# Pre-GE Information Decorator Wrappers (with_information)
# =============================================================================

"""
    InformationDecoratedBlock{B<:AbstractBlock, I<:AbstractInformationStructure} <: AbstractBlock

Wrapper attaching an [`AbstractInformationStructure`](@ref) to any non-agent
[`AbstractBlock`](@ref) so [`block_jacobian`](@ref) applies
[`apply_information`](@ref) before general-equilibrium closure while keeping
[`block_steady_state`](@ref) unchanged.

# Fields
- `block::B`: underlying non-agent [`AbstractBlock`](@ref) being decorated.
- `info::I`: [`AbstractInformationStructure`](@ref) applied to the block's sequence-space Jacobians.

# See Also
[`AgentInformationBlock`](@ref), [`block_information`](@ref), [`HasInformationFriction`](@ref)
"""
struct InformationDecoratedBlock{B<:AbstractBlock, I<:AbstractInformationStructure} <: AbstractBlock
    block::B
    info::I
end

"""
    AgentInformationBlock{B<:AbstractAgentBlock, I<:AbstractInformationStructure} <: AbstractAgentBlock

Wrapper attaching an [`AbstractInformationStructure`](@ref) to any
[`AbstractAgentBlock`](@ref), preserving `isa AbstractAgentBlock` while applying
[`apply_information`](@ref) inside [`block_jacobian`](@ref) before
general-equilibrium closure.

# Fields
- `block::B`: underlying [`AbstractAgentBlock`](@ref) being decorated.
- `info::I`: [`AbstractInformationStructure`](@ref) applied to the agent block's sequence-space Jacobians.

# See Also
[`InformationDecoratedBlock`](@ref), [`block_information`](@ref), [`HasInformationFriction`](@ref)
"""
struct AgentInformationBlock{B<:AbstractAgentBlock, I<:AbstractInformationStructure} <: AbstractAgentBlock
    block::B
    info::I
end

const _AnyInfoBlock = Union{InformationDecoratedBlock, AgentInformationBlock}

function _append_info_caps(base_caps::Tuple, info::AbstractInformationStructure)
    info isa FullInformation && return base_caps
    caps = AbstractBlockCapability[base_caps...]
    if !any(c -> c isa HasInformationFriction, caps)
        push!(caps, HasInformationFriction())
    end
    if info isa Shannon && !any(c -> c isa HasRationalInattention, caps)
        push!(caps, HasRationalInattention())
    end
    return Tuple(caps)
end

block_name(w::_AnyInfoBlock) = block_name(w.block)
block_ports(w::_AnyInfoBlock) = block_ports(w.block)
block_parameters(w::_AnyInfoBlock) = block_parameters(w.block)
block_capabilities(w::_AnyInfoBlock) = _append_info_caps(block_capabilities(w.block), w.info)
block_information(w::_AnyInfoBlock) = w.info
block_information(w::_AnyInfoBlock, ::AbstractDict) = w.info
block_steady_state(w::_AnyInfoBlock, inputs::AbstractDict, params::AbstractDict) =
    block_steady_state(w.block, inputs, params)
block_transition(w::_AnyInfoBlock, input_paths::AbstractDict, ss, params::AbstractDict, T::Int) =
    block_transition(w.block, input_paths, ss, params, T)

function block_jacobian(w::_AnyInfoBlock, T_horizon::Int; kwargs...)
    J_raw = block_jacobian(w.block, T_horizon; kwargs...)
    w.info isa FullInformation && return J_raw
    out = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    for (k, M) in J_raw
        out[k] = Matrix{Float64}(apply_information(M, w.info))
    end
    return out
end

function with_information(blk::AbstractBlock, info::AbstractInformationStructure)
    base = blk isa _AnyInfoBlock ? blk.block : blk
    info isa FullInformation && return base
    if base isa AbstractAgentBlock
        return AgentInformationBlock(base, info)
    end
    return InformationDecoratedBlock(base, info)
end

"""
    block_steady_state(blk::AbstractBlock, inputs::AbstractDict, params::AbstractDict) -> Dict{Symbol,Float64}

Evaluate the steady-state outputs of `blk` given steady-state aggregate
`inputs` and parameter dictionary `params`.

# Arguments
- `blk::AbstractBlock`: model block to evaluate.
- `inputs::AbstractDict`: steady-state values of the block's declared input ports.
- `params::AbstractDict`: parameter values overriding or supplementing [`block_parameters`](@ref)`(blk)`.

# Returns
- `Dict{Symbol,Float64}`: steady-state values of the block's output ports (or a richer steady-state object for heterogeneous-agent blocks).

# Throws
- `SpecificationError`: if `block_steady_state` is not implemented for `typeof(blk)`.

# See Also
[`block_transition`](@ref), [`block_jacobian`](@ref), [`economy_steady_state`](@ref)
"""
function block_steady_state(blk::AbstractBlock, inputs::AbstractDict, params::AbstractDict)
    throw(SpecificationError(
        "block_steady_state is not implemented for $(typeof(blk)).";
        context="AbstractBlock"))
end

"""
    block_transition(blk::AbstractBlock, input_paths::AbstractDict, ss, params::AbstractDict, T::Int) -> Dict{Symbol,Vector{Float64}}

Evaluate the length-`T` deterministic transition output paths of `blk` given
`input_paths`, steady-state object `ss`, and parameter values `params`.

# Arguments
- `blk::AbstractBlock`: model block to simulate.
- `input_paths::AbstractDict`: length-`T` paths for each declared input port.
- `ss`: steady-state dictionary or agent steady-state object returned by [`block_steady_state`](@ref).
- `params::AbstractDict`: parameter dictionary for the transition evaluation.
- `T::Int`: number of transition periods.

# Returns
- `Dict{Symbol,Vector{Float64}}`: length-`T` aggregate output paths keyed by output port symbol.

# Throws
- `SpecificationError`: if `block_transition` is not implemented for `typeof(blk)`.

# See Also
[`block_steady_state`](@ref), [`block_jacobian`](@ref), [`HasMITTransition`](@ref)
"""
function block_transition(blk::AbstractBlock, input_paths::AbstractDict, ss,
                          params::AbstractDict, T::Int)
    throw(SpecificationError(
        "block_transition is not implemented for $(typeof(blk)).";
        context="AbstractBlock"))
end

"""
    block_jacobian(blk::AbstractBlock, T_horizon::Int;
                   inputs=nothing, params=nothing, ss=nothing, eps=1e-5) -> Dict{Tuple{Symbol,Symbol}, Matrix{Float64}}

Compute the sequence-space Jacobian of an [`AbstractBlock`](@ref) over horizon
`T_horizon`.

For generic blocks implementing [`block_steady_state`](@ref) and
[`block_transition`](@ref), evaluates central-difference MIT-shock perturbations;
specialized heterogeneous-agent blocks dispatch to fast fake-news or
block-specific algorithms. Each returned matrix `J[(o, i)]` has size
`T_horizon × T_horizon` with entry ``J[(o, i)][t, s] = \\partial o_t / \\partial i_s``.

# Arguments
- `blk::AbstractBlock`: model block whose input-to-output Jacobian is computed.
- `T_horizon::Int`: truncation horizon (number of periods, must be positive).

# Keyword Arguments
- `inputs::Union{Nothing,AbstractDict}=nothing`: steady-state values for the block's declared input ports.
- `params::Union{Nothing,AbstractDict}=nothing`: parameter overrides merged onto [`block_parameters`](@ref)`(blk)`.
- `ss=nothing`: optional precomputed steady-state object from [`block_steady_state`](@ref) to avoid recomputation.
- `eps::Real=1e-5`: finite-difference step size (specialized agent blocks default to `b.dx` or `1e-4`).

# Returns
- `Dict{Tuple{Symbol,Symbol},Matrix{Float64}}`: sequence-space Jacobian matrices keyed by `(output, input)` port pairs.

# Throws
- `ArgumentError`: if `T_horizon <= 0` or `eps` is not finite and positive.
- `SpecificationError`: if a required steady-state input port is missing.
- `DimensionMismatch`: if [`block_transition`](@ref) returns a path whose length differs from `T_horizon`.

# See Also
[`block_steady_state`](@ref), [`block_transition`](@ref), [`economy_ssj_jacobian`](@ref)
"""
function block_jacobian(blk::AbstractBlock, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=1e-5)
    T_horizon > 0 || throw(ArgumentError(
        "block_jacobian: T_horizon must be positive, got $T_horizon."))
    h = Float64(eps)
    (isfinite(h) && h > 0.0) || throw(ArgumentError(
        "block_jacobian: eps must be finite and positive, got $eps."))

    ports = block_ports(blk)
    inps = ports.inputs
    outs = ports.outputs

    param_dict = Dict{Symbol,Float64}()
    for (k, v) in block_parameters(blk)
        param_dict[Symbol(k)] = Float64(v)
    end
    if params !== nothing
        for (k, v) in params
            param_dict[Symbol(k)] = Float64(v)
        end
    end

    inp_dict = Dict{Symbol,Float64}()
    if inputs !== nothing
        for (k, v) in inputs
            inp_dict[Symbol(k)] = Float64(v)
        end
    end
    for inp in inps
        if !haskey(inp_dict, inp)
            throw(SpecificationError(
                "block_jacobian: missing steady-state input `:$inp` for block `:$(block_name(blk))`.";
                context="block_jacobian"))
        end
    end

    ss_use = ss === nothing ? block_steady_state(blk, inp_dict, param_dict) : ss

    base_paths = Dict{Symbol,Vector{Float64}}(
        inp => fill(inp_dict[inp], T_horizon) for inp in inps
    )
    J = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        (out, inp) => zeros(Float64, T_horizon, T_horizon) for out in outs for inp in inps
    )

    for inp in inps
        p_plus = Dict{Symbol,Vector{Float64}}(k => copy(v) for (k, v) in base_paths)
        p_minus = Dict{Symbol,Vector{Float64}}(k => copy(v) for (k, v) in base_paths)
        v_ss = inp_dict[inp]
        for s in 1:T_horizon
            p_plus[inp][s] = v_ss + h
            p_minus[inp][s] = v_ss - h
            out_plus = block_transition(blk, p_plus, ss_use, param_dict, T_horizon)
            out_minus = block_transition(blk, p_minus, ss_use, param_dict, T_horizon)
            p_plus[inp][s] = v_ss
            p_minus[inp][s] = v_ss
            inv2h = inv(2.0 * h)
            for out in outs
                vp = out_plus[out]
                vm = out_minus[out]
                (length(vp) == T_horizon && length(vm) == T_horizon) || throw(DimensionMismatch(
                    "block_jacobian: block_transition output `:$out` must have length $T_horizon."))
                Jmat = J[(out, inp)]
                @inbounds for t in 1:T_horizon
                    Jmat[t, s] = (vp[t] - vm[t]) * inv2h
                end
            end
        end
    end
    return J
end

# =============================================================================
# Deterministic Block-DAG Validation & Topological Sort
# =============================================================================

"""
    validate_block_dag(blocks) -> Vector{Int}

Validate port consistency and acyclicity across a collection of
[`AbstractBlock`](@ref)s (or `(name, inputs, outputs)` descriptors) and return
a deterministic topological ordering of indices `1:length(blocks)`.

Throws [`SpecificationError`](@ref) on duplicate block names, duplicate output
producers across blocks, or cyclic port dependencies.
"""
function validate_block_dag(blocks)
    n = length(blocks)
    n == 0 && return Int[]

    names = Vector{Symbol}(undef, n)
    inps_list = Vector{Vector{Symbol}}(undef, n)
    outs_list = Vector{Vector{Symbol}}(undef, n)
    seen_names = Set{Symbol}()
    producer = Dict{Symbol,Int}()

    for i in 1:n
        b = blocks[i]
        bname = b isa AbstractBlock ? block_name(b) : b.name
        bports = b isa AbstractBlock ? block_ports(b) : (inputs=b.inputs, outputs=b.outputs)
        if bname in seen_names
            throw(SpecificationError(
                "Duplicate block name `:$bname` in block DAG.";
                context="validate_block_dag"))
        end
        push!(seen_names, bname)
        names[i] = bname
        inps_list[i] = Symbol[bports.inputs...]
        outs_list[i] = Symbol[bports.outputs...]
        for out in outs_list[i]
            if haskey(producer, out)
                prev = names[producer[out]]
                throw(SpecificationError(
                    "Output port `:$out` is produced by both `:$prev` and `:$bname`.";
                    context="validate_block_dag"))
            end
            producer[out] = i
        end
    end

    adj = [Int[] for _ in 1:n]
    indeg = zeros(Int, n)
    for i in 1:n
        seen_dep = Set{Int}()
        for inp in inps_list[i]
            p = get(producer, inp, 0)
            if p != 0
                if p == i
                    throw(SpecificationError(
                        "Block `:$(names[i])` has a self-loop on port `:$inp`.";
                        context="validate_block_dag"))
                end
                if !(p in seen_dep)
                    push!(seen_dep, p)
                    push!(adj[p], i)
                    indeg[i] += 1
                end
            end
        end
    end

    # Deterministic Kahn's algorithm: always pick smallest available index
    ready = Int[i for i in 1:n if indeg[i] == 0]
    order = Int[]
    sizehint!(order, n)
    while !isempty(ready)
        u = popfirst!(ready)
        push!(order, u)
        for v in adj[u]
            indeg[v] -= 1
            if indeg[v] == 0
                # Insert sorted to keep deterministic declaration-order tie-breaking
                pos = searchsortedfirst(ready, v)
                insert!(ready, pos, v)
            end
        end
    end

    if length(order) != n
        cyc = [names[i] for i in 1:n if indeg[i] > 0]
        throw(SpecificationError(
            "Cyclic block DAG involving blocks: $(join(string.(cyc), ", ")).";
            context="validate_block_dag"))
    end
    return order
end
