# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Tier 2 pure-Julia compiler passes (`ScopePortCheckPass`, `ExpectationLiftPass`,
`LogScaleTransformPass`, `CanonicalLagLeadPass`, `DependencyAndSparsityPass`),
[`CompiledEconomy`](@ref), [`Economy`](@ref), and open-world sequence-space
general-equilibrium composition (`DSL-01`, #997).
"""

# =============================================================================
# Compiler Metadata & Output Structs
# =============================================================================

"""
    ParameterPartition

Static partition of free model parameters into four orthogonal blocks
``(\\theta_{\\text{ss}} \\mid \\theta_{\\text{dyn}} \\mid \\theta_{\\text{shock}} \\mid \\theta_{\\text{obs}})``,
together with the topologically ordered derived-parameter (`:=`) DAG.

Information-channel parameters (`κ`, `ω`, `λ`, `m`) are classified strictly
into `dyn` (never `ss`), since first-order information frictions leave the
deterministic steady state invariant.

# Fields
- `ss::Vector{Symbol}`: free parameters affecting the deterministic steady state.
- `dyn::Vector{Symbol}`: free parameters entering dynamic equations or information frictions without affecting steady state.
- `shock::Vector{Symbol}`: free parameters governing exogenous shock standard deviations or correlations.
- `obs::Vector{Symbol}`: free parameters entering observation equations or measurement error only.
- `derived_order::Vector{Symbol}`: topologically sorted derived parameter symbols.
- `derived_exprs::Vector{Pair{Symbol,SymExpr}}`: defining symbolic expressions for derived parameters in topological order.
- `free_params::Vector{Symbol}`: ordered list of all free parameters.
- `all_params::Vector{Symbol}`: ordered concatenation of free and derived parameters matching kernel indexing.

# See Also
[`CompiledEconomy`](@ref), `MacroEconometricModels.DependencyAndSparsityPass`, [`ParameterDecl`](@ref)
"""
struct ParameterPartition
    ss::Vector{Symbol}
    dyn::Vector{Symbol}
    shock::Vector{Symbol}
    obs::Vector{Symbol}
    derived_order::Vector{Symbol}
    derived_exprs::Vector{Pair{Symbol,SymExpr}}
    free_params::Vector{Symbol}
    all_params::Vector{Symbol}
end

function Base.:(==)(a::ParameterPartition, b::ParameterPartition)
    return a.ss == b.ss && a.dyn == b.dyn && a.shock == b.shock && a.obs == b.obs &&
           a.derived_order == b.derived_order && a.derived_exprs == b.derived_exprs &&
           a.free_params == b.free_params && a.all_params == b.all_params
end

"""
    StructuralSparsity

Exact compile-time boolean incidence matrices extracted statically from the
lowered AST without finite-difference probing, together with Tarjan strongly
connected components (`ss_scc_blocks`) in bottom-up steady-state solve order.

# Fields
- `S_lag::BitMatrix`: `n_eq × n_endog` incidence matrix of lagged endogenous variables ``y_{t-1}``.
- `S_cur::BitMatrix`: `n_eq × n_endog` incidence matrix of contemporaneous endogenous variables ``y_t``.
- `S_lead::BitMatrix`: `n_eq × n_endog` incidence matrix of lead endogenous variables ``y_{t+1}``.
- `S_shock::BitMatrix`: `n_eq × n_exog` incidence matrix of exogenous shocks ``\\varepsilon_t``.
- `S_param::BitMatrix`: `n_eq × n_params` incidence matrix of model parameters ``\\theta``.
- `S_ss::BitMatrix`: `n_eq × n_endog` collapsed steady-state incidence matrix (`S_lag .| S_cur .| S_lead`).
- `ss_scc_blocks::Vector{Vector{Int}}`: strongly connected variable/equation blocks ordered bottom-up for block-triangular steady-state solving.

# See Also
[`CompiledEconomy`](@ref), `MacroEconometricModels.DependencyAndSparsityPass`
"""
struct StructuralSparsity
    S_lag::BitMatrix
    S_cur::BitMatrix
    S_lead::BitMatrix
    S_shock::BitMatrix
    S_param::BitMatrix
    S_ss::BitMatrix
    ss_scc_blocks::Vector{Vector{Int}}
end

function Base.:(==)(a::StructuralSparsity, b::StructuralSparsity)
    return a.S_lag == b.S_lag && a.S_cur == b.S_cur && a.S_lead == b.S_lead &&
           a.S_shock == b.S_shock && a.S_param == b.S_param && a.S_ss == b.S_ss &&
           a.ss_scc_blocks == b.ss_scc_blocks
end

# Thread-safe lazy cache for the compiled symbolic steady-state plan, 1-equation TapeKernel
# slices, and scalar parameter SymExpr TapeKernels (shared across parameter updates)
mutable struct _SSPlanCache
    @atomic plan::Any
    @atomic eq_kernels::Any
    const param_tapes::Dict{SymExpr,TapeKernel}
    const lock::ReentrantLock
end
_SSPlanCache() = _SSPlanCache(nothing, nothing, Dict{SymExpr,TapeKernel}(), ReentrantLock())
Base.:(==)(::_SSPlanCache, ::_SSPlanCache) = true
Base.isequal(::_SSPlanCache, ::_SSPlanCache) = true
Base.hash(::_SSPlanCache, h::UInt) = hash(:_SSPlanCache, h)

"""
    CompiledEconomy{K<:AbstractResidualKernel}

Compiled, deterministically lowered structural economy produced by
[`compile`](@ref) with concrete kernel `K` (`MacroEconometricModels.TapeKernel` or
`MacroEconometricModels.PackedKernel`).

# Fields
- `ir::EconomyIR`: original unlowered [`EconomyIR`](@ref).
- `lowered_ir::EconomyIR`: canonicalized [`EconomyIR`](@ref) after all [`AbstractIRPass`](@ref) transformations.
- `original_endog::Vector{Symbol}`: user-declared non-auxiliary endogenous variable symbols.
- `endog::Vector{Symbol}`: full ordered endogenous variable symbols including compiler-generated auxiliaries.
- `exog::Vector{Symbol}`: ordered exogenous shock symbols.
- `is_auxiliary::Vector{Bool}`: mask indicating compiler-generated auxiliary entries in `endog`.
- `scale::Vector{Symbol}`: scale tags (`:level` or `:log`) corresponding to `original_endog`.
- `forward_indices::Vector{Int}`: indices in `endog` appearing with positive leads (`t + 1`).
- `max_lag::Int`: maximum lag order detected before canonical lag augmentation.
- `max_lead::Int`: maximum lead order detected before canonical lead augmentation.
- `partition::ParameterPartition`: orthogonal parameter partition and derived-parameter DAG.
- `sparsity::StructuralSparsity`: exact static incidence matrices and steady-state SCC blocks.
- `param_values::Vector{Float64}`: baseline full parameter vector aligned with `partition.all_params`.
- `param_index::Dict{Symbol,Int}`: lookup map from parameter symbol to index in `param_values`.
- `endog_index::Dict{Symbol,Int}`: lookup map from endogenous variable symbol to index in `endog`.
- `exog_index::Dict{Symbol,Int}`: lookup map from exogenous shock symbol to index in `exog`.
- `information::Vector{InformationDecl}`: resolved information structure declarations.
- `expectation_aux::Vector{Tuple{Symbol,ExpectationNode,SymExpr}}`: lifted expectation auxiliary variable descriptors.
- `kernel::K`: compiled structural residual kernel (`TapeKernel` or `PackedKernel`).
- `derived_kernel::TapeKernel`: bytecode kernel evaluating `:=` derived parameters in topological order.
- `derived_target_indices::Vector{Int}`: target indices into `θ_full` written by `derived_kernel`.
- `ss_override_kernel::Union{Nothing,TapeKernel}`: optional compiled kernel for analytical `@steady_state` overrides.
- `ss_override_var_indices::Vector{Int}`: endogenous variable indices written by `ss_override_kernel`.
- `optimize::Union{Nothing,OptimizeIR}`: optional intertemporal optimization IR preserved for Bellman/LQG lowering.
- `foc_labels::Vector{Symbol}`: equation labels generated by `MacroEconometricModels.OptimizeFOCPass`.
- `ss_plan_cache::_SSPlanCache`: thread-safe lazy cache storing the compiled symbolic steady-state plan shared across parameter updates.

# See Also
[`compile`](@ref), [`Economy`](@ref), [`EconomyIR`](@ref), `MacroEconometricModels.TapeKernel`
"""
struct CompiledEconomy{K<:AbstractResidualKernel}
    ir::EconomyIR
    lowered_ir::EconomyIR
    original_endog::Vector{Symbol}
    endog::Vector{Symbol}
    exog::Vector{Symbol}
    is_auxiliary::Vector{Bool}
    scale::Vector{Symbol}
    forward_indices::Vector{Int}
    max_lag::Int
    max_lead::Int
    partition::ParameterPartition
    sparsity::StructuralSparsity
    param_values::Vector{Float64}
    param_index::Dict{Symbol,Int}
    endog_index::Dict{Symbol,Int}
    exog_index::Dict{Symbol,Int}
    information::Vector{InformationDecl}
    expectation_aux::Vector{Tuple{Symbol,ExpectationNode,SymExpr}}
    kernel::K
    derived_kernel::TapeKernel
    derived_target_indices::Vector{Int}
    ss_override_kernel::Union{Nothing,TapeKernel}
    ss_override_var_indices::Vector{Int}
    optimize::Union{Nothing,OptimizeIR}
    foc_labels::Vector{Symbol}
    ss_plan_cache::_SSPlanCache
end

function CompiledEconomy{K}(
    ir::EconomyIR,
    lowered_ir::EconomyIR,
    original_endog::Vector{Symbol},
    endog::Vector{Symbol},
    exog::Vector{Symbol},
    is_auxiliary::Vector{Bool},
    scale::Vector{Symbol},
    forward_indices::Vector{Int},
    max_lag::Int,
    max_lead::Int,
    partition::ParameterPartition,
    sparsity::StructuralSparsity,
    param_values::Vector{Float64},
    param_index::Dict{Symbol,Int},
    endog_index::Dict{Symbol,Int},
    exog_index::Dict{Symbol,Int},
    information::Vector{InformationDecl},
    expectation_aux::Vector{Tuple{Symbol,ExpectationNode,SymExpr}},
    kernel::K,
    derived_kernel::TapeKernel,
    derived_target_indices::Vector{Int},
    ss_override_kernel::Union{Nothing,TapeKernel},
    ss_override_var_indices::Vector{Int},
    optimize::Union{Nothing,OptimizeIR},
    foc_labels::Vector{Symbol},
) where {K<:AbstractResidualKernel}
    return CompiledEconomy{K}(
        ir, lowered_ir, original_endog, endog, exog,
        is_auxiliary, scale, forward_indices, max_lag, max_lead,
        partition, sparsity, param_values, param_index, endog_index,
        exog_index, information, expectation_aux, kernel,
        derived_kernel, derived_target_indices, ss_override_kernel,
        ss_override_var_indices, optimize, foc_labels,
        _SSPlanCache(),
    )
end

# =============================================================================
# Mutable Working State Passed Through AbstractIRPass Pipeline
# =============================================================================

mutable struct _CompileState
    orig_ir::EconomyIR
    name::Symbol
    parameters::Vector{ParameterDecl}
    variables::Vector{VariableDecl}
    shocks::Vector{ShockDecl}
    shock_correlations::Vector{Tuple{Symbol,Symbol,Any}}
    information::Vector{InformationDecl}
    equations::Vector{EquationIR}
    constraints::Vector{ConstraintIR}
    steady_state_exprs::Vector{Pair{Symbol,SymExpr}}
    calibrations::Vector{CalibrationTargetIR}
    optimize::Union{Nothing,OptimizeIR}
    foc_labels::Vector{Symbol}
    original_endog::Vector{Symbol}
    max_lag::Int
    max_lead::Int
    expectation_aux::Vector{Tuple{Symbol,ExpectationNode,SymExpr}}
    partition::Union{Nothing,ParameterPartition}
    sparsity::Union{Nothing,StructuralSparsity}
    param_values::Vector{Float64}
    param_index::Dict{Symbol,Int}
    derived_kernel::Union{Nothing,TapeKernel}
    derived_target_indices::Vector{Int}
end

function _init_compile_state(ir::EconomyIR)
    return _CompileState(
        ir,
        ir.name,
        copy(ir.parameters),
        copy(ir.variables),
        copy(ir.shocks),
        copy(ir.shock_correlations),
        copy(ir.information),
        EquationIR[],
        copy(ir.constraints),
        copy(ir.steady_state_exprs),
        copy(ir.calibrations),
        nothing,
        Symbol[],
        Symbol[],
        0,
        0,
        Tuple{Symbol,ExpectationNode,SymExpr}[],
        nothing,
        nothing,
        Float64[],
        Dict{Symbol,Int}(),
        nothing,
        Int[],
    )
end

# =============================================================================
# AbstractIRPass Subtypes
# =============================================================================

"""
    ScopePortCheckPass <: AbstractIRPass

Compiler pass that merges block declarations, verifies block-DAG acyclicity and
port uniqueness, resolves all identifiers into typed `:var`/`:shock`/`:param`
nodes, rejects undeclared symbols and unindexed dynamic variables (preventing
caller-scope capture), and validates information channels and operators.
"""
struct ScopePortCheckPass <: AbstractIRPass end

"""
    ExpectationLiftPass <: AbstractIRPass

Compiler pass that lowers explicit `𝔼[...]` nodes:
- unwraps linear top-level FIRE `𝔼[expr]` (implicit outer expectation);
- lifts nested nonlinear `𝔼[inner]` containing leads (e.g. Epstein–Zin utility)
  into deterministic auxiliary variables for order 2–3 perturbation;
- lowers lagged FIRE expectations `𝔼[expr | t - k]` (`k ≥ 1`) via the Law of
  Iterated Expectations chain;
- lifts non-FIRE channel expectations `𝔼[expr | :info]` and
  `𝔼[expr | :info, t - k]` into typed expectation auxiliaries.
"""
struct ExpectationLiftPass <: AbstractIRPass end

"""
    LogScaleTransformPass <: AbstractIRPass

Compiler pass that substitutes `x[t+k] -> exp(x[t+k])` across equations,
constraints, and calibrations for every variable declared with `scale = :log`,
while keeping analytical steady-state overrides in natural user levels.
"""
struct LogScaleTransformPass <: AbstractIRPass end

"""
    CanonicalLagLeadPass <: AbstractIRPass

Compiler pass that deterministically augments deep lags (`t - k`, `k > 1`),
deep leads (`t + k`, `k > 1`), and lagged news shocks (`ε[t - k]`, `k ≥ 1`)
in declaration order (invariant across processes and hash seeds), flagging all
auxiliary states with `auxiliary = true`.
"""
struct CanonicalLagLeadPass <: AbstractIRPass end

"""
    DependencyAndSparsityPass <: AbstractIRPass

Compiler pass that topologically sorts `:=` derived parameters, extracts exact
static sparsity `(S_lag, S_cur, S_lead, S_shock, S_param, S_ss)`, computes
Tarjan strongly connected components for block-triangular steady-state solving,
and partitions free parameters into `(θ_ss | θ_dyn | θ_shock | θ_obs)`.
"""
struct DependencyAndSparsityPass <: AbstractIRPass end

"""
    default_passes(ir::EconomyIR) -> Vector{AbstractIRPass}

Return the standard ordered compiler pass pipeline for `ir`:
`MacroEconometricModels.ScopePortCheckPass`, `MacroEconometricModels.OptimizeFOCPass`,
`MacroEconometricModels.ExpectationLiftPass`, `MacroEconometricModels.LogScaleTransformPass`,
`MacroEconometricModels.CanonicalLagLeadPass`, and `MacroEconometricModels.DependencyAndSparsityPass`.

# Arguments
- `ir::EconomyIR`: pure-data economy intermediate representation to be compiled.

# Returns
- `Vector{AbstractIRPass}`: ordered pipeline of compiler passes executed by [`compile`](@ref).

# See Also
[`compile`](@ref), [`AbstractIRPass`](@ref), [`EconomyIR`](@ref)
"""
default_passes(::EconomyIR) = AbstractIRPass[
    ScopePortCheckPass(),
    OptimizeFOCPass(),
    ExpectationLiftPass(),
    LogScaleTransformPass(),
    CanonicalLagLeadPass(),
    DependencyAndSparsityPass(),
]

# =============================================================================
# Pass 1: ScopePortCheckPass
# =============================================================================

function _merge_decls!(dest::Vector{T}, incoming::Vector{T}, kind_label::String) where {T}
    by_name = Dict{Symbol,T}(d.name => d for d in dest)
    for d in incoming
        if haskey(by_name, d.name)
            by_name[d.name] == d || throw(SpecificationError(
                "Conflicting duplicate $kind_label declaration `:$(d.name)`.";
                context="ScopePortCheckPass"))
        else
            push!(dest, d)
            by_name[d.name] = d
        end
    end
    return dest
end

function _check_unique_in_vec(decls::Vector, kind_label::String, scope_name::Symbol)
    seen = Set{Symbol}()
    for d in decls
        if d.name in seen
            throw(SpecificationError(
                "Duplicate $kind_label `:$(d.name)` declared in `:$scope_name`.";
                context="ScopePortCheckPass"))
        end
        push!(seen, d.name)
    end
end

function _resolve_symexpr(
    se::SymExpr,
    var_set::Set{Symbol},
    shock_set::Set{Symbol},
    param_set::Set{Symbol},
    info_set::Set{Symbol};
    timeless::Bool=false,
    params_only::Bool=false,
    ctx::String="",
)::SymExpr
    k = se.kind
    if k === :const
        return se
    elseif k === :param
        pname = se.val::Symbol
        pname in param_set || throw(SpecificationError(
            "Undeclared parameter `:$pname` in $ctx.";
            context="ScopePortCheckPass"))
        return se
    elseif k === :var
        name, offset = se.val::Tuple{Symbol,Int}
        params_only && throw(SpecificationError(
            "Variable `:$name` cannot appear in parameter-only expression ($ctx).";
            context="ScopePortCheckPass"))
        name in var_set || throw(SpecificationError(
            "Undeclared variable `:$name` in $ctx.";
            context="ScopePortCheckPass"))
        return se
    elseif k === :shock
        name, offset = se.val::Tuple{Symbol,Int}
        params_only && throw(SpecificationError(
            "Shock `:$name` cannot appear in parameter-only expression ($ctx).";
            context="ScopePortCheckPass"))
        name in shock_set || throw(SpecificationError(
            "Undeclared shock `:$name` in $ctx.";
            context="ScopePortCheckPass"))
        offset <= 0 || throw(SpecificationError(
            "Exogenous shock `:$name[t+$offset]` cannot have positive lead offset in $ctx.";
            context="ScopePortCheckPass"))
        return se
    elseif k === :ident
        sym = se.val::Symbol
        if sym in param_set
            return sym_param(sym)
        elseif timeless && !params_only && (sym in var_set)
            return sym_var(sym, 0)
        elseif sym in var_set
            throw(SpecificationError(
                "Endogenous variable `:$sym` must be time-indexed (e.g. `$(sym)[t]`) in $ctx.";
                context="ScopePortCheckPass"))
        elseif sym in shock_set
            throw(SpecificationError(
                "Exogenous shock `:$sym` must be time-indexed (e.g. `$(sym)[t]`) in $ctx.";
                context="ScopePortCheckPass"))
        elseif sym === :pi || sym === :π
            return sym_const(Float64(pi))
        elseif sym === :ℯ
            return sym_const(Float64(ℯ))
        else
            throw(SpecificationError(
                "Undeclared symbol `:$sym` in $ctx (caller-scope capture is disallowed).";
                context="ScopePortCheckPass"))
        end
    elseif k === :ref
        name, offset = se.val::Tuple{Symbol,Int}
        params_only && throw(SpecificationError(
            "Indexed reference `$name` cannot appear in parameter-only expression ($ctx).";
            context="ScopePortCheckPass"))
        if name in var_set
            return sym_var(name, offset)
        elseif name in shock_set
            offset <= 0 || throw(SpecificationError(
                "Exogenous shock `:$name[t+$offset]` cannot have positive lead offset in $ctx.";
                context="ScopePortCheckPass"))
            return sym_shock(name, offset)
        else
            throw(SpecificationError(
                "Indexed symbol `:$name` is not a declared variable or shock in $ctx.";
                context="ScopePortCheckPass"))
        end
    elseif k === :expect
        params_only && throw(SpecificationError(
            "Expectation node cannot appear in parameter-only expression ($ctx).";
            context="ScopePortCheckPass"))
        node = se.val::ExpectationNode
        if node.info !== :full && !(node.info in info_set)
            throw(SpecificationError(
                "Unknown information channel `:$(node.info)` in $ctx.";
                context="ScopePortCheckPass"))
        end
        inner = _resolve_symexpr(se.args[1], var_set, shock_set, param_set, info_set;
                                 timeless=timeless, params_only=params_only, ctx=ctx)
        return sym_expect(inner, node)
    elseif k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        valid = (nargs == 1 && haskey(_SUPPORTED_UNARY_OPS, op)) ||
                (nargs == 2 && haskey(_SUPPORTED_BINARY_OPS, op)) ||
                (nargs == 3 && haskey(_SUPPORTED_TERNARY_OPS, op))
        valid || throw(SpecificationError(
            "Unsupported operator/function `:$op` with $nargs argument(s) in $ctx.";
            context="ScopePortCheckPass"))
        new_args = SymExpr[
            _resolve_symexpr(a, var_set, shock_set, param_set, info_set;
                             timeless=timeless, params_only=params_only, ctx=ctx)
            for a in se.args
        ]
        return sym_call(op, new_args)
    end
    throw(SpecificationError("Unknown SymExpr kind `:$k` in $ctx."; context="ScopePortCheckPass"))
end

function run_pass(::ScopePortCheckPass, st::_CompileState)
    ir = st.orig_ir

    # Check intra-scope uniqueness on top-level IR
    _check_unique_in_vec(ir.parameters, "parameter", ir.name)
    _check_unique_in_vec(ir.variables, "variable", ir.name)
    _check_unique_in_vec(ir.shocks, "shock", ir.name)
    _check_unique_in_vec(ir.information, "information channel", ir.name)

    # Validate port DAG across IR blocks and agents
    dag_nodes = Any[]
    for blk in ir.blocks
        push!(dag_nodes, (name=blk.name, inputs=blk.inputs, outputs=blk.outputs))
    end
    for ag in ir.agents
        push!(dag_nodes, (name=ag.name, inputs=ag.inputs, outputs=ag.outputs))
    end
    if !isempty(dag_nodes)
        validate_block_dag(dag_nodes)
    end

    # Merge declarations from all BlockIRs deterministically
    eqs = EquationIR[]
    for blk in ir.blocks
        _check_unique_in_vec(blk.parameters, "parameter", blk.name)
        _check_unique_in_vec(blk.variables, "variable", blk.name)
        _check_unique_in_vec(blk.shocks, "shock", blk.name)
        _check_unique_in_vec(blk.information, "information channel", blk.name)
        _merge_decls!(st.parameters, blk.parameters, "parameter")
        _merge_decls!(st.variables, blk.variables, "variable")
        _merge_decls!(st.shocks, blk.shocks, "shock")
        _merge_decls!(st.information, blk.information, "information channel")
        append!(eqs, blk.equations)
        append!(st.constraints, blk.constraints)
        append!(st.steady_state_exprs, blk.steady_state_exprs)
        append!(st.calibrations, blk.calibrations)
        if blk.optimize !== nothing
            st.optimize === nothing || throw(SpecificationError(
                "Multiple @optimize blocks in a single EconomyIR are not supported.";
                context="ScopePortCheckPass"))
            st.optimize = blk.optimize
        end
    end
    for ag in ir.agents
        _merge_decls!(st.parameters, ag.parameters, "parameter")
        if ag.information !== nothing
            _merge_decls!(st.information, InformationDecl[ag.information], "information channel")
        end
    end

    # Reject duplicate equation and constraint labels (#1140)
    seen_eq_labels = Set{Symbol}()
    for eq in eqs
        eq.label === nothing && continue
        if eq.label in seen_eq_labels
            throw(SpecificationError(
                "Duplicate equation label `:$(eq.label)` in EconomyIR `:$(ir.name)`. " *
                "Equation labels must be unique (they identify diagnostics and Lagrange multipliers `λ_<label>`).";
                context="ScopePortCheckPass"))
        end
        push!(seen_eq_labels, eq.label)
    end
    seen_con_labels = Set{Symbol}()
    for c in st.constraints
        c.label === nothing && continue
        if c.label in seen_con_labels
            throw(SpecificationError(
                "Duplicate constraint label `:$(c.label)` in EconomyIR `:$(ir.name)`. " *
                "Constraint labels must be unique.";
                context="ScopePortCheckPass"))
        end
        push!(seen_con_labels, c.label)
    end

    # Check cross-category symbol collisions (variable vs shock vs parameter)
    var_set = Set{Symbol}(v.name for v in st.variables)
    shock_set = Set{Symbol}(s.name for s in st.shocks)
    param_set = Set{Symbol}(p.name for p in st.parameters)
    info_set = Set{Symbol}(i.name for i in st.information)

    for v in var_set
        (v in shock_set) && throw(SpecificationError(
            "Symbol `:$v` cannot be declared as both a variable and a shock.";
            context="ScopePortCheckPass"))
        (v in param_set) && throw(SpecificationError(
            "Symbol `:$v` cannot be declared as both a variable and a parameter.";
            context="ScopePortCheckPass"))
    end
    for s in shock_set
        (s in param_set) && throw(SpecificationError(
            "Symbol `:$s` cannot be declared as both a shock and a parameter.";
            context="ScopePortCheckPass"))
    end

    # Validate shock std_param and shock_correlations references
    for sh in st.shocks
        if sh.std_param !== nothing && !(sh.std_param in param_set)
            throw(SpecificationError(
                "Shock `:$(sh.name)` references undeclared std parameter `:$(sh.std_param)`.";
                context="ScopePortCheckPass"))
        end
    end
    resolved_corrs = Tuple{Symbol,Symbol,Any}[]
    for (s1, s2, val) in st.shock_correlations
        (s1 in shock_set && s2 in shock_set) || throw(SpecificationError(
            "shock_correlations references undeclared shock in ($s1, $s2).";
            context="ScopePortCheckPass"))
        if val isa SymExpr
            rval = _resolve_symexpr(val, var_set, shock_set, param_set, info_set;
                                    timeless=true, params_only=true, ctx="shock_correlations")
            push!(resolved_corrs, (s1, s2, rval))
        elseif val isa Symbol
            val in param_set || throw(SpecificationError(
                "shock_correlations references undeclared parameter `:$val`.";
                context="ScopePortCheckPass"))
            push!(resolved_corrs, (s1, s2, sym_param(val)))
        else
            push!(resolved_corrs, (s1, s2, Float64(val)))
        end
    end
    st.shock_correlations = resolved_corrs

    # Resolve derived parameter expressions (param-only)
    resolved_params = ParameterDecl[]
    for p in st.parameters
        if p.derived_expr !== nothing
            rex = _resolve_symexpr(p.derived_expr, var_set, shock_set, param_set, info_set;
                                   timeless=true, params_only=true, ctx="derived parameter `:$(p.name)`")
            push!(resolved_params, ParameterDecl(p.name, p.value; bounds=p.bounds,
                                                 derived_expr=rex, role=p.role,
                                                 description=p.description))
        else
            push!(resolved_params, p)
        end
    end
    st.parameters = resolved_params

    # Resolve InformationDecl parameter bindings & discount
    resolved_info = InformationDecl[]
    for inf in st.information
        rb = Pair{Symbol,SymExpr}[
            k => _resolve_symexpr(v, var_set, shock_set, param_set, info_set;
                                  timeless=true, params_only=true, ctx="information `:$(inf.name)`")
            for (k, v) in inf.param_bindings
        ]
        rdisc = inf.discount === nothing ? nothing :
                _resolve_symexpr(inf.discount, var_set, shock_set, param_set, info_set;
                                 timeless=true, params_only=true, ctx="information `:$(inf.name)` discount")
        rblks = Pair{Symbol,SymExpr}[
            k => _resolve_symexpr(v, var_set, shock_set, param_set, info_set;
                                  timeless=false, params_only=false, ctx="information `:$(inf.name)` block `:$k`")
            for (k, v) in inf.blocks
        ]
        push!(resolved_info, InformationDecl(inf.name, inf.kind, inf.structure, rb,
                                             inf.noise, rdisc, rblks))
    end
    st.information = resolved_info

    # Resolve equations
    resolved_eqs = EquationIR[]
    for eq in eqs
        ctx = "equation `:$(eq.label)`"
        rlhs = _resolve_symexpr(eq.lhs, var_set, shock_set, param_set, info_set; ctx=ctx)
        rrhs = _resolve_symexpr(eq.rhs, var_set, shock_set, param_set, info_set; ctx=ctx)
        rreg = Pair{Symbol,Tuple{SymExpr,SymExpr}}[
            rname => (
                _resolve_symexpr(pair[1], var_set, shock_set, param_set, info_set; ctx="$ctx regime `:$rname`"),
                _resolve_symexpr(pair[2], var_set, shock_set, param_set, info_set; ctx="$ctx regime `:$rname`"),
            )
            for (rname, pair) in eq.regimes
        ]
        push!(resolved_eqs, EquationIR(eq.label, rlhs, rrhs; defines=eq.defines,
                                       auxiliary=eq.auxiliary, regimes=rreg))
    end
    st.equations = resolved_eqs

    # Resolve constraints
    resolved_cons = ConstraintIR[]
    for c in st.constraints
        ctx = "constraint `:$(c.label)`"
        rlhs = _resolve_symexpr(c.lhs, var_set, shock_set, param_set, info_set; ctx=ctx)
        rrhs = _resolve_symexpr(c.rhs, var_set, shock_set, param_set, info_set; ctx=ctx)
        push!(resolved_cons, ConstraintIR(c.label, c.kind, rlhs, c.op, rrhs; target_eq=c.target_eq))
    end
    st.constraints = resolved_cons

    # Resolve analytical steady-state overrides (timeless context)
    resolved_ss = Pair{Symbol,SymExpr}[]
    for (vname, expr) in st.steady_state_exprs
        vname in var_set || throw(SpecificationError(
            "Steady-state override targets undeclared variable `:$vname`.";
            context="ScopePortCheckPass"))
        rex = _resolve_symexpr(expr, var_set, shock_set, param_set, info_set;
                               timeless=true, ctx="steady_state `:$vname`")
        push!(resolved_ss, vname => rex)
    end
    st.steady_state_exprs = resolved_ss

    # Resolve calibration targets (timeless context)
    resolved_cals = CalibrationTargetIR[]
    for cal in st.calibrations
        cal.param in param_set || throw(SpecificationError(
            "Calibration target references undeclared parameter `:$(cal.param)`.";
            context="ScopePortCheckPass"))
        rex = _resolve_symexpr(cal.expr, var_set, shock_set, param_set, info_set;
                               timeless=true, ctx="calibration target `:$(cal.param)`")
        push!(resolved_cals, CalibrationTargetIR(rex, cal.param))
    end
    st.calibrations = resolved_cals

    # Resolve @optimize block if present
    if st.optimize !== nothing
        opt = st.optimize
        for ch in opt.choices
            ch in var_set || throw(SpecificationError(
                "@optimize choice `:$ch` is not a declared variable.";
                context="ScopePortCheckPass"))
        end
        if opt.info !== nothing && opt.info !== :full && !(opt.info in info_set)
            throw(SpecificationError(
                "@optimize references unknown information channel `:$(opt.info)`.";
                context="ScopePortCheckPass"))
        end
        rdisc = _resolve_symexpr(opt.discount, var_set, shock_set, param_set, info_set;
                                 ctx="@optimize discount")
        rflow = _resolve_symexpr(opt.flow, var_set, shock_set, param_set, info_set;
                                 ctx="@optimize flow")
        ropt_cons = ConstraintIR[
            ConstraintIR(
                c.label, c.kind,
                _resolve_symexpr(c.lhs, var_set, shock_set, param_set, info_set; ctx="@optimize constraint `:$(c.label)`"),
                c.op,
                _resolve_symexpr(c.rhs, var_set, shock_set, param_set, info_set; ctx="@optimize constraint `:$(c.label)`");
                target_eq=c.target_eq,
            )
            for c in opt.constraints
        ]
        rrec = if opt.recursive === nothing
            nothing
        else
            ez = opt.recursive
            ez_d = _resolve_symexpr(ez.discount, var_set, shock_set, param_set, info_set;
                                    timeless=true, params_only=true, ctx="@optimize recursive discount")
            ez_g = _resolve_symexpr(ez.risk_aversion, var_set, shock_set, param_set, info_set;
                                    timeless=true, params_only=true, ctx="@optimize recursive gamma")
            ez_p = _resolve_symexpr(ez.ies, var_set, shock_set, param_set, info_set;
                                    timeless=true, params_only=true, ctx="@optimize recursive psi")
            EpsteinZinIR(ez_d, ez_g, ez_p, ez.value_var, ez.ce_var)
        end
        st.optimize = OptimizeIR(rdisc, rflow, opt.choices, ropt_cons; info=opt.info, recursive=rrec)
    end

    st.original_endog = Symbol[v.name for v in st.variables if !v.auxiliary]
    return st
end

function run_pass(::OptimizeFOCPass, st::_CompileState)
    st.optimize === nothing && return st
    existing = Set{Symbol}(eq.label for eq in st.equations)
    existing_vars = Set{Symbol}(v.name for v in st.variables)
    res = _derive_optimize_focs(st.optimize, existing, existing_vars)
    append!(st.variables, res.aux_vars)
    for v in res.aux_vars
        if !v.auxiliary && !(v.name in st.original_endog)
            push!(st.original_endog, v.name)
        end
    end
    append!(st.equations, res.new_eqs)
    append!(st.constraints, res.forwarded_cons)
    append!(st.foc_labels, res.foc_labels)
    return st
end

# =============================================================================
# Pass 2: ExpectationLiftPass
# =============================================================================

function _has_lead(se::SymExpr)::Bool
    if se.kind === :var
        return (se.val::Tuple{Symbol,Int})[2] > 0
    elseif se.kind === :call || se.kind === :expect
        return any(_has_lead, se.args)
    end
    return false
end

function _has_expect(se::SymExpr)::Bool
    se.kind === :expect && return true
    se.kind === :call && return any(_has_expect, se.args)
    return false
end

function _lower_expectations_expr!(
    se::SymExpr,
    linear_ctx::Bool,
    info_map::Dict{Symbol,InformationDecl},
    aux_vars::Vector{VariableDecl},
    aux_eqs::Vector{EquationIR},
    exp_aux::Vector{Tuple{Symbol,ExpectationNode,SymExpr}},
    counter::Base.RefValue{Int},
)::SymExpr
    k = se.kind
    if k === :call
        op = se.val::Symbol
        nargs = length(se.args)
        # Overflow-free log-normalized certainty-equivalent lowering for 𝔼[X^p]^(1/p)
        if op === :^ && nargs == 2 && se.args[1].kind === :expect
            exp_node = se.args[1].val::ExpectationNode
            inner = se.args[1].args[1]
            inv_p = se.args[2]
            if exp_node.info === :full && exp_node.vintage == 0 &&
               inner.kind === :call && inner.val === :^ && length(inner.args) == 2
                X_raw = inner.args[1]
                p_se = inner.args[2]
                inv_p_s = _simplify_sym(inv_p)
                p_s = _simplify_sym(p_se)
                is_recip = (inv_p_s == _simplify_sym(sym_call(:/, sym_const(1.0), p_s))) ||
                           (inv_p_s == _simplify_sym(sym_call(:^, p_s, sym_const(-1.0)))) ||
                           (p_s == _simplify_sym(sym_call(:/, sym_const(1.0), inv_p_s))) ||
                           _is_one_const(_simplify_sym(sym_call(:*, p_s, inv_p_s))) ||
                           (p_s.kind === :const && inv_p_s.kind === :const &&
                            abs((p_s.val::Float64) * (inv_p_s.val::Float64) - 1.0) < 1e-12)
                if is_recip && _has_lead(X_raw)
                    X_t = _lower_expectations_expr!(X_raw, false, info_map, aux_vars, aux_eqs, exp_aux, counter)
                    counter[] += 1
                    idx = counter[]
                    aux_name = Symbol("__ez_lce_", idx)
                    push!(aux_vars, VariableDecl(aux_name; auxiliary=true))
                    ce_rhs = sym_call(:expm1_div,
                                      sym_call(:-, sym_call(:log, X_t), sym_var(aux_name, 0)),
                                      p_se)
                    push!(aux_eqs, EquationIR(Symbol("__eq_", aux_name),
                                              sym_const(0.0), ce_rhs;
                                              defines=aux_name, auxiliary=true))
                    push!(exp_aux, (aux_name, exp_node, X_t))
                    return sym_call(:exp, sym_var(aux_name, 0))
                end
            end
        end
        if op === :+ || op === :-
            new_args = SymExpr[
                _lower_expectations_expr!(a, linear_ctx, info_map, aux_vars, aux_eqs, exp_aux, counter)
                for a in se.args
            ]
            return sym_call(op, new_args)
        elseif op === :* && nargs == 2
            a, b = se.args[1], se.args[2]
            a_fwd = _has_lead(a) || _has_expect(a)
            b_fwd = _has_lead(b) || _has_expect(b)
            # Linear scaling by a predetermined/predetermined-only multiplier preserves linear_ctx
            la = linear_ctx && !b_fwd
            lb = linear_ctx && !a_fwd
            na = _lower_expectations_expr!(a, la, info_map, aux_vars, aux_eqs, exp_aux, counter)
            nb = _lower_expectations_expr!(b, lb, info_map, aux_vars, aux_eqs, exp_aux, counter)
            return sym_call(:*, na, nb)
        elseif op === :/ && nargs == 2
            a, b = se.args[1], se.args[2]
            b_fwd = _has_lead(b) || _has_expect(b)
            la = linear_ctx && !b_fwd
            na = _lower_expectations_expr!(a, la, info_map, aux_vars, aux_eqs, exp_aux, counter)
            nb = _lower_expectations_expr!(b, false, info_map, aux_vars, aux_eqs, exp_aux, counter)
            return sym_call(:/, na, nb)
        else
            # Nonlinear operator: any nested 𝔼[...] inside must be lifted
            new_args = SymExpr[
                _lower_expectations_expr!(a, false, info_map, aux_vars, aux_eqs, exp_aux, counter)
                for a in se.args
            ]
            return sym_call(op, new_args)
        end
    elseif k === :expect
        node = se.val::ExpectationNode
        # Lower any nested expectations inside `inner` first
        inner_t = _lower_expectations_expr!(se.args[1], true, info_map, aux_vars, aux_eqs, exp_aux, counter)

        if node.info === :full && node.vintage == 0
            # Linear outer FIRE 𝔼[...] is implicit; nonlinear nested 𝔼[...] with leads is lifted
            if linear_ctx || !_has_lead(inner_t)
                return inner_t
            end
            counter[] += 1
            idx = counter[]
            aux_name = Symbol("__exp_lift_", idx)
            push!(aux_vars, VariableDecl(aux_name; auxiliary=true))
            push!(aux_eqs, EquationIR(Symbol("__eq_exp_lift_", idx),
                                      sym_var(aux_name, 0), inner_t;
                                      defines=aux_name, auxiliary=true))
            push!(exp_aux, (aux_name, node, inner_t))
            return sym_var(aux_name, 0)
        elseif node.info === :full && node.vintage < 0
            # Lagged FIRE expectation 𝔼[inner | t - lag] via Law of Iterated Expectations
            lag = -node.vintage
            counter[] += 1
            idx = counter[]
            stem = Symbol("__exp_lag_", idx)
            prev_name = Symbol(stem, "_1")
            push!(aux_vars, VariableDecl(prev_name; auxiliary=true))
            shifted = _shift_symexpr(inner_t, 1; zero_future_shocks=true)
            push!(aux_eqs, EquationIR(Symbol("__eq_", prev_name),
                                      sym_var(prev_name, 0), shifted;
                                      defines=prev_name, auxiliary=true))
            for j in 2:lag
                cur_name = Symbol(stem, "_", j)
                push!(aux_vars, VariableDecl(cur_name; auxiliary=true))
                push!(aux_eqs, EquationIR(Symbol("__eq_", cur_name),
                                          sym_var(cur_name, 0), sym_var(prev_name, 1);
                                          defines=cur_name, auxiliary=true))
                prev_name = cur_name
            end
            push!(exp_aux, (prev_name, node, inner_t))
            return sym_var(prev_name, -lag)
        else
            # Non-FIRE information-channel expectation 𝔼[inner | :info, ...]
            decl = info_map[node.info]
            eff_mode = node.mode === :default ?
                       (decl.noise === :idiosyncratic ? :consensus : :default) : node.mode
            eff_node = ExpectationNode(node.info, node.vintage, eff_mode)
            counter[] += 1
            idx = counter[]
            if node.vintage == 0
                aux_name = Symbol("__info_exp_", node.info, "_", idx)
                push!(aux_vars, VariableDecl(aux_name; auxiliary=true))
                push!(aux_eqs, EquationIR(Symbol("__eq_", aux_name),
                                          sym_var(aux_name, 0), inner_t;
                                          defines=aux_name, auxiliary=true))
                push!(exp_aux, (aux_name, eff_node, inner_t))
                return sym_var(aux_name, 0)
            else
                lag = -node.vintage
                stem = Symbol("__info_exp_", node.info, "_", idx)
                prev_name = Symbol(stem, "_1")
                push!(aux_vars, VariableDecl(prev_name; auxiliary=true))
                shifted = _shift_symexpr(inner_t, 1; zero_future_shocks=true)
                push!(aux_eqs, EquationIR(Symbol("__eq_", prev_name),
                                          sym_var(prev_name, 0), shifted;
                                          defines=prev_name, auxiliary=true))
                for j in 2:lag
                    cur_name = Symbol(stem, "_", j)
                    push!(aux_vars, VariableDecl(cur_name; auxiliary=true))
                    push!(aux_eqs, EquationIR(Symbol("__eq_", cur_name),
                                              sym_var(cur_name, 0), sym_var(prev_name, 1);
                                              defines=cur_name, auxiliary=true))
                    prev_name = cur_name
                end
                push!(exp_aux, (prev_name, eff_node, inner_t))
                return sym_var(prev_name, -lag)
            end
        end
    end
    return se
end

function run_pass(::ExpectationLiftPass, st::_CompileState)
    info_map = Dict{Symbol,InformationDecl}(inf.name => inf for inf in st.information)
    aux_vars = VariableDecl[]
    aux_eqs = EquationIR[]
    counter = Ref(0)

    new_eqs = EquationIR[]
    for eq in st.equations
        nlhs = _lower_expectations_expr!(eq.lhs, true, info_map, aux_vars, aux_eqs,
                                         st.expectation_aux, counter)
        nrhs = _lower_expectations_expr!(eq.rhs, true, info_map, aux_vars, aux_eqs,
                                         st.expectation_aux, counter)
        nreg = Pair{Symbol,Tuple{SymExpr,SymExpr}}[
            rname => (
                _lower_expectations_expr!(pair[1], true, info_map, aux_vars, aux_eqs, st.expectation_aux, counter),
                _lower_expectations_expr!(pair[2], true, info_map, aux_vars, aux_eqs, st.expectation_aux, counter),
            )
            for (rname, pair) in eq.regimes
        ]
        push!(new_eqs, EquationIR(eq.label, nlhs, nrhs; defines=eq.defines,
                                  auxiliary=eq.auxiliary, regimes=nreg))
    end
    append!(st.variables, aux_vars)
    st.equations = vcat(new_eqs, aux_eqs)
    return st
end

# =============================================================================
# Pass 3: LogScaleTransformPass
# =============================================================================

function _apply_log_scale(se::SymExpr, log_vars::Set{Symbol})::SymExpr
    k = se.kind
    if k === :var
        name, offset = se.val::Tuple{Symbol,Int}
        return name in log_vars ? sym_call(:exp, se) : se
    elseif k === :call
        return sym_call(se.val::Symbol, SymExpr[_apply_log_scale(a, log_vars) for a in se.args])
    elseif k === :expect
        return sym_expect(_apply_log_scale(se.args[1], log_vars), se.val::ExpectationNode)
    end
    return se
end

function run_pass(::LogScaleTransformPass, st::_CompileState)
    log_vars = Set{Symbol}(v.name for v in st.variables if v.scale === :log)
    isempty(log_vars) && return st

    st.equations = EquationIR[
        EquationIR(
            eq.label,
            _apply_log_scale(eq.lhs, log_vars),
            _apply_log_scale(eq.rhs, log_vars);
            defines=eq.defines,
            auxiliary=eq.auxiliary,
            regimes=Pair{Symbol,Tuple{SymExpr,SymExpr}}[
                rn => (_apply_log_scale(p[1], log_vars), _apply_log_scale(p[2], log_vars))
                for (rn, p) in eq.regimes
            ],
        )
        for eq in st.equations
    ]
    st.constraints = ConstraintIR[
        ConstraintIR(c.label, c.kind, _apply_log_scale(c.lhs, log_vars), c.op,
                     _apply_log_scale(c.rhs, log_vars); target_eq=c.target_eq)
        for c in st.constraints
    ]
    st.calibrations = CalibrationTargetIR[
        CalibrationTargetIR(_apply_log_scale(cal.expr, log_vars), cal.param)
        for cal in st.calibrations
    ]
    return st
end

# =============================================================================
# Pass 4: CanonicalLagLeadPass (Deterministic Declaration-Order Augmentation)
# =============================================================================

function _scan_symexpr_offsets!(
    se::SymExpr,
    var_idx::Dict{Symbol,Int},
    shock_idx::Dict{Symbol,Int},
    var_max_lag::Vector{Int},
    var_max_lead::Vector{Int},
    shock_max_lag::Vector{Int},
)
    k = se.kind
    if k === :var
        name, offset = se.val::Tuple{Symbol,Int}
        i = var_idx[name]
        if offset < 0
            var_max_lag[i] = max(var_max_lag[i], -offset)
        elseif offset > 0
            var_max_lead[i] = max(var_max_lead[i], offset)
        end
    elseif k === :shock
        name, offset = se.val::Tuple{Symbol,Int}
        if offset < 0
            j = shock_idx[name]
            shock_max_lag[j] = max(shock_max_lag[j], -offset)
        end
    elseif k === :call || k === :expect
        for a in se.args
            _scan_symexpr_offsets!(a, var_idx, shock_idx, var_max_lag, var_max_lead, shock_max_lag)
        end
    end
    return nothing
end

function _sub_lag_lead(
    se::SymExpr,
    var_sub::Dict{Tuple{Symbol,Int},Tuple{Symbol,Int}},
    shock_sub::Dict{Tuple{Symbol,Int},Tuple{Symbol,Int}},
)::SymExpr
    k = se.kind
    if k === :var
        key = se.val::Tuple{Symbol,Int}
        repl = get(var_sub, key, nothing)
        return repl === nothing ? se : sym_var(repl[1], repl[2])
    elseif k === :shock
        key = se.val::Tuple{Symbol,Int}
        repl = get(shock_sub, key, nothing)
        return repl === nothing ? se : sym_var(repl[1], repl[2])
    elseif k === :call
        return sym_call(se.val::Symbol, SymExpr[_sub_lag_lead(a, var_sub, shock_sub) for a in se.args])
    elseif k === :expect
        return sym_expect(_sub_lag_lead(se.args[1], var_sub, shock_sub), se.val::ExpectationNode)
    end
    return se
end

function run_pass(::CanonicalLagLeadPass, st::_CompileState)
    nv = length(st.variables)
    ns = length(st.shocks)
    var_idx = Dict{Symbol,Int}(st.variables[i].name => i for i in 1:nv)
    shock_idx = Dict{Symbol,Int}(st.shocks[j].name => j for j in 1:ns)
    var_max_lag = zeros(Int, nv)
    var_max_lead = zeros(Int, nv)
    shock_max_lag = zeros(Int, ns)

    for eq in st.equations
        _scan_symexpr_offsets!(eq.lhs, var_idx, shock_idx, var_max_lag, var_max_lead, shock_max_lag)
        _scan_symexpr_offsets!(eq.rhs, var_idx, shock_idx, var_max_lag, var_max_lead, shock_max_lag)
        for (_, pair) in eq.regimes
            _scan_symexpr_offsets!(pair[1], var_idx, shock_idx, var_max_lag, var_max_lead, shock_max_lag)
            _scan_symexpr_offsets!(pair[2], var_idx, shock_idx, var_max_lag, var_max_lead, shock_max_lag)
        end
    end

    st.max_lag = max(isempty(var_max_lag) ? 0 : maximum(var_max_lag),
                     isempty(shock_max_lag) ? 0 : maximum(shock_max_lag))
    st.max_lead = isempty(var_max_lead) ? 0 : maximum(var_max_lead)

    aux_vars = VariableDecl[]
    aux_eqs = EquationIR[]
    var_sub = Dict{Tuple{Symbol,Int},Tuple{Symbol,Int}}()
    shock_sub = Dict{Tuple{Symbol,Int},Tuple{Symbol,Int}}()

    # Strictly iterate in declared variable order (NEVER over an unordered Dict)
    for i in 1:nv
        vname = st.variables[i].name
        mlag = var_max_lag[i]
        if mlag > 1
            for j in 1:(mlag - 1)
                aname = Symbol("__lag_", vname, "_", j)
                push!(aux_vars, VariableDecl(aname; auxiliary=true))
                rhs = j == 1 ? sym_var(vname, -1) : sym_var(Symbol("__lag_", vname, "_", j - 1), -1)
                push!(aux_eqs, EquationIR(Symbol("__eq_", aname), sym_var(aname, 0), rhs;
                                          defines=aname, auxiliary=true))
                var_sub[(vname, -(j + 1))] = (aname, -1)
            end
        end
        mlead = var_max_lead[i]
        if mlead > 1
            for j in 1:(mlead - 1)
                aname = Symbol("__lead_", vname, "_", j)
                push!(aux_vars, VariableDecl(aname; auxiliary=true))
                rhs = j == 1 ? sym_var(vname, 1) : sym_var(Symbol("__lead_", vname, "_", j - 1), 1)
                push!(aux_eqs, EquationIR(Symbol("__eq_", aname), sym_var(aname, 0), rhs;
                                          defines=aname, auxiliary=true))
                var_sub[(vname, j + 1)] = (aname, 1)
            end
        end
    end

    # Strictly iterate in declared shock order for news shocks ε[t-k]
    for j in 1:ns
        sname = st.shocks[j].name
        mlag = shock_max_lag[j]
        if mlag > 0
            for k in 1:mlag
                aname = Symbol("__news_", sname, "_", k)
                push!(aux_vars, VariableDecl(aname; auxiliary=true))
                rhs = k == 1 ? sym_shock(sname, 0) : sym_var(Symbol("__news_", sname, "_", k - 1), -1)
                push!(aux_eqs, EquationIR(Symbol("__eq_", aname), sym_var(aname, 0), rhs;
                                          defines=aname, auxiliary=true))
                shock_sub[(sname, -k)] = (aname, -1)
            end
        end
    end

    if !isempty(var_sub) || !isempty(shock_sub)
        st.equations = EquationIR[
            EquationIR(
                eq.label,
                _sub_lag_lead(eq.lhs, var_sub, shock_sub),
                _sub_lag_lead(eq.rhs, var_sub, shock_sub);
                defines=eq.defines,
                auxiliary=eq.auxiliary,
                regimes=Pair{Symbol,Tuple{SymExpr,SymExpr}}[
                    rn => (_sub_lag_lead(p[1], var_sub, shock_sub), _sub_lag_lead(p[2], var_sub, shock_sub))
                    for (rn, p) in eq.regimes
                ],
            )
            for eq in st.equations
        ]
        append!(st.variables, aux_vars)
        append!(st.equations, aux_eqs)
    end
    return st
end

# =============================================================================
# Pass 5: DependencyAndSparsityPass (Derived DAG, Sparsity, Tarjan SCC, Partition)
# =============================================================================

function _collect_params!(out::Set{Symbol}, se::SymExpr)
    if se.kind === :param
        push!(out, se.val::Symbol)
    elseif se.kind === :call || se.kind === :expect
        for a in se.args
            _collect_params!(out, a)
        end
    end
    return out
end

function _expand_to_free(
    syms::Set{Symbol},
    free_set::Set{Symbol},
    derived_free_deps::Dict{Symbol,Set{Symbol}},
)::Set{Symbol}
    res = Set{Symbol}()
    for s in syms
        if s in free_set
            push!(res, s)
        elseif haskey(derived_free_deps, s)
            union!(res, derived_free_deps[s])
        end
    end
    return res
end

function _collapse_to_ss(se::SymExpr)::SymExpr
    k = se.kind
    if k === :var
        return sym_var((se.val::Tuple{Symbol,Int})[1], 0)
    elseif k === :shock
        return sym_const(0.0)
    elseif k === :call
        return _simplify_sym(sym_call(se.val::Symbol, SymExpr[_collapse_to_ss(a) for a in se.args]))
    elseif k === :expect
        return _collapse_to_ss(se.args[1])
    end
    return se
end

function _collapse_zero_shocks(se::SymExpr)::SymExpr
    k = se.kind
    if k === :shock
        return sym_const(0.0)
    elseif k === :call
        return _simplify_sym(sym_call(se.val::Symbol, SymExpr[_collapse_zero_shocks(a) for a in se.args]))
    elseif k === :expect
        return _collapse_zero_shocks(se.args[1])
    end
    return se
end

function _mark_sparsity!(
    se::SymExpr,
    eq_i::Int,
    endog_idx::Dict{Symbol,Int},
    exog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
    S_lag::BitMatrix,
    S_cur::BitMatrix,
    S_lead::BitMatrix,
    S_shock::BitMatrix,
    S_param::BitMatrix,
)
    k = se.kind
    if k === :var
        name, off = se.val::Tuple{Symbol,Int}
        j = endog_idx[name]
        if off == -1
            S_lag[eq_i, j] = true
        elseif off == 0
            S_cur[eq_i, j] = true
        elseif off == 1
            S_lead[eq_i, j] = true
        end
    elseif k === :shock
        name, _ = se.val::Tuple{Symbol,Int}
        S_shock[eq_i, exog_idx[name]] = true
    elseif k === :param
        S_param[eq_i, param_idx[se.val::Symbol]] = true
    elseif k === :call || k === :expect
        for a in se.args
            _mark_sparsity!(a, eq_i, endog_idx, exog_idx, param_idx,
                            S_lag, S_cur, S_lead, S_shock, S_param)
        end
    end
    return nothing
end

# Deterministic Kuhn augmenting-path matching for square bipartite incidence S_ss (eq × var)
function _bipartite_match(S::BitMatrix)::Vector{Int}
    n, m = size(S)
    n == m || return zeros(Int, m)
    match_var = zeros(Int, n)  # match_var[v] = eq assigned to variable v
    function dfs(eq::Int, visited::Vector{Bool})::Bool
        for v in 1:n
            if S[eq, v] && !visited[v]
                visited[v] = true
                if match_var[v] == 0 || dfs(match_var[v], visited)
                    match_var[v] = eq
                    return true
                end
            end
        end
        return false
    end
    for eq in 1:n
        visited = fill(false, n)
        dfs(eq, visited)
    end
    return match_var
end

# Tarjan's SCC emitting components in reverse topological (bottom-up solve) order
function _tarjan_scc_blocks(S_ss::BitMatrix)::Vector{Vector{Int}}
    n_eq, n_var = size(S_ss)
    n_var == 0 && return Vector{Int}[]
    if n_eq != n_var
        return Vector{Int}[collect(1:n_var)]
    end
    match_var = _bipartite_match(S_ss)
    if any(==(0), match_var)
        return Vector{Int}[collect(1:n_var)]
    end

    # Directed dependency edges: v -> u means variable v's matched equation uses variable u
    deps = [Int[] for _ in 1:n_var]
    for v in 1:n_var
        eq = match_var[v]
        for u in 1:n_var
            if u != v && S_ss[eq, u]
                push!(deps[v], u)
            end
        end
    end

    index_counter = Ref(0)
    indices = zeros(Int, n_var)
    lowlink = zeros(Int, n_var)
    on_stack = fill(false, n_var)
    stack = Int[]
    sccs = Vector{Int}[]

    function strongconnect(v::Int)
        index_counter[] += 1
        indices[v] = index_counter[]
        lowlink[v] = index_counter[]
        push!(stack, v)
        on_stack[v] = true

        for w in deps[v]
            if indices[w] == 0
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elseif on_stack[w]
                lowlink[v] = min(lowlink[v], indices[w])
            end
        end

        if lowlink[v] == indices[v]
            comp = Int[]
            while true
                w = pop!(stack)
                on_stack[w] = false
                push!(comp, w)
                w == v && break
            end
            sort!(comp)
            push!(sccs, comp)
        end
    end

    for v in 1:n_var
        if indices[v] == 0
            strongconnect(v)
        end
    end
    return sccs
end

function run_pass(::DependencyAndSparsityPass, st::_CompileState)
    free_decls = ParameterDecl[p for p in st.parameters if p.derived_expr === nothing]
    derived_decls = ParameterDecl[p for p in st.parameters if p.derived_expr !== nothing]
    free_names = Symbol[p.name for p in free_decls]
    free_set = Set{Symbol}(free_names)

    # Topological sort of derived `:=` parameters
    nd = length(derived_decls)
    d_idx = Dict{Symbol,Int}(derived_decls[i].name => i for i in 1:nd)
    adj = [Int[] for _ in 1:nd]
    indeg = zeros(Int, nd)
    raw_d_deps = Vector{Set{Symbol}}(undef, nd)
    for i in 1:nd
        deps = _collect_params!(Set{Symbol}(), derived_decls[i].derived_expr::SymExpr)
        raw_d_deps[i] = deps
        for dep in deps
            j = get(d_idx, dep, 0)
            if j != 0
                if j == i
                    throw(SpecificationError(
                        "Derived parameter `:$(derived_decls[i].name)` depends on itself.";
                        context="DependencyAndSparsityPass"))
                end
                push!(adj[j], i)
                indeg[i] += 1
            end
        end
    end

    ready = Int[i for i in 1:nd if indeg[i] == 0]
    d_order_idx = Int[]
    while !isempty(ready)
        u = popfirst!(ready)
        push!(d_order_idx, u)
        for v in adj[u]
            indeg[v] -= 1
            if indeg[v] == 0
                pos = searchsortedfirst(ready, v)
                insert!(ready, pos, v)
            end
        end
    end
    if length(d_order_idx) != nd
        cyc = [derived_decls[i].name for i in 1:nd if indeg[i] > 0]
        throw(SpecificationError(
            "Cyclic derived parameter definitions involving: $(join(string.(cyc), ", ")).";
            context="DependencyAndSparsityPass"))
    end

    derived_order = Symbol[derived_decls[i].name for i in d_order_idx]
    derived_exprs = Pair{Symbol,SymExpr}[
        derived_decls[i].name => (derived_decls[i].derived_expr::SymExpr) for i in d_order_idx
    ]
    all_params = vcat(free_names, derived_order)
    param_index = Dict{Symbol,Int}(all_params[i] => i for i in eachindex(all_params))

    # Transitive free-parameter dependencies of each derived parameter
    derived_free_deps = Dict{Symbol,Set{Symbol}}()
    for i in d_order_idx
        dname = derived_decls[i].name
        fset = Set{Symbol}()
        for dep in raw_d_deps[i]
            if dep in free_set
                push!(fset, dep)
            elseif haskey(derived_free_deps, dep)
                union!(fset, derived_free_deps[dep])
            end
        end
        derived_free_deps[dname] = fset
    end

    # Compile derived-parameter TapeKernel and compute default param_values
    n_free = length(free_names)
    derived_targets = Int[n_free + k for k in 1:nd]
    d_kernel = compile_tape(
        SymExpr[p.second for p in derived_exprs],
        Dict{Symbol,Int}(),
        Dict{Symbol,Int}(),
        param_index;
        n_endog=0,
        n_exog=0,
        n_params=length(all_params),
        enable_cse=false,
    )
    pvals = Vector{Float64}(undef, length(all_params))
    for i in 1:n_free
        pvals[i] = free_decls[i].value
    end
    for k in 1:nd
        pvals[n_free + k] = NaN
    end
    if nd > 0
        _eval_derived_tape!(pvals, d_kernel, derived_targets)
    end

    # Static sparsity extraction
    n_eq = length(st.equations)
    n_endog = length(st.variables)
    n_exog = length(st.shocks)
    n_all_p = length(all_params)
    endog_idx = Dict{Symbol,Int}(st.variables[i].name => i for i in 1:n_endog)
    exog_idx = Dict{Symbol,Int}(st.shocks[i].name => i for i in 1:n_exog)

    S_lag = falses(n_eq, n_endog)
    S_cur = falses(n_eq, n_endog)
    S_lead = falses(n_eq, n_endog)
    S_shock = falses(n_eq, n_exog)
    S_param = falses(n_eq, n_all_p)

    for (i, eq) in enumerate(st.equations)
        _mark_sparsity!(residual_expr(eq), i, endog_idx, exog_idx, param_index,
                        S_lag, S_cur, S_lead, S_shock, S_param)
        # Propagate transitive derived-param dependencies to free columns
        for dname in derived_order
            dcol = param_index[dname]
            if S_param[i, dcol]
                for fdep in derived_free_deps[dname]
                    S_param[i, param_index[fdep]] = true
                end
            end
        end
    end
    S_ss = S_lag .| S_cur .| S_lead
    scc_blocks = _tarjan_scc_blocks(S_ss)

    # Parameter partition (θ_ss | θ_dyn | θ_shock | θ_obs)
    info_raw = Set{Symbol}()
    for inf in st.information
        for (_, expr) in inf.param_bindings
            _collect_params!(info_raw, expr)
        end
        inf.discount !== nothing && _collect_params!(info_raw, inf.discount)
        for (_, expr) in inf.blocks
            _collect_params!(info_raw, expr)
        end
    end
    info_free = _expand_to_free(info_raw, free_set, derived_free_deps)

    shock_decl_raw = Set{Symbol}()
    for sh in st.shocks
        sh.std_param !== nothing && push!(shock_decl_raw, sh.std_param)
    end
    for (_, _, val) in st.shock_correlations
        val isa SymExpr && _collect_params!(shock_decl_raw, val)
    end
    shock_decl_free = _expand_to_free(shock_decl_raw, free_set, derived_free_deps)

    calib_raw = Set{Symbol}()
    for cal in st.calibrations
        _collect_params!(calib_raw, cal.expr)
        push!(calib_raw, cal.param)
    end
    calib_free = _expand_to_free(calib_raw, free_set, derived_free_deps)

    # Check if complete analytical steady state covers all original endogenous variables
    ss_override_vars = Set{Symbol}(p.first for p in st.steady_state_exprs)
    has_complete_ss = !isempty(st.original_endog) &&
                      all(v -> v in ss_override_vars, st.original_endog)

    ss_raw = Set{Symbol}()
    if has_complete_ss
        for (_, expr) in st.steady_state_exprs
            _collect_params!(ss_raw, expr)
        end
    else
        for eq in st.equations
            _collect_params!(ss_raw, _collapse_to_ss(residual_expr(eq)))
        end
    end
    ss_free = setdiff(union(_expand_to_free(ss_raw, free_set, derived_free_deps), calib_free),
                      info_free)

    eq_all_raw = Set{Symbol}()
    eq_noshock_raw = Set{Symbol}()
    for eq in st.equations
        rex = residual_expr(eq)
        _collect_params!(eq_all_raw, rex)
        _collect_params!(eq_noshock_raw, _collapse_zero_shocks(rex))
    end
    eq_all_free = _expand_to_free(eq_all_raw, free_set, derived_free_deps)
    eq_noshock_free = _expand_to_free(eq_noshock_raw, free_set, derived_free_deps)

    p_ss = Symbol[]
    p_dyn = Symbol[]
    p_shock = Symbol[]
    p_obs = Symbol[]
    for pname in free_names
        if pname in info_free
            push!(p_dyn, pname)
        elseif pname in ss_free
            push!(p_ss, pname)
        elseif pname in eq_noshock_free
            push!(p_dyn, pname)
        elseif (pname in shock_decl_free) || (pname in eq_all_free)
            push!(p_shock, pname)
        else
            push!(p_dyn, pname)
        end
    end

    st.partition = ParameterPartition(p_ss, p_dyn, p_shock, p_obs,
                                      derived_order, derived_exprs, free_names, all_params)
    st.sparsity = StructuralSparsity(S_lag, S_cur, S_lead, S_shock, S_param, S_ss, scc_blocks)
    st.param_values = pvals
    st.param_index = param_index
    st.derived_kernel = d_kernel
    st.derived_target_indices = derived_targets
    return st
end

# =============================================================================
# Top-Level compile(::EconomyIR) & Residual / AD Evaluation Helpers
# =============================================================================

function _compile_ss_override(
    st::_CompileState,
    endog_idx::Dict{Symbol,Int},
    param_idx::Dict{Symbol,Int},
)
    isempty(st.steady_state_exprs) && return nothing, Int[]
    # Topologically sort steady_state_exprs so e.g. Y = K^α can read K evaluated earlier
    nss = length(st.steady_state_exprs)
    vnames = Symbol[p.first for p in st.steady_state_exprs]
    v_pos = Dict{Symbol,Int}(vnames[i] => i for i in 1:nss)
    adj = [Int[] for _ in 1:nss]
    indeg = zeros(Int, nss)

    function collect_vars!(s::Set{Symbol}, se::SymExpr)
        if se.kind === :var
            push!(s, (se.val::Tuple{Symbol,Int})[1])
        elseif se.kind === :call || se.kind === :expect
            for a in se.args
                collect_vars!(s, a)
            end
        end
        return s
    end

    for i in 1:nss
        deps = collect_vars!(Set{Symbol}(), st.steady_state_exprs[i].second)
        for d in deps
            j = get(v_pos, d, 0)
            if j != 0 && j != i
                push!(adj[j], i)
                indeg[i] += 1
            end
        end
    end
    ready = Int[i for i in 1:nss if indeg[i] == 0]
    order = Int[]
    while !isempty(ready)
        u = popfirst!(ready)
        push!(order, u)
        for v in adj[u]
            indeg[v] -= 1
            if indeg[v] == 0
                pos = searchsortedfirst(ready, v)
                insert!(ready, pos, v)
            end
        end
    end
    if length(order) != nss
        order = collect(1:nss)
    end

    ordered_exprs = SymExpr[st.steady_state_exprs[i].second for i in order]
    target_var_idx = Int[endog_idx[st.steady_state_exprs[i].first] for i in order]
    k = compile_tape(
        ordered_exprs,
        endog_idx,
        Dict{Symbol,Int}(),
        param_idx;
        n_endog=length(endog_idx),
        n_exog=0,
        n_params=length(param_idx),
        enable_cse=false,
    )
    return k, target_var_idx
end

"""
    compile(ir::EconomyIR; passes=default_passes(ir)) -> CompiledEconomy{TapeKernel}
    compile(econ::Economy; passes=default_passes(econ.ir)) -> CompiledEconomy{TapeKernel}

Run the composable [`AbstractIRPass`](@ref) pipeline on `ir` (or `econ.ir`) and
lower the canonical equations into a deterministic, zero-`eval`,
`ForwardDiff.Dual`-compatible [`CompiledEconomy`](@ref)`{TapeKernel}`.

# Arguments
- `ir::EconomyIR` or `econ::Economy`: uncompiled structural economy representation.

# Keyword Arguments
- `passes::AbstractVector{<:AbstractIRPass}=default_passes(ir)`: ordered sequence of compiler passes to apply (defaults to `MacroEconometricModels.default_passes(ir)` / `default_passes(econ.ir)`).

# Returns
- `CompiledEconomy{TapeKernel}`: lowered economy with compiled bytecode residual kernel, sparsity metadata, and parameter partition.

# Throws
- `SpecificationError`: if scope/port checks, lag/lead canonicalization, or tape compilation fail.

# See Also
[`CompiledEconomy`](@ref), `MacroEconometricModels.default_passes`, [`Economy`](@ref), `MacroEconometricModels.TapeKernel`
"""
function compile(ir::EconomyIR; passes::AbstractVector{<:AbstractIRPass}=default_passes(ir))
    st = _init_compile_state(ir)
    for pass in passes
        run_pass(pass, st)
    end

    # Ensure DependencyAndSparsityPass populated metadata even for custom pass pipelines
    if st.partition === nothing || st.sparsity === nothing || st.derived_kernel === nothing
        run_pass(DependencyAndSparsityPass(), st)
    end

    endog = Symbol[v.name for v in st.variables]
    exog = Symbol[s.name for s in st.shocks]
    is_aux = Bool[v.auxiliary for v in st.variables]
    scale = Symbol[v.scale for v in st.variables if !v.auxiliary]
    endog_idx = Dict{Symbol,Int}(endog[i] => i for i in eachindex(endog))
    exog_idx = Dict{Symbol,Int}(exog[i] => i for i in eachindex(exog))

    sparsity = st.sparsity::StructuralSparsity
    fwd_indices = Int[j for j in eachindex(endog) if any(@view sparsity.S_lead[:, j])]

    res_exprs = SymExpr[residual_expr(eq) for eq in st.equations]
    kernel = compile_tape(
        res_exprs,
        endog_idx,
        exog_idx,
        st.param_index;
        n_endog=length(endog),
        n_exog=length(exog),
        n_params=length(st.param_index),
    )

    ss_k, ss_idx = _compile_ss_override(st, endog_idx, st.param_index)

    lowered_blk = BlockIR(
        st.name;
        parameters=st.parameters,
        variables=st.variables,
        shocks=st.shocks,
        information=st.information,
        equations=st.equations,
        constraints=st.constraints,
        steady_state_exprs=st.steady_state_exprs,
        calibrations=st.calibrations,
        optimize=st.optimize,
    )
    lowered_ir = EconomyIR(
        st.name;
        blocks=BlockIR[lowered_blk],
        agents=ir.agents,
        shock_correlations=st.shock_correlations,
        metadata=ir.metadata,
    )

    return CompiledEconomy{TapeKernel}(
        ir,
        lowered_ir,
        st.original_endog,
        endog,
        exog,
        is_aux,
        scale,
        fwd_indices,
        st.max_lag,
        st.max_lead,
        st.partition::ParameterPartition,
        sparsity,
        st.param_values,
        st.param_index,
        endog_idx,
        exog_idx,
        st.information,
        st.expectation_aux,
        kernel,
        st.derived_kernel::TapeKernel,
        st.derived_target_indices,
        ss_k,
        ss_idx,
        st.optimize,
        st.foc_labels,
        _SSPlanCache(),
    )
end

function _build_full_params(ce::CompiledEconomy, θ_in::AbstractVector)
    n_free = length(ce.partition.free_params)
    n_all = length(ce.partition.all_params)
    if length(θ_in) == n_all && n_all != n_free
        # Caller passed already-expanded θ_full directly
        return θ_in
    end
    length(θ_in) == n_free || throw(DimensionMismatch(
        "Expected free parameter vector of length $n_free (or full length $n_all), got $(length(θ_in))."))
    n_all == n_free && return θ_in
    T = float(eltype(θ_in))
    θ_full = Vector{T}(undef, n_all)
    @inbounds for i in 1:n_free
        θ_full[i] = T(θ_in[i])
    end
    _eval_derived_tape!(θ_full, ce.derived_kernel, ce.derived_target_indices)
    return θ_full
end

"""
    residual!(F, ce::CompiledEconomy, y_t, y_lag, y_lead, ε, θ_free=ce.param_values[1:length(ce.partition.free_params)]) -> F

Evaluate compiled economy residuals in-place, automatically expanding `:=`
derived parameters with full `ForwardDiff.Dual` propagation.
"""
function residual!(
    F::AbstractVector,
    ce::CompiledEconomy,
    y_t::AbstractVector,
    y_lag::AbstractVector,
    y_lead::AbstractVector,
    ε::AbstractVector,
    θ_in::AbstractVector=@view(ce.param_values[1:length(ce.partition.free_params)]),
)
    θ_full = _build_full_params(ce, θ_in)
    return residual!(F, ce.kernel, y_t, y_lag, y_lead, ε, θ_full)
end

"""
    residual(ce::CompiledEconomy, y_t, y_lag, y_lead, ε, θ_free=...) -> Vector

Allocating residual evaluation for [`CompiledEconomy`](@ref) promoting the
output element type across states, shocks, and parameters (including
`ForwardDiff.Dual`).
"""
function residual(
    ce::CompiledEconomy,
    y_t::AbstractVector,
    y_lag::AbstractVector,
    y_lead::AbstractVector,
    ε::AbstractVector,
    θ_in::AbstractVector=@view(ce.param_values[1:length(ce.partition.free_params)]),
)
    θ_full = _build_full_params(ce, θ_in)
    return residual(ce.kernel, y_t, y_lag, y_lead, ε, θ_full)
end

"""
    kernel_jacobians(ce::CompiledEconomy, y_ss, ε_ss=zeros(length(ce.exog)),
                     θ_free=ce.param_values[1:length(ce.partition.free_params)])

Compute exact `ForwardDiff` first-order Jacobians
`(J_lag, J_cur, J_lead, J_shock, J_param)` of the compiled economy residuals
with respect to `(y_{t-1}, y_t, y_{t+1}, ε_t, θ_free)` (including exact chain-rule
derivatives through `:=` derived parameters).
"""
function kernel_jacobians(
    ce::CompiledEconomy,
    y_ss::AbstractVector{<:Real},
    ε_ss::AbstractVector{<:Real}=zeros(float(eltype(y_ss)), length(ce.exog)),
    θ_free::AbstractVector{<:Real}=ce.param_values[1:length(ce.partition.free_params)],
)
    T = float(promote_type(eltype(y_ss), eltype(ε_ss), eltype(θ_free)))
    ny = length(ce.endog)
    ne = length(ce.exog)
    np = length(ce.partition.free_params)
    length(y_ss) == ny || throw(DimensionMismatch("kernel_jacobians: length(y_ss)=$(length(y_ss)) != $ny."))
    length(ε_ss) == ne || throw(DimensionMismatch("kernel_jacobians: length(ε_ss)=$(length(ε_ss)) != $ne."))
    length(θ_free) == np || throw(DimensionMismatch("kernel_jacobians: length(θ_free)=$(length(θ_free)) != $np."))

    y_vec = Vector{T}(y_ss)
    e_vec = Vector{T}(ε_ss)
    p_vec = Vector{T}(θ_free)
    z0 = vcat(y_vec, y_vec, y_vec, e_vec, p_vec)

    J_all = ForwardDiff.jacobian(z0) do z
        yl = @view z[1:ny]
        yc = @view z[(ny + 1):(2ny)]
        yf = @view z[(2ny + 1):(3ny)]
        ep = @view z[(3ny + 1):(3ny + ne)]
        th = @view z[(3ny + ne + 1):(3ny + ne + np)]
        residual(ce, yc, yl, yf, ep, th)
    end

    J_lag   = J_all[:, 1:ny]
    J_cur   = J_all[:, (ny + 1):(2ny)]
    J_lead  = J_all[:, (2ny + 1):(3ny)]
    J_shock = J_all[:, (3ny + 1):(3ny + ne)]
    J_param = J_all[:, (3ny + ne + 1):(3ny + ne + np)]
    return (J_lag=J_lag, J_cur=J_cur, J_lead=J_lead, J_shock=J_shock, J_param=J_param)
end

"""
    kernel_hessian(ce::CompiledEconomy, eq_idx::Int, y_ss, ε_ss=zeros(length(ce.exog)),
                   θ_free=ce.param_values[1:length(ce.partition.free_params)]) -> Matrix

Compute the exact `ForwardDiff.hessian` of equation `eq_idx` with respect to
the stacked dynamic vector `[y_lag; y_t; y_lead; ε]`.
"""
function kernel_hessian(
    ce::CompiledEconomy,
    eq_idx::Int,
    y_ss::AbstractVector{<:Real},
    ε_ss::AbstractVector{<:Real}=zeros(float(eltype(y_ss)), length(ce.exog)),
    θ_free::AbstractVector{<:Real}=ce.param_values[1:length(ce.partition.free_params)],
)
    1 <= eq_idx <= ce.kernel.n_out || throw(BoundsError(1:ce.kernel.n_out, eq_idx))
    T = float(promote_type(eltype(y_ss), eltype(ε_ss), eltype(θ_free)))
    ny = length(ce.endog)
    ne = length(ce.exog)
    y_vec = Vector{T}(y_ss)
    e_vec = Vector{T}(ε_ss)
    θ_full = _build_full_params(ce, Vector{T}(θ_free))
    z0 = vcat(y_vec, y_vec, y_vec, e_vec)

    return ForwardDiff.hessian(z0) do z
        yl = @view z[1:ny]
        yc = @view z[(ny + 1):(2ny)]
        yf = @view z[(2ny + 1):(3ny)]
        ep = @view z[(3ny + 1):(3ny + ne)]
        residual(ce.kernel, yc, yl, yf, ep, θ_full)[eq_idx]
    end
end

# =============================================================================
# EquationBlock Protocol Evaluation (Steady State & Transition via TapeKernel)
# =============================================================================

struct _CompiledEquationBlockRHS
    kernel::TapeKernel
    all_vars::Vector{Symbol}
    var_idx::Dict{Symbol,Int}
    out_names::Vector{Symbol}
    param_names::Vector{Symbol}
    out_var_indices::Vector{Int}
    port_out_indices::Vector{Int}
end

function _build_compiled_equation_block_rhs(b::EquationBlock)::_CompiledEquationBlockRHS
    ir = b.ir
    ports = block_ports(b)
    all_vars = Symbol[]
    seen = Set{Symbol}()
    for v in vcat(ports.inputs, ports.outputs, Symbol[vd.name for vd in ir.variables])
        if !(v in seen)
            push!(all_vars, v)
            push!(seen, v)
        end
    end
    var_idx = Dict{Symbol,Int}(all_vars[i] => i for i in eachindex(all_vars))
    var_set = Set{Symbol}(all_vars)
    shock_set = Set{Symbol}(s.name for s in ir.shocks)
    param_names = Symbol[p.name for p in ir.parameters]
    param_idx = Dict{Symbol,Int}(param_names[i] => i for i in eachindex(param_names))
    param_set = Set{Symbol}(param_names)
    info_set = Set{Symbol}(inf.name for inf in ir.information)

    out_names = Symbol[]
    rhs_exprs = SymExpr[]
    for eq in ir.equations
        def = eq.defines
        if def === nothing
            lhs_r = _resolve_symexpr(eq.lhs, var_set, shock_set, param_set, info_set; ctx="EquationBlock")
            if lhs_r.kind === :var && (lhs_r.val::Tuple{Symbol,Int})[2] == 0
                def = (lhs_r.val::Tuple{Symbol,Int})[1]
            else
                throw(SpecificationError(
                    "EquationBlock `:$(ir.name)` equation `:$(eq.label)` must have an explicit output variable `out[t] = rhs` for DAG evaluation.";
                    context="EquationBlock"))
            end
        end
        rhs_r = _resolve_symexpr(eq.rhs, var_set, shock_set, param_set, info_set; ctx="EquationBlock")
        push!(out_names, def)
        push!(rhs_exprs, rhs_r)
    end

    k = compile_tape(rhs_exprs, var_idx, Dict{Symbol,Int}(), param_idx;
                     n_endog=length(all_vars), n_exog=0, n_params=length(param_names),
                     enable_cse=false)
    out_var_indices = Int[var_idx[on] for on in out_names]
    port_out_indices = Int[var_idx[out] for out in ir.outputs]
    return _CompiledEquationBlockRHS(
        k, all_vars, var_idx, out_names, param_names, out_var_indices, port_out_indices,
    )
end

function _get_compiled_equation_block_rhs(b::EquationBlock)::_CompiledEquationBlockRHS
    cache = b.kernel_cache
    c = @atomic :acquire cache.payload
    c !== nothing && return c::_CompiledEquationBlockRHS
    return lock(cache.lock) do
        c2 = @atomic :monotonic cache.payload
        c2 !== nothing && return c2::_CompiledEquationBlockRHS
        built = _build_compiled_equation_block_rhs(b)
        @atomic :release cache.payload = built
        return built
    end
end

function _compile_equation_block_rhs(b::EquationBlock)
    c = _get_compiled_equation_block_rhs(b)
    return c.kernel, c.all_vars, c.var_idx, c.out_names, c.param_names
end

function _equation_block_param_vec(b::EquationBlock, param_names::Vector{Symbol}, params::AbstractDict)::Vector{Float64}
    np = length(param_names)
    θ = Vector{Float64}(undef, np)
    ir_ps = b.ir.parameters
    @inbounds for i in 1:np
        pn = param_names[i]
        if haskey(params, pn)
            θ[i] = Float64(params[pn])
        else
            pd = ir_ps[i]
            θ[i] = (pd.derived_expr === nothing && !isnan(pd.value)) ? pd.value : block_parameters(b)[pn]
        end
    end
    return θ
end

function block_steady_state(b::EquationBlock, inputs::AbstractDict, params::AbstractDict)
    c = _get_compiled_equation_block_rhs(b)
    k = c.kernel
    all_vars = c.all_vars
    out_vidx = c.out_var_indices
    θ = _equation_block_param_vec(b, c.param_names, params)
    nvar = length(all_vars)
    y = zeros(Float64, nvar)
    @inbounds for i in 1:nvar
        v = all_vars[i]
        if haskey(inputs, v)
            y[i] = Float64(inputs[v])
        end
    end
    empty_e = Float64[]
    regs = Vector{Float64}(undef, k.n_regs)
    ops = k.ops
    consts = k.consts
    # Evaluate sequentially so later equations in the block can use earlier outputs
    @inbounds for op in ops
        if op.op == OP_STORE_OUT
            y[out_vidx[op.arg1]] = regs[op.dst]
        else
            _exec_tape_op!(regs, op, consts, y, y, y, empty_e, θ)
        end
    end
    outs = b.ir.outputs
    p_idx = c.port_out_indices
    return Dict{Symbol,Float64}(outs[i] => y[p_idx[i]] for i in eachindex(outs))
end

function block_transition(b::EquationBlock, input_paths::AbstractDict, ss,
                          params::AbstractDict, T::Int)
    c = _get_compiled_equation_block_rhs(b)
    k = c.kernel
    all_vars = c.all_vars
    out_vidx = c.out_var_indices
    θ = _equation_block_param_vec(b, c.param_names, params)
    nvar = length(all_vars)
    path_vecs = Vector{Vector{Float64}}(undef, nvar)
    ss_vec = Vector{Float64}(undef, nvar)
    for i in 1:nvar
        v = all_vars[i]
        if haskey(input_paths, v)
            raw_p = input_paths[v]
            length(raw_p) == T || throw(DimensionMismatch(
                "block_transition: input path `:$v` has length $(length(raw_p)) != $T."))
            p = Vector{Float64}(undef, T)
            @inbounds for t in 1:T
                p[t] = Float64(raw_p[t])
            end
            path_vecs[i] = p
            ss_vec[i] = ss isa AbstractDict && haskey(ss, v) ? Float64(ss[v]) : p[end]
        else
            sval = ss isa AbstractDict && haskey(ss, v) ? Float64(ss[v]) : 0.0
            path_vecs[i] = fill(sval, T)
            ss_vec[i] = sval
        end
    end

    y_cur = zeros(Float64, nvar)
    y_lag = zeros(Float64, nvar)
    y_lead = zeros(Float64, nvar)
    empty_e = Float64[]
    regs = Vector{Float64}(undef, k.n_regs)
    ops = k.ops
    consts = k.consts

    for t in 1:T
        @inbounds for i in 1:nvar
            pv = path_vecs[i]
            y_cur[i] = pv[t]
            y_lag[i] = t == 1 ? ss_vec[i] : pv[t - 1]
            y_lead[i] = t == T ? ss_vec[i] : pv[t + 1]
        end
        @inbounds for op in ops
            if op.op == OP_STORE_OUT
                vi = out_vidx[op.arg1]
                val = regs[op.dst]
                path_vecs[vi][t] = val
                y_cur[vi] = val
            else
                _exec_tape_op!(regs, op, consts, y_cur, y_lag, y_lead, empty_e, θ)
            end
        end
    end
    outs = b.ir.outputs
    p_idx = c.port_out_indices
    return Dict{Symbol,Vector{Float64}}(outs[i] => path_vecs[p_idx[i]] for i in eachindex(outs))
end

const _INFO_PARAM_TAPE_CACHE = Base.Lockable(Dict{Tuple{Vector{Symbol},SymExpr},TapeKernel}())

function _resolve_info_decl_runtime(inf::InformationDecl, params::AbstractDict)
    inf.kind === :full && return FullInformation()
    # Evaluate any parameter bindings against params
    pnames = sort!(Symbol[Symbol(k) for k in keys(params)])
    pidx = Dict{Symbol,Int}(pnames[i] => i for i in eachindex(pnames))
    θ = Float64[Float64(params[p]) for p in pnames]
    eval_se = function (se::SymExpr)
        if se.kind === :const
            return Float64(se.val)
        elseif (se.kind === :ident || se.kind === :param) && haskey(pidx, se.val::Symbol)
            return θ[pidx[se.val::Symbol]]
        end
        # Convert bare :ident nodes to :param for cached TapeKernel evaluation
        se_p = _ident_to_param_symexpr(se, pidx)
        cache_key = (pnames, se_p)
        k = lock(_INFO_PARAM_TAPE_CACHE) do d
            get!(d, cache_key) do
                compile_tape(SymExpr[se_p], Dict{Symbol,Int}(), Dict{Symbol,Int}(), pidx;
                             n_endog=0, n_exog=0, n_params=length(pidx))
            end
        end
        F = Vector{Float64}(undef, 1)
        empty_v = Float64[]
        residual!(F, k, empty_v, empty_v, empty_v, empty_v, θ)
        return F[1]
    end
    pdict = Dict{Symbol,Float64}()
    for (k, se) in inf.param_bindings
        pdict[k] = eval_se(se)
    end
    if inf.kind === :shannon
        cap = haskey(pdict, :capacity) ? pdict[:capacity] :
              (inf.structure isa Shannon ? inf.structure.capacity : nothing)
        cst = haskey(pdict, :cost) ? pdict[:cost] :
              (inf.structure isa Shannon ? inf.structure.cost : nothing)
        if cap !== nothing && cst !== nothing
            cst = nothing
        end
        rn = haskey(pdict, :rho_news) ? pdict[:rho_news] :
             (inf.structure isa Shannon ? inf.structure.rho_news : 0.8)
        units = inf.structure isa Shannon ? inf.structure.units :
                (get(pdict, :__units, 1.0) >= 0.5 ? :bits : :nats)
        noise = inf.structure isa Shannon ? inf.structure.noise : inf.noise
        return Shannon(; capacity=cap, cost=cst, units=units, noise=noise, rho_news=rn)
    elseif inf.kind === :sticky
        lam = haskey(pdict, :lambda) ? pdict[:lambda] :
              (inf.structure isa StickyInformation ? inf.structure.lambda : 0.25)
        return StickyInformation(lam; noise=inf.noise)
    elseif inf.kind === :cognitive || inf.kind === :cognitive_discounting
        m = haskey(pdict, :m) ? pdict[:m] :
            (inf.structure isa CognitiveDiscounting ? inf.structure.m : 0.85)
        return CognitiveDiscounting(m; noise=inf.noise)
    elseif (inf.kind === :noisy || inf.kind === :noisy_channel) && inf.structure isa NoisyChannel
        return inf.structure
    end
    return inf.structure === nothing ? FullInformation() : inf.structure
end

function _ident_to_param_symexpr(se::SymExpr, pidx::Dict{Symbol,Int})::SymExpr
    if se.kind === :ident && haskey(pidx, se.val::Symbol)
        return sym_param(se.val::Symbol)
    elseif se.kind === :call
        return sym_call(se.val::Symbol, SymExpr[_ident_to_param_symexpr(a, pidx) for a in se.args])
    end
    return se
end

function block_information(b::EquationBlock, params::AbstractDict=block_parameters(b))
    isempty(b.ir.information) && return FullInformation()
    merged = merge(block_parameters(b), Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in params))
    return _resolve_info_decl_runtime(b.ir.information[1], merged)
end

function block_information(b::AgentBlock, params::AbstractDict=block_parameters(b))
    b.ir.information === nothing && return FullInformation()
    merged = merge(block_parameters(b), Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in params))
    return _resolve_info_decl_runtime(b.ir.information, merged)
end

function block_jacobian(b::EquationBlock, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=1e-5)
    # Use base central-difference MIT Jacobian, then apply inline @information if present
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    param_dict = block_parameters(b)
    if params !== nothing
        for (k, v) in params
            param_dict[Symbol(k)] = Float64(v)
        end
    end
    info = block_information(b, param_dict)
    info isa FullInformation && return J
    out = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    for (k, M) in J
        out[k] = Matrix{Float64}(apply_information(M, info))
    end
    return out
end

# =============================================================================
# Economy Container & Open-World Multi-Block GE SSJ Assembly
# =============================================================================

"""
    Economy <: AbstractStructuralModel
    Economy(blocks::AbstractBlock...; name=:economy, params=ParameterDecl[], variables=VariableDecl[], shocks=ShockDecl[], shock_correlations=Tuple{Symbol,Symbol,Any}[], info=FullInformation(), calibrate=CalibrationTargetIR[], constraints=ConstraintIR[], steady_state=Pair{Symbol,SymExpr}[], metadata=Pair{Symbol,Any}[], unknowns=nothing, targets=nothing, ge_shocks=nothing, exogenous=nothing, bounds=nothing, initial_guess=nothing, shock_rho=nothing, shock_sigma=nothing, compile_now=false) -> Economy

Top-level compositional macroeconomic model container unifying macro-defined
blocks, loop-built [`EquationBlock`](@ref)s, [`AgentBlock`](@ref)s, and
arbitrary user-defined external [`AbstractBlock`](@ref) subtypes.

# Fields
- `name::Symbol`: economy identifier.
- `blocks::Vector{AbstractBlock}`: ordered vector of constituent [`AbstractBlock`](@ref)s.
- `ir::EconomyIR`: assembled pure-data [`EconomyIR`](@ref) capturing all equation and agent blocks plus economy-level declarations.
- `compiled::Union{Nothing,CompiledEconomy{TapeKernel}}`: optional eagerly compiled [`CompiledEconomy`](@ref) (`nothing` when `compile_now=false`).

# Keyword Arguments
- `name::Symbol=:economy`: model name symbol.
- `params=ParameterDecl[]`: economy-level parameter declarations (`ParameterDecl` or `:name => value/expr` pairs).
- `variables=VariableDecl[]`: economy-level endogenous variable declarations.
- `shocks=ShockDecl[]`: economy-level exogenous shock declarations.
- `shock_correlations::AbstractVector=Tuple{Symbol,Symbol,Any}[]`: pairwise off-diagonal shock correlation tuples `(shock_i, shock_j, corr_or_param)`.
- `info=FullInformation()`: economy-level information structure(s) (`AbstractInformationStructure`, `InformationDecl`, or `:name => structure` pairs).
- `calibrate=CalibrationTargetIR[]`: steady-state calibration targets (`CalibrationTargetIR` or `:(lhs = rhs) => :param`).
- `constraints::AbstractVector{ConstraintIR}=ConstraintIR[]`: economy-level box, inequality, equality, or complementarity constraints.
- `steady_state=Pair{Symbol,SymExpr}[]`: analytical steady-state override specifications as `:var => expr` pairs, a `NamedTuple`, or an `AbstractDict`.
- `metadata=Pair{Symbol,Any}[]`: auxiliary economy metadata accepted as `AbstractVector{<:Pair}`, `NamedTuple`, `AbstractDict`, or `nothing` (any `:ge_exogenous` entry given as a `NamedTuple` or `AbstractVector{<:Pair}` is normalized to `Dict{Symbol,Float64}`).
- `unknowns=nothing`: optional collection of general-equilibrium unknown symbols stored under `:ge_unknowns` (overrides matching key in `metadata`).
- `targets=nothing`: optional collection of equilibrium target symbols stored under `:ge_targets` (overrides matching key in `metadata`).
- `ge_shocks=nothing`: optional collection of general-equilibrium aggregate shock symbols stored under `:ge_shocks` (overrides matching key in `metadata`).
- `exogenous=nothing`: optional exogenous steady-state input values (`NamedTuple`, `AbstractDict`, or `AbstractVector{<:Pair}`) normalized to `Dict{Symbol,Float64}` under `:ge_exogenous` (overrides matching key in `metadata`).
- `bounds=nothing`: optional solver bracket bounds stored under `:ge_bounds` (overrides matching key in `metadata`).
- `initial_guess=nothing`: optional numeric initial guess vector stored as `Vector{Float64}` under `:ge_guess` (overrides matching key in `metadata`).
- `shock_rho::Union{Nothing,Real}=nothing`: optional default AR(1) persistence for aggregate shocks stored as `Float64` under `:shock_rho` (overrides matching key in `metadata`).
- `shock_sigma::Union{Nothing,Real}=nothing`: optional default innovation standard deviation for aggregate shocks stored as `Float64` under `:shock_sigma` (overrides matching key in `metadata`).
- `compile_now::Bool=false`: if `true`, immediately compiles `ir` via [`compile`](@ref) and stores the result in `compiled`.

# See Also
[`EconomyIR`](@ref), [`CompiledEconomy`](@ref), [`compile`](@ref), [`EquationBlock`](@ref), [`AgentBlock`](@ref)
"""
struct Economy <: AbstractStructuralModel
    name::Symbol
    blocks::Vector{AbstractBlock}
    ir::EconomyIR
    compiled::Union{Nothing,CompiledEconomy{TapeKernel}}
end

Economy(name::Symbol, blocks::Tuple, ir::EconomyIR,
        compiled::Union{Nothing,CompiledEconomy{TapeKernel}}=nothing) =
    Economy(name, AbstractBlock[blocks...], ir, compiled)
Economy(name::Symbol, blocks::AbstractVector{<:AbstractBlock}, ir::EconomyIR) =
    Economy(name, blocks isa Vector{AbstractBlock} ? blocks : AbstractBlock[blocks...], ir, nothing)

function Base.show(io::IO, econ::Economy)
    n_eq = sum(length(b.equations) for b in econ.ir.blocks; init=0)
    print(io, "Economy(:", econ.name, ", blocks=", length(econ.blocks),
          ", eqs=", n_eq, ", vars=", length(econ.ir.variables),
          ", shocks=", length(econ.ir.shocks),
          ", compiled=", econ.compiled !== nothing, ")")
end

function Economy(
    blocks::AbstractBlock...;
    name::Symbol=:economy,
    params=ParameterDecl[],
    variables=VariableDecl[],
    shocks=ShockDecl[],
    shock_correlations::AbstractVector=Tuple{Symbol,Symbol,Any}[],
    info=FullInformation(),
    calibrate=CalibrationTargetIR[],
    constraints::AbstractVector{ConstraintIR}=ConstraintIR[],
    steady_state=Pair{Symbol,SymExpr}[],
    metadata=Pair{Symbol,Any}[],
    unknowns=nothing,
    targets=nothing,
    ge_shocks=nothing,
    exogenous=nothing,
    bounds=nothing,
    initial_guess=nothing,
    shock_rho::Union{Nothing,Real}=nothing,
    shock_sigma::Union{Nothing,Real}=nothing,
    compile_now::Bool=false,
)
    if length(blocks) > 1
        validate_block_dag(blocks)
    elseif length(blocks) == 1
        validate_block_dag(blocks)
    end

    block_irs = BlockIR[]
    agent_irs = AgentBlockIR[]
    for b in blocks
        if b isa EquationBlock
            push!(block_irs, b.ir)
        elseif b isa AgentBlock
            push!(agent_irs, b.ir)
        end
    end

    corrs = Tuple{Symbol,Symbol,Any}[(Symbol(c[1]), Symbol(c[2]), c[3]) for c in shock_correlations]
    ir = EconomyIR(
        name;
        blocks=block_irs,
        agents=agent_irs,
        parameters=_norm_params(params),
        variables=_norm_variables(variables),
        shocks=_norm_shocks(shocks),
        shock_correlations=corrs,
        information=_norm_information(info),
        constraints=ConstraintIR[constraints...],
        steady_state_exprs=_norm_ss_exprs(steady_state),
        calibrations=_norm_calibrations(calibrate),
        metadata=_norm_econ_metadata(
            metadata;
            unknowns=unknowns,
            targets=targets,
            ge_shocks=ge_shocks,
            exogenous=exogenous,
            bounds=bounds,
            initial_guess=initial_guess,
            shock_rho=shock_rho,
            shock_sigma=shock_sigma,
        ),
    )

    blks_vec = AbstractBlock[blocks...]
    ce = compile_now ? compile(ir) : nothing
    return Economy(name, blks_vec, ir, ce)
end

compile(econ::Economy; passes::AbstractVector{<:AbstractIRPass}=default_passes(econ.ir)) =
    compile(econ.ir; passes=passes)

"""
    economy_steady_state(econ::Economy; exogenous=Dict{Symbol,Float64}(), params=Dict{Symbol,Float64}()) -> Dict{Symbol,Float64}

Evaluate steady-state values across all [`AbstractBlock`](@ref)s in `econ`
(including external user-defined `AbstractBlock` subtypes) along their validated
topological DAG order.

# Arguments
- `econ::Economy`: multi-block macroeconomic model whose DAG blocks are evaluated.

# Keyword Arguments
- `exogenous::AbstractDict=Dict{Symbol,Float64}()`: steady-state values for root/exogenous input ports not produced by upstream blocks.
- `params::AbstractDict=Dict{Symbol,Float64}()`: parameter overrides merged onto economy and block defaults.

# Returns
- `Dict{Symbol,Float64}`: steady-state values of all exogenous inputs and block output ports.

# Throws
- `SpecificationError`: if the block DAG is cyclic, an input port is missing, or a block omits a declared output port.

# See Also
[`block_steady_state`](@ref), [`economy_ssj_jacobian`](@ref), [`validate_block_dag`](@ref)
"""
function economy_steady_state(
    econ::Economy;
    exogenous::AbstractDict=Dict{Symbol,Float64}(),
    params::AbstractDict=Dict{Symbol,Float64}(),
)
    order = validate_block_dag(econ.blocks)
    vals = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in exogenous)

    all_params = Dict{Symbol,Float64}()
    for p in econ.ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            all_params[p.name] = p.value
        end
    end
    for b in econ.blocks
        for (k, v) in block_parameters(b)
            all_params[Symbol(k)] = Float64(v)
        end
    end
    for (k, v) in params
        all_params[Symbol(k)] = Float64(v)
    end

    for idx in order
        blk = econ.blocks[idx]
        ports = block_ports(blk)
        inp_vals = Dict{Symbol,Float64}()
        for inp in ports.inputs
            haskey(vals, inp) || throw(SpecificationError(
                "economy_steady_state: missing steady-state input `:$inp` for block `:$(block_name(blk))`.";
                context="economy_steady_state"))
            inp_vals[inp] = vals[inp]
        end
        out_vals = block_steady_state(blk, inp_vals, all_params)
        for out in ports.outputs
            haskey(out_vals, out) || throw(SpecificationError(
                "economy_steady_state: block `:$(block_name(blk))` did not return declared output `:$out`.";
                context="economy_steady_state"))
            vals[out] = Float64(out_vals[out])
        end
    end
    return vals
end

"""
    economy_ssj_jacobian(econ::Economy, T_horizon::Int;
                         unknowns, targets, shocks,
                         exogenous=Dict{Symbol,Float64}(), params=Dict{Symbol,Float64}(), eps=1e-5)

Accumulate first-order general-equilibrium sequence-space Jacobians `(H_U, H_Z)`
and linear general-equilibrium impulse response operator ``G_U = -H_U^{-1} H_Z``
across any DAG of [`AbstractBlock`](@ref)s (including external custom
`AbstractBlock` subtypes) via forward chain-rule propagation along the
topological block ordering.

# Arguments
- `econ::Economy`: multi-block macroeconomic model.
- `T_horizon::Int`: positive sequence-space truncation horizon.

# Keyword Arguments
- `unknowns::AbstractVector{Symbol}`: general-equilibrium unknown input port symbols (required).
- `targets::AbstractVector{Symbol}`: market-clearing target output port symbols of equal length to `unknowns` (required).
- `shocks::AbstractVector{Symbol}`: aggregate exogenous shock port symbols (required).
- `exogenous::AbstractDict=Dict{Symbol,Float64}()`: steady-state exogenous root values passed to [`economy_steady_state`](@ref).
- `params::AbstractDict=Dict{Symbol,Float64}()`: parameter overrides merged onto economy and block defaults.
- `eps::Real=1e-5`: finite-difference step size passed to [`block_jacobian`](@ref).

# Returns
- `NamedTuple{(:H_U, :H_Z, :G_U, :steady_state, :total_J)}`: stacked target-unknown Jacobian `H_U`, target-shock Jacobian `H_Z`, general-equilibrium solution operator `G_U`, steady-state dictionary, and per-pair `total_J`.

# Throws
- `ArgumentError`: if `T_horizon <= 0`.
- `DimensionMismatch`: if `length(unknowns) != length(targets)`.

# See Also
[`block_jacobian`](@ref), [`economy_steady_state`](@ref), [`SSJ`](@ref), [`SSJEconomySolution`](@ref)
"""
function economy_ssj_jacobian(
    econ::Economy,
    T_horizon::Int;
    unknowns::AbstractVector{Symbol},
    targets::AbstractVector{Symbol},
    shocks::AbstractVector{Symbol},
    exogenous::AbstractDict=Dict{Symbol,Float64}(),
    params::AbstractDict=Dict{Symbol,Float64}(),
    eps::Real=1e-5,
)
    T_horizon > 0 || throw(ArgumentError("economy_ssj_jacobian: T_horizon must be positive."))
    length(unknowns) == length(targets) || throw(DimensionMismatch(
        "economy_ssj_jacobian: number of unknowns ($(length(unknowns))) must equal number of targets ($(length(targets)))."))

    order = validate_block_dag(econ.blocks)
    ss_vals = economy_steady_state(econ; exogenous=exogenous, params=params)

    all_params = Dict{Symbol,Float64}()
    for p in econ.ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            all_params[p.name] = p.value
        end
    end
    for b in econ.blocks
        for (k, v) in block_parameters(b)
            all_params[Symbol(k)] = Float64(v)
        end
    end
    for (k, v) in params
        all_params[Symbol(k)] = Float64(v)
    end

    roots = Symbol[unknowns...; shocks...]
    # Total derivatives total_J[(var, root)] of size T × T
    total_J = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    IT = Matrix{Float64}(I, T_horizon, T_horizon)
    for r in roots
        total_J[(r, r)] = IT
    end

    for idx in order
        blk = econ.blocks[idx]
        ports = block_ports(blk)
        J_blk = block_jacobian(blk, T_horizon; inputs=ss_vals, params=all_params, ss=ss_vals, eps=eps)
        for out in ports.outputs
            for r in roots
                acc = zeros(Float64, T_horizon, T_horizon)
                any_nz = false
                for inp in ports.inputs
                    J_inp_r = get(total_J, (inp, r), nothing)
                    J_inp_r === nothing && continue
                    J_out_inp = get(J_blk, (out, inp), nothing)
                    J_out_inp === nothing && continue
                    mul!(acc, J_out_inp, J_inp_r, 1.0, 1.0)
                    any_nz = true
                end
                if any_nz
                    total_J[(out, r)] = acc
                end
            end
        end
    end

    nU = length(unknowns)
    nZ = length(shocks)
    H_U = zeros(Float64, nU * T_horizon, nU * T_horizon)
    H_Z = zeros(Float64, nU * T_horizon, nZ * T_horizon)

    for (ti, tgt) in enumerate(targets)
        r_slice = ((ti - 1) * T_horizon + 1):(ti * T_horizon)
        for (ui, unk) in enumerate(unknowns)
            c_slice = ((ui - 1) * T_horizon + 1):(ui * T_horizon)
            Jmat = get(total_J, (tgt, unk), nothing)
            if Jmat !== nothing
                H_U[r_slice, c_slice] .= Jmat
            end
        end
        for (zi, shk) in enumerate(shocks)
            c_slice = ((zi - 1) * T_horizon + 1):(zi * T_horizon)
            Jmat = get(total_J, (tgt, shk), nothing)
            if Jmat !== nothing
                H_Z[r_slice, c_slice] .= Jmat
            end
        end
    end

    G_U = -(H_U \ H_Z)
    return (H_U=H_U, H_Z=H_Z, G_U=G_U, steady_state=ss_vals, total_J=total_J)
end

function with_information(econ::Economy, pairs::Pair{Symbol,<:AbstractInformationStructure}...)
    isempty(pairs) && return econ
    info_map = Dict{Symbol,AbstractInformationStructure}(pairs...)
    bnames = Set{Symbol}(block_name(b) for b in econ.blocks)
    for k in keys(info_map)
        k in bnames || throw(SpecificationError(
            "with_information: block `:$k` not found in economy `:$(econ.name)` (available: $(sort!(collect(bnames)))).";
            context="with_information"))
    end
    new_blocks = AbstractBlock[
        haskey(info_map, block_name(b)) ? with_information(b, info_map[block_name(b)]) : b
        for b in econ.blocks
    ]
    return Economy(econ.name, new_blocks, econ.ir, nothing)
end
