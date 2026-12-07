# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Parser extensions for heterogeneous agent DSGE models.

Detects `heterogeneous:`, `idiosyncratic:`, and `aggregation:` declarations
within a `@dsge begin...end` block and constructs a `ModelSpec` carrying a
`HouseholdSystem` instead of a residual-only `ModelSpec{T,NoAgents}`.

# Supported syntax

```julia
@dsge begin
    parameters: alpha = 0.36, beta_hh = 0.99, delta = 0.025, rho_z = 0.95, sigma_z = 0.007
    endogenous: Y, K, r, w, Z
    exogenous: eps_Z

    heterogeneous: a in [0.0, 200.0], n_grid = 100, utility = log, discount = beta_hh, borrowing = 0.0

    idiosyncratic: e ~ Rouwenhorst(0.966, 0.5, 5)

    aggregation: K = sum(a)

    Y[t] = Z[t] * K[t-1]^alpha
    r[t] = alpha * Z[t] * K[t-1]^(alpha-1) - delta
    w[t] = (1 - alpha) * Z[t] * K[t-1]^alpha
    Z[t] = rho_z * Z[t-1] + sigma_z * eps_Z[t]
end
```

# References
- Auclert, A., Bardóczy, B., Rognlie, M., & Straub, L. (2021). Using the
  sequence-space Jacobian to solve and estimate heterogeneous-agent models.
  *Econometrica*, 89(5), 2375–2408.
"""

# =============================================================================
# _detect_ha_declaration — detect heterogeneous/idiosyncratic/aggregation
# =============================================================================

"""
    _detect_ha_declaration(stmt) → :heterogeneous | :idiosyncratic | :aggregation | nothing

Detect HA-specific declaration labels that the standard `_detect_declaration`
does not handle due to non-standard AST nesting.

AST patterns:
- `heterogeneous: a in [lb, ub], ...` → `(= (tuple (call in (call : heterogeneous a) [lb,ub]) ...) ...)`
- `idiosyncratic: e ~ Rouwenhorst(...)` → `(call ~ (call : idiosyncratic e) (call Rouwenhorst ...))`
- `aggregation: K = sum(a)` → `(= (call : aggregation K) ...)` (handled by standard _detect_declaration)
"""
function _detect_ha_declaration(stmt)
    stmt isa Expr || return nothing

    # Case 1: heterogeneous: a in [lb, ub], ...
    # AST: (= (tuple (call in (call : heterogeneous a) [lb,ub]) n_grid) ...)
    if stmt.head == :(=) && stmt.args[1] isa Expr && stmt.args[1].head == :tuple
        tuple_expr = stmt.args[1]
        if length(tuple_expr.args) >= 1 && tuple_expr.args[1] isa Expr &&
           tuple_expr.args[1].head == :call && length(tuple_expr.args[1].args) >= 2 &&
           tuple_expr.args[1].args[1] === :in
            # Check for (call : heterogeneous a) inside the `in` call
            in_lhs = tuple_expr.args[1].args[2]
            if in_lhs isa Expr && in_lhs.head == :call &&
               length(in_lhs.args) >= 3 && in_lhs.args[1] === :(:) &&
               in_lhs.args[2] === :heterogeneous
                return :heterogeneous
            end
        end
    end

    # Case 2: idiosyncratic: e ~ Rouwenhorst(...)
    # AST: (call ~ (call : idiosyncratic e) (call Rouwenhorst ...))
    if stmt.head == :call && length(stmt.args) >= 3 && stmt.args[1] === :(~)
        lhs = stmt.args[2]
        if lhs isa Expr && lhs.head == :call && length(lhs.args) >= 3 &&
           lhs.args[1] === :(:) && lhs.args[2] === :idiosyncratic
            return :idiosyncratic
        end
    end

    # Case 3: aggregation: K = sum(a) — already detected by _detect_declaration
    # but we check explicitly here too for completeness
    label = _detect_declaration(stmt)
    if label === :aggregation
        return :aggregation
    end

    return nothing
end

# =============================================================================
# _has_ha_declarations — quick scan for heterogeneous blocks
# =============================================================================

"""
    _has_ha_declarations(stmts) → Bool

Scan filtered statements for any HA-specific declarations.
"""
function _has_ha_declarations(stmts)
    for stmt in stmts
        d = _detect_ha_declaration(stmt)
        if d === :heterogeneous || d === :idiosyncratic || d === :aggregation
            return true
        end
    end
    return false
end

# =============================================================================
# _parse_heterogeneous! — extract grid/utility/discount/borrowing
# =============================================================================

"""
    _parse_heterogeneous!(stmt, het_info)

Parse the `heterogeneous: a in [lb, ub], n_grid = N, utility = log, discount = beta, borrowing = lb`
declaration and populate `het_info` dict.

Extracts:
- `:asset_name` — Symbol (e.g., :a)
- `:asset_min`, `:asset_max` — Float64 bounds
- `:n_grid` — Int grid size
- `:utility` — Symbol (e.g., :log, :crra)
- `:discount` — Symbol or Float64
- `:borrowing` — Float64 lower bound
"""
function _parse_heterogeneous!(stmt::Expr, het_info::Dict{Symbol,Any})
    # stmt.head == :(=)
    # stmt.args[1] = (tuple (call in (call : heterogeneous a) [lb,ub]) n_grid)
    # stmt.args[2] = (= (tuple 100 utility) (= (tuple log discount) (= (tuple beta borrowing) 0.0)))

    tuple_expr = stmt.args[1]
    in_call = tuple_expr.args[1]  # (call in (call : heterogeneous a) [lb,ub])

    # Extract asset name
    colon_call = in_call.args[2]  # (call : heterogeneous a)
    het_info[:asset_name] = colon_call.args[3]::Symbol

    # Extract bounds from [lb, ub]
    bounds_expr = in_call.args[3]  # (vect lb ub)
    if bounds_expr isa Expr && bounds_expr.head == :vect && length(bounds_expr.args) == 2
        het_info[:asset_min] = Float64(bounds_expr.args[1])
        het_info[:asset_max] = Float64(bounds_expr.args[2])
    else
        throw(SpecificationError(
            "@dsge (HA): `heterogeneous:` requires `[lb, ub]` asset bounds, got `$bounds_expr` — write `heterogeneous: a in [lb, ub], ...`.";
            context="@dsge"))
    end

    # Remaining key=value pairs: n_grid, utility, discount, borrowing
    # These follow the same nested (= (tuple val next_key) ...) pattern as parameters
    remaining_keys = Symbol[]
    remaining_vals = Any[]

    # The second element of the tuple is n_grid (the first key after the comma)
    if length(tuple_expr.args) >= 2
        first_key = tuple_expr.args[2]::Symbol
        # The value chain is in stmt.args[2]
        _collect_het_kv!(first_key, stmt.args[2], remaining_keys, remaining_vals)
    end

    # Process collected key-value pairs
    for (k, v) in zip(remaining_keys, remaining_vals)
        if k === :n_grid
            het_info[:n_grid] = Int(v)
        elseif k === :utility
            # `utility = log`, `utility = crra`, or `utility = crra(σ)` (#239). The
            # last is an AST call; capture the curvature σ (a literal Number or a
            # parameter Symbol, resolved later against the declared parameters).
            if v isa Symbol
                het_info[:utility] = v
            elseif v isa Expr && v.head === :call && v.args[1] === :crra
                het_info[:utility] = :crra
                het_info[:sigma_c] = v.args[2]
            else
                throw(SpecificationError(
                    "@dsge (HA): unrecognized `utility` value `$v` — use `log`, `crra`, or `crra(σ)`.";
                    context="@dsge"))
            end
        elseif k === :crra || k === :sigma_c
            # `crra = σ` / `sigma_c = σ` also select CRRA with curvature σ.
            het_info[:utility] = :crra
            het_info[:sigma_c] = v
        elseif k === :discount
            het_info[:discount] = v  # could be Symbol or Float64
        elseif k === :borrowing
            het_info[:borrowing] = Float64(v)
        elseif k === :budget
            het_info[:budget] = v isa Symbol ? v : Symbol(v)
        elseif k === :model
            m = v isa Symbol ? v : Symbol(v)
            (m === :aiyagari || m === :huggett) ||
                throw(SpecificationError(
                    "@dsge (HA): unknown `model` :$m — use `aiyagari` or `huggett`.";
                    context="@dsge"))
            het_info[:model] = m
        else
            throw(SpecificationError(
                "@dsge (HA): unknown `heterogeneous:` key `:$k` — supported keys are n_grid, utility, crra, sigma_c, discount, borrowing, budget, model.";
                context="@dsge"))
        end
    end

    # Defaults
    if !haskey(het_info, :n_grid)
        het_info[:n_grid] = 200
    end
    if !haskey(het_info, :utility)
        het_info[:utility] = :log
    end
    if !haskey(het_info, :borrowing)
        het_info[:borrowing] = 0.0
    end

    return nothing
end

"""
    _collect_het_kv!(name, rhs, keys, vals)

Recursively collect (key, value) pairs from the nested AST, reusing the same
parsing pattern as `_collect_param_chain!`.
"""
function _collect_het_kv!(name::Symbol, rhs, keys::Vector{Symbol}, vals::Vector{Any})
    # Unwrap block wrapper
    if rhs isa Expr && rhs.head == :block
        inner = filter(a -> !(a isa LineNumberNode), rhs.args)
        if length(inner) == 1
            rhs = inner[1]
        end
    end

    if rhs isa Expr && rhs.head == :(=)
        tuple_part = rhs.args[1]
        rest = rhs.args[2]
        if tuple_part isa Expr && tuple_part.head == :tuple && length(tuple_part.args) == 2
            value = tuple_part.args[1]
            next_name = tuple_part.args[2]::Symbol
            push!(keys, name)
            push!(vals, value)
            _collect_het_kv!(next_name, rest, keys, vals)
        else
            # Terminal assignment: name = value
            push!(keys, name)
            push!(vals, rhs)
        end
    else
        push!(keys, name)
        push!(vals, rhs)
    end
end

# =============================================================================
# _parse_idiosyncratic! — extract income process specification
# =============================================================================

"""
    _parse_idiosyncratic!(stmt, idio_info)

Parse `idiosyncratic: e ~ Rouwenhorst(rho, sigma, n)` or
`idiosyncratic: e ~ Tauchen(rho, sigma, n)`.

Extracts:
- `:shock_name` — Symbol (e.g., :e)
- `:method` — Symbol (:Rouwenhorst or :Tauchen)
- `:rho`, `:sigma`, `:n_states` — process parameters
"""
function _parse_idiosyncratic!(stmt::Expr, idio_info::Dict{Symbol,Any})
    # AST: (call ~ (call : idiosyncratic e) (call Rouwenhorst 0.966 0.5 5))
    lhs = stmt.args[2]  # (call : idiosyncratic e)
    rhs = stmt.args[3]  # (call Rouwenhorst 0.966 0.5 5)

    idio_info[:shock_name] = lhs.args[3]::Symbol

    if rhs isa Expr && rhs.head == :call && length(rhs.args) >= 4
        method_name = rhs.args[1]
        idio_info[:method] = method_name isa Symbol ? method_name : Symbol(method_name)
        idio_info[:rho] = Float64(rhs.args[2])
        idio_info[:sigma] = Float64(rhs.args[3])
        idio_info[:n_states] = Int(rhs.args[4])
    else
        throw(SpecificationError(
            "@dsge (HA): `idiosyncratic:` expects `Method(rho, sigma, n_states)`, got `$rhs` — use `Rouwenhorst(rho, sigma, n)` or `Tauchen(rho, sigma, n)`.";
            context="@dsge"))
    end

    return nothing
end

# =============================================================================
# _parse_aggregation! — extract aggregation mapping
# =============================================================================

"""
    _parse_aggregation!(stmt, agg_info)

Parse `aggregation: K = sum(a)`.

Extracts:
- `:target_var` — Symbol (e.g., :K)
- `:source_var` — Symbol (e.g., :a)
- `:agg_fn` — Symbol (e.g., :sum)
"""
function _parse_aggregation!(stmt::Expr, agg_info::Dict{Symbol,Any})
    # AST: (= (call : aggregation K) (block _ (call sum a)))
    lhs = stmt.args[1]  # (call : aggregation K)
    rhs = stmt.args[2]  # (block _ (call sum a))

    agg_info[:target_var] = lhs.args[3]::Symbol

    # Unwrap block wrapper
    if rhs isa Expr && rhs.head == :block
        inner = filter(a -> !(a isa LineNumberNode), rhs.args)
        if length(inner) == 1
            rhs = inner[1]
        end
    end

    if rhs isa Expr && rhs.head == :call && length(rhs.args) >= 2
        agg_info[:agg_fn] = rhs.args[1]::Symbol
        agg_info[:source_var] = rhs.args[2]::Symbol
    else
        throw(SpecificationError(
            "@dsge (HA): `aggregation:` expects `fn(var)`, got `$rhs` — write e.g. `aggregation: K = sum(a)`.";
            context="@dsge"))
    end

    return nothing
end

# =============================================================================
# _parse_ha_dsge — main HA-DSGE parser
# =============================================================================

"""
    _parse_ha_dsge(block) → Expr

Parse a `@dsge begin...end` block containing heterogeneous agent declarations
and return a quoted expression that constructs a `ModelSpec` with a
`HouseholdSystem`.

Separates the block into:
1. Standard declarations (parameters, endogenous, exogenous) and equations
2. HA-specific declarations (heterogeneous, idiosyncratic, aggregation)
3. Leftover keys (`clock:`, `horizon:`, `discrete:`, `absorbing:`) stored on
   [`ModelIR`](@ref) — they do not compile `DCEGMSystem` / `LifeCycleSystem` /
   `ContinuousHouseholdSystem`

Constructs the household payload from the HA declarations, then wraps it with
the aggregate residual block via `_wrap_ha_spec`.
"""
function _parse_ha_dsge(block::Expr)
    stmts = filter(a -> !(a isa LineNumberNode), block.args)

    # Collect standard declarations
    params = Symbol[]
    param_defaults = Dict{Symbol,Any}()
    endog = Symbol[]
    exog = Symbol[]
    raw_equations = Expr[]
    ss_body = nothing
    clock_val = :discrete
    horizon_val = :infinite
    extra_decls = IRDecl[]

    # Collect HA declarations
    het_info = Dict{Symbol,Any}()
    idio_info = Dict{Symbol,Any}()
    agg_info = Dict{Symbol,Any}()

    for stmt in stmts
        # Check HA-specific declarations first
        ha_label = _detect_ha_declaration(stmt)
        if ha_label === :heterogeneous
            _parse_heterogeneous!(stmt, het_info)
            continue
        elseif ha_label === :idiosyncratic
            _parse_idiosyncratic!(stmt, idio_info)
            continue
        elseif ha_label === :aggregation
            _parse_aggregation!(stmt, agg_info)
            continue
        end

        # Standard declarations
        label = _detect_declaration(stmt)
        if label === :parameters
            _extract_parameters!(stmt, params, param_defaults)
        elseif label === :endogenous
            append!(endog, _extract_names(stmt))
        elseif label === :exogenous
            append!(exog, _extract_names(stmt))
        elseif label === :steady_state
            ss_body = stmt.args[3]
            push!(extra_decls, IRDecl(:steady_state, nothing, ss_body))
        elseif label === :clock
            clock_val = _extract_clock_horizon_flag(stmt, :clock)
            push!(extra_decls, IRDecl(:clock, nothing, stmt))
        elseif label === :horizon
            horizon_val = _extract_clock_horizon_flag(stmt, :horizon)
            push!(extra_decls, IRDecl(:horizon, nothing, stmt))
        elseif label === :discrete || label === :absorbing
            push!(extra_decls, IRDecl(label, nothing, stmt))
        elseif label === nothing
            if stmt isa Expr && stmt.head == :(=) && stmt.args[1] === :steady_state
                ss_body = stmt.args[2]
                push!(extra_decls, IRDecl(:steady_state, nothing, ss_body))
            elseif stmt isa Expr && stmt.head == :(=)
                push!(raw_equations, stmt)
            else
                throw(SpecificationError(
                    "@dsge (HA): unrecognized statement `$stmt` — write a valid declaration or aggregate equation `LHS = RHS`.";
                    context="@dsge"))
            end
        end
    end

    # Validate
    isempty(params) && throw(SpecificationError(
        "@dsge (HA): no parameters declared (0 found) — add a `parameters: ...` declaration.";
        context="@dsge"))
    # G-06: both aggregate lists empty ⇒ partial GE (no residual system).
    # One empty and the other not is still an error.
    if isempty(endog) ⊻ isempty(exog)
        throw(SpecificationError(
            "@dsge (HA): `endogenous:` ($(length(endog))) and `exogenous:` ($(length(exog))) must both be declared or both omitted — supply both or omit both.";
            context="@dsge"))
    end
    isempty(het_info) && throw(SpecificationError(
        "@dsge (HA): no `heterogeneous:` block found — add `heterogeneous: a in [lb, ub], ...`.";
        context="@dsge"))
    isempty(idio_info) && throw(SpecificationError(
        "@dsge (HA): no `idiosyncratic:` shock declared — add `idiosyncratic: e ~ Rouwenhorst(rho, sigma, n)`.";
        context="@dsge"))
    isempty(agg_info) && throw(SpecificationError(
        "@dsge (HA): no `aggregation:` rule declared — add `aggregation: K = sum(a)`.";
        context="@dsge"))

    # Extract parsed values
    asset_name = het_info[:asset_name]
    asset_min = het_info[:asset_min]
    asset_max = het_info[:asset_max]
    n_grid = het_info[:n_grid]
    utility_type = het_info[:utility]
    utility_sigma = get(het_info, :sigma_c, nothing)   # raw σ (Number/Symbol/nothing)
    discount_sym = het_info[:discount]
    borrowing_lb = het_info[:borrowing]
    budget_choice = get(het_info, :budget, :ks)        # :ks (default) or :hank1
    model_choice = get(het_info, :model, :aiyagari)    # :aiyagari (default) or :huggett

    shock_name = idio_info[:shock_name]
    income_method = idio_info[:method]
    income_rho = idio_info[:rho]
    income_sigma = idio_info[:sigma]
    income_n = idio_info[:n_states]

    agg_target = agg_info[:target_var]
    agg_source = agg_info[:source_var]

    # Resolve discount factor: either a parameter name or a literal
    discount_val = if discount_sym isa Symbol && haskey(param_defaults, discount_sym)
        param_defaults[discount_sym]
    elseif discount_sym isa Number
        discount_sym
    else
        throw(SpecificationError(
            "@dsge (HA): discount factor `$discount_sym` not found in declared parameters $(params) — declare `$discount_sym` in `parameters:` or pass a numeric literal.";
            context="@dsge"))
    end

    # Build het_params from all parameter defaults
    param_pairs = [Expr(:call, :(=>), QuoteNode(p), param_defaults[p]) for p in params]

    # Determine CRRA curvature σ from the declared utility (#239). Previously this
    # was always 1.0 (log), discarding any declared curvature.
    sigma_c_val = if utility_type === :log
        1.0
    elseif utility_type === :crra
        if utility_sigma isa Symbol && haskey(param_defaults, utility_sigma)
            Float64(param_defaults[utility_sigma])
        elseif utility_sigma isa Number
            Float64(utility_sigma)
        else
            throw(SpecificationError(
                "@dsge (HA): `utility = crra` requires a numeric or parameter curvature σ (got `$utility_sigma`) — write e.g. `utility = crra(2.0)` or `crra = 2.0`.";
                context="@dsge"))
        end
    else
        throw(SpecificationError(
            "@dsge (HA): unknown utility `:$utility_type` — use `log` or `crra(σ)`.";
            context="@dsge"))
    end

    # Select the household budget hook (#239); default is the KS/Aiyagari budget.
    budget_expr = if budget_choice === :ks || budget_choice === :aiyagari
        :(MacroEconometricModels._ks_budget)
    elseif budget_choice === :hank1
        :(MacroEconometricModels._hank1_budget)
    else
        throw(SpecificationError(
            "@dsge (HA): unknown budget `:$budget_choice` — use `ks` or `hank1`.";
            context="@dsge"))
    end

    income_method in (:Rouwenhorst, :Tauchen) || throw(SpecificationError(
        "@dsge (HA): unknown idiosyncratic discretization method `:$income_method` — use `Rouwenhorst` or `Tauchen`.";
        context="@dsge"))
    income_call = income_method === :Rouwenhorst ?
        :(rouwenhorst($income_rho, $income_sigma, $income_n)) :
        :(tauchen($income_rho, $income_sigma, $income_n))

    # Build the constructor expression
    result = quote
        # Income process
        local _income_ = $income_call

        # Grid
        local _grid_ = HAGrid(; assets=($asset_min, $asset_max, $n_grid),
                                income_states=$income_n)

        # Utility functions (CRRA with sigma_c)
        local _u_, _up_, _upi_ = MacroEconometricModels._crra_utility($sigma_c_val)

        # Budget function (selectable; default c + a' = (1+r)*a + w*e)
        local _budget_fn_ = $budget_expr

        # Individual problem
        local _individual_ = IndividualProblem{Float64}(
            _u_, _up_, _upi_, Float64($discount_val), _budget_fn_,
            [Float64($borrowing_lb)], nothing, 1
        )

        # Aggregation mapping
        local _aggregation_ = Pair{Symbol,Function}[
            $(QuoteNode(agg_target)) => MacroEconometricModels._agg_var1
        ]

        # Het params
        local _het_params_ = Dict{Symbol,Float64}($(param_pairs...))
        if !haskey(_het_params_, :Z)
            _het_params_[:Z] = 1.0
        end
        if !haskey(_het_params_, :L)
            _het_params_[:L] = 1.0
        end

        local _hh_ = HouseholdSystem{Float64}(_individual_, _income_, _grid_,
                                              _aggregation_, _het_params_;
                                              model=$(QuoteNode(model_choice)))
        local _pv_ = Dict{Symbol,Float64}($(param_pairs...))
        $( _ha_model_spec_quote(endog, exog, params, raw_equations,
                                _ha_build_ir(clock_val, horizon_val, extra_decls,
                                             endog, exog, params, raw_equations)) )
    end

    return esc(result)
end

"""Build a [`ModelIR`](@ref) for an HA `@dsge` block (flags + stored leftovers)."""
function _ha_build_ir(clock_val::Symbol, horizon_val::Symbol,
                      extra_decls::Vector{IRDecl},
                      endog, exog, params, raw_equations)
    decls = IRDecl[
        IRDecl(:parameters, nothing, copy(params)),
        IRDecl(:endogenous, nothing, copy(endog)),
        IRDecl(:exogenous, nothing, copy(exog)),
    ]
    append!(decls, extra_decls)
    ir_eqs = IREquation[]
    for stmt in raw_equations
        lhs = stmt.args[1]
        rhs = _unwrap_eq_rhs(stmt.args[2])
        def = _lhs_defines(lhs, endog)
        name = def === nothing ? :eq : def
        push!(ir_eqs, IREquation(name, def, lhs, rhs))
    end
    return ModelIR(clock_val, horizon_val, decls, ir_eqs)
end

"""Build the `ModelSpec` constructor quote for an HA `@dsge` block."""
function _ha_model_spec_quote(endog, exog, params, raw_equations,
                              ir::ModelIR=ModelIR())
    body = if isempty(raw_equations)
        if isempty(endog) && isempty(exog)
            quote
                MacroEconometricModels._wrap_ha_spec(_hh_;
                    endog=Symbol[],
                    exog=Symbol[],
                    params=$(Expr(:vect, (QuoteNode(s) for s in params)...)),
                    param_values=_pv_,
                    equations=NamedEquation[],
                    residual_fns=Function[])
            end
        else
            # Default Cobb–Douglas residuals are positional on
            # endog == [:Y, :K, :r, :w, :Z] and exog == [:eps_Z] (MSR-17 / #693).
            default_endog = [:Y, :K, :r, :w, :Z]
            default_exog = [:eps_Z]
            resolved_endog = isempty(endog) ? default_endog : endog
            resolved_exog = isempty(exog) ? default_exog : exog
            if resolved_endog != default_endog || resolved_exog != default_exog
                throw(ArgumentError(
                    "HA @dsge: aggregate endogenous variables were declared but no " *
                    "aggregate equations were written. Either write the equations, " *
                    "or use the default naming Y, K, r, w, Z (in that order) to get " *
                    "the built-in Cobb–Douglas block."))
            end
            quote
                MacroEconometricModels._wrap_ha_spec(_hh_;
                    endog=$(Expr(:vect, (QuoteNode(s) for s in resolved_endog)...)),
                    exog=$(Expr(:vect, (QuoteNode(s) for s in resolved_exog)...)),
                    params=$(Expr(:vect, (QuoteNode(s) for s in params)...)),
                    param_values=_pv_)
            end
        end
    else
        eq_names = Symbol[]
        eq_defines = Union{Nothing,Symbol}[]
        used = Set{Symbol}()
        anon = 0
        eqs = Expr[]
        for stmt in raw_equations
            lhs = stmt.args[1]
            def = _lhs_defines(lhs, endog)
            name = def === nothing ? (anon += 1; Symbol("eq_", anon)) : def
            if name in used
                def = nothing
                anon += 1
                name = Symbol("eq_", anon)
            end
            push!(used, name)
            push!(eq_names, name)
            push!(eq_defines, def)
            push!(eqs, stmt)
        end
        # `_substitute_vars` / `_equation_to_residual` are the shared ir.jl helpers;
        # this macro still emits closures inline (no eval at expansion).
        residual_exprs = Expr[]
        fn_exprs = Expr[]
        fwd_vars = Set{Int}()
        for (i, eq) in enumerate(eqs)
            resid = _equation_to_residual(eq)
            subst = _substitute_vars(resid, endog, exog, params)
            push!(residual_exprs, resid)
            push!(fn_exprs, Expr(:->, Expr(:tuple, :_y_t_, :_y_lag_, :_y_lead_, :_ε_, :_θ_), subst))
            # #223 ([T124]): catalog distinct lead VARIABLES, not equations.
            union!(fwd_vars, _lead_variable_indices(eq, endog))
        end
        fwd = sort!(collect(fwd_vars))
        named = Expr(:vect, (:(NamedEquation($(QuoteNode(eq_names[i])),
                                             $(eq_defines[i] === nothing ? :nothing : QuoteNode(eq_defines[i])),
                                             $(QuoteNode(residual_exprs[i])),
                                             $(fn_exprs[i]))) for i in eachindex(eqs))...)
        quote
            let _eqs = $named
                MacroEconometricModels._wrap_ha_spec(_hh_;
                    endog=$(Expr(:vect, (QuoteNode(s) for s in endog)...)),
                    exog=$(Expr(:vect, (QuoteNode(s) for s in exog)...)),
                    params=$(Expr(:vect, (QuoteNode(s) for s in params)...)),
                    param_values=_pv_,
                    equations=_eqs,
                    residual_fns=Function[eq.residual for eq in _eqs],
                    n_expect=$(length(fwd)),
                    forward_indices=Int[$(fwd...)])
            end
        end
    end
    return quote
        MacroEconometricModels._copy_model_spec($body; ir=$(ir))
    end
end

# =============================================================================
# solve(::ModelSpec) — dispatch for HA-DSGE models
# =============================================================================

"""
    solve(spec::ModelSpec{T}; method=:ssj, ss=nothing, kwargs...) → HADSGESolution{T} | KrusellSmithSolution{T}

Solve a heterogeneous agent DSGE model.

Computes the stationary equilibrium (if not supplied), then applies the
chosen solution method.

# Methods
- `:ssj` — Sequence-Space Jacobian (Auclert et al. 2021). Default.
- `:reiter` — Reiter (2009) linearization with distribution reduction. When the
  spec carries `distribution=:winberry`, the distribution state is the Winberry
  (2018) moment vector (`n_income × n_moments`) instead of the SVD-compressed
  histogram; the general-equilibrium closure is the same.
- `:krusell_smith` — Krusell & Smith (1998) simulation with PLM regression.

# Arguments
- `spec::ModelSpec{T}` — model specification
- `method::Symbol` — solution method (default `:ssj`)
- `ss::Union{Nothing,HASteadyState{T}}` — precomputed steady state; if `nothing`, computed automatically

# Keyword Arguments (passed to steady state and solver)
- `K_init`, `r_bounds`, `max_iter`, `tol`, `verbose`, `hh_solver` — steady-state kwargs
  (`hh_solver=:vfi` selects Bellman VFI for the stationary household problem only;
  it is an error with `method=:krusell_smith`)
- `T_horizon`, `n_reduced` — SSJ/Reiter kwargs
- `n_moments`, `n_quad` — Winberry kwargs (`method=:reiter` with `distribution=:winberry`)
- `T_sim`, `T_burn`, `max_outer`, `rho_z`, `sigma_z`, `seed` — Krusell-Smith kwargs
  (`seed` owns the PLM simulation RNG and is recorded on `KrusellSmithSolution.manifest`)

# Returns
- `HADSGESolution{T}` for `:ssj` and `:reiter`
- `KrusellSmithSolution{T}` for `:krusell_smith`

# References
- Auclert, A., Bardóczy, B., Rognlie, M., & Straub, L. (2021). Using the
  sequence-space Jacobian to solve and estimate heterogeneous-agent models.
  *Econometrica*, 89(5), 2375–2408.
- Reiter, M. (2009). Solving heterogeneous-agent models by projection and
  perturbation. *Journal of Economic Dynamics and Control*, 33(3), 649–665.
- Winberry, T. (2018). A method for solving and estimating heterogeneous agent
  macro models. *Quantitative Economics*, 9(3), 1123–1151.
- Krusell, P., & Smith, A. A. (1998). Income and wealth heterogeneity in the
  macroeconomy. *Journal of Political Economy*, 106(5), 867–896.
"""
function _ha_solve(spec::ModelSpec{T}; method::Symbol=:ssj,
                   ss::Union{Nothing,HASteadyState{T}}=nothing,
                   kwargs...) where {T<:AbstractFloat}
    # Compute steady state if not supplied
    if get(kwargs, :hh_solver, :egm) === :vfi && method === :krusell_smith
        throw(ArgumentError(
            "solve: hh_solver=:vfi is not implemented for method=:krusell_smith " *
            "(the KS household problem has aggregate (K, z) in the state). " *
            "Use hh_solver=:egm, or solve the stationary problem with " *
            "compute_steady_state(...; hh_solver=:vfi) separately."))
    end
    n_hh = count(a -> a isa HouseholdSystem, values(spec.agents))
    if n_hh > 0 && n_hh != length(spec.agents)
        throw(ArgumentError(
            "solve: mixed agent kinds (" *
            join(string.(keys(spec.agents)), ", ") *
            ") are not supported yet (#651). " *
            "Use agents_of(spec, HouseholdSystem) to address household populations."))
    end
    if n_hh > 1
        method === :ssj || throw(ArgumentError(
            "solve: multiple HouseholdSystems only support method=:ssj (#651). " *
            "Use agents_of(spec, HouseholdSystem) for each population; " *
            "Reiter / Krusell-Smith are not retargeted."))
        return _ssj_solve_multipop(spec; ss=ss, kwargs...)
    end
    if ss === nothing
        # Extract steady-state relevant kwargs
        ss_keys = (:K_init, :r_bounds, :max_iter, :tol, :verbose, :price_fn,
                   :n_moments, :n_quad, :grid_check, :winberry_tol, :hh_solver)
        ss_kwargs = Dict{Symbol,Any}()
        for k in ss_keys
            if haskey(kwargs, k)
                ss_kwargs[k] = kwargs[k]
            end
        end
        ss = compute_steady_state(spec; ss_kwargs...)
    end

    if method === :ssj
        # Extract SSJ-specific kwargs
        T_horizon = get(kwargs, :T_horizon, 300)
        n_reduced = get(kwargs, :n_reduced, 30)
        return _ssj_solve(spec, ss; T_horizon=T_horizon, n_reduced=n_reduced)

    elseif method === :reiter
        n_reduced = get(kwargs, :n_reduced, 30)
        # Example constructors store alpha/delta/rho_z in the aggregate spec while
        # @dsge models store them in het_params; merge so the Aiyagari linearizer sees
        # them either way, with het_params taking precedence (#236).
        reiter_params = merge(
            Dict{Symbol,T}(k => T(v) for (k, v) in spec.param_values),
            _hh(spec).het_params)
        (G1, impact, n_red, explained, U_k, C_obs, D_obs) =
            if _hh(spec).distribution === :winberry
            # Winberry (2018): identical GE closure, but the distribution state is
            # the n_income × n_moments moment vector instead of the SVD-compressed
            # histogram (#356/T257).
            _winberry_linearize(
                ss, _hh(spec).individual, _hh(spec).grid, _hh(spec).income;
                n_moments=get(kwargs, :n_moments, 3),
                n_quad=get(kwargs, :n_quad, 4),
                model=_hh(spec).model, het_params=reiter_params,
                hh_solver=get(kwargs, :hh_solver, :egm),
            )
        else
            _reiter_linearize(
                ss, _hh(spec).individual, _hh(spec).grid, _hh(spec).income;
                n_reduced=n_reduced,
                model=_hh(spec).model, het_params=reiter_params,
                hh_solver=get(kwargs, :hh_solver, :egm),
            )
        end

        # Build a minimal DSGESolution and HADSGESolution from Reiter output
        n_sys = size(G1, 1)
        endog_names = [Symbol("x_$i") for i in 1:n_sys]
        exog_names = [:epsilon]
        dummy_spec_inner = ModelSpec{T}(
            endog_names, exog_names, Symbol[], Dict{Symbol,T}(),
            [:(0 + 0) for _ in 1:n_sys],
            [((yt, yl, yle, eps, th) -> zero(T)) for _ in 1:n_sys],
            0, Int[], zeros(T, n_sys), nothing
        )
        C_sol = zeros(T, n_sys)
        eigenvalues = eigvals(G1)
        # Determinacy read off the TRUE (un-mutated) spectral radius (#234): a
        # reduced Reiter transition with ρ ≥ 1 is not a stable/determinate
        # solution. Previously eu was hardcoded [1,1] on a silently-rescaled G1,
        # so is_determined reported determinate even for an explosive system.
        rho = maximum(abs, eigenvalues)
        eu = rho < one(T) + T(1e-8) ? [1, 1] : [0, 0]
        Gamma0 = Matrix{T}(I, n_sys, n_sys)
        linear = LinearDSGE{T}(Gamma0, copy(G1), zeros(T, n_sys), copy(impact),
                                zeros(T, n_sys, 0), dummy_spec_inner)
        dsge_sol = DSGESolution{T}(G1, impact, C_sol, eu, :reiter, eigenvalues,
                                    dummy_spec_inner, linear)
        # Store the REAL reduction basis U_k (N × n_red, N = n_a·n_e) so
        # distribution_irf/inequality_irf can project reduced-state deviations back to
        # the full (asset × income) distribution: d_dev = U_k · d̃ (#233). Previously
        # this was Matrix{T}(I, n_red, n_red), whose row count (n_red) never equalled
        # n_a·n_e, so the projection guard always failed and distribution IRFs were
        # identically zero.
        reduction_basis = U_k
        return HADSGESolution{T}(ss, dsge_sol, :reiter, spec, reduction_basis,
                                  _hh(spec).grid.total_individual_states, n_red,
                                  explained, nothing, C_obs, D_obs)

    elseif method === :krusell_smith
        # Extract KS-specific kwargs
        T_sim = get(kwargs, :T_sim, 11000)
        T_burn = get(kwargs, :T_burn, 1000)
        max_outer = get(kwargs, :max_outer, 20)
        rho_z = get(kwargs, :rho_z, 0.95)
        sigma_z = get(kwargs, :sigma_z, 0.007)
        rho_e = get(kwargs, :rho_e, get(_hh(spec).het_params, :rho_e, 0.9))
        sigma_e = get(kwargs, :sigma_e, get(_hh(spec).het_params, :sigma_e, 0.01))
        seed = get(kwargs, :seed, 1234)

        @info "Krusell–Smith: solving the PLM fixed point by simulation " *
              "(T_sim=$T_sim, max_outer=$max_outer) — this can take several minutes…"  # (KS/T174)
        raw = _krusell_smith_solve(ss, _hh(spec).individual, _hh(spec).grid, _hh(spec).income,
                                    _default_cobb_douglas_price_fn,
                                    _hh(spec).het_params;
                                    T_sim=T_sim, T_burn=T_burn,
                                    max_outer=max_outer,
                                    rho_z=rho_z, sigma_z=sigma_z,
                                    model=_hh(spec).model, rho_e=rho_e, sigma_e=sigma_e,
                                    seed=Int(seed))
        ks_manifest = capture_manifest(; seed=Int(seed), settings=Dict{String,Any}(
            "method" => "krusell_smith", "T_sim" => Int(T_sim), "T_burn" => Int(T_burn),
            "max_outer" => Int(max_outer), "rho_z" => Float64(rho_z),
            "sigma_z" => Float64(sigma_z)))
        return KrusellSmithSolution{T}(ss, raw.plm_coefficients, raw.r_squared,
                                        spec, raw.converged, raw.iterations;
                                        manifest=ks_manifest)
    else
        throw(ArgumentError(
            "solve: unknown HA-DSGE solution method :$method — use :ssj, :reiter, or :krusell_smith."))
    end
end
