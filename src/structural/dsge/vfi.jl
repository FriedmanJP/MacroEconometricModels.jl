# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# MacroEconometricModels.jl — Value Function Iteration (VFI)
#
# References:
#   Stokey, Lucas, Prescott (1989), Recursive Methods in Economic Dynamics
#   Howard (1960), Dynamic Programming and Markov Processes
#   Judd (1998), Numerical Methods in Economics, Ch. 12
#   Santos & Rust (2003), Convergence Properties of Policy Iteration

const _VFI_MISSING_MSG =
    "vfi_solver performs Bellman value-function iteration and requires " *
    "`utility` and `beta` (from `@model @optimize` or as keywords). " *
    "For Euler-equation time iteration use pfi_solver."

function _vfi_replace_symbol(ex, old::Symbol, new::Symbol)
    if ex === old
        return new
    elseif ex isa Expr
        return Expr(ex.head, Any[_vfi_replace_symbol(a, old, new) for a in ex.args]...)
    else
        return ex
    end
end

const _VFI_UTIL_OPS = Set{Symbol}((:+, :-, :*, :/, :^, :log, :exp, :sqrt, :min, :max,
                                   :abs, :inv, :one, :zero))

function _vfi_utility_unknowns(ex, allowed::Set{Symbol})
    unknown = Symbol[]
    if ex isa Symbol
        if !(ex in allowed) && !(ex in _VFI_UTIL_OPS)
            push!(unknown, ex)
        end
        return unknown
    end
    _walk_expr(ex) do node
        node.head === :call || return
        for a in node.args[2:end]
            if a isa Symbol && !(a in allowed) && !(a in _VFI_UTIL_OPS)
                push!(unknown, a)
            end
        end
    end
    return unique!(unknown)
end

"""Compile a utility payload into `u(c)` via zero-`eval` `TapeKernel` (or pass a Function through)."""
function _vfi_compile_utility(spec::_CompiledSpec{T}, utility, consumption) where {T}
    if utility isa Function
        return utility, consumption
    elseif utility isa Symbol
        isdefined(Base, utility) || throw(ArgumentError(
            "vfi_solver: utility :$utility is not a Base function"))
        return getfield(Base, utility), consumption
    elseif utility isa Expr || utility isa SymExpr
        cons = consumption
        cons === nothing && throw(ArgumentError(
            "vfi_solver: compound utility expression requires a consumption variable"))
        if utility isa Expr
            allowed = Set{Symbol}(vcat(spec.params, [cons]))
            unknown = _vfi_utility_unknowns(utility, allowed)
            isempty(unknown) || throw(ArgumentError(
                "vfi_solver: utility expression references unknown symbol(s) $unknown; " *
                "in scope: consumption :$cons and parameters $(spec.params)"))
        end
        se_raw = utility isa SymExpr ? utility : parse_symexpr(utility)
        var_set = Set{Symbol}((cons,))
        param_set = Set{Symbol}(spec.params)
        se_res = _resolve_symexpr(se_raw, var_set, Set{Symbol}(), param_set, Set{Symbol}();
                                  timeless=true, ctx="vfi_solver utility")
        p_idx = Dict{Symbol,Int}(spec.params[i] => i for i in eachindex(spec.params))
        k_u = compile_tape(SymExpr[se_res], Dict{Symbol,Int}(cons => 1),
                           Dict{Symbol,Int}(), p_idx;
                           n_endog=1, n_exog=0, n_params=length(spec.params))
        θ_vec = T[spec.param_values[p] for p in spec.params]
        empty_e = T[]
        n_regs = k_u.n_regs
        return (c -> begin
            cv = T[T(c)]
            F = Vector{T}(undef, 1)
            regs = Vector{T}(undef, n_regs)
            residual!(F, k_u, cv, cv, cv, empty_e, θ_vec; regs=regs)
            F[1]
        end), cons
    else
        throw(ArgumentError(
            "vfi_solver: utility must be a Function or compiled expression, got $(typeof(utility))"))
    end
end

"""
    vfi_solver(spec::_CompiledSpec{T}; utility, beta, kwargs...) -> ProjectionSolution{T}

Solve a representative-agent DSGE via **value-function iteration**: at each state node
maximize ``u + \\beta E[V]``, then apply Howard (1960) policy evaluation of ``V``.
This is not Euler time iteration; that algorithm is [`pfi_solver`](@ref).

# Required (spec or keywords)
- `utility`: `u(c)` if `consumption` is set, otherwise `u(y, y_lag, ε, θ)`
- `beta`: discount factor as a `Real` or a `Symbol` in `spec.param_values`

# Optional keyword arguments
- `transition`: `(x, a, ε, θ) → x′`. When omitted, inferred from `next_state`
- `control_bounds`: `(x, θ) → (a_lo, a_hi)`. When omitted, inferred from
  `constraints` / `variable_bound` or an SS collar of width `scale`
- `state_bounds::Union{Nothing,AbstractMatrix{<:Real}}=nothing`: explicit `nx × 2`
  per-state `[lower upper]` box overriding automatic bounds
- `next_state::Symbol=:auto`: how to infer `transition` when it is omitted.
  `:auto` uses `:residual` when control FOCs can be dropped (square leftover
  system), otherwise `:linear`. `:linear` = `G1`/`impact` after packing
  `y[states]=x`, `y[controls]=a` — this is rejected when those `G1` columns
  are numerically zero. `:residual` = drop residuals with `defines ∈ controls`
  — or a named `euler:` — and AD-Newton-solve the leftover with post-shock
  `(k_{t-1}, a_t)` state timing.
- `constraints`: `VariableBound`s used when inferring `control_bounds`
- `consumption::Union{Nothing,Symbol}=nothing`: if set, `utility` is `u(c::Real)`
- `controls`: choice-variable names; default is the non-state endogenous variables
- `outcome`: `(x, a, θ) → y` full endogenous vector; default fills states + controls
- `degree::Int=5`: Chebyshev degree used to export the policy (tensor path)
- `n_grid::Int=12`: uniform tensor nodes per state for the Bellman grid
  (tensor path only)
- `grid::Symbol=:auto`: `:tensor` (uniform nodes + multilinear `V̂`) or `:smolyak`
  (sparse nodes + Chebyshev-collocation `V̂`). `:auto` → `:tensor` for `nx ≤ 3`,
  `:smolyak` for `nx ≥ 4` (uniform `n_grid^nx` is intractable there)
- `smolyak_mu=2`: Smolyak level — scalar (isotropic `|l|₁ ≤ μ`) or `nx`-vector
  (anisotropic `Σ l_k/μ_k ≤ 1`).
- `quadrature::Symbol=:auto`: `:gauss_hermite`, `:monomial`, or `:auto`
- `n_quad::Int=5`: quadrature nodes per shock dimension
- `n_choice::Int=41`: line-search points on the control box (`:grid1d` only)
- `optimizer::Symbol=:auto`: Bellman RHS maximizer (`:auto`, `:grid1d`, `:fminbox_nm`, `:fminbox_lbfgs`)
- `optimizer_opts::NamedTuple=(;)`: options forwarded to `Optim.Options`
- `scale::Real=3.0`: state bounds = SS ± scale × σ (endogenous states widened further)
- `tol::Real=1e-8`: sup-norm tolerance on ``V``
- `max_iter::Int=500`: maximum VFI iterations
- `damping::Real=1.0`: mixing factor on ``V`` (1 = no damping)
- `anderson_m::Int=0`: optional safeguarded thin-QR Anderson acceleration depth on ``V``
- `howard_steps::Int=20`: parallel precomputed Howard policy-evaluation steps per iteration
- `threaded::Bool=true`: multi-thread the per-node maximization and Howard sweeps
- `verbose::Bool=false`: emit per-iteration `@info` progress when `true` (`@debug` otherwise)
- `initial_coeffs`: optional `n_vars × n_basis` warm-start policy coefficients (initializes `a_pol`)
"""
function vfi_solver(spec::_CompiledSpec{T};
                    utility=nothing,
                    beta=nothing,
                    transition=nothing,
                    control_bounds=nothing,
                    state_bounds::Union{Nothing,AbstractMatrix{<:Real}}=nothing,
                    next_state::Symbol=:auto,
                    constraints::Vector=Any[],
                    consumption::Union{Nothing,Symbol}=nothing,
                    controls::Union{Nothing,AbstractVector{Symbol}}=nothing,
                    outcome=nothing,
                    degree::Int=5,
                    n_grid::Int=12,
                    grid::Symbol=:auto,
                    smolyak_mu::Union{Integer,AbstractVector{<:Integer}}=2,
                    quadrature::Symbol=:auto,
                    n_quad::Int=5,
                    n_choice::Int=41,
                    optimizer::Symbol=:auto,
                    optimizer_opts::NamedTuple=(;),
                    scale::Real=3.0,
                    tol::Real=default_abstol(T),
                    max_iter::Int=500,
                    damping::Real=1.0,
                    anderson_m::Int=0,
                    howard_steps::Int=20,
                    threaded::Bool=true,
                    verbose::Bool=false,
                    allow_indeterminate::Bool=false,
                    initial_coeffs::Union{Nothing,AbstractMatrix{<:Real}}=nothing) where {T<:AbstractFloat}

    utility === nothing && spec.bellman_utility !== nothing &&
        (utility = spec.bellman_utility)
    beta === nothing && spec.bellman_beta !== nothing &&
        (beta = spec.bellman_beta)
    consumption === nothing && spec.bellman_consumption !== nothing &&
        (consumption = spec.bellman_consumption)
    controls === nothing && !isempty(spec.bellman_controls) &&
        (controls = spec.bellman_controls)

    (utility === nothing || beta === nothing) &&
        throw(ArgumentError(_VFI_MISSING_MSG))
    utility, consumption = _vfi_compile_utility(spec, utility, consumption)
    next_state in (:auto, :linear, :residual) || throw(ArgumentError(
        "next_state must be :auto, :linear, or :residual, got :$next_state"))

    n_choice >= 3 || throw(ArgumentError("n_choice must be ≥ 3, got $n_choice"))
    n_grid >= 3 || throw(ArgumentError("n_grid must be ≥ 3, got $n_grid"))
    howard_steps >= 0 || throw(ArgumentError("howard_steps must be ≥ 0"))
    anderson_m >= 0 || throw(ArgumentError("anderson_m must be ≥ 0"))
    (zero(T) < T(damping) <= one(T)) || throw(ArgumentError(
        "vfi_solver: damping must lie in (0, 1], got $damping"))

    grid in (:auto, :tensor, :smolyak) || throw(ArgumentError(
        "grid must be :tensor, :smolyak, or :auto, got :$grid"))

    n_eq = spec.n_endog
    n_eps = spec.n_exog
    ss = spec.steady_state
    isempty(ss) && throw(ArgumentError(
        "vfi_solver requires a computed steady state; call compute_steady_state first."))

    ld = linearize(spec)
    state_idx, control_idx = _state_control_indices(ld)
    nx = length(state_idx)
    nx > 0 || throw(ArgumentError("Model has no state variables — VFI requires at least one"))

    # Single _gensys_qz solve shared across state bounds, transition, and control bounds (#1059)
    result_1st = _gensys_qz(spec, ld)
    if !allow_indeterminate && (result_1st.eu[1] != 1 || result_1st.eu[2] != 1)
        reason = result_1st.eu[1] == 0 ? "no stable equilibrium exists (eu=$(result_1st.eu))" :
                                         "equilibrium is indeterminate / non-unique (eu=$(result_1st.eu))"
        throw(DSGESolveError(
            "vfi_solver: first-order model is not determinate — $reason. " *
            "Check Blanchard–Kahn / Sims determinacy conditions (or pass allow_indeterminate=true to override)."))
    end
    if !all(isfinite, result_1st.G) || !all(isfinite, result_1st.impact)
        throw(DSGESolveError(
            "vfi_solver: first-order solution produced non-finite policy matrices (eu=$(result_1st.eu))."))
    end
    G1 = result_1st.G
    impact = result_1st.impact
    part = _partition_state_indices(spec, ld, state_idx)

    if grid === :auto
        grid = nx <= 3 ? :tensor : :smolyak
    end
    use_smolyak = grid === :smolyak
    if use_smolyak
        _smolyak_level_vector(nx, smolyak_mu)
    else
        _ = smolyak_mu
    end

    ctrl_names = controls === nothing ? spec.endog[control_idx] : collect(controls)
    n_ctrl = length(ctrl_names)
    optimizer = _vfi_resolve_optimizer(optimizer, n_ctrl)
    if optimizer !== :grid1d
        _vfi_optimizer_options(optimizer, optimizer_opts)
    end
    ctrl_idx = [findfirst(==(nm), spec.endog) for nm in ctrl_names]
    any(isnothing, ctrl_idx) && throw(ArgumentError(
        "controls $ctrl_names are not all in spec.endog = $(spec.endog)"))
    ctrl_idx = Int[ctrl_idx...]

    if quadrature === :auto
        quadrature = n_eps <= 2 ? :gauss_hermite : :monomial
    end

    β = _vfi_resolve_beta(spec, beta)
    θ = spec.param_values
    ε_zero = zeros(T, n_eps)

    state_bounds_T = if state_bounds !== nothing
        size(state_bounds) == (nx, 2) || throw(ArgumentError(
            "vfi_solver: state_bounds must have size ($nx, 2), got $(size(state_bounds))"))
        sb = Matrix{T}(state_bounds)
        all(d -> isfinite(sb[d, 1]) && isfinite(sb[d, 2]) && sb[d, 1] < sb[d, 2], 1:nx) ||
            throw(ArgumentError("vfi_solver: each row of state_bounds must satisfy finite lo < hi"))
        sb
    else
        Matrix{T}(_vfi_state_bounds(spec, ld, state_idx, scale;
                                    result_1st=result_1st, part=part))
    end

    if use_smolyak
        smolyak_cache = _vfi_build_smolyak_grid(state_bounds_T, nx, smolyak_mu)
        nodes_phys = smolyak_cache.nodes
        n_nodes = size(nodes_phys, 1)
        V_shape = (n_nodes,)
        multi_indices = smolyak_cache.multi_indices
        n_basis = size(multi_indices, 1)
        nodes_unit = Matrix{T}(_scale_to_unit(nodes_phys, state_bounds_T))
        grids = Vector{Vector{T}}()
        basis_cheb = Matrix{T}(undef, 0, 0)
        nodes_phys_cheb = Matrix{T}(undef, 0, 0)
    else
        smolyak_cache = nothing
        grids, nodes_phys = _vfi_uniform_tensor(state_bounds_T, n_grid)
        n_nodes = size(nodes_phys, 1)
        V_shape = ntuple(_ -> n_grid, nx)

        nodes_unit_cheb, multi_indices = _tensor_grid(nx, degree)
        n_basis = size(multi_indices, 1)
        basis_cheb = Matrix{T}(_chebyshev_basis_multi(nodes_unit_cheb, multi_indices))
        nodes_phys_cheb = Matrix{T}(_scale_from_unit(nodes_unit_cheb, state_bounds_T))
        nodes_unit = Matrix{T}(_scale_to_unit(nodes_phys, state_bounds_T))
    end

    Sigma_e = Matrix{T}(I, max(n_eps, 1), max(n_eps, 1))
    if n_eps == 0
        quad_nodes = zeros(T, 1, 0)
        quad_weights = T[one(T)]
        quadrature = :none
    elseif quadrature === :gauss_hermite
        qn, qw = _gauss_hermite_scaled(n_quad, Sigma_e[1:n_eps, 1:n_eps])
        quad_nodes = Matrix{T}(qn)
        quad_weights = Vector{T}(qw)
    elseif quadrature === :monomial
        qn, qw = _monomial_nodes_weights(n_eps)
        quad_nodes = Matrix{T}(qn)
        quad_weights = Vector{T}(qw)
    else
        throw(ArgumentError("quadrature must be :gauss_hermite, :monomial, or :auto"))
    end

    if next_state === :auto
        next_state = try
            foc = _vfi_foc_indices(spec, collect(Symbol, ctrl_names))
            keep = setdiff(collect(1:spec.n_endog), foc)
            free = setdiff(collect(1:spec.n_endog), ctrl_idx)
            length(keep) == length(free) ? :residual : :linear
        catch e
            e isa ArgumentError || rethrow(e)
            :linear
        end
    end
    if next_state === :linear && transition === nothing &&
       _vfi_linear_is_blind(G1, state_idx, ctrl_idx)
        throw(ArgumentError(
            "vfi_solver: next_state=:linear is meaningless here — G1 columns for " *
            "controls $ctrl_names are numerically zero, so the Bellman transition " *
            "ignores the control. Pass transition= explicitly or next_state=:residual."))
    end

    if transition === nothing
        transition = _vfi_infer_transition(spec, state_idx, ctrl_idx, G1, impact, next_state;
                                           part=part)
    end
    if control_bounds === nothing
        control_bounds = _vfi_infer_control_bounds(spec, ctrl_idx, scale, constraints,
                                                   G1, impact)
    end

    V = fill(_vfi_init_value(spec, utility, consumption, β), V_shape)
    V_new = similar(V)
    V_raw = use_smolyak ? Vector{T}(undef, n_nodes) : Vector{T}(undef, 0)
    Vh = similar(V)

    # Wire initial_coeffs to warm-start a_pol (fallback to first-order linear policy; #1060)
    a_pol = zeros(T, n_nodes, n_ctrl)
    if initial_coeffs !== nothing
        size(initial_coeffs) == (n_eq, n_basis) || throw(DimensionMismatch(
            "vfi_solver: initial_coeffs has size $(size(initial_coeffs)), expected ($n_eq, $n_basis)."))
    end
    use_init_coeffs = initial_coeffs !== nothing
    init_c_mat = use_init_coeffs ? Matrix{T}(initial_coeffs) : Matrix{T}(undef, 0, 0)
    max_deg_init = isempty(multi_indices) ? 0 : maximum(multi_indices)
    b_init_buf = Vector{T}(undef, n_basis)
    t_init_buf = Matrix{T}(undef, max_deg_init + 1, nx)
    z_init_buf = Vector{T}(undef, nx)
    y_init_buf = Vector{T}(undef, n_eq)

    for j in 1:n_nodes
        used_warm = false
        if use_init_coeffs
            _proj_eval!(y_init_buf, b_init_buf, t_init_buf, z_init_buf,
                        init_c_mat, multi_indices, state_bounds_T, ss,
                        @view(nodes_phys[j, :]), max_deg_init)
            if all(k -> isfinite(y_init_buf[ctrl_idx[k]]), 1:n_ctrl)
                @inbounds for k in 1:n_ctrl
                    a_pol[j, k] = y_init_buf[ctrl_idx[k]]
                end
                used_warm = true
            end
        end
        if !used_warm
            x_dev = nodes_phys[j, :] .- ss[state_idx]
            y_lin = ss + G1[:, state_idx] * x_dev
            @inbounds for k in 1:n_ctrl
                a_pol[j, k] = y_lin[ctrl_idx[k]]
            end
        end
    end

    # Preallocate Howard evaluation buffers ONCE before outer VFI loop (#1059)
    active_q = Int[q for q in eachindex(quad_weights) if !iszero(quad_weights[q])]
    n_qa = length(active_q)
    u_howard = Vector{T}(undef, howard_steps > 0 ? n_nodes : 0)
    finite_howard = Vector{Bool}(undef, howard_steps > 0 ? n_nodes : 0)
    xp_howard = Array{T,3}(undef, nx, n_qa, howard_steps > 0 ? n_nodes : 0)
    B_howard = (use_smolyak && howard_steps > 0) ? Matrix{T}(undef, n_nodes, n_basis) : Matrix{T}(undef, 0, 0)
    pen_howard = (use_smolyak && howard_steps > 0) ? Vector{T}(undef, n_nodes) : Vector{T}(undef, 0)
    V_h_out = (use_smolyak && howard_steps > 0) ? Vector{T}(undef, n_nodes) : Vector{T}(undef, 0)

    # Safeguarded Anderson acceleration history on vec(V) (#1060)
    aa_history = anderson_m > 0 ? Vector{T}[] : nothing
    aa_residuals = anderson_m > 0 ? Vector{T}[] : nothing

    tol_T = T(tol)
    damp = T(damping)
    eff_damp = damp
    prev_sup_norm = T(Inf)
    consecutive_grow = 0
    converged = false
    iter = 0
    sup_norm = T(Inf)

    for k in 1:max_iter
        iter = k

        # Continuation-value evaluator over current V iterate, rebuilt BEFORE threaded loop
        Veval = _vfi_make_veval(smolyak_cache, V, grids, state_bounds_T)
        let Veval = Veval, V_new = V_new, a_pol = a_pol, part = part,
            nodes_phys = nodes_phys, spec = spec, utility = utility,
            consumption = consumption, transition = transition,
            control_bounds = control_bounds, outcome = outcome,
            ctrl_idx = ctrl_idx, state_idx = state_idx, β = β, θ = θ,
            ε_zero = ε_zero, quad_nodes = quad_nodes, quad_weights = quad_weights,
            n_choice = n_choice, optimizer = optimizer,
            optimizer_opts = optimizer_opts, n_ctrl = n_ctrl
            _parallel_for(n_nodes; threaded=threaded, greedy=true) do j
                vj, aj = _vfi_maximize(
                    nodes_phys[j, :], a_pol[j, :], spec, utility, consumption,
                    transition, control_bounds, outcome, ctrl_idx, state_idx,
                    β, θ, ε_zero, Veval,
                    quad_nodes, quad_weights, n_choice;
                    optimizer=optimizer, optimizer_opts=optimizer_opts, part=part)
                V_new[j] = vj
                @inbounds for ci in 1:n_ctrl
                    a_pol[j, ci] = aj[ci]
                end
            end
        end

        # Precomputed parallel Howard policy evaluation (#1059):
        # Evaluate u_j and transition(x_j, a_pol[j], ε_q, θ) ONCE before the howard_steps loop.
        if howard_steps > 0
            let u_howard = u_howard, finite_howard = finite_howard, xp_howard = xp_howard,
                B_howard = B_howard, pen_howard = pen_howard, a_pol = a_pol,
                active_q = active_q, part = part, smolyak_cache = smolyak_cache,
                nodes_phys = nodes_phys, spec = spec, utility = utility,
                consumption = consumption, outcome = outcome, ctrl_idx = ctrl_idx,
                state_idx = state_idx, transition = transition, θ = θ, ε_zero = ε_zero,
                n_qa = n_qa, n_eps = n_eps, quad_nodes = quad_nodes,
                quad_weights = quad_weights, nx = nx, use_smolyak = use_smolyak,
                n_basis = n_basis
                _parallel_for(n_nodes; threaded=threaded, greedy=true) do j
                    xj = Vector{T}(@view nodes_phys[j, :])
                    aj = Vector{T}(@view a_pol[j, :])
                    uj = _vfi_reward(xj, aj, spec, utility, consumption, outcome,
                                     ctrl_idx, state_idx, transition, θ, ε_zero; part=part)
                    ok = isfinite(uj)
                    u_howard[j] = uj
                    if ok
                        for aq in 1:n_qa
                            q = active_q[aq]
                            ε_q = n_eps == 0 ? T[] : Vector{T}(@view quad_nodes[q, :])
                            xp = Vector{T}(transition(xj, aj, ε_q, θ))
                            if !all(isfinite, xp)
                                ok = false
                                break
                            end
                            @inbounds for d in 1:nx
                                xp_howard[d, aq, j] = xp[d]
                            end
                        end
                    end
                    finite_howard[j] = ok
                    if use_smolyak
                        if ok
                            b_acc = zeros(T, n_basis)
                            b_tmp = Vector{T}(undef, n_basis)
                            t_tmp = Matrix{T}(undef, smolyak_cache.max_deg + 1, nx)
                            pen_acc = zero(T)
                            for aq in 1:n_qa
                                wq = quad_weights[active_q[aq]]
                                pen_q = _smolyak_basis_and_penalty!(
                                    b_tmp, t_tmp, smolyak_cache, @view(xp_howard[:, aq, j]))
                                pen_acc += wq * pen_q
                                @inbounds for bi in 1:n_basis
                                    b_acc[bi] += wq * b_tmp[bi]
                                end
                            end
                            @inbounds for bi in 1:n_basis
                                B_howard[j, bi] = b_acc[bi]
                            end
                            pen_howard[j] = pen_acc
                        else
                            @inbounds for bi in 1:n_basis
                                B_howard[j, bi] = zero(T)
                            end
                            pen_howard[j] = zero(T)
                        end
                    end
                end
            end

            if use_smolyak
                for _h in 1:howard_steps
                    c_h = smolyak_cache.F \ vec(V_new)
                    all(isfinite, c_h) || break
                    mul!(V_h_out, B_howard, c_h)
                    @inbounds for j in 1:n_nodes
                        if finite_howard[j]
                            V_new[j] = u_howard[j] + β * (V_h_out[j] - pen_howard[j])
                        end
                    end
                end
            else
                for _h in 1:howard_steps
                    copyto!(Vh, V_new)
                    Veval_h = _vfi_make_veval(nothing, Vh, grids, state_bounds_T)
                    let Veval_h = Veval_h, V_new = V_new, u_howard = u_howard,
                        finite_howard = finite_howard, xp_howard = xp_howard,
                        active_q = active_q, n_qa = n_qa, quad_weights = quad_weights,
                        β = β
                        _parallel_for(n_nodes; threaded=threaded) do j
                            finite_howard[j] || return nothing
                            ev = zero(T)
                            @inbounds for aq in 1:n_qa
                                wq = quad_weights[active_q[aq]]
                                ev += wq * Veval_h(@view(xp_howard[:, aq, j]))
                            end
                            V_new[j] = u_howard[j] + β * ev
                            return nothing
                        end
                    end
                end
            end
        end

        if use_smolyak
            copyto!(V_raw, V_new)
        end

        # Measure true undamped Bellman residual ||T(V) - V||_∞ BEFORE damping (A12)
        sup_norm = _vfi_sup_diff(V_new, V)

        if eff_damp < one(T)
            @. V_new = (one(T) - eff_damp) * V + eff_damp * V_new
        end

        sup_damped = _vfi_sup_diff(V_new, V)

        # Smolyak Lebesgue non-contraction safeguard: automatic damping backoff on sustained growth (#1060)
        if use_smolyak && k > 2 && isfinite(sup_norm) && isfinite(prev_sup_norm)
            if sup_norm > T(1.5) * prev_sup_norm
                consecutive_grow += 1
                if consecutive_grow >= 2
                    eff_damp = max(T(0.25), T(0.5) * eff_damp)
                    @. V_new = (one(T) - eff_damp) * V + eff_damp * V_raw
                    sup_damped = _vfi_sup_diff(V_new, V)
                    consecutive_grow = 0
                    if aa_history !== nothing
                        empty!(aa_history)
                        empty!(aa_residuals)
                    end
                end
            elseif sup_norm < prev_sup_norm
                consecutive_grow = 0
            end
        end

        # Optional safeguarded thin-QR Anderson acceleration on V (#1060)
        if anderson_m > 0 && isfinite(sup_norm)
            v_old_vec = copy(vec(V))
            r_vec = vec(V_new) .- v_old_vec
            push!(aa_history, v_old_vec)
            push!(aa_residuals, r_vec)
            if length(aa_history) >= 2
                v_mix = _anderson_step(aa_history, aa_residuals, anderson_m)
                if all(isfinite, v_mix) &&
                   maximum(abs, v_mix .- v_old_vec) <= T(10) * max(sup_damped, tol_T)
                    copyto!(vec(V_new), v_mix)
                else
                    empty!(aa_history)
                    empty!(aa_residuals)
                end
            end
            while length(aa_history) > anderson_m + 1
                popfirst!(aa_history)
                popfirst!(aa_residuals)
            end
        end

        copyto!(V, V_new)
        prev_sup_norm = sup_norm

        if verbose
            @info "VFI iteration $k: ||ΔV||_∞ = $sup_norm"
        elseif get_log_level() <= Logging.Debug
            with_log_level(() -> @debug("VFI iteration $k: ||ΔV||_∞ = $sup_norm"), Logging.Debug)
        else
            @debug "VFI iteration $k: ||ΔV||_∞ = $sup_norm"
        end

        if isfinite(sup_norm) && sup_norm < tol_T
            converged = true
            break
        end
    end

    if !converged
        _warn_nonconvergence("vfi_solver", iter, max_iter; metric=sup_norm)
    end

    # Static auxiliary/multiplier equations (e.g., `@optimize` λ_budget = 1/c)
    # solved cleanly during policy export so max_euler_error sees exact multipliers (#1134).
    aux_ctx = _vfi_build_aux_static_spec(spec, ctrl_idx, state_idx;
                                         has_outcome=(outcome !== nothing))

    if use_smolyak
        y_nodes = zeros(T, n_nodes, n_eq)
        for j in 1:n_nodes
            x = nodes_phys[j, :]
            y_nodes[j, :] = _vfi_pack_y(x, a_pol[j, :], spec, outcome, ctrl_idx,
                                       state_idx, transition, θ, ε_zero;
                                       part=part, aux_ctx=aux_ctx)
        end
        coeffs = Matrix{T}(transpose(smolyak_cache.F \ (y_nodes .- transpose(ss))))
        V_coeffs = Vector{T}(smolyak_cache.F \ vec(V))
        smolyak_levels = smolyak_cache.levels
        grid_out = :smolyak
        degree_out = maximum(smolyak_levels)
    else
        # Export Chebyshev policy by polishing directly at each Chebyshev physical node
        # against the converged smooth C² value interpolant (eliminating grid-to-Chebyshev
        # policy interpolation loss; #1134).
        Veval_final = _vfi_make_veval(nothing, V, grids, state_bounds_T)
        n_cheb = size(nodes_phys_cheb, 1)
        y_cheb = zeros(T, n_cheb, n_eq)
        V_cheb = zeros(T, n_cheb)
        a_pol_views = [reshape(@view(a_pol[:, kc]), V_shape) for kc in 1:n_ctrl]
        a_seed = Vector{T}(undef, n_ctrl)
        for j in 1:n_cheb
            x = Vector{T}(@view nodes_phys_cheb[j, :])
            for kc in 1:n_ctrl
                a_seed[kc] = _vfi_multilinear_scalar(grids, a_pol_views[kc], x, state_bounds_T)
            end
            _, a_star = _vfi_maximize(
                x, a_seed, spec, utility, consumption,
                transition, control_bounds, outcome, ctrl_idx, state_idx,
                β, θ, ε_zero, Veval_final,
                quad_nodes, quad_weights, n_choice;
                optimizer=optimizer, optimizer_opts=optimizer_opts, part=part)
            a_use = all(isfinite, a_star) ? a_star : a_seed
            y_cheb[j, :] = _vfi_pack_y(x, a_use, spec, outcome, ctrl_idx, state_idx,
                                       transition, θ, ε_zero; part=part, aux_ctx=aux_ctx)
            V_cheb[j] = Veval_final(x)
        end
        F_cheb = factorize(basis_cheb)
        coeffs = Matrix{T}(transpose(F_cheb \ (y_cheb .- transpose(ss))))
        V_coeffs = Vector{T}(F_cheb \ V_cheb)
        smolyak_levels = zeros(Int, 0, 0)
        grid_out = :tensor
        degree_out = degree
    end

    return ProjectionSolution{T}(
        coeffs,
        state_bounds_T,
        grid_out,
        degree_out,
        Matrix{T}(nodes_unit),
        sup_norm,
        n_basis,
        multi_indices,
        quadrature,
        spec,
        ld,
        impact,
        ss,
        state_idx,
        control_idx,
        converged,
        iter,
        :vfi;
        value_fn=reshape(vec(V), n_nodes, 1),
        value_coefficients=V_coeffs,
        smolyak_levels=smolyak_levels,
        state_timing=:post_shock,
    )
end

function _vfi_sup_diff(A::AbstractArray{T}, B::AbstractArray{T}) where {T<:AbstractFloat}
    sup_norm = zero(T)
    @inbounds for i in eachindex(A)
        d = abs(A[i] - B[i])
        if !isfinite(d)
            return T(Inf)
        elseif d > sup_norm
            sup_norm = d
        end
    end
    return sup_norm
end

function _vfi_resolve_beta(spec::_CompiledSpec{T}, beta) where {T}
    if beta isa Symbol
        haskey(spec.param_values, beta) || throw(ArgumentError(
            "beta = :$beta is not in spec.param_values $(collect(keys(spec.param_values)))"))
        b = T(spec.param_values[beta])
    else
        b = T(beta)
    end
    zero(T) < b < one(T) || throw(ArgumentError("beta must lie in (0, 1), got $b"))
    return b
end

function _vfi_init_value(spec::_CompiledSpec{T}, utility, consumption, β::T) where {T}
    ss = spec.steady_state
    c0 = if consumption !== nothing
        i = findfirst(==(consumption), spec.endog)
        i === nothing ? ss[1] : ss[i]
    else
        ss[1]
    end
    c0 = max(c0, T(1e-8))
    u0 = try
        T(utility(c0))
    catch
        T(utility(ss, ss, zeros(T, spec.n_exog), spec.param_values))
    end
    return u0 / (one(T) - β)
end

"""
State box for Bellman VFI (scale-aware, exogenous-safe; #1060).

`_compute_state_bounds` uses a 10%-of-SS floor around the deterministic SS.
Widens **endogenous predetermined states** (such as capital) to `[0.2 * ss, 2.0 * ss]`
(or `[ss + log(0.2), ss + log(2.0)]` for log-scaled variables) while keeping
**exogenous states** (such as level-form TFP with `z_ss = 1.0`) at their ergodic
`SS ± scale × σ` bounds instead of blowing them up via `ss > 0.5`.
"""
function _vfi_state_bounds(spec::_CompiledSpec{T}, ld, state_idx, scale;
                           result_1st=nothing, part=nothing) where {T}
    bounds = _compute_state_bounds(spec, ld, state_idx, scale; result_1st=result_1st)
    part_use = part === nothing ? _partition_state_indices(spec, ld, state_idx) : part
    endo_set = Set{Int}(part_use.endo_idx)
    ss = spec.steady_state
    scales = (spec.compiled !== nothing && length(spec.compiled.scale) == spec.n_endog) ?
             spec.compiled.scale : nothing
    for (i, si) in enumerate(state_idx)
        si in endo_set || continue
        is_log = scales !== nothing && scales[si] === :log
        # Respect caller's `scale` box when ergodic variance is non-trivial, applying only
        # a well-conditioned ±25% collar so log-utility/capital curvature stays smooth (#1134).
        if is_log
            bounds[i, 1] = min(bounds[i, 1], ss[si] + log(T(0.75)))
            bounds[i, 2] = max(bounds[i, 2], ss[si] + log(T(1.25)))
        elseif ss[si] > zero(T)
            bounds[i, 1] = min(bounds[i, 1], T(0.75) * ss[si])
            bounds[i, 2] = max(bounds[i, 2], T(1.25) * ss[si])
        end
    end
    return bounds
end

function _vfi_uniform_tensor(bounds::AbstractMatrix{T}, n_grid::Int) where {T}
    nx = size(bounds, 1)
    grids = [collect(range(bounds[d, 1], bounds[d, 2]; length=n_grid)) for d in 1:nx]
    n_nodes = n_grid^nx
    nodes = zeros(T, n_nodes, nx)
    # First dimension is fastest (matches vec(reshape(..., n_grid, n_grid, ...)))
    for idx in 0:(n_nodes - 1)
        rem = idx
        for d in 1:nx
            j = rem % n_grid
            rem = div(rem, n_grid)
            nodes[idx + 1, d] = grids[d][j + 1]
        end
    end
    return grids, nodes
end

"""
    evaluate_value(sol::ProjectionSolution{T}, x_state::AbstractVector) -> T

Evaluate the stored Bellman value function at a state vector of levels.

Requires a value-function iteration solution (`sol.method === :vfi`) with a non-empty `value_fn`,
supporting both tensor-product multilinear interpolation and Smolyak sparse-grid evaluation.

# Arguments
- `sol::ProjectionSolution{T}`: VFI solution containing stored value function values or Smolyak coefficients.
- `x_state::AbstractVector`: state vector in levels of length `nstates(sol)`.

# Returns
- `T`: interpolated Bellman value ``V(x_{\\text{state}})``.

# Throws
- `ArgumentError`: if `sol.value_fn` is empty, `length(x_state) != nstates(sol)`, or Smolyak coefficients are missing.

# See Also
[`vfi_solver`](@ref), [`ProjectionSolution`](@ref), [`evaluate_policy`](@ref)
"""
function evaluate_value(sol::ProjectionSolution{T}, x_state::AbstractVector) where {T}
    isempty(sol.value_fn) && throw(ArgumentError(
        "evaluate_value: no value function stored on this solution " *
        "(method = $(sol.method)). Solve with vfi_solver / method=:vfi."))
    length(x_state) == nstates(sol) || throw(ArgumentError(
        "x_state must have $(nstates(sol)) elements"))
    nx = nstates(sol)
    n_nodes = size(sol.value_fn, 1)
    if sol.grid_type === :smolyak
        length(sol.value_coefficients) == size(sol.multi_indices, 1) ||
            throw(ArgumentError(
                "evaluate_value: Smolyak solution is missing value_coefficients"))
        itp = VSmolyakInterpolant{T}(Matrix{T}(sol.state_bounds),
                                     sol.multi_indices,
                                     Vector{T}(sol.value_coefficients))
        return itp(Vector{T}(x_state))
    end
    n_grid = round(Int, n_nodes^(1 / nx))
    n_grid^nx == n_nodes || throw(ArgumentError(
        "evaluate_value: value_fn length $n_nodes is not a tensor power of $nx states"))
    grids = [collect(range(sol.state_bounds[d, 1], sol.state_bounds[d, 2];
                           length=n_grid)) for d in 1:nx]
    V = reshape(sol.value_fn, ntuple(_ -> n_grid, nx)...)
    itp = _vfi_make_veval(nothing, V, grids, sol.state_bounds)
    return itp(Vector{T}(x_state))
end

# =============================================================================
# Smooth C² Not-a-Knot Uniform Cubic B-Spline Tensor Interpolant (#1134)
# =============================================================================

struct _VCubicTensorInterpolant{T<:AbstractFloat,N}
    coeffs::Array{T,N}
    grids::Vector{Vector{T}}
    lo::Vector{T}
    inv_h::Vector{T}
    span::Vector{T}
    m::Int
end

function _vfi_cubic_bspline_lu(::Type{T}, m::Int) where {T<:AbstractFloat}
    n = m + 2
    M = zeros(T, n, n)
    # Row 1: not-a-knot at knot 2 (S'''_0 == S'''_1)
    M[1, 1] = one(T); M[1, 2] = -T(4); M[1, 3] = T(6); M[1, 4] = -T(4); M[1, 5] = one(T)
    # Rows 2..(m+1): interpolation (c[i] + 4 c[i+1] + c[i+2]) / 6 == y[i]
    inv6 = one(T) / T(6)
    four6 = T(4) / T(6)
    @inbounds for i in 1:m
        M[i + 1, i] = inv6
        M[i + 1, i + 1] = four6
        M[i + 1, i + 2] = inv6
    end
    # Row m+2: not-a-knot at knot m-1 (S'''_{m-3} == S'''_{m-2})
    M[n, n - 4] = one(T); M[n, n - 3] = -T(4); M[n, n - 2] = T(6)
    M[n, n - 1] = -T(4); M[n, n] = one(T)
    return lu(M)
end

function _vfi_cubic_prefilter(V::AbstractArray{T,N}, F_1d) where {T<:AbstractFloat,N}
    m = size(V, 1)
    n = m + 2
    cur = Array{T}(V)
    rhs = zeros(T, n)
    for dim in 1:N
        pre = n^(dim - 1)
        post = m^(N - dim)
        src = reshape(cur, pre, m, post)
        dst = Array{T,3}(undef, pre, n, post)
        @inbounds for p in 1:post, q in 1:pre
            rhs[1] = zero(T)
            for i in 1:m
                rhs[i + 1] = src[q, i, p]
            end
            rhs[n] = zero(T)
            sol = F_1d \ rhs
            for i in 1:n
                dst[q, i, p] = sol[i]
            end
        end
        cur = dst
    end
    return reshape(cur, ntuple(_ -> n, N))
end

@inline function _vfi_cubic_weights_1d(lo::T, inv_h::T, span::T, m::Int, xd::T) where {T<:AbstractFloat}
    hi = lo + span
    pen = zero(T)
    if xd < lo
        pen = T(50) * (lo - xd) / max(span, eps(T))
        u = zero(T)
    elseif xd > hi
        pen = T(50) * (xd - hi) / max(span, eps(T))
        u = T(m - 1)
    else
        u = (xd - lo) * inv_h
    end
    k = clamp(floor(Int, u) + 1, 1, m - 1)
    t = clamp(u - T(k - 1), zero(T), one(T))
    om = one(T) - t
    t2 = t * t
    t3 = t2 * t
    inv6 = one(T) / T(6)
    w0 = (om * om * om) * inv6
    w1 = (T(3) * t3 - T(6) * t2 + T(4)) * inv6
    w2 = (-T(3) * t3 + T(3) * t2 + T(3) * t + one(T)) * inv6
    w3 = t3 * inv6
    return k, w0, w1, w2, w3, pen
end

function (itp::_VCubicTensorInterpolant{T,N})(x::AbstractVector{T}) where {T<:AbstractFloat,N}
    C = itp.coeffs
    m = itp.m
    s2 = m + 2
    @inbounds if N == 1
        k1, w0, w1, w2, w3, p1 = _vfi_cubic_weights_1d(itp.lo[1], itp.inv_h[1], itp.span[1], m, x[1])
        return w0 * C[k1] + w1 * C[k1 + 1] + w2 * C[k1 + 2] + w3 * C[k1 + 3] - p1
    elseif N == 2
        k1, a0, a1, a2, a3, p1 = _vfi_cubic_weights_1d(itp.lo[1], itp.inv_h[1], itp.span[1], m, x[1])
        k2, b0, b1, b2, b3, p2 = _vfi_cubic_weights_1d(itp.lo[2], itp.inv_h[2], itp.span[2], m, x[2])
        c0 = (k2 - 1) * s2 + k1
        r0 = a0 * C[c0] + a1 * C[c0 + 1] + a2 * C[c0 + 2] + a3 * C[c0 + 3]
        c1 = c0 + s2
        r1 = a0 * C[c1] + a1 * C[c1 + 1] + a2 * C[c1 + 2] + a3 * C[c1 + 3]
        c2 = c1 + s2
        r2 = a0 * C[c2] + a1 * C[c2 + 1] + a2 * C[c2 + 2] + a3 * C[c2 + 3]
        c3 = c2 + s2
        r3 = a0 * C[c3] + a1 * C[c3 + 1] + a2 * C[c3 + 2] + a3 * C[c3 + 3]
        return b0 * r0 + b1 * r1 + b2 * r2 + b3 * r3 - (p1 + p2)
    elseif N == 3
        k1, a0, a1, a2, a3, p1 = _vfi_cubic_weights_1d(itp.lo[1], itp.inv_h[1], itp.span[1], m, x[1])
        k2, b0, b1, b2, b3, p2 = _vfi_cubic_weights_1d(itp.lo[2], itp.inv_h[2], itp.span[2], m, x[2])
        k3, d0, d1, d2, d3, p3 = _vfi_cubic_weights_1d(itp.lo[3], itp.inv_h[3], itp.span[3], m, x[3])
        s3 = s2 * s2
        acc = zero(T)
        dw = (d0, d1, d2, d3)
        bw = (b0, b1, b2, b3)
        for o3 in 0:3
            base3 = (k3 - 1 + o3) * s3 + (k2 - 1) * s2 + k1
            plane = zero(T)
            for o2 in 0:3
                c_b = base3 + o2 * s2
                plane += bw[o2 + 1] * (a0 * C[c_b] + a1 * C[c_b + 1] + a2 * C[c_b + 2] + a3 * C[c_b + 3])
            end
            acc += dw[o3 + 1] * plane
        end
        return acc - (p1 + p2 + p3)
    else
        # General N >= 4 fallback
        ks = Vector{Int}(undef, N)
        ws = Matrix{T}(undef, 4, N)
        pen = zero(T)
        for d in 1:N
            kd, w0, w1, w2, w3, pd = _vfi_cubic_weights_1d(itp.lo[d], itp.inv_h[d], itp.span[d], m, x[d])
            ks[d] = kd
            ws[1, d] = w0; ws[2, d] = w1; ws[3, d] = w2; ws[4, d] = w3
            pen += pd
        end
        strides_c = Vector{Int}(undef, N)
        sc = 1
        for d in 1:N
            strides_c[d] = sc
            sc *= s2
        end
        base_idx = 1
        for d in 1:N
            base_idx += (ks[d] - 1) * strides_c[d]
        end
        val = zero(T)
        ntot = 1 << (2 * N)
        for mask in 0:(ntot - 1)
            wt = one(T)
            lin = base_idx
            rem = mask
            for d in 1:N
                o = rem & 3
                rem >>= 2
                lin += o * strides_c[d]
                wt *= ws[o + 1, d]
            end
            val += wt * C[lin]
        end
        return val - pen
    end
end

function _vfi_interp_V(V::AbstractArray{T}, grids::Vector{Vector{T}},
                       state_bounds::AbstractMatrix{T}, x::AbstractVector{T}) where {T}
    return _vfi_multilinear_scalar(grids, V, x, state_bounds)
end

"""
    _vfi_make_veval(cache, V, grids, state_bounds) -> evaluator

Build the continuation-value evaluator over the current `V` iterate, fresh
every outer VFI iteration BEFORE the threaded node loop. On `:tensor` grids
with `n_grid >= 4`, constructs a smooth C² not-a-knot cubic B-spline tensor
interpolant (#1134); falls back to multilinear interpolation for `n_grid < 4`.
"""
function _vfi_make_veval(::Nothing, V::AbstractArray{T,N}, grids::Vector{Vector{T}},
                         state_bounds::AbstractMatrix{T}) where {T<:AbstractFloat,N}
    m = isempty(grids) ? 0 : length(grids[1])
    if m >= 4 && all(g -> length(g) == m, grids) && all(isfinite, V)
        lo = T[grids[d][1] for d in 1:N]
        span = T[grids[d][end] - grids[d][1] for d in 1:N]
        if all(>(eps(T)), span)
            inv_h = T[T(m - 1) / span[d] for d in 1:N]
            F_1d = _vfi_cubic_bspline_lu(T, m)
            C_bs = _vfi_cubic_prefilter(V, F_1d)
            return _VCubicTensorInterpolant{T,N}(C_bs, grids, lo, inv_h, span, m)
        end
    end
    return xp -> _vfi_interp_V(V, grids, state_bounds, xp)
end
function _vfi_make_veval(cache::VFISmolyakCache{T}, V::AbstractArray{T},
                         grids::Vector{Vector{T}},
                         state_bounds::AbstractMatrix{T}) where {T}
    return build_V_interpolant(cache, V)
end

@inline function _vfi_bracket_1d(g::Vector{T}, xd::T) where {T<:AbstractFloat}
    n = length(g)
    @inbounds begin
        g1 = g[1]
        gn = g[n]
        if xd < g1
            span = gn - g1
            return 1, zero(T), T(50) * (g1 - xd) / max(span, eps(T))
        elseif xd > gn
            span = gn - g1
            return max(n - 1, 1), (n > 1 ? one(T) : zero(T)), T(50) * (xd - gn) / max(span, eps(T))
        else
            i = clamp(searchsortedlast(g, xd), 1, max(n - 1, 1))
            w = if n > 1
                den = g[i + 1] - g[i]
                den > zero(T) ? (xd - g[i]) / den : zero(T)
            else
                zero(T)
            end
            return i, w, zero(T)
        end
    end
end

"""
Zero-allocation strided linear-index multilinear interpolator with boundary penalty
(eliminates `2^nx` `Vector{Int}` allocations and dynamic `V[I...]` splats; #1059).
"""
function _vfi_multilinear_scalar(grids::Vector{Vector{T}}, V::AbstractArray{T},
                                 x::AbstractVector{T},
                                 state_bounds::AbstractMatrix{T}) where {T}
    nx = length(grids)
    @inbounds if nx == 1
        i1, w1, p1 = _vfi_bracket_1d(grids[1], x[1])
        return (one(T) - w1) * V[i1] + w1 * V[i1 + 1] - p1
    elseif nx == 2
        i1, w1, p1 = _vfi_bracket_1d(grids[1], x[1])
        i2, w2, p2 = _vfi_bracket_1d(grids[2], x[2])
        s2 = length(grids[1])
        b = i1 + (i2 - 1) * s2
        om1 = one(T) - w1
        v0 = om1 * V[b] + w1 * V[b + 1]
        v1 = om1 * V[b + s2] + w1 * V[b + s2 + 1]
        return (one(T) - w2) * v0 + w2 * v1 - (p1 + p2)
    elseif nx == 3
        i1, w1, p1 = _vfi_bracket_1d(grids[1], x[1])
        i2, w2, p2 = _vfi_bracket_1d(grids[2], x[2])
        i3, w3, p3 = _vfi_bracket_1d(grids[3], x[3])
        s2 = length(grids[1])
        s3 = s2 * length(grids[2])
        b0 = i1 + (i2 - 1) * s2 + (i3 - 1) * s3
        b1 = b0 + s3
        om1 = one(T) - w1
        om2 = one(T) - w2
        v00 = om1 * V[b0] + w1 * V[b0 + 1]
        v10 = om1 * V[b0 + s2] + w1 * V[b0 + s2 + 1]
        v01 = om1 * V[b1] + w1 * V[b1 + 1]
        v11 = om1 * V[b1 + s2] + w1 * V[b1 + s2 + 1]
        v0 = om2 * v00 + w2 * v10
        v1 = om2 * v01 + w2 * v11
        return (one(T) - w3) * v0 + w3 * v1 - (p1 + p2 + p3)
    elseif nx == 4
        i1, w1, p1 = _vfi_bracket_1d(grids[1], x[1])
        i2, w2, p2 = _vfi_bracket_1d(grids[2], x[2])
        i3, w3, p3 = _vfi_bracket_1d(grids[3], x[3])
        i4, w4, p4 = _vfi_bracket_1d(grids[4], x[4])
        s2 = length(grids[1])
        s3 = s2 * length(grids[2])
        s4 = s3 * length(grids[3])
        b00 = i1 + (i2 - 1) * s2 + (i3 - 1) * s3 + (i4 - 1) * s4
        om1 = one(T) - w1
        om2 = one(T) - w2
        om3 = one(T) - w3
        # Face i4
        b = b00
        v000 = om1 * V[b] + w1 * V[b + 1]
        v100 = om1 * V[b + s2] + w1 * V[b + s2 + 1]
        v010 = om1 * V[b + s3] + w1 * V[b + s3 + 1]
        v110 = om1 * V[b + s2 + s3] + w1 * V[b + s2 + s3 + 1]
        f0 = om3 * (om2 * v000 + w2 * v100) + w3 * (om2 * v010 + w2 * v110)
        # Face i4 + 1
        b = b00 + s4
        v001 = om1 * V[b] + w1 * V[b + 1]
        v101 = om1 * V[b + s2] + w1 * V[b + s2 + 1]
        v011 = om1 * V[b + s3] + w1 * V[b + s3 + 1]
        v111 = om1 * V[b + s2 + s3] + w1 * V[b + s2 + s3 + 1]
        f1 = om3 * (om2 * v001 + w2 * v101) + w3 * (om2 * v011 + w2 * v111)
        return (one(T) - w4) * f0 + w4 * f1 - (p1 + p2 + p3 + p4)
    end

    # General strided linear-index path for nx >= 5 (zero V[I...] splatting)
    wgt = Vector{T}(undef, nx)
    st = Vector{Int}(undef, nx)
    base_idx = 1
    stride_cur = 1
    pen = zero(T)
    @inbounds for d in 1:nx
        i_d, w_d, p_d = _vfi_bracket_1d(grids[d], x[d])
        wgt[d] = w_d
        st[d] = stride_cur
        base_idx += (i_d - 1) * stride_cur
        stride_cur *= length(grids[d])
        pen += p_d
    end
    val = zero(T)
    ncorn = 1 << nx
    @inbounds for mask in 0:(ncorn - 1)
        wt = one(T)
        lin = base_idx
        for d in 1:nx
            if ((mask >> (d - 1)) & 1) == 1
                lin += st[d]
                wt *= wgt[d]
            else
                wt *= (one(T) - wgt[d])
            end
        end
        val += wt * V[lin]
    end
    return val - pen
end

function _vfi_expected_V(x::AbstractVector{T}, a::AbstractVector{T},
                         transition, θ, Veval,
                         quad_nodes::AbstractMatrix{T},
                         quad_weights::AbstractVector{T};
                         t_buf::Union{Nothing,Matrix{T}}=nothing) where {T}
    ev = zero(T)
    nq = length(quad_weights)
    n_eps = size(quad_nodes, 2)
    is_smol = Veval isa VSmolyakInterpolant{T}
    buf = (is_smol && t_buf === nothing) ?
          Matrix{T}(undef, Veval.max_deg + 1, size(Veval.state_bounds, 1)) : t_buf
    for q in 1:nq
        w = quad_weights[q]
        iszero(w) && continue
        ε = n_eps == 0 ? T[] : vec(@view quad_nodes[q, :])
        xp = Vector{T}(transition(x, a, ε, θ))
        # Unconverged or out-of-domain transition yields -Inf (#1060)
        all(isfinite, xp) || return T(-Inf)
        vq = is_smol ? Veval(xp, buf) : T(Veval(xp))
        isfinite(vq) || return vq
        ev += w * vq
    end
    return ev
end

function _vfi_reward(x, a, spec::_CompiledSpec{T}, utility, consumption,
                     outcome, ctrl_idx, state_idx, transition, θ,
                     ε::AbstractVector{T}; part=nothing) where {T}
    if consumption !== nothing
        # Direct control lookup even when n_ctrl > 1 (avoids redundant transition call; #1059)
        c_pos = nothing
        @inbounds for (k, ci) in enumerate(ctrl_idx)
            if spec.endog[ci] === consumption && k <= length(a)
                c_pos = k
                break
            end
        end
        c = if c_pos !== nothing
            a[c_pos]
        else
            y = _vfi_pack_y(x, a, spec, outcome, ctrl_idx, state_idx,
                            transition, θ, ε; part=part)
            all(isfinite, y) || return T(-Inf)
            i = findfirst(==(consumption), spec.endog)
            i === nothing ? a[1] : y[i]
        end
        c_T = T(c)
        # Infeasible consumption returns -Inf instead of flat u(1e-12) floor (#1060)
        (!isfinite(c_T) || c_T <= zero(T)) && return T(-Inf)
        val = try
            T(utility(c_T))
        catch e
            (e isa DomainError || e isa InexactError) && return T(-Inf)
            rethrow(e)
        end
        return val
    end
    y = _vfi_pack_y(x, a, spec, outcome, ctrl_idx, state_idx, transition, θ, ε; part=part)
    all(isfinite, y) || return T(-Inf)
    y_lag = copy(spec.steady_state)
    @inbounds for (i, si) in enumerate(state_idx)
        i <= length(x) && (y_lag[si] = x[i])
    end
    val = try
        T(utility(y, y_lag, ε, θ))
    catch e
        (e isa DomainError || e isa InexactError) && return T(-Inf)
        rethrow(e)
    end
    return val
end

function _vfi_expr_mentions_any(ex, syms::Set{Symbol})::Bool
    ex isa Symbol && return ex in syms
    if ex isa SymExpr
        (ex.kind === :var || ex.kind === :ref) && ex.name in syms && return true
        for a in ex.args
            _vfi_expr_mentions_any(a, syms) && return true
        end
        return false
    elseif ex isa Expr
        for a in ex.args
            _vfi_expr_mentions_any(a, syms) && return true
        end
    end
    return false
end

function _vfi_build_aux_static_spec(spec::_CompiledSpec{T},
                                    ctrl_idx::Vector{Int},
                                    state_idx::Vector{Int};
                                    has_outcome::Bool=false) where {T}
    known = Set{Int}(vcat(ctrl_idx, state_idx))
    aux_free = Int[i for i in 1:spec.n_endog if !(i in known)]
    isempty(aux_free) && return nothing
    ctx = _build_dsge_kernel_ctx(spec)
    use_sparsity = spec.compiled isa CompiledEconomy
    # When `outcome` comes from `vfi_solver(::Economy)` (`out_fn`), non-auxiliary
    # static variables (e.g. output y, labor n) are already solved by non-FOC
    # equations, while auxiliary FOC multipliers (e.g. λ_budget) remain at SS.
    # Isolate static equations mentioning `ce.is_auxiliary` variables first.
    if has_outcome && use_sparsity
        ce = spec.compiled::CompiledEconomy
        aux_only = Int[i for i in aux_free if ce.is_auxiliary[i]]
        if !isempty(aux_only)
            foc_eqs = Int[ieq for ieq in 1:spec.n_endog
                          if !ctx.has_lead[ieq] &&
                             any(i -> ce.sparsity.S_cur[ieq, i], aux_only)]
            if length(foc_eqs) == length(aux_only)
                return (ctx=ctx, aux_eqs=foc_eqs, aux_free=aux_only)
            end
        end
    end
    aux_syms = Set{Symbol}(spec.endog[i] for i in aux_free)
    aux_eqs = Int[ieq for ieq in 1:spec.n_endog
                  if !ctx.has_lead[ieq] && (
                      use_sparsity ?
                      any(i -> spec.compiled.sparsity.S_cur[ieq, i], aux_free) :
                      _vfi_expr_mentions_any(spec.equations[ieq].expr, aux_syms)
                  )]
    length(aux_eqs) == length(aux_free) || return nothing
    return (ctx=ctx, aux_eqs=aux_eqs, aux_free=aux_free)
end

function _vfi_pack_y(x, a, spec::_CompiledSpec{T}, outcome, ctrl_idx, state_idx,
                     transition, θ, ε::AbstractVector{T};
                     part=nothing, aux_ctx=nothing) where {T}
    if outcome !== nothing
        y = Vector{T}(outcome(x, a, θ))
        if aux_ctx === nothing || !all(isfinite, y)
            return y
        end
    else
        y = copy(spec.steady_state)
        @inbounds for (i, ci) in enumerate(ctrl_idx)
            i <= length(a) && (y[ci] = a[i])
        end
        if part !== nothing && !isempty(part.exog_pos)
            # Exogenous state is observed post-shock in period t: y[exog] = x[exog_pos] (#1060)
            @inbounds for (r, ii) in enumerate(part.exog_pos)
                ii <= length(x) && (y[part.exog_idx[r]] = x[ii])
            end
            if !isempty(part.endo_pos)
                xp = transition(x, a, ε, θ)
                all(isfinite, xp) || return fill(T(NaN), spec.n_endog)
                @inbounds for (r, ii) in enumerate(part.endo_pos)
                    ii <= length(xp) && (y[part.endo_idx[r]] = xp[ii])
                end
            end
        else
            xp = transition(x, a, ε, θ)
            all(isfinite, xp) || return fill(T(NaN), spec.n_endog)
            @inbounds for (i, si) in enumerate(state_idx)
                i <= length(xp) && (y[si] = xp[i])
            end
        end
    end
    # Solve static auxiliary/multiplier FOC equations (e.g. λ_budget = 1/c; #1134)
    if aux_ctx !== nothing
        y_lag = copy(spec.steady_state)
        if part !== nothing && !isempty(part.endo_pos)
            @inbounds for (r, ii) in enumerate(part.endo_pos)
                ii <= length(x) && (y_lag[part.endo_idx[r]] = x[ii])
            end
        else
            @inbounds for (i, si) in enumerate(state_idx)
                i <= length(x) && (y_lag[si] = x[i])
            end
        end
        y_sol, ok_aux = _vfi_newton_keep_status(
            y, y_lag, spec, ε, aux_ctx.aux_eqs, aux_ctx.aux_free; ctx=aux_ctx.ctx)
        if ok_aux && all(isfinite, y_sol)
            y = y_sol
        end
    end
    return y
end

function _vfi_eval_action(x, a, spec, utility, consumption, transition, outcome,
                          ctrl_idx, state_idx, β, θ, ε_zero, Veval,
                          quad_nodes, quad_weights;
                          part=nothing, t_buf=nothing)
    u = _vfi_reward(x, a, spec, utility, consumption, outcome, ctrl_idx,
                    state_idx, transition, θ, ε_zero; part=part)
    # Short-circuit infeasible / non-finite period reward before running quadrature (#1059, #1060)
    isfinite(u) || return u
    ev = _vfi_expected_V(x, a, transition, θ, Veval, quad_nodes, quad_weights; t_buf=t_buf)
    isfinite(ev) || return ev
    return u + β * ev
end

const _VFI_OPTIMIZERS = (:auto, :grid1d, :fminbox_nm, :fminbox_lbfgs)

"""
    _vfi_resolve_optimizer(optimizer, n_ctrl) -> Symbol

Resolve `optimizer=:auto` to `:grid1d` for a single control and `:fminbox_nm`
for a control vector; validate explicit choices (`:grid1d` needs `m == 1`).
"""
function _vfi_resolve_optimizer(optimizer::Symbol, n_ctrl::Integer)
    optimizer in _VFI_OPTIMIZERS || throw(ArgumentError(
        "optimizer must be one of $(collect(_VFI_OPTIMIZERS)), got :$optimizer"))
    optimizer === :auto && return n_ctrl == 1 ? :grid1d : :fminbox_nm
    if optimizer === :grid1d && n_ctrl != 1
        throw(ArgumentError(
            "optimizer=:grid1d supports one continuous control (got $n_ctrl). " *
            "Use optimizer=:fminbox_nm (or :fminbox_lbfgs for smooth problems)."))
    end
    return optimizer
end

"""
    _vfi_optimizer_options(optimizer, optimizer_opts) -> NamedTuple

Map user `optimizer_opts` onto `_minimize_box` keyword options.
"""
function _vfi_optimizer_options(optimizer::Symbol, optimizer_opts::NamedTuple)
    allowed = (:iterations, :x_tol, :f_tol, :g_tol, :show_trace)
    for k in keys(optimizer_opts)
        k in allowed || throw(ArgumentError(
            "unknown optimizer_opts key :$k (allowed: $allowed)"))
    end
    default_iter = optimizer === :fminbox_lbfgs ? 100 : 200
    return (
        iterations = Int(get(optimizer_opts, :iterations, default_iter)),
        x_abstol = Float64(get(optimizer_opts, :x_tol, 1e-8)),
        f_reltol = Float64(get(optimizer_opts, :f_tol, 1e-8)),
        g_tol = Float64(get(optimizer_opts, :g_tol, 1e-8)),
        show_trace = Bool(get(optimizer_opts, :show_trace, false)),
    )
end

"""Nudge a warm-start vector into the strict interior of `[lo, hi]`, as `Fminbox` requires."""
function _vfi_nudge_interior(a_start::AbstractVector{T}, lo::AbstractVector{T},
                             hi::AbstractVector{T}) where {T}
    x0 = Vector{T}(undef, length(lo))
    @inbounds for i in eachindex(lo)
        span = hi[i] - lo[i]
        δ = max(T(1e-8), T(1e-6) * max(abs(hi[i]), abs(lo[i]), one(T)))
        δ = min(δ, T(0.25) * max(span, eps(T)))
        x0[i] = clamp(T(a_start[i]), lo[i] + δ, hi[i] - δ)
    end
    return x0
end

"""Best of a small deterministic seed set for the single Fminbox run."""
function _vfi_best_seed(a_start::AbstractVector{T}, rhs,
                        lo::AbstractVector{T}, hi::AbstractVector{T}) where {T}
    m = length(lo)
    seeds = Vector{Vector{T}}()
    push!(seeds, _vfi_nudge_interior(a_start, lo, hi))
    push!(seeds, _vfi_nudge_interior(T.(0.5 .* (lo .+ hi)), lo, hi))
    if m <= 3
        for mask in 0:(2^m - 1)
            corner = Vector{T}(undef, m)
            for i in 1:m
                corner[i] = ((mask >> (i - 1)) & 1) == 1 ? hi[i] : lo[i]
            end
            push!(seeds, _vfi_nudge_interior(corner, lo, hi))
        end
    else
        for i in 1:m
            for v in (lo[i], hi[i])
                pt = T.(0.5 .* (lo .+ hi))
                pt[i] = v
                push!(seeds, _vfi_nudge_interior(pt, lo, hi))
            end
        end
    end
    best_seed = seeds[1]
    best_v = rhs(best_seed)
    for s in seeds[2:end]
        v = rhs(s)
        if isfinite(v) && (!isfinite(best_v) || v > best_v)
            best_v = v
            best_seed = s
        end
    end
    return best_seed, best_v
end

function _vfi_maximize(x, a_guess, spec::_CompiledSpec{T}, utility, consumption,
                       transition, control_bounds, outcome, ctrl_idx, state_idx,
                       β, θ, ε_zero, Veval,
                       quad_nodes, quad_weights, n_choice;
                       optimizer::Symbol=:auto,
                       optimizer_opts::NamedTuple=(;),
                       part=nothing) where {T}
    lo_hi = control_bounds(x, θ)
    lo = T.(_vfi_bound_vector(lo_hi[1], length(ctrl_idx)))
    hi = T.(_vfi_bound_vector(lo_hi[2], length(ctrl_idx)))
    for i in eachindex(lo)
        hi[i] < lo[i] && ((lo[i], hi[i]) = (hi[i], lo[i]))
        hi[i] == lo[i] && (hi[i] = lo[i] + T(1e-8))
    end
    t_buf = Veval isa VSmolyakInterpolant{T} ?
            Matrix{T}(undef, Veval.max_deg + 1, size(Veval.state_bounds, 1)) : nothing
    opt = _vfi_resolve_optimizer(optimizer, length(ctrl_idx))
    if opt === :grid1d
        return _vfi_maximize_grid1d(x, a_guess, spec, utility, consumption,
                                    transition, outcome, ctrl_idx, state_idx,
                                    β, θ, ε_zero, Veval,
                                    quad_nodes, quad_weights, n_choice,
                                    lo[1], hi[1]; part=part, t_buf=t_buf)
    end
    return _vfi_maximize_fminbox(x, a_guess, spec, utility, consumption,
                                 transition, outcome, ctrl_idx, state_idx,
                                 β, θ, ε_zero, Veval,
                                 quad_nodes, quad_weights,
                                 lo, hi, opt, optimizer_opts; part=part, t_buf=t_buf)
end

function _vfi_maximize_grid1d(x, a_guess, spec::_CompiledSpec{T}, utility, consumption,
                              transition, outcome, ctrl_idx, state_idx,
                              β, θ, ε_zero, Veval,
                              quad_nodes, quad_weights, n_choice,
                              lo::T, hi::T; part=nothing, t_buf=nothing) where {T}
    hi < lo && ((lo, hi) = (hi, lo))
    hi == lo && (hi = lo + T(1e-8))

    best_val = T(-Inf)
    best_a = T[clamp(length(a_guess) >= 1 ? a_guess[1] : (lo + hi) / 2, lo, hi)]
    a_buf = Vector{T}(undef, 1)

    @inbounds for i in 1:n_choice
        t = n_choice == 1 ? T(0.5) : T(i - 1) / T(n_choice - 1)
        a_buf[1] = lo + t * (hi - lo)
        val = _vfi_eval_action(x, a_buf, spec, utility, consumption, transition,
                               outcome, ctrl_idx, state_idx, β, θ, ε_zero,
                               Veval, quad_nodes, quad_weights;
                               part=part, t_buf=t_buf)
        if isfinite(val) && val > best_val
            best_val = val
            best_a[1] = a_buf[1]
        end
    end

    if !isfinite(best_val)
        best_a[1] = (lo + hi) / 2
        best_val = _vfi_eval_action(x, best_a, spec, utility, consumption,
                                    transition, outcome, ctrl_idx, state_idx,
                                    β, θ, ε_zero, Veval, quad_nodes, quad_weights;
                                    part=part, t_buf=t_buf)
        return best_val, best_a
    end

    step = (hi - lo) / T(max(n_choice - 1, 1))
    glo = max(lo, best_a[1] - step)
    ghi = min(hi, best_a[1] + step)

    # Brent's parabolic + golden-section 1D maximization polish (converges superlinearly
    # to 1e-11 on smooth C² cubic-spline Bellman RHS; #1134).
    c_gold = T(0.5) * (T(3) - sqrt(T(5)))
    a_br = glo
    b_br = ghi
    x_br = best_a[1]
    w_br = x_br
    v_br = x_br
    fx = best_val
    fw = fx
    fv = fx
    d_br = zero(T)
    e_br = zero(T)
    for _ in 1:40
        xm = T(0.5) * (a_br + b_br)
        tol1 = T(1e-11) * abs(x_br) + T(1e-13)
        tol2 = T(2) * tol1
        abs(x_br - xm) <= (tol2 - T(0.5) * (b_br - a_br)) && break
        use_golden = true
        u_br = xm
        if abs(e_br) > tol1 && isfinite(fx) && isfinite(fw) && isfinite(fv)
            r = (x_br - w_br) * (fx - fv)
            q = (x_br - v_br) * (fx - fw)
            p = (x_br - v_br) * q - (x_br - w_br) * r
            q = T(2) * (q - r)
            if q > zero(T)
                p = -p
            else
                q = -q
            end
            etemp = e_br
            e_br = d_br
            if abs(p) < abs(T(0.5) * q * etemp) &&
               p > q * (a_br - x_br) && p < q * (b_br - x_br)
                d_br = p / q
                u_br = x_br + d_br
                if (u_br - a_br) < tol2 || (b_br - u_br) < tol2
                    d_br = x_br < xm ? tol1 : -tol1
                end
                use_golden = false
            end
        end
        if use_golden
            e_br = x_br >= xm ? (a_br - x_br) : (b_br - x_br)
            d_br = c_gold * e_br
        end
        u_br = abs(d_br) >= tol1 ? (x_br + d_br) : (x_br + (d_br > zero(T) ? tol1 : -tol1))
        u_br = clamp(u_br, lo, hi)
        a_buf[1] = u_br
        fu = _vfi_eval_action(x, a_buf, spec, utility, consumption, transition,
                              outcome, ctrl_idx, state_idx, β, θ, ε_zero,
                              Veval, quad_nodes, quad_weights; part=part, t_buf=t_buf)
        if isfinite(fu) && fu >= fx
            if u_br >= x_br
                a_br = x_br
            else
                b_br = x_br
            end
            v_br = w_br; fv = fw
            w_br = x_br; fw = fx
            x_br = u_br; fx = fu
        else
            if u_br < x_br
                a_br = u_br
            else
                b_br = u_br
            end
            if isfinite(fu) && (fu >= fw || w_br == x_br)
                v_br = w_br; fv = fw
                w_br = u_br; fw = fu
            elseif isfinite(fu) && (fu >= fv || v_br == x_br || v_br == w_br)
                v_br = u_br; fv = fu
            end
        end
    end
    best_a[1] = x_br
    best_val = fx
    return best_val, best_a
end

function _vfi_maximize_fminbox(x, a_guess, spec, utility, consumption,
                               transition, outcome, ctrl_idx, state_idx,
                               β, θ, ε_zero, Veval,
                               quad_nodes, quad_weights,
                               lo::AbstractVector{T}, hi::AbstractVector{T},
                               opt::Symbol, optimizer_opts::NamedTuple;
                               part=nothing, t_buf=nothing) where {T}
    m = length(lo)
    rhs(a) = try
        _vfi_eval_action(x, a, spec, utility, consumption, transition,
                         outcome, ctrl_idx, state_idx, β, θ, ε_zero,
                         Veval, quad_nodes, quad_weights; part=part, t_buf=t_buf)
    catch e
        (e isa DomainError || e isa InexactError) && return T(-Inf)
        rethrow(e)
    end
    obj(a) = begin
        v = rhs(a)
        isfinite(v) ? -v : T(Inf)
    end
    a_start = length(a_guess) >= m ? Vector{T}(a_guess[1:m]) :
              fill(T(0.5) * (lo[1] + hi[1]), m)
    for i in (length(a_guess) + 1):m
        a_start[i] = T(0.5) * (lo[i] + hi[i])
    end
    (all(isfinite, lo) && all(isfinite, hi)) || throw(ArgumentError(
        "optimizer=:$opt needs finite control bounds (got lo=$lo, hi=$hi); " *
        "pass control_bounds= explicitly with finite box."))
    x0, seed_val = _vfi_best_seed(a_start, rhs, lo, hi)
    if !isfinite(seed_val)
        return seed_val, x0
    end
    options = _vfi_optimizer_options(opt, optimizer_opts)
    best_a, best_val = try
        result = _minimize_box(obj, Vector{Float64}(lo), Vector{Float64}(hi),
                               Vector{Float64}(x0); method=opt, ad=:fd, options...)
        cand_a = T.(result.minimizer)
        cand_v = -T(result.minimum)
        (isfinite(cand_v) && cand_v >= seed_val) ? (cand_a, cand_v) : (x0, seed_val)
    catch e
        (e isa DomainError || e isa InexactError) || rethrow(e)
        (x0, seed_val)
    end
    return best_val, best_a
end

_vfi_bound_scalar(x::Number) = x
_vfi_bound_scalar(x::AbstractArray) = x[1]

"""Normalize one side of `control_bounds` output to a length-`m` vector."""
function _vfi_bound_vector(x::Number, m::Integer)
    return fill(x, Int(m))
end
function _vfi_bound_vector(x::AbstractArray, m::Integer)
    v = vec(collect(x))
    length(v) == 1 && return fill(v[1], Int(m))
    length(v) == Int(m) || throw(ArgumentError(
        "control_bounds side has length $(length(v)) for $m controls"))
    return v
end

# =============================================================================
# Infer transition / control_bounds from _CompiledSpec (#658, #1059, #1060)
# =============================================================================

"""Indices of FOC residuals to drop for `next_state=:residual`."""
function _vfi_foc_indices(spec::_CompiledSpec, ctrl_names::Vector{Symbol})
    foc = Int[]
    missing = Symbol[]
    for c in ctrl_names
        idxs = findall(eq -> eq.defines === c, spec.equations)
        if length(idxs) == 1
            push!(foc, idxs[1])
        elseif length(idxs) > 1
            throw(ArgumentError(
                "next_state=:residual: multiple equations define control :$c"))
        else
            push!(missing, c)
        end
    end
    if !isempty(missing)
        euler_idxs = findall(eq -> eq.name === :euler, spec.equations)
        if length(missing) == 1 && length(euler_idxs) == 1 && !(euler_idxs[1] in foc)
            push!(foc, euler_idxs[1])
        else
            throw(ArgumentError(
                "next_state=:residual requires a defining equation for each " *
                "control (defines ∈ $ctrl_names) or a named euler:; missing $missing"))
        end
    end
    return sort!(unique!(foc))
end

"""
    _vfi_newton_keep_status(y, y_lag, spec, ε, keep, free; ...) -> (y_sol, converged)

Solve the leftover subset `keep` of structural residuals for `y[free]` via damped
Newton using `TapeKernel` + exact ForwardDiff Jacobian + `lu!` (with column-pivoted QR
fallback) and backtracking line search (#1059, #1060).
"""
function _vfi_newton_keep_status(y_in::Vector{T}, y_lag::Vector{T}, spec::_CompiledSpec{T},
                                 ε::AbstractVector{T}, keep::Vector{Int},
                                 free::Vector{Int};
                                 y_lead::Union{Nothing,Vector{T}}=nothing,
                                 ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing,
                                 newton_tol::Real=1e-10, newton_max::Int=50) where {T}
    ctx_use = ctx === nothing ? _build_dsge_kernel_ctx(spec) : ctx
    n_eq = spec.n_endog
    n_k = length(keep)
    n_f = length(free)
    y = copy(y_in)
    n_f == 0 && return (y, true)

    R = Vector{T}(undef, n_k)
    R_trial = Vector{T}(undef, n_k)
    F_full = Vector{T}(undef, n_eq)
    regs = Vector{T}(undef, ctx_use.n_regs)
    J = Matrix{T}(undef, n_k, n_f)
    y_trial = copy(y)
    ε_use = Vector{T}(ε)
    ε_eff = (ctx_use.use_kernel && !ctx_use.is_identity_L && !isempty(ε_use)) ?
            (ctx_use.L_ε * ε_use) : ε_use

    function _eval_keep!(R_out::Vector{T}, y_pt::Vector{T})
        yl_pt = y_lead === nothing ? y_pt : y_lead
        if ctx_use.use_kernel
            ok = _eval_residual_ctx!(F_full, ctx_use, spec, y_pt, y_lag, yl_pt, ε_use, regs)
            ok || return false
            @inbounds for (i, ieq) in enumerate(keep)
                v = F_full[ieq]
                isfinite(v) || return false
                R_out[i] = v
            end
            return true
        else
            θ = spec.param_values
            @inbounds for (i, ieq) in enumerate(keep)
                v = try
                    _eval_spec_residual(spec, ieq, y_pt, y_lag, yl_pt, ε_use, θ)
                catch e
                    (e isa DomainError || e isa InexactError) && return false
                    rethrow(e)
                end
                isfinite(v) || return false
                R_out[i] = v
            end
            return true
        end
    end

    function _eval_keep_jac!(J_out::Matrix{T}, y_pt::Vector{T}, R_curr::Vector{T})
        if ctx_use.use_kernel
            k = ctx_use.kernel
            θ_full = ctx_use.θ_full
            try
                xf0 = T[y_pt[fi] for fi in free]
                J_ad = ForwardDiff.jacobian(xf0) do xf
                    D = eltype(xf)
                    yc = Vector{D}(undef, n_eq)
                    @inbounds for idx in 1:n_eq
                        yc[idx] = D(y_pt[idx])
                    end
                    @inbounds for (j, fi) in enumerate(free)
                        yc[fi] = xf[j]
                    end
                    yf = y_lead === nothing ? yc : y_lead
                    F_all = residual(k, yc, y_lag, yf, ε_eff, θ_full)
                    D[F_all[ieq] for ieq in keep]
                end
                if all(isfinite, J_ad)
                    copyto!(J_out, J_ad)
                    return true
                end
            catch e
                (e isa DomainError || e isa InexactError || e isa MethodError || e isa TypeError) || rethrow(e)
            end
        end
        # Local FD fallback
        h = max(T(1e-7), sqrt(eps(T)))
        y_fd = copy(y_pt)
        Fp_k = Vector{T}(undef, n_k)
        @inbounds for j in 1:n_f
            fi = free[j]
            yj = y_fd[fi]
            hj = h * max(one(T), abs(yj))
            y_fd[fi] = yj + hj
            ok_fd = _eval_keep!(Fp_k, y_fd)
            y_fd[fi] = yj
            ok_fd || return false
            for i in 1:n_k
                J_out[i, j] = (Fp_k[i] - R_curr[i]) / hj
            end
        end
        return all(isfinite, J_out)
    end

    _eval_keep!(R, y) || return (y, false)
    maximum(abs, R) < newton_tol && return (y, true)
    curr_norm = norm(R)

    for _ in 1:newton_max
        _eval_keep_jac!(J, y, R) || return (y, false)
        delta = if n_f == 1 && n_k == 1
            abs(J[1, 1]) > eps(T) || return (y, false)
            T[-R[1] / J[1, 1]]
        else
            F_lu = lu(J; check=false)
            issuccess(F_lu) ? -(F_lu \ R) : -(qr(J, ColumnNorm()) \ R)
        end
        all(isfinite, delta) || return (y, false)

        alpha = one(T)
        accepted = false
        for _ls in 1:10
            copyto!(y_trial, y)
            @inbounds for j in 1:n_f
                y_trial[free[j]] = y[free[j]] + alpha * delta[j]
            end
            if _eval_keep!(R_trial, y_trial)
                t_norm = norm(R_trial)
                if isfinite(t_norm) && t_norm < curr_norm
                    copyto!(y, y_trial)
                    copyto!(R, R_trial)
                    curr_norm = t_norm
                    accepted = true
                    break
                end
            end
            alpha *= T(0.5)
        end
        accepted || return (y, false)
        maximum(abs, R) < newton_tol && return (y, true)
    end

    return (y, maximum(abs, R) < newton_tol)
end

"""
Newton-solve leftover residuals, holding `y[fixed]` and updating `y[free]`.
Upgraded to `TapeKernel` + ForwardDiff + `lu!` + line search (#1059).
"""
function _vfi_newton_keep(y::Vector{T}, y_lag::Vector{T}, spec::_CompiledSpec{T},
                          ε::AbstractVector{T}, keep::Vector{Int},
                          free::Vector{Int};
                          y_lead::Union{Nothing,Vector{T}}=nothing,
                          ctx::Union{Nothing,_DSGEKernelCtx{T}}=nothing,
                          newton_tol::Real=1e-10, newton_max::Int=50) where {T}
    y_sol, _ = _vfi_newton_keep_status(y, y_lag, spec, ε, keep, free;
                                       y_lead=y_lead, ctx=ctx,
                                       newton_tol=newton_tol, newton_max=newton_max)
    return y_sol
end

function _vfi_linear_is_blind(G1::AbstractMatrix{T}, state_idx, ctrl_idx) where {T}
    isempty(ctrl_idx) && return false
    nrm = norm(G1)
    nrmc = norm(view(G1, state_idx, ctrl_idx))
    return nrmc < T(1e-10) * max(nrm, eps(T))
end

function _vfi_infer_transition(spec::_CompiledSpec{T}, state_idx::Vector{Int},
                               ctrl_idx::Vector{Int}, G1::AbstractMatrix{T},
                               impact::AbstractMatrix{T},
                               next_state::Symbol;
                               part=nothing) where {T}
    ss = spec.steady_state
    nx = length(state_idx)
    if next_state === :linear
        return function (x, a, ε, _)
            y = copy(ss)
            @inbounds for (i, si) in enumerate(state_idx)
                i <= length(x) && (y[si] = x[i])
            end
            @inbounds for (i, ci) in enumerate(ctrl_idx)
                i <= length(a) && (y[ci] = a[i])
            end
            x′ = zeros(T, nx)
            @inbounds for (i, si) in enumerate(state_idx)
                val = ss[si]
                for j in eachindex(y)
                    val += G1[si, j] * (y[j] - ss[j])
                end
                for k in eachindex(ε)
                    val += impact[si, k] * ε[k]
                end
                x′[i] = val
            end
            return x′
        end
    elseif next_state === :residual
        ctrl_names = spec.endog[ctrl_idx]
        foc = _vfi_foc_indices(spec, collect(Symbol, ctrl_names))
        keep = setdiff(collect(1:spec.n_endog), foc)
        free = setdiff(collect(1:spec.n_endog), ctrl_idx)
        length(keep) == length(free) || throw(ArgumentError(
            "next_state=:residual: leftover residuals ($(length(keep))) ≠ " *
            "free variables ($(length(free))) after dropping control FOCs"))

        ctx = _build_dsge_kernel_ctx(spec)
        if any(ieq -> ctx.has_lead[ieq], keep)
            @warn "vfi_solver next_state=:residual: leftover non-FOC transition equation(s) " *
                  "contain forward-looking lead variables (approximated at y_lead = y); " *
                  "pass an explicit `transition=` or use `pfi_solver` for forward-looking transitions."
        end

        ε_buf_n = spec.n_exog
        ε_zero_local = zeros(T, ε_buf_n)

        # Split post-shock exogenous state timing (k_{t-1}, a_t) -> (k_t(k_{t-1}, a_t, c_t), a_{t+1}(a_t, ε_{t+1})) (#1060)
        can_split = part !== nothing && !isempty(part.exog_idx) &&
                    all(r -> r in keep, part.exog_eq_idx) &&
                    all(v -> v in free, part.exog_idx)
        if can_split
            endo_keep = setdiff(keep, part.exog_eq_idx)
            endo_free = setdiff(free, part.exog_idx)
            exog_keep = copy(part.exog_eq_idx)
            exog_free = copy(part.exog_idx)
            endo_pos = copy(part.endo_pos)
            endo_idx = copy(part.endo_idx)
            exog_pos = copy(part.exog_pos)
            exog_idx = copy(part.exog_idx)

            return function (x, a, ε, _)
                # Step 1: period-t endogenous transition (k_t given k_{t-1}, realized a_t, control c_t)
                y_lag = copy(ss)
                y_cur = copy(ss)
                @inbounds for (r, ii) in enumerate(endo_pos)
                    if ii <= length(x)
                        y_lag[endo_idx[r]] = x[ii]
                        y_cur[endo_idx[r]] = x[ii]
                    end
                end
                @inbounds for (r, ii) in enumerate(exog_pos)
                    if ii <= length(x)
                        y_cur[exog_idx[r]] = x[ii]   # observed period-t exogenous state a_t
                    end
                end
                @inbounds for (i, ci) in enumerate(ctrl_idx)
                    i <= length(a) && (y_cur[ci] = a[i])
                end
                y_cur, ok_endo = _vfi_newton_keep_status(
                    y_cur, y_lag, spec, ε_zero_local, endo_keep, endo_free; ctx=ctx)
                ok_endo || return fill(T(NaN), nx)

                # Step 2: period-(t+1) exogenous transition (a_{t+1} given a_t and ε_{t+1})
                y_lag_ex = copy(ss)
                y_next_ex = copy(ss)
                @inbounds for (r, ii) in enumerate(exog_pos)
                    if ii <= length(x)
                        y_lag_ex[exog_idx[r]] = x[ii]
                        y_next_ex[exog_idx[r]] = x[ii]
                    end
                end
                ε_use = length(ε) == ε_buf_n ? Vector{T}(ε) : T[ε...; zeros(T, ε_buf_n - length(ε))]
                y_next_ex, ok_exog = _vfi_newton_keep_status(
                    y_next_ex, y_lag_ex, spec, ε_use, exog_keep, exog_free; ctx=ctx)
                ok_exog || return fill(T(NaN), nx)

                x_next = Vector{T}(undef, nx)
                @inbounds for (r, ii) in enumerate(endo_pos)
                    x_next[ii] = y_cur[endo_idx[r]]
                end
                @inbounds for (r, ii) in enumerate(exog_pos)
                    x_next[ii] = y_next_ex[exog_idx[r]]
                end
                return x_next
            end
        end

        return function (x, a, ε, _)
            y_lag = copy(ss)
            y = copy(ss)
            @inbounds for (i, si) in enumerate(state_idx)
                if i <= length(x)
                    y_lag[si] = x[i]
                    y[si] = x[i]
                end
            end
            @inbounds for (i, ci) in enumerate(ctrl_idx)
                i <= length(a) && (y[ci] = a[i])
            end
            ε_use = length(ε) == ε_buf_n ? Vector{T}(ε) : T[ε...; zeros(T, ε_buf_n - length(ε))]
            y_sol, ok = _vfi_newton_keep_status(y, y_lag, spec, ε_use, keep, free; ctx=ctx)
            ok || return fill(T(NaN), nx)
            return T[y_sol[si] for si in state_idx]
        end
    else
        throw(ArgumentError("next_state must be :linear or :residual, got :$next_state"))
    end
end

"""
Infer a per-control box on the VFI controls: `variable_bound` / `constraints`
when present, otherwise an SS collar of half-width `scale × σ` (Lyapunov, with
floor), computed independently per control.
"""
function _vfi_infer_control_bounds(spec::_CompiledSpec{T}, ctrl_idx::Vector{Int},
                                   scale::Real, constraints::Vector,
                                   G1::AbstractMatrix{T},
                                   impact::AbstractMatrix{T}) where {T}
    Var_y = try
        solve_lyapunov(G1, impact)
    catch
        zeros(T, spec.n_endog, spec.n_endog)
    end
    lo_v = Vector{T}(undef, length(ctrl_idx))
    hi_v = Vector{T}(undef, length(ctrl_idx))
    for (k, ci) in enumerate(ctrl_idx)
        ss_c = spec.steady_state[ci]
        lo = T(-Inf)
        hi = T(Inf)
        cname = spec.endog[ci]
        for c in constraints
            if c isa VariableBound && c.var_name === cname
                c.lower !== nothing && (lo = T(c.lower))
                c.upper !== nothing && (hi = T(c.upper))
            end
        end
        sigma_c = sqrt(max(Var_y[ci, ci], zero(T)))
        half = max(T(scale) * sigma_c, T(0.5) * abs(ss_c), T(0.1))
        if !isfinite(lo)
            lo = ss_c > zero(T) ? max(T(1e-8), ss_c - half) : ss_c - half
        end
        if !isfinite(hi)
            hi = ss_c + half
            ss_c > zero(T) && (hi = max(hi, T(2) * ss_c))
        end
        hi <= lo && (hi = lo + T(1e-8))
        lo_v[k] = lo
        hi_v[k] = hi
    end
    return (x, θ) -> (lo_v, hi_v)
end
