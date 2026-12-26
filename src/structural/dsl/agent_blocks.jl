# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Zero-`eval` [`TapeKernel`](@ref)-backed lowering and execution for domain-agnostic
[`AgentBlock`](@ref)s (1-asset/2-asset HA, continuous-time HJB-KFE, finite-age
OLG, discrete-continuous DCEGM, and generic non-convex optimization) plus
fast-path [`AbstractAgentBlock`](@ref) adapters for [`Presets`](@ref) (`DSL-03`, #999).
"""

# =============================================================================
# Open-World Process Discretization Protocol Implementations
# =============================================================================

function discretize_process(p::RouwenhorstProcess{T}) where {T<:AbstractFloat}
    raw = rouwenhorst(Float64(p.rho), Float64(p.sigma), p.n; sigma_is=p.sigma_is)
    if p.normalize_mean
        e = exp.(raw.states)
        e ./= dot(raw.stationary_dist, e)
        return IncomeProcess{Float64}(raw.transition, e, raw.stationary_dist, :income)
    end
    return raw
end

function discretize_process(p::TauchenProcess{T}) where {T<:AbstractFloat}
    raw = tauchen(Float64(p.rho), Float64(p.sigma), p.n; m=Float64(p.m), sigma_is=p.sigma_is)
    if p.normalize_mean
        e = exp.(raw.states)
        e ./= dot(raw.stationary_dist, e)
        return IncomeProcess{Float64}(raw.transition, e, raw.stationary_dist, :income)
    end
    return raw
end

function discretize_process(p::DiscreteMarkov{T}) where {T<:AbstractFloat}
    return IncomeProcess{Float64}(
        Matrix{Float64}(p.transition),
        Vector{Float64}(p.states),
        Vector{Float64}(p.stationary_dist),
        :income,
    )
end

function discretize_process(p::UniformProcess{T}) where {T<:AbstractFloat}
    n = p.n
    lo, hi = Float64(p.low), Float64(p.high)
    states = n == 1 ? Float64[0.5 * (lo + hi)] :
             Float64[lo + (hi - lo) * (i - 0.5) / n for i in 1:n]
    P = fill(1.0 / n, n, n)
    sd = fill(1.0 / n, n)
    return IncomeProcess{Float64}(P, states, sd, :uniform)
end

function discretize_process(p::PoissonJump{T}) where {T<:AbstractFloat}
    return CTPoissonIncome{Float64}(Vector{Float64}(p.states), Vector{Float64}(p.rates))
end

# =============================================================================
# Shared Zero-Eval TapeKernel Helpers for Generic AgentBlock Lowering
# =============================================================================

function _agent_rewrite_symexpr(se::SymExpr, var_idx::Dict{Symbol,Int},
                                param_idx::Dict{Symbol,Int})::SymExpr
    if se.kind === :const
        return se
    elseif se.kind === :ident
        s = se.val::Symbol
        if haskey(var_idx, s)
            return sym_var(s, 0)
        elseif haskey(param_idx, s)
            return sym_param(s)
        elseif s === :pi || s === :π
            return sym_const(Float64(pi))
        elseif s === :ℯ
            return sym_const(Float64(ℯ))
        else
            throw(SpecificationError(
                "AgentBlock: undeclared identifier `:$s` in expression.";
                context="AgentBlock"))
        end
    elseif se.kind === :ref
        s, _ = se.val::Tuple{Symbol,Int}
        if haskey(var_idx, s)
            return sym_var(s, 0)
        elseif haskey(param_idx, s)
            return sym_param(s)
        else
            throw(SpecificationError(
                "AgentBlock: undeclared reference `:$s` in expression.";
                context="AgentBlock"))
        end
    elseif se.kind === :var
        s, _ = se.val::Tuple{Symbol,Int}
        haskey(var_idx, s) && return sym_var(s, 0)
        haskey(param_idx, s) && return sym_param(s)
        throw(SpecificationError("AgentBlock: undeclared variable `:$s`."; context="AgentBlock"))
    elseif se.kind === :param
        return se
    elseif se.kind === :call
        return sym_call(se.val::Symbol, SymExpr[_agent_rewrite_symexpr(a, var_idx, param_idx) for a in se.args])
    elseif se.kind === :expect
        return _agent_rewrite_symexpr(se.args[1], var_idx, param_idx)
    end
    return se
end

function _compile_agent_scalar_tape(se::SymExpr, var_idx::Dict{Symbol,Int},
                                    param_idx::Dict{Symbol,Int})::TapeKernel
    rw = _agent_rewrite_symexpr(se, var_idx, param_idx)
    return compile_tape(SymExpr[rw], var_idx, Dict{Symbol,Int}(), param_idx;
                        n_endog=length(var_idx), n_exog=0, n_params=length(param_idx))
end

@inline function _eval_agent_tape(
    k::TapeKernel,
    v::Vector{Float64},
    θ::Vector{Float64},
    regs::Vector{Float64},
)::Float64
    ops = k.ops
    consts = k.consts
    out = 0.0
    @inbounds for idx in eachindex(ops)
        op = ops[idx]
        if op.op == OP_STORE_OUT
            out = regs[op.dst]
        else
            _exec_tape_op!(regs, op, consts, v, v, v, _EMPTY_FLOAT64_VEC, θ)
        end
    end
    return out
end

@inline function _eval_agent_tape(k::TapeKernel, v::AbstractVector{T}, θ::AbstractVector{Float64}) where {T}
    F = Vector{T}(undef, 1)
    residual!(F, k, v, v, v, _EMPTY_FLOAT64_VEC, θ)
    return @inbounds F[1]
end

struct _CompiledAgentBlockKernels
    pnames::Vector{Symbol}
    pidx::Dict{Symbol,Int}
    derived_kernels::Vector{Tuple{Int,TapeKernel}}
    discount_kernel::Union{Nothing,TapeKernel}
    vnames::Vector{Symbol}
    vidx::Dict{Symbol,Int}
    flow_kernel::Union{Nothing,TapeKernel}
    trans_kernels::Vector{Pair{Symbol,TapeKernel}}
    zero_trans_kernel::TapeKernel
    ctrl_or_state_trans_kernel::Union{Nothing,TapeKernel}
    terminal_kernel::Union{Nothing,TapeKernel}
    agg_kernels::Vector{Pair{Symbol,TapeKernel}}
    max_regs::Int
end

function _agent_collect_pnames(ir::AgentBlockIR, params::AbstractDict)::Vector{Symbol}
    pnames = Symbol[]
    seen = Set{Symbol}()
    for p in ir.parameters
        if !(p.name in seen)
            push!(pnames, p.name)
            push!(seen, p.name)
        end
    end
    extra = Symbol[]
    for k in keys(params)
        sk = Symbol(k)
        if !(sk in seen)
            push!(extra, sk)
            push!(seen, sk)
        end
    end
    if !isempty(extra)
        sort!(extra)
        append!(pnames, extra)
    end
    return pnames
end

function _build_compiled_agent_kernels(ir::AgentBlockIR, pnames::Vector{Symbol})::_CompiledAgentBlockKernels
    pidx = Dict{Symbol,Int}(pnames[i] => i for i in eachindex(pnames))
    empty_vidx = Dict{Symbol,Int}()
    max_regs = 1

    derived_kernels = Tuple{Int,TapeKernel}[]
    for p in ir.parameters
        if p.derived_expr !== nothing
            kd = _compile_agent_scalar_tape(p.derived_expr, empty_vidx, pidx)
            max_regs = max(max_regs, kd.n_regs)
            push!(derived_kernels, (pidx[p.name], kd))
        end
    end

    discount_kernel = if ir.discount === nothing
        nothing
    else
        kdisc = _compile_agent_scalar_tape(ir.discount, empty_vidx, pidx)
        max_regs = max(max_regs, kdisc.n_regs)
        kdisc
    end

    vnames, vidx = _agent_symbol_table(ir)
    flow_kernel = if ir.flow === nothing
        nothing
    else
        kf = _compile_agent_scalar_tape(ir.flow, vidx, pidx)
        max_regs = max(max_regs, kf.n_regs)
        kf
    end

    trans_kernels = Pair{Symbol,TapeKernel}[]
    for (tname, tse) in ir.transitions
        kt = _compile_agent_scalar_tape(tse, vidx, pidx)
        max_regs = max(max_regs, kt.n_regs)
        push!(trans_kernels, tname => kt)
    end
    zero_trans_kernel = _compile_agent_scalar_tape(sym_const(0.0), vidx, pidx)
    max_regs = max(max_regs, zero_trans_kernel.n_regs)

    cstates = [s for s in ir.states if !s.discrete]
    ctrl_or_state_trans_kernel = if isempty(ir.transitions) && !isempty(cstates)
        fb_se = sym_ident(isempty(ir.controls) ? cstates[1].name : ir.controls[1])
        kcs = _compile_agent_scalar_tape(fb_se, vidx, pidx)
        max_regs = max(max_regs, kcs.n_regs)
        kcs
    else
        nothing
    end

    terminal_kernel = if ir.terminal === nothing
        nothing
    else
        kterm = _compile_agent_scalar_tape(ir.terminal, vidx, pidx)
        max_regs = max(max_regs, kterm.n_regs)
        kterm
    end

    agg_kernels = Pair{Symbol,TapeKernel}[]
    for (oname, agg_se) in ir.aggregates
        ka = _compile_agent_scalar_tape(agg_se, vidx, pidx)
        max_regs = max(max_regs, ka.n_regs)
        push!(agg_kernels, oname => ka)
    end

    return _CompiledAgentBlockKernels(
        pnames, pidx, derived_kernels, discount_kernel,
        vnames, vidx, flow_kernel, trans_kernels,
        zero_trans_kernel, ctrl_or_state_trans_kernel,
        terminal_kernel, agg_kernels, max_regs,
    )
end

function _get_compiled_agent_kernels(b::AgentBlock, params::AbstractDict)::_CompiledAgentBlockKernels
    pnames = _agent_collect_pnames(b.ir, params)
    cache = b.kernel_cache
    c = @atomic :acquire cache.payload
    if c !== nothing
        ck = c::_CompiledAgentBlockKernels
        ck.pnames == pnames && return ck
    end
    return lock(cache.lock) do
        c2 = @atomic :monotonic cache.payload
        if c2 !== nothing
            ck2 = c2::_CompiledAgentBlockKernels
            ck2.pnames == pnames && return ck2
        end
        built = _build_compiled_agent_kernels(b.ir, pnames)
        @atomic :release cache.payload = built
        return built
    end
end

function _agent_eval_params(
    ir::AgentBlockIR,
    ck::_CompiledAgentBlockKernels,
    params::AbstractDict,
    regs::Vector{Float64},
)::Vector{Float64}
    pnames = ck.pnames
    np = length(pnames)
    θ = zeros(Float64, np)
    pidx = ck.pidx
    for p in ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            θ[pidx[p.name]] = p.value
        end
    end
    for (k, v) in params
        θ[pidx[Symbol(k)]] = Float64(v)
    end
    for (dst_idx, kd) in ck.derived_kernels
        θ[dst_idx] = _eval_agent_tape(kd, _EMPTY_FLOAT64_VEC, θ, regs)
    end
    return θ
end

function _agent_eval_discount(
    ir::AgentBlockIR,
    ck::_CompiledAgentBlockKernels,
    θ::Vector{Float64},
    regs::Vector{Float64},
)::Float64
    ck.discount_kernel === nothing && return ir.clock === :continuous ? 0.05 : 0.96
    return _eval_agent_tape(ck.discount_kernel::TapeKernel, _EMPTY_FLOAT64_VEC, θ, regs)
end

function _agent_require_flow_kernel(ir::AgentBlockIR, ck::_CompiledAgentBlockKernels)::TapeKernel
    ck.flow_kernel === nothing && throw(SpecificationError(
        "AgentBlock `:$(ir.name)`: missing `@objective flow=...`."; context="AgentBlock"))
    return ck.flow_kernel::TapeKernel
end

function _agent_param_vector(ir::AgentBlockIR, params::AbstractDict)
    pnames = _agent_collect_pnames(ir, params)
    pidx = Dict{Symbol,Int}(pnames[i] => i for i in eachindex(pnames))
    pdict = Dict{Symbol,Float64}()
    for p in ir.parameters
        if p.derived_expr === nothing && !isnan(p.value)
            pdict[p.name] = p.value
        end
    end
    for (k, v) in params
        pdict[Symbol(k)] = Float64(v)
    end
    θ = Float64[get(pdict, p, 0.0) for p in pnames]
    for p in ir.parameters
        if p.derived_expr !== nothing
            k = _compile_agent_scalar_tape(p.derived_expr, Dict{Symbol,Int}(), pidx)
            θ[pidx[p.name]] = _eval_agent_tape(k, _EMPTY_FLOAT64_VEC, θ)
            pdict[p.name] = θ[pidx[p.name]]
        end
    end
    return pnames, pidx, θ, pdict
end

function _agent_symbol_table(ir::AgentBlockIR)
    vnames = Symbol[]
    seen = Set{Symbol}()
    add_sym!(s::Symbol) = if !(s in seen); push!(vnames, s); push!(seen, s); end
    for st in ir.states
        add_sym!(st.name)
        if st.discrete
            for opt in st.values
                add_sym!(opt)
            end
        end
    end
    for (pname, _) in ir.processes
        add_sym!(pname)
    end
    for sh in ir.shocks
        add_sym!(sh.name)
    end
    for c in ir.controls
        add_sym!(c)
    end
    for inp in ir.inputs
        add_sym!(inp)
    end
    # Also register standard age-profile and fiscal/demographic symbols if finite-horizon
    if ir.horizon === :finite
        p_declared = Set{Symbol}(p.name for p in ir.parameters)
        add_sym!(:age)
        add_sym!(:kappa_age)
        add_sym!(:retired)
        add_sym!(:working)
        for s_fin in (:tau, :pension, :transfer, :surv_age)
            !(s_fin in p_declared) && add_sym!(s_fin)
        end
    end
    vidx = Dict{Symbol,Int}(vnames[i] => i for i in eachindex(vnames))
    return vnames, vidx
end

function _symexpr_only_uses(se::SymExpr, allowed_var::Symbol, pidx::Dict{Symbol,Int})::Bool
    if se.kind === :const || se.kind === :param
        return true
    elseif se.kind === :ident
        s = se.val::Symbol
        return s === allowed_var || haskey(pidx, s) || s in (:pi, :π, :ℯ)
    elseif se.kind === :var || se.kind === :ref
        s, _ = se.val::Tuple{Symbol,Int}
        return s === allowed_var || haskey(pidx, s)
    elseif se.kind === :call
        return all(a -> _symexpr_only_uses(a, allowed_var, pidx), se.args)
    elseif se.kind === :expect
        return _symexpr_only_uses(se.args[1], allowed_var, pidx)
    end
    return false
end

function _symexpr_is_ident(se::SymExpr, target::Symbol)::Bool
    if se.kind === :ident
        return (se.val::Symbol) === target
    elseif se.kind === :var || se.kind === :ref
        return (se.val::Tuple{Symbol,Int})[1] === target
    end
    return false
end

function _agent_detect_crra_sigma(
    ir::AgentBlockIR,
    ck::_CompiledAgentBlockKernels,
    θ::Vector{Float64},
    idx_c::Int,
)::Union{Nothing,Float64}
    (idx_c > 0 && ir.flow !== nothing && ck.flow_kernel !== nothing && !isempty(ir.controls)) || return nothing
    c_sym = ir.controls[1]
    _symexpr_only_uses(ir.flow::SymExpr, c_sym, ck.pidx) || return nothing
    k_flow = ck.flow_kernel::TapeKernel
    nvars = length(ck.vnames)
    mu_at = function (c_val::Float64)
        ForwardDiff.derivative(c_val) do cc
            vt = zeros(typeof(cc), nvars)
            vt[idx_c] = cc
            _eval_agent_tape(k_flow, vt, θ)
        end
    end
    mu1 = mu_at(1.0)
    (isfinite(mu1) && abs(mu1 - 1.0) < 1e-9) || return nothing
    mu2 = mu_at(2.0)
    (isfinite(mu2) && mu2 > 0.0) || return nothing
    sigma = -log(mu2) / log(2.0)
    (isfinite(sigma) && sigma > 0.0) || return nothing
    abs(sigma - round(sigma)) < 1e-12 && (sigma = Float64(round(sigma)))
    mu05 = mu_at(0.5)
    mu17 = mu_at(1.7)
    (isfinite(mu05) && abs(mu05 - 0.5^(-sigma)) <= 1e-9 * max(1.0, 0.5^(-sigma))) || return nothing
    (isfinite(mu17) && abs(mu17 - 1.7^(-sigma)) <= 1e-9 * max(1.0, 1.7^(-sigma))) || return nothing
    return sigma
end

function _agent_ha_grid_1d(st::AgentStateDecl, n_e::Int)::HAGrid{Float64}
    lo, hi = Float64(st.bounds[1]), Float64(st.bounds[2])
    n = st.n_points
    gtype = st.grid === :uniform ? :linear : st.grid
    if n >= 3 && hi > lo && gtype in (:double_exp, :geometric, :linear, :log)
        return HAGrid(; assets=(lo, hi, n), income_states=max(1, n_e), grid_type=gtype)
    end
    g = build_grid(st.grid, lo, hi, n)
    return HAGrid{Float64}([g], [length(g)], 1, max(1, n_e), [(lo, hi)], [:assets])
end

function _agent_ha_grid_2d(st_b::AgentStateDecl, st_a::AgentStateDecl, n_e::Int)::HAGrid{Float64}
    b_lo, b_hi = Float64(st_b.bounds[1]), Float64(st_b.bounds[2])
    a_lo, a_hi = Float64(st_a.bounds[1]), Float64(st_a.bounds[2])
    nb, na = st_b.n_points, st_a.n_points
    gb_type = st_b.grid === :uniform ? :linear : st_b.grid
    ga_type = st_a.grid === :uniform ? :linear : st_a.grid
    g_b = (nb >= 3 && b_hi > b_lo && gb_type in (:double_exp, :geometric, :linear, :log)) ?
          _make_asset_grid(b_lo, b_hi, nb, gb_type) : build_grid(st_b.grid, b_lo, b_hi, nb)
    g_a = (na >= 3 && a_hi > a_lo && ga_type in (:double_exp, :geometric, :linear, :log)) ?
          _make_asset_grid(a_lo, a_hi, na, ga_type) : build_grid(st_a.grid, a_lo, a_hi, na)
    return HAGrid{Float64}([g_b, g_a], [length(g_b), length(g_a)], 2, max(1, n_e),
                           [(b_lo, b_hi), (a_lo, a_hi)], [:liquid, :illiquid])
end

struct _AgentTapeBudget1D
    k_trans::TapeKernel
    θ::Vector{Float64}
    nvars::Int
    nregs::Int
    idx_a::Int
    idx_e::Int
    idx_c::Int
    input_bindings::Vector{Tuple{Symbol,Int,Float64}}
end

function (bf::_AgentTapeBudget1D)(a, e, prices::AbstractDict)
    v = zeros(Float64, bf.nvars)
    @inbounds for k in eachindex(bf.input_bindings)
        sym, vi, def_v = bf.input_bindings[k]
        v[vi] = Float64(get(prices, sym, def_v))
    end
    v[bf.idx_a] = Float64(a)
    bf.idx_e > 0 && (v[bf.idx_e] = Float64(e))
    bf.idx_c > 0 && (v[bf.idx_c] = 0.0)
    regs = Vector{Float64}(undef, bf.nregs)
    return _eval_agent_tape(bf.k_trans, v, bf.θ, regs)
end

struct _AgentTapeBudget2D
    k_tb::TapeKernel
    θ::Vector{Float64}
    nvars::Int
    nregs::Int
    idx_b::Int
    idx_a::Int
    idx_e::Int
    idx_c::Int
    idx_d::Int
    input_bindings::Vector{Tuple{Symbol,Int,Float64}}
end

function (bf::_AgentTapeBudget2D)(b_val, a_val, e_val, prices::AbstractDict)
    v = zeros(Float64, bf.nvars)
    @inbounds for k in eachindex(bf.input_bindings)
        sym, vi, def_v = bf.input_bindings[k]
        v[vi] = Float64(get(prices, sym, def_v))
    end
    v[bf.idx_b] = Float64(b_val)
    v[bf.idx_a] = Float64(a_val)
    bf.idx_e > 0 && (v[bf.idx_e] = Float64(e_val))
    bf.idx_c > 0 && (v[bf.idx_c] = 0.0)
    bf.idx_d > 0 && (v[bf.idx_d] = 0.0)
    regs = Vector{Float64}(undef, bf.nregs)
    return _eval_agent_tape(bf.k_tb, v, bf.θ, regs)
end

struct _AgentTapeAdjCost2D
    k_tb::TapeKernel
    θ::Vector{Float64}
    v_base::Vector{Float64}
    nregs::Int
    idx_a::Int
    idx_c::Int
    idx_d::Int
end

function (af::_AgentTapeAdjCost2D)(d_val, a_val)
    d_f = Float64(d_val)
    d_f == 0.0 && return 0.0
    v = copy(af.v_base)
    v[af.idx_a] = Float64(a_val)
    af.idx_c > 0 && (v[af.idx_c] = 0.0)
    regs = Vector{Float64}(undef, af.nregs)
    v[af.idx_d] = 0.0
    t0 = _eval_agent_tape(af.k_tb, v, af.θ, regs)
    v[af.idx_d] = d_f
    td = _eval_agent_tape(af.k_tb, v, af.θ, regs)
    return max(t0 - d_f - td, 0.0)
end

function _agent_get_discount(ir::AgentBlockIR, pidx::Dict{Symbol,Int}, θ::Vector{Float64})::Float64
    ir.discount === nothing && return ir.clock === :continuous ? 0.05 : 0.96
    k = _compile_agent_scalar_tape(ir.discount, Dict{Symbol,Int}(), pidx)
    return _eval_agent_tape(k, Float64[], θ)
end

function _agent_discretize_shocks(ir::AgentBlockIR)
    if isempty(ir.processes)
        return (nothing, IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial))
    end
    sname, proc = ir.processes[1]
    if proc isa AbstractStochasticProcess
        return (sname, discretize_process(proc))
    elseif proc isa IncomeProcess
        return (sname, proc)
    elseif proc isa CTPoissonIncome
        return (sname, proc)
    else
        throw(SpecificationError(
            "AgentBlock `:$(ir.name)`: shock `:$sname` must be an `AbstractStochasticProcess`, got $(typeof(proc)).";
            context="AgentBlock"))
    end
end

function _agent_young_matrix_1d(a_pol::AbstractMatrix{Float64}, a_grid::Vector{Float64},
                                Pi::Matrix{Float64})
    n_a, n_e = size(a_pol)
    N = n_a * n_e
    rows = Int[]
    cols = Int[]
    vals = Float64[]
    sizehint!(rows, 2 * N * n_e)
    sizehint!(cols, 2 * N * n_e)
    sizehint!(vals, 2 * N * n_e)
    @inbounds for j in 1:n_e
        for i in 1:n_a
            col = (j - 1) * n_a + i
            ap = clamp(a_pol[i, j], a_grid[1], a_grid[end])
            if ap <= a_grid[1]
                i_lo, i_hi, w_hi = 1, 1, 0.0
            elseif ap >= a_grid[end]
                i_lo, i_hi, w_hi = n_a, n_a, 0.0
            else
                idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
                i_lo = idx
                i_hi = idx + 1
                denom = a_grid[i_hi] - a_grid[i_lo]
                w_hi = denom > 0.0 ? clamp((ap - a_grid[i_lo]) / denom, 0.0, 1.0) : 0.0
            end
            w_lo = 1.0 - w_hi
            for jp in 1:n_e
                p = Pi[j, jp]
                p == 0.0 && continue
                base = (jp - 1) * n_a
                if i_lo == i_hi
                    push!(rows, base + i_lo); push!(cols, col); push!(vals, p)
                else
                    if w_lo > 0.0
                        push!(rows, base + i_lo); push!(cols, col); push!(vals, p * w_lo)
                    end
                    if w_hi > 0.0
                        push!(rows, base + i_hi); push!(cols, col); push!(vals, p * w_hi)
                    end
                end
            end
        end
    end
    return sparse(rows, cols, vals, N, N)
end

@inline function _interp_1d_col(a_grid::Vector{Float64}, EV::Matrix{Float64},
                                j::Int, ap::Float64)
    n_a = length(a_grid)
    @inbounds begin
        ap <= a_grid[1] && return EV[1, j]
        ap >= a_grid[n_a] && return EV[n_a, j]
        idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
        denom = a_grid[idx + 1] - a_grid[idx]
        w = denom > 0.0 ? (ap - a_grid[idx]) / denom : 0.0
        return (1.0 - w) * EV[idx, j] + w * EV[idx + 1, j]
    end
end

function _agent_solve_1d_bellman_step!(
    V_new::Matrix{Float64},
    pol_idx::Matrix{Int},
    c_pol::Matrix{Float64},
    a_pol::Matrix{Float64},
    V_next::Matrix{Float64},
    a_grid::Vector{Float64},
    e_vals::Vector{Float64},
    Pi::Matrix{Float64},
    beta::Float64,
    k_flow::TapeKernel,
    k_trans::TapeKernel,
    v_template::Vector{Float64},
    θ::Vector{Float64},
    idx_a::Int,
    idx_e::Int,
    idx_c::Int,
    c_in_trans::Bool,
    regs::Vector{Float64}=Vector{Float64}(undef, max(1, k_flow.n_regs, k_trans.n_regs)),
)
    n_a, n_e = size(V_next)
    EV = V_next * Pi'   # n_a × n_e
    vbuf = copy(v_template)
    invphi = (sqrt(5.0) - 1.0) * 0.5
    @inbounds for j in 1:n_e
        if idx_e > 0
            vbuf[idx_e] = e_vals[j]
        end
        for i in 1:n_a
            vbuf[idx_a] = a_grid[i]
            best_val = -Inf
            best_k = 1
            best_c = 1e-8
            best_ap = a_grid[1]

            if c_in_trans && idx_c > 0
                # Probe affine slope of transition w.r.t. control c
                vbuf[idx_c] = 0.0
                t0 = _eval_agent_tape(k_trans, vbuf, θ, regs)
                vbuf[idx_c] = 1.0
                t1 = _eval_agent_tape(k_trans, vbuf, θ, regs)
                slope = t1 - t0
                if abs(slope) > 1e-12
                    for k in 1:n_a
                        ap = a_grid[k]
                        c_val = (ap - t0) / slope
                        c_val > 1e-10 || continue
                        vbuf[idx_c] = c_val
                        u_val = _eval_agent_tape(k_flow, vbuf, θ, regs)
                        isfinite(u_val) || continue
                        cand = u_val + beta * EV[k, j]
                        if cand > best_val
                            best_val = cand
                            best_k = k
                            best_c = c_val
                            best_ap = ap
                        end
                    end
                    # Continuous golden-section refinement around best grid node
                    if isfinite(best_val) && n_a >= 3
                        lo_ap = a_grid[max(1, best_k - 1)]
                        hi_ap = a_grid[min(n_a, best_k + 1)]
                        # Respect feasibility c > 1e-10
                        if slope < 0.0
                            max_feas = t0 + slope * 1e-9
                            hi_ap = min(hi_ap, max_feas)
                        elseif slope > 0.0
                            min_feas = t0 + slope * 1e-9
                            lo_ap = max(lo_ap, min_feas)
                        end
                        if hi_ap > lo_ap + 1e-10
                            x1 = hi_ap - invphi * (hi_ap - lo_ap)
                            x2 = lo_ap + invphi * (hi_ap - lo_ap)
                            c1 = (x1 - t0) / slope
                            c2 = (x2 - t0) / slope
                            f1 = -Inf
                            if c1 > 1e-10
                                vbuf[idx_c] = c1
                                u1 = _eval_agent_tape(k_flow, vbuf, θ, regs)
                                isfinite(u1) && (f1 = u1 + beta * _interp_1d_col(a_grid, EV, j, x1))
                            end
                            f2 = -Inf
                            if c2 > 1e-10
                                vbuf[idx_c] = c2
                                u2 = _eval_agent_tape(k_flow, vbuf, θ, regs)
                                isfinite(u2) && (f2 = u2 + beta * _interp_1d_col(a_grid, EV, j, x2))
                            end
                            for _ in 1:14
                                if f1 < f2
                                    lo_ap = x1
                                    x1 = x2; f1 = f2; c1 = c2
                                    x2 = lo_ap + invphi * (hi_ap - lo_ap)
                                    c2 = (x2 - t0) / slope
                                    f2 = -Inf
                                    if c2 > 1e-10
                                        vbuf[idx_c] = c2
                                        u2 = _eval_agent_tape(k_flow, vbuf, θ, regs)
                                        isfinite(u2) && (f2 = u2 + beta * _interp_1d_col(a_grid, EV, j, x2))
                                    end
                                else
                                    hi_ap = x2
                                    x2 = x1; f2 = f1; c2 = c1
                                    x1 = hi_ap - invphi * (hi_ap - lo_ap)
                                    c1 = (x1 - t0) / slope
                                    f1 = -Inf
                                    if c1 > 1e-10
                                        vbuf[idx_c] = c1
                                        u1 = _eval_agent_tape(k_flow, vbuf, θ, regs)
                                        isfinite(u1) && (f1 = u1 + beta * _interp_1d_col(a_grid, EV, j, x1))
                                    end
                                end
                            end
                            if f1 >= f2 && f1 > best_val
                                best_val = f1; best_ap = x1; best_c = c1
                            elseif f2 > best_val
                                best_val = f2; best_ap = x2; best_c = c2
                            end
                        end
                    end
                end
            else
                # Control directly selects next-state grid point (e.g. non-convex firm/bank)
                for k in 1:n_a
                    ap = a_grid[k]
                    if idx_c > 0
                        vbuf[idx_c] = ap
                    end
                    u_val = _eval_agent_tape(k_flow, vbuf, θ, regs)
                    isfinite(u_val) || continue
                    cand = u_val + beta * EV[k, j]
                    if cand > best_val
                        best_val = cand
                        best_k = k
                        best_c = ap
                        best_ap = ap
                    end
                end
            end

            if !isfinite(best_val)
                best_val = -1e12
                best_k = 1
                best_c = 1e-8
                best_ap = a_grid[1]
            end
            V_new[i, j] = best_val
            pol_idx[i, j] = best_k
            c_pol[i, j] = best_c
            a_pol[i, j] = best_ap
        end
    end
    return nothing
end

function _agent_eval_aggregates_1d(
    agg_kernels::Vector{Pair{Symbol,TapeKernel}},
    a_grid::Vector{Float64},
    e_vals::Vector{Float64},
    a_pol::Matrix{Float64},
    c_pol::Matrix{Float64},
    D::AbstractVector{Float64},
    v_template::Vector{Float64},
    θ::Vector{Float64},
    idx_a::Int,
    idx_e::Int,
    idx_c::Int,
    regs::Vector{Float64},
)
    n_a, n_e = size(a_pol)
    out = Dict{Symbol,Float64}()
    vbuf = copy(v_template)
    for (oname, k_agg) in agg_kernels
        acc = 0.0
        @inbounds for j in 1:n_e
            if idx_e > 0
                vbuf[idx_e] = e_vals[j]
            end
            for i in 1:n_a
                w = D[(j - 1) * n_a + i]
                w == 0.0 && continue
                # For asset aggregates `∫(a)`, evaluate on end-of-period savings a_pol (steady state matches a_grid)
                vbuf[idx_a] = a_pol[i, j]
                if idx_c > 0
                    vbuf[idx_c] = c_pol[i, j]
                end
                acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
            end
        end
        out[oname] = acc
    end
    return out
end

_eval_proc_transition(::Any, ::AbstractDict, default_Pi::Matrix{Float64}) = default_Pi

function _agent_try_lower_discrete_1d_egm(
    ir::AgentBlockIR,
    st::AgentStateDecl,
    ck::_CompiledAgentBlockKernels,
    θ::Vector{Float64},
    beta::Float64,
    k_trans::TapeKernel,
    v_template::Vector{Float64},
    inputs::AbstractDict,
    e_vals::Vector{Float64},
    idx_a::Int,
    idx_e::Int,
    idx_c::Int,
    regs::Vector{Float64},
)
    (length(ir.controls) == 1 && idx_c > 0 && !isempty(ir.transitions) &&
     st.n_points >= 3 && st.bounds[2] > st.bounds[1] && 0.0 < beta < 1.0) || return nothing
    sigma = _agent_detect_crra_sigma(ir, ck, θ, idx_c)
    sigma === nothing && return nothing

    # Verify budget transition has constant negative slope `-c_weight` in consumption `c`
    # (both per-period `-c` with `c_weight = 1.0` and rate-scaled `-c * dt` with `c_weight = dt`; #1133)
    # and affine positive gross return in `a`.
    v_p = copy(v_template)
    a_lo, a_hi = Float64(st.bounds[1]), Float64(st.bounds[2])
    a_mid = 0.5 * (a_lo + a_hi)
    c_weight = NaN
    for ej in (e_vals[1], e_vals[end])
        idx_e > 0 && (v_p[idx_e] = ej)
        v_p[idx_a] = a_mid
        v_p[idx_c] = 0.0
        t_c0 = _eval_agent_tape(k_trans, v_p, θ, regs)
        v_p[idx_c] = 1.0
        t_c1 = _eval_agent_tape(k_trans, v_p, θ, regs)
        v_p[idx_c] = 2.5
        t_c2 = _eval_agent_tape(k_trans, v_p, θ, regs)
        w_cur = -(t_c1 - t_c0)
        (isfinite(t_c0) && isfinite(w_cur) && w_cur > 1e-8 &&
         abs((t_c2 - t_c0) + 2.5 * w_cur) < 1e-9 * max(1.0, w_cur)) || return nothing
        if isnan(c_weight)
            c_weight = w_cur
        elseif abs(w_cur - c_weight) > 1e-9 * max(1.0, c_weight)
            return nothing
        end

        v_p[idx_c] = 0.0
        v_p[idx_a] = a_lo
        b_lo = _eval_agent_tape(k_trans, v_p, θ, regs)
        v_p[idx_a] = a_mid
        b_mid = _eval_agent_tape(k_trans, v_p, θ, regs)
        v_p[idx_a] = a_hi
        b_hi = _eval_agent_tape(k_trans, v_p, θ, regs)
        r_slope1 = (b_mid - b_lo) / (a_mid - a_lo)
        r_slope2 = (b_hi - b_lo) / (a_hi - a_lo)
        (isfinite(r_slope1) && r_slope1 > 1e-6 && abs(r_slope1 - r_slope2) < 1e-9) || return nothing
    end

    grid = _agent_ha_grid_1d(st, length(e_vals))
    u, up, upi = _crra_utility(sigma)
    ibind = Tuple{Symbol,Int,Float64}[
        (inp, ck.vidx[inp], Float64(get(inputs, inp, inp === :w ? 1.0 : 0.0)))
        for inp in ir.inputs
    ]
    bf = _AgentTapeBudget1D(k_trans, copy(θ), length(ck.vnames), max(1, k_trans.n_regs),
                            idx_a, idx_e, idx_c, ibind)
    ip = IndividualProblem{Float64}(u, up, upi, beta, bf, [a_lo], nothing, 1)
    return (ip=ip, grid=grid, sigma=sigma, c_weight=c_weight)
end

function _agent_1d_agg_matches_standard(
    ir::AgentBlockIR,
    agg_kernels::Vector{Pair{Symbol,TapeKernel}},
    a_pol::Matrix{Float64},
    c_pol::Matrix{Float64},
    e_vals::Vector{Float64},
    inc_eff::IncomeProcess{Float64},
    raw_proc,
    v_template::Vector{Float64},
    θ::Vector{Float64},
    idx_a::Int,
    idx_e::Int,
    idx_c::Int,
    regs::Vector{Float64},
)::Bool
    n_a, n_e = size(a_pol)
    is_endo = raw_proc isa AbstractEndogenousProcess
    vbuf = copy(v_template)
    y_tape = Vector{Float64}(undef, n_a * n_e)
    for (oname, k_agg) in agg_kernels
        if !(oname in (:A, :K, :B, :a, :assets, :savings, :C, :c, :consumption) ||
             (is_endo && oname in (:U_rate, :u_hh, :N_emp, :n_hh)))
            return false
        end
        @inbounds for j in 1:n_e
            idx_e > 0 && (vbuf[idx_e] = e_vals[j])
            for i in 1:n_a
                vbuf[idx_a] = a_pol[i, j]
                idx_c > 0 && (vbuf[idx_c] = c_pol[i, j])
                y_tape[(j - 1) * n_a + i] = _eval_agent_tape(k_agg, vbuf, θ, regs)
            end
        end
        y_ref = is_endo ? _endo_markov_outcome(oname, c_pol, a_pol, nothing, inc_eff) :
                          _ssj_outcome_vector(oname, c_pol, a_pol, nothing, inc_eff)
        maximum(abs, y_tape .- y_ref) <= 1e-10 * max(1.0, maximum(abs, y_ref)) || return false
    end
    return Set{Symbol}(ir.outputs) == Set{Symbol}(first(p) for p in agg_kernels)
end

# Task-local warm-start cache and inner tolerance for discrete 1D EGM solves during GE root-finding (#1133).
const _EGM_WARM_CACHE = Base.ScopedValues.ScopedValue{Union{Nothing,Dict{Symbol,Matrix{Float64}}}}(nothing)
const _EGM_INNER_TOL = Base.ScopedValues.ScopedValue{Float64}(1e-10)

function _agent_solve_discrete_1d_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                                     max_iter::Int=400, tol::Float64=1e-7, howard_steps::Int=15)
    ir = b.ir
    st = only([s for s in ir.states if !s.discrete])
    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    e_vals = inc.states
    raw_proc = isempty(ir.processes) ? nothing : ir.processes[1].second
    Pi = _eval_proc_transition(raw_proc, inputs, inc.transition)
    n_e = length(e_vals)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    beta = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    k_trans = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.ctrl_or_state_trans_kernel::TapeKernel

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        if haskey(inputs, inp)
            v_template[vidx[inp]] = Float64(inputs[inp])
        end
    end
    idx_a = vidx[st.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]

    # Fast-path Bridge 1: closed-form CRRA/log Endogenous Grid Method (Carroll 2006)
    egm_low = _agent_try_lower_discrete_1d_egm(
        ir, st, ck, θ, beta, k_trans, v_template, inputs, e_vals, idx_a, idx_e, idx_c, regs)
    if egm_low !== nothing
        ip = egm_low.ip
        grid = egm_low.grid
        a_grid = grid.grids[1]
        n_a = length(a_grid)
        prices = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in inputs)
        haskey(prices, :w) || (prices[:w] = 1.0)
        haskey(prices, :r) || (prices[:r] = get(prices, :r_a, 0.01))
        inc_eff = Pi === inc.transition ? inc :
                  IncomeProcess{Float64}(Pi, e_vals, _stationary_distribution(Pi), inc.labels)

        # Aiyagari return-impatience check (#1133): with non-degenerate income risk
        # and β·R >= 1, infinite-horizon wealth diverges to +∞ (no finite ergodic SS).
        # Short-circuit with wealth piled at a_max and conv = false so outer GE
        # root-finders see excess asset supply (+∞ clipped to a_max) and never accept
        # a spurious finite-horizon truncated crossing at r >= 1/β - 1.
        has_inc_risk = (n_e >= 2) && (maximum(e_vals) - minimum(e_vals) > 1e-12)
        R_min = minimum(ip.budget_fn(1.0, ev, prices) - ip.budget_fn(0.0, ev, prices) for ev in e_vals)
        one_m_beta = clamp(1.0 - Float64(beta), 1e-5, 0.5)
        warm_dict = _EGM_WARM_CACHE[]
        c_seed = (warm_dict !== nothing && haskey(warm_dict, ir.name)) ? warm_dict[ir.name] : nothing

        c_weight = egm_low.c_weight
        if has_inc_risk && Float64(beta) * R_min >= 1.0 - 1e-10
            a_pol = fill(a_grid[end], n_a, n_e)
            c_pol = Matrix{Float64}(undef, n_a, n_e)
            @inbounds for j in 1:n_e, i in 1:n_a
                coh = ip.budget_fn(a_grid[i], e_vals[j], prices)
                c_pol[i, j] = max(coh - a_grid[end], 1e-10) / c_weight
            end
            D = zeros(Float64, n_a * n_e)
            @inbounds for j in 1:n_e
                D[j * n_a] = inc_eff.stationary_dist[j]
            end
            conv = false
        else
            # Scale EGM iteration budget and stopping tolerance by the effective
            # contraction gap min(1 - β, 1 - β·R) and the outer GE tolerance so
            # high-frequency discretizations (Δ -> 0) and tight outer tolerances
            # (tol = 1e-10) keep true fixed-point error ||c - c*|| ≈ tol / imp_gap
            # well below the outer root-finder's ftol without warm-start hysteresis (#1133).
            imp_gap = clamp(min(one_m_beta, 1.0 - Float64(beta) * R_min), 5e-4, 0.5)
            eff_max_iter = max(max_iter, 1000, min(50_000, ceil(Int, 25.0 / imp_gap)))
            base_tol = min(Float64(tol), _EGM_INNER_TOL[])
            eff_tol = max(1e-13, base_tol * min(1.0, imp_gap / 0.02))
            c_exp, a_pol, conv_egm = _egm_solve(ip, grid, inc_eff, prices;
                                                max_iter=eff_max_iter, tol=eff_tol,
                                                init_policy=c_seed)
            if conv_egm && warm_dict !== nothing
                warm_dict[ir.name] = copy(c_exp)
            end
            c_pol = abs(c_weight - 1.0) > 1e-12 ? (c_exp ./ c_weight) : c_exp
            Lambda = _build_transition_matrix(a_pol, grid, Pi)
            dist_max_iter = max(10_000, min(50_000, ceil(Int, 50.0 / one_m_beta)))
            dist_tol = min(1e-12, max(1e-14, base_tol * 0.1))
            D, conv_dist = _stationary_dist_young(Lambda; max_iter=dist_max_iter, tol=dist_tol)
            conv = conv_egm && conv_dist
        end
        aggs = _agent_eval_aggregates_1d(ck.agg_kernels, a_grid, e_vals, a_pol, c_pol, D,
                                         v_template, θ, idx_a, idx_e, idx_c, regs)
        ha_aggs = copy(aggs)
        haskey(ha_aggs, :K) || (ha_aggs[:K] = get(aggs, :A, dot(vec(a_pol), D)))
        haskey(ha_aggs, :A) || (ha_aggs[:A] = ha_aggs[:K])
        haskey(ha_aggs, :C) || (ha_aggs[:C] = dot(vec(c_pol), D))
        V = _policy_value_fn(c_pol, a_pol, ip, grid, inc_eff)
        ha_ss = HASteadyState{Float64}(
            Dict{Symbol,Array{Float64}}(:consumption => c_pol, :savings => a_pol),
            reshape(copy(D), n_a, n_e), V, prices, ha_aggs, grid, inc_eff,
            conv, 0, 0.0, 0.0,
        )
        std_aggs = _agent_1d_agg_matches_standard(
            ir, ck.agg_kernels, a_pol, c_pol, e_vals, inc_eff, raw_proc,
            v_template, θ, idx_a, idx_e, idx_c, regs)
        return (outputs=aggs, ha_ss=ha_ss, ip=ip, grid=grid, inc_eff=inc_eff,
                raw_proc=raw_proc, std_aggs=std_aggs,
                V=V, c_pol=c_pol, a_pol=a_pol, dist=D,
                a_grid=a_grid, inc=inc, c_in_trans=true,
                vnames=vnames, vidx=vidx, pidx=pidx, θ=θ, beta=beta,
                k_flow=k_flow, k_trans=k_trans, agg_kernels=ck.agg_kernels,
                max_regs=ck.max_regs, idx_a=idx_a, idx_e=idx_e, idx_c=idx_c)
    end

    a_grid = build_grid(st.grid, st.bounds[1], st.bounds[2], st.n_points)
    n_a = length(a_grid)

    # Detect whether control enters transition nontrivially vs directly choosing next state
    c_in_trans = false
    if idx_c > 0 && !isempty(ir.transitions)
        v_probe = copy(v_template)
        v_probe[idx_a] = a_grid[cld(n_a, 2)]
        idx_e > 0 && (v_probe[idx_e] = e_vals[1])
        v_probe[idx_c] = 0.0
        t0 = _eval_agent_tape(k_trans, v_probe, θ, regs)
        v_probe[idx_c] = 1.0
        t1 = _eval_agent_tape(k_trans, v_probe, θ, regs)
        # If trans(c=1) - trans(c=0) ≈ -1 (standard budget), invert c; if trans(c) == c (direct next-state choice), use direct grid search
        c_in_trans = abs(t1 - t0) > 1e-12 && !(abs(t0) < 1e-12 && abs(t1 - 1.0) < 1e-12)
    end

    V = zeros(Float64, n_a, n_e)
    V_new = zeros(Float64, n_a, n_e)
    pol_idx = ones(Int, n_a, n_e)
    c_pol = zeros(Float64, n_a, n_e)
    a_pol = zeros(Float64, n_a, n_e)
    u_pol = zeros(Float64, n_a, n_e)

    one_m_b_vfi = clamp(1.0 - Float64(beta), 1e-5, 0.5)
    vfi_max_iter = max(max_iter, min(10_000, ceil(Int, 15.0 / one_m_b_vfi)))
    vfi_tol = Float64(tol) * min(1.0, one_m_b_vfi / 0.02)
    for iter in 1:vfi_max_iter
        _agent_solve_1d_bellman_step!(V_new, pol_idx, c_pol, a_pol, V,
                                      a_grid, e_vals, Pi, beta, k_flow, k_trans,
                                      v_template, θ, idx_a, idx_e, idx_c, c_in_trans, regs)
        diff = maximum(abs, V_new .- V)
        copyto!(V, V_new)
        diff < vfi_tol && break

        # Howard policy evaluation steps (with continuous linear interpolation at a_pol)
        if howard_steps > 0
            vbuf = copy(v_template)
            h_lo = Matrix{Int}(undef, n_a, n_e)
            h_hi = Matrix{Int}(undef, n_a, n_e)
            h_w = Matrix{Float64}(undef, n_a, n_e)
            @inbounds for j in 1:n_e
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for i in 1:n_a
                    vbuf[idx_a] = a_grid[i]
                    idx_c > 0 && (vbuf[idx_c] = c_pol[i, j])
                    u_pol[i, j] = _eval_agent_tape(k_flow, vbuf, θ, regs)
                    ap = a_pol[i, j]
                    if ap <= a_grid[1]
                        h_lo[i, j] = 1; h_hi[i, j] = 1; h_w[i, j] = 0.0
                    elseif ap >= a_grid[n_a]
                        h_lo[i, j] = n_a; h_hi[i, j] = n_a; h_w[i, j] = 0.0
                    else
                        idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
                        denom = a_grid[idx + 1] - a_grid[idx]
                        h_lo[i, j] = idx
                        h_hi[i, j] = idx + 1
                        h_w[i, j] = denom > 0.0 ? clamp((ap - a_grid[idx]) / denom, 0.0, 1.0) : 0.0
                    end
                end
            end
            for _ in 1:howard_steps
                EV = V * Pi'
                @inbounds for j in 1:n_e, i in 1:n_a
                    w_hi = h_w[i, j]
                    ev_int = (1.0 - w_hi) * EV[h_lo[i, j], j] + w_hi * EV[h_hi[i, j], j]
                    V_new[i, j] = u_pol[i, j] + beta * ev_int
                end
                copyto!(V, V_new)
            end
        end
    end

    Lambda = _agent_young_matrix_1d(a_pol, a_grid, Pi)
    D, _ = _stationary_dist_young(Lambda; max_iter=10_000, tol=1e-12)
    aggs = _agent_eval_aggregates_1d(ck.agg_kernels, a_grid, e_vals, a_pol, c_pol, D,
                                     v_template, θ, idx_a, idx_e, idx_c, regs)
    return (outputs=aggs, ha_ss=nothing, ip=nothing, grid=nothing, inc_eff=inc,
            raw_proc=raw_proc, std_aggs=false,
            V=V, c_pol=c_pol, a_pol=a_pol, dist=D,
            a_grid=a_grid, inc=inc, c_in_trans=c_in_trans,
            vnames=vnames, vidx=vidx, pidx=pidx, θ=θ, beta=beta,
            k_flow=k_flow, k_trans=k_trans, agg_kernels=ck.agg_kernels,
            max_regs=ck.max_regs, idx_a=idx_a, idx_e=idx_e, idx_c=idx_c)
end

function _agent_try_lower_discrete_2d_egm(
    ir::AgentBlockIR,
    st1::AgentStateDecl,
    st2::AgentStateDecl,
    ck::_CompiledAgentBlockKernels,
    θ::Vector{Float64},
    beta::Float64,
    k_t1::TapeKernel,
    k_t2::TapeKernel,
    v_template::Vector{Float64},
    inputs::AbstractDict,
    e_vals::Vector{Float64},
    idx_1::Int,
    idx_2::Int,
    idx_e::Int,
    idx_c::Int,
    idx_d::Int,
    regs::Vector{Float64},
)
    (length(ir.controls) == 2 && idx_c > 0 && idx_d > 0 &&
     st1.n_points >= 3 && st2.n_points >= 3 &&
     st1.bounds[2] > st1.bounds[1] && st2.bounds[2] > st2.bounds[1] &&
     0.0 < beta < 1.0) || return nothing
    sigma = _agent_detect_crra_sigma(ir, ck, θ, idx_c)
    sigma === nothing && return nothing

    # Verify st1 is liquid `b` (`b' = cash - d - χ(d, a) - c`) and st2 is illiquid `a` (`a' = (1 + r_a)*a + d`)
    vp = copy(v_template)
    b_mid = 0.5 * (Float64(st1.bounds[1]) + Float64(st1.bounds[2]))
    a_mid = 0.5 * (Float64(st2.bounds[1]) + Float64(st2.bounds[2]))
    vp[idx_1] = b_mid; vp[idx_2] = a_mid
    idx_e > 0 && (vp[idx_e] = e_vals[1])
    vp[idx_c] = 0.0; vp[idx_d] = 0.0
    ta_0 = _eval_agent_tape(k_t2, vp, θ, regs)
    tb_0 = _eval_agent_tape(k_t1, vp, θ, regs)
    vp[idx_c] = 1.0
    ta_c1 = _eval_agent_tape(k_t2, vp, θ, regs)
    tb_c1 = _eval_agent_tape(k_t1, vp, θ, regs)
    (abs(ta_c1 - ta_0) < 1e-10 && abs((tb_c1 - tb_0) + 1.0) < 1e-9) || return nothing
    vp[idx_c] = 0.0; vp[idx_d] = 1.0
    ta_d1 = _eval_agent_tape(k_t2, vp, θ, regs)
    abs((ta_d1 - ta_0) - 1.0) < 1e-9 || return nothing
    vp[idx_d] = 0.0; vp[idx_2] = 0.0
    ta_a0 = _eval_agent_tape(k_t2, vp, θ, regs)
    vp[idx_2] = 1.0
    ta_a1 = _eval_agent_tape(k_t2, vp, θ, regs)
    (abs(ta_a0) < 1e-10 && (ta_a1 - ta_a0) > 1e-6) || return nothing

    grid = _agent_ha_grid_2d(st1, st2, length(e_vals))
    u, up, upi = _crra_utility(sigma)
    ibind = Tuple{Symbol,Int,Float64}[
        (inp, ck.vidx[inp], Float64(get(inputs, inp, inp === :w ? 1.0 : 0.0)))
        for inp in ir.inputs
    ]
    bf2 = _AgentTapeBudget2D(k_t1, copy(θ), length(ck.vnames), max(1, k_t1.n_regs),
                             idx_1, idx_2, idx_e, idx_c, idx_d, ibind)
    af2 = _AgentTapeAdjCost2D(k_t1, copy(θ), copy(v_template), max(1, k_t1.n_regs),
                              idx_2, idx_c, idx_d)
    ip = IndividualProblem{Float64}(
        u, up, upi, beta, bf2, [Float64(st1.bounds[1]), Float64(st2.bounds[1])], af2, 2)
    return (ip=ip, grid=grid, sigma=sigma)
end

function _agent_solve_discrete_2d_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                                     max_iter::Int=120, tol::Float64=1e-6, howard_steps::Int=8)
    ir = b.ir
    cstates = [s for s in ir.states if !s.discrete]
    st1, st2 = cstates[1], cstates[2]
    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    e_vals = inc.states
    Pi = inc.transition
    n_e = length(e_vals)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    beta = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    tmap = Dict{Symbol,TapeKernel}(ck.trans_kernels...)
    k_t1 = get(tmap, st1.name, ck.trans_kernels[1].second)
    k_t2 = length(ck.trans_kernels) >= 2 ? get(tmap, st2.name, ck.trans_kernels[2].second) : k_t1

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (v_template[vidx[inp]] = Float64(inputs[inp]))
    end
    idx_1 = vidx[st1.name]
    idx_2 = vidx[st2.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]
    idx_d = length(ir.controls) >= 2 ? vidx[ir.controls[2]] : 0

    egm2 = _agent_try_lower_discrete_2d_egm(
        ir, st1, st2, ck, θ, beta, k_t1, k_t2, v_template, inputs, e_vals,
        idx_1, idx_2, idx_e, idx_c, idx_d, regs)
    if egm2 !== nothing
        ip = egm2.ip
        grid = egm2.grid
        g1, g2 = grid.grids[1], grid.grids[2]
        n1, n2 = length(g1), length(g2)
        prices = Dict{Symbol,Float64}(Symbol(k) => Float64(v) for (k, v) in inputs)
        haskey(prices, :w) || (prices[:w] = 1.0)
        haskey(prices, :r_a) || (prices[:r_a] = get(prices, :r, 0.03))
        haskey(prices, :r) || (prices[:r] = prices[:r_a])
        haskey(prices, :r_b) || (prices[:r_b] = prices[:r_a] - 0.01)
        c_pol, b_pol, a_pol, d_pol, V, conv = _two_asset_hh_solve(
            ip, grid, inc, prices;
            hh_solver=:egm, max_iter=max(max_iter, 300), tol=min(tol, 1e-7),
            howard_steps=max(howard_steps, 10), return_conv=true)
        Lam = _build_transition_matrix(b_pol, a_pol, grid, inc)
        D, _ = _stationary_dist_young(Lam; max_iter=10_000, tol=1e-11)
        out = Dict{Symbol,Float64}()
        vbuf = copy(v_template)
        for (oname, k_agg) in ck.agg_kernels
            acc = 0.0
            @inbounds for j in 1:n_e
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for i2 in 1:n2, i1 in 1:n1
                    w = D[((j - 1) * n2 + (i2 - 1)) * n1 + i1]
                    w == 0.0 && continue
                    vbuf[idx_1] = b_pol[i1, i2, j]
                    vbuf[idx_2] = a_pol[i1, i2, j]
                    idx_c > 0 && (vbuf[idx_c] = c_pol[i1, i2, j])
                    idx_d > 0 && (vbuf[idx_d] = d_pol[i1, i2, j])
                    acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
                end
            end
            out[oname] = acc
        end
        ha_aggs = copy(out)
        haskey(ha_aggs, :K) || (ha_aggs[:K] = get(out, :A, dot(vec(a_pol), D)))
        haskey(ha_aggs, :A) || (ha_aggs[:A] = ha_aggs[:K])
        haskey(ha_aggs, :B) || (ha_aggs[:B] = dot(vec(b_pol), D))
        haskey(ha_aggs, :C) || (ha_aggs[:C] = dot(vec(c_pol), D))
        ha_ss = HASteadyState{Float64}(
            Dict{Symbol,Array{Float64}}(
                :consumption => c_pol, :liquid_savings => b_pol, :illiquid_savings => a_pol),
            reshape(copy(D), n1, n2, n_e), V, prices, ha_aggs, grid, inc,
            conv, 0, 0.0, 0.0,
        )
        std_aggs = Set{Symbol}(ir.outputs) == Set{Symbol}(first(p) for p in ir.aggregates) &&
            all(ir.aggregates) do (oname, ase)
                (oname in (:B, :liquid, :liquid_savings) && _symexpr_is_ident(ase, st1.name)) ||
                (oname in (:A, :K, :illiquid, :illiquid_savings) && _symexpr_is_ident(ase, st2.name)) ||
                (oname in (:C, :c, :consumption) && _symexpr_is_ident(ase, ir.controls[1]))
            end
        return (outputs=out, ha_ss=ha_ss, ip=ip, grid=grid, inc_eff=inc, std_aggs=std_aggs,
                V=V, c_pol=c_pol, d_pol=d_pol, s1_pol=b_pol, s2_pol=a_pol,
                dist=D, g1=g1, g2=g2, inc=inc, vnames=vnames, vidx=vidx, pidx=pidx, θ=θ,
                beta=beta, k_flow=k_flow, k_t1=k_t1, k_t2=k_t2,
                idx_1=idx_1, idx_2=idx_2, idx_e=idx_e, idx_c=idx_c, idx_d=idx_d)
    end

    g1 = build_grid(st1.grid, st1.bounds[1], st1.bounds[2], st1.n_points)
    g2 = build_grid(st2.grid, st2.bounds[1], st2.bounds[2], st2.n_points)
    n1, n2 = length(g1), length(g2)
    V = zeros(Float64, n1, n2, n_e)
    V_new = zeros(Float64, n1, n2, n_e)
    p1_idx = ones(Int, n1, n2, n_e)
    p2_idx = ones(Int, n1, n2, n_e)
    c_pol = fill(1e-4, n1, n2, n_e)
    d_pol = zeros(Float64, n1, n2, n_e)
    s1_pol = fill(g1[1], n1, n2, n_e)
    s2_pol = fill(g2[1], n1, n2, n_e)
    u_pol = zeros(Float64, n1, n2, n_e)
    vbuf = copy(v_template)

    for iter in 1:max_iter
        EV = zeros(Float64, n1, n2, n_e)
        @inbounds for j in 1:n_e, jp in 1:n_e
            p = Pi[j, jp]
            p == 0.0 && continue
            for i2 in 1:n2, i1 in 1:n1
                EV[i1, i2, j] += p * V[i1, i2, jp]
            end
        end
        @inbounds for j in 1:n_e
            idx_e > 0 && (vbuf[idx_e] = e_vals[j])
            for i2 in 1:n2, i1 in 1:n1
                vbuf[idx_1] = g1[i1]
                vbuf[idx_2] = g2[i2]
                best_val = -Inf
                best_k1, best_k2 = 1, 1
                best_c, best_d = 1e-8, 0.0
                for k2 in 1:n2
                    # Invert second control d from second transition if present
                    d_val = 0.0
                    if idx_d > 0
                        vbuf[idx_d] = 0.0
                        q0 = _eval_agent_tape(k_t2, vbuf, θ, regs)
                        vbuf[idx_d] = 1.0
                        q1 = _eval_agent_tape(k_t2, vbuf, θ, regs)
                        sl2 = q1 - q0
                        d_val = abs(sl2) > 1e-12 ? (g2[k2] - q0) / sl2 : 0.0
                        vbuf[idx_d] = d_val
                    end
                    if idx_c > 0
                        vbuf[idx_c] = 0.0
                        t0 = _eval_agent_tape(k_t1, vbuf, θ, regs)
                        vbuf[idx_c] = 1.0
                        t1 = _eval_agent_tape(k_t1, vbuf, θ, regs)
                        sl1 = t1 - t0
                        abs(sl1) > 1e-12 || continue
                        for k1 in 1:n1
                            c_val = (g1[k1] - t0) / sl1
                            c_val > 1e-10 || continue
                            vbuf[idx_c] = c_val
                            u_val = _eval_agent_tape(k_flow, vbuf, θ, regs)
                            isfinite(u_val) || continue
                            cand = u_val + beta * EV[k1, k2, j]
                            if cand > best_val
                                best_val = cand; best_k1 = k1; best_k2 = k2
                                best_c = c_val; best_d = d_val
                            end
                        end
                    end
                end
                if !isfinite(best_val)
                    best_val = -1e12
                end
                V_new[i1, i2, j] = best_val
                p1_idx[i1, i2, j] = best_k1
                p2_idx[i1, i2, j] = best_k2
                c_pol[i1, i2, j] = best_c
                d_pol[i1, i2, j] = best_d
                s1_pol[i1, i2, j] = g1[best_k1]
                s2_pol[i1, i2, j] = g2[best_k2]
            end
        end
        diff = maximum(abs, V_new .- V)
        copyto!(V, V_new)
        diff < tol && break
        if howard_steps > 0
            @inbounds for j in 1:n_e
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for i2 in 1:n2, i1 in 1:n1
                    vbuf[idx_1] = g1[i1]; vbuf[idx_2] = g2[i2]
                    idx_c > 0 && (vbuf[idx_c] = c_pol[i1, i2, j])
                    idx_d > 0 && (vbuf[idx_d] = d_pol[i1, i2, j])
                    u_pol[i1, i2, j] = _eval_agent_tape(k_flow, vbuf, θ, regs)
                end
            end
            for _ in 1:howard_steps
                fill!(EV, 0.0)
                @inbounds for j in 1:n_e, jp in 1:n_e
                    p = Pi[j, jp]; p == 0.0 && continue
                    for i2 in 1:n2, i1 in 1:n1
                        EV[i1, i2, j] += p * V[i1, i2, jp]
                    end
                end
                @inbounds for j in 1:n_e, i2 in 1:n2, i1 in 1:n1
                    V_new[i1, i2, j] = u_pol[i1, i2, j] + beta * EV[p1_idx[i1, i2, j], p2_idx[i1, i2, j], j]
                end
                copyto!(V, V_new)
            end
        end
    end

    # Sparse transition matrix on discrete grid indices
    N = n1 * n2 * n_e
    rows = Int[]; cols = Int[]; vals = Float64[]
    sizehint!(rows, N * n_e); sizehint!(cols, N * n_e); sizehint!(vals, N * n_e)
    @inbounds for j in 1:n_e, i2 in 1:n2, i1 in 1:n1
        col = ((j - 1) * n2 + (i2 - 1)) * n1 + i1
        k1 = p1_idx[i1, i2, j]; k2 = p2_idx[i1, i2, j]
        for jp in 1:n_e
            p = Pi[j, jp]; p == 0.0 && continue
            row = ((jp - 1) * n2 + (k2 - 1)) * n1 + k1
            push!(rows, row); push!(cols, col); push!(vals, p)
        end
    end
    Lambda = sparse(rows, cols, vals, N, N)
    D, _ = _stationary_dist_young(Lambda; max_iter=10_000, tol=1e-12)

    out = Dict{Symbol,Float64}()
    for (oname, k_agg) in ck.agg_kernels
        acc = 0.0
        @inbounds for j in 1:n_e
            idx_e > 0 && (vbuf[idx_e] = e_vals[j])
            for i2 in 1:n2, i1 in 1:n1
                w = D[((j - 1) * n2 + (i2 - 1)) * n1 + i1]
                w == 0.0 && continue
                vbuf[idx_1] = s1_pol[i1, i2, j]
                vbuf[idx_2] = s2_pol[i1, i2, j]
                idx_c > 0 && (vbuf[idx_c] = c_pol[i1, i2, j])
                idx_d > 0 && (vbuf[idx_d] = d_pol[i1, i2, j])
                acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
            end
        end
        out[oname] = acc
    end
    return (outputs=out, ha_ss=nothing, ip=nothing, grid=nothing, inc_eff=inc, std_aggs=false,
            V=V, c_pol=c_pol, d_pol=d_pol, s1_pol=s1_pol, s2_pol=s2_pol,
            dist=D, g1=g1, g2=g2, inc=inc, vnames=vnames, vidx=vidx, pidx=pidx, θ=θ,
            beta=beta, k_flow=k_flow, k_t1=k_t1, k_t2=k_t2,
            idx_1=idx_1, idx_2=idx_2, idx_e=idx_e, idx_c=idx_c, idx_d=idx_d)
end

function _agent_invert_uprime(k_flow::TapeKernel, v_base::Vector{Float64},
                              θ::Vector{Float64}, idx_c::Int, target_mu::Float64,
                              c_guess::Float64)::Float64
    target = max(target_mu, 1e-12)
    x = log(max(c_guess, 1e-6))
    for _ in 1:18
        c = exp(clamp(x, -25.0, 25.0))
        # Exact ForwardDiff derivative u'(c) and u''(c) in one Dual pass
        f_mu = function (cc)
            vt = Vector{typeof(cc)}(v_base)
            vt[idx_c] = cc
            return _eval_agent_tape(k_flow, vt, θ)
        end
        mu = ForwardDiff.derivative(f_mu, c)
        mu <= 0.0 && (x -= 0.5; continue)
        res = log(mu) - log(target)
        abs(res) < 1e-11 && return c
        # Numerical derivative of log(mu) w.r.t. log(c) (CRRA elasticity ≈ -σ)
        c2 = c * 1.0001
        mu2 = ForwardDiff.derivative(f_mu, c2)
        dlogmu = (log(max(mu2, 1e-30)) - log(mu)) / log(1.0001)
        slope = (isfinite(dlogmu) && dlogmu < -1e-6) ? dlogmu : -2.0
        x -= clamp(res / slope, -2.0, 2.0)
    end
    return exp(clamp(x, -25.0, 25.0))
end

function _ct2_aggregate_C(sol::CTTwoAssetSolution{T}) where {T<:AbstractFloat}
    Ib, Ia, n_y = size(sol.c)
    acc = zero(T)
    @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
        acc += sol.c[i, j, k] * sol.g[i, j, k] * sol.bdelta[i] * sol.adelta[j]
    end
    return acc
end

function _ct2_pe_path(
    m::CTTwoAsset{T},
    sol_ss::CTTwoAssetSolution{T},
    ra_path::AbstractVector{T},
    rb_path::AbstractVector{T},
    w_path::AbstractVector{T},
    tau_path::AbstractVector{T};
    dt::T=T(0.25),
) where {T<:AbstractFloat}
    Th = length(ra_path)
    (length(rb_path) == Th && length(w_path) == Th && length(tau_path) == Th) ||
        throw(DimensionMismatch("_ct2_pe_path: all input paths must have length $Th."))
    Ib, Ia = m.Ib, m.Ia
    n_y = length(m.income.z)
    n_st = n_y * Ib * Ia
    b_grid, a_grid = sol_ss.b, sol_ss.a
    dbg, bdelta = _ct2_deltas(b_grid)
    dag, adelta = _ct2_deltas(a_grid)
    Aswitch = _ct2_aswitch(m)
    inv_dt = one(T) / dt

    bvec = Vector{T}(undef, n_st)
    avec = Vector{T}(undef, n_st)
    wvec = Vector{T}(undef, n_st)
    @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
        idx = _idx2(i, j, k, Ib, Ia)
        bvec[idx] = b_grid[i]
        avec[idx] = a_grid[j]
        wvec[idx] = bdelta[i] * adelta[j]
    end

    Avec = Vector{SparseMatrixCSC{T,Int}}(undef, Th)
    cvec = Vector{Array{T,3}}(undef, Th)
    dvec = Vector{Array{T,3}}(undef, Th)
    V = vec(copy(sol_ss.V))
    rhs = Vector{T}(undef, n_st)
    F_hjb_ref = Ref{Any}(nothing)
    cp_hjb_ref = Ref{Vector{Int}}(Int[])
    rv_hjb_ref = Ref{Vector{Int}}(Int[])

    for t in Th:-1:1
        ra_t = ra_path[t]
        rb_t = min(rb_path[t], ra_t - T(1e-5))
        mk_t = _ct2_reprice(m, ra_t, rb_t, w_path[t], tau_path[t])
        c_t, d_t, _, _, A_t = _ct2_policy_and_generator(
            mk_t, reshape(V, Ib, Ia, n_y), b_grid, a_grid, dbg, dag, Aswitch)
        Avec[t] = A_t
        cvec[t] = c_t
        dvec[t] = d_t
        if t > 1
            @inbounds for k in 1:n_y, j in 1:Ia, i in 1:Ib
                idx = _idx2(i, j, k, Ib, Ia)
                rhs[idx] = _ct_u(c_t[i, j, k], m.sigma) + V[idx] * inv_dt
            end
            B_hjb = (inv_dt + m.rho) * LinearAlgebra.I - A_t
            F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B_hjb)
            V = F_hjb \ rhs
        end
    end

    Bout = zeros(T, Th)
    Aout = zeros(T, Th)
    Cout = zeros(T, Th)
    m_cur = vec(sol_ss.g) .* wvec
    s_m0 = sum(m_cur)
    s_m0 > zero(T) && (m_cur ./= s_m0)
    F_kfe_ref = Ref{Any}(nothing)
    cp_kfe_ref = Ref{Vector{Int}}(Int[])
    rv_kfe_ref = Ref{Vector{Int}}(Int[])

    for t in 1:Th
        Cout[t] = dot(vec(cvec[t]), m_cur)
        B_kfe = LinearAlgebra.I - dt * copy(transpose(Avec[t]))
        F_kfe = _sparse_lu_reuse!(F_kfe_ref, cp_kfe_ref, rv_kfe_ref, B_kfe)
        m_next = F_kfe \ m_cur
        @inbounds for idx in 1:n_st
            m_next[idx] = max(m_next[idx], zero(T))
        end
        s_mn = sum(m_next)
        s_mn > zero(T) && (m_next ./= s_mn)
        Bout[t] = dot(bvec, m_next)
        Aout[t] = dot(avec, m_next)
        m_cur = m_next
    end
    return Bout, Aout, Cout, cvec, dvec
end

function _agent_ct_aswitch_from_proc(proc_ct::CTPoissonIncome{Float64}, I::Int)
    Q = proc_ct.Q
    nz = length(proc_ct.z)
    N = nz * I
    rows = Int[]; cols = Int[]; vals = Float64[]
    sizehint!(rows, nz * nz * I); sizehint!(cols, nz * nz * I); sizehint!(vals, nz * nz * I)
    @inbounds for j in 1:nz
        off_j = (j - 1) * I
        for jp in 1:nz
            q = Q[j, jp]
            q == 0.0 && continue
            off_jp = (jp - 1) * I
            for i in 1:I
                push!(rows, off_j + i); push!(cols, off_jp + i); push!(vals, q)
            end
        end
    end
    return sparse(rows, cols, vals, N, N)
end

function _agent_ct_hjb_policy_gen(
    I::Int,
    nz::Int,
    da::Float64,
    v::AbstractMatrix{Float64},
    y_flow::Matrix{Float64},
    c_guess::Matrix{Float64},
    Aswitch::SparseMatrixCSC{Float64,Int},
    sigma::Union{Nothing,Float64},
    k_flow::TapeKernel,
    v_template::Vector{Float64},
    θ::Vector{Float64},
    a_grid::Vector{Float64},
    z_vals::Vector{Float64},
    idx_a::Int,
    idx_e::Int,
    idx_c::Int,
    regs::Vector{Float64},
)
    N = I * nz
    c_pol = Matrix{Float64}(undef, I, nz)
    s_pol = Matrix{Float64}(undef, I, nz)
    u_vec = Vector{Float64}(undef, N)
    rows = Int[]; cols = Int[]; vals = Float64[]
    sizehint!(rows, 3 * N); sizehint!(cols, 3 * N); sizehint!(vals, 3 * N)
    vbuf = copy(v_template)

    @inbounds for j in 1:nz
        idx_e > 0 && (vbuf[idx_e] = z_vals[j])
        off = (j - 1) * I
        for i in 1:I
            vbuf[idx_a] = a_grid[i]
            c0_raw = y_flow[i, j]
            c0 = max(c0_raw, 1e-10)
            inv_daf = i < I ? 1.0 / (a_grid[i + 1] - a_grid[i]) : 0.0
            inv_dab = i > 1 ? 1.0 / (a_grid[i] - a_grid[i - 1]) : 0.0
            if sigma !== nothing
                σ = sigma::Float64
                if i < I
                    dvf = (v[i + 1, j] - v[i, j]) * inv_daf
                    cf = _ct_uprime_inv(max(dvf, 1e-12), σ)
                    sf = c0_raw - cf
                else
                    dvf = _ct_uprime(c0, σ)
                    cf = c0
                    sf = 0.0
                end
                if i > 1
                    dvb = (v[i, j] - v[i - 1, j]) * inv_dab
                    cb = _ct_uprime_inv(max(dvb, 1e-12), σ)
                    sb = c0_raw - cb
                else
                    dvb = _ct_uprime(c0, σ)
                    cb = c0
                    sb = 0.0
                end
                If = sf > 0.0
                Ib = sb < 0.0
                if If && Ib
                    Hf = _ct_u(max(cf, 1e-10), σ) + dvf * sf
                    Hb = _ct_u(max(cb, 1e-10), σ) + dvb * sb
                    if Hf >= Hb
                        Ib = false
                    else
                        If = false
                    end
                end
                I0 = !(If || Ib)
                c_star = max(cf * If + cb * Ib + c0 * I0, 1e-10)
                s_star = I0 ? 0.0 : (c0_raw - c_star)
                c_pol[i, j] = c_star
                s_pol[i, j] = s_star
                idx_c > 0 && (vbuf[idx_c] = c_star)
                u_vec[off + i] = _eval_agent_tape(k_flow, vbuf, θ, regs)
            else
                if i < I
                    dvf = (v[i + 1, j] - v[i, j]) * inv_daf
                    cf = _agent_invert_uprime(k_flow, vbuf, θ, idx_c, max(dvf, 1e-12), c_guess[i, j])
                    sf = c0_raw - cf
                else
                    dvf = 0.0
                    cf = c0
                    sf = 0.0
                end
                if i > 1
                    dvb = (v[i, j] - v[i - 1, j]) * inv_dab
                    cb = _agent_invert_uprime(k_flow, vbuf, θ, idx_c, max(dvb, 1e-12), c_guess[i, j])
                    sb = c0_raw - cb
                else
                    dvb = 0.0
                    cb = c0
                    sb = 0.0
                end
                If = sf > 0.0
                Ib = sb < 0.0
                if If && Ib
                    vbuf[idx_c] = max(cf, 1e-10)
                    Hf = _eval_agent_tape(k_flow, vbuf, θ, regs) + dvf * sf
                    vbuf[idx_c] = max(cb, 1e-10)
                    Hb = _eval_agent_tape(k_flow, vbuf, θ, regs) + dvb * sb
                    if Hf >= Hb
                        Ib = false
                    else
                        If = false
                    end
                end
                I0 = !(If || Ib)
                c_star = If ? cf : (Ib ? cb : c0)
                s_star = I0 ? 0.0 : (c0_raw - c_star)
                c_pol[i, j] = c_star
                s_pol[i, j] = s_star
                idx_c > 0 && (vbuf[idx_c] = c_star)
                u_vec[off + i] = _eval_agent_tape(k_flow, vbuf, θ, regs)
            end

            x_m = -min(sb, 0.0) * inv_dab
            z_p = max(sf, 0.0) * inv_daf
            idx_flat = off + i
            push!(rows, idx_flat); push!(cols, idx_flat); push!(vals, -(x_m + z_p))
            i > 1 && x_m != 0.0 && (push!(rows, idx_flat); push!(cols, idx_flat - 1); push!(vals, x_m))
            i < I && z_p != 0.0 && (push!(rows, idx_flat); push!(cols, idx_flat + 1); push!(vals, z_p))
        end
    end
    A_gen = sparse(rows, cols, vals, N, N) + Aswitch
    return c_pol, s_pol, u_vec, A_gen
end

function _agent_solve_ct_hjb_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                                max_iter::Int=200, tol::Float64=1e-9, dt::Float64=1000.0)
    ir = b.ir
    st = only([s for s in ir.states if !s.discrete])
    I = st.n_points
    # Honor non-uniform wealth grid specifications (GeometricGrid, PowerGrid, DoubleExpGrid; #1145)
    a_grid = build_grid(st.grid, Float64(st.bounds[1]), Float64(st.bounds[2]), I)
    w_a = _ct_grid_weights(a_grid)
    da = a_grid[2] - a_grid[1]

    sname, proc_disc = _agent_discretize_shocks(ir)
    proc_ct = if proc_disc isa CTPoissonIncome
        proc_disc
    elseif proc_disc isa IncomeProcess && length(proc_disc.states) >= 2
        CTPoissonIncome{Float64}(Vector{Float64}(proc_disc.states), fill(0.5, length(proc_disc.states)))
    else
        CTPoissonIncome{Float64}([0.1, 0.2], [0.5, 0.5])
    end
    z_vals = proc_ct.z
    nz = length(z_vals)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    pdict = Dict{Symbol,Float64}(ck.pnames[i] => θ[i] for i in eachindex(ck.pnames))
    rho = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    k_drift = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.zero_trans_kernel

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (v_template[vidx[inp]] = Float64(inputs[inp]))
    end
    idx_a = vidx[st.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]

    sigma = _agent_detect_crra_sigma(ir, ck, θ, idx_c)

    # Precompute zero-consumption drift y(a, z) and check standard Achdou et al. `w*z + r*a - c` form
    y_flow = zeros(Float64, I, nz)
    vbuf = copy(v_template)
    c_slope_ok = idx_c > 0
    for j in 1:nz
        idx_e > 0 && (vbuf[idx_e] = z_vals[j])
        for i in 1:I
            vbuf[idx_a] = a_grid[i]
            idx_c > 0 && (vbuf[idx_c] = 0.0)
            y_flow[i, j] = _eval_agent_tape(k_drift, vbuf, θ, regs)
        end
        if c_slope_ok
            vbuf[idx_a] = a_grid[cld(I, 2)]
            vbuf[idx_c] = 0.0
            y0 = _eval_agent_tape(k_drift, vbuf, θ, regs)
            vbuf[idx_c] = 1.0
            y1 = _eval_agent_tape(k_drift, vbuf, θ, regs)
            c_slope_ok = abs((y1 - y0) + 1.0) < 1e-9
        end
    end

    r_in = Float64(get(inputs, :r, get(pdict, :r, 0.03)))
    w_in = Float64(get(inputs, :w, get(pdict, :w, 1.0)))
    is_std_ct1 = sigma !== nothing && c_slope_ok && rho > 0.0 && I >= 3 &&
                 (:r in ir.inputs || haskey(pdict, :r)) && (:w in ir.inputs || haskey(pdict, :w)) &&
                 all(j -> all(i -> abs(y_flow[i, j] - (w_in * z_vals[j] + r_in * a_grid[i])) < 1e-10,
                              (1, cld(I, 2), I)), 1:nz)

    ct_model = is_std_ct1 ? CTAiyagari{Float64}(
        get(pdict, :alpha, 0.36), rho, sigma::Float64, get(pdict, :delta, 0.05),
        get(pdict, :Z, 1.0), proc_ct, Float64(st.bounds[1]), Float64(st.bounds[2]), I, a_grid,
    ) : nothing

    if ct_model !== nothing
        v, c_pol, s_pol, A_gen, _, conv = ct_hjb(
            ct_model, r_in, w_in; max_iter=max(max_iter, 100), tol=min(tol, 1e-9), Delta=dt)
        Aswitch = _ct_aswitch(ct_model)
        g = ct_kfe(A_gen, I, w_a)
    else
        Aswitch = _agent_ct_aswitch_from_proc(proc_ct, I)
        N = I * nz
        v = zeros(Float64, I, nz)
        for j in 1:nz
            idx_e > 0 && (vbuf[idx_e] = z_vals[j])
            for i in 1:I
                vbuf[idx_a] = a_grid[i]
                idx_c > 0 && (vbuf[idx_c] = max(y_flow[i, j], 1e-10))
                v[i, j] = _eval_agent_tape(k_flow, vbuf, θ, regs) / max(rho, 1e-4)
            end
        end
        c_pol = max.(y_flow, 1e-10)
        s_pol = zeros(Float64, I, nz)
        A_gen = Aswitch
        conv = false
        inv_dt = 1.0 / dt
        F_hjb_ref = Ref{Any}(nothing)
        cp_hjb_ref = Ref{Vector{Int}}(Int[])
        rv_hjb_ref = Ref{Vector{Int}}(Int[])
        v_buf = Vector{Float64}(undef, N)
        rhs = Vector{Float64}(undef, N)
        for _ in 1:max_iter
            c_pol, s_pol, u_vec, A_gen = _agent_ct_hjb_policy_gen(
                I, nz, da, v, y_flow, c_pol, Aswitch, sigma, k_flow,
                v_template, θ, a_grid, z_vals, idx_a, idx_e, idx_c, regs)
            @inbounds for k in 1:N
                rhs[k] = u_vec[k] + vec(v)[k] * inv_dt
            end
            B_mat = (inv_dt + rho) * LinearAlgebra.I - A_gen
            F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B_mat)
            LinearAlgebra.ldiv!(v_buf, F_hjb, rhs)
            diff = 0.0
            @inbounds for j in 1:nz
                off = (j - 1) * I
                for i in 1:I
                    vn = v_buf[off + i]
                    dij = abs(vn - v[i, j])
                    dij > diff && (diff = dij)
                    v[i, j] = vn
                end
            end
            if diff < tol
                conv = true
                break
            end
        end
        c_pol, s_pol, _, A_gen = _agent_ct_hjb_policy_gen(
            I, nz, da, v, y_flow, c_pol, Aswitch, sigma, k_flow,
            v_template, θ, a_grid, z_vals, idx_a, idx_e, idx_c, regs)
        g = ct_kfe(A_gen, I, w_a)
    end

    out = Dict{Symbol,Float64}()
    for (oname, k_agg) in ck.agg_kernels
        acc = 0.0
        for j in 1:nz
            idx_e > 0 && (vbuf[idx_e] = z_vals[j])
            for i in 1:I
                w = g[i, j] * w_a[i]
                w == 0.0 && continue
                vbuf[idx_a] = a_grid[i]
                idx_c > 0 && (vbuf[idx_c] = c_pol[i, j])
                acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
            end
        end
        out[oname] = acc
    end

    K_ss = sum(a_grid[i] * g[i, j] * w_a[i] for j in 1:nz, i in 1:I)
    L_ss = dot(z_vals, _ct_income_stationary(proc_ct))
    ct_ss = CTSteadyState{Float64}(r_in, w_in, K_ss, L_ss, a_grid, g, v, c_pol, s_pol, A_gen, conv)
    std_aggs = !isempty(ir.controls) &&
               Set{Symbol}(ir.outputs) == Set{Symbol}(first(p) for p in ir.aggregates) &&
               all(ir.aggregates) do (oname, ase)
                   (oname in (:C, :c, :consumption) && _symexpr_is_ident(ase, ir.controls[1])) ||
                   (oname in (:A, :K, :a, :assets, :capital) && _symexpr_is_ident(ase, st.name))
               end

    return (outputs=out, ct_ss=ct_ss, ct_model=ct_model, std_aggs=std_aggs, sigma=sigma,
            v=v, c_pol=c_pol, s_pol=s_pol, g=g, A=A_gen, Aswitch=Aswitch,
            a_grid=a_grid, da=da, z_vals=z_vals, rho=rho, proc_ct=proc_ct,
            vnames=vnames, vidx=vidx, pidx=pidx, θ=θ,
            k_flow=k_flow, k_drift=k_drift, agg_kernels=ck.agg_kernels, max_regs=ck.max_regs,
            idx_a=idx_a, idx_e=idx_e, idx_c=idx_c)
end

function _agent_try_lower_ct_2d(
    b::AgentBlock,
    inputs::AbstractDict,
    params::AbstractDict,
)
    ir = b.ir
    cstates = [s for s in ir.states if !s.discrete]
    (length(cstates) == 2 && length(ir.controls) == 2 && length(ir.transitions) == 2) || return nothing

    sname, proc_disc = _agent_discretize_shocks(ir)
    proc_ct = if proc_disc isa CTPoissonIncome
        proc_disc
    elseif proc_disc isa IncomeProcess && length(proc_disc.states) >= 2
        CTPoissonIncome{Float64}(Vector{Float64}(proc_disc.states), fill(0.5, length(proc_disc.states)))
    else
        CTPoissonIncome{Float64}([0.8, 1.2], [0.5, 0.5])
    end
    z_vals = proc_ct.z

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    pdict = Dict{Symbol,Float64}(ck.pnames[i] => θ[i] for i in eachindex(ck.pnames))
    rho = _agent_eval_discount(ir, ck, θ, regs)
    rho > 0.0 || return nothing

    # Identify consumption control `c_sym` (enters flow utility) vs deposit control `d_sym`
    c_sym, d_sym = if _symexpr_only_uses(ir.flow::SymExpr, ir.controls[1], ck.pidx)
        ir.controls[1], ir.controls[2]
    elseif _symexpr_only_uses(ir.flow::SymExpr, ir.controls[2], ck.pidx)
        ir.controls[2], ir.controls[1]
    else
        return nothing
    end
    idx_c = vidx[c_sym]
    idx_d = vidx[d_sym]

    # Detect CRRA curvature on `c_sym`
    k_flow = _agent_require_flow_kernel(ir, ck)
    nvars = length(ck.vnames)
    mu_at = function (c_val::Float64)
        ForwardDiff.derivative(c_val) do cc
            vt = zeros(typeof(cc), nvars)
            vt[idx_c] = cc
            _eval_agent_tape(k_flow, vt, θ)
        end
    end
    mu1 = mu_at(1.0); mu2 = mu_at(2.0)
    (isfinite(mu1) && abs(mu1 - 1.0) < 1e-9 && isfinite(mu2) && mu2 > 0.0) || return nothing
    sigma = -log(mu2) / log(2.0)
    abs(sigma - round(sigma)) < 1e-12 && (sigma = Float64(round(sigma)))
    sigma > 0.0 || return nothing

    tmap = Dict{Symbol,TapeKernel}(ck.trans_kernels...)
    (haskey(tmap, cstates[1].name) && haskey(tmap, cstates[2].name)) || return nothing

    v_base = zeros(Float64, nvars)
    for inp in ir.inputs
        if haskey(inputs, inp)
            v_base[vidx[inp]] = Float64(inputs[inp])
        elseif inp === :w
            v_base[vidx[inp]] = get(pdict, :w, 1.0)
        elseif inp === :r_a || inp === :r
            v_base[vidx[inp]] = get(pdict, :r_a, 0.05)
        elseif inp === :r_b
            v_base[vidx[inp]] = get(pdict, :r_b, 0.02)
        elseif inp === :tau
            v_base[vidx[inp]] = get(pdict, :tau, 0.0)
        end
    end
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_e > 0 && (v_base[idx_e] = z_vals[1])

    # Identify liquid state `st_b` (slope -1 in `c_sym`) and illiquid state `st_a` (slope 0 in `c_sym`, +1 in `d_sym`)
    is_liq = function (st_cand::AgentStateDecl)
        kt = tmap[st_cand.name]
        vp = copy(v_base)
        vp[idx_c] = 0.0; vp[idx_d] = 0.0
        t0 = _eval_agent_tape(kt, vp, θ, regs)
        vp[idx_c] = 1.0
        t1 = _eval_agent_tape(kt, vp, θ, regs)
        abs((t1 - t0) + 1.0) < 1e-9
    end
    st_b, st_a = if is_liq(cstates[1]) && !is_liq(cstates[2])
        cstates[1], cstates[2]
    elseif is_liq(cstates[2]) && !is_liq(cstates[1])
        cstates[2], cstates[1]
    else
        return nothing
    end
    (st_b.bounds[1] == 0.0 && st_a.bounds[1] == 0.0 &&
     st_b.bounds[2] > 0.0 && st_a.bounds[2] > 0.0 &&
     st_b.n_points >= 3 && st_a.n_points >= 3) || return nothing

    k_db = tmap[st_b.name]
    k_da = tmap[st_a.name]
    idx_b = vidx[st_b.name]
    idx_a = vidx[st_a.name]

    # Extract prices (r_a, r_b, w, tau) directly from the drift tapes
    vp = copy(v_base)
    vp[idx_b] = 0.0; vp[idx_a] = 0.0; vp[idx_c] = 0.0; vp[idx_d] = 0.0
    da_00 = _eval_agent_tape(k_da, vp, θ, regs)
    vp[idx_d] = 1.0
    da_d1 = _eval_agent_tape(k_da, vp, θ, regs)
    (abs(da_00) < 1e-10 && abs((da_d1 - da_00) - 1.0) < 1e-9) || return nothing
    vp[idx_d] = 0.0; vp[idx_a] = 1.0
    r_a_raw = _eval_agent_tape(k_da, vp, θ, regs) - da_00

    vp[idx_a] = 0.0; vp[idx_b] = 0.0
    idx_e > 0 && (vp[idx_e] = z_vals[1])
    db_z1 = _eval_agent_tape(k_db, vp, θ, regs)
    vp[idx_b] = 1.0
    r_b_raw = _eval_agent_tape(k_db, vp, θ, regs) - db_z1
    w_val, tau_val = if idx_e > 0 && length(z_vals) >= 2 && abs(z_vals[2] - z_vals[1]) > 1e-12
        vp[idx_b] = 0.0; vp[idx_e] = z_vals[2]
        db_z2 = _eval_agent_tape(k_db, vp, θ, regs)
        wv = (db_z2 - db_z1) / (z_vals[2] - z_vals[1])
        tv = wv * z_vals[1] - db_z1
        wv, tv
    else
        Float64(get(inputs, :w, get(pdict, :w, 1.0))), Float64(get(inputs, :tau, get(pdict, :tau, 0.0)))
    end

    snap_price = function (sym::Symbol, raw::Float64)
        if haskey(inputs, sym) && abs(Float64(inputs[sym]) - raw) < 1e-12
            return Float64(inputs[sym])
        elseif haskey(pdict, sym) && abs(pdict[sym] - raw) < 1e-12
            return pdict[sym]
        end
        return raw
    end
    r_a_raw = snap_price(:r_a, haskey(inputs, :r) ? snap_price(:r, r_a_raw) : r_a_raw)
    r_b_raw = snap_price(:r_b, r_b_raw)
    w_val = snap_price(:w, w_val)
    tau_val = snap_price(:tau, tau_val)

    # Guard r_b < r_a smoothly if outer probe temporarily tests r_b >= r_a
    r_a_val = max(r_a_raw, 1e-5)
    r_b_val = min(r_b_raw, r_a_val - 1e-5)

    # Probe adjustment cost χ_tape(d, a) = k_db(d=0) - d - k_db(d=d)
    chi_tape = function (d_v::Float64, a_v::Float64)
        vq = copy(v_base)
        vq[idx_b] = 0.0; vq[idx_a] = a_v; vq[idx_c] = 0.0
        idx_e > 0 && (vq[idx_e] = z_vals[1])
        vq[idx_d] = 0.0
        q0 = _eval_agent_tape(k_db, vq, θ, regs)
        vq[idx_d] = d_v
        qd = _eval_agent_tape(k_db, vq, θ, regs)
        return q0 - d_v - qd
    end
    abs(chi_tape(0.0, 1.0)) < 1e-10 || return nothing

    c_05_1 = chi_tape(0.5, 1.0)
    c_05_4 = chi_tape(0.5, 4.0)
    c_10_1 = chi_tape(1.0, 1.0)

    b_pow = Float64(get(pdict, :b_power, st_b.grid === :power ? 0.5 : 1.0))
    a_pow = Float64(get(pdict, :a_power, st_a.grid === :power ? 0.5 : 1.0))
    dmax_p = Float64(get(pdict, :dmax, 0.0))
    alpha_p = Float64(get(pdict, :alpha, 0.36))
    delta_p = Float64(get(pdict, :delta, 0.05))
    Z_p = Float64(get(pdict, :Z, 1.0))
    B_sup_p = Float64(get(pdict, :B_supply, 1.0))

    m_ct2 = if abs(c_05_1 - c_05_4) < 1e-9 && abs(c_10_1 - 4.0 * c_05_1) < 1e-9 && c_10_1 >= 0.0
        chi_q = max(2.0 * c_10_1, 1e-8)
        haskey(pdict, :chi) && abs(pdict[:chi] - chi_q) < 1e-8 && (chi_q = pdict[:chi])
        CTTwoAsset(;
            sigma=sigma, rho=rho, r_a=r_a_val, r_b=r_b_val, chi=chi_q, w=w_val,
            z=proc_ct.z, lambda=proc_ct.Q,
            b_max=Float64(st_b.bounds[2]), a_max=Float64(st_a.bounds[2]),
            Ib=st_b.n_points, Ia=st_a.n_points, cost=:quadratic,
            dmax=dmax_p, a_power=a_pow, b_power=b_pow, tau=tau_val,
            alpha=alpha_p, delta=delta_p, Z=Z_p, B_supply=B_sup_p,
        )
    else
        a_kink_p = Float64(get(pdict, :a_kink, 0.0219))
        a_kink_p > 0.0 || (a_kink_p = 0.0219)
        a0 = max(5.0, 10.0 * a_kink_p)
        eps_d = 1e-7
        chi0_est = max(chi_tape(eps_d, a0) / eps_d, 0.0)
        haskey(pdict, :chi0) && abs(pdict[:chi0] - chi0_est) < 1e-4 && (chi0_est = pdict[:chi0])
        rem1 = chi_tape(0.5, a0) - chi0_est * 0.5
        rem2 = chi_tape(1.0, a0) - chi0_est * 1.0
        (rem1 > 1e-12 && rem2 > rem1) || return nothing
        chi2_est = log2(rem2 / rem1) - 1.0
        haskey(pdict, :chi2) && abs(pdict[:chi2] - chi2_est) < 1e-6 && (chi2_est = pdict[:chi2])
        chi2_est > 0.0 || return nothing
        c_scale = rem2 / ((1.0 / a0)^(1.0 + chi2_est) * a0)
        chi1_est = (c_scale * (1.0 + chi2_est))^(-1.0 / chi2_est)
        haskey(pdict, :chi1) && abs(pdict[:chi1] - chi1_est) < 1e-6 && (chi1_est = pdict[:chi1])
        chi1_est > 0.0 || return nothing
        cand = CTTwoAsset(;
            sigma=sigma, rho=rho, r_a=r_a_val, r_b=r_b_val, w=w_val,
            z=proc_ct.z, lambda=proc_ct.Q,
            b_max=Float64(st_b.bounds[2]), a_max=Float64(st_a.bounds[2]),
            Ib=st_b.n_points, Ia=st_a.n_points, cost=:kinked,
            chi0=chi0_est, chi1=chi1_est, chi2=chi2_est, a_kink=a_kink_p,
            dmax=dmax_p, a_power=a_pow, b_power=b_pow, tau=tau_val,
            alpha=alpha_p, delta=delta_p, Z=Z_p, B_supply=B_sup_p,
        )
        for (dt_chk, at_chk) in ((0.3, 2.0), (-0.4, 3.0), (0.2, 0.0))
            cm = _ct2_adj_cost(cand, dt_chk, max(at_chk, a_kink_p))
            ct = chi_tape(dt_chk, at_chk)
            abs(cm - ct) <= 1e-7 * max(1.0, abs(ct)) || return nothing
        end
        cand
    end

    return (model=m_ct2, st_b=st_b, st_a=st_a, c_sym=c_sym, d_sym=d_sym,
            ck=ck, θ=θ, vidx=vidx, idx_b=idx_b, idx_a=idx_a, idx_e=idx_e,
            idx_c=idx_c, idx_d=idx_d, z_vals=z_vals, proc_ct=proc_ct)
end

function _agent_solve_ct_2d_ss(
    b::AgentBlock,
    inputs::AbstractDict,
    params::AbstractDict;
    max_iter::Int=200,
    tol::Float64=1e-7,
    dt::Float64=1000.0,
    sol_override::Union{Nothing,CTTwoAssetSolution{Float64}}=nothing,
)
    ir = b.ir
    low = _agent_try_lower_ct_2d(b, inputs, params)
    low === nothing && throw(SpecificationError(
        "AgentBlock `:$(ir.name)`: two-state `@time continuous` requires liquid/illiquid `@drift` with CRRA/log consumption utility and quadratic or KMV kinked deposit adjustment cost.";
        context="AgentBlock"))
    m = low.model
    sol = if sol_override !== nothing
        sol_override
    elseif m.r_b <= 0.0
        ra_pos = max(m.r_a, 2e-3)
        rb_pos = min(1e-3, 0.5 * ra_pos)
        m_pos = _ct2_reprice(m, ra_pos, rb_pos, m.w, max(0.0, rb_pos))
        sol_w = ct_two_asset_solve(m_pos; max_iter=30, tol=1e-4, Delta=50.0, check_stationarity=false)
        ct_two_asset_solve(m; max_iter=max_iter, tol=min(tol, 1e-6), Delta=min(dt, 50.0),
                           check_stationarity=false, V_init=sol_w.V)
    else
        ct_two_asset_solve(m; max_iter=max_iter, tol=min(tol, 1e-6), Delta=dt, check_stationarity=false)
    end
    ck = low.ck
    θ = low.θ
    vidx = low.vidx
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    vbuf = zeros(Float64, length(ck.vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (vbuf[vidx[inp]] = Float64(inputs[inp]))
    end

    C_agg = _ct2_aggregate_C(sol)
    out = Dict{Symbol,Float64}()
    Ib, Ia, n_y = size(sol.g)
    for (oname, k_agg) in ck.agg_kernels
        ase_idx = findfirst(p -> p.first === oname, ir.aggregates)
        ase = ase_idx === nothing ? nothing : ir.aggregates[ase_idx].second
        if ase !== nothing && _symexpr_is_ident(ase, low.st_b.name)
            out[oname] = sol.B
        elseif ase !== nothing && _symexpr_is_ident(ase, low.st_a.name)
            out[oname] = sol.A
        elseif ase !== nothing && _symexpr_is_ident(ase, low.c_sym)
            out[oname] = C_agg
        else
            acc = 0.0
            @inbounds for k in 1:n_y
                low.idx_e > 0 && (vbuf[low.idx_e] = low.z_vals[k])
                for j in 1:Ia, i in 1:Ib
                    w_ijk = sol.g[i, j, k] * sol.bdelta[i] * sol.adelta[j]
                    w_ijk == 0.0 && continue
                    vbuf[low.idx_b] = sol.b[i]
                    vbuf[low.idx_a] = sol.a[j]
                    vbuf[low.idx_c] = sol.c[i, j, k]
                    vbuf[low.idx_d] = sol.d[i, j, k]
                    acc += w_ijk * _eval_agent_tape(k_agg, vbuf, θ, regs)
                end
            end
            out[oname] = acc
        end
    end

    std_aggs = Set{Symbol}(ir.outputs) == Set{Symbol}(first(p) for p in ir.aggregates) &&
        all(ir.aggregates) do (_, ase)
            _symexpr_is_ident(ase, low.st_b.name) ||
            _symexpr_is_ident(ase, low.st_a.name) ||
            _symexpr_is_ident(ase, low.c_sym)
        end

    return (outputs=out, ct2_model=m, ct2_sol=sol, std_aggs=std_aggs,
            st_b=low.st_b, st_a=low.st_a, c_sym=low.c_sym, d_sym=low.d_sym,
            vnames=ck.vnames, vidx=vidx, pidx=ck.pidx, θ=θ,
            agg_kernels=ck.agg_kernels, max_regs=ck.max_regs,
            idx_b=low.idx_b, idx_a=low.idx_a, idx_e=low.idx_e,
            idx_c=low.idx_c, idx_d=low.idx_d, z_vals=low.z_vals)
end

function _agent_try_lower_lifecycle_olg(
    b::AgentBlock,
    inputs::AbstractDict,
    params::AbstractDict,
)
    ir = b.ir
    cstates = [s for s in ir.states if !s.discrete]
    (length(cstates) == 1 && length(ir.controls) == 1 && !isempty(ir.transitions)) || return nothing
    st = cstates[1]
    (st.n_points >= 3 && st.bounds[2] > st.bounds[1]) || return nothing

    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    all(>(0.0), inc.states) || return nothing

    ages = ir.ages === nothing ? (1:10) : ir.ages
    J = length(ages)
    J >= 2 || return nothing
    demo = Dict{Symbol,Any}(ir.demographics...)
    surv_raw = get(demo, :survival, 0.99)
    surv = surv_raw isa AbstractVector ? Float64.(surv_raw) : fill(Float64(surv_raw), J)
    length(surv) == J || (surv = fill(Float64(surv[1]), J))
    surv[end] = 0.0
    n_pop = Float64(get(demo, :n_pop, 0.0))
    retire_age = Int(get(demo, :retire_age, get(demo, :J_retire, max(2, cld(3 * J, 4)))))
    retire_age >= 2 || return nothing
    earn_raw = get(demo, :earnings, nothing)
    earnings = earn_raw isa AbstractVector ? Float64.(earn_raw) : _lifecycle_earnings(J, retire_age)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    vidx = ck.vidx
    pidx = ck.pidx
    θ = _agent_eval_params(ir, ck, params, regs)
    pdict = Dict{Symbol,Float64}(ck.pnames[i] => θ[i] for i in eachindex(ck.pnames))
    beta = _agent_eval_discount(ir, ck, θ, regs)
    (0.0 < beta < 1.0) || return nothing

    idx_c = vidx[ir.controls[1]]
    sigma = _agent_detect_crra_sigma(ir, ck, θ, idx_c)
    sigma === nothing && return nothing

    # Require zero or absent @terminal continuation value for standard finite-life exhaustion
    if ck.terminal_kernel !== nothing
        vt0 = zeros(Float64, length(ck.vnames))
        vt0[vidx[st.name]] = 0.5 * (Float64(st.bounds[1]) + Float64(st.bounds[2]))
        abs(_eval_agent_tape(ck.terminal_kernel::TapeKernel, vt0, θ, regs)) < 1e-12 || return nothing
    end

    has_replacement = haskey(demo, :replacement) || haskey(pdict, :replacement)
    replacement = Float64(get(demo, :replacement, get(pdict, :replacement, 0.0)))
    has_annuities_key = haskey(demo, :annuities)
    annuities_eff = has_annuities_key ? Bool(demo[:annuities]) :
                    (has_replacement ? true : false)
    rebatable_bequest = has_annuities_key && !Bool(demo[:annuities])

    r_val = Float64(get(inputs, :r, get(pdict, :r, 0.03)))
    w_val = Float64(get(inputs, :w, get(pdict, :w, 1.0)))

    grid = _agent_ha_grid_1d(st, length(inc.states))
    m_lc = LifeCycleOLG{Float64}(
        J, retire_age, surv, earnings, inc, grid, beta, sigma,
        clamp(get(pdict, :alpha, 0.36), 1e-4, 1.0 - 1e-4),
        clamp(get(pdict, :delta, 0.06), 0.0, 1.0),
        max(get(pdict, :Z, 1.0), 1e-8),
        n_pop, max(replacement, 0.0), Float64(st.bounds[1]), annuities_eff,
    )
    cohort = _lc_cohort_mass(m_lc)
    L_agg = _lc_labor(m_lc, cohort)
    tau_ss, pen_ss = if has_replacement
        _lc_ss_budget(m_lc, w_val, L_agg, cohort)
    else
        (Float64(get(inputs, :tau, get(pdict, :tau, 0.0))),
         Float64(get(inputs, :pension, get(pdict, :pension, 0.0))))
    end

    # Verify the transition tape matches standard life-cycle cash-on-hand `R * a + inc_j (+ transfer) - c`
    k_trans = ck.trans_kernels[1].second
    idx_a = vidx[st.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    v_chk = zeros(Float64, length(ck.vnames))
    for inp in ir.inputs
        v_chk[vidx[inp]] = inp === :r ? r_val : inp === :w ? w_val : Float64(get(inputs, inp, 0.0))
    end
    haskey(vidx, :tau) && (v_chk[vidx[:tau]] = tau_ss)
    haskey(vidx, :pension) && (v_chk[vidx[:pension]] = pen_ss)
    haskey(vidx, :transfer) && (v_chk[vidx[:transfer]] = 0.0)

    for age_j in unique((1, min(retire_age, J)))
        vp = copy(v_chk)
        haskey(vidx, :age) && (vp[vidx[:age]] = Float64(age_j))
        haskey(vidx, :kappa_age) && (vp[vidx[:kappa_age]] = earnings[age_j])
        is_ret = age_j >= retire_age
        haskey(vidx, :retired) && (vp[vidx[:retired]] = is_ret ? 1.0 : 0.0)
        haskey(vidx, :working) && (vp[vidx[:working]] = is_ret ? 0.0 : 1.0)
        haskey(vidx, :surv_age) && (vp[vidx[:surv_age]] = age_j > 1 ? max(surv[age_j - 1], 1e-12) : 1.0)
        idx_e > 0 && (vp[idx_e] = inc.states[1])
        vp[idx_a] = 1.0; vp[idx_c] = 0.0
        t_a1_c0 = _eval_agent_tape(k_trans, vp, θ, regs)
        vp[idx_c] = 1.0
        t_a1_c1 = _eval_agent_tape(k_trans, vp, θ, regs)
        abs((t_a1_c1 - t_a1_c0) + 1.0) < 1e-9 || return nothing
        vp[idx_c] = 0.0; vp[idx_a] = 0.0
        t_a0_c0 = _eval_agent_tape(k_trans, vp, θ, regs)
        r_slope = t_a1_c0 - t_a0_c0
        gross_ann = annuities_eff ? _lc_gross_return(m_lc, r_val, age_j - 1) : (1.0 + r_val)
        (abs(r_slope - (1.0 + r_val)) < 1e-9 || abs(r_slope - gross_ann) < 1e-9) || return nothing
        exp_inc = is_ret ? pen_ss : (1.0 - tau_ss) * w_val * earnings[age_j] * inc.states[1]
        abs(t_a0_c0 - exp_inc) < 1e-8 || return nothing
    end

    return (model=m_lc, st=st, c_sym=ir.controls[1], ck=ck, θ=θ,
            r_val=r_val, w_val=w_val, cohort=cohort, L_agg=L_agg,
            tau_ss=tau_ss, pen_ss=pen_ss, has_replacement=has_replacement,
            rebatable_bequest=rebatable_bequest,
            idx_a=idx_a, idx_e=idx_e, idx_c=idx_c)
end

function _agent_solve_finite_olg_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict)
    ir = b.ir
    lc_low = _agent_try_lower_lifecycle_olg(b, inputs, params)
    if lc_low !== nothing
        m_lc = lc_low.model
        r_val, w_val = lc_low.r_val, lc_low.w_val
        tau_ss, pen_ss = lc_low.tau_ss, lc_low.pen_ss
        cohort, L_agg = lc_low.cohort, lc_low.L_agg
        transfer = 0.0
        local c_age, a_age, dist
        for _ in 1:(lc_low.rebatable_bequest ? 50 : 1)
            c_age, a_age = lifecycle_policies(m_lc, r_val, w_val;
                                              tau=tau_ss, pension=pen_ss, transfer=transfer)
            dist = lifecycle_distribution(m_lc, a_age)
            !lc_low.rebatable_bequest && break
            beq = _lc_bequest(m_lc, dist, a_age, r_val)
            if abs(beq - transfer) < 1e-10
                transfer = beq
                break
            end
            transfer = 0.5 * transfer + 0.5 * beq
        end
        a_grid = m_lc.grid.grids[1]
        n_a, n_e, J = size(dist)
        K_ss = _lc_aggregate_K(a_grid, dist)
        C_ss = _lc_aggregate_X(c_age, dist)
        Y_ss = m_lc.Z * max(K_ss, 1e-8)^m_lc.alpha * max(L_agg, 1e-12)^(1.0 - m_lc.alpha)

        a_prof = zeros(Float64, J); c_prof = zeros(Float64, J); y_prof = zeros(Float64, J)
        e_vals = m_lc.income.states
        @inbounds for j in 1:J
            mj = sum(@view dist[:, :, j])
            acc = 0.0; cc = 0.0; yy = 0.0
            for ie in 1:n_e, i in 1:n_a
                wgt = dist[i, ie, j]
                wgt == 0.0 && continue
                acc += wgt * a_grid[i]
                cc += wgt * c_age[i, ie, j]
                yy += wgt * (j < m_lc.J_retire ? (1.0 - tau_ss) * w_val * m_lc.earnings[j] * e_vals[ie] : pen_ss)
            end
            if mj > 0.0
                a_prof[j] = acc / mj; c_prof[j] = cc / mj; y_prof[j] = yy / mj
            end
        end
        lc_ss = LifeCycleSteadyState{Float64}(
            r_val, w_val, K_ss, L_agg, Y_ss, tau_ss, pen_ss, transfer,
            c_age, a_age, dist, cohort, a_prof, c_prof, y_prof,
            true, 0, 0.0, m_lc,
        )

        ck = lc_low.ck
        θ = lc_low.θ
        vidx = ck.vidx
        regs = Vector{Float64}(undef, max(1, ck.max_regs))
        vbuf = zeros(Float64, length(ck.vnames))
        for inp in ir.inputs
            haskey(inputs, inp) && (vbuf[vidx[inp]] = Float64(inputs[inp]))
        end
        haskey(vidx, :tau) && (vbuf[vidx[:tau]] = tau_ss)
        haskey(vidx, :pension) && (vbuf[vidx[:pension]] = pen_ss)
        haskey(vidx, :transfer) && (vbuf[vidx[:transfer]] = transfer)

        out = Dict{Symbol,Float64}()
        for (oname, k_agg) in ck.agg_kernels
            ase_idx = findfirst(p -> p.first === oname, ir.aggregates)
            ase = ase_idx === nothing ? nothing : ir.aggregates[ase_idx].second
            if ase !== nothing && _symexpr_is_ident(ase, lc_low.st.name)
                out[oname] = K_ss
            elseif ase !== nothing && _symexpr_is_ident(ase, lc_low.c_sym)
                out[oname] = C_ss
            else
                acc = 0.0
                for age_j in 1:J
                    haskey(vidx, :age) && (vbuf[vidx[:age]] = Float64(age_j))
                    haskey(vidx, :kappa_age) && (vbuf[vidx[:kappa_age]] = m_lc.earnings[age_j])
                    is_ret = age_j >= m_lc.J_retire
                    haskey(vidx, :retired) && (vbuf[vidx[:retired]] = is_ret ? 1.0 : 0.0)
                    haskey(vidx, :working) && (vbuf[vidx[:working]] = is_ret ? 0.0 : 1.0)
                    for je in 1:n_e
                        lc_low.idx_e > 0 && (vbuf[lc_low.idx_e] = e_vals[je])
                        for ia in 1:n_a
                            w = dist[ia, je, age_j]
                            w == 0.0 && continue
                            vbuf[lc_low.idx_a] = a_age[ia, je, age_j]
                            vbuf[lc_low.idx_c] = c_age[ia, je, age_j]
                            acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
                        end
                    end
                end
                out[oname] = acc
            end
        end

        std_aggs = Set{Symbol}(ir.outputs) == Set{Symbol}(first(p) for p in ir.aggregates) &&
            all(ir.aggregates) do (_, ase)
                _symexpr_is_ident(ase, lc_low.st.name) || _symexpr_is_ident(ase, lc_low.c_sym)
            end
        dist_cond = similar(dist)
        @inbounds for j in 1:J
            mj = max(cohort[j], 1e-15)
            dist_cond[:, :, j] .= @view(dist[:, :, j]) ./ mj
        end
        return (outputs=out, lc_ss=lc_ss, lc_model=m_lc, std_aggs=std_aggs,
                has_replacement=lc_low.has_replacement, rebatable_bequest=lc_low.rebatable_bequest,
                st_name=lc_low.st.name, c_sym=lc_low.c_sym,
                V_age=zeros(Float64, n_a, n_e, J), c_age=c_age, a_age=a_age,
                dist=dist, dist_age=dist_cond, cohort=cohort, surv=m_lc.survival,
                earnings=m_lc.earnings, retire_age=m_lc.J_retire,
                a_grid=a_grid, inc=m_lc.income, vnames=ck.vnames, vidx=vidx, pidx=ck.pidx, θ=θ,
                beta=m_lc.beta, k_flow=ck.flow_kernel::TapeKernel,
                k_trans=ck.trans_kernels[1].second, k_term=ck.terminal_kernel,
                agg_kernels=ck.agg_kernels, max_regs=ck.max_regs,
                idx_a=lc_low.idx_a, idx_e=lc_low.idx_e, idx_c=lc_low.idx_c)
    end

    st = only([s for s in ir.states if !s.discrete])
    a_grid = build_grid(st.grid, st.bounds[1], st.bounds[2], st.n_points)
    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    e_vals = inc.states
    Pi = inc.transition
    n_a, n_e = length(a_grid), length(e_vals)

    ages = ir.ages === nothing ? (1:10) : ir.ages
    J = length(ages)
    demo = Dict{Symbol,Any}(ir.demographics...)
    surv_raw = get(demo, :survival, 0.99)
    surv = surv_raw isa AbstractVector ? Float64.(surv_raw) : fill(Float64(surv_raw), J)
    length(surv) == J || (surv = fill(Float64(surv[1]), J))
    surv[end] = 0.0
    n_pop = Float64(get(demo, :n_pop, 0.0))
    retire_age = Int(get(demo, :retire_age, get(demo, :J_retire, max(2, cld(3 * J, 4)))))
    earn_raw = get(demo, :earnings, nothing)
    earnings = earn_raw isa AbstractVector ? Float64.(earn_raw) : _lifecycle_earnings(J, retire_age)

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    beta = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    k_trans = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.zero_trans_kernel
    k_term = ck.terminal_kernel

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (v_template[vidx[inp]] = Float64(inputs[inp]))
    end
    idx_a = vidx[st.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]
    idx_age = get(vidx, :age, 0)
    idx_kap = get(vidx, :kappa_age, 0)
    idx_ret = get(vidx, :retired, 0)
    idx_wrk = get(vidx, :working, 0)

    V_age = zeros(Float64, n_a, n_e, J)
    c_age = zeros(Float64, n_a, n_e, J)
    a_age = zeros(Float64, n_a, n_e, J)
    pol_idx = ones(Int, n_a, n_e)
    V_next = zeros(Float64, n_a, n_e)

    # Terminal continuation value (if @terminal is supplied)
    if k_term !== nothing
        vbuf = copy(v_template)
        for j in 1:n_e
            idx_e > 0 && (vbuf[idx_e] = e_vals[j])
            for i in 1:n_a
                vbuf[idx_a] = a_grid[i]
                V_next[i, j] = _eval_agent_tape(k_term, vbuf, θ, regs)
            end
        end
    end

    # Backward induction from age J down to 1
    for age_j in J:-1:1
        v_age = copy(v_template)
        idx_age > 0 && (v_age[idx_age] = Float64(age_j))
        idx_kap > 0 && (v_age[idx_kap] = earnings[age_j])
        is_ret = age_j >= retire_age
        idx_ret > 0 && (v_age[idx_ret] = is_ret ? 1.0 : 0.0)
        idx_wrk > 0 && (v_age[idx_wrk] = is_ret ? 0.0 : 1.0)
        beta_eff = age_j == J ? (k_term === nothing ? 0.0 : beta) : beta * surv[age_j]
        V_cur = zeros(Float64, n_a, n_e)
        c_cur = zeros(Float64, n_a, n_e)
        a_cur = zeros(Float64, n_a, n_e)
        _agent_solve_1d_bellman_step!(V_cur, pol_idx, c_cur, a_cur, V_next,
                                      a_grid, e_vals, Pi, beta_eff, k_flow, k_trans,
                                      v_age, θ, idx_a, idx_e, idx_c, true, regs)
        V_age[:, :, age_j] .= V_cur
        c_age[:, :, age_j] .= c_cur
        a_age[:, :, age_j] .= a_cur
        V_next = V_cur
    end

    # Stationary cohort mass and age-by-age Young forward pass
    cohort = ones(Float64, J)
    for j in 2:J
        cohort[j] = cohort[j - 1] * surv[j - 1] / (1.0 + n_pop)
    end
    cohort ./= sum(cohort)

    dist_age = zeros(Float64, n_a, n_e, J)
    # Newborns start at lower asset bound with stationary income distribution
    for je in 1:n_e
        dist_age[1, je, 1] = inc.stationary_dist[je]
    end
    for age_j in 1:(J - 1)
        Lam = _agent_young_matrix_1d(a_age[:, :, age_j], a_grid, Pi)
        d_next = Lam * vec(dist_age[:, :, age_j])
        dist_age[:, :, age_j + 1] .= reshape(d_next, n_a, n_e)
    end

    out = Dict{Symbol,Float64}()
    for (oname, k_agg) in ck.agg_kernels
        acc = 0.0
        vbuf = copy(v_template)
        for age_j in 1:J
            idx_age > 0 && (vbuf[idx_age] = Float64(age_j))
            idx_kap > 0 && (vbuf[idx_kap] = earnings[age_j])
            is_ret = age_j >= retire_age
            idx_ret > 0 && (vbuf[idx_ret] = is_ret ? 1.0 : 0.0)
            idx_wrk > 0 && (vbuf[idx_wrk] = is_ret ? 0.0 : 1.0)
            mj = cohort[age_j]
            for je in 1:n_e
                idx_e > 0 && (vbuf[idx_e] = e_vals[je])
                for ia in 1:n_a
                    w = mj * dist_age[ia, je, age_j]
                    w == 0.0 && continue
                    vbuf[idx_a] = a_age[ia, je, age_j]
                    idx_c > 0 && (vbuf[idx_c] = c_age[ia, je, age_j])
                    acc += w * _eval_agent_tape(k_agg, vbuf, θ, regs)
                end
            end
        end
        out[oname] = acc
    end
    return (outputs=out, lc_ss=nothing, lc_model=nothing, std_aggs=false,
            has_replacement=false, rebatable_bequest=false,
            V_age=V_age, c_age=c_age, a_age=a_age, dist_age=dist_age,
            cohort=cohort, surv=surv, earnings=earnings, retire_age=retire_age,
            a_grid=a_grid, inc=inc, vnames=vnames, vidx=vidx, pidx=pidx, θ=θ,
            beta=beta, k_flow=k_flow, k_trans=k_trans, k_term=k_term,
            agg_kernels=ck.agg_kernels, max_regs=ck.max_regs,
            idx_a=idx_a, idx_e=idx_e, idx_c=idx_c)
end

function _agent_solve_dcegm_ss(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                               max_iter::Int=120, tol::Float64=1e-6)
    ir = b.ir
    st_c = only([s for s in ir.states if !s.discrete])
    st_d = only([s for s in ir.states if s.discrete])
    a_grid = build_grid(st_c.grid, st_c.bounds[1], st_c.bounds[2], st_c.n_points)
    sname, proc_disc = _agent_discretize_shocks(ir)
    inc = proc_disc isa IncomeProcess ? proc_disc :
          IncomeProcess{Float64}(ones(1, 1), [1.0], [1.0], :trivial)
    e_vals = inc.states
    Pi = inc.transition
    n_a, n_e = length(a_grid), length(e_vals)
    opts = st_d.values
    n_d = length(opts)
    absorbing_mask = Bool[o in st_d.absorbing for o in opts]
    sigma_taste = st_d.taste_scale

    ck = _get_compiled_agent_kernels(b, params)
    regs = Vector{Float64}(undef, max(1, ck.max_regs))
    pidx = ck.pidx
    vnames = ck.vnames
    vidx = ck.vidx
    θ = _agent_eval_params(ir, ck, params, regs)
    beta = _agent_eval_discount(ir, ck, θ, regs)
    k_flow = _agent_require_flow_kernel(ir, ck)
    k_trans = !isempty(ck.trans_kernels) ? ck.trans_kernels[1].second : ck.zero_trans_kernel

    v_template = zeros(Float64, length(vnames))
    for inp in ir.inputs
        haskey(inputs, inp) && (v_template[vidx[inp]] = Float64(inputs[inp]))
    end
    idx_a = vidx[st_c.name]
    idx_d = vidx[st_d.name]
    idx_e = sname === nothing ? 0 : get(vidx, sname, 0)
    idx_c = isempty(ir.controls) ? 0 : vidx[ir.controls[1]]
    opt_vidxs = Int[vidx[o] for o in opts]

    is_finite = ir.horizon === :finite && ir.ages !== nothing
    J = is_finite ? length(ir.ages) : 1

    # Resolve optional @information Shannon(...) for DCEGM-RI (Steiner, Stewart & Matějka 2017)
    pdict_info = block_parameters(b)
    for (k, v) in params
        pdict_info[Symbol(k)] = Float64(v)
    end
    blk_info = block_information(b, pdict_info)
    is_ri_dc = blk_info isa Shannon
    ri_omega = if is_ri_dc
        sh = blk_info::Shannon
        if sh.cost !== nothing
            Float64(information_cost_per_nat(sh))
        elseif sh.capacity !== nothing && isinf(sh.capacity)
            0.0
        elseif sh.capacity !== nothing && sh.capacity == 0.0
            Inf
        else
            1.0
        end
    else
        0.0
    end
    ri_cap_nats = (is_ri_dc && (blk_info::Shannon).capacity !== nothing) ?
                  Float64(information_capacity_nats(blk_info::Shannon)) : nothing

    function _dcegm_step(V_next_all::Array{Float64,3},
                         prior_p::Vector{Float64}=fill(1.0 / n_d, n_d),
                         om_nat::Float64=ri_omega)
        # V_next_all is (n_a, n_e, n_d): value entering next period in discrete state d'
        V_choice = zeros(Float64, n_a, n_e, n_d)
        c_choice = zeros(Float64, n_a, n_e, n_d)
        a_choice = zeros(Float64, n_a, n_e, n_d)
        pol_idx = ones(Int, n_a, n_e)
        for d_idx in 1:n_d
            v_d = copy(v_template)
            v_d[idx_d] = Float64(d_idx)
            for k in 1:n_d
                v_d[opt_vidxs[k]] = k == d_idx ? 1.0 : 0.0
            end
            Vc = zeros(Float64, n_a, n_e)
            cc = zeros(Float64, n_a, n_e)
            ac = zeros(Float64, n_a, n_e)
            _agent_solve_1d_bellman_step!(Vc, pol_idx, cc, ac, V_next_all[:, :, d_idx],
                                          a_grid, e_vals, Pi, beta, k_flow, k_trans,
                                          v_d, θ, idx_a, idx_e, idx_c, true, regs)
            V_choice[:, :, d_idx] .= Vc
            c_choice[:, :, d_idx] .= cc
            a_choice[:, :, d_idx] .= ac
        end

        # Upper discrete-choice envelope respecting absorbing states & Shannon RI priors
        V_out = zeros(Float64, n_a, n_e, n_d)
        choice_prob = zeros(Float64, n_a, n_e, n_d, n_d) # (a, e, cur_d, chosen_d)
        @inbounds for d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
            if absorbing_mask[d_cur]
                V_out[i, j, d_cur] = V_choice[i, j, d_cur]
                choice_prob[i, j, d_cur, d_cur] = 1.0
            elseif is_ri_dc && om_nat > 0.0 && isfinite(om_nat)
                lmax = -Inf
                for dc in 1:n_d
                    if prior_p[dc] > 0.0 && isfinite(V_choice[i, j, dc])
                        lv = V_choice[i, j, dc] / om_nat + log(prior_p[dc])
                        lv > lmax && (lmax = lv)
                    end
                end
                if isfinite(lmax)
                    s_exp = 0.0
                    for dc in 1:n_d
                        if prior_p[dc] > 0.0 && isfinite(V_choice[i, j, dc])
                            w = exp(V_choice[i, j, dc] / om_nat + log(prior_p[dc]) - lmax)
                            choice_prob[i, j, d_cur, dc] = w
                            s_exp += w
                        end
                    end
                    V_out[i, j, d_cur] = om_nat * (lmax + log(s_exp))
                    for dc in 1:n_d
                        choice_prob[i, j, d_cur, dc] /= s_exp
                    end
                else
                    best_v = -Inf; best_d = 1
                    for dc in 1:n_d
                        V_choice[i, j, dc] > best_v && (best_v = V_choice[i, j, dc]; best_d = dc)
                    end
                    V_out[i, j, d_cur] = best_v
                    choice_prob[i, j, d_cur, best_d] = 1.0
                end
            elseif is_ri_dc && isinf(om_nat)
                acc_v = 0.0
                for dc in 1:n_d
                    choice_prob[i, j, d_cur, dc] = prior_p[dc]
                    acc_v += prior_p[dc] * V_choice[i, j, dc]
                end
                V_out[i, j, d_cur] = acc_v
            elseif !is_ri_dc && sigma_taste > 0.0
                vmax = maximum(V_choice[i, j, dc] for dc in 1:n_d)
                s_exp = 0.0
                for dc in 1:n_d
                    s_exp += exp((V_choice[i, j, dc] - vmax) / sigma_taste)
                end
                V_out[i, j, d_cur] = vmax + sigma_taste * log(s_exp)
                for dc in 1:n_d
                    choice_prob[i, j, d_cur, dc] = exp((V_choice[i, j, dc] - vmax) / sigma_taste) / s_exp
                end
            else
                best_v = -Inf; best_d = 1
                for dc in 1:n_d
                    if V_choice[i, j, dc] > best_v
                        best_v = V_choice[i, j, dc]; best_d = dc
                    end
                end
                V_out[i, j, d_cur] = best_v
                choice_prob[i, j, d_cur, best_d] = 1.0
            end
        end
        return V_out, V_choice, c_choice, a_choice, choice_prob
    end

    if is_finite
        V_next = zeros(Float64, n_a, n_e, n_d)
        c_all = Vector{Array{Float64,3}}(undef, J)
        a_all = Vector{Array{Float64,3}}(undef, J)
        p_all = Vector{Array{Float64,4}}(undef, J)
        for age_j in J:-1:1
            V_out, _, cc, ac, cp = _dcegm_step(V_next)
            c_all[age_j] = cc; a_all[age_j] = ac; p_all[age_j] = cp
            V_next = V_out
        end
        # Forward distribution across ages 1..J (start in regime 1 at a_grid[1])
        dist = zeros(Float64, n_a, n_e, n_d, J)
        for je in 1:n_e
            dist[1, je, 1, 1] = inc.stationary_dist[je]
        end
        for age_j in 1:(J - 1)
            for d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
                mass = dist[i, j, d_cur, age_j]
                mass == 0.0 && continue
                for dc in 1:n_d
                    prob = p_all[age_j][i, j, d_cur, dc]
                    prob == 0.0 && continue
                    ap = clamp(a_all[age_j][i, j, dc], a_grid[1], a_grid[end])
                    idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
                    i_lo, i_hi = idx, min(idx + 1, n_a)
                    denom = a_grid[i_hi] - a_grid[i_lo]
                    w_hi = denom > 0.0 ? clamp((ap - a_grid[i_lo]) / denom, 0.0, 1.0) : 0.0
                    w_lo = 1.0 - w_hi
                    for jp in 1:n_e
                        mp = mass * prob * Pi[j, jp]
                        dist[i_lo, jp, dc, age_j + 1] += mp * w_lo
                        dist[i_hi, jp, dc, age_j + 1] += mp * w_hi
                    end
                end
            end
        end
        out = Dict{Symbol,Float64}()
        for (oname, k_agg) in ck.agg_kernels
            acc = 0.0
            vbuf = copy(v_template)
            w_age = 1.0 / J
            for age_j in 1:J, d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
                mass = w_age * dist[i, j, d_cur, age_j]
                mass == 0.0 && continue
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for dc in 1:n_d
                    prob = p_all[age_j][i, j, d_cur, dc]
                    prob == 0.0 && continue
                    vbuf[idx_d] = Float64(dc)
                    for k in 1:n_d; vbuf[opt_vidxs[k]] = k == dc ? 1.0 : 0.0; end
                    vbuf[idx_a] = a_all[age_j][i, j, dc]
                    idx_c > 0 && (vbuf[idx_c] = c_all[age_j][i, j, dc])
                    acc += mass * prob * _eval_agent_tape(k_agg, vbuf, θ, regs)
                end
            end
            out[oname] = acc
        end
        return (outputs=out, finite=true, J=J, c_all=c_all, a_all=a_all, p_all=p_all,
                dist=dist, a_grid=a_grid, inc=inc, opts=opts,
                vnames=vnames, vidx=vidx, pidx=pidx, θ=θ, beta=beta)
    else
        V = zeros(Float64, n_a, n_e, n_d)
        V_ch = zeros(Float64, n_a, n_e, n_d)
        c_ch = zeros(Float64, n_a, n_e, n_d)
        a_ch = zeros(Float64, n_a, n_e, n_d)
        p_ch = zeros(Float64, n_a, n_e, n_d, n_d)
        prior_p = fill(1.0 / n_d, n_d)
        cur_om = ri_omega
        N = n_a * n_e * n_d
        D = fill(1.0 / N, N)
        nonabs = findall(!, absorbing_mask)

        n_outer = (is_ri_dc && n_d > 1 && !isempty(nonabs) && cur_om > 0.0) ? 25 : 1
        for outer in 1:n_outer
            for _ in 1:max_iter
                V_new, V_ch, c_ch, a_ch, p_ch = _dcegm_step(V, prior_p, cur_om)
                diff = maximum(abs, V_new .- V)
                V = V_new
                diff < tol && break
            end
            # Joint stationary distribution over (a, e, d)
            rows = Int[]; cols = Int[]; vals = Float64[]
            for d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
                col = ((d_cur - 1) * n_e + (j - 1)) * n_a + i
                for dc in 1:n_d
                    prob = p_ch[i, j, d_cur, dc]
                    prob == 0.0 && continue
                    ap = clamp(a_ch[i, j, dc], a_grid[1], a_grid[end])
                    idx = clamp(searchsortedlast(a_grid, ap), 1, n_a - 1)
                    i_lo, i_hi = idx, min(idx + 1, n_a)
                    denom = a_grid[i_hi] - a_grid[i_lo]
                    w_hi = denom > 0.0 ? clamp((ap - a_grid[i_lo]) / denom, 0.0, 1.0) : 0.0
                    w_lo = 1.0 - w_hi
                    for jp in 1:n_e
                        p = prob * Pi[j, jp]
                        p == 0.0 && continue
                        base = ((dc - 1) * n_e + (jp - 1)) * n_a
                        push!(rows, base + i_lo); push!(cols, col); push!(vals, p * w_lo)
                        push!(rows, base + i_hi); push!(cols, col); push!(vals, p * w_hi)
                    end
                end
            end
            Lambda = sparse(rows, cols, vals, N, N)
            D, _ = _stationary_dist_young(Lambda; max_iter=10_000, tol=1e-12)
            if !is_ri_dc || n_outer == 1
                break
            end
            # Blahut–Arimoto endogenous prior P(d) = E[P(d | s)] update over stationary D
            S_cnt = n_a * n_e
            U_mat = Matrix{Float64}(undef, n_d, S_cnt)
            mu_vec = zeros(Float64, S_cnt)
            col_s = 0
            for j in 1:n_e, i in 1:n_a
                col_s += 1
                for d0 in nonabs
                    mu_vec[col_s] += D[((d0 - 1) * n_e + (j - 1)) * n_a + i]
                end
                for dc in 1:n_d
                    U_mat[dc, col_s] = isfinite(V_ch[i, j, dc]) ? V_ch[i, j, dc] : -1e12
                end
            end
            wt_s = sum(mu_vec)
            if wt_s <= 1e-15
                fill!(mu_vec, 1.0 / S_cnt)
            else
                mu_vec ./= wt_s
            end
            pos = findall(>(1e-15), mu_vec)
            U_pos = U_mat[:, pos]
            mu_pos = mu_vec[pos]
            mu_pos ./= sum(mu_pos)
            if ri_cap_nats !== nothing && isfinite(ri_cap_nats) && ri_cap_nats > 0.0
                lo_o, hi_o = 1e-5, 1e3
                for _ in 1:30
                    mid_o = sqrt(lo_o * hi_o)
                    rm = _solve_ri_discrete_kernel(U_pos, mu_pos, mid_o; tol=1e-10, max_iter=2000)
                    if abs(rm.mutual_info_nats - ri_cap_nats) < 1e-6 * max(1.0, ri_cap_nats)
                        cur_om = mid_o; break
                    elseif rm.mutual_info_nats > ri_cap_nats
                        lo_o = mid_o
                    else
                        hi_o = mid_o
                    end
                    cur_om = mid_o
                end
            end
            ba = _solve_ri_discrete_kernel(U_pos, mu_pos, cur_om; tol=1e-11, max_iter=3000)
            p_new = ba.uncond_probs
            dp = maximum(abs, p_new .- prior_p)
            prior_p .= 0.8 .* p_new .+ 0.2 .* prior_p
            prior_p ./= sum(prior_p)
            dp < 1e-7 && break
        end
        if is_ri_dc
            for dc in 1:n_d
                prior_p[dc] < 1e-7 && (prior_p[dc] = 0.0)
            end
            sum(prior_p) > 0.0 && (prior_p ./= sum(prior_p))
        end
        cset = Int[dc for dc in 1:n_d if prior_p[dc] > 0.0]
        out = Dict{Symbol,Float64}()
        for (oname, k_agg) in ck.agg_kernels
            acc = 0.0
            vbuf = copy(v_template)
            for d_cur in 1:n_d, j in 1:n_e, i in 1:n_a
                mass = D[((d_cur - 1) * n_e + (j - 1)) * n_a + i]
                mass == 0.0 && continue
                idx_e > 0 && (vbuf[idx_e] = e_vals[j])
                for dc in 1:n_d
                    prob = p_ch[i, j, d_cur, dc]
                    prob == 0.0 && continue
                    vbuf[idx_d] = Float64(dc)
                    for k in 1:n_d; vbuf[opt_vidxs[k]] = k == dc ? 1.0 : 0.0; end
                    vbuf[idx_a] = a_ch[i, j, dc]
                    idx_c > 0 && (vbuf[idx_c] = c_ch[i, j, dc])
                    acc += mass * prob * _eval_agent_tape(k_agg, vbuf, θ, regs)
                end
            end
            out[oname] = acc
        end
        return (outputs=out, finite=false, V=V, c_ch=c_ch, a_ch=a_ch, p_ch=p_ch,
                dist=D, a_grid=a_grid, inc=inc, opts=opts,
                uncond_probs=prior_p, consideration_set=cset, ri_omega_nat=cur_om,
                vnames=vnames, vidx=vidx, pidx=pidx, θ=θ, beta=beta)
    end
end

function _agent_full_steady_state(b::AgentBlock, inputs::AbstractDict, params::AbstractDict;
                                  ss_hint=nothing)
    ir = b.ir
    has_disc = any(s -> s.discrete, ir.states)
    n_cont = count(s -> !s.discrete, ir.states)
    if has_disc
        return _agent_solve_dcegm_ss(b, inputs, params)
    elseif ir.clock === :continuous
        if n_cont == 2
            sol_hint = ss_hint isa CTTwoAssetGE{Float64} ? ss_hint.solution :
                       (ss_hint isa CTTwoAssetSolution{Float64} ? ss_hint : nothing)
            return _agent_solve_ct_2d_ss(b, inputs, params; sol_override=sol_hint)
        elseif n_cont == 1
            return _agent_solve_ct_hjb_ss(b, inputs, params)
        else
            throw(SpecificationError(
                "AgentBlock `:$(ir.name)`: `@time continuous` supports 1 or 2 continuous states, got $n_cont.";
                context="AgentBlock"))
        end
    elseif ir.horizon === :finite
        return _agent_solve_finite_olg_ss(b, inputs, params)
    elseif n_cont == 2
        return _agent_solve_discrete_2d_ss(b, inputs, params)
    elseif n_cont == 1
        return _agent_solve_discrete_1d_ss(b, inputs, params)
    else
        throw(SpecificationError(
            "AgentBlock `:$(ir.name)`: expected 1 or 2 continuous states, got $n_cont.";
            context="AgentBlock"))
    end
end

function block_steady_state(b::AgentBlock, inputs::AbstractDict, params::AbstractDict)
    return _agent_full_steady_state(b, inputs, params).outputs
end

function _agent_extract_ss_inputs(ir::AgentBlockIR, ss, input_paths::Union{Nothing,AbstractDict})
    in_ss = Dict{Symbol,Float64}()
    for inp in ir.inputs
        if ss isa AbstractDict && haskey(ss, inp)
            in_ss[inp] = Float64(ss[inp])
        elseif ss isa HASteadyState && haskey(ss.prices, inp)
            in_ss[inp] = Float64(ss.prices[inp])
        elseif ss isa CTSteadyState && (inp === :r || inp === :w)
            in_ss[inp] = Float64(inp === :r ? ss.r : ss.w)
        elseif ss isa CTTwoAssetGE && inp in (:r_a, :r_b, :w, :tau)
            in_ss[inp] = Float64(getfield(ss, inp))
        elseif ss isa LifeCycleSteadyState && inp in (:r, :w, :tau, :pension, :transfer)
            in_ss[inp] = Float64(getfield(ss, inp))
        elseif input_paths !== nothing && haskey(input_paths, inp)
            in_ss[inp] = Float64(input_paths[inp][end])
        else
            in_ss[inp] = 0.0
        end
    end
    return in_ss
end

function block_transition(b::AgentBlock, input_paths::AbstractDict, ss,
                          params::AbstractDict, T::Int)
    ir = b.ir
    in_ss = _agent_extract_ss_inputs(ir, ss, input_paths)
    full_ss = _agent_full_steady_state(b, in_ss, params; ss_hint=ss)
    return _agent_block_transition_from_ss(b, input_paths, in_ss, params, T, full_ss)
end

function _agent_block_transition_from_ss(
    b::AgentBlock,
    input_paths::AbstractDict,
    in_ss::Dict{Symbol,Float64},
    params::AbstractDict,
    T::Int,
    full_ss,
)
    ir = b.ir

    has_disc = any(s -> s.discrete, ir.states)
    n_cont = count(s -> !s.discrete, ir.states)

    # 1. Discrete 1D infinite-horizon HA (EGM fast-path or general Howard-VFI)
    if !has_disc && ir.clock === :discrete && ir.horizon === :infinite && n_cont == 1
        if full_ss.ip !== nothing
            ip = full_ss.ip::IndividualProblem{Float64}
            grid = full_ss.grid::HAGrid{Float64}
            ha_ss = full_ss.ha_ss::HASteadyState{Float64}
            raw_proc = full_ss.raw_proc
            if full_ss.std_aggs && !(raw_proc isa AbstractEndogenousProcess)
                hb = HetBlock(ha_ss, ip, grid, full_ss.inc_eff;
                              inputs=ir.inputs, outputs=ir.outputs, name=ir.name, dx=1e-4)
                ipaths = Dict{Symbol,Vector{Float64}}(
                    inp => haskey(input_paths, inp) ? Float64.(input_paths[inp]) : fill(in_ss[inp], T)
                    for inp in ir.inputs
                )
                raw = _block_evaluate(hb, ipaths, T)
                return Dict{Symbol,Vector{Float64}}(o => Float64.(raw[o]) for o in ir.outputs)
            end
            c_store = Vector{Matrix{Float64}}(undef, T)
            a_store = Vector{Matrix{Float64}}(undef, T)
            Pi_store = Vector{Matrix{Float64}}(undef, T)
            c_next = copy(ha_ss.policies[:consumption])
            prices_next = copy(ha_ss.prices)
            for t in T:-1:1
                prices_t = copy(ha_ss.prices)
                for inp in ir.inputs
                    prices_t[inp] = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
                end
                Pi_t = _eval_proc_transition(raw_proc, prices_t, full_ss.inc.transition)
                Pi_store[t] = Pi_t
                c_now, a_now = _egm_backward_step(ip, grid, full_ss.inc_eff, prices_t, c_next;
                                                  prices_next=prices_next, Pi=Pi_t)
                c_store[t] = c_now
                a_store[t] = a_now
                c_next = c_now
                prices_next = prices_t
            end
            D = copy(full_ss.dist)
            v_t = zeros(Float64, length(full_ss.vnames))
            regs_tr = Vector{Float64}(undef, max(1, full_ss.max_regs))
            out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T) for o in ir.outputs)
            for t in 1:T
                for inp in ir.inputs
                    v_t[full_ss.vidx[inp]] = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
                end
                aggs_t = _agent_eval_aggregates_1d(full_ss.agg_kernels, full_ss.a_grid, full_ss.inc.states,
                                                   a_store[t], c_store[t], D, v_t, full_ss.θ,
                                                   full_ss.idx_a, full_ss.idx_e, full_ss.idx_c, regs_tr)
                for o in ir.outputs
                    out[o][t] = aggs_t[o]
                end
                if t < T
                    D = _build_transition_matrix(a_store[t], grid, Pi_store[t]) * D
                end
            end
            return out
        end

        n_a, n_e = length(full_ss.a_grid), length(full_ss.inc.states)
        raw_proc = isempty(ir.processes) ? nothing : ir.processes[1].second
        Pi_store = Vector{Matrix{Float64}}(undef, T)
        c_store = Vector{Matrix{Float64}}(undef, T)
        a_store = Vector{Matrix{Float64}}(undef, T)
        V_next = copy(full_ss.V)
        V_cur = similar(V_next)
        pol_idx = ones(Int, n_a, n_e)
        v_t = zeros(Float64, length(full_ss.vnames))
        inp_t = Dict{Symbol,Float64}()
        regs_tr = Vector{Float64}(undef, max(1, full_ss.max_regs))
        for t in T:-1:1
            for inp in ir.inputs
                val = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
                v_t[full_ss.vidx[inp]] = val
                inp_t[inp] = val
            end
            Pi_t = _eval_proc_transition(raw_proc, inp_t, full_ss.inc.transition)
            Pi_store[t] = Pi_t
            c_now = zeros(Float64, n_a, n_e)
            a_now = zeros(Float64, n_a, n_e)
            _agent_solve_1d_bellman_step!(V_cur, pol_idx, c_now, a_now, V_next,
                                          full_ss.a_grid, full_ss.inc.states, Pi_t,
                                          full_ss.beta, full_ss.k_flow, full_ss.k_trans,
                                          v_t, full_ss.θ, full_ss.idx_a, full_ss.idx_e, full_ss.idx_c,
                                          full_ss.c_in_trans, regs_tr)
            c_store[t] = c_now
            a_store[t] = a_now
            V_next = copy(V_cur)
        end
        D = copy(full_ss.dist)
        out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T) for o in ir.outputs)
        for t in 1:T
            for inp in ir.inputs
                v_t[full_ss.vidx[inp]] = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
            end
            aggs_t = _agent_eval_aggregates_1d(full_ss.agg_kernels, full_ss.a_grid, full_ss.inc.states,
                                               a_store[t], c_store[t], D, v_t, full_ss.θ,
                                               full_ss.idx_a, full_ss.idx_e, full_ss.idx_c, regs_tr)
            for o in ir.outputs
                out[o][t] = aggs_t[o]
            end
            if t < T
                Lam = _agent_young_matrix_1d(a_store[t], full_ss.a_grid, Pi_store[t])
                D = Lam * D
            end
        end
        return out
    end

    # 2. Discrete 2D infinite-horizon HA (nested-EGM HetBlock fast-path)
    if !has_disc && ir.clock === :discrete && ir.horizon === :infinite && n_cont == 2 &&
       full_ss.ip !== nothing && full_ss.std_aggs
        hb = HetBlock(full_ss.ha_ss::HASteadyState{Float64},
                      full_ss.ip::IndividualProblem{Float64},
                      full_ss.grid::HAGrid{Float64},
                      full_ss.inc_eff::IncomeProcess{Float64};
                      inputs=ir.inputs, outputs=ir.outputs, name=ir.name, dx=1e-4)
        ipaths = Dict{Symbol,Vector{Float64}}(
            inp => haskey(input_paths, inp) ? Float64.(input_paths[inp]) : fill(in_ss[inp], T)
            for inp in ir.inputs
        )
        raw = _block_evaluate(hb, ipaths, T)
        return Dict{Symbol,Vector{Float64}}(o => Float64.(raw[o]) for o in ir.outputs)
    end

    # 3. Continuous-time 1D HJB-KFE dynamic backward-HJB + forward-KFE transition (Bridge 2)
    if !has_disc && ir.clock === :continuous && n_cont == 1
        dt_tr = 0.25
        if full_ss.ct_model !== nothing && full_ss.std_aggs
            m_ct = full_ss.ct_model::CTAiyagari{Float64}
            ct_ss = full_ss.ct_ss::CTSteadyState{Float64}
            ipaths = Dict{Symbol,Vector{Float64}}(
                :r => haskey(input_paths, :r) ? Float64.(input_paths[:r]) : fill(ct_ss.r, T),
                :w => haskey(input_paths, :w) ? Float64.(input_paths[:w]) : fill(ct_ss.w, T),
            )
            raw = _ct_block_eval(m_ct, ct_ss, ir.outputs, dt_tr, ipaths, T)
            return Dict{Symbol,Vector{Float64}}(o => Float64.(raw[o]) for o in ir.outputs)
        end
        I = length(full_ss.a_grid)
        nz = length(full_ss.z_vals)
        N = I * nz
        da = full_ss.da
        inv_dt = 1.0 / dt_tr
        Avec = Vector{SparseMatrixCSC{Float64,Int}}(undef, T)
        cmat = Vector{Matrix{Float64}}(undef, T)
        V = vec(copy(full_ss.v))
        c_guess = copy(full_ss.c_pol)
        v_t = zeros(Float64, length(full_ss.vnames))
        y_flow = zeros(Float64, I, nz)
        regs_tr = Vector{Float64}(undef, max(1, full_ss.max_regs))
        rhs = Vector{Float64}(undef, N)
        F_hjb_ref = Ref{Any}(nothing)
        cp_hjb_ref = Ref{Vector{Int}}(Int[])
        rv_hjb_ref = Ref{Vector{Int}}(Int[])
        for t in T:-1:1
            for inp in ir.inputs
                v_t[full_ss.vidx[inp]] = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
            end
            for j in 1:nz
                full_ss.idx_e > 0 && (v_t[full_ss.idx_e] = full_ss.z_vals[j])
                for i in 1:I
                    v_t[full_ss.idx_a] = full_ss.a_grid[i]
                    full_ss.idx_c > 0 && (v_t[full_ss.idx_c] = 0.0)
                    y_flow[i, j] = _eval_agent_tape(full_ss.k_drift, v_t, full_ss.θ, regs_tr)
                end
            end
            c_t, _, u_vec, A_t = _agent_ct_hjb_policy_gen(
                I, nz, da, reshape(V, I, nz), y_flow, c_guess, full_ss.Aswitch,
                full_ss.sigma, full_ss.k_flow, v_t, full_ss.θ,
                full_ss.a_grid, full_ss.z_vals, full_ss.idx_a, full_ss.idx_e, full_ss.idx_c, regs_tr)
            Avec[t] = A_t
            cmat[t] = c_t
            c_guess = c_t
            if t > 1
                @inbounds for k in 1:N
                    rhs[k] = u_vec[k] + V[k] * inv_dt
                end
                B_hjb = (inv_dt + full_ss.rho) * LinearAlgebra.I - A_t
                F_hjb = _sparse_lu_reuse!(F_hjb_ref, cp_hjb_ref, rv_hjb_ref, B_hjb)
                V = F_hjb \ rhs
            end
        end
        w_a = _ct_grid_weights(full_ss.a_grid)
        w_vec = repeat(w_a, nz)
        mcur = vec(copy(full_ss.g)) .* w_vec
        F_kfe_ref = Ref{Any}(nothing)
        cp_kfe_ref = Ref{Vector{Int}}(Int[])
        rv_kfe_ref = Ref{Vector{Int}}(Int[])
        out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T) for o in ir.outputs)
        st_name = only([s for s in ir.states if !s.discrete]).name
        for t in 1:T
            m_enter = reshape(copy(mcur), I, nz)
            B_kfe = LinearAlgebra.I - dt_tr * copy(transpose(Avec[t]))
            F_kfe = _sparse_lu_reuse!(F_kfe_ref, cp_kfe_ref, rv_kfe_ref, B_kfe)
            mnext = max.(F_kfe \ mcur, 0.0)
            mnext ./= sum(mnext)
            m_end = reshape(mnext, I, nz)
            for inp in ir.inputs
                v_t[full_ss.vidx[inp]] = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
            end
            for (oname, k_agg) in full_ss.agg_kernels
                ase_idx = findfirst(p -> p.first === oname, ir.aggregates)
                ase = ase_idx === nothing ? nothing : ir.aggregates[ase_idx].second
                m_use = (ase !== nothing && _symexpr_is_ident(ase, st_name)) ? m_end : m_enter
                acc = 0.0
                for j in 1:nz
                    full_ss.idx_e > 0 && (v_t[full_ss.idx_e] = full_ss.z_vals[j])
                    for i in 1:I
                        w_ij = m_use[i, j]
                        w_ij == 0.0 && continue
                        v_t[full_ss.idx_a] = full_ss.a_grid[i]
                        full_ss.idx_c > 0 && (v_t[full_ss.idx_c] = cmat[t][i, j])
                        acc += w_ij * _eval_agent_tape(k_agg, v_t, full_ss.θ, regs_tr)
                    end
                end
                out[oname][t] = acc
            end
            mcur = mnext
        end
        return out
    end

    # 4. Continuous-time 2D KMV HJB-KFE dynamic backward-HJB + forward-KFE transition (Bridge 2)
    if !has_disc && ir.clock === :continuous && n_cont == 2
        m2 = full_ss.ct2_model::CTTwoAsset{Float64}
        sol2 = full_ss.ct2_sol::CTTwoAssetSolution{Float64}
        ra_p = haskey(input_paths, :r_a) ? Float64.(input_paths[:r_a]) :
               (haskey(input_paths, :r) ? Float64.(input_paths[:r]) : fill(m2.r_a, T))
        rb_p = haskey(input_paths, :r_b) ? Float64.(input_paths[:r_b]) : fill(m2.r_b, T)
        w_p = haskey(input_paths, :w) ? Float64.(input_paths[:w]) : fill(m2.w, T)
        tau_p = haskey(input_paths, :tau) ? Float64.(input_paths[:tau]) : fill(m2.tau, T)
        Bout, Aout, Cout, _, _ = _ct2_pe_path(m2, sol2, ra_p, rb_p, w_p, tau_p; dt=0.25)
        out = Dict{Symbol,Vector{Float64}}()
        for o in ir.outputs
            ase_idx = findfirst(p -> p.first === o, ir.aggregates)
            ase = ase_idx === nothing ? nothing : ir.aggregates[ase_idx].second
            if ase !== nothing && _symexpr_is_ident(ase, full_ss.st_b.name)
                out[o] = copy(Bout)
            elseif ase !== nothing && _symexpr_is_ident(ase, full_ss.st_a.name)
                out[o] = copy(Aout)
            else
                out[o] = copy(Cout)
            end
        end
        return out
    end

    # 5. Finite-age OLG backward-EGM + forward-cohort dynamic transition (Bridge 3)
    if !has_disc && ir.clock === :discrete && ir.horizon === :finite && full_ss.lc_model !== nothing
        m_lc = full_ss.lc_model::LifeCycleOLG{Float64}
        lc_ss = full_ss.lc_ss::LifeCycleSteadyState{Float64}
        rpath = haskey(input_paths, :r) ? Float64.(input_paths[:r]) : fill(lc_ss.r, T)
        wpath = haskey(input_paths, :w) ? Float64.(input_paths[:w]) : fill(lc_ss.w, T)
        taupath = haskey(input_paths, :tau) ? Float64.(input_paths[:tau]) : fill(lc_ss.tau, T)
        penpath = if haskey(input_paths, :pension)
            Float64.(input_paths[:pension])
        elseif full_ss.has_replacement && m_lc.replacement > 0.0
            Float64[_lc_ss_budget(m_lc, wpath[t], lc_ss.L, lc_ss.cohort_mass)[2] for t in 1:T]
        else
            fill(lc_ss.pension, T)
        end
        trpath = haskey(input_paths, :transfer) ? Float64.(input_paths[:transfer]) : fill(lc_ss.transfer, T)
        a_grid = m_lc.grid.grids[1]
        n_a, n_e = length(a_grid), length(m_lc.income.states)
        c_pol = zeros(Float64, n_a, n_e, m_lc.J, T)
        a_pol = zeros(Float64, n_a, n_e, m_lc.J, T)
        dists = Vector{Array{Float64,3}}(undef, T + 1)
        dists[1] = copy(lc_ss.dist)

        n_beq_passes = (full_ss.rebatable_bequest && !haskey(input_paths, :transfer)) ? 4 : 1
        for pass in 1:n_beq_passes
            _lc_policies_at_date!(view(c_pol, :, :, :, T), view(a_pol, :, :, :, T),
                                  m_lc, rpath[T], lc_ss.r, wpath[T],
                                  taupath[T], penpath[T], trpath[T], lc_ss.c_policy)
            for t in (T - 1):-1:1
                _lc_policies_at_date!(view(c_pol, :, :, :, t), view(a_pol, :, :, :, t),
                                      m_lc, rpath[t], rpath[t + 1], wpath[t],
                                      taupath[t], penpath[t], trpath[t],
                                      view(c_pol, :, :, :, t + 1))
            end
            for t in 1:T
                dists[t + 1] = _lc_forward_dist(m_lc, dists[t], view(a_pol, :, :, :, t))
            end
            if pass < n_beq_passes
                for t in 1:T
                    beq_t = _lc_bequest(m_lc, dists[t], view(a_pol, :, :, :, t), rpath[t])
                    trpath[t] = 0.5 * trpath[t] + 0.5 * beq_t
                end
            end
        end

        A_path = Float64[_lc_aggregate_K(a_grid, dists[t + 1]) for t in 1:T]
        C_path = Float64[_lc_aggregate_X(view(c_pol, :, :, :, t), dists[t]) for t in 1:T]
        out = Dict{Symbol,Vector{Float64}}()
        for o in ir.outputs
            ase_idx = findfirst(p -> p.first === o, ir.aggregates)
            ase = ase_idx === nothing ? nothing : ir.aggregates[ase_idx].second
            if ase !== nothing && _symexpr_is_ident(ase, full_ss.st_name)
                out[o] = copy(A_path)
            elseif ase !== nothing && _symexpr_is_ident(ase, full_ss.c_sym)
                out[o] = copy(C_path)
            else
                vec_o = zeros(Float64, T)
                k_idx = findfirst(p -> p.first === o, full_ss.agg_kernels)
                k_agg = full_ss.agg_kernels[k_idx::Int].second
                vbuf = zeros(Float64, length(full_ss.vnames))
                regs_tr = Vector{Float64}(undef, max(1, full_ss.max_regs))
                e_vals = m_lc.income.states
                for t in 1:T
                    for inp in ir.inputs
                        vbuf[full_ss.vidx[inp]] = haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp]
                    end
                    acc = 0.0
                    for age_j in 1:m_lc.J
                        haskey(full_ss.vidx, :age) && (vbuf[full_ss.vidx[:age]] = Float64(age_j))
                        haskey(full_ss.vidx, :kappa_age) && (vbuf[full_ss.vidx[:kappa_age]] = m_lc.earnings[age_j])
                        is_ret = age_j >= m_lc.J_retire
                        haskey(full_ss.vidx, :retired) && (vbuf[full_ss.vidx[:retired]] = is_ret ? 1.0 : 0.0)
                        haskey(full_ss.vidx, :working) && (vbuf[full_ss.vidx[:working]] = is_ret ? 0.0 : 1.0)
                        for je in 1:n_e
                            full_ss.idx_e > 0 && (vbuf[full_ss.idx_e] = e_vals[je])
                            for ia in 1:n_a
                                wgt = dists[t][ia, je, age_j]
                                wgt == 0.0 && continue
                                vbuf[full_ss.idx_a] = a_pol[ia, je, age_j, t]
                                vbuf[full_ss.idx_c] = c_pol[ia, je, age_j, t]
                                acc += wgt * _eval_agent_tape(k_agg, vbuf, full_ss.θ, regs_tr)
                            end
                        end
                    end
                    vec_o[t] = acc
                end
                out[o] = vec_o
            end
        end
        return out
    end

    # General period-by-period path evaluation for generic non-EGM 2D / OLG / DCEGM AgentBlocks
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T) for o in ir.outputs)
    for t in 1:T
        inp_t = Dict{Symbol,Float64}(
            inp => (haskey(input_paths, inp) ? Float64(input_paths[inp][t]) : in_ss[inp])
            for inp in ir.inputs
        )
        if all(inp -> inp_t[inp] == in_ss[inp], ir.inputs)
            for o in ir.outputs
                out[o][t] = full_ss.outputs[o]
            end
        else
            ss_t = _agent_full_steady_state(b, inp_t, params)
            for o in ir.outputs
                out[o][t] = ss_t.outputs[o]
            end
        end
    end
    return out
end

function _agent_fire_jacobian(b::AgentBlock, T_horizon::Int;
                              inputs::Union{Nothing,AbstractDict}=nothing,
                              params::Union{Nothing,AbstractDict}=nothing,
                              ss=nothing,
                              eps::Real=1e-4)
    T_horizon > 0 || throw(ArgumentError("block_jacobian: T_horizon must be positive, got $T_horizon."))
    dx = Float64(eps)
    (isfinite(dx) && dx > 0.0) || throw(ArgumentError("block_jacobian: eps must be finite and positive, got $eps."))

    ir = b.ir
    param_dict = block_parameters(b)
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
    if ss !== nothing && any(inp -> !haskey(inp_dict, inp), ir.inputs)
        ss_in = _agent_extract_ss_inputs(ir, ss, nothing)
        for inp in ir.inputs
            if !haskey(inp_dict, inp) && haskey(ss_in, inp)
                inp_dict[inp] = ss_in[inp]
            end
        end
    end
    for inp in ir.inputs
        if !haskey(inp_dict, inp)
            throw(SpecificationError(
                "block_jacobian: missing steady-state input `:$inp` for block `:$(ir.name)`.";
                context="block_jacobian"))
        end
    end

    has_disc = any(s -> s.discrete, ir.states)
    n_cont = count(s -> !s.discrete, ir.states)
    if !has_disc && ir.clock === :discrete && ir.horizon === :infinite && n_cont in (1, 2)
        full_ss = _agent_full_steady_state(b, inp_dict, param_dict; ss_hint=ss)
        if full_ss.ip !== nothing && full_ss.std_aggs
            ha_ss = full_ss.ha_ss::HASteadyState{Float64}
            ip = full_ss.ip::IndividualProblem{Float64}
            grid = full_ss.grid::HAGrid{Float64}
            inc_eff = full_ss.inc_eff::IncomeProcess{Float64}
            if n_cont == 1 && full_ss.raw_proc isa AbstractEndogenousProcess
                raw_proc = full_ss.raw_proc::AbstractEndogenousProcess
                pairs = Tuple{Symbol,Symbol}[(o, i) for o in ir.outputs for i in ir.inputs]
                mats = Vector{Matrix{Float64}}(undef, length(pairs))
                _parallel_for(length(pairs); greedy=true) do idx
                    o, i = pairs[idx]
                    mats[idx] = _endo_markov_ssj_pair(ha_ss, ip, grid, inc_eff, raw_proc, i, o, T_horizon, dx)
                end
                return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(pairs[idx] => mats[idx] for idx in eachindex(pairs))
            end
            hb = HetBlock(ha_ss, ip, grid, inc_eff;
                          inputs=ir.inputs, outputs=ir.outputs, name=ir.name, dx=dx)
            J_raw = block_jacobian(hb, T_horizon)
            return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(k => Matrix{Float64}(M) for (k, M) in J_raw)
        end
    elseif !has_disc && ir.clock === :continuous && n_cont == 1
        full_ss = _agent_full_steady_state(b, inp_dict, param_dict; ss_hint=ss)
        if full_ss.ct_model !== nothing && full_ss.std_aggs
            ct_s = ss isa CTSteadyState{Float64} ? ss : full_ss.ct_ss::CTSteadyState{Float64}
            J_ct = _ct_fake_news_jacobian(
                full_ss.ct_model::CTAiyagari{Float64},
                ct_s,
                ir.inputs, ir.outputs, 0.25, T_horizon, dx)
            return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(k => Matrix{Float64}(M) for (k, M) in J_ct)
        end
    end

    full_ss_fb = _agent_full_steady_state(b, inp_dict, param_dict; ss_hint=ss)
    base_paths = Dict{Symbol,Vector{Float64}}(
        inp => fill(inp_dict[inp], T_horizon) for inp in ir.inputs
    )
    y0 = _agent_block_transition_from_ss(b, base_paths, inp_dict, param_dict, T_horizon, full_ss_fb)
    J_fb = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        (o, i) => zeros(Float64, T_horizon, T_horizon) for o in ir.outputs for i in ir.inputs
    )
    for inp in ir.inputs
        pvec = base_paths[inp]
        orig = inp_dict[inp]
        for s in 1:T_horizon
            pvec[s] = orig + dx
            ys = _agent_block_transition_from_ss(b, base_paths, inp_dict, param_dict, T_horizon, full_ss_fb)
            pvec[s] = orig
            for o in ir.outputs
                mat = J_fb[(o, inp)]
                y0_o = y0[o]
                ys_o = ys[o]
                @inbounds for t in 1:T_horizon
                    mat[t, s] = (ys_o[t] - y0_o[t]) / dx
                end
            end
        end
    end
    return J_fb
end

function block_jacobian(b::AgentBlock, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=1e-4)
    has_capability(b, HasMitSSJ) || has_capability(b, HasFakeNewsSSJ) || throw(SpecificationError(
        "block_jacobian: AgentBlock `:$(b.ir.name)` has discrete-choice kinks and does not support sequence-space linearization; use `transition` instead.";
        context="block_jacobian"))
    J = _agent_fire_jacobian(b, T_horizon; inputs=inputs, params=params, ss=ss, eps=eps)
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
# Fast-Path AbstractAgentBlock Adapters (Unified params, Full 6-Method Protocol)
# =============================================================================

"""
    DiscreteHAAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path discrete-time one-asset or two-asset heterogeneous household block
backed by EGM / nested-EGM, Young (2010) histogram iteration, and fake-news
sequence-space Jacobians, sharing unified parameter storage `params` and
optional pre-GE `information`.

# Fields
- `name::Symbol`: unique identifier of the agent block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:r`, `:w`, or `:r_a`, `:r_b`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:A`, `:B`, `:C`).
- `individual::IndividualProblem{T}`: household preference, budget, and labor-supply specification.
- `grid::HAGrid{T}`: one- or two-dimensional asset discretization grid.
- `income::IncomeProcess{T}`: discretized idiosyncratic productivity Markov process.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `model::Symbol`: model variant tag used by the heterogeneous-agent backend.
- `distribution::Symbol`: cross-sectional distribution representation (e.g., `:young` or `:winberry`).
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dx::T`: default finite-difference step size for Jacobian evaluation.

# See Also
[`AbstractAgentBlock`](@ref), [`@agent`](@ref), [`EGM`](@ref), [`TwoAssetEGM`](@ref), [`SSJ`](@ref)
"""
struct DiscreteHAAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    individual::IndividualProblem{T}
    grid::HAGrid{T}
    income::IncomeProcess{T}
    params::Dict{Symbol,T}
    model::Symbol
    distribution::Symbol
    information::I
    dx::T
end

block_name(b::DiscreteHAAgentBlock) = b.name
block_ports(b::DiscreteHAAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::DiscreteHAAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::DiscreteHAAgentBlock) = b.information
block_information(b::DiscreteHAAgentBlock, ::AbstractDict) = b.information
function block_capabilities(b::DiscreteHAAgentBlock)
    caps = AbstractBlockCapability[HasFakeNewsSSJ(), HasMitSSJ(), HasMITTransition(), HasGlobalVFI()]
    if b.grid.n_dims == 1
        push!(caps, HasReiter())
        b.distribution === :winberry && push!(caps, HasWinberry())
    end
    return _append_info_caps(Tuple(caps), b.information)
end

function _discrete_ha_pe(b::DiscreteHAAgentBlock{T}, inputs::AbstractDict;
                         hh_solver::Symbol=:egm) where {T<:AbstractFloat}
    prices = Dict{Symbol,T}(Symbol(k) => T(v) for (k, v) in inputs)
    haskey(prices, :w) || (prices[:w] = one(T))
    haskey(prices, :r) || (prices[:r] = get(prices, :r_a, T(0.01)))
    if b.grid.n_dims == 2
        haskey(prices, :r_a) || (prices[:r_a] = prices[:r])
        haskey(prices, :r_b) || (prices[:r_b] = prices[:r] - T(0.01))
        c_pol, b_pol, a_pol, _, V, conv = _two_asset_hh_solve(
            b.individual, b.grid, b.income, prices;
            hh_solver=hh_solver, max_iter=300, tol=T(1e-7), howard_steps=10,
            return_conv=true)
        Lam = _build_transition_matrix(b_pol, a_pol, b.grid, b.income)
        D, _ = _stationary_dist_young(Lam; max_iter=10_000, tol=T(1e-11))
        n_b, n_a, n_e = length(b.grid.grids[1]), length(b.grid.grids[2]), length(b.income.states)
        D_r = reshape(copy(D), n_b, n_a, n_e)
        policies = Dict{Symbol,Array{T}}(:consumption => c_pol, :liquid_savings => b_pol, :illiquid_savings => a_pol)
        aggs = Dict{Symbol,T}(
            o => dot(_ssj_outcome_vector_two_asset(o, c_pol, b_pol, a_pol), D)
            for o in b.outputs
        )
        ss = HASteadyState{T}(policies, D_r, V, prices, aggs, b.grid, b.income, conv, 0, zero(T), zero(T))
        return aggs, ss
    else
        c_pol, a_pol, conv = _egm_solve(b.individual, b.grid, b.income, prices;
                                        max_iter=1000, tol=T(1e-10))
        Lam = _build_transition_matrix(a_pol, b.grid, b.income)
        D, _ = _stationary_dist_young(Lam; max_iter=10_000, tol=T(1e-12))
        n_a, n_e = length(b.grid.grids[1]), length(b.income.states)
        D_r = reshape(copy(D), n_a, n_e)
        n_pol = b.individual.labor !== nothing ? labor_policy(b.individual, b.grid, b.income, prices, c_pol) : nothing
        policies = Dict{Symbol,Array{T}}(:consumption => c_pol, :savings => a_pol)
        n_pol === nothing || (policies[:labor] = n_pol)
        aggs = Dict{Symbol,T}(
            o => dot(_ssj_outcome_vector(o, c_pol, a_pol, n_pol, b.income), D)
            for o in b.outputs
        )
        V = _policy_value_fn(c_pol, a_pol, b.individual, b.grid, b.income)
        ss = HASteadyState{T}(policies, D_r, V, prices, aggs, b.grid, b.income, conv, 0, zero(T), zero(T))
        return aggs, ss
    end
end

function block_steady_state(b::DiscreteHAAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    aggs, _ = _discrete_ha_pe(b, inputs)
    return Dict{Symbol,Float64}(o => Float64(aggs[o]) for o in b.outputs)
end

function block_transition(b::DiscreteHAAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    ha_ss = if ss isa HASteadyState{T}
        ss
    else
        in_ss = Dict{Symbol,T}(
            inp => (ss isa AbstractDict && haskey(ss, inp) ? T(ss[inp]) : T(input_paths[inp][end]))
            for inp in b.inputs
        )
        _, s = _discrete_ha_pe(b, in_ss)
        s
    end
    hb = HetBlock(ha_ss, b.individual, b.grid, b.income;
                  inputs=b.inputs, outputs=b.outputs, name=b.name, dx=b.dx)
    ipaths = Dict{Symbol,Vector{T}}(inp => T.(input_paths[inp]) for inp in b.inputs)
    raw = _block_evaluate(hb, ipaths, T_horizon)
    return Dict{Symbol,Vector{Float64}}(o => Float64.(raw[o]) for o in b.outputs)
end

function block_jacobian(b::DiscreteHAAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    ha_ss = if ss isa HASteadyState{T}
        ss
    else
        in_ss = Dict{Symbol,T}()
        if inputs !== nothing
            for inp in b.inputs
                haskey(inputs, inp) && (in_ss[inp] = T(inputs[inp]))
            end
        end
        _, s = _discrete_ha_pe(b, in_ss)
        s
    end
    hb = HetBlock(ha_ss, b.individual, b.grid, b.income;
                  inputs=b.inputs, outputs=b.outputs, name=b.name, dx=T(eps))
    J_raw = block_jacobian(hb, T_horizon)
    out = Dict{Tuple{Symbol,Symbol},Matrix{Float64}}()
    for (k, M) in J_raw
        Mf = Matrix{Float64}(M)
        out[k] = b.information isa FullInformation ? Mf : Matrix{Float64}(apply_information(Mf, b.information))
    end
    return out
end

"""
    ContinuousTimeAgentBlock{T<:AbstractFloat, M, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path continuous-time HJB-KFE heterogeneous household block wrapping a
one-asset (`CTAiyagari`) or two-asset (`CTTwoAsset`) continuous-time model.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:r`, `:w`, or `:r_a`, `:r_b`, `:tau`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:K`, `:B`, `:C`).
- `model::M`: underlying continuous-time HJB-KFE model (`CTAiyagari{T}` or `CTTwoAsset{T}`).
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dt::T`: transition time-step size used for continuous-time MIT transitions.
- `dx::T`: default finite-difference step size for [`block_jacobian`](@ref).

# See Also
[`AbstractAgentBlock`](@ref), [`UpwindHJB`](@ref), [`PoissonJump`](@ref), [`@agent`](@ref)
"""
struct ContinuousTimeAgentBlock{T<:AbstractFloat, M, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    model::M
    params::Dict{Symbol,T}
    information::I
    dt::T
    dx::T
end

block_name(b::ContinuousTimeAgentBlock) = b.name
block_ports(b::ContinuousTimeAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::ContinuousTimeAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::ContinuousTimeAgentBlock) = b.information
block_information(b::ContinuousTimeAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::ContinuousTimeAgentBlock) =
    _append_info_caps((HasMITTransition(), HasMitSSJ()), b.information)

function block_steady_state(b::ContinuousTimeAgentBlock{T,CTAiyagari{T}},
                            inputs::AbstractDict, params::AbstractDict) where {T<:AbstractFloat}
    m = b.model
    r = T(get(inputs, :r, T(0.03)))
    w = T(get(inputs, :w, one(T)))
    v, c, s, A, a, _ = ct_hjb(m, r, w)
    w_a = _ct_grid_weights(a)
    g = ct_kfe(A, m.I, w_a)
    n_y = size(g, 2)
    K_val = Float64(sum(a[i] * g[i, j] * w_a[i] for j in 1:n_y, i in 1:m.I))
    C_val = Float64(sum(c[i, j] * g[i, j] * w_a[i] for j in 1:n_y, i in 1:m.I))
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        out[o] = o in (:C, :c, :consumption) ? C_val : K_val
    end
    return out
end

function block_steady_state(b::ContinuousTimeAgentBlock{T,CTTwoAsset{T}},
                            inputs::AbstractDict, params::AbstractDict) where {T<:AbstractFloat}
    m = b.model
    r_a = max(T(get(inputs, :r_a, get(inputs, :r, m.r_a))), T(1e-5))
    r_b = min(T(get(inputs, :r_b, m.r_b)), r_a - T(1e-5))
    w = T(get(inputs, :w, m.w))
    tau = T(get(inputs, :tau, m.tau))
    m_loc = CTTwoAsset{T}(
        m.sigma, m.rho, r_a, r_b, m.chi, w, m.income,
        m.b_max, m.a_max, m.Ib, m.Ia, m.cost, m.chi0, m.chi1, m.chi2,
        m.a_kink, m.dmax, m.a_power, m.b_power, tau, m.alpha, m.delta, m.Z, m.B_supply)
    sol = ct_two_asset_solve(m_loc; tol=T(1e-6), max_iter=200, check_stationarity=false)
    C_val = Float64(_ct2_aggregate_C(sol))
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        if o in (:B, :liquid, :liquid_savings)
            out[o] = Float64(sol.B)
        elseif o in (:C, :c, :consumption)
            out[o] = C_val
        else
            out[o] = Float64(sol.A)
        end
    end
    return out
end

function block_transition(b::ContinuousTimeAgentBlock{T,CTTwoAsset{T}},
                          input_paths::AbstractDict, ss, params::AbstractDict,
                          T_horizon::Int) where {T<:AbstractFloat}
    m = b.model
    ra0 = ss isa AbstractDict && haskey(ss, :r_a) ? T(ss[:r_a]) :
          (ss isa CTTwoAssetGE ? T(ss.r_a) : (haskey(input_paths, :r_a) ? T(input_paths[:r_a][end]) : m.r_a))
    rb0 = ss isa AbstractDict && haskey(ss, :r_b) ? T(ss[:r_b]) :
          (ss isa CTTwoAssetGE ? T(ss.r_b) : (haskey(input_paths, :r_b) ? T(input_paths[:r_b][end]) : m.r_b))
    w0 = ss isa AbstractDict && haskey(ss, :w) ? T(ss[:w]) :
         (ss isa CTTwoAssetGE ? T(ss.w) : (haskey(input_paths, :w) ? T(input_paths[:w][end]) : m.w))
    tau0 = ss isa AbstractDict && haskey(ss, :tau) ? T(ss[:tau]) :
           (ss isa CTTwoAssetGE ? T(ss.tau) : (haskey(input_paths, :tau) ? T(input_paths[:tau][end]) : m.tau))
    ra_s = max(ra0, T(1e-5))
    rb_s = min(rb0, ra_s - T(1e-5))
    m_ss = _ct2_reprice(m, ra_s, rb_s, w0, tau0)
    sol_ss = ss isa CTTwoAssetGE{T} ? ss.solution :
             (ss isa CTTwoAssetSolution{T} ? ss :
              ct_two_asset_solve(m_ss; tol=T(1e-7), max_iter=200, check_stationarity=false))
    ra_p = haskey(input_paths, :r_a) ? T.(input_paths[:r_a]) : fill(ra_s, T_horizon)
    rb_p = haskey(input_paths, :r_b) ? T.(input_paths[:r_b]) : fill(rb_s, T_horizon)
    w_p = haskey(input_paths, :w) ? T.(input_paths[:w]) : fill(w0, T_horizon)
    tau_p = haskey(input_paths, :tau) ? T.(input_paths[:tau]) : fill(tau0, T_horizon)
    Bout, Aout, Cout, _, _ = _ct2_pe_path(m_ss, sol_ss, ra_p, rb_p, w_p, tau_p; dt=b.dt)
    out = Dict{Symbol,Vector{Float64}}()
    for o in b.outputs
        if o in (:B, :liquid, :liquid_savings)
            out[o] = Float64.(Bout)
        elseif o in (:C, :c, :consumption)
            out[o] = Float64.(Cout)
        else
            out[o] = Float64.(Aout)
        end
    end
    return out
end

function block_transition(b::ContinuousTimeAgentBlock{T,CTAiyagari{T}},
                          input_paths::AbstractDict, ss, params::AbstractDict,
                          T_horizon::Int) where {T<:AbstractFloat}
    m = b.model
    r0 = ss isa AbstractDict && haskey(ss, :r) ? T(ss[:r]) : T(input_paths[:r][end])
    w0 = ss isa AbstractDict && haskey(ss, :w) ? T(ss[:w]) : T(input_paths[:w][end])
    v, c, s, A, a, conv = ct_hjb(m, r0, w0)
    w_a = _ct_grid_weights(a)
    g = ct_kfe(A, m.I, w_a)
    n_y = size(g, 2)
    K_ss = T(sum(a[i] * g[i, j] * w_a[i] for j in 1:n_y, i in 1:m.I))
    L_ss = T(sum(m.income.z[j] * sum(g[i, j] * w_a[i] for i in 1:m.I) for j in 1:n_y))
    ct_ss = CTSteadyState{T}(r0, w0, K_ss, L_ss, a, g, v, c, s, A, conv)
    ipaths = Dict{Symbol,Vector{T}}(
        :r => haskey(input_paths, :r) ? T.(input_paths[:r]) : fill(r0, T_horizon),
        :w => haskey(input_paths, :w) ? T.(input_paths[:w]) : fill(w0, T_horizon),
    )
    raw = _ct_block_eval(m, ct_ss, b.outputs, b.dt, ipaths, T_horizon)
    return Dict{Symbol,Vector{Float64}}(o => Float64.(raw[o]) for o in b.outputs)
end

function block_jacobian(b::ContinuousTimeAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    b.information isa FullInformation && return J
    return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        k => Matrix{Float64}(apply_information(M, b.information)) for (k, M) in J
    )
end

"""
    LifeCycleAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path finite-age overlapping-generations household block wrapping
`LifeCycleOLG{T}` with backward-induction life-cycle policies and age-cohort
distributions.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:r`, `:w`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:K`, `:C`).
- `model::LifeCycleOLG{T}`: underlying finite-horizon life-cycle OLG model specification.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dx::T`: default finite-difference step size for [`block_jacobian`](@ref).

# See Also
[`AbstractAgentBlock`](@ref), [`LifeCycleEGM`](@ref), [`@agent`](@ref)
"""
struct LifeCycleAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    model::LifeCycleOLG{T}
    params::Dict{Symbol,T}
    information::I
    dx::T
end

block_name(b::LifeCycleAgentBlock) = b.name
block_ports(b::LifeCycleAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::LifeCycleAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::LifeCycleAgentBlock) = b.information
block_information(b::LifeCycleAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::LifeCycleAgentBlock) =
    _append_info_caps((HasMITTransition(), HasMitSSJ()), b.information)

function block_steady_state(b::LifeCycleAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    m = b.model
    r = T(get(inputs, :r, T(0.03)))
    w = T(get(inputs, :w, one(T)))
    cohort = _lc_cohort_mass(m)
    L_agg = _lc_labor(m, cohort)
    tau, pen = _lc_ss_budget(m, w, L_agg, cohort)
    c_pol, a_pol = lifecycle_policies(m, r, w; tau=tau, pension=pen, transfer=zero(T))
    dist = lifecycle_distribution(m, a_pol)
    if !m.annuities
        transfer = zero(T)
        for _ in 1:50
            beq = _lc_bequest(m, dist, a_pol, r)
            abs(beq - transfer) < T(1e-10) && (transfer = beq; break)
            transfer = T(0.5) * transfer + T(0.5) * beq
            c_pol, a_pol = lifecycle_policies(m, r, w; tau=tau, pension=pen, transfer=transfer)
            dist = lifecycle_distribution(m, a_pol)
        end
    end
    K_val = Float64(_lc_aggregate_K(m.grid.grids[1], dist))
    C_val = Float64(_lc_aggregate_X(c_pol, dist))
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        out[o] = o in (:C, :c, :consumption) ? C_val : K_val
    end
    return out
end

function block_transition(b::LifeCycleAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    m = b.model
    r0 = ss isa AbstractDict && haskey(ss, :r) ? T(ss[:r]) : T(input_paths[:r][end])
    w0 = ss isa AbstractDict && haskey(ss, :w) ? T(ss[:w]) : T(input_paths[:w][end])
    cohort = _lc_cohort_mass(m)
    L_agg = _lc_labor(m, cohort)
    tau, pen = _lc_ss_budget(m, w0, L_agg, cohort)
    transfer = zero(T)
    c_pol, a_pol = lifecycle_policies(m, r0, w0; tau=tau, pension=pen, transfer=transfer)
    dist = lifecycle_distribution(m, a_pol)
    if !m.annuities
        for _ in 1:50
            beq = _lc_bequest(m, dist, a_pol, r0)
            abs(beq - transfer) < T(1e-10) && (transfer = beq; break)
            transfer = T(0.5) * transfer + T(0.5) * beq
            c_pol, a_pol = lifecycle_policies(m, r0, w0; tau=tau, pension=pen, transfer=transfer)
            dist = lifecycle_distribution(m, a_pol)
        end
    end
    a_grid = m.grid.grids[1]
    n_a, n_e = length(a_grid), length(m.income.states)
    rpath = haskey(input_paths, :r) ? T.(input_paths[:r]) : fill(r0, T_horizon)
    wpath = haskey(input_paths, :w) ? T.(input_paths[:w]) : fill(w0, T_horizon)
    penpath = m.replacement > zero(T) ?
              T[_lc_ss_budget(m, wpath[t], L_agg, cohort)[2] for t in 1:T_horizon] :
              fill(pen, T_horizon)
    trpath = fill(transfer, T_horizon)
    cp_t = zeros(T, n_a, n_e, m.J, T_horizon)
    ap_t = zeros(T, n_a, n_e, m.J, T_horizon)
    dists = Vector{Array{T,3}}(undef, T_horizon + 1)
    dists[1] = copy(dist)
    n_passes = m.annuities ? 1 : 4
    for pass in 1:n_passes
        _lc_policies_at_date!(view(cp_t, :, :, :, T_horizon), view(ap_t, :, :, :, T_horizon),
                              m, rpath[T_horizon], r0, wpath[T_horizon], tau, penpath[T_horizon], trpath[T_horizon], c_pol)
        for t in (T_horizon - 1):-1:1
            _lc_policies_at_date!(view(cp_t, :, :, :, t), view(ap_t, :, :, :, t),
                                  m, rpath[t], rpath[t + 1], wpath[t], tau, penpath[t], trpath[t],
                                  view(cp_t, :, :, :, t + 1))
        end
        for t in 1:T_horizon
            dists[t + 1] = _lc_forward_dist(m, dists[t], view(ap_t, :, :, :, t))
        end
        if pass < n_passes
            for t in 1:T_horizon
                trpath[t] = T(0.5) * trpath[t] + T(0.5) * _lc_bequest(m, dists[t], view(ap_t, :, :, :, t), rpath[t])
            end
        end
    end
    A_vec = Float64[_lc_aggregate_K(a_grid, dists[t + 1]) for t in 1:T_horizon]
    C_vec = Float64[_lc_aggregate_X(view(cp_t, :, :, :, t), dists[t]) for t in 1:T_horizon]
    return Dict{Symbol,Vector{Float64}}(
        o => (o in (:C, :c, :consumption) ? copy(C_vec) : copy(A_vec)) for o in b.outputs
    )
end

function block_jacobian(b::LifeCycleAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    b.information isa FullInformation && return J
    return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        k => Matrix{Float64}(apply_information(M, b.information)) for (k, M) in J
    )
end

"""
    DCEGMAgentBlock{T<:AbstractFloat, P<:DCEGMProblem{T}, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path discrete-continuous choice block wrapping `DCEGMProblem`. Advertises
strictly `(HasMITTransition(),)` so `solve(econ, SSJ())` errors loudly on
discrete-choice kinks while `steady_state` and `transition` work seamlessly.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:r`, `:w`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:A`, `:C`).
- `problem::P`: underlying `DCEGMProblem{T}` specification of discrete options, preferences, and constraints.
- `firm::DCEGMFirm{T}`: companion firm pricing block used to close partial/general equilibrium prices.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) attached to the block.

# See Also
[`AbstractAgentBlock`](@ref), [`DCEGM`](@ref), [`HasMITTransition`](@ref)
"""
struct DCEGMAgentBlock{T<:AbstractFloat, P<:DCEGMProblem{T}, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    problem::P
    firm::DCEGMFirm{T}
    params::Dict{Symbol,T}
    information::I
end

block_name(b::DCEGMAgentBlock) = b.name
block_ports(b::DCEGMAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::DCEGMAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::DCEGMAgentBlock) = b.information
block_information(b::DCEGMAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::DCEGMAgentBlock) = _append_info_caps((HasMITTransition(),), b.information)

function block_steady_state(b::DCEGMAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    r = T(get(inputs, :r, b.problem.R - one(T)))
    w = T(get(inputs, :w, one(T)))
    work_opt = :work in b.problem.options ? :work : b.problem.options[end]
    prob_rw = _dcegm_source_problem(b.problem, one(T) + r, w;
                                    reprice_wage=true, work_option=work_opt)
    if b.information isa Shannon && !(prob_rw.information isa Shannon)
        prob_rw = _dcegm_with_R(prob_rw, prob_rw.R, prob_rw.income; information=b.information)
    end
    sol = dcegm_solve(prob_rw)
    dist = dcegm_simulate(sol; start_option=work_opt)
    A_val = Float64(dist.aggregates[:A])
    C_val = Float64(get(dist.aggregates, :C, A_val))
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        out[o] = o in (:C, :c, :consumption) ? C_val : A_val
    end
    return out
end

function block_transition(b::DCEGMAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T_horizon) for o in b.outputs)
    for t in 1:T_horizon
        inp_t = Dict{Symbol,Float64}(
            inp => Float64(input_paths[inp][t]) for inp in b.inputs if haskey(input_paths, inp)
        )
        res_t = block_steady_state(b, inp_t, params)
        for o in b.outputs
            out[o][t] = res_t[o]
        end
    end
    return out
end

function block_jacobian(b::DCEGMAgentBlock, T_horizon::Int; kwargs...)
    throw(SpecificationError(
        "block_jacobian: DCEGM block `:$(b.name)` has discrete-choice kinks and does not support sequence-space linearization (MIT-only); use `transition(econ, shock_path)`.";
        context="block_jacobian"))
end

"""
    LumpyFirmAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path heterogeneous-plant lumpy-investment block wrapping `FirmSystem{T}`
(Khan & Thomas 2008), composing cleanly in standalone and mixed-agent
(`Household + Firm + Bank`) [`Economy`](@ref) DAGs.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:w`, `:Z`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:K`, `:N`, `:Y`, `:I`, `:C`).
- `firm::FirmSystem{T}`: underlying heterogeneous-plant lumpy-investment specification.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dx::T`: default finite-difference step size for [`block_jacobian`](@ref).

# See Also
[`AbstractAgentBlock`](@ref), [`HowardVFI`](@ref), [`UniformProcess`](@ref), [`IntermediaryAgentBlock`](@ref)
"""
struct LumpyFirmAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    firm::FirmSystem{T}
    params::Dict{Symbol,T}
    information::I
    dx::T
end

block_name(b::LumpyFirmAgentBlock) = b.name
block_ports(b::LumpyFirmAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::LumpyFirmAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::LumpyFirmAgentBlock) = b.information
block_information(b::LumpyFirmAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::LumpyFirmAgentBlock) =
    _append_info_caps((HasMITTransition(), HasMitSSJ(), HasGlobalVFI()), b.information)

function _lumpy_firm_pe(b::LumpyFirmAgentBlock{T}, inputs::AbstractDict) where {T<:AbstractFloat}
    fs = b.firm
    w = T(get(inputs, :w, _kt_frictionless_wage(fs)))
    z = T(get(inputs, :Z, fs.Z))
    pol = _kt_plant_vfi(fs, w, z; p=one(T), max_iter=200, tol=T(1e-6), howard_steps=10)
    Lam = _kt_transition(fs, pol.k_star, pol.k_constrained, pol.adj_prob)
    mu, _ = _kt_stationary(Lam)
    agg = _kt_aggregates(fs, mu, pol, w, z)
    return pol, mu, agg
end

function block_steady_state(b::LumpyFirmAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    _, _, agg = _lumpy_firm_pe(b, inputs)
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        if o in (:K, :K_f, :K_firm, :capital)
            out[o] = Float64(agg.K)
        elseif o in (:N, :L, :L_f, :L_firm, :labor)
            out[o] = Float64(agg.N)
        elseif o in (:Y, :Y_f, :output)
            out[o] = Float64(agg.Y)
        elseif o in (:I, :I_f, :investment)
            out[o] = Float64(agg.I)
        elseif o in (:C, :C_f)
            out[o] = Float64(agg.C)
        else
            out[o] = Float64(agg.Y)
        end
    end
    return out
end

function block_transition(b::LumpyFirmAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    fs = b.firm
    w_ss = ss isa AbstractDict && haskey(ss, :w) ? T(ss[:w]) :
           (haskey(input_paths, :w) ? T(input_paths[:w][end]) : _kt_frictionless_wage(fs))
    z_ss = ss isa AbstractDict && haskey(ss, :Z) ? T(ss[:Z]) :
           (haskey(input_paths, :Z) ? T(input_paths[:Z][end]) : fs.Z)
    pol_ss, mu_ss, _ = _lumpy_firm_pe(b, Dict(:w => w_ss, :Z => z_ss))

    w_path = haskey(input_paths, :w) ? T.(input_paths[:w]) : fill(w_ss, T_horizon)
    z_path = haskey(input_paths, :Z) ? T.(input_paths[:Z]) : fill(z_ss, T_horizon)

    V_next = copy(pol_ss.value)
    pols = Vector{NamedTuple}(undef, T_horizon)
    for t in T_horizon:-1:1
        pol = _kt_plant_vfi(fs, w_path[t], z_path[t]; p=one(T), max_iter=1,
                            tol=T(1e-6), howard_steps=0, init_value=V_next)
        pols[t] = pol
        V_next = pol.value
    end

    mu = copy(mu_ss)
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T_horizon) for o in b.outputs)
    for t in 1:T_horizon
        agg = _kt_aggregates(fs, mu, pols[t], w_path[t], z_path[t])
        for o in b.outputs
            if o in (:K, :K_f, :K_firm, :capital)
                out[o][t] = Float64(agg.K)
            elseif o in (:N, :L, :L_f, :L_firm, :labor)
                out[o][t] = Float64(agg.N)
            elseif o in (:Y, :Y_f, :output)
                out[o][t] = Float64(agg.Y)
            elseif o in (:I, :I_f, :investment)
                out[o][t] = Float64(agg.I)
            elseif o in (:C, :C_f)
                out[o][t] = Float64(agg.C)
            else
                out[o][t] = Float64(agg.Y)
            end
        end
        if t < T_horizon
            Lam = _kt_transition(fs, pols[t].k_star, pols[t].k_constrained, pols[t].adj_prob)
            mu = Lam * mu
        end
    end
    return out
end

function block_jacobian(b::LumpyFirmAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    b.information isa FullInformation && return J
    return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        k => Matrix{Float64}(apply_information(M, b.information)) for (k, M) in J
    )
end

"""
    IntermediaryAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock

Fast-path heterogeneous financial intermediary block wrapping
`IntermediarySystem{T}` (Jamilov & Monacelli 2026 Bewley Banks), composing
cleanly in standalone and mixed-agent (`Household + Firm + Bank`)
[`Economy`](@ref) DAGs.

# Fields
- `name::Symbol`: unique identifier of the block within an [`Economy`](@ref).
- `inputs::Vector{Symbol}`: aggregate input port symbols (e.g., `:R` or `:r`, `:rk`).
- `outputs::Vector{Symbol}`: aggregate output port symbols (e.g., `:L`, `:N`, `:B`, `:Y`).
- `system::IntermediarySystem{T}`: underlying heterogeneous financial intermediary specification.
- `params::Dict{Symbol,T}`: unified block parameter values.
- `information::I`: [`AbstractInformationStructure`](@ref) applied to block Jacobians before general-equilibrium closure.
- `dx::T`: default finite-difference step size for [`block_jacobian`](@ref).

# See Also
[`AbstractAgentBlock`](@ref), [`LumpyFirmAgentBlock`](@ref), [`DiscreteHAAgentBlock`](@ref)
"""
struct IntermediaryAgentBlock{T<:AbstractFloat, I<:AbstractInformationStructure} <: AbstractAgentBlock
    name::Symbol
    inputs::Vector{Symbol}
    outputs::Vector{Symbol}
    system::IntermediarySystem{T}
    params::Dict{Symbol,T}
    information::I
    dx::T
end

block_name(b::IntermediaryAgentBlock) = b.name
block_ports(b::IntermediaryAgentBlock) = (inputs=b.inputs, outputs=b.outputs)
block_parameters(b::IntermediaryAgentBlock) = Dict{Symbol,Float64}(k => Float64(v) for (k, v) in b.params)
block_information(b::IntermediaryAgentBlock) = b.information
block_information(b::IntermediaryAgentBlock, ::AbstractDict) = b.information
block_capabilities(b::IntermediaryAgentBlock) =
    _append_info_caps((HasMITTransition(), HasMitSSJ(), HasGlobalVFI()), b.information)

function _intermediary_block_pe(b::IntermediaryAgentBlock{T}, inputs::AbstractDict) where {T<:AbstractFloat}
    sys = b.system
    R = T(get(inputs, :R, haskey(inputs, :r) ? one(T) + T(inputs[:r]) : sys.R))
    rk = T(get(inputs, :rk, sys.rk))
    pe = intermediary_pe(sys; R=R, rk=rk, max_iter=160, tol=T(1e-5), howard_steps=8)
    Lam = _intermediary_transition(pe.l_policy, sys, R, rk)
    dvec, _ = _stationary_dist_young(Lam)
    d = _reshape_dist(dvec, length(sys.grid.grids[1]), length(sys.xi.states))
    aggs = _agg_from_policy(pe.l_policy, sys.grid.grids[1], d, sys.Z, sys.alpha)
    return pe, d, aggs
end

function block_steady_state(b::IntermediaryAgentBlock{T}, inputs::AbstractDict,
                            params::AbstractDict) where {T<:AbstractFloat}
    _, _, aggs = _intermediary_block_pe(b, inputs)
    out = Dict{Symbol,Float64}()
    for o in b.outputs
        if o in (:L, :L_bank, :lending, :credit)
            out[o] = Float64(aggs[:L])
        elseif o in (:N, :N_bank, :net_worth)
            out[o] = Float64(aggs[:N])
        elseif o in (:B, :B_bank, :deposits)
            out[o] = Float64(aggs[:B])
        elseif o in (:Y, :Y_bank)
            out[o] = Float64(aggs[:Y])
        else
            out[o] = Float64(get(aggs, o, aggs[:L]))
        end
    end
    return out
end

function block_transition(b::IntermediaryAgentBlock{T}, input_paths::AbstractDict, ss,
                          params::AbstractDict, T_horizon::Int) where {T<:AbstractFloat}
    sys = b.system
    R_ss = ss isa AbstractDict && haskey(ss, :R) ? T(ss[:R]) :
           (ss isa AbstractDict && haskey(ss, :r) ? one(T) + T(ss[:r]) : sys.R)
    rk_ss = ss isa AbstractDict && haskey(ss, :rk) ? T(ss[:rk]) : sys.rk
    pe_ss, d_ss, _ = _intermediary_block_pe(b, Dict(:R => R_ss, :rk => rk_ss))

    R_path = haskey(input_paths, :R) ? T.(input_paths[:R]) :
             (haskey(input_paths, :r) ? one(T) .+ T.(input_paths[:r]) : fill(R_ss, T_horizon))
    rk_path = haskey(input_paths, :rk) ? T.(input_paths[:rk]) : fill(rk_ss, T_horizon)

    V_next = copy(pe_ss.V)
    l_store = Vector{Matrix{T}}(undef, T_horizon)
    for t in T_horizon:-1:1
        pe_t = intermediary_pe(sys; R=R_path[t], rk=rk_path[t], max_iter=1,
                               tol=T(1e-5), howard_steps=0, init_value=V_next)
        l_store[t] = pe_t.l_policy
        V_next = pe_t.V
    end

    d = copy(d_ss)
    out = Dict{Symbol,Vector{Float64}}(o => zeros(Float64, T_horizon) for o in b.outputs)
    for t in 1:T_horizon
        aggs = _agg_from_policy(l_store[t], sys.grid.grids[1], d, sys.Z, sys.alpha)
        for o in b.outputs
            if o in (:L, :L_bank, :lending, :credit)
                out[o][t] = Float64(aggs[:L])
            elseif o in (:N, :N_bank, :net_worth)
                out[o][t] = Float64(aggs[:N])
            elseif o in (:B, :B_bank, :deposits)
                out[o][t] = Float64(aggs[:B])
            elseif o in (:Y, :Y_bank)
                out[o][t] = Float64(aggs[:Y])
            else
                out[o][t] = Float64(get(aggs, o, aggs[:L]))
            end
        end
        if t < T_horizon
            Lam = _intermediary_transition(l_store[t], sys, R_path[t], rk_path[t])
            dvec = _forward_iterate(Lam, vec(d))
            d = _reshape_dist(dvec, size(d, 1), size(d, 2))
        end
    end
    return out
end

function block_jacobian(b::IntermediaryAgentBlock{T}, T_horizon::Int;
                        inputs::Union{Nothing,AbstractDict}=nothing,
                        params::Union{Nothing,AbstractDict}=nothing,
                        ss=nothing,
                        eps::Real=b.dx) where {T<:AbstractFloat}
    J = invoke(block_jacobian, Tuple{AbstractBlock,Int}, b, T_horizon;
               inputs=inputs, params=params, ss=ss, eps=eps)
    b.information isa FullInformation && return J
    return Dict{Tuple{Symbol,Symbol},Matrix{Float64}}(
        k => Matrix{Float64}(apply_information(M, b.information)) for (k, M) in J
    )
end
