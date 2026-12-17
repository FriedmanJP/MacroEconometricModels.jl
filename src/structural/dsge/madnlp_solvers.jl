# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Built-in GPL-3.0-compatible interior-point constrained DSGE solvers via
# MadNLPCore / MadCore (0.12+, MIT) + SuiteSparse UMFPACK (GPL-2.0+) + NLPModels (MPL-2.0).
#
# Replaces Ipopt (EPL-2.0) / MUMPS_seq (CeCILL-C) as the default large-scale
# constrained NLP backend (issues #930, #944). Formulates constrained steady state and
# perfect foresight directly as sparse `NLPModels.AbstractNLPModel` instances
# with exact ForwardDiff Jacobians and block-pentadiagonal Lagrangian Hessians,
# eliminating JuMP operator construction and C-callback trampoline overhead.

# =============================================================================
# Steady-State NLPModel
# =============================================================================

struct _DSGESSNLPModel{FObj, FCons} <: NLPModels.AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64, Vector{Float64}}
    counters::NLPModels.Counters
    obj_fn::FObj
    con_fns::FCons
    n::Int
    m::Int
end

function _build_ss_vec_objective(spec::_CompiledSpec)
    n = spec.n_endog
    n_ε = spec.n_exog
    function ss_obj(y::AbstractVector{S}) where {S<:Real}
        ε_z = zeros(S, n_ε)
        F = Vector{S}(undef, n)
        try
            _eval_spec_residuals!(F, spec, y, y, y, ε_z)
        catch e
            (e isa DomainError || e isa InexactError) && return S(NaN)
            rethrow(e)
        end
        total = zero(S)
        @inbounds for i in 1:n
            r = F[i]
            total += r * r
        end
        return total
    end
    return ss_obj
end

function _build_ss_vec_nlcon(cfn, n_ε::Int, θ)
    function ss_con(y::AbstractVector{S}) where {S<:Real}
        ε_z = zeros(S, n_ε)
        try
            return cfn(y, y, y, ε_z, θ)
        catch e
            (e isa DomainError || e isa InexactError) && return S(NaN)
            rethrow(e)
        end
    end
    return ss_con
end

function _DSGESSNLPModel(spec::_CompiledSpec, constraints::Vector, x0::Vector{Float64},
                         lvar::Vector{Float64}, uvar::Vector{Float64})
    n = spec.n_endog
    n_ε = spec.n_exog
    θ = spec.param_values
    obj_fn = _build_ss_vec_objective(spec)
    con_fns = Function[_build_ss_vec_nlcon(c.fn, n_ε, θ)
                       for c in constraints if c isa NonlinearConstraint]
    m = length(con_fns)
    lcon = fill(-Inf, m)
    ucon = zeros(Float64, m)
    nnzj = m * n
    nnzh = (n * (n + 1)) ÷ 2
    meta = NLPModels.NLPModelMeta(
        n;
        x0=x0,
        lvar=lvar,
        uvar=uvar,
        ncon=m,
        lcon=lcon,
        ucon=ucon,
        y0=zeros(Float64, m),
        nnzj=nnzj,
        nnzh=nnzh,
        minimize=true,
    )
    return _DSGESSNLPModel(meta, NLPModels.Counters(), obj_fn, con_fns, n, m)
end

function NLPModels.obj(nlp::_DSGESSNLPModel, x::AbstractVector)
    return Float64(nlp.obj_fn(x))
end

function NLPModels.grad!(nlp::_DSGESSNLPModel, x::AbstractVector, g::AbstractVector)
    try
        ForwardDiff.gradient!(g, nlp.obj_fn, x)
    catch e
        (e isa DomainError || e isa InexactError) ? fill!(g, NaN) : rethrow(e)
    end
    return g
end

function NLPModels.cons!(nlp::_DSGESSNLPModel, x::AbstractVector, c::AbstractVector)
    for k in 1:nlp.m
        c[k] = Float64(nlp.con_fns[k](x))
    end
    return c
end

function NLPModels.jac_structure!(nlp::_DSGESSNLPModel, rows::AbstractVector{<:Integer},
                                  cols::AbstractVector{<:Integer})
    idx = 0
    for j in 1:nlp.n, i in 1:nlp.m
        idx += 1
        rows[idx] = i
        cols[idx] = j
    end
    return rows, cols
end

function NLPModels.jac_coord!(nlp::_DSGESSNLPModel, x::AbstractVector, vals::AbstractVector)
    nlp.m == 0 && return vals
    try
        J = ForwardDiff.jacobian(z -> [nlp.con_fns[k](z) for k in 1:nlp.m], x)
        idx = 0
        for j in 1:nlp.n, i in 1:nlp.m
            idx += 1
            vals[idx] = Float64(J[i, j])
        end
    catch e
        (e isa DomainError || e isa InexactError) ? fill!(vals, NaN) : rethrow(e)
    end
    return vals
end

function NLPModels.jtprod!(nlp::_DSGESSNLPModel, x::AbstractVector, v::AbstractVector,
                           Jtv::AbstractVector)
    length(x) == nlp.n || throw(DimensionMismatch("expected x of length $(nlp.n), got $(length(x))"))
    length(v) == nlp.m || throw(DimensionMismatch("expected v of length $(nlp.m), got $(length(v))"))
    length(Jtv) == nlp.n || throw(DimensionMismatch("expected Jtv of length $(nlp.n), got $(length(Jtv))"))
    fill!(Jtv, 0.0)
    nlp.m == 0 && return Jtv
    try
        J = ForwardDiff.jacobian(z -> [nlp.con_fns[k](z) for k in 1:nlp.m], x)
        mul!(Jtv, transpose(J), v)
    catch e
        (e isa DomainError || e isa InexactError) ? fill!(Jtv, NaN) : rethrow(e)
    end
    return Jtv
end

function NLPModels.hess_structure!(nlp::_DSGESSNLPModel, rows::AbstractVector{<:Integer},
                                   cols::AbstractVector{<:Integer})
    idx = 0
    for j in 1:nlp.n, i in j:nlp.n
        idx += 1
        rows[idx] = i
        cols[idx] = j
    end
    return rows, cols
end

function NLPModels.hess_coord!(nlp::_DSGESSNLPModel, x::AbstractVector, y::AbstractVector,
                               vals::AbstractVector; obj_weight::Real=1.0)
    ow = Float64(obj_weight)
    lag(z) = begin
        val = ow * nlp.obj_fn(z)
        for k in 1:nlp.m
            yk = y[k]
            yk != 0.0 && (val += yk * nlp.con_fns[k](z))
        end
        return val
    end
    try
        H = ForwardDiff.hessian(lag, x)
        idx = 0
        for j in 1:nlp.n, i in j:nlp.n
            idx += 1
            vals[idx] = Float64(H[i, j])
        end
    catch e
        (e isa DomainError || e isa InexactError) ? fill!(vals, NaN) : rethrow(e)
    end
    return vals
end

function NLPModels.hess_coord!(nlp::_DSGESSNLPModel, x::AbstractVector, vals::AbstractVector;
                               obj_weight::Real=1.0)
    return NLPModels.hess_coord!(nlp, x, Float64[], vals; obj_weight=obj_weight)
end

# =============================================================================
# Constrained Steady State via MadNLP
# =============================================================================

function _madnlp_compute_steady_state(
        spec::_CompiledSpec{T},
        constraints::Vector;
        initial_guess::Union{Nothing,AbstractVector}=nothing,
        linear_solver=MadNLPCore.UmfpackSolver) where {T}

    n = spec.n_endog
    lower, upper = _extract_bounds(spec, constraints)
    lvar = Float64.(lower)
    uvar = Float64.(upper)

    x0 = if initial_guess !== nothing
        Float64.(initial_guess)
    elseif !isempty(spec.steady_state)
        Float64.(spec.steady_state)
    else
        ones(Float64, n)
    end
    length(x0) == n || throw(DimensionMismatch(
        "compute_steady_state: initial_guess has length $(length(x0)), expected $n (matching endogenous variables) — supply a vector of length $n."))
    x0 .= clamp.(x0, lvar, uvar)

    nlp = _DSGESSNLPModel(spec, constraints, x0, lvar, uvar)
    stats = _with_single_blas_thread() do
        MadNLPCore.madnlp(nlp;
            linear_solver=linear_solver,
            print_level=MadNLPCore.ERROR,
            max_iter=3000,
            tol=1e-12,
            acceptable_tol=1e-10,
            rethrow_error=false,
        )
    end

    if stats.status != MadNLPCore.SOLVE_SUCCEEDED &&
       stats.status != MadNLPCore.SOLVED_TO_ACCEPTABLE_LEVEL
        @warn "Constrained steady state (MadNLP): solver status = $(stats.status)"
    end

    return Vector{T}(stats.solution)
end

# =============================================================================
# Perfect-Foresight Sparse NLPModel
# =============================================================================

struct _DSGEPFNLPModel{Spec} <: NLPModels.AbstractNLPModel{Float64, Vector{Float64}}
    meta::NLPModels.NLPModelMeta{Float64, Vector{Float64}}
    counters::NLPModels.Counters
    spec::Spec
    T_periods::Int
    n::Int
    n_ε::Int
    m_nl::Int
    y_init::Vector{Float64}
    y_term::Vector{Float64}
    shocks::Matrix{Float64}
    shocks_eff::Matrix{Float64}
    nl_fns::Vector{Function}
    # Compiled TapeKernel fast path (#1057)
    ce::Union{Nothing,CompiledEconomy}
    θ_full::Vector{Float64}
    colors_dyn::Vector{Int}
    n_colors_dyn::Int
    # Per-period active block lists (subset of [t-1, t, t+1] in ascending order)
    blocks::Vector{Vector{Int}}
    jac_period_off::Vector{Int}
    jac_nl_off::Vector{Int}
    jac_eq_entries::Vector{Vector{Tuple{Int,Int,Int}}}
    jac_rows::Vector{Int}
    jac_cols::Vector{Int}
    # Cached Jacobian values for jtprod! reuse (#1057)
    jac_cache_x::Vector{Float64}
    jac_cache_vals::Vector{Float64}
    jac_cache_valid::Base.RefValue{Bool}
    # Lower-triangular block-pentadiagonal Hessian COO layout
    diag_off::Vector{Int}
    sub1_off::Vector{Int}
    sub2_off::Vector{Int}
    hess_rows::Vector{Int}
    hess_cols::Vector{Int}
end

function _DSGEPFNLPModel(spec::_CompiledSpec, T_periods::Int, shocks::Matrix{Float64},
                         constraints::Vector;
                         initial_state::Union{Nothing,AbstractVector}=nothing,
                         terminal_state::Union{Nothing,AbstractVector}=nothing,
                         initial_path::Union{Nothing,AbstractMatrix}=nothing)
    n = spec.n_endog
    n_ε = spec.n_exog
    N = T_periods * n
    y_ss = Float64.(spec.steady_state)
    y_init = initial_state === nothing ? copy(y_ss) : Float64.(initial_state)
    y_term = terminal_state === nothing ? copy(y_ss) : Float64.(terminal_state)

    ce = _can_use_compiled_kernel(spec) ? spec.compiled::CompiledEconomy : nothing
    θ_full = ce !== nothing ? Float64.(_spec_theta_full(spec, ce)) : Float64[]
    shocks_eff = if ce !== nothing && spec.shock_L !== nothing && n_ε > 0
        Matrix{Float64}(shocks * Matrix{Float64}(spec.shock_L)')
    else
        shocks
    end

    nl_fns = Function[c.fn for c in constraints if c isa NonlinearConstraint]
    m_nl = length(nl_fns)
    n_con_t = n + m_nl
    M = T_periods * n_con_t

    lower, upper = _extract_bounds(spec, constraints)
    lvar = repeat(Float64.(lower), T_periods)
    uvar = repeat(Float64.(upper), T_periods)
    x0 = if initial_path !== nothing
        vec(Matrix{Float64}(initial_path'))
    elseif y_init != y_term
        buf = Vector{Float64}(undef, N)
        @inbounds for t in 1:T_periods
            w = Float64(t) / Float64(T_periods + 1)
            off = (t - 1) * n
            for i in 1:n
                buf[off + i] = (1.0 - w) * y_init[i] + w * y_term[i]
            end
        end
        buf
    else
        repeat(y_term, T_periods)
    end
    x0 .= clamp.(x0, lvar, uvar)

    # First T*n rows: equilibrium equalities (= 0); next T*m_nl rows: inequalities (<= 0)
    lcon = Vector{Float64}(undef, M)
    ucon = zeros(Float64, M)
    lcon[1:T_periods*n] .= 0.0
    if m_nl > 0
        lcon[T_periods*n+1:M] .= -Inf
    end

    # Precompute Jacobian COO sparsity (intra-period sparse when TapeKernel available; #1057)
    blocks = Vector{Vector{Int}}(undef, T_periods)
    jac_period_off = Vector{Int}(undef, T_periods)
    jac_nl_off = Vector{Int}(undef, T_periods)
    jac_eq_entries = [Tuple{Int,Int,Int}[] for _ in 1:T_periods]
    jac_rows = Int[]
    jac_cols = Int[]
    colors_dyn = Int[]
    n_colors_dyn = 0

    if ce !== nothing
        sp = ce.sparsity
        S_all = hcat(sp.S_lag, sp.S_cur, sp.S_lead)
        colors_dyn, n_colors_dyn = _greedy_column_coloring(S_all)
        c_lag = view(colors_dyn, 1:n)
        c_cur = view(colors_dyn, (n + 1):(2n))
        c_lead = view(colors_dyn, (2n + 1):(3n))

        for t in 1:T_periods
            bt = Int[]
            t > 1 && push!(bt, t - 1)
            push!(bt, t)
            t < T_periods && push!(bt, t + 1)
            blocks[t] = bt
            jac_period_off[t] = length(jac_rows)
            eq_base = (t - 1) * n
            entries_t = jac_eq_entries[t]
            for b in bt
                col_base = (b - 1) * n
                S_blk = b == t - 1 ? sp.S_lag : (b == t ? sp.S_cur : sp.S_lead)
                c_blk = b == t - 1 ? c_lag    : (b == t ? c_cur    : c_lead)
                @inbounds for j in 1:n
                    cj = c_blk[j]
                    cj == 0 && continue
                    col = col_base + j
                    for i in 1:n
                        if S_blk[i, j]
                            push!(jac_rows, eq_base + i)
                            push!(jac_cols, col)
                            push!(entries_t, (length(jac_rows), i, cj))
                        end
                    end
                end
            end
            jac_nl_off[t] = length(jac_rows)
            if m_nl > 0
                nl_base = T_periods * n + (t - 1) * m_nl
                for b in bt
                    col_base = (b - 1) * n
                    for j in 1:n, k in 1:m_nl
                        push!(jac_rows, nl_base + k)
                        push!(jac_cols, col_base + j)
                    end
                end
            end
        end
    else
        for t in 1:T_periods
            bt = Int[]
            t > 1 && push!(bt, t - 1)
            push!(bt, t)
            t < T_periods && push!(bt, t + 1)
            blocks[t] = bt
            jac_period_off[t] = length(jac_rows)
            jac_nl_off[t] = length(jac_rows)
            # Match column-major ordering of ForwardDiff.jacobian (size n_con_t × (length(bt)*n))
            for b in bt
                col_base = (b - 1) * n
                for j in 1:n
                    col = col_base + j
                    eq_base = (t - 1) * n
                    for i in 1:n
                        push!(jac_rows, eq_base + i)
                        push!(jac_cols, col)
                    end
                    if m_nl > 0
                        nl_base = T_periods * n + (t - 1) * m_nl
                        for k in 1:m_nl
                            push!(jac_rows, nl_base + k)
                            push!(jac_cols, col)
                        end
                    end
                end
            end
        end
    end
    nnzj = length(jac_rows)

    # Precompute unique lower-triangular block-pentadiagonal Hessian COO structure:
    # diagonal blocks (t, t), sub-diagonal (t+1, t), and second sub-diagonal (t+2, t)
    # (period t+1 couples y_t and y_{t+2} through its lag and lead arguments).
    hess_rows = Int[]
    hess_cols = Int[]
    diag_off = Vector{Int}(undef, T_periods)
    sub1_off = Vector{Int}(undef, max(0, T_periods - 1))
    sub2_off = Vector{Int}(undef, max(0, T_periods - 2))

    for t in 1:T_periods
        diag_off[t] = length(hess_rows)
        base = (t - 1) * n
        for j in 1:n, i in j:n
            push!(hess_rows, base + i)
            push!(hess_cols, base + j)
        end
    end
    for t in 1:(T_periods - 1)
        sub1_off[t] = length(hess_rows)
        rbase = t * n
        cbase = (t - 1) * n
        for j in 1:n, i in 1:n
            push!(hess_rows, rbase + i)
            push!(hess_cols, cbase + j)
        end
    end
    for t in 1:(T_periods - 2)
        sub2_off[t] = length(hess_rows)
        rbase = (t + 1) * n
        cbase = (t - 1) * n
        for j in 1:n, i in 1:n
            push!(hess_rows, rbase + i)
            push!(hess_cols, cbase + j)
        end
    end
    nnzh = length(hess_rows)

    meta = NLPModels.NLPModelMeta(
        N;
        x0=x0,
        lvar=lvar,
        uvar=uvar,
        ncon=M,
        lcon=lcon,
        ucon=ucon,
        y0=zeros(Float64, M),
        nnzj=nnzj,
        nnzh=nnzh,
        minimize=true,
    )
    return _DSGEPFNLPModel(
        meta, NLPModels.Counters(), spec, T_periods, n, n_ε, m_nl,
        y_init, y_term, shocks, shocks_eff, nl_fns,
        ce, θ_full, colors_dyn, n_colors_dyn,
        blocks, jac_period_off, jac_nl_off, jac_eq_entries, jac_rows, jac_cols,
        Vector{Float64}(undef, N), Vector{Float64}(undef, nnzj), Ref(false),
        diag_off, sub1_off, sub2_off, hess_rows, hess_cols,
    )
end

# Extract (y_t, y_lag, y_lead) views from a period's packed local vector z
@inline function _pf_unpack_local(z::AbstractVector{S}, t::Int, Tp::Int, n::Int,
                                  y_init::Vector{Float64},
                                  y_term::Vector{Float64}=y_init) where {S<:Real}
    if Tp == 1
        y_t = @view z[1:n]
        y_lag = S.(y_init)
        y_lead = S.(y_term)
    elseif t == 1
        y_t = @view z[1:n]
        y_lag = S.(y_init)
        y_lead = @view z[n+1:2n]
    elseif t == Tp
        y_lag = @view z[1:n]
        y_t = @view z[n+1:2n]
        y_lead = S.(y_term)
    else
        y_lag = @view z[1:n]
        y_t = @view z[n+1:2n]
        y_lead = @view z[2n+1:3n]
    end
    return y_t, y_lag, y_lead
end

function _pf_pack_local(x::AbstractVector, bt::Vector{Int}, n::Int)
    z = Vector{Float64}(undef, length(bt) * n)
    for (p, b) in enumerate(bt)
        src_off = (b - 1) * n
        dst_off = (p - 1) * n
        @inbounds for j in 1:n
            z[dst_off + j] = Float64(x[src_off + j])
        end
    end
    return z
end

function _pf_eval_period_cons(nlp::_DSGEPFNLPModel, t::Int, z::AbstractVector{S}) where {S<:Real}
    n = nlp.n
    m_nl = nlp.m_nl
    θ = nlp.spec.param_values
    y_t, y_lag, y_lead = _pf_unpack_local(z, t, nlp.T_periods, n, nlp.y_init, nlp.y_term)
    out = Vector{S}(undef, n + m_nl)
    if nlp.ce !== nothing
        ε_eff = @view nlp.shocks_eff[t, :]
        try
            r = residual(nlp.ce.kernel, y_t, y_lag, y_lead, ε_eff, nlp.θ_full)
            @inbounds for i in 1:n
                out[i] = S(r[i])
            end
        catch e
            (e isa DomainError || e isa InexactError) ? (out[1:n] .= S(NaN)) : rethrow(e)
        end
    else
        ε_t = @view nlp.shocks[t, :]
        for i in 1:n
            out[i] = try
                S(_eval_spec_residual(nlp.spec, i, y_t, y_lag, y_lead, ε_t, θ))
            catch e
                (e isa DomainError || e isa InexactError) ? S(NaN) : rethrow(e)
            end
        end
    end
    if m_nl > 0
        ε_t = @view nlp.shocks[t, :]
        for k in 1:m_nl
            out[n + k] = try
                S(nlp.nl_fns[k](y_t, y_lag, y_lead, ε_t, θ))
            catch e
                (e isa DomainError || e isa InexactError) ? S(NaN) : rethrow(e)
            end
        end
    end
    return out
end

function _pf_eval_period_nlcons(nlp::_DSGEPFNLPModel, t::Int, z::AbstractVector{S}) where {S<:Real}
    m_nl = nlp.m_nl
    θ = nlp.spec.param_values
    ε_t = @view nlp.shocks[t, :]
    y_t, y_lag, y_lead = _pf_unpack_local(z, t, nlp.T_periods, nlp.n, nlp.y_init, nlp.y_term)
    out = Vector{S}(undef, m_nl)
    for k in 1:m_nl
        out[k] = try
            S(nlp.nl_fns[k](y_t, y_lag, y_lead, ε_t, θ))
        catch e
            (e isa DomainError || e isa InexactError) ? S(NaN) : rethrow(e)
        end
    end
    return out
end

function _pf_eval_period_lag(nlp::_DSGEPFNLPModel, t::Int, z::AbstractVector{S},
                             y::AbstractVector) where {S<:Real}
    n = nlp.n
    m_nl = nlp.m_nl
    Tp = nlp.T_periods
    θ = nlp.spec.param_values
    y_t, y_lag, y_lead = _pf_unpack_local(z, t, Tp, n, nlp.y_init, nlp.y_term)
    acc = zero(S)
    eq_base = (t - 1) * n
    if nlp.ce !== nothing
        ε_eff = @view nlp.shocks_eff[t, :]
        r_vec = try
            residual(nlp.ce.kernel, y_t, y_lag, y_lead, ε_eff, nlp.θ_full)
        catch e
            (e isa DomainError || e isa InexactError) && return S(NaN)
            rethrow(e)
        end
        @inbounds for i in 1:n
            yi = y[eq_base + i]
            yi == 0.0 && continue
            acc += yi * S(r_vec[i])
        end
    else
        ε_t = @view nlp.shocks[t, :]
        for i in 1:n
            yi = y[eq_base + i]
            yi == 0.0 && continue
            r = try
                S(_eval_spec_residual(nlp.spec, i, y_t, y_lag, y_lead, ε_t, θ))
            catch e
                (e isa DomainError || e isa InexactError) && return S(NaN)
                rethrow(e)
            end
            acc += yi * r
        end
    end
    if m_nl > 0
        ε_t = @view nlp.shocks[t, :]
        nl_base = Tp * n + (t - 1) * m_nl
        for k in 1:m_nl
            yk = y[nl_base + k]
            yk == 0.0 && continue
            g = try
                S(nlp.nl_fns[k](y_t, y_lag, y_lead, ε_t, θ))
            catch e
                (e isa DomainError || e isa InexactError) && return S(NaN)
                rethrow(e)
            end
            acc += yk * g
        end
    end
    return acc
end

NLPModels.obj(::_DSGEPFNLPModel, ::AbstractVector) = 0.0

function NLPModels.grad!(::_DSGEPFNLPModel, ::AbstractVector, g::AbstractVector)
    fill!(g, 0.0)
    return g
end

function NLPModels.cons!(nlp::_DSGEPFNLPModel, x::AbstractVector, c::AbstractVector)
    n = nlp.n
    m_nl = nlp.m_nl
    Tp = nlp.T_periods
    θ = nlp.spec.param_values
    ce = nlp.ce
    _parallel_for(Tp; threaded=(Tp >= 16)) do t
        y_t = @view x[(t - 1) * n + 1 : t * n]
        y_lag = t == 1 ? nlp.y_init : @view x[(t - 2) * n + 1 : (t - 1) * n]
        y_lead = t == Tp ? nlp.y_term : @view x[t * n + 1 : (t + 1) * n]
        eq_base = (t - 1) * n
        if ce !== nothing
            ε_eff = @view nlp.shocks_eff[t, :]
            try
                residual!(view(c, eq_base + 1 : eq_base + n), ce.kernel,
                          y_t, y_lag, y_lead, ε_eff, nlp.θ_full)
            catch e
                if e isa DomainError || e isa InexactError
                    c[eq_base + 1 : eq_base + n] .= NaN
                else
                    rethrow(e)
                end
            end
        else
            ε_t = @view nlp.shocks[t, :]
            for i in 1:n
                c[eq_base + i] = try
                    Float64(_eval_spec_residual(nlp.spec, i, y_t, y_lag, y_lead, ε_t, θ))
                catch e
                    (e isa DomainError || e isa InexactError) ? NaN : rethrow(e)
                end
            end
        end
        if m_nl > 0
            ε_t = @view nlp.shocks[t, :]
            nl_base = Tp * n + (t - 1) * m_nl
            for k in 1:m_nl
                c[nl_base + k] = try
                    Float64(nlp.nl_fns[k](y_t, y_lag, y_lead, ε_t, θ))
                catch e
                    (e isa DomainError || e isa InexactError) ? NaN : rethrow(e)
                end
            end
        end
    end
    return c
end

function NLPModels.jac_structure!(nlp::_DSGEPFNLPModel, rows::AbstractVector{<:Integer},
                                  cols::AbstractVector{<:Integer})
    copyto!(rows, nlp.jac_rows)
    copyto!(cols, nlp.jac_cols)
    return rows, cols
end

function NLPModels.jac_coord!(nlp::_DSGEPFNLPModel, x::AbstractVector, vals::AbstractVector)
    n = nlp.n
    m_nl = nlp.m_nl
    n_con_t = n + m_nl
    Tp = nlp.T_periods
    ce = nlp.ce

    if ce !== nothing
        kernel = ce.kernel
        θ_full = nlp.θ_full
        n_col = nlp.n_colors_dyn
        c_lag = view(nlp.colors_dyn, 1:n)
        c_cur = view(nlp.colors_dyn, (n + 1):(2n))
        c_lead = view(nlp.colors_dyn, (2n + 1):(3n))

        _parallel_for(Tp; threaded=(Tp >= 16)) do t
            y_t = @view x[(t - 1) * n + 1 : t * n]
            y_lag = t == 1 ? nlp.y_init : @view x[(t - 2) * n + 1 : (t - 1) * n]
            y_lead = t == Tp ? nlp.y_term : @view x[t * n + 1 : (t + 1) * n]
            ε_eff = @view nlp.shocks_eff[t, :]
            entries_t = nlp.jac_eq_entries[t]
            if !isempty(entries_t) && n_col > 0
                try
                    J_comp = ForwardDiff.jacobian(zeros(Float64, n_col)) do dv
                        D = eltype(dv)
                        yl = Vector{D}(undef, n)
                        yc = Vector{D}(undef, n)
                        yf = Vector{D}(undef, n)
                        @inbounds for j in 1:n
                            cl = (t > 1)  ? c_lag[j]  : 0
                            cc = c_cur[j]
                            cf = (t < Tp) ? c_lead[j] : 0
                            yl[j] = cl == 0 ? D(y_lag[j])  : y_lag[j]  + dv[cl]
                            yc[j] = cc == 0 ? D(y_t[j])    : y_t[j]    + dv[cc]
                            yf[j] = cf == 0 ? D(y_lead[j]) : y_lead[j] + dv[cf]
                        end
                        residual(kernel, yc, yl, yf, ε_eff, θ_full)
                    end
                    @inbounds for (pos, row_i, col_c) in entries_t
                        vals[pos] = Float64(J_comp[row_i, col_c])
                    end
                catch e
                    if e isa DomainError || e isa InexactError
                        @inbounds for (pos, _, _) in entries_t
                            vals[pos] = NaN
                        end
                    else
                        rethrow(e)
                    end
                end
            end
            if m_nl > 0
                bt = nlp.blocks[t]
                z_t = _pf_pack_local(x, bt, n)
                off_nl = nlp.jac_nl_off[t]
                n_cols_t = length(bt) * n
                try
                    J_nl = ForwardDiff.jacobian(z -> _pf_eval_period_nlcons(nlp, t, z), z_t)
                    k = off_nl
                    @inbounds for j in 1:n_cols_t, i in 1:m_nl
                        k += 1
                        vals[k] = Float64(J_nl[i, j])
                    end
                catch e
                    if e isa DomainError || e isa InexactError
                        vals[off_nl + 1 : off_nl + m_nl * n_cols_t] .= NaN
                    else
                        rethrow(e)
                    end
                end
            end
        end
    else
        _parallel_for(Tp; threaded=(Tp >= 16)) do t
            bt = nlp.blocks[t]
            z_t = _pf_pack_local(x, bt, n)
            off = nlp.jac_period_off[t]
            n_cols_t = length(bt) * n
            try
                J_loc = ForwardDiff.jacobian(z -> _pf_eval_period_cons(nlp, t, z), z_t)
                k = off
                @inbounds for j in 1:n_cols_t, i in 1:n_con_t
                    k += 1
                    vals[k] = Float64(J_loc[i, j])
                end
            catch e
                if e isa DomainError || e isa InexactError
                    vals[off + 1 : off + n_con_t * n_cols_t] .= NaN
                else
                    rethrow(e)
                end
            end
        end
    end

    # Cache Jacobian values for jtprod! reuse at the same iterate x (#1057)
    if length(x) == length(nlp.jac_cache_x) && length(vals) == length(nlp.jac_cache_vals)
        @inbounds for i in eachindex(nlp.jac_cache_x)
            nlp.jac_cache_x[i] = Float64(x[i])
        end
        @inbounds for i in eachindex(nlp.jac_cache_vals)
            nlp.jac_cache_vals[i] = Float64(vals[i])
        end
        nlp.jac_cache_valid[] = true
    end
    return vals
end

function NLPModels.jtprod!(nlp::_DSGEPFNLPModel, x::AbstractVector, v::AbstractVector,
                           Jtv::AbstractVector)
    length(x) == nlp.meta.nvar || throw(DimensionMismatch("expected x of length $(nlp.meta.nvar), got $(length(x))"))
    cache_hit = nlp.jac_cache_valid[] && length(nlp.jac_cache_x) == length(x)
    if cache_hit
        @inbounds for i in eachindex(x)
            if nlp.jac_cache_x[i] != Float64(x[i])
                cache_hit = false
                break
            end
        end
    end
    if !cache_hit
        NLPModels.jac_coord!(nlp, x, nlp.jac_cache_vals)
    end
    return NLPModels.jtprod!(nlp, nlp.jac_rows, nlp.jac_cols, nlp.jac_cache_vals, v, Jtv)
end

function NLPModels.hess_structure!(nlp::_DSGEPFNLPModel, rows::AbstractVector{<:Integer},
                                   cols::AbstractVector{<:Integer})
    copyto!(rows, nlp.hess_rows)
    copyto!(cols, nlp.hess_cols)
    return rows, cols
end

function NLPModels.hess_coord!(nlp::_DSGEPFNLPModel, x::AbstractVector, y::AbstractVector,
                               vals::AbstractVector; obj_weight::Real=1.0)
    fill!(vals, 0.0)
    n = nlp.n
    m_nl = nlp.m_nl
    Tp = nlp.T_periods
    # Pass 1: evaluate per-period local Hessians in parallel (#992).
    # Pass 2 scatters into overlapping diag_off/sub1_off/sub2_off blocks sequentially in
    # ascending 1:Tp order for race-freedom and bit-exact 1T == NT parity.
    H_slots = Vector{Union{Nothing, Matrix{Float64}}}(nothing, Tp)
    domain_err = fill(false, Tp)
    _parallel_for(Tp; threaded=(Tp >= 16)) do t
        eq_base = (t - 1) * n
        nl_base = Tp * n + (t - 1) * m_nl
        has_nz = false
        @inbounds for i in 1:n
            if y[eq_base + i] != 0.0
                has_nz = true
                break
            end
        end
        if !has_nz && m_nl > 0
            @inbounds for k in 1:m_nl
                if y[nl_base + k] != 0.0
                    has_nz = true
                    break
                end
            end
        end
        has_nz || return nothing

        bt = nlp.blocks[t]
        z_t = _pf_pack_local(x, bt, n)
        try
            H_slots[t] = ForwardDiff.hessian(z -> _pf_eval_period_lag(nlp, t, z, y), z_t)
        catch e
            if e isa DomainError || e isa InexactError
                domain_err[t] = true
            else
                rethrow(e)
            end
        end
    end
    if any(domain_err)
        fill!(vals, NaN)
        return vals
    end

    # Pass 2: deterministic sequential scatter into lower-triangular Hessian coordinate array
    for t in 1:Tp
        H_loc = H_slots[t]
        H_loc === nothing && continue
        bt = nlp.blocks[t]
        nb = length(bt)
        @inbounds for pc in 1:nb, pr in pc:nb
            bc = bt[pc]
            br = bt[pr]
            r0 = (pr - 1) * n
            c0 = (pc - 1) * n
            if br == bc
                idx = nlp.diag_off[br]
                for j in 1:n, i in j:n
                    idx += 1
                    vals[idx] += Float64(H_loc[r0 + i, c0 + j])
                end
            elseif br == bc + 1
                idx = nlp.sub1_off[bc]
                for j in 1:n, i in 1:n
                    idx += 1
                    vals[idx] += Float64(H_loc[r0 + i, c0 + j])
                end
            elseif br == bc + 2
                idx = nlp.sub2_off[bc]
                for j in 1:n, i in 1:n
                    idx += 1
                    vals[idx] += Float64(H_loc[r0 + i, c0 + j])
                end
            end
        end
    end
    return vals
end

function NLPModels.hess_coord!(nlp::_DSGEPFNLPModel, x::AbstractVector, vals::AbstractVector;
                               obj_weight::Real=1.0)
    fill!(vals, 0.0)
    return vals
end

# =============================================================================
# Constrained Perfect Foresight via MadNLP
# =============================================================================

function _madnlp_perfect_foresight_core(
        spec::_CompiledSpec{FT},
        T_periods::Int,
        shocks::Matrix{FT},
        constraints::Vector,
        y_init::Vector{FT},
        y_term::Vector{FT},
        x_start::Vector{FT};
        linear_solver=MadNLPCore.UmfpackSolver,
        max_iter::Int=100,
        tol::Real=default_abstol(Float64),
        abstol::Real=tol,
        emit_warn::Bool=true,
        warn_terminal::Bool=false) where {FT}

    max_iter >= 1 || throw(ArgumentError(
        "perfect_foresight (MadNLP): max_iter must be >= 1, got $max_iter."))
    eff_tol = Float64(abstol)
    (isfinite(eff_tol) && eff_tol > 0.0) || throw(ArgumentError(
        "perfect_foresight (MadNLP): abstol must be finite and > 0, got $abstol."))

    n = spec.n_endog
    shocks_f = Matrix{Float64}(shocks)
    init_path_mat = Matrix{FT}(reshape(copy(x_start), n, T_periods)')
    acc_tol = eff_tol < 1e-6 ? min(1e-6, eff_tol * 100.0) : eff_tol

    nlp = _DSGEPFNLPModel(spec, T_periods, shocks_f, constraints;
                          initial_state=y_init, terminal_state=y_term,
                          initial_path=init_path_mat)
    stats = _with_single_blas_thread() do
        MadNLPCore.madnlp(nlp;
            linear_solver=linear_solver,
            print_level=MadNLPCore.ERROR,
            max_iter=max_iter,
            tol=eff_tol,
            acceptable_tol=acc_tol,
            rethrow_error=false,
        )
    end

    converged = (stats.status == MadNLPCore.SOLVE_SUCCEEDED ||
                 stats.status == MadNLPCore.SOLVED_TO_ACCEPTABLE_LEVEL)
    if !converged && emit_warn
        @warn "Constrained perfect foresight (MadNLP): solver status = $(stats.status)"
    end

    x_sol = Vector{FT}(stats.solution)
    iter = Int(stats.iter)
    pf = _pf_unpack_result(x_sol, spec, T_periods, y_term, converged, iter, tol;
                           warn_terminal=warn_terminal)
    return pf, x_sol
end

function _madnlp_perfect_foresight(
        spec::_CompiledSpec{FT},
        T_periods::Int,
        shocks::Matrix{FT},
        constraints::Vector;
        linear_solver=MadNLPCore.UmfpackSolver,
        max_iter::Int=100,
        tol::Real=default_abstol(Float64),
        abstol::Real=tol,
        initial_state::Union{Nothing,AbstractVector}=nothing,
        terminal_state::Union{Nothing,AbstractVector}=nothing,
        initial_path::Union{Nothing,AbstractMatrix}=nothing) where {FT}
    y_init = _pf_resolve_state(spec, initial_state, "initial_state")
    y_term = _pf_resolve_state(spec, terminal_state, "terminal_state")
    x0 = _pf_build_initial_x(spec, T_periods, shocks, y_init, y_term;
                             initial_path=initial_path, warm_start=:auto)
    pf, _ = _madnlp_perfect_foresight_core(spec, T_periods, shocks, constraints,
                                           y_init, y_term, x0;
                                           linear_solver=linear_solver,
                                           max_iter=max_iter, tol=tol, abstol=abstol,
                                           emit_warn=true, warn_terminal=false)
    return pf
end
