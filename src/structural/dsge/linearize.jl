# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Auto-linearization of DSGE models via compiled sparse-colored ForwardDiff Jacobians
(with closure ForwardDiff and central-difference fallbacks for non-IR specs).

Produces the Sims canonical form: Γ₀·y_t = Γ₁·y_{t-1} + C + Ψ·ε_t + Π·η_t
"""

"""
    _greedy_column_coloring(S::AbstractMatrix{Bool}) -> (colors::Vector{Int}, n_colors::Int)

Compute a distance-2 column coloring of structural sparsity matrix `S` (`m × k`) so that no
two columns active in the same row share a color. Structurally empty columns get color `0`.
"""
function _greedy_column_coloring(S::AbstractMatrix{Bool})
    m, k = size(S)
    colors = zeros(Int, k)
    (m == 0 || k == 0) && return (colors, 0)

    row_cols = [Int[] for _ in 1:m]
    col_rows = [Int[] for _ in 1:k]
    @inbounds for j in 1:k
        cr = col_rows[j]
        for i in 1:m
            if S[i, j]
                push!(cr, i)
                push!(row_cols[i], j)
            end
        end
    end

    active = Int[j for j in 1:k if !isempty(col_rows[j])]
    isempty(active) && return (colors, 0)
    sort!(active; by = j -> length(col_rows[j]), rev = true)

    max_color = 0
    used_stamp = zeros(Int, k)
    stamp = 0
    @inbounds for j in active
        stamp += 1
        for i in col_rows[j]
            for nb in row_cols[i]
                c = colors[nb]
                c > 0 && (used_stamp[c] = stamp)
            end
        end
        c = 1
        while c <= max_color && used_stamp[c] == stamp
            c += 1
        end
        colors[j] = c
        c > max_color && (max_color = c)
    end
    return (colors, max_color)
end

@inline function _can_use_compiled_kernel(spec::_CompiledSpec)
    ce = spec.compiled
    ce isa CompiledEconomy || return false
    return length(ce.endog) == spec.n_endog &&
           length(ce.exog) == spec.n_exog &&
           ce.kernel.n_out == spec.n_endog
end

function _spec_theta_full(spec::_CompiledSpec{T}, ce::CompiledEconomy) where {T<:AbstractFloat}
    all_p = ce.partition.all_params
    θ_full = Vector{T}(undef, length(all_p))
    pv = spec.param_values
    @inbounds for i in eachindex(all_p)
        p = all_p[i]
        θ_full[i] = haskey(pv, p) ? pv[p] : T(ce.param_values[i])
    end
    return θ_full
end

"""
    _colored_kernel_jacobians_dyn(ce, y_ss, ε_zero, θ_full) -> (J_lag, J_cur, J_lead, J_shock)

Compute all four dynamic first-order Jacobians `(∂f/∂y_{t-1}, ∂f/∂y_t, ∂f/∂y_{t+1}, ∂f/∂ε_t)`
directly through the compiled `TapeKernel` using joint greedy column coloring over
`[S_lag S_cur S_lead S_shock]` (#1052). Evaluates `ce.kernel` in `O(n_colors)` dual passes
rather than `O(n²)` per-equation closure calls.
"""
function _colored_kernel_jacobians_dyn(
    ce::CompiledEconomy,
    y_ss::AbstractVector{T},
    ε_zero::AbstractVector{T},
    θ_full::AbstractVector{T};
    coloring::Union{Nothing,Tuple{Vector{Int},Int}}=nothing,
) where {T<:AbstractFloat}
    n = length(ce.endog)
    n_ε = length(ce.exog)
    sp = ce.sparsity
    S_lag = sp.S_lag
    S_cur = sp.S_cur
    S_lead = sp.S_lead
    S_shock = sp.S_shock

    colors, n_colors = if coloring === nothing
        _greedy_column_coloring(hcat(S_lag, S_cur, S_lead, S_shock))
    else
        coloring
    end

    J_lag = zeros(T, n, n)
    J_cur = zeros(T, n, n)
    J_lead = zeros(T, n, n)
    J_shock = zeros(T, n, n_ε)
    n_colors == 0 && return (J_lag, J_cur, J_lead, J_shock)

    c_lag = view(colors, 1:n)
    c_cur = view(colors, (n + 1):(2n))
    c_lead = view(colors, (2n + 1):(3n))
    c_shk = view(colors, (3n + 1):(3n + n_ε))
    kernel = ce.kernel

    J_comp = ForwardDiff.jacobian(zeros(T, n_colors)) do t
        D = eltype(t)
        yl = Vector{D}(undef, n)
        yc = Vector{D}(undef, n)
        yf = Vector{D}(undef, n)
        ep = Vector{D}(undef, n_ε)
        @inbounds for j in 1:n
            cl = c_lag[j];  yl[j] = cl == 0 ? D(y_ss[j]) : y_ss[j] + t[cl]
            cc = c_cur[j];  yc[j] = cc == 0 ? D(y_ss[j]) : y_ss[j] + t[cc]
            cf = c_lead[j]; yf[j] = cf == 0 ? D(y_ss[j]) : y_ss[j] + t[cf]
        end
        @inbounds for j in 1:n_ε
            cs = c_shk[j]; ep[j] = cs == 0 ? D(ε_zero[j]) : ε_zero[j] + t[cs]
        end
        residual(kernel, yc, yl, yf, ep, θ_full)
    end

    @inbounds for j in 1:n
        cl = c_lag[j]
        if cl > 0
            for i in 1:n
                S_lag[i, j] && (J_lag[i, j] = T(J_comp[i, cl]))
            end
        end
        cc = c_cur[j]
        if cc > 0
            for i in 1:n
                S_cur[i, j] && (J_cur[i, j] = T(J_comp[i, cc]))
            end
        end
        cf = c_lead[j]
        if cf > 0
            for i in 1:n
                S_lead[i, j] && (J_lead[i, j] = T(J_comp[i, cf]))
            end
        end
    end
    @inbounds for j in 1:n_ε
        cs = c_shk[j]
        if cs > 0
            for i in 1:n
                S_shock[i, j] && (J_shock[i, j] = T(J_comp[i, cs]))
            end
        end
    end
    return (J_lag, J_cur, J_lead, J_shock)
end

"""
    _colored_kernel_jacobian_block(ce, y_ss, ε_zero, θ_full, which) -> Matrix{T}

Compute a single dynamic Jacobian block (`:current`, `:lag`, `:lead`, or `:shock`) directly
through `ce.kernel` using greedy column coloring (#1052).
"""
function _colored_kernel_jacobian_block(
    ce::CompiledEconomy,
    y_ss::AbstractVector{T},
    ε_zero::AbstractVector{T},
    θ_full::AbstractVector{T},
    which::Symbol,
) where {T<:AbstractFloat}
    n = length(ce.endog)
    n_ε = length(ce.exog)
    sp = ce.sparsity
    S = which === :current ? sp.S_cur :
        which === :lag     ? sp.S_lag :
        which === :lead    ? sp.S_lead :
                             sp.S_shock
    k = size(S, 2)
    J = zeros(T, n, k)
    k == 0 && return J

    colors, n_colors = _greedy_column_coloring(S)
    n_colors == 0 && return J

    kernel = ce.kernel
    J_comp = ForwardDiff.jacobian(zeros(T, n_colors)) do t
        D = eltype(t)
        if which === :shock
            ep = Vector{D}(undef, n_ε)
            @inbounds for j in 1:n_ε
                c = colors[j]; ep[j] = c == 0 ? D(ε_zero[j]) : ε_zero[j] + t[c]
            end
            residual(kernel, y_ss, y_ss, y_ss, ep, θ_full)
        else
            yv = Vector{D}(undef, n)
            @inbounds for j in 1:n
                c = colors[j]; yv[j] = c == 0 ? D(y_ss[j]) : y_ss[j] + t[c]
            end
            if which === :current
                residual(kernel, yv, y_ss, y_ss, ε_zero, θ_full)
            elseif which === :lag
                residual(kernel, y_ss, yv, y_ss, ε_zero, θ_full)
            else
                residual(kernel, y_ss, y_ss, yv, ε_zero, θ_full)
            end
        end
    end

    @inbounds for j in 1:k
        c = colors[j]
        if c > 0
            for i in 1:n
                S[i, j] && (J[i, j] = T(J_comp[i, c]))
            end
        end
    end
    return J
end

"""
    _build_sims_linear_dsge(f_0, f_1, f_lead, f_ε, C_raw, spec) -> LinearDSGE{T}

Assemble the Sims (2002) canonical form `Γ₀·s_t = Γ₁·s_{t-1} + C + Ψ·ε_t + Π·η_t` from
first-order dynamic Jacobians `f_lead·E_t[y_{t+1}] + f_0·y_t + f_1·y_{t-1} + f_ε·ε_t = C_raw`.

When the model has `k > 0` distinct forward-looking variables (`fwd`), augments the state
vector to `s_t = [y_t; ξ_t]` with `ξ_t = E_t[y_{t+1,fwd}]` and appends the `k` expectation-error
identities `y_t[fwd] - ξ_{t-1} = η_t` so calling `gensys(ld.Gamma0, ld.Gamma1, ld.C, ld.Psi, ld.Pi)`
directly reproduces `solve(spec; method=:gensys)` to machine precision.
"""
function _build_sims_linear_dsge(f_0::AbstractMatrix{T}, f_1::AbstractMatrix{T},
                                 f_lead::AbstractMatrix{T}, f_ε::AbstractMatrix{T},
                                 C_raw::AbstractVector{T},
                                 spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    n = spec.n_endog
    n_ε = size(f_ε, 2)
    fwd_var_indices = _forward_variable_indices(spec, f_lead)
    k = length(fwd_var_indices)

    if k == 0
        Gamma0 = Matrix{T}(f_0)
        Gamma1 = Matrix{T}(-f_1)
        C = Vector{T}(C_raw)
        Psi = Matrix{T}(-f_ε)
        Pi = zeros(T, n, 0)
    else
        m = n + k
        Gamma0 = zeros(T, m, m)
        Gamma0[1:n, 1:n] .= f_0
        Gamma1 = zeros(T, m, m)
        Gamma1[1:n, 1:n] .= -f_1
        C = zeros(T, m)
        C[1:n] .= C_raw
        Psi = zeros(T, m, n_ε)
        Psi[1:n, :] .= -f_ε
        Pi = zeros(T, m, k)
        @inbounds for (i, j) in enumerate(fwd_var_indices)
            Gamma0[1:n, n + i] .= @view f_lead[:, j]
            Gamma0[n + i, j] = one(T)     # y_t[j] - ξ_{t-1}[i] = η_t[i]
            Gamma1[n + i, n + i] = one(T)
            Pi[n + i, i] = one(T)
        end
    end

    return LinearDSGE{T}(Gamma0, Gamma1, C, Psi, Pi, spec)
end

"""
    _extract_raw_jacobians(ld::LinearDSGE{T}) -> (f_0, f_1, f_ε, C_raw)

Extract the `n × n` structural first-order blocks `(f_0, f_1, f_ε, C_raw)` from either a
legacy `n × n` or a Sims state-expanded `(n + k) × (n + k)` `LinearDSGE`.
"""
function _extract_raw_jacobians(ld::LinearDSGE{T}) where {T<:AbstractFloat}
    n = ld.spec.n_endog
    f_0 = Matrix{T}(@view ld.Gamma0[1:n, 1:n])
    f_1 = Matrix{T}(-@view(ld.Gamma1[1:n, 1:n]))
    f_ε = Matrix{T}(-@view(ld.Psi[1:n, :]))
    C_raw = Vector{T}(@view ld.C[1:n])
    return (f_0, f_1, f_ε, C_raw)
end

"""Internal helper: linearize `spec` and also return the lead Jacobian `f_lead` to avoid recomputing it."""
function _linearize_with_lead(spec::_CompiledSpec{T}) where {T<:AbstractFloat}
    isempty(spec.steady_state) &&
        throw(ArgumentError("Must compute steady state first (call compute_steady_state)"))

    n = spec.n_endog
    n_ε = spec.n_exog
    y_ss = spec.steady_state
    θ = spec.param_values
    ε_zero = zeros(T, n_ε)

    # Fast path (#1052): evaluate all 4 dynamic Jacobians in one sparse-colored pass through
    # `ce.kernel`, avoiding the O(n³) overhead of calling `n` per-equation closures.
    f_0 = nothing
    f_1 = nothing
    f_lead = nothing
    f_ε = nothing
    used_kernel = false
    local ce_k, θ_full_k
    if _can_use_compiled_kernel(spec)
        ce_k = spec.compiled::CompiledEconomy
        θ_full_k = _spec_theta_full(spec, ce_k)
        try
            J_lag, J_cur, J_lead, J_shock = _colored_kernel_jacobians_dyn(
                ce_k, y_ss, ε_zero, θ_full_k)
            if all(isfinite, J_cur) && all(isfinite, J_lag) &&
               all(isfinite, J_lead) && all(isfinite, J_shock)
                f_0 = J_cur
                f_1 = J_lag
                f_lead = J_lead
                L_ε = spec.shock_L
                f_ε = (L_ε === nothing || n_ε == 0) ? J_shock : Matrix{T}(J_shock * L_ε)
                used_kernel = true
            end
        catch e
            (e isa MethodError || e isa DomainError || e isa TypeError || e isa InexactError) || rethrow(e)
        end
    end

    if !used_kernel
        # Fallback for non-IR / modified specs (e.g. OccBin binding regimes)
        f_0 = _dsge_jacobian(spec, y_ss, :current)     # n × n
        f_1 = _dsge_jacobian(spec, y_ss, :lag)          # n × n
        f_lead = _dsge_jacobian(spec, y_ss, :lead)      # n × n
        f_ε = _dsge_jacobian_shocks(spec, y_ss)         # n × n_ε
    end

    if spec.linear
        if used_kernel
            resid_ss = Vector{T}(residual(ce_k.kernel, y_ss, y_ss, y_ss, ε_zero, θ_full_k))
        else
            resid_ss = zeros(T, n)
            _eval_spec_residuals!(resid_ss, spec, y_ss, y_ss, y_ss, ε_zero, θ)
        end
        C_raw = -resid_ss
    else
        C_raw = zeros(T, n)
    end

    ld = _build_sims_linear_dsge(f_0, f_1, f_lead, f_ε, C_raw, spec)
    return ld, f_lead
end

"""
    linearize(spec::_CompiledSpec{T}) → LinearDSGE{T}

Linearize a DSGE model around its steady state using numerical Jacobians.

The model `f(y_t, y_{t-1}, y_{t+1}, ε, θ) = 0` is expanded to first order.
Rearranging into Sims form: `Γ₀·y_t = Γ₁·y_{t-1} + C + Ψ·ε_t + Π·η_t`.

Requires `compute_steady_state` to have been called first.
"""
linearize(spec::_CompiledSpec{T}) where {T<:AbstractFloat} = first(_linearize_with_lead(spec))

"""Compute Jacobian of residual vector w.r.t. y_t, y_{t-1}, or y_{t+1} via compiled sparse-colored ForwardDiff (with closure/FD fallback)."""
function _dsge_jacobian(spec::_CompiledSpec{T}, y_ss::Vector{T}, which::Symbol) where {T}
    n = spec.n_endog
    θ = spec.param_values
    ε_zero = zeros(T, spec.n_exog)

    if _can_use_compiled_kernel(spec)
        ce = spec.compiled::CompiledEconomy
        θ_full = _spec_theta_full(spec, ce)
        try
            J_k = _colored_kernel_jacobian_block(ce, y_ss, ε_zero, θ_full, which)
            if all(isfinite, J_k)
                return J_k
            end
        catch e
            (e isa MethodError || e isa DomainError || e isa TypeError || e isa InexactError) || rethrow(e)
        end
    end

    try
        J_ad = ForwardDiff.jacobian(y_ss) do yv
            F_ad = Vector{eltype(yv)}(undef, n)
            if which === :current
                _eval_spec_residuals!(F_ad, spec, yv, y_ss, y_ss, ε_zero, θ)
            elseif which === :lag
                _eval_spec_residuals!(F_ad, spec, y_ss, yv, y_ss, ε_zero, θ)
            else
                _eval_spec_residuals!(F_ad, spec, y_ss, y_ss, yv, ε_zero, θ)
            end
            return F_ad
        end
        if all(isfinite, J_ad)
            return Matrix{T}(J_ad)
        end
    catch e
        (e isa MethodError || e isa DomainError || e isa TypeError || e isa InexactError) || rethrow(e)
    end

    J = zeros(T, n, n)
    F_plus = Vector{T}(undef, n)
    F_minus = Vector{T}(undef, n)
    for j in 1:n
        h = max(T(1e-7), T(1e-7) * abs(y_ss[j]))
        y_plus = copy(y_ss)
        y_minus = copy(y_ss)
        y_plus[j] += h
        y_minus[j] -= h

        if which == :current
            _eval_spec_residuals!(F_plus, spec, y_plus, y_ss, y_ss, ε_zero, θ)
            _eval_spec_residuals!(F_minus, spec, y_minus, y_ss, y_ss, ε_zero, θ)
        elseif which == :lag
            _eval_spec_residuals!(F_plus, spec, y_ss, y_plus, y_ss, ε_zero, θ)
            _eval_spec_residuals!(F_minus, spec, y_ss, y_minus, y_ss, ε_zero, θ)
        else  # :lead
            _eval_spec_residuals!(F_plus, spec, y_ss, y_ss, y_plus, ε_zero, θ)
            _eval_spec_residuals!(F_minus, spec, y_ss, y_ss, y_minus, ε_zero, θ)
        end
        @inbounds for i in 1:n
            J[i, j] = (F_plus[i] - F_minus[i]) / (2h)
        end
    end
    J
end

"""Compute Jacobian of residual vector w.r.t. shocks ε via compiled sparse-colored ForwardDiff (with closure/FD fallback)."""
function _dsge_jacobian_shocks(spec::_CompiledSpec{T}, y_ss::Vector{T}) where {T}
    n = spec.n_endog
    n_ε = spec.n_exog
    n_ε == 0 && return zeros(T, n, 0)
    θ = spec.param_values
    ε_zero = zeros(T, n_ε)

    if _can_use_compiled_kernel(spec)
        ce = spec.compiled::CompiledEconomy
        θ_full = _spec_theta_full(spec, ce)
        try
            J_k = _colored_kernel_jacobian_block(ce, y_ss, ε_zero, θ_full, :shock)
            if all(isfinite, J_k)
                L_ε = spec.shock_L
                return L_ε === nothing ? J_k : Matrix{T}(J_k * L_ε)
            end
        catch e
            (e isa MethodError || e isa DomainError || e isa TypeError || e isa InexactError) || rethrow(e)
        end
    end

    try
        J_ad = ForwardDiff.jacobian(ε_zero) do ev
            F_ad = Vector{eltype(ev)}(undef, n)
            _eval_spec_residuals!(F_ad, spec, y_ss, y_ss, y_ss, ev, θ)
            return F_ad
        end
        if all(isfinite, J_ad)
            return Matrix{T}(J_ad)
        end
    catch e
        (e isa MethodError || e isa DomainError || e isa TypeError || e isa InexactError) || rethrow(e)
    end

    J = zeros(T, n, n_ε)
    F_plus = Vector{T}(undef, n)
    F_minus = Vector{T}(undef, n)
    h = T(1e-7)
    for j in 1:n_ε
        ε_plus = copy(ε_zero)
        ε_minus = copy(ε_zero)
        ε_plus[j] += h
        ε_minus[j] -= h

        _eval_spec_residuals!(F_plus, spec, y_ss, y_ss, y_ss, ε_plus, θ)
        _eval_spec_residuals!(F_minus, spec, y_ss, y_ss, y_ss, ε_minus, θ)
        @inbounds for i in 1:n
            J[i, j] = (F_plus[i] - F_minus[i]) / (2h)
        end
    end
    J
end

"""Find indices of endogenous variables that appear with [t+1] in any equation."""
function _forward_variable_indices(spec::_CompiledSpec{T}, f_lead::AbstractMatrix{T}) where {T}
    n = spec.n_endog
    fwd_vars = Int[]
    for j in 1:n
        if any(abs(f_lead[i, j]) > T(1e-10) for i in 1:n)
            push!(fwd_vars, j)
        end
    end
    return fwd_vars
end

function _forward_variable_indices(spec::_CompiledSpec{T}) where {T}
    f_lead = _dsge_jacobian(spec, spec.steady_state, :lead)
    return _forward_variable_indices(spec, f_lead)
end
