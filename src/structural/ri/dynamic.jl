# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Afrouzi & Yang (2021) dynamic Rational Inattention transition path solver.

Computes the finite-horizon transition path of prior covariances
``\\Sigma_{t|t-1}``, posterior covariances ``\\Sigma_{t|t}``, shadow values
of prior uncertainty ``\\Xi_t``, time-varying Sims Kalman gains
``G_t = K_t Y_t'``, per-period `(Y_t, K_t, Σ_{ψ,t})`, and endogenous information
acquisition ``I_t`` (or shadow prices ``\\omega_t`` under fixed capacity) via
Anderson-accelerated forward–backward shooting anchored at the **terminal
regime's** steady state (`omega_path[end]` / `capacity_path[end]`).
"""

# =============================================================================
# Internal Helpers (_ridyn_*)
# =============================================================================

function _ridyn_validate_sigma_init(::Type{TW}, Sigma_init::AbstractMatrix{<:Real}, n::Int) where {TW<:AbstractFloat}
    size(Sigma_init) == (n, n) || throw(ArgumentError(
        "Sigma_init must be $n×$n (matching state dimension n = $n), got $(size(Sigma_init))"))
    all(isfinite, Sigma_init) || throw(ArgumentError(
        "Sigma_init contains non-finite values"))
    S = Matrix{TW}(Sigma_init)
    sym_tol = sqrt(eps(TW)) * max(opnorm(S, Inf), one(TW))
    asym = opnorm(S - S', Inf)
    asym <= sym_tol || throw(ArgumentError(
        "Sigma_init must be symmetric (asymmetry norm $asym > $sym_tol)"))
    S_sym = _symmetrize(S)
    min_ev = minimum(eigvals(Symmetric(S_sym)))
    psd_tol = sqrt(eps(TW)) * max(opnorm(S_sym, Inf), one(TW))
    min_ev >= -psd_tol || throw(ArgumentError(
        "Sigma_init must be positive semidefinite (minimum eigenvalue $min_ev < -$psd_tol)"))
    S_psd, _ = _project_psd(S_sym)
    return S_psd
end

function _ridyn_resolve_path(
    ::Type{TW},
    prob::RationalInattentionProblem{T},
    T_path::Int,
    omega_path,
    capacity_path,
) where {T<:AbstractFloat, TW<:AbstractFloat}
    (omega_path !== nothing && capacity_path !== nothing) && throw(ArgumentError(
        "Specify at most one of `omega_path` or `capacity_path` (mutually exclusive)"))

    if omega_path !== nothing
        om_vec = if omega_path isa Real
            fill(TW(omega_path), T_path)
        elseif omega_path isa AbstractVector{<:Real}
            length(omega_path) == T_path || throw(ArgumentError(
                "omega_path must have length T_path = $T_path, got $(length(omega_path))"))
            Vector{TW}(omega_path)
        else
            throw(ArgumentError(
                "omega_path must be a Real scalar or AbstractVector{<:Real}, got $(typeof(omega_path))"))
        end
        all(x -> isfinite(x) && x > zero(TW), om_vec) || throw(ArgumentError(
            "All entries of omega_path must be finite and strictly positive"))
        return (:omega, om_vec)
    elseif capacity_path !== nothing
        cap_vec = if capacity_path isa Real
            fill(TW(capacity_path), T_path)
        elseif capacity_path isa AbstractVector{<:Real}
            length(capacity_path) == T_path || throw(ArgumentError(
                "capacity_path must have length T_path = $T_path, got $(length(capacity_path))"))
            Vector{TW}(capacity_path)
        else
            throw(ArgumentError(
                "capacity_path must be a Real scalar or AbstractVector{<:Real}, got $(typeof(capacity_path))"))
        end
        all(x -> !isnan(x) && x >= zero(TW), cap_vec) || throw(ArgumentError(
            "All entries of capacity_path must be non-negative (0 and Inf allowed)"))
        cap_nats = TW[_info_cap_to_nats(x, prob.units) for x in cap_vec]
        return (:capacity, cap_nats)
    elseif prob.omega !== nothing
        om_nat = _info_cost_to_per_nat(TW(prob.omega), prob.units)
        return (:omega, fill(om_nat, T_path))
    else
        cap_val = _info_cap_to_nats(TW(prob.capacity), prob.units)
        return (:capacity, fill(cap_val, T_path))
    end
end

function _ridyn_step_fixed_cap(
    Sp::Matrix{TW},
    Oeff::Matrix{TW},
    cap_nats::TW,
    brent_tol::TW,
) where {TW<:AbstractFloat}
    n = size(Sp, 1)
    if isinf(cap_nats)
        return zeros(TW, n, n), zeros(TW, n, n), TW(Inf), zero(TW)
    end
    _, _, d, _ = _ri_whitened_modes(Sp, Oeff)
    if cap_nats == zero(TW)
        om_zero = isempty(d) ? zero(TW) : TW(2) * max(d[1], zero(TW))
        return copy(Sp), copy(Oeff), zero(TW), om_zero
    end
    if isempty(d) || d[1] <= TW(1e-30)
        throw(ArgumentError(
            "Cannot allocate positive Shannon capacity κ = $cap_nats nats when prior " *
            "uncertainty or effective payoff is degenerate."))
    end

    om_hi = TW(2) * d[1]

    function _excess_info(om::TW)
        s = zero(TW)
        @inbounds for i in eachindex(d)
            two_d = TW(2) * d[i]
            if two_d > om
                s += TW(0.5) * log(two_d / om)
            else
                break
            end
        end
        return s - cap_nats
    end

    om_init = max(om_hi * exp(-TW(2) * cap_nats) * TW(0.9), floatmin(TW) * TW(1e4))
    om_lo, om_hi_b, f_lo, f_hi = _bracket_decreasing_root(
        _excess_info, om_init;
        step_down=TW(0.1),
        x_hi_known=om_hi, f_hi_known=-cap_nats,
        err_msg="Failed to bracket transition capacity κ = $cap_nats nats from below.",
    )
    om_star, _, _ = _brent_root(_excess_info, om_lo, om_hi_b, f_lo, f_hi; tol=brent_tol, max_eval=100)
    Spost_t, Xi_t, Inats_t = _ri_wf_step(Sp, Oeff, om_star)
    return Spost_t, Xi_t, Inats_t, om_star
end

function _ridyn_step(
    Sp::Matrix{TW},
    Oeff::Matrix{TW},
    mode::Symbol,
    target_val::TW,
    brent_tol::TW,
) where {TW<:AbstractFloat}
    if mode === :omega
        Spost_t, Xi_t, Inats_t = _ri_wf_step(Sp, Oeff, target_val)
        return Spost_t, Xi_t, Inats_t, target_val
    else
        return _ridyn_step_fixed_cap(Sp, Oeff, target_val, brent_tol)
    end
end

function _ridyn_pack_xi_path(X::Array{TW,3}) where {TW<:AbstractFloat}
    n = size(X, 1)
    Tp = size(X, 3)
    m = div(n * (n + 1), 2)
    v = Vector{TW}(undef, m * Tp)
    s2 = sqrt(TW(2))
    idx = 0
    @inbounds for t in 1:Tp, j in 1:n, i in j:n
        idx += 1
        v[idx] = (i == j ? one(TW) : s2) * X[i, j, t]
    end
    return v
end

function _ridyn_unpack_xi_path!(X::Array{TW,3}, v::Vector{TW}) where {TW<:AbstractFloat}
    n = size(X, 1)
    Tp = size(X, 3)
    inv_s2 = one(TW) / sqrt(TW(2))
    idx = 0
    all_ok = true
    @inbounds for t in 1:Tp
        for j in 1:n, i in j:n
            idx += 1
            if i == j
                X[i, i, t] = v[idx]
            else
                val = inv_s2 * v[idx]
                X[i, j, t] = val
                X[j, i, t] = val
            end
        end
        Xt_psd, ok = _project_psd(Matrix{TW}(@view X[:, :, t]))
        all_ok &= ok
        X[:, :, t] .= Xt_psd
    end
    return all_ok
end

function _ridyn_terminal_problem(
    prob_w::RationalInattentionProblem{TW},
    mode::Symbol,
    target_end::TW,
) where {TW<:AbstractFloat}
    cap_end = mode === :capacity ? target_end : nothing
    om_end = mode === :omega ? target_end : nothing
    ch_end = Shannon{TW,ShannonEntropy}(
        cap_end, om_end, :nats, prob_w.channel.noise, ShannonEntropy(), prob_w.channel.rho_news)
    return RationalInattentionProblem{TW}(
        prob_w.A, prob_w.B, prob_w.H, prob_w.M, prob_w.B_u,
        prob_w.Q_x, prob_w.N_xu, prob_w.R_u, prob_w.beta,
        cap_end, om_end, :nats, ch_end,
        prob_w.state_names, prob_w.action_names, prob_w.shock_names,
    )
end

function _solve_ri_transition_impl(
    ::Type{TW},
    prob::RationalInattentionProblem{T},
    Sigma_init::AbstractMatrix{<:Real},
    T_path::Int,
    omega_path,
    capacity_path,
    tol_w::TW,
    max_iter::Int,
    damp::TW,
) where {T<:AbstractFloat, TW<:AbstractFloat}
    prob_w = _promote_ri_problem(TW, prob)
    lqg = _ri_effective_lqg(TW, prob_w)
    A = lqg.A
    Q = lqg.Q
    Obase = lqg.Obase
    beta = lqg.beta
    n = size(A, 1)

    S0 = _ridyn_validate_sigma_init(TW, Sigma_init, n)
    mode, targets = _ridyn_resolve_path(TW, prob_w, T_path, omega_path, capacity_path)

    # Fix Bug 2: anchor terminal steady state Ξ_{T+1} at the TERMINAL regime (targets[end])
    prob_term = _ridyn_terminal_problem(prob_w, mode, targets[end])
    ss_tol = min(tol_w * TW(0.05), TW(1e-12))
    ss_w = solve_ri_kalman(prob_term; method=:water_filling, tol=ss_tol, max_iter=2000)
    Xi_ss = if ss_w.omega == zero(TW)
        zeros(TW, n, n)
    elseif isinf(ss_w.omega) || ss_w.signal_rank == 0
        copy(ss_w.Omega_benefit)
    else
        _, xi_s, _ = _ri_wf_step(ss_w.Sigma_prior, ss_w.Omega_benefit, ss_w.omega)
        xi_s
    end

    brent_tol = min(tol_w * TW(0.01), TW(1e-13))

    Sigma_prior_path = Array{TW,3}(undef, n, n, T_path)
    Sigma_post_fwd = Array{TW,3}(undef, n, n, T_path)
    Sigma_post_bwd = Array{TW,3}(undef, n, n, T_path)
    Xi_cur = Array{TW,3}(undef, n, n, T_path)
    Xi_new = Array{TW,3}(undef, n, n, T_path)
    Xi_cand = Array{TW,3}(undef, n, n, T_path)
    om_cur = Vector{TW}(undef, T_path)
    inats_cur = Vector{TW}(undef, T_path)

    @inbounds for t in 1:T_path
        Xi_cur[:, :, t] .= Xi_ss
    end

    aa_hist = Vector{TW}[]
    aa_resids = Vector{TW}[]
    prev_rnorm = TW(Inf)
    safe_xi = copy(Xi_cur)
    safe_xi_new = copy(Xi_cur)
    has_safe = false

    converged = false
    iters_done = 0
    residual_val = TW(Inf)

    for iter in 1:max_iter
        iters_done = iter

        # Forward shooting pass: Σ_{t|t-1} -> Σ_{t|t} -> Σ_{t+1|t}
        Sp_t = copy(S0)
        for t in 1:T_path
            Sigma_prior_path[:, :, t] .= Sp_t
            Xi_next = t < T_path ? @view(Xi_cur[:, :, t + 1]) : Xi_ss
            Oeff_t = _symmetrize(Obase + beta * (A' * Xi_next * A))
            Spost_t, _, _, _ = _ridyn_step(Sp_t, Oeff_t, mode, targets[t], brent_tol)
            Sigma_post_fwd[:, :, t] .= Spost_t
            if t < T_path
                Sp_t = _symmetrize(A * Spost_t * A' + Q)
            end
        end

        # Backward shooting pass: Ξ_{T+1} = Ξ_ss(targets[end]) -> Ξ_t given Σ_{t|t-1}
        Xi_next = copy(Xi_ss)
        for t in T_path:-1:1
            Sp_t = Matrix{TW}(@view Sigma_prior_path[:, :, t])
            Oeff_t = _symmetrize(Obase + beta * (A' * Xi_next * A))
            Spost_t, Xi_t, Inats_t, om_t = _ridyn_step(Sp_t, Oeff_t, mode, targets[t], brent_tol)
            Sigma_post_bwd[:, :, t] .= Spost_t
            Xi_new[:, :, t] .= Xi_t
            om_cur[t] = om_t
            inats_cur[t] = Inats_t
            Xi_next = Xi_t
        end

        err = zero(TW)
        for t in 1:T_path
            scale_s = max(norm(@view Sigma_post_bwd[:, :, t]), norm(Q), one(TW))
            scale_x = max(norm(@view Xi_new[:, :, t]), norm(Obase), one(TW))
            es = norm(@view(Sigma_post_bwd[:, :, t]) .- @view(Sigma_post_fwd[:, :, t])) / scale_s
            ex = norm(@view(Xi_new[:, :, t]) .- @view(Xi_cur[:, :, t])) / scale_x
            err = max(err, es, ex)
        end
        residual_val = err

        if err < tol_w
            converged = true
            @inbounds for t in 1:T_path
                Xi_cur[:, :, t] .= @view Xi_new[:, :, t]
            end
            break
        end

        # Safeguarded Anderson acceleration on packed Ξ_path
        xk = _ridyn_pack_xi_path(Xi_cur)
        gk = _ridyn_pack_xi_path(Xi_new)
        rk = gk - xk
        rnorm = norm(rk)

        if has_safe && rnorm > TW(2) * prev_rnorm && !isempty(aa_hist)
            empty!(aa_hist)
            empty!(aa_resids)
            one_minus_damp = one(TW) - damp
            @inbounds for t in 1:T_path
                Xi_cur[:, :, t] .= _symmetrize(
                    one_minus_damp .* @view(safe_xi[:, :, t]) .+ damp .* @view(safe_xi_new[:, :, t])
                )
            end
            has_safe = false
            prev_rnorm = TW(Inf)
            continue
        end

        copyto!(safe_xi, Xi_cur)
        copyto!(safe_xi_new, Xi_new)
        has_safe = true
        prev_rnorm = rnorm

        push!(aa_hist, xk)
        push!(aa_resids, rk)
        if length(aa_hist) > 6
            popfirst!(aa_hist)
            popfirst!(aa_resids)
        end

        used_aa = false
        if length(aa_hist) >= 2
            xc = _anderson_accelerate(aa_hist, aa_resids, 5)
            if all(isfinite, xc) && _ridyn_unpack_xi_path!(Xi_cand, xc)
                copyto!(Xi_cur, Xi_cand)
                used_aa = true
            else
                empty!(aa_hist)
                empty!(aa_resids)
            end
        end

        if !used_aa
            one_minus_damp = one(TW) - damp
            @inbounds for t in 1:T_path
                Xi_cur[:, :, t] .= _symmetrize(
                    one_minus_damp .* @view(Xi_cur[:, :, t]) .+ damp .* @view(Xi_new[:, :, t])
                )
            end
        end
    end

    # Final consistent forward sweep and per-period signal/gain extraction
    Sigma_post_final = Array{TW,3}(undef, n, n, T_path)
    K_gain_path = Array{TW,3}(undef, n, n, T_path)
    Y_path = Vector{Matrix{T}}(undef, T_path)
    K_path = Vector{Matrix{T}}(undef, T_path)
    Sigma_psi_path = Vector{Matrix{T}}(undef, T_path)
    cap_bits_path = Vector{TW}(undef, T_path)
    cap_nats_path = Vector{TW}(undef, T_path)
    signal_rank_path = Vector{Int}(undef, T_path)

    zeros_L = zeros(TW, n, n)
    Y_term_w = zeros(TW, n, 0)
    Spsi_term_w = zeros(TW, 0, 0)

    Sp_t = copy(S0)
    for t in 1:T_path
        Sigma_prior_path[:, :, t] .= Sp_t
        Xi_next = t < T_path ? @view(Xi_cur[:, :, t + 1]) : Xi_ss
        Oeff_t = _symmetrize(Obase + beta * (A' * Xi_next * A))
        Spost_t, _, _, om_t = _ridyn_step(Sp_t, Oeff_t, mode, targets[t], brent_tol)
        sig_t = _ri_extract_signals(Sp_t, Spost_t, Oeff_t, om_t, :water_filling, zeros_L)

        Sigma_post_final[:, :, t] .= sig_t.Sigma_post_out
        om_cur[t] = om_t
        cap_nats_path[t] = sig_t.capacity_nats
        cap_bits_path[t] = sig_t.capacity_bits
        signal_rank_path[t] = sig_t.signal_rank
        K_gain_path[:, :, t] .= sig_t.signal_rank == 0 ? zeros_L : sig_t.K_gain * sig_t.Y_signal'
        Y_path[t] = Matrix{T}(sig_t.Y_signal)
        K_path[t] = Matrix{T}(sig_t.K_gain)
        Sigma_psi_path[t] = Matrix{T}(sig_t.Sigma_psi)

        if t == T_path
            Y_term_w = sig_t.Y_signal
            Spsi_term_w = sig_t.Sigma_psi
        else
            Sp_t = _symmetrize(A * sig_t.Sigma_post_out * A' + Q)
        end
    end

    return DynamicRISolution{T}(
        prob,
        Array{T,3}(Sigma_prior_path),
        Array{T,3}(Sigma_post_final),
        Array{T,3}(Xi_cur),
        Array{T,3}(K_gain_path),
        Y_path,
        K_path,
        Sigma_psi_path,
        Matrix{T}(Y_term_w),
        Matrix{T}(Spsi_term_w),
        Vector{T}(om_cur),
        Vector{T}(cap_bits_path),
        Vector{T}(cap_nats_path),
        signal_rank_path,
        Matrix{T}(S0),
        T_path,
        converged,
        iters_done,
        T(residual_val),
        copy(prob.state_names),
        copy(prob.action_names),
        copy(prob.shock_names),
    )
end

# =============================================================================
# Public API: solve_ri_transition & Unified transition Verb
# =============================================================================

"""
    solve_ri_transition(prob::RationalInattentionProblem{T},
                        Sigma_init::AbstractMatrix{<:Real};
                        n_periods::Int=100,
                        omega_path=nothing,
                        capacity_path=nothing,
                        tol::Real=1e-10,
                        max_iter::Int=500,
                        damping::Real=0.7) where {T<:AbstractFloat} -> DynamicRISolution{T}
    solve_ri_transition(econ::Economy,
                        Sigma_init::AbstractMatrix{<:Real};
                        ss=nothing,
                        n_periods::Int=100,
                        omega_path=nothing,
                        capacity_path=nothing,
                        tol::Real=1e-10,
                        max_iter::Int=500,
                        damping::Real=0.7) -> DynamicRISolution{Float64}

Solve the finite-horizon dynamic Rational Inattention transition path (Afrouzi & Yang 2021)
from initial prior covariance ``\\Sigma_{1|0} = \\Sigma_{\\text{init}}`` anchored at the
terminal regime's steady state (`omega_path[end]` / `capacity_path[end]`). When an
[`Economy`](@ref) carrying `@optimize` + `@information Shannon(...)` is supplied,
the underlying [`RationalInattentionProblem`](@ref) is extracted automatically via
[`extract_lqg_ri`](@ref).

# Keyword Arguments
- `ss=nothing`: optional precomputed [`EconomySteadyState`](@ref) when solving an [`Economy`](@ref).
- `n_periods::Int=100`: number of transition periods ``T_{\\text{path}}``.
- `omega_path=nothing`: optional length-`n_periods` path of marginal attention shadow costs ``\\omega_t``.
- `capacity_path=nothing`: optional length-`n_periods` path of Shannon information capacities ``\\kappa_t``.
- `tol::Real=1e-10`: fixed-point convergence tolerance on the forward-backward transition path.
- `max_iter::Int=500`: maximum number of shooting iterations.
- `damping::Real=0.7`: relaxation weight in `(0, 1]` applied between path iterates.
"""
function solve_ri_transition(
    prob::RationalInattentionProblem{T},
    Sigma_init::AbstractMatrix{<:Real};
    n_periods::Int=100,
    omega_path=nothing,
    capacity_path=nothing,
    tol::Real=1e-10,
    max_iter::Int=500,
    damping::Real=0.7,
) where {T<:AbstractFloat}
    n_periods >= 1 || throw(ArgumentError("n_periods must be >= 1, got $n_periods"))
    tol > 0 || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be >= 1, got $max_iter"))
    (isfinite(damping) && 0 < damping <= 1) || throw(ArgumentError(
        "damping must lie in (0, 1], got $damping"))

    TW = T <: Union{Float16, Float32} ? Float64 : T
    return _solve_ri_transition_impl(
        TW, prob, Sigma_init, n_periods, omega_path, capacity_path,
        max(TW(tol), TW(10) * eps(TW)), max_iter, TW(damping),
    )
end

function solve_ri_transition(
    econ::Economy,
    Sigma_init::AbstractMatrix{<:Real};
    ss=nothing,
    n_periods::Int=100,
    omega_path=nothing,
    capacity_path=nothing,
    tol::Real=1e-10,
    max_iter::Int=500,
    damping::Real=0.7,
)
    ri = extract_lqg_ri(econ; ss=ss)
    ri.kind === :single_lqg || throw(SpecificationError(
        "solve_ri_transition: dynamic RI transition requires a single-channel LQG RI `@model`, got `kind = :$(ri.kind)`.";
        context="solve_ri_transition"))
    return solve_ri_transition(
        ri.problem, Sigma_init;
        n_periods=n_periods, omega_path=omega_path, capacity_path=capacity_path,
        tol=tol, max_iter=max_iter, damping=damping,
    )
end

"""
    transition(prob::RationalInattentionProblem{T}, Sigma_init::AbstractMatrix{<:Real};
               n_periods::Int=100, omega_path=nothing,
               capacity_path=nothing, tol::Real=1e-10, max_iter::Int=500,
               damping::Real=0.7) where {T<:AbstractFloat} -> DynamicRISolution{T}

Unified transition verb dispatching to [`solve_ri_transition`](@ref).

# Keyword Arguments
- `n_periods::Int=100`: number of transition periods.
- `omega_path=nothing`: optional path of marginal attention shadow costs.
- `capacity_path=nothing`: optional path of Shannon information capacities.
- `tol::Real=1e-10`: convergence tolerance on the transition path.
- `max_iter::Int=500`: maximum number of shooting iterations.
- `damping::Real=0.7`: relaxation weight in `(0, 1]` applied to path updates.
"""
function transition(
    prob::RationalInattentionProblem{T},
    Sigma_init::AbstractMatrix{<:Real};
    n_periods::Int=100,
    omega_path=nothing,
    capacity_path=nothing,
    tol::Real=1e-10,
    max_iter::Int=500,
    damping::Real=0.7,
) where {T<:AbstractFloat}
    return solve_ri_transition(
        prob, Sigma_init;
        n_periods=n_periods, omega_path=omega_path, capacity_path=capacity_path,
        tol=tol, max_iter=max_iter, damping=damping,
    )
end

# =============================================================================
# Display & Reporting
# =============================================================================

function Base.show(io::IO, sol::DynamicRISolution{T}) where {T}
    n = size(sol.Sigma_init, 1)
    spec = Any[
        "Horizon T_path"            sol.T_path;
        "State dimension n"         n;
        "Converged"                 "$(_yesno(sol.converged)) ($(sol.iterations) iter)";
        "Residual"                  _fmt(sol.residual);
        "Initial info flow (bits)"  _fmt(sol.capacity_bits_path[1]);
        "Terminal info flow (bits)" _fmt(sol.capacity_bits_path[end]);
        "Initial shadow cost ω₁"    _fmt(sol.omega_path[1]);
        "Terminal shadow cost ω_T"  _fmt(sol.omega_path[end]);
        "Signal rank (t=1 → t=T)"   "$(sol.signal_rank_path[1]) → $(sol.signal_rank_path[end])";
        "Precision"                 string(T);
    ]
    _pretty_table(io, spec;
        title = "Afrouzi–Yang (2021) Dynamic RI Transition Solution",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    return nothing
end

function report(io::IO, sol::DynamicRISolution{T}) where {T}
    show(io, sol)
    Tp = sol.T_path
    n = size(sol.Sigma_init, 1)

    t_idx = _select_horizons(Tp)
    traj = Matrix{Any}(undef, length(t_idx), 5)
    for (row, t) in enumerate(t_idx)
        traj[row, 1] = t
        traj[row, 2] = _fmt(sol.capacity_bits_path[t])
        traj[row, 3] = _fmt(sol.capacity_nats_path[t])
        traj[row, 4] = _fmt(sol.omega_path[t])
        traj[row, 5] = sol.signal_rank_path[t]
    end
    println(io)
    _pretty_table(io, traj;
        title = "Transition Path Summary",
        column_labels = ["t", "Info (bits)", "Info (nats)", "Shadow ω_t", "Rank r_s"],
        alignment = [:r, :r, :r, :r, :r],
    )

    if n <= 12
        println(io)
        _matrix_table(io, sol.Sigma_init, "Initial Prior Covariance Σ_{1|0}";
            row_labels=sol.state_names, col_labels=sol.state_names)
        println(io)
        _matrix_table(io, sol.Sigma_post_path[:, :, 1], "Initial Posterior Covariance Σ_{1|1}";
            row_labels=sol.state_names, col_labels=sol.state_names)
        println(io)
        _matrix_table(io, sol.Sigma_post_path[:, :, end], "Terminal Posterior Covariance Σ_{T|T}";
            row_labels=sol.state_names, col_labels=sol.state_names)
        r_term = size(sol.Y_terminal, 2)
        if r_term > 0
            sig_labels = ["s$(j)" for j in 1:r_term]
            println(io)
            _matrix_table(io, sol.Y_terminal, "Terminal Signal Loadings Y_terminal";
                row_labels=sol.state_names, col_labels=sig_labels)
        end
    end
    return nothing
end
report(sol::DynamicRISolution) = report(stdout, sol)
