# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Type definitions, constructors, LQG Separation Principle helpers, and display
methods for Pillar 8 macro Rational Inattention models (Sims 2003; Maćkowiak &
Wiederholt 2009, 2015; Afrouzi & Yang 2021; Miao, Wu & Young 2022).
"""

# =============================================================================
# Helper Conversion Utilities
# =============================================================================

@inline function _ri_eltype(x)
    x isa Real && return typeof(x)
    return eltype(x)
end

function _ri_to_square_mat(::Type{T}, A::Real) where {T<:AbstractFloat}
    return fill(T(A), 1, 1)
end

function _ri_to_square_mat(::Type{T}, A::AbstractVector{<:Real}) where {T<:AbstractFloat}
    length(A) == 1 || throw(ArgumentError(
        "A must be a square n×n matrix or scalar, got vector of length $(length(A))"))
    return fill(T(A[1]), 1, 1)
end

function _ri_to_square_mat(::Type{T}, A::AbstractMatrix{<:Real}) where {T<:AbstractFloat}
    return Matrix{T}(A)
end

function _ri_to_colmat(::Type{T}, X::Real) where {T<:AbstractFloat}
    return fill(T(X), 1, 1)
end

function _ri_to_colmat(::Type{T}, X::AbstractVector{<:Real}) where {T<:AbstractFloat}
    return reshape(Vector{T}(X), :, 1)
end

function _ri_to_colmat(::Type{T}, X::AbstractMatrix{<:Real}) where {T<:AbstractFloat}
    return Matrix{T}(X)
end

function _ri_to_names(names::Union{Nothing,AbstractVector}, prefix::String, count::Int, label::String)
    if names === nothing
        return ["$(prefix)$(i)" for i in 1:count]
    end
    length(names) == count || throw(ArgumentError(
        "$label must have length $count, got $(length(names))"))
    return String[string(s) for s in names]
end

function _ri_validate_sym_psd(::Type{T}, mat::Matrix{T}, label::String; strict_pd::Bool=false) where {T<:AbstractFloat}
    all(isfinite, mat) || throw(ArgumentError("$label contains non-finite values"))
    sym_tol = sqrt(eps(T)) * max(opnorm(mat, Inf), one(T))
    opnorm(mat - mat', Inf) <= sym_tol || throw(ArgumentError(
        "$label must be symmetric (asymmetry norm $(opnorm(mat - mat', Inf)) > $sym_tol)"))
    msym = _symmetrize(mat)
    min_ev = minimum(eigvals(Symmetric(msym)))
    psd_tol = sqrt(eps(T)) * max(opnorm(msym, Inf), one(T))
    if strict_pd
        min_ev > zero(T) || throw(ArgumentError(
            "$label must be positive definite (minimum eigenvalue $min_ev <= 0)"))
    else
        min_ev >= -psd_tol || throw(ArgumentError(
            "$label must be positive semidefinite (minimum eigenvalue $min_ev < -$psd_tol)"))
    end
    return msym
end

# =============================================================================
# RationalInattentionProblem <: AbstractStructuralModel
# =============================================================================

"""
    RationalInattentionProblem{T<:AbstractFloat} <: AbstractStructuralModel

Linear-quadratic-Gaussian (LQG) Rational Inattention problem in the sense of
Sims (2003) and Miao, Wu & Young (2022):

```math
x_t = A x_{t-1} + B_u u_{t-1} + B w_t, \\qquad w_t \\sim \\mathcal{N}(0, I_m)
```

supporting both quadratic tracking loss ``(u_t - H' x_t)' M (u_t - H' x_t)`` and
general LQG stage loss ``x_t' Q_x x_t + 2 x_t' N_{xu} u_t + u_t' R_u u_t`` under a
[`Shannon`](@ref) information channel (parameterized by either capacity ``\\kappa \\ge 0``,
including `0.0` and `Inf`, or marginal shadow cost ``\\omega \\ge 0`` in `units`
`:bits` or `:nats` with ``\\omega_{\\text{bit}} = \\omega_{\\text{nat}} \\ln 2``).

# Constructors
    RationalInattentionProblem(A, B, H; M=nothing, B_u=nothing,
                               Q_x=nothing, N_xu=nothing, R_u=nothing,
                               beta=1.0, capacity=nothing, omega=nothing,
                               channel=nothing, units=nothing,
                               state_names=nothing, action_names=nothing, shock_names=nothing)

    RationalInattentionProblem(A, B; Q_x, R_u, N_xu=nothing, B_u=nothing,
                               beta=1.0, capacity=nothing, omega=nothing,
                               channel=nothing, units=nothing,
                               state_names=nothing, action_names=nothing, shock_names=nothing)

# Fields
- `A::Matrix{T}`: `n × n` state transition matrix.
- `B::Matrix{T}`: `n × m` fundamental shock impact matrix.
- `H::Matrix{T}`: `n × d` tracking-target loading matrix (derived from `R_u` and `N_xu` in general LQG mode).
- `M::Matrix{T}`: `d × d` symmetric PSD quadratic tracking weight matrix.
- `B_u::Union{Nothing,Matrix{T}}`: optional `n × d` endogenous control-feedback matrix.
- `Q_x::Union{Nothing,Matrix{T}}`: optional `n × n` state stage-loss weight matrix in general LQG mode.
- `N_xu::Union{Nothing,Matrix{T}}`: optional `n × d` state-action cross-loss matrix in general LQG mode.
- `R_u::Union{Nothing,Matrix{T}}`: optional `d × d` positive-definite action stage-loss matrix in general LQG mode.
- `beta::T`: discount factor in `(0, 1]`.
- `capacity::Union{Nothing,T}`: Shannon capacity constraint ``\\kappa \\ge 0`` (or `nothing` when parameterized by `omega`).
- `omega::Union{Nothing,T}`: marginal shadow cost of information ``\\omega \\ge 0`` (or `nothing` when parameterized by `capacity`).
- `units::Symbol`: information units (`:bits` or `:nats`).
- `channel::Shannon{T,ShannonEntropy}`: canonical [`Shannon`](@ref) channel specification.
- `state_names::Vector{String}`: length-`n` state labels.
- `action_names::Vector{String}`: length-`d` action labels.
- `shock_names::Vector{String}`: length-`m` fundamental shock labels.

# Keyword Arguments
- `M::Union{Nothing,Real,AbstractMatrix{<:Real}}=nothing`: quadratic tracking weight matrix (defaults to `I_d`).
- `B_u::Union{Nothing,Real,AbstractVecOrMat{<:Real}}=nothing`: optional `n × d` control-to-state feedback matrix.
- `Q_x::Union{Nothing,Real,AbstractMatrix{<:Real}}=nothing`: optional `n × n` LQG state cost matrix (required in the `(A, B; Q_x, R_u)` constructor).
- `N_xu::Union{Nothing,Real,AbstractVecOrMat{<:Real}}=nothing`: optional `n × d` LQG state-action cross term.
- `R_u::Union{Nothing,Real,AbstractMatrix{<:Real}}=nothing`: optional `d × d` positive-definite LQG action cost matrix (required in the `(A, B; Q_x, R_u)` constructor).
- `beta::Real=1.0`: per-period discount factor in `(0, 1]`.
- `capacity::Union{Nothing,Real}=nothing`: Shannon capacity constraint (mutually exclusive with `omega` and `channel`).
- `omega::Union{Nothing,Real}=nothing`: marginal attention shadow cost (mutually exclusive with `capacity` and `channel`).
- `channel::Union{Nothing,Shannon}=nothing`: [`Shannon`](@ref) information structure specifying capacity or cost.
- `units::Union{Nothing,Symbol}=nothing`: `:bits` or `:nats` (`nothing` defaults to `:bits` with `capacity` and `:nats` with `omega`).
- `state_names::Union{Nothing,AbstractVector}=nothing`: optional custom state labels.
- `action_names::Union{Nothing,AbstractVector}=nothing`: optional custom action labels.
- `shock_names::Union{Nothing,AbstractVector}=nothing`: optional custom shock labels.
"""
struct RationalInattentionProblem{T<:AbstractFloat} <: AbstractStructuralModel
    A::Matrix{T}
    B::Matrix{T}
    H::Matrix{T}
    M::Matrix{T}
    B_u::Union{Nothing,Matrix{T}}
    Q_x::Union{Nothing,Matrix{T}}
    N_xu::Union{Nothing,Matrix{T}}
    R_u::Union{Nothing,Matrix{T}}
    beta::T
    capacity::Union{Nothing,T}
    omega::Union{Nothing,T}
    units::Symbol
    channel::Shannon{T,ShannonEntropy}
    state_names::Vector{String}
    action_names::Vector{String}
    shock_names::Vector{String}

    function RationalInattentionProblem{T}(
        A::Matrix{T},
        B::Matrix{T},
        H::Matrix{T},
        M::Matrix{T},
        B_u::Union{Nothing,Matrix{T}},
        Q_x::Union{Nothing,Matrix{T}},
        N_xu::Union{Nothing,Matrix{T}},
        R_u::Union{Nothing,Matrix{T}},
        beta::T,
        capacity::Union{Nothing,T},
        omega::Union{Nothing,T},
        units::Symbol,
        channel::Shannon{T,ShannonEntropy},
        state_names::Vector{String},
        action_names::Vector{String},
        shock_names::Vector{String},
    ) where {T<:AbstractFloat}
        n = size(A, 1)
        n >= 1 || throw(ArgumentError("State dimension n must be >= 1, got $n"))
        size(A, 2) == n || throw(ArgumentError(
            "A must be square n×n, got $(size(A))"))
        all(isfinite, A) || throw(ArgumentError("A contains non-finite values"))

        size(B, 1) == n || throw(ArgumentError(
            "B must have $n rows (matching A), got $(size(B))"))
        m = size(B, 2)
        m >= 1 || throw(ArgumentError("B must have at least 1 shock column, got $m"))
        all(isfinite, B) || throw(ArgumentError("B contains non-finite values"))

        size(H, 1) == n || throw(ArgumentError(
            "H must have $n rows (matching A), got $(size(H))"))
        d = size(H, 2)
        d >= 1 || throw(ArgumentError("H must have at least 1 action column, got $d"))
        all(isfinite, H) || throw(ArgumentError("H contains non-finite values"))

        size(M) == (d, d) || throw(ArgumentError(
            "M must be $d×$d (matching action dimension d), got $(size(M))"))
        M_sym = _ri_validate_sym_psd(T, M, "M")

        if B_u !== nothing
            size(B_u) == (n, d) || throw(ArgumentError(
                "B_u must be $n×$d (n×d), got $(size(B_u))"))
            all(isfinite, B_u) || throw(ArgumentError("B_u contains non-finite values"))
        end

        Q_sym = nothing
        N_mat = nothing
        R_sym = nothing
        if Q_x !== nothing || N_xu !== nothing || R_u !== nothing
            (Q_x !== nothing && R_u !== nothing) || throw(ArgumentError(
                "General LQG cost requires both `Q_x` and `R_u` (`N_xu` optional)."))
            size(Q_x) == (n, n) || throw(ArgumentError(
                "Q_x must be $n×$n (matching state dimension n), got $(size(Q_x))"))
            Q_sym = _ri_validate_sym_psd(T, Q_x, "Q_x")
            size(R_u) == (d, d) || throw(ArgumentError(
                "R_u must be $d×$d (matching action dimension d), got $(size(R_u))"))
            R_sym = _ri_validate_sym_psd(T, R_u, "R_u"; strict_pd=true)
            N_mat = N_xu === nothing ? zeros(T, n, d) : N_xu
            size(N_mat) == (n, d) || throw(ArgumentError(
                "N_xu must be $n×$d, got $(size(N_mat))"))
            all(isfinite, N_mat) || throw(ArgumentError("N_xu contains non-finite values"))
        end

        (isfinite(beta) && zero(T) < beta <= one(T)) || throw(ArgumentError(
            "beta must lie in (0, 1], got $beta"))

        (capacity === nothing) != (omega === nothing) || throw(ArgumentError(
            "Specify exactly one of `capacity` or `omega` (or `channel::Shannon`)"))
        if capacity !== nothing
            (!isnan(capacity) && capacity >= zero(T)) || throw(ArgumentError(
                "capacity must be non-negative (0.0 and Inf allowed), got $capacity"))
        end
        if omega !== nothing
            (!isnan(omega) && omega >= zero(T)) || throw(ArgumentError(
                "omega must be non-negative (0.0 and Inf allowed), got $omega"))
        end

        units in (:bits, :nats) || throw(ArgumentError(
            "units must be :bits or :nats, got :$units"))

        length(state_names) == n || throw(ArgumentError(
            "state_names must have length $n, got $(length(state_names))"))
        length(action_names) == d || throw(ArgumentError(
            "action_names must have length $d, got $(length(action_names))"))
        length(shock_names) == m || throw(ArgumentError(
            "shock_names must have length $m, got $(length(shock_names))"))

        return new{T}(
            A, B, H, M_sym, B_u, Q_sym, N_mat, R_sym, beta,
            capacity, omega, units, channel,
            state_names, action_names, shock_names,
        )
    end
end

function _ri_resolve_channel(::Type{T}, capacity, omega, channel, units) where {T<:AbstractFloat}
    if channel !== nothing
        (capacity === nothing && omega === nothing) || throw(ArgumentError(
            "Specify either `channel::Shannon` or `capacity`/`omega`, not both."))
        channel isa Shannon || throw(ArgumentError(
            "channel must be a Shannon information structure, got $(typeof(channel))"))
        cap_T = channel.capacity === nothing ? nothing : T(channel.capacity)
        om_T = channel.cost === nothing ? nothing : T(channel.cost)
        u_eff = units === nothing ? channel.units : units
        u_eff in (:bits, :nats) || throw(ArgumentError(
            "units must be :bits or :nats, got :$u_eff"))
        ch_T = Shannon{T,ShannonEntropy}(cap_T, om_T, u_eff, channel.noise,
                                         ShannonEntropy(), T(channel.rho_news))
        return cap_T, om_T, u_eff, ch_T
    end

    (capacity === nothing) != (omega === nothing) || throw(ArgumentError(
        "Specify exactly one of `capacity`, `omega`, or `channel` (mutually exclusive)"))

    u_eff = if units !== nothing
        units in (:bits, :nats) || throw(ArgumentError(
            "units must be :bits or :nats, got :$units"))
        units
    else
        omega !== nothing ? :nats : :bits
    end

    cap_T = capacity === nothing ? nothing : T(capacity)
    om_T = omega === nothing ? nothing : T(omega)
    if cap_T !== nothing && (isnan(cap_T) || cap_T < zero(T))
        throw(ArgumentError("capacity must be non-negative (0.0 and Inf allowed), got $capacity"))
    end
    if om_T !== nothing && (isnan(om_T) || om_T < zero(T))
        throw(ArgumentError("omega must be non-negative (0.0 and Inf allowed), got $omega"))
    end
    ch_T = Shannon{T,ShannonEntropy}(cap_T, om_T, u_eff, :common, ShannonEntropy(), T(0.8))
    return cap_T, om_T, u_eff, ch_T
end

function RationalInattentionProblem(
    A::Union{Real,AbstractVecOrMat{<:Real}},
    B::Union{Real,AbstractVecOrMat{<:Real}},
    H::Union{Real,AbstractVecOrMat{<:Real}};
    M::Union{Nothing,Real,AbstractMatrix{<:Real}}=nothing,
    B_u::Union{Nothing,Real,AbstractVecOrMat{<:Real}}=nothing,
    Q_x::Union{Nothing,Real,AbstractMatrix{<:Real}}=nothing,
    N_xu::Union{Nothing,Real,AbstractVecOrMat{<:Real}}=nothing,
    R_u::Union{Nothing,Real,AbstractMatrix{<:Real}}=nothing,
    beta::Real=1.0,
    capacity::Union{Nothing,Real}=nothing,
    omega::Union{Nothing,Real}=nothing,
    channel::Union{Nothing,Shannon}=nothing,
    units::Union{Nothing,Symbol}=nothing,
    state_names::Union{Nothing,AbstractVector}=nothing,
    action_names::Union{Nothing,AbstractVector}=nothing,
    shock_names::Union{Nothing,AbstractVector}=nothing,
)
    T = float(promote_type(
        _ri_eltype(A),
        _ri_eltype(B),
        _ri_eltype(H),
        M === nothing ? Bool : _ri_eltype(M),
        B_u === nothing ? Bool : _ri_eltype(B_u),
        Q_x === nothing ? Bool : _ri_eltype(Q_x),
        N_xu === nothing ? Bool : _ri_eltype(N_xu),
        R_u === nothing ? Bool : _ri_eltype(R_u),
    ))

    A_mat = _ri_to_square_mat(T, A)
    B_mat = _ri_to_colmat(T, B)
    H_mat = _ri_to_colmat(T, H)

    n = size(A_mat, 1)
    m = size(B_mat, 2)
    d = size(H_mat, 2)

    M_mat = if M === nothing
        Matrix{T}(I, d, d)
    elseif M isa Real
        d == 1 || throw(ArgumentError(
            "Scalar M requires d = 1 action dimension, got d = $d"))
        fill(T(M), 1, 1)
    else
        Matrix{T}(M)
    end

    Bu_mat = B_u === nothing ? nothing : _ri_to_colmat(T, B_u)
    Q_mat = Q_x === nothing ? nothing : _ri_to_square_mat(T, Q_x)
    R_mat = if R_u === nothing
        nothing
    elseif R_u isa Real
        d == 1 || throw(ArgumentError(
            "Scalar R_u requires d = 1 action dimension, got d = $d"))
        fill(T(R_u), 1, 1)
    else
        Matrix{T}(R_u)
    end
    N_mat = N_xu === nothing ? (Q_mat === nothing ? nothing : zeros(T, n, d)) :
            _ri_to_colmat(T, N_xu)

    beta_T = T(beta)
    cap_T, om_T, u_eff, ch_T = _ri_resolve_channel(T, capacity, omega, channel, units)

    s_names = _ri_to_names(state_names, "x", n, "state_names")
    a_names = _ri_to_names(action_names, "u", d, "action_names")
    w_names = _ri_to_names(shock_names, "w", m, "shock_names")

    return RationalInattentionProblem{T}(
        A_mat, B_mat, H_mat, M_mat, Bu_mat, Q_mat, N_mat, R_mat, beta_T,
        cap_T, om_T, u_eff, ch_T, s_names, a_names, w_names,
    )
end

# General LQG (Q_x, N_xu, R_u) constructor without requiring H
function RationalInattentionProblem(
    A::Union{Real,AbstractVecOrMat{<:Real}},
    B::Union{Real,AbstractVecOrMat{<:Real}};
    Q_x::Union{Real,AbstractMatrix{<:Real}},
    R_u::Union{Real,AbstractMatrix{<:Real}},
    N_xu::Union{Nothing,Real,AbstractVecOrMat{<:Real}}=nothing,
    B_u::Union{Nothing,Real,AbstractVecOrMat{<:Real}}=nothing,
    beta::Real=1.0,
    capacity::Union{Nothing,Real}=nothing,
    omega::Union{Nothing,Real}=nothing,
    channel::Union{Nothing,Shannon}=nothing,
    units::Union{Nothing,Symbol}=nothing,
    state_names::Union{Nothing,AbstractVector}=nothing,
    action_names::Union{Nothing,AbstractVector}=nothing,
    shock_names::Union{Nothing,AbstractVector}=nothing,
)
    T = float(promote_type(
        _ri_eltype(A),
        _ri_eltype(B),
        _ri_eltype(Q_x),
        _ri_eltype(R_u),
        N_xu === nothing ? Bool : _ri_eltype(N_xu),
        B_u === nothing ? Bool : _ri_eltype(B_u),
    ))
    A_mat = _ri_to_square_mat(T, A)
    n = size(A_mat, 1)
    R_mat = R_u isa Real ? fill(T(R_u), 1, 1) : Matrix{T}(R_u)
    d = size(R_mat, 1)
    N_mat = N_xu === nothing ? zeros(T, n, d) : _ri_to_colmat(T, N_xu)
    H_derived = all(iszero, N_mat) ? zeros(T, n, d) : Matrix{T}(-(R_mat \ N_mat')')
    return RationalInattentionProblem(
        A, B, H_derived;
        M=R_mat, B_u=B_u, Q_x=Q_x, N_xu=N_mat, R_u=R_u,
        beta=beta, capacity=capacity, omega=omega, channel=channel, units=units,
        state_names=state_names, action_names=action_names, shock_names=shock_names,
    )
end

# Canonical problem precision promoter (single shared copy across Pillar 8)
function _promote_ri_problem(::Type{TW}, prob::RationalInattentionProblem{T}) where {TW<:AbstractFloat, T<:AbstractFloat}
    TW === T && return prob
    cap_w = prob.capacity === nothing ? nothing : TW(prob.capacity)
    om_w = prob.omega === nothing ? nothing : TW(prob.omega)
    ch_w = Shannon{TW,ShannonEntropy}(
        cap_w, om_w, prob.units, prob.channel.noise, ShannonEntropy(), TW(prob.channel.rho_news))
    return RationalInattentionProblem{TW}(
        Matrix{TW}(prob.A),
        Matrix{TW}(prob.B),
        Matrix{TW}(prob.H),
        Matrix{TW}(prob.M),
        prob.B_u === nothing ? nothing : Matrix{TW}(prob.B_u),
        prob.Q_x === nothing ? nothing : Matrix{TW}(prob.Q_x),
        prob.N_xu === nothing ? nothing : Matrix{TW}(prob.N_xu),
        prob.R_u === nothing ? nothing : Matrix{TW}(prob.R_u),
        TW(prob.beta),
        cap_w, om_w, prob.units, ch_w,
        copy(prob.state_names),
        copy(prob.action_names),
        copy(prob.shock_names),
    )
end

# Canonical LQG Separation Principle extractor (Miao, Wu & Young 2022, Theorem 1)
function _ri_effective_lqg(::Type{TW}, prob::RationalInattentionProblem) where {TW<:AbstractFloat}
    A = Matrix{TW}(prob.A)
    B = Matrix{TW}(prob.B)
    H = Matrix{TW}(prob.H)
    M = Matrix{TW}(prob.M)
    Bu = prob.B_u === nothing ? nothing : Matrix{TW}(prob.B_u)
    beta = TW(prob.beta)
    Q = _symmetrize(B * B')
    n = size(A, 1)

    if prob.Q_x !== nothing
        Q_x = Matrix{TW}(prob.Q_x)
        N_xu = Matrix{TW}(prob.N_xu)
        R_u = Matrix{TW}(prob.R_u)
        if Bu !== nothing
            P_dare, F_lqr, M_eff = _solve_control_dare(A, Bu, Q_x, N_xu, R_u, beta)
            Obase = _symmetrize(F_lqr' * M_eff * F_lqr)
            A_cl = A + Bu * F_lqr
            return (A=A, B=B, B_u=Bu, Q=Q, Obase=Obase, F_policy=F_lqr,
                    M_eff=M_eff, P_dare=P_dare, A_cl=A_cl, beta=beta)
        else
            F_lqr = -(R_u \ N_xu')
            Obase = _symmetrize(F_lqr' * R_u * F_lqr)
            return (A=A, B=B, B_u=nothing, Q=Q, Obase=Obase, F_policy=Matrix{TW}(F_lqr),
                    M_eff=R_u, P_dare=Q_x, A_cl=A, beta=beta)
        end
    end

    # Tracking form (u_t - H' x_t)' M (u_t - H' x_t)
    if Bu === nothing
        F_pol = Matrix{TW}(H')
        Obase = _symmetrize(H * M * H')
        return (A=A, B=B, B_u=nothing, Q=Q, Obase=Obase, F_policy=F_pol,
                M_eff=M, P_dare=zeros(TW, n, n), A_cl=A, beta=beta)
    end

    # Tracking with control feedback B_u !== nothing:
    # Check if P = 0 (F = H') is already closed-loop stabilizing; otherwise solve the control DARE.
    A_track = A + Bu * Matrix{TW}(H')
    rho_track = maximum(abs, eigvals(A_track); init=zero(TW))
    if rho_track < one(TW)
        F_pol = Matrix{TW}(H')
        Obase = _symmetrize(H * M * H')
        return (A=A, B=B, B_u=Bu, Q=Q, Obase=Obase, F_policy=F_pol,
                M_eff=M, P_dare=zeros(TW, n, n), A_cl=A_track, beta=beta)
    end

    Q_tr = _symmetrize(H * M * H')
    N_tr = -(H * M)
    P_dare, F_lqr, M_eff = _solve_control_dare(A, Bu, Q_tr, N_tr, M, beta)
    Obase = _symmetrize(F_lqr' * M_eff * F_lqr)
    A_cl = A + Bu * F_lqr
    return (A=A, B=B, B_u=Bu, Q=Q, Obase=Obase, F_policy=F_lqr,
            M_eff=M_eff, P_dare=P_dare, A_cl=A_cl, beta=beta)
end

# =============================================================================
# SimsKalmanSolution <: AbstractStructuralSolution
# =============================================================================

"""
    SimsKalmanSolution{T<:AbstractFloat} <: AbstractStructuralSolution

Solution of a steady-state LQG Rational Inattention Kalman filter problem
(Sims 2003; Afrouzi & Yang 2021; Miao, Wu & Young 2022).

# Fields
- `problem::RationalInattentionProblem{T}`: source rational-inattention problem.
- `Sigma_prior::Matrix{T}`: steady-state prior state error covariance ``\\Sigma_{-1}``.
- `Sigma_post::Matrix{T}`: steady-state posterior state error covariance ``\\Sigma``.
- `Omega_benefit::Matrix{T}`: marginal value matrix of reducing state uncertainty.
- `omega::T`: equilibrium marginal shadow cost of information per nat.
- `capacity_bits::T`: equilibrium mutual information flow in bits.
- `capacity_nats::T`: equilibrium mutual information flow in nats.
- `signal_rank::Int`: effective rank (number of active dimensions) of the optimal endogenous signal.
- `Y_signal::Matrix{T}`: `n × signal_rank` optimal signal loading matrix.
- `Sigma_psi::Matrix{T}`: `signal_rank × signal_rank` endogenous signal-noise covariance.
- `K_gain::Matrix{T}`: `n × signal_rank` steady-state Kalman gain matrix.
- `F_policy::Matrix{T}`: `d × n` certainty-equivalent linear action policy matrix.
- `expected_loss::T`: steady-state expected quadratic tracking/LQG loss.
- `converged::Bool`: whether the solver met `tol` within `max_iter`.
- `iterations::Int`: number of solver iterations performed.
- `method::Symbol`: solver algorithm used (`:water_filling` or `:logdet_barrier`).
"""
struct SimsKalmanSolution{T<:AbstractFloat} <: AbstractStructuralSolution
    problem::RationalInattentionProblem{T}
    Sigma_prior::Matrix{T}
    Sigma_post::Matrix{T}
    Omega_benefit::Matrix{T}
    omega::T
    capacity_bits::T
    capacity_nats::T
    signal_rank::Int
    Y_signal::Matrix{T}
    Sigma_psi::Matrix{T}
    K_gain::Matrix{T}
    F_policy::Matrix{T}
    expected_loss::T
    converged::Bool
    iterations::Int
    method::Symbol
end

# =============================================================================
# DynamicRISolution <: AbstractTransition
# =============================================================================

"""
    DynamicRISolution{T<:AbstractFloat} <: AbstractTransition

Transition path solution for a dynamic LQG Rational Inattention problem
(Afrouzi & Yang 2021, §2–3) initialized at ``\\Sigma_{1|0} = \\Sigma_{\\text{init}}``
and anchored at the terminal regime's steady state ``\\Xi_{T_{\\text{path}}+1} = \\Xi_{ss}``.

Retains the source `problem` and full per-period signal representations
`(Y_path, K_path, Sigma_psi_path)` alongside `K_gain_path` to support
[`simulate`](@ref) along the transition path.

# Fields
- `problem::RationalInattentionProblem{T}`: source rational-inattention problem.
- `Sigma_prior_path::Array{T,3}`: `n × n × T_path` sequence of prior error covariances.
- `Sigma_post_path::Array{T,3}`: `n × n × T_path` sequence of posterior error covariances.
- `Xi_path::Array{T,3}`: `n × n × T_path` sequence of continuation marginal-benefit matrices.
- `K_gain_path::Array{T,3}`: `n × n × T_path` sequence of effective Kalman update operators `K_t Y_t'`.
- `Y_path::Vector{Matrix{T}}`: per-period optimal signal loading matrices `Y_t`.
- `K_path::Vector{Matrix{T}}`: per-period Kalman gain matrices `K_t`.
- `Sigma_psi_path::Vector{Matrix{T}}`: per-period endogenous signal-noise covariances.
- `Y_terminal::Matrix{T}`: terminal steady-state signal loading matrix.
- `Sigma_psi_terminal::Matrix{T}`: terminal steady-state signal-noise covariance.
- `omega_path::Vector{T}`: length-`T_path` sequence of shadow costs per nat.
- `capacity_bits_path::Vector{T}`: length-`T_path` sequence of information flows in bits.
- `capacity_nats_path::Vector{T}`: length-`T_path` sequence of information flows in nats.
- `signal_rank_path::Vector{Int}`: length-`T_path` sequence of active signal ranks.
- `Sigma_init::Matrix{T}`: initial `n × n` prior error covariance ``\\Sigma_{1|0}``.
- `T_path::Int`: number of transition periods.
- `converged::Bool`: whether the forward-backward path iteration converged.
- `iterations::Int`: number of transition solver iterations performed.
- `residual::T`: final sup-norm fixed-point residual along the transition path.
- `state_names::Vector{String}`: state variable labels.
- `action_names::Vector{String}`: action variable labels.
- `shock_names::Vector{String}`: fundamental shock labels.
"""
struct DynamicRISolution{T<:AbstractFloat} <: AbstractTransition
    problem::RationalInattentionProblem{T}
    Sigma_prior_path::Array{T,3}
    Sigma_post_path::Array{T,3}
    Xi_path::Array{T,3}
    K_gain_path::Array{T,3}
    Y_path::Vector{Matrix{T}}
    K_path::Vector{Matrix{T}}
    Sigma_psi_path::Vector{Matrix{T}}
    Y_terminal::Matrix{T}
    Sigma_psi_terminal::Matrix{T}
    omega_path::Vector{T}
    capacity_bits_path::Vector{T}
    capacity_nats_path::Vector{T}
    signal_rank_path::Vector{Int}
    Sigma_init::Matrix{T}
    T_path::Int
    converged::Bool
    iterations::Int
    residual::T
    state_names::Vector{String}
    action_names::Vector{String}
    shock_names::Vector{String}
end

# =============================================================================
# MultiBlockRIProblem & MultiBlockRISolution (K >= 2, Multi-Shock)
# =============================================================================

"""
    MultiBlockRIProblem{T<:AbstractFloat} <: AbstractStructuralModel

General ``K``-block (``K \\ge 2``), multi-shock Rational Inattention attention
allocation problem (Maćkowiak & Wiederholt 2009, 2015) with shared [`Shannon`](@ref)
capacity or shadow cost and per-block strategic complementarities ``r_k \\in [0, 1)``.

# Fields
- `block_names::Vector{Symbol}`: unique identifiers for each of the `K` attention blocks.
- `blocks::Vector{RationalInattentionProblem{T}}`: per-block scalar-action RI tracking problems.
- `channel::Shannon{T,ShannonEntropy}`: shared [`Shannon`](@ref) capacity or shadow-cost channel.
- `strategic_complementarities::Vector{T}`: length-`K` vector of strategic complementarities ``r_k \\in [0, 1)``.
- `horizon::Int`: impulse-response truncation horizon for GE price feedback.
- `units::Symbol`: information units (`:bits` or `:nats`).
"""
struct MultiBlockRIProblem{T<:AbstractFloat} <: AbstractStructuralModel
    block_names::Vector{Symbol}
    blocks::Vector{RationalInattentionProblem{T}}
    channel::Shannon{T,ShannonEntropy}
    strategic_complementarities::Vector{T}
    horizon::Int
    units::Symbol

    function MultiBlockRIProblem{T}(
        block_names::Vector{Symbol},
        blocks::Vector{RationalInattentionProblem{T}},
        channel::Shannon{T,ShannonEntropy},
        strategic_complementarities::Vector{T},
        horizon::Int,
        units::Symbol,
    ) where {T<:AbstractFloat}
        K = length(blocks)
        K >= 2 || throw(ArgumentError(
            "MultiBlockRIProblem requires at least 2 blocks, got $K"))
        length(block_names) == K || throw(ArgumentError(
            "block_names must have length $K, got $(length(block_names))"))
        length(unique(block_names)) == K || throw(ArgumentError(
            "block_names must be unique, got $block_names"))
        length(strategic_complementarities) == K || throw(ArgumentError(
            "strategic_complementarities must have length $K, got $(length(strategic_complementarities))"))
        all(r -> isfinite(r) && zero(T) <= r < one(T), strategic_complementarities) ||
            throw(ArgumentError(
                "All strategic_complementarities must satisfy 0 <= r < 1, got $strategic_complementarities"))
        horizon >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))
        units in (:bits, :nats) || throw(ArgumentError("units must be :bits or :nats, got :$units"))
        for (k, b) in enumerate(blocks)
            size(b.H, 2) == 1 || throw(ArgumentError(
                "Block $(block_names[k]) must have scalar tracking action (size(H, 2) == 1), got $(size(b.H, 2))"))
            b.B_u === nothing || throw(ArgumentError(
                "Block $(block_names[k]) in MultiBlockRIProblem cannot have endogenous feedback B_u !== nothing"))
        end
        return new{T}(block_names, blocks, channel, strategic_complementarities, horizon, units)
    end
end

"""
    MultiBlockRISolution{T<:AbstractFloat} <: AbstractStructuralSolution

Equilibrium solution to a ``K``-block (``K \\ge 2``), multi-shock
[`MultiBlockRIProblem`](@ref) (Maćkowiak & Wiederholt 2009, 2015).

Stores full per-block multi-shock price and output IRFs (`horizon × m_k`),
equilibrium per-block Shannon capacities, common shadow cost `omega`, and
converged [`SimsKalmanSolution`](@ref)s for every block. Supports
[`to_state_space`](@ref), [`to_abcd`](@ref),
[`irf`](@ref), [`fevd`](@ref), [`simulate`](@ref), and [`implied_cg_slope`](@ref).

Also accessible under the compatibility alias `MWAttentionResult`.

# Fields
- `problem::MultiBlockRIProblem{T}`: source multi-block RI problem.
- `block_names::Vector{Symbol}`: ordered names of the `K` blocks.
- `block_capacities::Vector{T}`: equilibrium Shannon capacity allocated to each block in `units`.
- `total_kappa::T`: total Shannon capacity used across all blocks.
- `omega::T`: common equilibrium shadow cost of attention per nat.
- `strategic_complementarities::Vector{T}`: per-block strategic complementarity parameters.
- `units::Symbol`: information units (`:bits` or `:nats`).
- `price_irfs::Vector{Matrix{T}}`: per-block equilibrium price IRF matrices (`horizon × m_k`).
- `output_irfs::Vector{Matrix{T}}`: per-block real output IRF matrices (`horizon × m_k`).
- `block_solutions::Vector{SimsKalmanSolution{T}}`: converged per-block steady-state RI Kalman solutions.
- `converged::Bool`: whether the outer attention-allocation and GE fixed point converged.
- `iterations::Int`: number of outer fixed-point iterations performed.
"""
struct MultiBlockRISolution{T<:AbstractFloat} <: AbstractStructuralSolution
    problem::MultiBlockRIProblem{T}
    block_names::Vector{Symbol}
    block_capacities::Vector{T}
    total_kappa::T
    omega::T
    strategic_complementarities::Vector{T}
    units::Symbol
    price_irfs::Vector{Matrix{T}}
    output_irfs::Vector{Matrix{T}}
    block_solutions::Vector{SimsKalmanSolution{T}}
    converged::Bool
    iterations::Int
end

"""
    MWAttentionResult{T<:AbstractFloat}

Type alias for [`MultiBlockRISolution`](@ref), storing per-block multi-shock
price and output impulse responses, equilibrium Shannon capacities, shadow
information cost `omega`, and converged block Kalman solutions.

# See Also
[`MultiBlockRISolution`](@ref), [`MultiBlockRIProblem`](@ref), [`solve_mw_attention`](@ref)
"""
const MWAttentionResult = MultiBlockRISolution

function Base.getproperty(r::MultiBlockRISolution, s::Symbol)
    if s === :kappa_agg
        return getfield(r, :block_capacities)[1]
    elseif s === :kappa_idio
        caps = getfield(r, :block_capacities)
        return length(caps) >= 2 ? caps[2] : zero(eltype(caps))
    elseif s === :strategic_complementarity
        return getfield(r, :strategic_complementarities)[1]
    elseif s === :agg_price_irf
        return vec(getfield(r, :price_irfs)[1][:, 1])
    elseif s === :idio_price_irf
        pirfs = getfield(r, :price_irfs)
        return length(pirfs) >= 2 ? vec(pirfs[2][:, 1]) : eltype(pirfs[1])[]
    elseif s === :real_output_irf
        return vec(getfield(r, :output_irfs)[1][:, 1])
    elseif s === :agg_solution
        return getfield(r, :block_solutions)[1]
    elseif s === :idio_solution
        return getfield(r, :block_solutions)[2]
    end
    return getfield(r, s)
end

Base.propertynames(::MultiBlockRISolution, private::Bool=false) = (
    fieldnames(MultiBlockRISolution)...,
    :kappa_agg, :kappa_idio, :strategic_complementarity,
    :agg_price_irf, :idio_price_irf, :real_output_irf,
    :agg_solution, :idio_solution,
)

# =============================================================================
# Display & Reporting
# =============================================================================

function Base.show(io::IO, prob::RationalInattentionProblem{T}) where {T}
    n, m = size(prob.B)
    d = size(prob.H, 2)
    mode_label = prob.capacity !== nothing ? "Capacity κ" : "Marginal cost ω"
    mode_val = prob.capacity !== nothing ?
        "$(_fmt(prob.capacity)) $(prob.units)" :
        "$(_fmt(prob.omega)) / $(prob.units === :bits ? "bit" : "nat")"
    bu_str = prob.B_u === nothing ? "None" : "$(size(prob.B_u, 1))×$(size(prob.B_u, 2))"
    cost_str = prob.Q_x === nothing ? "Tracking (H, M)" : "General LQG (Q_x, N_xu, R_u)"
    spec = Any[
        "State dimension n"    n;
        "Shock dimension m"    m;
        "Action dimension d"   d;
        "Cost structure"       cost_str;
        "Discount factor β"    _fmt(prob.beta);
        mode_label             mode_val;
        "Control feedback B_u" bu_str;
        "Precision"            string(T);
    ]
    _pretty_table(io, spec;
        title = "Rational Inattention Problem (LQG)",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    return nothing
end

function report(io::IO, prob::RationalInattentionProblem{T}) where {T}
    show(io, prob)
    n = size(prob.A, 1)
    d = size(prob.H, 2)
    if n <= 12
        println(io)
        _matrix_table(io, prob.A, "State Transition A";
            row_labels=prob.state_names, col_labels=prob.state_names)
    end
    if n <= 12 && d <= 12
        println(io)
        _matrix_table(io, Matrix{T}(prob.H'), "Target Action Loading H'";
            row_labels=prob.action_names, col_labels=prob.state_names)
    end
    return nothing
end
report(prob::RationalInattentionProblem) = report(stdout, prob)

function Base.show(io::IO, sol::SimsKalmanSolution{T}) where {T}
    n = size(sol.Sigma_prior, 1)
    method_str = sol.method === :water_filling ? "Water-filling" : "Log-det barrier"
    spec = Any[
        "Solver method"        method_str;
        "Converged"            "$(_yesno(sol.converged)) ($(sol.iterations) iter)";
        "Shadow cost ω (/nat)" _fmt(sol.omega);
        "Mutual info (bits)"   _fmt(sol.capacity_bits);
        "Mutual info (nats)"   _fmt(sol.capacity_nats);
        "Signal rank r_s"      "$(sol.signal_rank) / $(n)";
        "Expected loss"        _fmt(sol.expected_loss);
    ]
    _pretty_table(io, spec;
        title = "Sims (2003) Rational Inattention Kalman Solution",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    return nothing
end

function report(io::IO, sol::SimsKalmanSolution{T}) where {T}
    show(io, sol)
    prob = sol.problem
    n = size(sol.Sigma_prior, 1)
    d = size(sol.F_policy, 1)
    if n <= 12
        println(io)
        _matrix_table(io, sol.Sigma_prior, "Prior Covariance Σ_{t|t-1}";
            row_labels=prob.state_names, col_labels=prob.state_names)
        println(io)
        _matrix_table(io, sol.Sigma_post, "Posterior Covariance Σ_{t|t}";
            row_labels=prob.state_names, col_labels=prob.state_names)
    end
    if sol.signal_rank > 0 && n <= 12
        sig_labels = ["s$(j)" for j in 1:sol.signal_rank]
        println(io)
        _matrix_table(io, sol.Y_signal, "Endogenous Signal Loadings Y_signal";
            row_labels=prob.state_names, col_labels=sig_labels)
        println(io)
        _matrix_table(io, sol.K_gain, "Sims Kalman Gain K_gain";
            row_labels=prob.state_names, col_labels=sig_labels)
        noise_vars = diag(sol.Sigma_psi)
        noise_tbl = Matrix{Any}(undef, sol.signal_rank, 2)
        for j in 1:sol.signal_rank
            noise_tbl[j, 1] = sig_labels[j]
            noise_tbl[j, 2] = _fmt(noise_vars[j])
        end
        println(io)
        _pretty_table(io, noise_tbl;
            title = "Signal Noise Variances diag(Σ_ψ)",
            column_labels = ["Signal", "Variance"],
            alignment = [:l, :r],
        )
    end
    if n <= 12 && d <= 12
        println(io)
        _matrix_table(io, sol.F_policy, "Policy Rule F_policy (u_t = F * x̂_{t|t})";
            row_labels=prob.action_names, col_labels=prob.state_names)
    end
    return nothing
end
report(sol::SimsKalmanSolution) = report(stdout, sol)

function Base.show(io::IO, prob::MultiBlockRIProblem{T}) where {T}
    K = length(prob.blocks)
    ch = prob.channel
    mode_label = ch.capacity !== nothing ? "Total capacity κ" : "Common shadow cost ω"
    mode_val = ch.capacity !== nothing ?
        "$(_fmt(ch.capacity)) $(prob.units)" :
        "$(_fmt(ch.cost)) / $(prob.units === :bits ? "bit" : "nat")"
    spec = Any[
        "Blocks (K)"           "$K ($(join(string.(prob.block_names), ", ")))";
        mode_label             mode_val;
        "Complementarities r"  join([_fmt(r; digits=2) for r in prob.strategic_complementarities], ", ");
        "Horizon"              prob.horizon;
        "Precision"            string(T);
    ]
    _pretty_table(io, spec;
        title = "Multi-Block Rational Inattention Problem",
        column_labels = ["", ""],
        alignment = [:l, :r],
    )
    return nothing
end

report(io::IO, prob::MultiBlockRIProblem) = (show(io, prob); nothing)
report(prob::MultiBlockRIProblem) = report(stdout, prob)
