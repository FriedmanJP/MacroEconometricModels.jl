# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Observation equation builder and DSGE-specific Kalman filter for Bayesian estimation.

Provides:
- `_build_observation_equation` — maps observables to state space selection matrices
- `_build_state_space` — constructs `DSGEStateSpace` from `DSGESolution` + observation eq
- `_build_nonlinear_state_space` — constructs `NonlinearStateSpace` from `PerturbationSolution`
- `_kalman_loglikelihood` — prediction error decomposition log-likelihood (performance-critical)

References:
- Hamilton, J. D. (1994). Time Series Analysis. Princeton University Press. Ch. 13.
- Herbst, E. & Schorfheide, F. (2015). Bayesian Estimation of DSGE Models. Princeton University Press.
"""


# =============================================================================
# Observation equation builder
# =============================================================================

"""
    _build_observation_equation(spec::_CompiledSpec{T}, observables::Vector{Symbol},
                                 measurement_error) where {T}

Build the observation equation matrices (Z, d, H) mapping state variables to observables.

The observation equation is: `y_t = Z * x_t + d + v_t`, where `v_t ~ N(0, H)`.

# Arguments
- `spec` — DSGE model specification
- `observables` — symbols identifying which endogenous variables are observed
- `measurement_error` — vector of measurement error standard deviations, or `nothing`
  for zero measurement error (the model-implied covariance is used; requires
  `n_obs ≤ n_shocks`, else a `StochasticSingularityError` is thrown)

# Returns
- `Z::Matrix{T}` — n_obs x n_states selection matrix (ones at observable positions)
- `d::Vector{T}` — n_obs steady-state intercept at observable indices
- `H::Matrix{T}` — n_obs x n_obs measurement error covariance
"""
function _build_observation_equation(spec::_CompiledSpec{T}, observables::Vector{Symbol},
                                      measurement_error) where {T<:AbstractFloat}
    n_states = spec.n_endog
    n_obs = length(observables)
    n_obs == 0 && throw(ArgumentError("observables must be non-empty"))

    # Find indices of observables in spec.endog
    obs_indices = Int[]
    for obs in observables
        idx = findfirst(==(obs), spec.endog)
        idx === nothing && throw(ArgumentError(
            "Observable :$obs not found in model endogenous variables: $(spec.endog)"))
        push!(obs_indices, idx)
    end

    # Build Z: selection matrix with 1s at observable positions
    Z = zeros(T, n_obs, n_states)
    for (i, j) in enumerate(obs_indices)
        Z[i, j] = one(T)
    end

    # d: steady-state values at observable indices (zeros if not yet computed)
    if isempty(spec.steady_state)
        d = zeros(T, n_obs)
    else
        d = T[spec.steady_state[j] for j in obs_indices]
    end

    # H: measurement error covariance. Default is ZERO (use the model covariance); a
    # nonzero default would mask stochastic singularity when n_obs > n_shocks.
    if measurement_error === nothing
        H = zeros(T, n_obs, n_obs)
        n_shocks = spec.n_exog
        if n_obs > n_shocks
            throw(StochasticSingularityError(
                "$n_obs observables exceed $n_shocks structural shocks; the model-implied " *
                "observation covariance is singular and the likelihood is ill-defined. " *
                "Add measurement error (measurement_error=:auto or a vector of SDs) or " *
                "reduce the number of observables."))
        end
    else
        me = Vector{T}(measurement_error)
        length(me) == n_obs || throw(ArgumentError(
            "measurement_error length ($(length(me))) must match observables ($n_obs)"))
        H = diagm(me .^ 2)
    end

    return Z, d, H
end

# =============================================================================
# State space constructors
# =============================================================================

"""
    _build_state_space(sol::DSGESolution{T}, Z::Matrix{T}, d::Vector{T},
                        H::Matrix{T}) where {T}

Construct a `DSGEStateSpace{T}` from a linear DSGE solution and observation equation matrices.

Shock covariance Q defaults to identity (unit-variance structural shocks).
"""
function _build_state_space(sol::DSGESolution{T}, Z::Matrix{T}, d::Vector{T},
                             H::Matrix{T};
                             Q::Union{Nothing,AbstractMatrix{T}}=nothing) where {T<:AbstractFloat}
    n_shocks = size(sol.impact, 2)
    Q_mat = Q === nothing ? Matrix{T}(I, n_shocks, n_shocks) : Matrix{T}(Q)
    size(Q_mat) == (n_shocks, n_shocks) || throw(DimensionMismatch(
        "_build_state_space: Q must be $(n_shocks)×$(n_shocks), got $(size(Q_mat))."))
    DSGEStateSpace{T}(sol.G1, sol.impact, Z, d, H, Q_mat)
end

"""
    _build_nonlinear_state_space(sol::PerturbationSolution{T}, Z::Matrix{T},
                                  d::Vector{T}, H::Matrix{T}) where {T}

Construct a `NonlinearStateSpace{T}` from a higher-order perturbation solution and
observation equation matrices. Passes all coefficient matrices (1st/2nd/3rd order)
through to the NonlinearStateSpace constructor.
"""
function _build_nonlinear_state_space(sol::PerturbationSolution{T}, Z::Matrix{T},
                                       d::Vector{T}, H::Matrix{T}) where {T<:AbstractFloat}
    NonlinearStateSpace{T}(
        sol.hx, sol.gx, sol.eta, sol.steady_state,
        sol.state_indices, sol.control_indices, sol.order,
        sol.hxx, sol.gxx, sol.hσσ, sol.gσσ,
        sol.hxxx, sol.gxxx, sol.hσσx, sol.gσσx, sol.hσσσ, sol.gσσσ,
        Z, d, H
    )
end

"""
    _build_projection_state_space(sol::ProjectionSolution, Z, d, H)

Build a `ProjectionStateSpace` from a projection/PFI solution.
Computes the impact matrix once from the linearized solution and
pre-computes scaling constants for the Chebyshev domain.
"""
function _build_projection_state_space(sol::ProjectionSolution{T}, Z::Matrix{T},
                                        d::Vector{T}, H::Matrix{T}) where {T<:AbstractFloat}
    # Reuse cached companion-QZ first-order shock-impact matrix from ProjectionSolution
    impact = Matrix{T}(sol.impact)

    # Pre-compute scaling constants: z_i = x_i * scale_i + shift_i
    nx = length(sol.state_indices)
    scale_vec = Vector{T}(undef, nx)
    shift_vec = Vector{T}(undef, nx)
    for i in 1:nx
        a = sol.state_bounds[i, 1]; b = sol.state_bounds[i, 2]
        scale_vec[i] = T(2) / (b - a)
        shift_vec[i] = -(a + b) / (b - a)
    end

    ProjectionStateSpace{T}(sol.coefficients, sol.multi_indices,
                              maximum(sol.multi_indices),
                              sol.steady_state, sol.state_indices,
                              sol.control_indices, impact, sol.state_bounds,
                              scale_vec, shift_vec, Z, d, H)
end

# =============================================================================
# Lock-free pure-Julia small-matrix kernels for multi-threaded Kalman (#947)
# =============================================================================
# Avoids OpenBLAS `USE_LOCKING` mutex serialization on small n×n (≤16) matrices
# when called concurrently inside `Threads.@threads` / `_parallel_for_worksteal`.

const _KALMAN_SMALL_DIM = 16

@inline function _small_mul!(C::Matrix{T}, A::Matrix{T}, B::Matrix{T}) where {T<:Real}
    m, k_dim = size(A)
    n = size(B, 2)
    fill!(C, zero(T))
    @inbounds for j in 1:n, k in 1:k_dim
        bkj = B[k, j]
        @simd for i in 1:m
            C[i, j] += A[i, k] * bkj
        end
    end
    return C
end

@inline function _small_mul_Bt!(C::Matrix{T}, A::Matrix{T}, B::Matrix{T}) where {T<:Real}
    m, k_dim = size(A)
    n = size(B, 1)
    fill!(C, zero(T))
    @inbounds for j in 1:n, k in 1:k_dim
        bjk = B[j, k]
        @simd for i in 1:m
            C[i, j] += A[i, k] * bjk
        end
    end
    return C
end

@inline function _small_mul_vec!(y::Vector{T}, A::Matrix{T}, x::Vector{T}) where {T<:Real}
    m, n = size(A)
    fill!(y, zero(T))
    @inbounds for j in 1:n
        xj = x[j]
        @simd for i in 1:m
            y[i] += A[i, j] * xj
        end
    end
    return y
end

@inline function _small_cholesky!(L::Matrix{T}, A::Matrix{T}) where {T<:Real}
    n = size(A, 1)
    log_det = zero(T)
    @inbounds for j in 1:n
        s = A[j, j]
        for k in 1:(j - 1)
            ljk = L[j, k]
            s -= ljk * ljk
        end
        sv = ForwardDiff.value(s)
        if !(sv > zero(sv)) || !isfinite(sv)
            return false, T(-Inf)
        end
        ljj = sqrt(s)
        L[j, j] = ljj
        log_det += log(ljj)
        inv_ljj = one(T) / ljj
        for i in (j + 1):n
            s_ij = A[i, j]
            for k in 1:(j - 1)
                s_ij -= L[i, k] * L[j, k]
            end
            L[i, j] = s_ij * inv_ljj
        end
    end
    return true, T(2) * log_det
end

@inline function _small_chol_solve_vec!(x::Vector{T}, L::Matrix{T}, b::Vector{T}) where {T<:Real}
    n = length(b)
    @inbounds for i in 1:n
        s = b[i]
        for k in 1:(i - 1)
            s -= L[i, k] * x[k]
        end
        x[i] = s / L[i, i]
    end
    @inbounds for i in n:-1:1
        s = x[i]
        for k in (i + 1):n
            s -= L[k, i] * x[k]
        end
        x[i] = s / L[i, i]
    end
    return x
end

@inline function _small_chol_rdiv!(K::Matrix{T}, PZ::Matrix{T}, L::Matrix{T}) where {T<:Real}
    m, p = size(PZ)
    @inbounds for j in 1:p
        inv_ljj = one(T) / L[j, j]
        @simd for i in 1:m
            K[i, j] = PZ[i, j]
        end
        for k in 1:(j - 1)
            ljk = L[j, k]
            @simd for i in 1:m
                K[i, j] -= ljk * K[i, k]
            end
        end
        @simd for i in 1:m
            K[i, j] *= inv_ljj
        end
    end
    @inbounds for j in p:-1:1
        inv_ljj = one(T) / L[j, j]
        for k in (j + 1):p
            lkj = L[k, j]
            @simd for i in 1:m
                K[i, j] -= lkj * K[i, k]
            end
        end
        @simd for i in 1:m
            K[i, j] *= inv_ljj
        end
    end
    return K
end

# =============================================================================
# Minimal State-Space Reduction (drop zero-lag jump columns; #1066)
# =============================================================================

"""
    _reduce_state_space_minimal(ss::DSGEStateSpace{T}) -> DSGEStateSpace{T}

Eliminate redundant non-predetermined (zero-lag) columns of `ss.G1` while
preserving the exact joint Gaussian observation distribution to machine
precision (`< 1e-12`):
- Identifies active predetermined state indices `P = {j : any(!iszero, G1[:, j])}`.
- If all observed jump variables `c_t` satisfy `Z_c c_t = M x_t` (zero
  independent shock component: `M [G_xx R_x] == [Z_c G_cx Z_c R_c]`), folds
  them into `Z_eff = Z_x + M` on the minimal `n_x`-dimensional state space.
- Otherwise drops all unobserved zero-lag variables (`G1[:, j] == 0` and
  `Z[:, j] == 0`), keeping only `P ∪ C_obs`.
"""
function _reduce_state_space_minimal(ss::DSGEStateSpace{T}) where {T<:AbstractFloat}
    n_states = size(ss.G1, 1)
    n_states <= 1 && return ss

    # Identify active predetermined columns (columns of G1 with any nonzero entry)
    P = Int[]
    is_pred = falses(n_states)
    @inbounds for j in 1:n_states
        active = false
        for i in 1:n_states
            if !iszero(ss.G1[i, j])
                active = true
                break
            end
        end
        if active
            push!(P, j)
            is_pred[j] = true
        end
    end
    nx = length(P)
    (nx == 0 || nx == n_states) && return ss

    # Identify observed jump columns (not in P, but nonzero in Z)
    n_obs = size(ss.Z, 1)
    C_obs = Int[]
    @inbounds for j in 1:n_states
        is_pred[j] && continue
        obs_active = false
        for i in 1:n_obs
            if !iszero(ss.Z[i, j])
                obs_active = true
                break
            end
        end
        obs_active && push!(C_obs, j)
    end

    if isempty(C_obs)
        # All observables depend strictly on P: exact drop of all non-predetermined states
        return DSGEStateSpace{T}(
            ss.G1[P, P], ss.impact[P, :], ss.Z[:, P], ss.d, ss.H, ss.Q)
    end

    # Test exact linear fold Z_c * c_t = M * x_t  <=>  M * [G_xx R_x] = [Z_c G_cx  Z_c R_c]
    G_xx = ss.G1[P, P]
    R_x = ss.impact[P, :]
    Z_c = ss.Z[:, C_obs]
    G_cx = ss.G1[C_obs, P]
    R_c = ss.impact[C_obs, :]

    A_P = hcat(G_xx, R_x)
    B_obs = hcat(Z_c * G_cx, Z_c * R_c)
    b_norm = norm(B_obs)
    if b_norm == zero(T)
        # Observed jumps are identically zero
        return DSGEStateSpace{T}(G_xx, R_x, ss.Z[:, P], ss.d, ss.H, ss.Q)
    end
    M = try
        Matrix{T}(B_obs / A_P)
    catch
        nothing
    end
    if M !== nothing && all(isfinite, M) &&
       norm(M * A_P - B_obs) <= T(1e-11) * max(one(T), b_norm)
        Z_eff = ss.Z[:, P] + M
        return DSGEStateSpace{T}(G_xx, R_x, Z_eff, ss.d, ss.H, ss.Q)
    end

    # Fallback: keep P ∪ C_obs (still drops all unobserved zero-lag variables with zero error)
    if nx + length(C_obs) < n_states
        K = sort!(vcat(P, C_obs))
        return DSGEStateSpace{T}(
            ss.G1[K, K], ss.impact[K, :], ss.Z[:, K], ss.d, ss.H, ss.Q)
    end
    return ss
end

# =============================================================================
# Chandrasekhar Recursions (Herbst 2015, JAE; #1066)
# =============================================================================

"""
    _kalman_loglikelihood_chandrasekhar(ss, data, P0, log2pi) -> Union{Nothing,T}

Evaluate the exact linear Gaussian Kalman log-likelihood via Chandrasekhar
recursions (Morf, Sidhu & Kailath 1974; Herbst 2015, *JAE*) for stationary
state spaces without missing data when `n_obs < n_states`. Reduces per-step
complexity from `O(n_states^3)` to `O(n_states^2 * n_obs)` with automatic
steady-state Riccati freeze. Returns `nothing` if a Cholesky failure requires
fallback to the standard Riccati recursion.
"""
function _kalman_loglikelihood_chandrasekhar(
    ss::DSGEStateSpace{T}, data::Matrix{T}, P0::Matrix{T}, log2pi::T
) where {T<:AbstractFloat}
    n_obs, T_obs = size(data)
    n_states = size(ss.G1, 1)

    x = zeros(T, n_states)
    x_pred = zeros(T, n_states)
    v = zeros(T, n_obs)
    Zx = zeros(T, n_obs)
    F_inv_v = zeros(T, n_obs)
    Kv = zeros(T, n_states)

    # t = 1 initialization from stationary P_{1|0} = P0
    S = P0 * ss.Z'                         # n_states × n_obs
    F = ss.Z * S + ss.H                    # n_obs × n_obs
    @inbounds for j in 1:n_obs, i in 1:j-1
        avg = (F[i, j] + F[j, i]) / 2
        F[i, j] = avg
        F[j, i] = avg
    end
    F_work = copy(F)
    F_chol = cholesky!(Hermitian(F_work); check=false)
    issuccess(F_chol) || return nothing
    log_det_F = logdet(F_chol)

    # W_1 = G1 * S_1, M_1 = -F_1^{-1}
    W = ss.G1 * S                          # n_states × n_obs
    M = zeros(T, n_obs, n_obs)
    @inbounds for i in 1:n_obs
        M[i, i] = -one(T)
    end
    ldiv!(F_chol, M)
    @inbounds for j in 1:n_obs, i in 1:j-1
        avg = (M[i, j] + M[j, i]) / 2
        M[i, j] = avg
        M[j, i] = avg
    end

    # Pre-allocated Chandrasekhar workspaces
    K = Matrix{T}(undef, n_states, n_obs)
    Kt = Matrix{T}(undef, n_obs, n_states)
    A = Matrix{T}(undef, n_obs, n_obs)       # Z * W
    MAt = Matrix{T}(undef, n_obs, n_obs)     # M * A'
    AM = Matrix{T}(undef, n_obs, n_obs)      # A * M
    W_tmp = Matrix{T}(undef, n_states, n_obs)
    W_next = Matrix{T}(undef, n_states, n_obs)
    dF = Matrix{T}(undef, n_obs, n_obs)
    dS = Matrix{T}(undef, n_states, n_obs)

    ll = zero(T)
    frozen = false

    @inbounds for t in 1:T_obs
        # State prediction
        mul!(x_pred, ss.G1, x)

        # Innovation v = y_t - Z * x_pred - d
        mul!(Zx, ss.Z, x_pred)
        y_t = @view data[:, t]
        for i in 1:n_obs
            v[i] = y_t[i] - Zx[i] - ss.d[i]
        end

        # Quadratic form using current F_chol
        copyto!(F_inv_v, v)
        ldiv!(F_chol, F_inv_v)
        ll += -T(0.5) * (n_obs * log2pi + log_det_F + dot(v, F_inv_v))

        # Kalman gain K = S * F^{-1} = (F^{-1} * S')' (reused when Riccati is frozen)
        if !frozen
            for j in 1:n_states, i in 1:n_obs
                Kt[i, j] = S[j, i]
            end
            ldiv!(F_chol, Kt)
            for j in 1:n_obs, i in 1:n_states
                K[i, j] = Kt[j, i]
            end
        end

        # State update: x = x_pred + K * v
        mul!(Kv, K, v)
        for i in 1:n_states
            x[i] = x_pred[i] + Kv[i]
        end

        (frozen || t == T_obs) && continue

        # Chandrasekhar update: (S, F, W, M)_{t} -> (S, F, W, M)_{t+1}
        mul!(A, ss.Z, W)                     # A = Z * W
        mul!(MAt, M, A')                     # M * A'

        # S_{t+1} = S_t + W_t * M_t * A_t'
        mul!(dS, W, MAt)
        max_ds = zero(T)
        max_s = zero(T)
        for j in 1:n_obs, i in 1:n_states
            ds_ij = dS[i, j]
            abs(ds_ij) > max_ds && (max_ds = abs(ds_ij))
            s_new = S[i, j] + ds_ij
            abs(s_new) > max_s && (max_s = abs(s_new))
            S[i, j] = s_new
        end

        # F_{t+1} = F_t + A_t * M_t * A_t'
        mul!(dF, A, MAt)
        max_df = zero(T)
        max_f = zero(T)
        for j in 1:n_obs, i in 1:n_obs
            df_ij = dF[i, j]
            abs(df_ij) > max_df && (max_df = abs(df_ij))
            f_new = F[i, j] + df_ij
            abs(f_new) > max_f && (max_f = abs(f_new))
            F[i, j] = f_new
        end
        for j in 1:n_obs, i in 1:j-1
            avg = (F[i, j] + F[j, i]) / 2
            F[i, j] = avg
            F[j, i] = avg
        end

        # Cholesky of F_{t+1} (reused at t+1!)
        copyto!(F_work, F)
        F_chol = cholesky!(Hermitian(F_work); check=false)
        issuccess(F_chol) || return nothing
        log_det_F = logdet(F_chol)

        # Check steady-state convergence: when ΔS and ΔF vanish, freeze K, F_chol, log_det_F
        tol_s = T(1e-13) * (max_s > zero(T) ? min(one(T), max_s) : one(T))
        tol_f = T(1e-13) * (max_f > zero(T) ? min(one(T), max_f) : one(T))
        if t >= 2 && max_ds <= tol_s && max_df <= tol_f
            for j in 1:n_states, i in 1:n_obs
                Kt[i, j] = S[j, i]
            end
            ldiv!(F_chol, Kt)
            for j in 1:n_obs, i in 1:n_states
                K[i, j] = Kt[j, i]
            end
            frozen = true
            continue
        end

        # W_{t+1} = G1 * (W_t - K_t * A_t)
        copyto!(W_tmp, W)
        mul!(W_tmp, K, A, -one(T), one(T))
        mul!(W_next, ss.G1, W_tmp)
        copyto!(W, W_next)

        # M_{t+1} = M_t - (M_t * A_t') * F_{t+1}^{-1} * (A_t * M_t)
        mul!(AM, A, M)
        ldiv!(F_chol, AM)                    # AM <- F_{t+1}^{-1} * A_t * M_t
        mul!(M, MAt, AM, -one(T), one(T))
        for j in 1:n_obs, i in 1:j-1
            avg = (M[i, j] + M[j, i]) / 2
            M[i, j] = avg
            M[j, i] = avg
        end
    end

    return ll
end

# =============================================================================
# Kalman filter log-likelihood — prediction error decomposition
# =============================================================================

"""
    _kalman_loglikelihood(ss::DSGEStateSpace{T}, data::Matrix{T}) where {T}

Compute the log-likelihood of `data` under the linear state space model via the
prediction error decomposition (Harvey 1989, Hamilton 1994 Ch. 13).

# State space model
    x_{t+1} = G1 * x_t + impact * varepsilon_t,    varepsilon_t ~ N(0, Q)
    y_t     = Z * x_t + d + v_t,                    v_t ~ N(0, H)

# Arguments
- `ss` — `DSGEStateSpace{T}` with transition/observation matrices and cached inverses
- `data` — `n_obs x T_obs` matrix (each column is one time period)

# Returns
Scalar log-likelihood (sum over t of log p(y_t | y_{1:t-1})).

# Implementation notes
- **Initialization**: stationary distribution via `solve_lyapunov` when all transition
  eigenvalues have modulus `< 1`. For unit roots (any `|eig(G1)| ≥ 1 - 1e-6`), the
  initial covariance uses a finite Lyapunov solution on the stationary subspace plus
  a large diffuse variance (κ = 1e6) on the nonstationary subspace, via
  `_diffuse_initial_covariance` (Durbin & Koopman 2012, ch. 5), emitting a one-time
  warning — never a silent `P0 = 10*I`. Non-stability exceptions (`MethodError`,
  `DimensionMismatch`, etc.) propagate rather than being swallowed.
- **Pre-allocation**: all workspace matrices allocated once before the loop.
- **BLAS**: uses `mul!` for matrix-vector and matrix-matrix products (Level 2/3 BLAS).
- **Missing data**: NaN entries in `data` are handled by reducing the observation
  dimension for that time step (rows with NaN are dropped).
- **Symmetry**: P is symmetrized after each update to prevent numerical drift.
"""
function _kalman_loglikelihood(ss::DSGEStateSpace{T}, data::Matrix{T};
                               is_stationary::Union{Nothing,Bool}=nothing,
                               chandrasekhar::Bool=false,
                               reduce_state::Bool=true,
                               kappa::Real=1e6) where {T<:AbstractFloat}
    n_obs, T_obs = size(data)
    size(ss.Z, 1) == n_obs || throw(DimensionMismatch(
        "data has $n_obs rows, expected $(size(ss.Z, 1)) observables"))
    n_states_in = size(ss.G1, 1)
    size(ss.G1, 2) == n_states_in || throw(ArgumentError(
        "G1 must be square, got $(size(ss.G1))"))
    size(ss.impact, 1) == n_states_in || throw(ArgumentError(
        "impact has $(size(ss.impact, 1)) rows, expected n_states=$n_states_in"))
    size(ss.Z, 2) == n_states_in || throw(DimensionMismatch(
        "Z has $(size(ss.Z, 2)) columns, expected n_states=$n_states_in"))
    n_shocks = size(ss.impact, 2)
    size(ss.Q) == (n_shocks, n_shocks) || throw(DimensionMismatch(
        "Q must be $(n_shocks)×$(n_shocks), got $(size(ss.Q))"))

    # Determine stationarity without full-dim eigvals when cached or after isolating active columns
    is_stat = if is_stationary !== nothing
        is_stationary
    else
        # Non-zero eigenvalues of G1 depend solely on columns of G1 that are nonzero
        P_eig = Int[]
        @inbounds for j in 1:n_states_in
            for i in 1:n_states_in
                if !iszero(ss.G1[i, j])
                    push!(P_eig, j)
                    break
                end
            end
        end
        if isempty(P_eig)
            true
        elseif length(P_eig) < n_states_in
            maximum(abs, eigvals(ss.G1[P_eig, P_eig])) < one(T) - T(1e-6)
        else
            maximum(abs, eigvals(ss.G1)) < one(T) - T(1e-6)
        end
    end

    # Reduce stationary state space to minimal predetermined states when exact (#1066)
    ss_eff = (reduce_state && is_stat) ? _reduce_state_space_minimal(ss) : ss
    n_states = size(ss_eff.G1, 1)

    # --- Initialization ---
    x = zeros(T, n_states)

    use_small = (n_states <= _KALMAN_SMALL_DIM) && (n_obs <= _KALMAN_SMALL_DIM) &&
                (n_shocks <= _KALMAN_SMALL_DIM)
    RQR = if use_small
        RQ = Matrix{T}(undef, n_states, n_shocks)
        _small_mul!(RQ, ss_eff.impact, ss_eff.Q)
        out = Matrix{T}(undef, n_states, n_states)
        _small_mul_Bt!(out, RQ, ss_eff.impact)
        out
    else
        ss_eff.impact * ss_eff.Q * ss_eff.impact'
    end
    has_nan = any(isnan, data)
    log2pi = T(log(2 * T(pi)))
    ll = zero(T)
    t_start = 1

    local P::Matrix{T}
    if !is_stat
        _, P_inf, P_star = _diffuse_partition(ss_eff.G1, RQR; tol=T(1e-6))
        ll_diff, x_diff, P_diff, t_start = _kalman_exact_diffuse_prefix!(
            nothing, data, ss_eff.Z, ss_eff.G1, RQR, ss_eff.H, ss_eff.d, nothing,
            x, P_star, P_inf; predict_first=true, G=nothing, kappa=T(kappa))
        ll = ll_diff
        x = x_diff
        P = P_diff
        t_start > T_obs && return ll
    else
        P = _dlyap(ss_eff.G1, RQR)
    end

    # Optional Chandrasekhar recursions (Herbst 2015, JAE): O(n_x^2 * n_obs) when n_obs < n_states
    if chandrasekhar && !has_nan && is_stat && n_obs < n_states && T_obs >= 2
        ll_ch = _kalman_loglikelihood_chandrasekhar(ss_eff, data, P, log2pi)
        ll_ch !== nothing && return ll_ch
    end

    # --- Pre-allocate workspace (zero inner-loop allocation for full obs) ---
    x_pred = zeros(T, n_states)
    P_pred = zeros(T, n_states, n_states)
    G1P    = zeros(T, n_states, n_states)

    v = zeros(T, n_obs)
    Zx = zeros(T, n_obs)

    F = zeros(T, n_obs, n_obs)
    F_work = zeros(T, n_obs, n_obs)
    F_L = zeros(T, n_obs, n_obs)
    ZP = zeros(T, n_obs, n_states)
    PZ = zeros(T, n_states, n_obs)

    K = zeros(T, n_states, n_obs)
    Kt = zeros(T, n_obs, n_states)
    F_inv_v = zeros(T, n_obs)

    Kv = zeros(T, n_states)
    KZP = zeros(T, n_states, n_states)

    riccati_frozen = false
    frozen_log_det_F = zero(T)
    frozen_F_chol = nothing

    @inbounds for t in t_start:T_obs
        if riccati_frozen
            # --- Steady-state Riccati fast path: O(n_states^2) per period (#1066) ---
            if use_small
                _small_mul_vec!(x_pred, ss_eff.G1, x)
                _small_mul_vec!(Zx, ss_eff.Z, x_pred)
                y_t = @view data[:, t]
                for i in 1:n_obs
                    v[i] = y_t[i] - Zx[i] - ss_eff.d[i]
                end
                _small_chol_solve_vec!(F_inv_v, F_L, v)
                quad = zero(T)
                @simd for i in 1:n_obs
                    quad += v[i] * F_inv_v[i]
                end
                ll += -T(0.5) * (n_obs * log2pi + frozen_log_det_F + quad)
                _small_mul_vec!(Kv, K, v)
                @simd for i in 1:n_states
                    x[i] = x_pred[i] + Kv[i]
                end
            else
                mul!(x_pred, ss_eff.G1, x)
                mul!(Zx, ss_eff.Z, x_pred)
                y_t = @view data[:, t]
                for i in 1:n_obs
                    v[i] = y_t[i] - Zx[i] - ss_eff.d[i]
                end
                copyto!(F_inv_v, v)
                ldiv!(frozen_F_chol, F_inv_v)
                ll += -T(0.5) * (n_obs * log2pi + frozen_log_det_F + dot(v, F_inv_v))
                mul!(Kv, K, v)
                for i in 1:n_states
                    x[i] = x_pred[i] + Kv[i]
                end
            end
            continue
        end

        # --- Prediction step ---
        if use_small
            _small_mul_vec!(x_pred, ss_eff.G1, x)
            _small_mul!(G1P, ss_eff.G1, P)
            _small_mul_Bt!(P_pred, G1P, ss_eff.G1)
        else
            mul!(x_pred, ss_eff.G1, x)
            mul!(G1P, ss_eff.G1, P)
            mul!(P_pred, G1P, ss_eff.G1')
        end
        for j in 1:n_states, i in 1:n_states
            P_pred[i, j] += RQR[i, j]
        end
        for j in 1:n_states, i in 1:j-1
            avg = (P_pred[i, j] + P_pred[j, i]) / 2
            P_pred[i, j] = avg
            P_pred[j, i] = avg
        end

        y_t = @view data[:, t]

        if has_nan && any(isnan, y_t)
            # --- Partial observation path ---
            obs_mask = .!isnan.(y_t)
            n_obs_t = count(obs_mask)

            if n_obs_t == 0
                copyto!(x, x_pred)
                copyto!(P, P_pred)
                continue
            end

            obs_idx = findall(obs_mask)
            Z_t = ss_eff.Z[obs_idx, :]
            d_t = ss_eff.d[obs_idx]
            H_t = ss_eff.H[obs_idx, obs_idx]
            y_obs = y_t[obs_idx]

            v_t = y_obs - Z_t * x_pred - d_t
            ZP_t = Z_t * P_pred
            F_t = ZP_t * Z_t' + H_t
            F_t = (F_t + F_t') / 2

            F_chol = cholesky(Hermitian(F_t); check=false)
            if !issuccess(F_chol)
                F_t += T(1e-8) * I
                F_chol = cholesky(Hermitian(F_t))
            end
            log_det_F = logdet(F_chol)
            F_inv_v_t = F_chol \ v_t

            ll += -T(0.5) * (n_obs_t * log2pi + log_det_F + dot(v_t, F_inv_v_t))

            K_t = Matrix{T}((F_chol \ ZP_t)')

            x .= x_pred .+ K_t * v_t
            P .= P_pred .- K_t * ZP_t
            P .= (P .+ P') ./ 2
        elseif use_small
            # --- Lock-free pure-Julia small-matrix full observation path (#947) ---
            _small_mul_vec!(Zx, ss_eff.Z, x_pred)
            for i in 1:n_obs
                v[i] = y_t[i] - Zx[i] - ss_eff.d[i]
            end

            _small_mul!(ZP, ss_eff.Z, P_pred)
            _small_mul_Bt!(F, ZP, ss_eff.Z)
            for j in 1:n_obs, i in 1:n_obs
                F[i, j] += ss_eff.H[i, j]
            end
            for j in 1:n_obs, i in 1:j-1
                avg = (F[i, j] + F[j, i]) / 2
                F[i, j] = avg
                F[j, i] = avg
            end

            ok, log_det_F = _small_cholesky!(F_L, F)
            if !ok
                for i in 1:n_obs
                    F[i, i] += T(1e-8)
                end
                ok, log_det_F = _small_cholesky!(F_L, F)
                if !ok
                    F_chol = cholesky(Hermitian(F))
                    log_det_F = logdet(F_chol)
                    copyto!(F_L, F_chol.L)
                end
            end

            _small_chol_solve_vec!(F_inv_v, F_L, v)
            quad = zero(T)
            @simd for i in 1:n_obs
                quad += v[i] * F_inv_v[i]
            end
            ll += -T(0.5) * (n_obs * log2pi + log_det_F + quad)

            _small_mul_Bt!(PZ, P_pred, ss_eff.Z)
            _small_chol_rdiv!(K, PZ, F_L)

            _small_mul_vec!(Kv, K, v)
            @simd for i in 1:n_states
                x[i] = x_pred[i] + Kv[i]
            end

            _small_mul!(KZP, K, ZP)
            max_pdiff = zero(T)
            max_pabs = zero(T)
            for j in 1:n_states, i in 1:n_states
                p_new = P_pred[i, j] - KZP[i, j]
                diff = abs(p_new - P[i, j])
                diff > max_pdiff && (max_pdiff = diff)
                ap = abs(p_new)
                ap > max_pabs && (max_pabs = ap)
                P[i, j] = p_new
            end
            for j in 1:n_states, i in 1:j-1
                avg = (P[i, j] + P[j, i]) / 2
                P[i, j] = avg
                P[j, i] = avg
            end

            if !has_nan && t >= t_start + 1
                tol_p = max_pabs > zero(T) ? T(1e-13) * min(one(T), max_pabs) : T(1e-13)
                if max_pdiff <= tol_p
                    riccati_frozen = true
                    frozen_log_det_F = log_det_F
                end
            end
        else
            # --- Full observation path (BLAS/LAPACK, triangular solves — zero inv(F_chol); #1066) ---
            mul!(Zx, ss_eff.Z, x_pred)
            for i in 1:n_obs
                v[i] = y_t[i] - Zx[i] - ss_eff.d[i]
            end

            mul!(ZP, ss_eff.Z, P_pred)
            mul!(F, ZP, ss_eff.Z')
            for j in 1:n_obs, i in 1:n_obs
                F[i, j] += ss_eff.H[i, j]
            end
            for j in 1:n_obs, i in 1:j-1
                avg = (F[i, j] + F[j, i]) / 2
                F[i, j] = avg
                F[j, i] = avg
            end

            copyto!(F_work, F)
            F_chol = cholesky!(Hermitian(F_work); check=false)
            if !issuccess(F_chol)
                for i in 1:n_obs
                    F[i, i] += T(1e-8)
                end
                copyto!(F_work, F)
                F_chol = cholesky!(Hermitian(F_work))
            end
            log_det_F = logdet(F_chol)

            # In-place triangular solve: F_inv_v = F^{-1} v
            copyto!(F_inv_v, v)
            ldiv!(F_chol, F_inv_v)
            ll += -T(0.5) * (n_obs * log2pi + log_det_F + dot(v, F_inv_v))

            # Kalman gain: K = P_pred * Z' * F^{-1} = (F^{-1} * Z * P_pred)' via in-place ldiv!
            copyto!(Kt, ZP)
            ldiv!(F_chol, Kt)
            for j in 1:n_obs, i in 1:n_states
                K[i, j] = Kt[j, i]
            end

            mul!(Kv, K, v)
            for i in 1:n_states
                x[i] = x_pred[i] + Kv[i]
            end

            mul!(KZP, K, ZP)
            max_pdiff = zero(T)
            max_pabs = zero(T)
            for j in 1:n_states, i in 1:n_states
                p_new = P_pred[i, j] - KZP[i, j]
                diff = abs(p_new - P[i, j])
                diff > max_pdiff && (max_pdiff = diff)
                ap = abs(p_new)
                ap > max_pabs && (max_pabs = ap)
                P[i, j] = p_new
            end
            for j in 1:n_states, i in 1:j-1
                avg = (P[i, j] + P[j, i]) / 2
                P[i, j] = avg
                P[j, i] = avg
            end

            if !has_nan && t >= t_start + 1
                tol_p = max_pabs > zero(T) ? T(1e-13) * min(one(T), max_pabs) : T(1e-13)
                if max_pdiff <= tol_p
                    riccati_frozen = true
                    frozen_log_det_F = log_det_F
                    frozen_F_chol = F_chol
                end
            end
        end
    end

    return ll
end

# =============================================================================
# Single-Schur Real Bartels-Stewart Helper & Dual-Compatible Kalman Kernel
# =============================================================================

"""
    _schur_blocks(S::Matrix{T}) -> Vector{Tuple{Int,Int}}

Identify the `(start_idx, block_size)` (1×1 or 2×2) diagonal blocks of a real
quasi-upper-triangular Schur matrix `S`.
"""
function _schur_blocks(S::Matrix{T}) where {T<:AbstractFloat}
    n = size(S, 1)
    blocks = Tuple{Int,Int}[]
    sizehint!(blocks, n)
    i = 1
    @inbounds while i <= n
        if i < n && !iszero(S[i + 1, i])
            push!(blocks, (i, 2))
            i += 2
        else
            push!(blocks, (i, 1))
            i += 1
        end
    end
    return blocks
end

"""
    _solve_dlyap_real_schur!(Y, S, blocks, C, U_q, SU_q, M4, b4; pivot_tol=1e-12) -> Bool

Solve `Y - S * Y * S' = C` in-place for real quasi-upper-triangular `S` and
symmetric `C` via real Bartels-Stewart back-substitution (`O(n^3)`). Returns
`false` if any 1×1, 2×2, or 4×4 diagonal block is near-singular.
"""
function _solve_dlyap_real_schur!(
    Y::Matrix{T},
    S::Matrix{T},
    blocks::Vector{Tuple{Int,Int}},
    C::Matrix{T},
    U_q::Matrix{T},
    SU_q::Matrix{T},
    M4::Matrix{T},
    b4::Vector{T};
    pivot_tol::T=T(1e-12),
) where {T<:AbstractFloat}
    n = size(S, 1)
    m = length(blocks)
    fill!(Y, zero(T))

    @inbounds for q in m:-1:1
        jq, sq = blocks[q]
        q_end = jq + sq - 1

        # Compute B_q = C[:, jq:q_end] + S * (Y[:, (q_end+1):n] * S[jq:q_end, (q_end+1):n]')
        if q_end < n
            Uq_v = @view U_q[:, 1:sq]
            SUq_v = @view SU_q[:, 1:sq]
            mul!(Uq_v, @view(Y[:, (q_end + 1):n]), transpose(@view(S[jq:q_end, (q_end + 1):n])))
            mul!(SUq_v, S, Uq_v)
            for b in 1:sq, i in 1:n
                SU_q[i, b] += C[i, jq + b - 1]
            end
        else
            for b in 1:sq, i in 1:n
                SU_q[i, b] = C[i, jq + b - 1]
            end
        end

        for p in q:-1:1
            ip, sp = blocks[p]
            p_end = ip + sp - 1

            # rhs = B_q[ip:p_end, 1:sq] + (S[ip:p_end, (p_end+1):n] * Y[(p_end+1):n, jq:q_end]) * S_qq'
            if sp == 1 && sq == 1
                r11 = SU_q[ip, 1]
                if p_end < n
                    acc = zero(T)
                    for k in (p_end + 1):n
                        acc += S[ip, k] * Y[k, jq]
                    end
                    r11 += acc * S[jq, jq]
                end
                denom = one(T) - S[ip, ip] * S[jq, jq]
                abs(denom) <= pivot_tol && return false
                y11 = r11 / denom
                Y[ip, jq] = y11
                p < q && (Y[jq, ip] = y11)

            elseif sp == 2 && sq == 1
                r1 = SU_q[ip, 1]
                r2 = SU_q[ip + 1, 1]
                sqq = S[jq, jq]
                if p_end < n
                    t1 = zero(T); t2 = zero(T)
                    for k in (p_end + 1):n
                        yk = Y[k, jq]
                        t1 += S[ip, k] * yk
                        t2 += S[ip + 1, k] * yk
                    end
                    r1 += t1 * sqq
                    r2 += t2 * sqq
                end
                m11 = one(T) - sqq * S[ip, ip]
                m12 = -sqq * S[ip, ip + 1]
                m21 = -sqq * S[ip + 1, ip]
                m22 = one(T) - sqq * S[ip + 1, ip + 1]
                det2 = m11 * m22 - m12 * m21
                abs(det2) <= pivot_tol && return false
                inv_d = one(T) / det2
                y1 = (m22 * r1 - m12 * r2) * inv_d
                y2 = (-m21 * r1 + m11 * r2) * inv_d
                Y[ip, jq] = y1
                Y[ip + 1, jq] = y2
                if p < q
                    Y[jq, ip] = y1
                    Y[jq, ip + 1] = y2
                end

            elseif sp == 1 && sq == 2
                r1 = SU_q[ip, 1]
                r2 = SU_q[ip, 2]
                if p_end < n
                    t1 = zero(T); t2 = zero(T)
                    for k in (p_end + 1):n
                        sik = S[ip, k]
                        t1 += sik * Y[k, jq]
                        t2 += sik * Y[k, jq + 1]
                    end
                    r1 += t1 * S[jq, jq] + t2 * S[jq, jq + 1]
                    r2 += t1 * S[jq + 1, jq] + t2 * S[jq + 1, jq + 1]
                end
                spp = S[ip, ip]
                m11 = one(T) - spp * S[jq, jq]
                m12 = -spp * S[jq, jq + 1]
                m21 = -spp * S[jq + 1, jq]
                m22 = one(T) - spp * S[jq + 1, jq + 1]
                det2 = m11 * m22 - m12 * m21
                abs(det2) <= pivot_tol && return false
                inv_d = one(T) / det2
                y1 = (m22 * r1 - m12 * r2) * inv_d
                y2 = (-m21 * r1 + m11 * r2) * inv_d
                Y[ip, jq] = y1
                Y[ip, jq + 1] = y2
                if p < q
                    Y[jq, ip] = y1
                    Y[jq + 1, ip] = y2
                end

            else # sp == 2 && sq == 2
                r11 = SU_q[ip, 1];     r12 = SU_q[ip, 2]
                r21 = SU_q[ip + 1, 1]; r22 = SU_q[ip + 1, 2]
                q11 = S[jq, jq];       q12 = S[jq, jq + 1]
                q21 = S[jq + 1, jq];   q22 = S[jq + 1, jq + 1]
                if p_end < n
                    t11 = zero(T); t12 = zero(T); t21 = zero(T); t22 = zero(T)
                    for k in (p_end + 1):n
                        s1k = S[ip, k]; s2k = S[ip + 1, k]
                        yk1 = Y[k, jq]; yk2 = Y[k, jq + 1]
                        t11 += s1k * yk1; t12 += s1k * yk2
                        t21 += s2k * yk1; t22 += s2k * yk2
                    end
                    r11 += t11 * q11 + t12 * q12
                    r12 += t11 * q21 + t12 * q22
                    r21 += t21 * q11 + t22 * q12
                    r22 += t21 * q21 + t22 * q22
                end
                p11 = S[ip, ip];       p12 = S[ip, ip + 1]
                p21 = S[ip + 1, ip];   p22 = S[ip + 1, ip + 1]
                # I_4 - kron(S_qq, S_pp)
                M4[1, 1] = one(T) - q11 * p11; M4[1, 2] = -q11 * p12; M4[1, 3] = -q12 * p11; M4[1, 4] = -q12 * p12
                M4[2, 1] = -q11 * p21; M4[2, 2] = one(T) - q11 * p22; M4[2, 3] = -q12 * p21; M4[2, 4] = -q12 * p22
                M4[3, 1] = -q21 * p11; M4[3, 2] = -q21 * p12; M4[3, 3] = one(T) - q22 * p11; M4[3, 4] = -q22 * p12
                M4[4, 1] = -q21 * p21; M4[4, 2] = -q21 * p22; M4[4, 3] = -q22 * p21; M4[4, 4] = one(T) - q22 * p22
                b4[1] = r11; b4[2] = r21; b4[3] = r12; b4[4] = r22
                F4 = lu!(M4; check=false)
                issuccess(F4) || return false
                for d_i in 1:4
                    abs(F4.factors[d_i, d_i]) <= pivot_tol && return false
                end
                ldiv!(F4, b4)
                Y[ip, jq] = b4[1];     Y[ip + 1, jq] = b4[2]
                Y[ip, jq + 1] = b4[3]; Y[ip + 1, jq + 1] = b4[4]
                if p < q
                    Y[jq, ip] = b4[1];     Y[jq, ip + 1] = b4[2]
                    Y[jq + 1, ip] = b4[3]; Y[jq + 1, ip + 1] = b4[4]
                end
            end
        end
    end
    return true
end

"""
    _dlyap_generic(A, Qm) -> Matrix

Discrete Lyapunov solver `P = A * P * A' + Qm` supporting both `AbstractFloat`
(delegating to `_dlyap`) and `ForwardDiff.Dual` (via exact implicit differentiation
of `P - A * P * A' = Qm`: `dP - A * dP * A' = dQm + dA * P * A' + A * P * dA'`,
factoring real Schur `schur(A0)` ONCE across primal `P0` and all `N` partials; #1066).
"""
function _dlyap_generic(A::AbstractMatrix{T}, Qm::AbstractMatrix{T}) where {T<:AbstractFloat}
    return _dlyap(Matrix{T}(A), Matrix{T}(Qm))
end

function _dlyap_generic(A::AbstractMatrix{D}, Qm::AbstractMatrix{D}) where {D<:ForwardDiff.Dual}
    n = size(A, 1)
    T = ForwardDiff.valtype(D)
    Tag = ForwardDiff.tagtype(D)
    N = ForwardDiff.npartials(D)
    A0 = Matrix{T}(ForwardDiff.value.(A))
    Q0 = Matrix{T}(ForwardDiff.value.(Qm))

    # Factor real Schur of A0 ONCE for P0 and all N partials (#1066)
    SA = try
        schur(A0)
    catch
        nothing
    end

    local P0::Matrix{T}
    dP = Vector{Matrix{T}}(undef, N)

    if SA !== nothing
        S = Matrix{T}(SA.T)
        U = Matrix{T}(SA.Z)
        blocks = _schur_blocks(S)
        C_buf = Matrix{T}(undef, n, n)
        Y_buf = Matrix{T}(undef, n, n)
        Tmp_buf = Matrix{T}(undef, n, n)
        U_q = Matrix{T}(undef, n, 2)
        SU_q = Matrix{T}(undef, n, 2)
        M4 = Matrix{T}(undef, 4, 4)
        b4 = Vector{T}(undef, 4)

        function _solve_with_schur(rhs::AbstractMatrix)
            mul!(Tmp_buf, U', rhs)
            mul!(C_buf, Tmp_buf, U)
            @inbounds for j in 1:n, i in 1:j-1
                avg = (C_buf[i, j] + C_buf[j, i]) / 2
                C_buf[i, j] = avg
                C_buf[j, i] = avg
            end
            ok = _solve_dlyap_real_schur!(Y_buf, S, blocks, C_buf, U_q, SU_q, M4, b4)
            if ok
                mul!(Tmp_buf, U, Y_buf)
                res = Tmp_buf * U'
                @inbounds for j in 1:n, i in 1:j-1
                    avg = (res[i, j] + res[j, i]) / 2
                    res[i, j] = avg
                    res[j, i] = avg
                end
                if all(isfinite, res)
                    return res
                end
            end
            return _dlyap(A0, rhs)
        end

        P0 = _solve_with_schur(Q0)
        P0A0t = P0 * A0'
        dAk = Matrix{T}(undef, n, n)
        rhs_buf = Matrix{T}(undef, n, n)
        dAP = Matrix{T}(undef, n, n)

        for k in 1:N
            @inbounds for j in 1:n, i in 1:n
                dAk[i, j] = T(ForwardDiff.partials(A[i, j], k))
                rhs_buf[i, j] = T(ForwardDiff.partials(Qm[i, j], k))
            end
            mul!(dAP, dAk, P0A0t)
            @inbounds for j in 1:n, i in 1:n
                rhs_buf[i, j] += dAP[i, j] + dAP[j, i]
            end
            @inbounds for j in 1:n, i in 1:j-1
                avg = (rhs_buf[i, j] + rhs_buf[j, i]) / 2
                rhs_buf[i, j] = avg
                rhs_buf[j, i] = avg
            end
            dP[k] = _solve_with_schur(rhs_buf)
        end
    else
        P0 = _dlyap(A0, Q0)
        P0A0t = P0 * A0'
        for k in 1:N
            dAk = Matrix{T}(ForwardDiff.partials.(A, k))
            dQk = Matrix{T}(ForwardDiff.partials.(Qm, k))
            dAP = dAk * P0A0t
            rhs = dQk + dAP + dAP'
            rhs = (rhs + rhs') / 2
            dP[k] = _dlyap(A0, rhs)
        end
    end

    out = Matrix{D}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        pt = ForwardDiff.Partials{N,T}(ntuple(k -> dP[k][i, j], Val(N)))
        out[i, j] = ForwardDiff.Dual{Tag}(P0[i, j], pt)
    end
    return out
end

"""
    _kalman_loglikelihood_generic(G1, impact, Z, d, H, Q, data;
                                  is_stationary=nothing) -> Real

Generic prediction-error-decomposition Kalman log-likelihood over `T<:Real`
(including `ForwardDiff.Dual` for exact parameter AD in `posterior_mode` and
`identify`), sharing the exact Lyapunov stationary initialization and NaN
missing-data semantics of [`_kalman_loglikelihood`](@ref). Uses in-place
Cholesky factorization (`_small_cholesky!`), triangular solves, and
pre-allocated Dual workspaces (`#1066`).
"""
function _kalman_loglikelihood_generic(G1::AbstractMatrix, impact::AbstractMatrix,
                                       Z::AbstractMatrix, d::AbstractVector,
                                       H::AbstractMatrix, Q::AbstractMatrix,
                                       data::AbstractMatrix;
                                       is_stationary::Union{Nothing,Bool}=nothing,
                                       kappa::Real=1e6)
    T = promote_type(eltype(G1), eltype(impact), eltype(Z), eltype(d),
                     eltype(H), eltype(Q), float(eltype(data)))
    if T <: AbstractFloat
        ss = DSGEStateSpace{T}(Matrix{T}(G1), Matrix{T}(impact), Matrix{T}(Z),
                               Vector{T}(d), Matrix{T}(H), Matrix{T}(Q))
        return _kalman_loglikelihood(ss, Matrix{T}(data); is_stationary=is_stationary, kappa=kappa)
    end

    # Dual / generic Real path with pre-allocated workspaces & in-place Cholesky (#1066)
    G1_T = Matrix{T}(G1)
    R_T = Matrix{T}(impact)
    Z_T = Matrix{T}(Z)
    d_T = Vector{T}(d)
    H_T = Matrix{T}(H)
    Q_T = Matrix{T}(Q)

    n_obs, T_obs = size(data)
    n_states_in = size(G1_T, 1)

    # Drop strictly zero (value AND all partials == 0) unobserved columns exactly
    keep_idx = Int[]
    @inbounds for j in 1:n_states_in
        active = false
        for i in 1:n_states_in
            if !iszero(G1_T[i, j])
                active = true
                break
            end
        end
        if !active
            for i in 1:n_obs
                if !iszero(Z_T[i, j])
                    active = true
                    break
                end
            end
        end
        active && push!(keep_idx, j)
    end
    if !isempty(keep_idx) && length(keep_idx) < n_states_in
        G1_T = G1_T[keep_idx, keep_idx]
        R_T = R_T[keep_idx, :]
        Z_T = Z_T[:, keep_idx]
    end

    n_states = size(G1_T, 1)
    RQR = R_T * Q_T * R_T'
    G1_val = Matrix{Float64}(ForwardDiff.value.(G1_T))
    is_stat = is_stationary !== nothing ? is_stationary :
              (maximum(abs, eigvals(G1_val)) < 1.0 - 1e-6)
    x = zeros(T, n_states)
    ll = zero(T)
    t_start = 1
    local P::Matrix{T}
    if !is_stat
        _, P_inf, P_star = _diffuse_partition(G1_T, RQR; tol=1e-6)
        ll_diff, x_diff, P_diff, t_start = _kalman_exact_diffuse_prefix!(
            nothing, data, Z_T, G1_T, RQR, H_T, d_T, nothing,
            x, P_star, P_inf; predict_first=true, G=nothing, kappa=kappa)
        ll = ll_diff
        x = x_diff
        P = P_diff
        t_start > T_obs && return ll
    else
        P = _dlyap_generic(G1_T, RQR)
    end

    # Pre-allocate Dual workspaces (zero inner-loop matrix allocations on full-obs path)
    x_pred = zeros(T, n_states)
    P_pred = zeros(T, n_states, n_states)
    G1P = zeros(T, n_states, n_states)
    v = zeros(T, n_obs)
    Zx = zeros(T, n_obs)
    F = zeros(T, n_obs, n_obs)
    F_L = zeros(T, n_obs, n_obs)
    ZP = zeros(T, n_obs, n_states)
    PZ = zeros(T, n_states, n_obs)
    K = zeros(T, n_states, n_obs)
    F_inv_v = zeros(T, n_obs)
    Kv = zeros(T, n_states)
    KZP = zeros(T, n_states, n_states)

    log2pi = T(log(2 * pi))
    has_nan = any(isnan, data)
    half_T = T(0.5)

    @inbounds for t in t_start:T_obs
        _small_mul_vec!(x_pred, G1_T, x)
        _small_mul!(G1P, G1_T, P)
        _small_mul_Bt!(P_pred, G1P, G1_T)
        for j in 1:n_states, i in 1:n_states
            P_pred[i, j] += RQR[i, j]
        end

        y_t = @view data[:, t]
        if has_nan && any(isnan, y_t)
            mask = .!isnan.(y_t)
            k = count(mask)
            if k == 0
                copyto!(x, x_pred)
                for j in 1:n_states, i in 1:n_states
                    P[i, j] = half_T * (P_pred[i, j] + P_pred[j, i])
                end
                continue
            end
            obs_idx = findall(mask)
            Z_sub = Z_T[obs_idx, :]
            H_sub = H_T[obs_idx, obs_idx]
            v_sub = Vector{T}(undef, k)
            Zx_sub = Z_sub * x_pred
            for ii in 1:k
                oi = obs_idx[ii]
                v_sub[ii] = T(y_t[oi]) - Zx_sub[ii] - d_T[oi]
            end
            ZP_sub = Z_sub * P_pred
            F_sub = ZP_sub * Z_sub' + H_sub
            for j in 1:k, i in 1:j-1
                avg = half_T * (F_sub[i, j] + F_sub[j, i])
                F_sub[i, j] = avg
                F_sub[j, i] = avg
            end
            FL_sub = zeros(T, k, k)
            ok, ld = _small_cholesky!(FL_sub, F_sub)
            if !ok
                for i in 1:k
                    F_sub[i, i] += T(1e-8)
                end
                ok, ld = _small_cholesky!(FL_sub, F_sub)
                ok || return T(-Inf)
            end
            Finv_v_sub = Vector{T}(undef, k)
            _small_chol_solve_vec!(Finv_v_sub, FL_sub, v_sub)
            quad = zero(T)
            for i in 1:k
                quad += v_sub[i] * Finv_v_sub[i]
            end
            ll += -half_T * (k * log2pi + ld + quad)
            PZ_sub = P_pred * Z_sub'
            K_sub = Matrix{T}(undef, n_states, k)
            _small_chol_rdiv!(K_sub, PZ_sub, FL_sub)
            x .= x_pred .+ K_sub * v_sub
            P .= P_pred .- K_sub * ZP_sub
            for j in 1:n_states, i in 1:j-1
                avg = half_T * (P[i, j] + P[j, i])
                P[i, j] = avg
                P[j, i] = avg
            end
        else
            _small_mul_vec!(Zx, Z_T, x_pred)
            for i in 1:n_obs
                v[i] = T(y_t[i]) - Zx[i] - d_T[i]
            end
            _small_mul!(ZP, Z_T, P_pred)
            _small_mul_Bt!(F, ZP, Z_T)
            for j in 1:n_obs, i in 1:n_obs
                F[i, j] += H_T[i, j]
            end
            for j in 1:n_obs, i in 1:j-1
                avg = half_T * (F[i, j] + F[j, i])
                F[i, j] = avg
                F[j, i] = avg
            end

            if n_obs == 1
                f11 = F[1, 1]
                f11v = ForwardDiff.value(f11)
                if !(f11v > zero(f11v)) || !isfinite(f11v)
                    f11 += T(1e-8)
                    f11v = ForwardDiff.value(f11)
                    (!(f11v > zero(f11v)) || !isfinite(f11v)) && return T(-Inf)
                end
                inv_f11 = one(T) / f11
                ld = log(f11)
                ll += -half_T * (log2pi + ld + v[1] * v[1] * inv_f11)
                _small_mul_Bt!(PZ, P_pred, Z_T)
                for i in 1:n_states
                    K[i, 1] = PZ[i, 1] * inv_f11
                end
            else
                ok, ld = _small_cholesky!(F_L, F)
                if !ok
                    for i in 1:n_obs
                        F[i, i] += T(1e-8)
                    end
                    ok, ld = _small_cholesky!(F_L, F)
                    ok || return T(-Inf)
                end
                _small_chol_solve_vec!(F_inv_v, F_L, v)
                quad = zero(T)
                for i in 1:n_obs
                    quad += v[i] * F_inv_v[i]
                end
                ll += -half_T * (n_obs * log2pi + ld + quad)
                _small_mul_Bt!(PZ, P_pred, Z_T)
                _small_chol_rdiv!(K, PZ, F_L)
            end

            _small_mul_vec!(Kv, K, v)
            for i in 1:n_states
                x[i] = x_pred[i] + Kv[i]
            end
            _small_mul!(KZP, K, ZP)
            for j in 1:n_states, i in 1:n_states
                P[i, j] = P_pred[i, j] - KZP[i, j]
            end
            for j in 1:n_states, i in 1:j-1
                avg = half_T * (P[i, j] + P[j, i])
                P[i, j] = avg
                P[j, i] = avg
            end
        end
    end
    return ll
end

"""
    to_state_space(ss::DSGEStateSpace{T}) -> StateSpaceModel{T}

Convert a [`DSGEStateSpace`](@ref) into a public [`StateSpaceModel`](@ref)
sharing the same `(G1, impact, Z, d, H, Q)` linear Gaussian representation.
"""
function to_state_space(ss::DSGEStateSpace{T}) where {T<:AbstractFloat}
    n_states = size(ss.G1, 1)
    RQR = ss.impact * ss.Q * ss.impact'
    P1 = if maximum(abs, eigvals(ss.G1)) >= one(T) - T(1e-6)
        _diffuse_initial_covariance(ss.G1, RQR)
    else
        _dlyap(ss.G1, RQR)
    end
    return StateSpaceModel(ss.Z, ss.H, ss.G1, ss.Q;
                           d=ss.d, c=zeros(T, n_states), R=ss.impact,
                           a1=zeros(T, n_states), P1=P1, init_mode=:explicit)
end

"""
    to_dsge_state_space(ssm::StateSpaceModel{T}) -> DSGEStateSpace{T}

Convert a [`StateSpaceModel`](@ref) into a [`DSGEStateSpace`](@ref) so both
linear Gaussian containers share the exact same Lyapunov/Kalman engine.
"""
function to_dsge_state_space(ssm::StateSpaceModel{T}) where {T<:AbstractFloat}
    return DSGEStateSpace{T}(Matrix{T}(ssm.Tt), Matrix{T}(ssm.R), Matrix{T}(ssm.Z),
                             Vector{T}(ssm.d), Matrix{T}(ssm.H), Matrix{T}(ssm.Q))
end
