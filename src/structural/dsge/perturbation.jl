# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Second- and third-order perturbation solver for DSGE models.

Implements the Schmitt-Grohe & Uribe (2004) method for computing second-order
approximations to the policy functions of DSGE models. The decision rules take
the form:

    z_t = z_ss + f_v * v_t + (1/2) * f_vv * (v_t kron v_t) + (1/2) * f_ss * sigma^2

where v_t = [x_{t-1}; epsilon_t] is the innovations vector containing lagged states
and current shocks, and f_v, f_vv, f_ss are the first-order, second-order, and
variance correction coefficients respectively.

References:
- Schmitt-Grohe, S. & Uribe, M. (2004). "Solving Dynamic General Equilibrium Models
  Using a Second-Order Approximation to the Policy Function." Journal of Economic
  Dynamics and Control, 28(4), 755-775.
- Kim, J., Kim, S., Schaumburg, E., & Sims, C. A. (2008). "Calculating and Using
  Second-Order Accurate Solutions of Discrete Time Dynamic Equilibrium Models."
  Journal of Economic Dynamics and Control, 32(11), 3397-3414.
"""

# =============================================================================
# perturbation_solver — main entry point
# =============================================================================

"""
    perturbation_solver(spec::_CompiledSpec{T}; order::Int=2, method::Symbol=:gensys) → PerturbationSolution{T}

Compute a perturbation approximation to the policy functions of a DSGE model.

# Arguments
- `spec` — DSGE model specification (must have computed steady state)

# Keyword Arguments
- `order::Int=2` — perturbation order (1, 2, or 3)
- `method::Symbol=:gensys` — first-order solver (`:gensys` or `:blanchard_kahn`)
- `sylvester_method::Symbol=:auto` — solver for the order-2/3 Kronecker-Sylvester systems.
  `:auto` uses the generalized-Schur (Kamenik 2005) solver and falls back to `:dense`/`:gmres`
  if it does not certify; `:kamenik`, `:dense`, `:gmres` force one path. See
  `_solve_kronecker_sylvester`.
- `sylvester_tol::T=1e-8` — relative residual the generalized-Schur solve must reach before it
  is accepted; above this, `:auto` falls back and `:kamenik` warns
- `gmres_tol::T=1e-8` — relative tolerance for the matrix-free GMRES Sylvester solve, used only
  on the `:gmres` fallback path; a warning is emitted if it is not reached
  within `gmres_max_outer` restarts
- `gmres_max_outer::Int=20` — maximum GMRES outer (restart) iterations

# Returns
A `PerturbationSolution{T}` containing the policy function coefficients:
- Order 1: `gx` (ny x nv), `hx` (nx x nv) where nv = nx + n_epsilon
- Order 2: additionally `gxx`, `hxx` (nv^2 columns), `g_sigma_sigma`, `h_sigma_sigma`
- Order 3: additionally `gxxx`, `hxxx` (nv^3 columns), `gσσx`, `hσσx`, `gσσσ`, `hσσσ`

# Algorithm
1. Solve the first-order system via gensys/BK to get G1, impact
2. Partition variables into states (x) and controls (y) via Gamma1
3. Build the innovations vector v = [x_{t-1}; epsilon_t] and mapping matrices
4. For order >= 2: compute Hessians, assemble the Kronecker system, solve for f_vv
5. Solve the sigma^2 correction: f_sigma_sigma

# References
- Schmitt-Grohe & Uribe (2004), JEDC 28(4), 755-775.
- Kim, Kim, Schaumburg & Sims (2008), JEDC 32(11), 3397-3414.
"""
function perturbation_solver(spec::_CompiledSpec{T};
                              order::Int=2,
                              method::Symbol=:gensys,
                              gmres_tol::T=default_abstol(T),
                              gmres_max_outer::Int=20,
                              sylvester_method::Symbol=:auto,
                              sylvester_tol::T=default_abstol(T),
                              allow_indeterminate::Bool=false) where {T<:AbstractFloat}
    order in (1, 2, 3) || throw(ArgumentError("order must be 1, 2, or 3; got $order"))
    isempty(spec.steady_state) &&
        throw(ArgumentError("Must compute steady state first (call compute_steady_state)"))

    # -------------------------------------------------------------------------
    # Step 1: Solve first-order system
    # -------------------------------------------------------------------------
    method in (:gensys, :blanchard_kahn) || throw(ArgumentError(
        "perturbation_solver: method must be :gensys or :blanchard_kahn; got :$method"))
    ld, f_lead = _linearize_with_lead(spec)

    # Reuse first-order Jacobians computed once in _linearize_with_lead (#998)
    f_0, f_1, f_eps, _ = _extract_raw_jacobians(ld)
    qz_result = _solve_qz_quadratic(f_0, f_1, f_lead, f_eps)

    scale = max(norm(f_0, Inf), norm(f_1, Inf), norm(f_lead, Inf), one(T))
    div_pert = _qz_default_div(T)
    resid_tol = default_abstol(T)
    g_finite = all(isfinite, qz_result.G)
    qz_ok = g_finite && all(isfinite, qz_result.impact) &&
            qz_result.residual < resid_tol * scale &&
            maximum(abs, eigvals(qz_result.G); init=zero(T)) < div_pert

    uc_ok = false
    local uc_result
    if method === :gensys && !qz_ok && qz_result.eu[1] == 1 && qz_result.eu[2] == 1
        try
            # Reuse the first-order Jacobians already computed above (#225, #1054, #1084).
            uc_result = _solve_undetermined_coefficients(spec; f_0=f_0, f_1=f_1,
                                                         f_lead=f_lead, f_eps=f_eps)
            resid_uc = (f_0 + f_lead * uc_result.G1) * uc_result.G1 + f_1
            # Accept the UC solvent only if it is also stable — a converged-but-explosive G1
            # must fall back to the stable QZ solvent (#213).
            uc_ok = maximum(abs.(resid_uc); init=zero(T)) < resid_tol * scale && uc_result.converged &&
                    maximum(abs.(uc_result.eigenvalues); init=zero(T)) < div_pert
        catch
        end
    end

    G1 = uc_ok ? uc_result.G1 : qz_result.G
    impact = uc_ok ? uc_result.impact : qz_result.impact
    eu = qz_result.eu

    if !allow_indeterminate && (eu[1] != 1 || eu[2] != 1)
        reason = eu[1] == 0 ? "no stable equilibrium exists (eu=$(eu))" :
                              "equilibrium is indeterminate / non-unique (eu=$(eu))"
        throw(DSGESolveError(
            "perturbation_solver: first-order model is not determinate — $reason. " *
            "Check Blanchard–Kahn / Sims determinacy conditions (or pass allow_indeterminate=true to override)."))
    end
    if !all(isfinite, G1) || !all(isfinite, impact)
        throw(DSGESolveError(
            "perturbation_solver: first-order solution produced non-finite policy matrices (eu=$(eu))."))
    end

    n = spec.n_endog
    n_eps = spec.n_exog

    # -------------------------------------------------------------------------
    # Step 2: Partition into states and controls
    # -------------------------------------------------------------------------
    state_idx, control_idx = _state_control_indices(ld)
    nx = length(state_idx)
    ny = length(control_idx)
    nv = nx + n_eps  # dimension of innovations vector v = [x_{t-1}; epsilon_t]

    # -------------------------------------------------------------------------
    # Step 3: Build first-order coefficient matrices in v-space
    # -------------------------------------------------------------------------
    # From the first-order solution y_t = G1 * y_{t-1} + impact * eps_t,
    # extract the partitioned form:
    #   x_t = hx * v_t  (state transition in v-space)
    #   y_t = gx * v_t  (control decision rule in v-space)
    # where v_t = [x_{t-1}; eps_t]

    # hx: state part (nx x nv)
    hx = zeros(T, nx, nv)
    if nx > 0
        hx[:, 1:nx] = G1[state_idx, state_idx]      # state-to-state
        hx[:, nx+1:nv] = impact[state_idx, :]        # shock-to-state
    end

    # gx: control part (ny x nv)
    gx = zeros(T, ny, nv)
    if ny > 0
        gx[:, 1:nx] = G1[control_idx, state_idx]     # state-to-control
        gx[:, nx+1:nv] = impact[control_idx, :]       # shock-to-control
    end

    # fv: full first-order in v-space (n x nv), ordered [state; control]
    # Reorder so rows correspond to [state_idx; control_idx]
    fv = zeros(T, n, nv)
    for (row, si) in enumerate(state_idx)
        fv[si, :] = hx[row, :]
    end
    for (row, ci) in enumerate(control_idx)
        fv[ci, :] = gx[row, :]
    end

    # eta: shock loading in v-space (nv x n_eps)
    # v_t = [x_{t-1}; eps_t], so shocks load into the bottom block
    eta = zeros(T, nv, n_eps)
    if n_eps > 0
        eta[nx+1:nv, :] = Matrix{T}(I, n_eps, n_eps)
    end

    # M: augmented transition matrix (nv x nv)
    # v_{t+1} = M * v_t + eta * eps_{t+1}
    # The state part of v_{t+1} is x_t = hx * v_t
    # The shock part of v_{t+1} is eps_{t+1} (independent, zero in expectation)
    M = zeros(T, nv, nv)
    if nx > 0
        M[1:nx, :] = hx   # state transition
    end
    # Bottom block (shock rows) is zero: E[eps_{t+1}|v_t] = 0

    # -------------------------------------------------------------------------
    # Build first-order solution and return if order == 1
    # -------------------------------------------------------------------------
    if order == 1
        return PerturbationSolution{T}(
            1,
            gx, hx,
            nothing, nothing, nothing, nothing,          # second-order
            nothing, nothing, nothing, nothing, nothing, nothing,  # third-order
            eta, spec.steady_state, state_idx, control_idx,
            eu, :perturbation, spec, ld
        )
    end

    # -------------------------------------------------------------------------
    # Step 4: Second-order — sparse per-equation Hessians & Kronecker RHS
    # -------------------------------------------------------------------------
    y_ss = spec.steady_state
    nz_h = _sparse_hessian_entries(spec, y_ss)

    # Build argument-slot-to-v mapping matrices stacked in global v = [cur; lag; lead; shock] order:
    #   :current (1:n)      -> C_v = fv (n x nv)
    #   :lag     (n+1:2n)   -> L_v (n x nv)
    #   :lead    (2n+1:3n)  -> F_v = fv * M (n x nv)
    #   :shock   (3n+1:N)   -> E_v (n_eps x nv)
    L_v = zeros(T, n, nv)
    for (local_j, si) in enumerate(state_idx)
        L_v[si, local_j] = one(T)
    end
    C_v = fv
    F_v = fv * M
    E_v = zeros(T, n_eps, nv)
    if n_eps > 0
        E_v[:, nx+1:nv] = Matrix{T}(I, n_eps, n_eps)
    end
    N_arg = 3n + n_eps
    D_full = vcat(C_v, L_v, F_v, E_v)   # N_arg × nv
    nz_D_cols = Vector{Vector{Int}}(undef, N_arg)
    for row in 1:N_arg
        nz_D_cols[row] = Int[p for p in 1:nv if !iszero(D_full[row, p])]
    end

    # Sparse accumulation of RHS: n × nv²
    RHS = zeros(T, n, nv * nv)
    @inbounds for (eq, a, b, hval) in nz_h
        cols_a = nz_D_cols[a]
        cols_b = nz_D_cols[b]
        (isempty(cols_a) || isempty(cols_b)) && continue
        for p in cols_a
            h_dap = hval * D_full[a, p]
            base = (p - 1) * nv
            for q in cols_b
                RHS[eq, base + q] += h_dap * D_full[b, q]
            end
        end
    end

    # -------------------------------------------------------------------------
    # Step 5: Solve the second-order Kronecker system
    # -------------------------------------------------------------------------
    # The system is: [I_nv^2 kron f_c + kron(M,M)' kron f_f] * vec(f_vv) = -vec(RHS)
    #
    # where f_c = df/dz_t and f_f = df/dz_{t+1} are the Jacobians of the residual
    # with respect to current and lead variables.
    #
    # In Sims notation:
    #   Gamma0 * z_t = Gamma1 * z_{t-1} + Psi * eps_t + Pi * eta_t
    #   => f(z_{t+1}, z_t, z_{t-1}, eps_t) = 0
    #
    # The Jacobians we need: f_c = -(Gamma0^{-1} style), but more precisely,
    # f_c is the derivative of the residual w.r.t. z_t (= f_0 from linearize)
    # and f_f is the derivative w.r.t. z_{t+1} (= f_lead from linearize).

    f_c = f_0      # n x n  (df/dz_t, reused from _linearize_with_lead)
    f_f = f_lead   # n x n  (df/dz_{t+1}, reused from _linearize_with_lead)

    # LHS coefficient matrix: size (n * nv^2) x (n * nv^2)
    # [I_{nv^2} kron f_c + kron(M,M) kron f_f] * vec(fvv) = -vec(RHS)
    #
    # More carefully: fvv is n x nv^2. The system stacks all n equations.
    # For each equation i and each (p,q) pair:
    #   sum_r f_c[i,r] * fvv[r, (p-1)*nv+q]
    #   + sum_r f_f[i,r] * sum_{s,t} fvv[r, (s-1)*nv+t] * M[s,p] * M[t,q]
    #   = -RHS[i, (p-1)*nv+q]
    #
    # In Kronecker form: (I_{nv^2} kron f_c + kron(M',M') kron f_f) vec(fvv) = -vec(RHS)
    # Since kron(M,M) maps (v kron v)_{t+1} to (v kron v)_t, the correct form is:
    # (I_{nv^2} kron f_c + kron(M,M)^T kron f_f) * vec(fvv) = -vec(RHS)
    #
    # Actually, following SGU(2004) more carefully:
    # The equation for the second-order terms is:
    #   f_c * fvv + f_f * fvv * kron(M, M) = -RHS
    # where fvv is n x nv^2, RHS is n x nv^2.
    #
    # Vectorizing: vec(A * X * B) = (B' kron A) * vec(X)
    # vec(f_c * fvv) = (I_{nv^2} kron f_c) * vec(fvv)
    # vec(f_f * fvv * kron(M,M)) = (kron(M,M)' kron f_f) * vec(fvv)
    #
    # So: [(I_{nv^2} kron f_c) + (kron(M,M)' kron f_f)] * vec(fvv) = -vec(RHS)

    G_state = zeros(T, n, n)
    if nx > 0
        G_state[:, state_idx] = fv[:, 1:nx]
    end
    f_c_eff = f_c + f_f * G_state

    nv2 = nv * nv

    # Precompute pure-state Kamenik factors & LU(f_c_eff) once for reuse across Order 2,
    # Order 3, and σ²v (#1053). Because M = [M_x M_ε; 0 0] has zero bottom shock rows,
    # the Sylvester coupling lives purely on the nx-dimensional state subspace; all
    # state-shock and shock-shock blocks follow by direct BLAS-3 back-substitution.
    use_state_compress = (sylvester_method === :auto || sylvester_method === :kamenik) && nv > 0
    M_x = nx > 0 ? Matrix{T}(hx[:, 1:nx]) : zeros(T, 0, 0)
    M_eps = (nx > 0 && n_eps > 0) ? Matrix{T}(hx[:, nx+1:nv]) : zeros(T, nx, n_eps)
    F_A_eff = nothing
    kamenik_state_fac = nothing
    if use_state_compress
        if n_eps > 0
            F_try = lu(f_c_eff; check=false)
            if issuccess(F_try)
                dU = abs.(diag(F_try.U))
                dmax = maximum(dU; init=zero(T))
                dmin = minimum(dU; init=zero(T))
                if dmax > zero(T) && dmin > T(1e-12) * dmax
                    F_A_eff = F_try
                else
                    use_state_compress = false
                end
            else
                use_state_compress = false
            end
        end
        if use_state_compress && nx > 0
            kamenik_state_fac = _kamenik_factors(f_c_eff, f_f, M_x)
            if kamenik_state_fac === nothing
                use_state_compress = false
            end
        end
    end

    if nv > 0
        fvv_c = use_state_compress ?
                _solve_order2_compressed(f_c_eff, f_f, M_x, M_eps, RHS, nx, n_eps,
                                         kamenik_state_fac, F_A_eff, sylvester_tol) :
                nothing
        if fvv_c !== nothing
            fvv = fvv_c
        else
            # Matrix-free Kronecker power: never forms kron(M,M) (nv²×nv²) on the GMRES path (#225).
            # Exact SGU (2004) eq. (25) LHS: (f_c + f_f * G_state) * fvv + f_f * fvv * (M ⊗ M) = -RHS
            fvv = _solve_kronecker_sylvester(f_c_eff, f_f, M, RHS, n, nv2, 2;
                                             gmres_tol=gmres_tol, gmres_max_outer=gmres_max_outer,
                                             sylvester_method=sylvester_method,
                                             sylvester_tol=sylvester_tol)
        end
    else
        fvv = zeros(T, n, 0)
    end

    # -------------------------------------------------------------------------
    # Step 6: Solve the sigma^2 correction
    # -------------------------------------------------------------------------
    # (f_c + f_f) * f_sigma_sigma = -f_f * fvv * vec(eta * eta')
    #
    # eta * eta' is nv x nv. Its vec is nv^2 x 1.
    # fvv * vec(eta * eta') gives an n x 1 vector.

    eta_outer = eta * eta'   # nv x nv
    fe = n_eps > 0 ? (C_v * eta) : zeros(T, n, 0)
    impact_cov = n_eps > 0 ? (fe * fe') : zeros(T, n, n)
    fvv_eta_vec = nv > 0 ? (fvv * vec(eta_outer)) : zeros(T, n)
    if nv > 0
        rhs_sigma = -f_f * fvv_eta_vec
        if n_eps > 0
            @inbounds for (eq, a, b, hval) in nz_h
                if 2n < a <= 3n && 2n < b <= 3n
                    rhs_sigma[eq] -= hval * impact_cov[a - 2n, b - 2n]
                end
            end
        end
    else
        rhs_sigma = zeros(T, n)
    end

    lhs_sigma = f_c_eff + f_f
    f_sigma_sigma = lhs_sigma \ rhs_sigma   # n x 1

    # -------------------------------------------------------------------------
    # Step 7: Partition fvv and f_sigma_sigma into state/control blocks
    # -------------------------------------------------------------------------
    hxx = fvv[state_idx, :]       # nx x nv^2
    gxx = fvv[control_idx, :]     # ny x nv^2
    h_sigma_sigma = f_sigma_sigma[state_idx]    # nx
    g_sigma_sigma = f_sigma_sigma[control_idx]  # ny

    # Handle edge case: if nx == 0, produce empty matrices
    if nx == 0
        hxx = zeros(T, 0, nv2)
        h_sigma_sigma = zeros(T, 0)
    end
    if ny == 0
        gxx = zeros(T, 0, nv2)
        g_sigma_sigma = zeros(T, 0)
    end

    # -------------------------------------------------------------------------
    # Return for order == 2
    # -------------------------------------------------------------------------
    if order == 2
        return PerturbationSolution{T}(
            2,
            gx, hx,
            gxx, hxx, g_sigma_sigma, h_sigma_sigma,         # second-order
            nothing, nothing, nothing, nothing, nothing, nothing,  # third-order
            eta, spec.steady_state, state_idx, control_idx,
            eu, :perturbation, spec, ld
        )
    end

    # =====================================================================
    # Third-order perturbation (order == 3)
    # =====================================================================

    # -------------------------------------------------------------------------
    # Step 8: Sparse per-equation third derivatives & sparse RHS_3 assembly
    # -------------------------------------------------------------------------
    nz_d3 = _sparse_third_entries(spec, y_ss)

    nv3 = nv * nv * nv
    RHS_3 = zeros(T, n, nv3)

    # (A) Pure third-derivative contributions via nonzero sparse entries
    @inbounds for (eq, a, b, c, dval) in nz_d3
        ca = nz_D_cols[a]
        cb = nz_D_cols[b]
        cc = nz_D_cols[c]
        (isempty(ca) || isempty(cb) || isempty(cc)) && continue
        for p in ca
            dp = dval * D_full[a, p]
            p_base = (p - 1) * nv
            for q in cb
                dpq = dp * D_full[b, q]
                pq_base = (p_base + (q - 1)) * nv
                for r in cc
                    RHS_3[eq, pq_base + r] += dpq * D_full[c, r]
                end
            end
        end
    end

    # (B) Mixed Hessian × second-order interaction terms (only :current and :lead slots have D2)
    # Exact SGU/Andreasen second derivative of y_{t+1}(v_t): D2_lead = G_state * fvv + fvv * (M ⊗ M)
    D2_current = fvv                                         # n × nv²
    D2_lead = G_state * fvv + _apply_kron_power(fvv, M, 2)   # n × nv²

    hd2_map = Dict{Tuple{Int,Int}, Vector{T}}()
    @inbounds for (eq, a, b, hval) in nz_h
        isempty(nz_D_cols[b]) && continue
        if 1 <= a <= n
            key = (eq, b)
            acc = get!(hd2_map, key) do
                zeros(T, nv2)
            end
            for st in 1:nv2
                acc[st] += hval * D2_current[a, st]
            end
        elseif 2n < a <= 3n
            a_loc = a - 2n
            key = (eq, b)
            acc = get!(hd2_map, key) do
                zeros(T, nv2)
            end
            for st in 1:nv2
                acc[st] += hval * D2_lead[a_loc, st]
            end
        end
    end

    @inbounds for ((eq, b), acc) in hd2_map
        cb = nz_D_cols[b]
        for r in cb
            Db_br = D_full[b, r]
            for s in 1:nv
                s_base = (s - 1) * nv
                for t in 1:nv
                    val = acc[s_base + t] * Db_br
                    iszero(val) && continue
                    col_str = (s_base + (t - 1)) * nv + r
                    col_srt = (s_base + (r - 1)) * nv + t
                    col_rst = ((r - 1) * nv + (s - 1)) * nv + t
                    RHS_3[eq, col_str] += val
                    RHS_3[eq, col_srt] += val
                    RHS_3[eq, col_rst] += val
                end
            end
        end
    end

    # (C) State-composition term in y_{t+1}(v_t) from 0.5 * fvv * (v_{t+1} ⊗ v_{t+1})
    # where v_{t+1} = M*v_t + 0.5 * E_x * hxx * (v_t ⊗ v_t) + ...
    if nx > 0 && nv > 0
        A_comp = zeros(T, n, nx * nv)
        @inbounds for x in 1:nx, c in 1:nv
            col_xc = (x - 1) * nv + c
            for u in 1:nv
                Muc = M[u, c]
                iszero(Muc) && continue
                col_xu = (x - 1) * nv + u
                col_ux = (u - 1) * nv + x
                half_Muc = T(0.5) * Muc
                for i in 1:n
                    A_comp[i, col_xc] += half_Muc * (fvv[i, col_xu] + fvv[i, col_ux])
                end
            end
        end
        fA = f_f * A_comp   # n × (nx * nv)
        @inbounds for p in 1:nv
            p_base = (p - 1) * nv
            for q in 1:nv
                pq_idx = p_base + q
                pq_base = (pq_idx - 1) * nv
                for r in 1:nv
                    col3 = pq_base + r
                    pr_idx = p_base + r
                    qr_idx = (q - 1) * nv + r
                    for x in 1:nx
                        x_off = (x - 1) * nv
                        h_pq = hxx[x, pq_idx]
                        h_pr = hxx[x, pr_idx]
                        h_qr = hxx[x, qr_idx]
                        if !iszero(h_pq)
                            c_r = x_off + r
                            for i in 1:n
                                RHS_3[i, col3] += fA[i, c_r] * h_pq
                            end
                        end
                        if !iszero(h_pr)
                            c_q = x_off + q
                            for i in 1:n
                                RHS_3[i, col3] += fA[i, c_q] * h_pr
                            end
                        end
                        if !iszero(h_qr)
                            c_p = x_off + p
                            for i in 1:n
                                RHS_3[i, col3] += fA[i, c_p] * h_qr
                            end
                        end
                    end
                end
            end
        end
    end

    # -------------------------------------------------------------------------
    # Step 9: Solve the third-order Kronecker system for fvvv
    # -------------------------------------------------------------------------
    if nv > 0
        fvvv_c = use_state_compress ?
                 _solve_order3_compressed(f_c_eff, f_f, M_x, M_eps, RHS_3, nx, n_eps,
                                          kamenik_state_fac, F_A_eff, sylvester_tol) :
                 nothing
        if fvvv_c !== nothing
            fvvv = fvvv_c
        else
            fvvv = _solve_kronecker_sylvester(f_c_eff, f_f, M, RHS_3, n, nv3, 3;
                                              gmres_tol=gmres_tol, gmres_max_outer=gmres_max_outer,
                                              sylvester_method=sylvester_method,
                                              sylvester_tol=sylvester_tol)
        end
    else
        fvvv = zeros(T, n, 0)
    end

    # -------------------------------------------------------------------------
    # Step 10: Exact σ²v correction (f_σσv) — Andreasen (2012) / SGU (2004)
    # -------------------------------------------------------------------------
    # [I_nv ⊗ f_c + M' ⊗ f_f] vec(f_σσv) = -vec(RHS_σσv)
    RHS_sigma_v = zeros(T, n, nv)

    if nv > 0 && n_eps > 0
        # Term 1: f_f * (Σ_{q,r,s} fvvv[:, ((q-1)*nv + r-1)*nv + s] * eta_outer[q,r] * M[s,p])
        fvvv_eta = zeros(T, n, nv)
        @inbounds for q in 1:nv, r in 1:nv
            eo_qr = eta_outer[q, r]
            iszero(eo_qr) && continue
            qr_base = ((q - 1) * nv + (r - 1)) * nv
            for s in 1:nv
                col3 = qr_base + s
                for i in 1:n
                    fvvv_eta[i, s] += fvvv[i, col3] * eo_qr
                end
            end
        end
        RHS_sigma_v .+= f_f * (fvvv_eta * M)

        # Term 1b: f_f * (0.5 * Σ_{s,u} fvv[:, (s,u)] * (v_σσ[s]*M[u,p] + M[s,p]*v_σσ[u]))
        if nx > 0
            fvv_vss_M = zeros(T, n, nv)
            @inbounds for p in 1:nv
                for s in 1:nx
                    hs = h_sigma_sigma[s]
                    iszero(hs) && continue
                    for u in 1:nv
                        Mup = M[u, p]
                        iszero(Mup) && continue
                        col_su = (s - 1) * nv + u
                        col_us = (u - 1) * nv + s
                        w = T(0.5) * hs * Mup
                        for i in 1:n
                            fvv_vss_M[i, p] += w * (fvv[i, col_su] + fvv[i, col_us])
                        end
                    end
                end
            end
            RHS_sigma_v .+= f_f * fvv_vss_M
        end

        # Term 2: Hessian × (w_σσ, w_v), where w_σσ_lead = (I + G_state)*f_σσ + f_vv * vec(η η')
        f_ss_cur = f_sigma_sigma
        f_ss_lead = f_sigma_sigma .+ (G_state * f_sigma_sigma) .+ fvv_eta_vec
        @inbounds for (eq, a, b, hval) in nz_h
            fss_a = if 1 <= a <= n
                f_ss_cur[a]
            elseif 2n < a <= 3n
                f_ss_lead[a - 2n]
            else
                zero(T)
            end
            iszero(fss_a) && continue
            hf = hval * fss_a
            for p in nz_D_cols[b]
                RHS_sigma_v[eq, p] += hf * D_full[b, p]
            end
        end

        # Term 3: Hessian H_{lead,lead} × (Z_{vσ,m}, f_{e,m}) — stochastic-volatility channel
        # Z_{vσ,m}[:, p] = 0.5 * Σ_{s,u} fvv[:, (s-1)*nv + u] * (M[s,p]*η[u,m] + η[s,m]*M[u,p])
        #                = Σ_{s,u} fvv[:, (s-1)*nv + u] * M[s,p] * η[u,m] (by fvv symmetry, symmetrized explicitly)
        H_ll_entries = Tuple{Int,Int,Int,T}[]
        for (eq, a, b, hval) in nz_h
            if 2n < a <= 3n && 2n < b <= 3n
                push!(H_ll_entries, (eq, a - 2n, b - 2n, hval))
            end
        end
        if !isempty(H_ll_entries)
            for m in 1:n_eps
                # Compute Z_{vσ,m} (n × nv)
                Z_m = zeros(T, n, nv)
                u_m = nx + m   # η[:, m] is unit vector e_{nx + m}
                @inbounds for p in 1:nv
                    for s in 1:nv
                        Msp = M[s, p]
                        iszero(Msp) && continue
                        col_su = (s - 1) * nv + u_m
                        col_us = (u_m - 1) * nv + s
                        half_Msp = T(0.5) * Msp
                        for j in 1:n
                            Z_m[j, p] += half_Msp * (fvv[j, col_su] + fvv[j, col_us])
                        end
                    end
                end
                @inbounds for (eq, j, k, hval) in H_ll_entries
                    fe_km = fe[k, m]
                    iszero(fe_km) && continue
                    coeff = T(2) * hval * fe_km
                    for p in 1:nv
                        RHS_sigma_v[eq, p] += coeff * Z_m[j, p]
                    end
                end
            end
        end

        # Term 4: D3_{lead, lead, b} × (impact_cov, D_full[b, p])
        @inbounds for (eq, a, b, c, dval) in nz_d3
            if 2n < a <= 3n && 2n < b <= 3n
                ic = impact_cov[a - 2n, b - 2n]
                iszero(ic) && continue
                dic = dval * ic
                for p in nz_D_cols[c]
                    RHS_sigma_v[eq, p] += dic * D_full[c, p]
                end
            end
        end
    end

    # Solve: [I_nv ⊗ (f_c + f_f*G_state) + M' ⊗ f_f] vec(f_σσv) = -vec(RHS_σσv) via Kamenik / dense Sylvester
    if nv > 0
        f_sv_c = use_state_compress ?
                 _solve_order1_compressed(f_c_eff, f_f, M_x, M_eps, RHS_sigma_v, nx, n_eps,
                                          kamenik_state_fac, F_A_eff, sylvester_tol) :
                 nothing
        if f_sv_c !== nothing
            f_sigma_v = f_sv_c
        else
            f_sigma_v = _solve_kronecker_sylvester(f_c_eff, f_f, M, RHS_sigma_v, n, nv, 1;
                                                   gmres_tol=gmres_tol, gmres_max_outer=gmres_max_outer,
                                                   sylvester_method=sylvester_method,
                                                   sylvester_tol=sylvester_tol)
        end
    else
        f_sigma_v = zeros(T, n, 0)
    end

    # -------------------------------------------------------------------------
    # Step 11: σ³ correction — zero for Gaussian shocks
    # -------------------------------------------------------------------------
    f_sigma3 = zeros(T, n)

    # -------------------------------------------------------------------------
    # Step 12: Partition into state/control blocks
    # -------------------------------------------------------------------------
    hxxx = fvvv[state_idx, :]            # nx × nv³
    gxxx = fvvv[control_idx, :]          # ny × nv³
    h_sigma_x = f_sigma_v[state_idx, :]  # nx × nv
    g_sigma_x = f_sigma_v[control_idx, :] # ny × nv
    h_sigma3 = f_sigma3[state_idx]       # nx
    g_sigma3 = f_sigma3[control_idx]     # ny

    # Handle edge cases
    if nx == 0
        hxxx = zeros(T, 0, nv3)
        h_sigma_x = zeros(T, 0, nv)
        h_sigma3 = zeros(T, 0)
    end
    if ny == 0
        gxxx = zeros(T, 0, nv3)
        g_sigma_x = zeros(T, 0, nv)
        g_sigma3 = zeros(T, 0)
    end

    return PerturbationSolution{T}(
        3,
        gx, hx,
        gxx, hxx, g_sigma_sigma, h_sigma_sigma,         # second-order
        gxxx, hxxx, g_sigma_x, h_sigma_x, g_sigma3, h_sigma3,  # third-order
        eta, spec.steady_state, state_idx, control_idx,
        eu, :perturbation, spec, ld
    )
end


# =============================================================================
# Helper: look up Hessian with automatic transposition
# =============================================================================

"""
    _lookup_hessian(hessians, a, b) → Union{Nothing, Array{T,3}}

Look up Hessian H_{a,b} from the dictionary computed by `_compute_all_hessians`.
If (a,b) is stored directly, return it. If (b,a) is stored, return the transposed
tensor (swap axes 2 and 3). Returns `nothing` if neither is found.
"""
function _lookup_hessian(hessians::Dict{Tuple{Symbol,Symbol}, Array{T,3}},
                          a::Symbol, b::Symbol) where {T}
    if haskey(hessians, (a, b))
        return hessians[(a, b)]
    elseif haskey(hessians, (b, a))
        # H_{b,a}[i,j,k] is stored; H_{a,b}[i,j,k] = H_{b,a}[i,k,j]
        H_ba = hessians[(b, a)]
        return permutedims(H_ba, (1, 3, 2))
    else
        return nothing
    end
end


# =============================================================================
# Helper: accumulate Kronecker RHS contribution from one Hessian block
# =============================================================================

"""
    _accumulate_kronecker_rhs!(RHS, H, Da, Db, n, dim_a, dim_b, nv)

Accumulate the contribution of one Hessian block H (n x dim_a x dim_b) and
its associated mapping matrices Da (dim_a x nv), Db (dim_b x nv) into the
RHS matrix (n x nv^2).

For each equation i and each (p,q) pair in the innovations-space Kronecker product:
    RHS[i, (p-1)*nv + q] += sum_{j,k} H[i,j,k] * Da[j,p] * Db[k,q]

This is equivalent to: RHS += H_matricized * kron(Da, Db) but computed without
forming the full Kronecker product.
"""
function _accumulate_kronecker_rhs!(RHS::Matrix{T},
                                     H::Array{T,3},
                                     Da::Matrix{T}, Db::Matrix{T},
                                     n::Int, dim_a::Int, dim_b::Int,
                                     nv::Int) where {T}
    # Efficient implementation: contract H with Da and Db
    # Step 1: Contract H with Da along axis 2: tmp[i,p,k] = sum_j H[i,j,k] * Da[j,p]
    # Step 2: Contract tmp with Db along axis 3: result[i,p,q] = sum_k tmp[i,p,k] * Db[k,q]
    # Step 3: Map (p,q) -> column index (p-1)*nv + q

    # For small models, direct loop is efficient and avoids large temporary allocations.
    # For medium models, we use a matricized approach.

    if nv == 0
        return
    end

    # Matricized approach: reshape H to (n, dim_a * dim_b), compute
    # H_mat * kron(Da, Db) which gives (n, nv * nv)
    # But kron(Da, Db) is (dim_a * dim_b) x (nv * nv), which can be large.
    # Instead, use the two-step contraction.

    # Step 1: H_Da[i, :, k] = H[i, :, k]' * Da[:, :] for each k
    # => H_Da is n x nv x dim_b
    # Reshape H to (n * dim_b, dim_a) and multiply by Da to get (n * dim_b, nv)
    # Then reshape to (n, dim_b, nv) and permute.

    # More directly: H is n x dim_a x dim_b
    # H_reshaped = reshape(H, n, dim_a, dim_b)
    # Contract axis 2 with Da:
    #   tmp[i, p, k] = sum_j H[i, j, k] * Da[j, p]

    # Using matrix multiplication: for each k, tmp[:, :, k] = H[:, :, k] * Da
    # But this requires n * dim_b matrix multiplications.

    # Better: reshape H to (n, dim_a * dim_b), multiply by kron(I_dim_b, Da)
    # That's expensive. Let's use the loop approach for small/medium models.

    # Threshold: if nv <= 30, use direct loops; otherwise use batched matmul
    if nv <= 30 || (dim_a * dim_b <= 400)
        # Direct accumulation with loops
        @inbounds for p in 1:nv
            for q in 1:nv
                col = (p - 1) * nv + q
                for i in 1:n
                    s = zero(T)
                    for j in 1:dim_a
                        Da_jp = Da[j, p]
                        iszero(Da_jp) && continue
                        for k in 1:dim_b
                            Db_kq = Db[k, q]
                            iszero(Db_kq) && continue
                            s += H[i, j, k] * Da_jp * Db_kq
                        end
                    end
                    RHS[i, col] += s
                end
            end
        end
    else
        # Batched approach for larger models:
        # tmp = H matricized * kron(Da, Db)
        # H_mat is n x (dim_a * dim_b), kron(Da, Db) is (dim_a * dim_b) x nv^2
        H_mat = reshape(H, n, dim_a * dim_b)
        DaDb = kron(Da, Db)  # (dim_a * dim_b) x nv^2
        RHS .+= H_mat * DaDb
    end

    return nothing
end


# =============================================================================
# Third-order helpers
# =============================================================================

"""
    _compute_all_third_derivatives(spec::_CompiledSpec{T}, y_ss::Vector{T})
        → Dict{Tuple{Symbol,Symbol,Symbol}, Array{T,4}}

Compute all 20 unique third-derivative tensors for the 4 argument slots
{current, lag, lead, shock}. Only canonical orderings (a ≤ b ≤ c) are computed;
other orderings can be obtained by axis permutation via `_lookup_third_derivative`.
"""
function _compute_all_third_derivatives(spec::_CompiledSpec{T}, y_ss::Vector{T}) where {T}
    D3full = _full_third(spec, y_ss)           # build the full tensor ONCE, slice all blocks
    slots = [:current, :lag, :lead, :shock]
    result = Dict{Tuple{Symbol,Symbol,Symbol}, Array{T,4}}()

    for a in 1:length(slots)
        s1 = slots[a]; o1 = _slot_offset(spec, s1); d1 = _slot_dim(spec, s1)
        for b in a:length(slots)
            s2 = slots[b]; o2 = _slot_offset(spec, s2); d2 = _slot_dim(spec, s2)
            for c in b:length(slots)
                s3 = slots[c]; o3 = _slot_offset(spec, s3); d3 = _slot_dim(spec, s3)
                result[(s1, s2, s3)] =
                    D3full[:, (o1 + 1):(o1 + d1), (o2 + 1):(o2 + d2), (o3 + 1):(o3 + d3)]
            end
        end
    end

    result
end

"""
    _lookup_third_derivative(derivs, a, b, c) → Union{Nothing, Array{T,4}}

Look up third derivative D3_{a,b,c} from the dictionary of canonical triples.
If the canonical ordering differs, permute axes 2-4 accordingly.
Returns `nothing` if not found (should not happen for valid slot combinations).
"""
function _lookup_third_derivative(derivs::Dict{Tuple{Symbol,Symbol,Symbol}, Array{T,4}},
                                   a::Symbol, b::Symbol, c::Symbol) where {T}
    # Try all 6 permutations and find the canonical one
    slots_order = Dict(:current => 1, :lag => 2, :lead => 3, :shock => 4)
    oa, ob, oc = slots_order[a], slots_order[b], slots_order[c]

    # Sort to find canonical key
    sorted = sort([(oa, a, 1), (ob, b, 2), (oc, c, 3)], by=x->x[1])
    canonical_key = (sorted[1][2], sorted[2][2], sorted[3][2])

    if !haskey(derivs, canonical_key)
        return nothing
    end

    D3_canonical = derivs[canonical_key]

    # Determine the permutation from canonical → requested
    # canonical axes are (1=eq, 2=sorted[1], 3=sorted[2], 4=sorted[3])
    # requested axes are (1=eq, 2=a, 3=b, 4=c)
    # We need: perm such that canonical[perm[i]] = requested[i] for axes 2,3,4

    # Build the inverse mapping: where does each requested axis come from in canonical?
    orig_positions = [sorted[1][3], sorted[2][3], sorted[3][3]]  # original positions of sorted elements
    # orig_positions[k] tells us which original axis (1=a, 2=b, 3=c) ended up at canonical position k+1

    # We want perm such that D3_requested[i,j,k,l] = D3_canonical[i, perm_map...]
    # If original axis `m` ended up at canonical position `p+1`, then
    # to get requested axis m, we read from canonical axis p+1.

    # Map from requested axis (1=a,2=b,3=c) to canonical axis position (2,3,4)
    perm = zeros(Int, 3)
    for k in 1:3
        # canonical position k+1 corresponds to original axis orig_positions[k]
        perm[orig_positions[k]] = k + 1
    end

    if perm == [2, 3, 4]
        return D3_canonical  # no permutation needed
    else
        return permutedims(D3_canonical, (1, perm[1], perm[2], perm[3]))
    end
end

"""
    _accumulate_third_order_rhs!(RHS_3, D3, Da, Db, Dc, n, dim_a, dim_b, dim_c, nv)

Accumulate the contribution of one third-derivative block D3 (n × dim_a × dim_b × dim_c)
and its associated mapping matrices Da, Db, Dc into RHS_3 (n × nv³).

For each equation i and each (p,q,r) triple:
    RHS_3[i, ((p-1)*nv + q-1)*nv + r] += Σ_{j,k,l} D3[i,j,k,l] * Da[j,p] * Db[k,q] * Dc[l,r]
"""
function _accumulate_third_order_rhs!(RHS_3::Matrix{T},
                                       D3::Array{T,4},
                                       Da::Matrix{T}, Db::Matrix{T}, Dc::Matrix{T},
                                       n::Int, dim_a::Int, dim_b::Int, dim_c::Int,
                                       nv::Int) where {T}
    nv == 0 && return nothing

    # Direct loop approach (efficient for small/medium DSGE models)
    @inbounds for p in 1:nv
        for q in 1:nv
            pq_base = ((p - 1) * nv + (q - 1)) * nv
            for r in 1:nv
                col = pq_base + r
                for i in 1:n
                    s = zero(T)
                    for j in 1:dim_a
                        Da_jp = Da[j, p]
                        iszero(Da_jp) && continue
                        for k in 1:dim_b
                            Db_kq = Db[k, q]
                            iszero(Db_kq) && continue
                            Da_Db = Da_jp * Db_kq
                            for l in 1:dim_c
                                Dc_lr = Dc[l, r]
                                iszero(Dc_lr) && continue
                                s += D3[i, j, k, l] * Da_Db * Dc_lr
                            end
                        end
                    end
                    RHS_3[i, col] += s
                end
            end
        end
    end

    return nothing
end

"""
    _accumulate_mixed_rhs!(RHS_3, H, D2_a, Db, Da_map, n, dim_a, dim_b, nv)

Accumulate mixed Hessian × second-order interaction terms into RHS_3 (n × nv³).

The mixed term arises from the chain rule: H_{a,b}[i,j,k] contracts with
the second-order expansion D2_a[j, (s-1)*nv+t] and the first-order mapping Db[k, ...].

Three permutations of the (p,q,r) indices are accumulated:
  - (s,t,r): D2_a on first two v-indices, Db on third
  - (s,r,t): D2_a straddling first and third, Db on second
  - (r,s,t): D2_a on last two v-indices, Db on first
"""
function _accumulate_mixed_rhs!(RHS_3::Matrix{T},
                                 H::Array{T,3},
                                 D2_a::Matrix{T},
                                 Db::Matrix{T},
                                 Da_map::Matrix{T},
                                 n::Int, dim_a::Int, dim_b::Int,
                                 nv::Int) where {T}
    nv == 0 && return nothing

    # Pre-contract: tmp[i, col_vv] = Σ_j H[i,j,k] * ... for each k
    # But simpler: for each k, compute H_contracted[i, (s-1)*nv+t] = Σ_j H[i,j,k] * D2_a[j, (s-1)*nv+t]
    # Then multiply by Db[k, r] and accumulate into the 3 permutation slots.

    # For efficiency, pre-compute the contraction of H with D2_a:
    # contracted[i, k, st] = Σ_j H[i,j,k] * D2_a[j, st]
    # This is equivalent to: for each k, contracted[:, k, :] = H[:, :, k] * D2_a (if H were reshaped)

    nv2 = nv * nv

    # Compute H_D2[i, k, st] = Σ_j H[i,j,k] * D2_a[j,st]
    H_D2 = zeros(T, n, dim_b, nv2)
    @inbounds for st in 1:nv2
        for k in 1:dim_b
            for i in 1:n
                s_val = zero(T)
                for j in 1:dim_a
                    s_val += H[i, j, k] * D2_a[j, st]
                end
                H_D2[i, k, st] = s_val
            end
        end
    end

    # Now accumulate the 3 permutations into RHS_3
    @inbounds for s in 1:nv
        for t in 1:nv
            st = (s - 1) * nv + t
            for r in 1:nv
                # Permutation 1: (s, t, r) — D2 covers first two indices
                col_str = ((s - 1) * nv + (t - 1)) * nv + r
                # Permutation 2: (s, r, t) — D2 covers first and third
                col_srt = ((s - 1) * nv + (r - 1)) * nv + t
                # Permutation 3: (r, s, t) — D2 covers second and third
                col_rst = ((r - 1) * nv + (s - 1)) * nv + t

                for k in 1:dim_b
                    Db_kr = Db[k, r]
                    iszero(Db_kr) && continue
                    for i in 1:n
                        val = H_D2[i, k, st] * Db_kr
                        RHS_3[i, col_str] += val
                        RHS_3[i, col_srt] += val
                        RHS_3[i, col_rst] += val
                    end
                end
            end
        end
    end

    return nothing
end

"""
    _kron_power(M, d) → Matrix{T}

Explicit Kronecker power `kron(M, M, …, M)` (`d` factors), matching Julia's
left-associative `kron` ordering (`kron(M,M,M) == kron(kron(M,M), M)`). Used only on
the small-system dense path, where forming the `nv^d × nv^d` matrix is affordable.
"""
function _kron_power(M::AbstractMatrix{T}, d::Int) where {T<:AbstractFloat}
    d <= 1 && return Matrix{T}(M)
    return kron(_kron_power(M, d - 1), M)
end

"""
    _apply_kron_power(X, M, d) → Matrix{T}

Compute `X * kron(M, M, …, M)` (`d` factors) for `X` of size `n × nv^d` and `M` of
size `nv × nv`, **without ever forming** the `nv^d × nv^d` Kronecker matrix. Uses the
mixed-product split `kron(P, M) = kron(P, I_nv) · kron(I_p, M)` (with `P = kron(M,…,M)`
of `d-1` factors, `p = nv^{d-1}`) recursively: right-multiply each contiguous `nv`-column
block by `M`, then recurse on the block index. Work is `O(d · n · nv^{d+1})` and peak
allocation `O(n · nv^d)` instead of `O(nv^{2d})`. Matches dense `X * kron(M,…,M)` to
floating-point tolerance (the order-3 `nv³ × nv³` operator is never materialized).

`T` is `<:Number` rather than `<:AbstractFloat` because the generalized-Schur Sylvester solver
(`_kamenik_sylvester`) applies the same Kronecker powers in the complex Schur basis.
"""
function _apply_kron_power(X::AbstractMatrix{T}, M::AbstractMatrix{T}, d::Int) where {T<:Number}
    d <= 0 && return Matrix{T}(X)
    d == 1 && return Matrix{T}(X * M)
    n  = size(X, 1)
    nv = size(M, 1)
    p  = nv^(d - 1)
    # Step 1: XM = X * kron(I_p, M) — right-multiply each contiguous nv-column block by M.
    XM = Matrix{T}(undef, n, p * nv)
    @inbounds for i in 1:p
        cols = ((i - 1) * nv + 1):(i * nv)
        mul!(view(XM, :, cols), view(X, :, cols), M)
    end
    # Step 2: XM * kron(P, I_nv). Column col = (i-1)*nv + c (block i slow, local c fast);
    # reshape to rows=(n·nv, encoding (r,c)), cols=p (block index i) turns the block-combine
    # sum_i P[i,i'] XM_i into a right-multiply by P — i.e. a recursive apply on the block index.
    C  = reshape(XM, n * nv, p)
    CP = _apply_kron_power(C, M, d - 1)   # (n·nv) × p  ==  C * kron(M,…,M)[d-1 factors]
    return reshape(CP, n, p * nv)
end

"""
    _apply_kron_2(X, M1, M2) → Matrix{T}

Compute `X * kron(M1, M2)` without forming `kron(M1, M2)`, for `X` of size `n × (r1·r2)`,
`M1` of size `r1 × c1`, and `M2` of size `r2 × c2` (#1053).
"""
function _apply_kron_2(X::AbstractMatrix{T}, M1::AbstractMatrix{T},
                       M2::AbstractMatrix{T}) where {T<:Number}
    n = size(X, 1)
    r1, c1 = size(M1)
    r2, c2 = size(M2)
    (n == 0 || c1 == 0 || c2 == 0) && return zeros(T, n, c1 * c2)
    XM = Matrix{T}(undef, n, r1 * c2)
    @inbounds for i in 1:r1
        mul!(view(XM, :, ((i - 1) * c2 + 1):(i * c2)),
             view(X, :, ((i - 1) * r2 + 1):(i * r2)), M2)
    end
    Y = reshape(XM, n * c2, r1) * M1
    return reshape(Y, n, c1 * c2)
end

"""
    _apply_kron_3(X, M1, M2, M3) → Matrix{T}

Compute `X * kron(M1, kron(M2, M3))` without forming the Kronecker product (#1053).
"""
function _apply_kron_3(X::AbstractMatrix{T}, M1::AbstractMatrix{T},
                       M2::AbstractMatrix{T}, M3::AbstractMatrix{T}) where {T<:Number}
    n = size(X, 1)
    r1, c1 = size(M1)
    r2, c2 = size(M2)
    r3, c3 = size(M3)
    (n == 0 || c1 == 0 || c2 == 0 || c3 == 0) && return zeros(T, n, c1 * c2 * c3)
    p = r1 * r2
    X3 = Matrix{T}(undef, n, p * c3)
    @inbounds for i in 1:p
        mul!(view(X3, :, ((i - 1) * c3 + 1):(i * c3)),
             view(X, :, ((i - 1) * r3 + 1):(i * r3)), M3)
    end
    Y = _apply_kron_2(reshape(X3, n * c3, p), M1, M2)
    return reshape(Y, n, c1 * c2 * c3)
end

"""
    _solve_order1_compressed(f_c_eff, f_f, M_x, M_eps, RHS, nx, n_eps, fac, F_A, tol)

Solve `f_c_eff·X + f_f·X·M = -RHS` (`M = [M_x M_ε; 0 0]`) by solving the `nx`-col state
block via reused Kamenik factors and recovering the `n_eps`-col shock block via `F_A` (#1053).
"""
function _solve_order1_compressed(f_c_eff::Matrix{T}, f_f::Matrix{T},
                                  M_x::Matrix{T}, M_eps::Matrix{T},
                                  RHS::Matrix{T}, nx::Int, n_eps::Int,
                                  fac, F_A, sylvester_tol::T) where {T<:AbstractFloat}
    n = size(f_c_eff, 1)
    nv = nx + n_eps
    X = zeros(T, n, nv)

    if nx > 0
        D_x = -Matrix{T}(view(RHS, :, 1:nx))
        X_x, info = _kamenik_sylvester(f_c_eff, f_f, M_x, D_x, 1; factors=fac)
        (X_x !== nothing && info.ok && info.residual <= sylvester_tol) || return nothing
        X[:, 1:nx] .= X_x
        if n_eps > 0
            rhs_e = -Matrix{T}(view(RHS, :, (nx + 1):nv)) - f_f * (X_x * M_eps)
            X_e = F_A \ rhs_e
            all(isfinite, X_e) || return nothing
            X[:, (nx + 1):nv] .= X_e
        end
    elseif n_eps > 0
        X_e = F_A \ (-RHS)
        all(isfinite, X_e) || return nothing
        X .= X_e
    end
    return X
end

"""
    _solve_order2_compressed(f_c_eff, f_f, M_x, M_eps, RHS, nx, n_eps, fac, F_A, tol)

Solve the symmetric order-2 system `f_c_eff·X + f_f·X·(M ⊗ M) = -RHS` on the `nx`-state
subspace (exploiting `nx·(nx+1)/2` symmetry) and recover `(x, ε)`, `(ε, x)`, `(ε, ε)` blocks
analytically via `F_A = lu(f_c_eff)` (#1053).
"""
function _solve_order2_compressed(f_c_eff::Matrix{T}, f_f::Matrix{T},
                                  M_x::Matrix{T}, M_eps::Matrix{T},
                                  RHS::Matrix{T}, nx::Int, n_eps::Int,
                                  fac, F_A, sylvester_tol::T) where {T<:AbstractFloat}
    n = size(f_c_eff, 1)
    nv = nx + n_eps
    nv2 = nv * nv

    if nx == 0
        X = F_A \ (-RHS)
        return all(isfinite, X) ? X : nothing
    end

    # Extract pure-state RHS block D_xx (n × nx²), explicitly symmetrized for numerical hygiene
    D_xx = Matrix{T}(undef, n, nx * nx)
    @inbounds for p in 1:nx, q in 1:nx
        col_full = (p - 1) * nv + q
        col_sym  = (q - 1) * nv + p
        col_xx   = (p - 1) * nx + q
        for i in 1:n
            D_xx[i, col_xx] = -T(0.5) * (RHS[i, col_full] + RHS[i, col_sym])
        end
    end

    X_xx, info = _kamenik_sylvester(f_c_eff, f_f, M_x, D_xx, 2; factors=fac, symmetric=true)
    (X_xx !== nothing && info.ok && info.residual <= sylvester_tol) || return nothing

    n_eps == 0 && return X_xx

    X = Matrix{T}(undef, n, nv2)
    @inbounds for p in 1:nx, q in 1:nx
        copyto!(view(X, :, (p - 1) * nv + q), view(X_xx, :, (p - 1) * nx + q))
    end

    # (x, ε) block: A·X_xε = -RHS_xε - B·(X_xx·(M_x ⊗ M_ε)); mirror to (ε, x)
    T_xe = _apply_kron_2(X_xx, M_x, M_eps)
    rhs_xe = Matrix{T}(undef, n, nx * n_eps)
    @inbounds for p in 1:nx, e in 1:n_eps
        c_xe = (p - 1) * n_eps + e
        c_f1 = (p - 1) * nv + (nx + e)
        c_f2 = (nx + e - 1) * nv + p
        for i in 1:n
            rhs_xe[i, c_xe] = -T(0.5) * (RHS[i, c_f1] + RHS[i, c_f2])
        end
    end
    mul!(rhs_xe, f_f, T_xe, -one(T), one(T))
    X_xe = F_A \ rhs_xe
    all(isfinite, X_xe) || return nothing
    @inbounds for p in 1:nx, e in 1:n_eps
        src = view(X_xe, :, (p - 1) * n_eps + e)
        copyto!(view(X, :, (p - 1) * nv + (nx + e)), src)
        copyto!(view(X, :, (nx + e - 1) * nv + p), src)
    end

    # (ε, ε) block: solve only upper-triangle e1 <= e2 and mirror
    T_ee = _apply_kron_2(X_xx, M_eps, M_eps)
    n_ee_sym = (n_eps * (n_eps + 1)) ÷ 2
    rhs_ee = Matrix{T}(undef, n, n_ee_sym)
    T_ee_sym = Matrix{T}(undef, n, n_ee_sym)
    k = 0
    @inbounds for e1 in 1:n_eps, e2 in e1:n_eps
        k += 1
        c_f1 = (nx + e1 - 1) * nv + (nx + e2)
        c_f2 = (nx + e2 - 1) * nv + (nx + e1)
        c_t  = (e1 - 1) * n_eps + e2
        for i in 1:n
            rhs_ee[i, k] = -T(0.5) * (RHS[i, c_f1] + RHS[i, c_f2])
            T_ee_sym[i, k] = T_ee[i, c_t]
        end
    end
    mul!(rhs_ee, f_f, T_ee_sym, -one(T), one(T))
    X_ee = F_A \ rhs_ee
    all(isfinite, X_ee) || return nothing
    k = 0
    @inbounds for e1 in 1:n_eps, e2 in e1:n_eps
        k += 1
        src = view(X_ee, :, k)
        copyto!(view(X, :, (nx + e1 - 1) * nv + (nx + e2)), src)
        if e2 != e1
            copyto!(view(X, :, (nx + e2 - 1) * nv + (nx + e1)), src)
        end
    end
    return X
end

"""
    _solve_order3_compressed(f_c_eff, f_f, M_x, M_eps, RHS_3, nx, n_eps, fac, F_A, tol)

Solve the symmetric order-3 system `f_c_eff·X + f_f·X·(M ⊗ M ⊗ M) = -RHS_3` on the `nx`-state
subspace (exploiting `nx·(nx+1)·(nx+2)/6` symmetry and reusing `fac`) and recover all
state-shock and shock-shock blocks analytically via `F_A = lu(f_c_eff)` (#1053).
"""
function _solve_order3_compressed(f_c_eff::Matrix{T}, f_f::Matrix{T},
                                  M_x::Matrix{T}, M_eps::Matrix{T},
                                  RHS_3::Matrix{T}, nx::Int, n_eps::Int,
                                  fac, F_A, sylvester_tol::T) where {T<:AbstractFloat}
    n = size(f_c_eff, 1)
    nv = nx + n_eps
    nv3 = nv * nv * nv

    @inline c3v(a, b, c) = ((a - 1) * nv + (b - 1)) * nv + c
    @inline c3x(a, b, c) = ((a - 1) * nx + (b - 1)) * nx + c

    if nx == 0
        X = F_A \ (-RHS_3)
        return all(isfinite, X) ? X : nothing
    end

    # Extract pure-state RHS block D_xxx (n × nx³)
    D_xxx = Matrix{T}(undef, n, nx * nx * nx)
    @inbounds for p in 1:nx, q in 1:nx, r in 1:nx
        cf = c3v(p, q, r)
        cx = c3x(p, q, r)
        for i in 1:n
            D_xxx[i, cx] = -RHS_3[i, cf]
        end
    end

    X_xxx, info = _kamenik_sylvester(f_c_eff, f_f, M_x, D_xxx, 3; factors=fac, symmetric=true)
    (X_xxx !== nothing && info.ok && info.residual <= sylvester_tol) || return nothing

    n_eps == 0 && return X_xxx

    X = Matrix{T}(undef, n, nv3)
    @inbounds for p in 1:nx, q in 1:nx, r in 1:nx
        copyto!(view(X, :, c3v(p, q, r)), view(X_xxx, :, c3x(p, q, r)))
    end

    # Shared mode-3 contraction by M_ε: W1_e = X_xxx * kron(I_{nx²}, M_ε), n × (nx²·n_eps)
    nx2 = nx * nx
    W1_e = Matrix{T}(undef, n, nx2 * n_eps)
    @inbounds for i in 1:nx2
        mul!(view(W1_e, :, ((i - 1) * n_eps + 1):(i * n_eps)),
             view(X_xxx, :, ((i - 1) * nx + 1):(i * nx)), M_eps)
    end
    W1_e_mat = reshape(W1_e, n * n_eps, nx2)

    # 1) (x, x, ε) block: unique p <= q, e in 1:n_eps -> mirror all 3 or 6 permutations
    T_xxe = reshape(_apply_kron_2(W1_e_mat, M_x, M_x), n, nx2 * n_eps)
    n_xx_sym = (nx * (nx + 1)) ÷ 2
    n_xxe = n_xx_sym * n_eps
    rhs_xxe = Matrix{T}(undef, n, n_xxe)
    T_xxe_s = Matrix{T}(undef, n, n_xxe)
    k = 0
    @inbounds for p in 1:nx, q in p:nx, e in 1:n_eps
        k += 1
        cf = c3v(p, q, nx + e)
        ct = ((p - 1) * nx + (q - 1)) * n_eps + e
        for i in 1:n
            rhs_xxe[i, k] = -RHS_3[i, cf]
            T_xxe_s[i, k] = T_xxe[i, ct]
        end
    end
    mul!(rhs_xxe, f_f, T_xxe_s, -one(T), one(T))
    X_xxe = F_A \ rhs_xxe
    all(isfinite, X_xxe) || return nothing
    k = 0
    @inbounds for p in 1:nx, q in p:nx, e in 1:n_eps
        k += 1
        src = view(X_xxe, :, k)
        ee = nx + e
        copyto!(view(X, :, c3v(p, q, ee)), src)
        copyto!(view(X, :, c3v(p, ee, q)), src)
        copyto!(view(X, :, c3v(ee, p, q)), src)
        if p != q
            copyto!(view(X, :, c3v(q, p, ee)), src)
            copyto!(view(X, :, c3v(q, ee, p)), src)
            copyto!(view(X, :, c3v(ee, q, p)), src)
        end
    end

    # 2) (x, ε, ε) block: unique p in 1:nx, e1 <= e2 -> mirror all 3 or 6 permutations
    T_xee = reshape(_apply_kron_2(W1_e_mat, M_x, M_eps), n, nx * n_eps * n_eps)
    n_ee_sym = (n_eps * (n_eps + 1)) ÷ 2
    n_xee = nx * n_ee_sym
    rhs_xee = Matrix{T}(undef, n, n_xee)
    T_xee_s = Matrix{T}(undef, n, n_xee)
    k = 0
    @inbounds for p in 1:nx, e1 in 1:n_eps, e2 in e1:n_eps
        k += 1
        cf = c3v(p, nx + e1, nx + e2)
        ct = ((p - 1) * n_eps + (e1 - 1)) * n_eps + e2
        for i in 1:n
            rhs_xee[i, k] = -RHS_3[i, cf]
            T_xee_s[i, k] = T_xee[i, ct]
        end
    end
    mul!(rhs_xee, f_f, T_xee_s, -one(T), one(T))
    X_xee = F_A \ rhs_xee
    all(isfinite, X_xee) || return nothing
    k = 0
    @inbounds for p in 1:nx, e1 in 1:n_eps, e2 in e1:n_eps
        k += 1
        src = view(X_xee, :, k)
        ee1 = nx + e1
        ee2 = nx + e2
        copyto!(view(X, :, c3v(p, ee1, ee2)), src)
        copyto!(view(X, :, c3v(ee1, p, ee2)), src)
        copyto!(view(X, :, c3v(ee1, ee2, p)), src)
        if e1 != e2
            copyto!(view(X, :, c3v(p, ee2, ee1)), src)
            copyto!(view(X, :, c3v(ee2, p, ee1)), src)
            copyto!(view(X, :, c3v(ee2, ee1, p)), src)
        end
    end

    # 3) (ε, ε, ε) block: unique e1 <= e2 <= e3 -> mirror all distinct permutations
    T_eee = reshape(_apply_kron_2(W1_e_mat, M_eps, M_eps), n, n_eps * n_eps * n_eps)
    n_eee = (n_eps * (n_eps + 1) * (n_eps + 2)) ÷ 6
    rhs_eee = Matrix{T}(undef, n, n_eee)
    T_eee_s = Matrix{T}(undef, n, n_eee)
    k = 0
    @inbounds for e1 in 1:n_eps, e2 in e1:n_eps, e3 in e2:n_eps
        k += 1
        cf = c3v(nx + e1, nx + e2, nx + e3)
        ct = ((e1 - 1) * n_eps + (e2 - 1)) * n_eps + e3
        for i in 1:n
            rhs_eee[i, k] = -RHS_3[i, cf]
            T_eee_s[i, k] = T_eee[i, ct]
        end
    end
    mul!(rhs_eee, f_f, T_eee_s, -one(T), one(T))
    X_eee = F_A \ rhs_eee
    all(isfinite, X_eee) || return nothing
    k = 0
    @inbounds for e1 in 1:n_eps, e2 in e1:n_eps, e3 in e2:n_eps
        k += 1
        src = view(X_eee, :, k)
        a = nx + e1; b = nx + e2; c = nx + e3
        copyto!(view(X, :, c3v(a, b, c)), src)
        if e1 == e2 && e2 == e3
            # 1 permutation
        elseif e1 == e2
            copyto!(view(X, :, c3v(a, c, a)), src)
            copyto!(view(X, :, c3v(c, a, a)), src)
        elseif e2 == e3
            copyto!(view(X, :, c3v(b, a, b)), src)
            copyto!(view(X, :, c3v(b, b, a)), src)
        else
            copyto!(view(X, :, c3v(a, c, b)), src)
            copyto!(view(X, :, c3v(b, a, c)), src)
            copyto!(view(X, :, c3v(b, c, a)), src)
            copyto!(view(X, :, c3v(c, a, b)), src)
            copyto!(view(X, :, c3v(c, b, a)), src)
        end
    end
    return X
end

"""
    _gmres_solve!(matvec!, rhs, total; gmres_tol, gmres_max_outer) → Vector{T}

Matrix-free restarted GMRES for `A·x = rhs`, where the linear operator `A` is applied
through `matvec!(y, x)` (computes `y ← A·x`). Shared by both `_solve_kronecker_sylvester`
methods. Includes the post-loop residual guard (#215): if the outer restarts are
exhausted before reaching `gmres_tol`, it recomputes the true relative residual and
`@warn`s rather than silently returning an inaccurate iterate.
"""
function _gmres_solve!(matvec!, rhs::AbstractVector{T}, total::Int;
        gmres_tol::T=default_abstol(T), gmres_max_outer::Int=20) where {T<:AbstractFloat}
    rhs_norm = norm(rhs)
    rhs_norm == 0 && return zeros(T, total)   # trivial RHS; avoids the r./beta = 0/0 → NaN below

    x = zeros(T, total)
    r = copy(rhs)
    matvec_buf = similar(r)

    max_outer = gmres_max_outer
    restart = min(200, total)
    # Inner break tolerance uses the exposed gmres_tol (default 1e-8, a deliberate loosening of
    # the former hard-wired 1e-12 to match the resid_uc tolerance).
    tol = gmres_tol * rhs_norm

    for outer in 1:max_outer
        matvec!(matvec_buf, x)
        r .= rhs .- matvec_buf
        beta = norm(r)
        beta < tol && break

        V = zeros(T, total, restart + 1)
        H = zeros(T, restart + 1, restart)
        V[:, 1] .= r ./ beta
        cs = zeros(T, restart)
        sn = zeros(T, restart)
        g = zeros(T, restart + 1)
        g[1] = beta

        k = 0
        for j in 1:restart
            k = j
            matvec!(view(V, :, j + 1), view(V, :, j))

            for i in 1:j
                H[i, j] = dot(view(V, :, i), view(V, :, j + 1))
                V[:, j + 1] .-= H[i, j] .* view(V, :, i)
            end
            H[j + 1, j] = norm(view(V, :, j + 1))
            abs(H[j + 1, j]) > eps(T) && (V[:, j + 1] ./= H[j + 1, j])

            for i in 1:j-1
                tmp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = tmp
            end

            denom = hypot(H[j, j], H[j + 1, j])
            cs[j] = H[j, j] / denom
            sn[j] = H[j + 1, j] / denom
            H[j, j] = denom
            H[j + 1, j] = zero(T)
            g[j + 1] = -sn[j] * g[j]
            g[j] = cs[j] * g[j]

            abs(g[j + 1]) < tol && break
        end

        y = g[1:k]
        for i in k:-1:1
            y[i] = (y[i] - dot(view(H, i, i+1:k), view(y, i+1:k))) / H[i, i]
        end

        x .+= V[:, 1:k] * y
    end

    # Post-loop residual guard: `gmres_max_outer` may be exhausted before reaching tol, in
    # which case the last iterate is returned silently. Recompute the true relative residual
    # and warn so wrong order-2/3 coefficients are not used unnoticed (#215).
    matvec!(matvec_buf, x)
    rel = norm(rhs .- matvec_buf) / max(rhs_norm, eps(T))
    rel > gmres_tol && @warn "GMRES Sylvester solve did not converge (relative residual " *
        "$rel > gmres_tol $gmres_tol after $gmres_max_outer outer iterations); order-2/3 " *
        "perturbation coefficients may be inaccurate — raise gmres_max_outer or loosen gmres_tol."

    return x
end

"""
    _solve_kronecker_sylvester(f_c, f_f, Mkd, RHS, n, nvd; …) → Matrix{T}

Solve the Kronecker-Sylvester system for a **general** operator `Mkd` (nvd × nvd):
    f_c * X + f_f * X * Mkd = -RHS
where X is n × nvd.

This is exactly the order-aware method below with `order = 1` and `M = Mkd`; it forwards there
so both signatures share one implementation and one solver-selection policy.
"""
_solve_kronecker_sylvester(f_c::Matrix{T}, f_f::Matrix{T}, Mkd::Matrix{T}, RHS::Matrix{T},
        n::Int, nvd::Int; kwargs...) where {T<:AbstractFloat} =
    _solve_kronecker_sylvester(f_c, f_f, Mkd, RHS, n, nvd, 1; kwargs...)

"""
    _solve_kronecker_sylvester(f_c, f_f, M, RHS, n, nvd, order; sylvester_method=:auto, …) → Matrix{T}

Solve the order-aware Kronecker-Sylvester system whose operator is a Kronecker power
`Mkd = kron(M, M, …, M)` (`order` factors, `nvd = nv^order`):

    f_c * X + f_f * X * kron(M,…,M) = -RHS

## Solver selection (`sylvester_method`)

- `:auto` (default) — the generalized-Schur solver `_kamenik_sylvester` first, falling
  back to `:dense` (small systems) or `:gmres` (large) if it fails to certify. This is a direct
  `O(n³ + n²·nvᵈ)` method: it is both faster and more accurate than the alternatives, and it
  reports a near-singular pencil instead of quietly returning a wrong tensor.
- `:kamenik` — generalized Schur only; warns if the residual exceeds `sylvester_tol`.
- `:dense` — vectorize to the `(n·nvᵈ)²` system and factor it. The historical path; exact, but
  `O((n·nvᵈ)³)` in time and `O((n·nvᵈ)²)` in memory, so it is only viable for small models.
- `:gmres` — matrix-free restarted GMRES. Retained as the iterative fallback.

Every path applies the operator through `_apply_kron_power` or `_kron_power` as
appropriate; on the `:kamenik` and `:gmres` paths the `nv^order × nv^order` Kronecker matrix is
**never formed**, which is what makes order 3 tractable for large models (materializing
`kron(M,M,M)` at n≈35, nv≈14 would need ~120 GB).

All paths solve the same equation, so they agree to floating-point tolerance; `:dense` and the
general-operator method above build the identical `LHS`, so those two are bit-identical.
"""
function _solve_kronecker_sylvester(f_c::Matrix{T}, f_f::Matrix{T},
        M::Matrix{T}, RHS::Matrix{T}, n::Int, nvd::Int, order::Int;
        gmres_tol::T=default_abstol(T), gmres_max_outer::Int=20,
        sylvester_method::Symbol=:auto, sylvester_tol::T=default_abstol(T)) where {T<:AbstractFloat}
    sylvester_method in (:auto, :kamenik, :dense, :gmres) || throw(ArgumentError(
        "sylvester_method must be :auto, :kamenik, :dense, or :gmres; got :$sylvester_method"))
    total = n * nvd

    dense_solve() = begin
        Mkd = _kron_power(M, order)   # nvd × nvd — affordable only when small
        LHS = kron(Matrix{T}(I, nvd, nvd), f_c) + kron(Mkd', f_f)
        rhs_vec = -vec(RHS)
        F = lu(LHS; check=false)
        sol = issuccess(F) ? (F \ rhs_vec) : (pinv(LHS) * rhs_vec)
        reshape(sol, n, nvd)
    end

    gmres_solve() = begin
        # Matrix-free: the matvec applies X·kron(M,…,M) without materializing the operator.
        matvec! = function (y::AbstractVector, x::AbstractVector)
            X = reshape(x, n, nvd)
            Y = f_c * X + f_f * _apply_kron_power(X, M, order)
            copyto!(y, vec(Y))
            return y
        end
        reshape(_gmres_solve!(matvec!, -vec(RHS), total;
                              gmres_tol=gmres_tol, gmres_max_outer=gmres_max_outer), n, nvd)
    end

    sylvester_method === :dense && return dense_solve()
    sylvester_method === :gmres && return gmres_solve()

    X, info = _kamenik_sylvester(f_c, f_f, M, -RHS, order)
    if X !== nothing && info.ok && info.residual <= sylvester_tol
        return X
    end

    detail = X === nothing ? "failed ($(info.reason))" :
             "relative residual $(info.residual) > sylvester_tol $sylvester_tol"
    if sylvester_method === :kamenik
        @warn "Generalized-Schur Sylvester solve $detail (min pivot $(info.min_pivot)); " *
              "order-$order perturbation coefficients may be inaccurate. The Sylvester equation " *
              "is singular when a generalized eigenvalue of (f_c, f_f) equals an order-$order " *
              "product of eigenvalues of the transition matrix."
        return X === nothing ? (total <= 5000 ? dense_solve() : gmres_solve()) : X
    end

    @warn "Generalized-Schur Sylvester solve $detail; falling back to the " *
          "$(total <= 5000 ? ":dense" : ":gmres") path for the order-$order coefficients."
    return total <= 5000 ? dense_solve() : gmres_solve()
end
