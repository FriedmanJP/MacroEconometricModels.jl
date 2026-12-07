# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Panel VAR estimation — GMM (FD-GMM, System GMM) and FE-OLS within estimator.

Implements Arellano-Bond (1991) first-differenced GMM and Blundell-Bond (1998) system
GMM with Windmeijer (2005) finite-sample corrected standard errors.
"""

# =============================================================================
# Main GMM estimator
# =============================================================================

"""
    _ab_h_matrix(T, r) -> Matrix{T}

Arellano-Bond (1991) band matrix for one-step first-difference GMM weighting: an `r × r`
matrix with `2` on the main diagonal and `-1` on the first off-diagonals — the covariance
structure (up to scale) of the MA(1) errors induced by first differencing. Used to form
the efficient one-step weight `W₁ = (Σ_i Z_i' H Z_i)^{-1}`.
"""
function _ab_h_matrix(::Type{T}, r::Int) where {T<:AbstractFloat}
    r <= 0 && return zeros(T, 0, 0)
    Matrix(SymTridiagonal(fill(T(2), r), fill(T(-1), max(r - 1, 0))))
end

"""
    estimate_pvar(d::PanelData{T}, p::Int; kwargs...) -> PVARModel{T}

Estimate Panel VAR(p) via GMM.

# Arguments
- `d::PanelData{T}` — balanced panel data (use `xtset` to construct)
- `p::Int` — number of lags

# Keyword Arguments
- `dependent_vars::Union{Vector{String},Nothing}=nothing` — endogenous variable names (default: all)
- `predet_vars::Vector{String}=String[]` — predetermined variable names
- `exog_vars::Vector{String}=String[]` — strictly exogenous variable names
- `transformation::Symbol=:fd` — `:fd` (first-difference) or `:fod` (forward orthogonal deviations)
- `steps::Symbol=:twostep` — `:onestep`, `:twostep`, or `:mstep` (iterated)
- `system_instruments::Bool=false` — if true, use System GMM (Blundell-Bond)
- `system_constant::Bool=true` — include constant in level equation (System GMM)
- `min_lag_endo::Int=2` — minimum instrument lag for endogenous variables
- `max_lag_endo::Int=99` — maximum instrument lag (99 = all available)
- `collapse::Bool=false` — collapse instruments to limit proliferation
- `pca_instruments::Bool=false` — apply PCA reduction to instruments
- `pca_max_components::Int=0` — max PCA components (0 = auto)
- `max_iter::Int=100` — max iterations for iterated GMM

# Returns
- `PVARModel{T}` with coefficient estimates, robust standard errors, and GMM internals

# References
- Arellano, M. & Bond, S. (1991). Review of Economic Studies 58(2), 277-297.
- Blundell, R. & Bond, S. (1998). Journal of Econometrics 87(1), 115-143.
- Windmeijer, F. (2005). Journal of Econometrics 126(1), 25-51.

# Examples
```julia
pd = xtset(df, :id, :time)
model = estimate_pvar(pd, 2; steps=:twostep)
model = estimate_pvar(pd, 1; system_instruments=true, steps=:twostep)
```
"""
function estimate_pvar(d::PanelData{T}, p::Int;
                       dependent_vars::Union{Vector{String},Nothing}=nothing,
                       predet_vars::Vector{String}=String[],
                       exog_vars::Vector{String}=String[],
                       transformation::Symbol=:fd,
                       steps::Symbol=:twostep,
                       system_instruments::Bool=false,
                       system_constant::Bool=true,
                       min_lag_endo::Int=2,
                       max_lag_endo::Int=99,
                       collapse::Bool=false,
                       pca_instruments::Bool=false,
                       pca_max_components::Int=0,
                       max_iter::Int=100) where {T<:AbstractFloat}
    # Validate inputs
    p < 1 && throw(ArgumentError("Number of lags p must be positive, got p=$p"))
    transformation ∈ (:fd, :fod) || throw(ArgumentError("transformation must be :fd or :fod"))
    steps ∈ (:onestep, :twostep, :mstep) || throw(ArgumentError("steps must be :onestep, :twostep, or :mstep"))

    # Resolve variable indices
    dep_names = something(dependent_vars, copy(d.varnames))
    dep_idx = [findfirst(==(v), d.varnames) for v in dep_names]
    any(isnothing, dep_idx) && throw(ArgumentError("Some dependent variables not found in data"))
    dep_idx = Int[i for i in dep_idx]

    predet_idx = Int[]
    for v in predet_vars
        idx = findfirst(==(v), d.varnames)
        idx === nothing && throw(ArgumentError("Predetermined variable '$v' not found"))
        push!(predet_idx, idx)
    end

    exog_idx = Int[]
    for v in exog_vars
        idx = findfirst(==(v), d.varnames)
        idx === nothing && throw(ArgumentError("Exogenous variable '$v' not found"))
        push!(exog_idx, idx)
    end

    m_dim = length(dep_idx)
    n_predet = length(predet_idx)
    n_exog = length(exog_idx)
    K = m_dim * p + n_predet + n_exog  # regressors per equation (no constant for FD/FOD GMM)

    method = system_instruments ? :system_gmm : :fd_gmm

    # Extract per-group data
    N = ngroups(d)
    group_Y_levels = Vector{Matrix{T}}(undef, N)
    group_X_predet = Vector{Matrix{T}}(undef, N)
    group_X_exog = Vector{Matrix{T}}(undef, N)
    obs_counts = Int[]

    for g in 1:N
        gd = group_data(d, g)
        Y_g = Matrix{T}(gd.data[:, dep_idx])
        group_Y_levels[g] = Y_g
        if n_predet > 0
            group_X_predet[g] = Matrix{T}(gd.data[:, predet_idx])
        else
            group_X_predet[g] = Matrix{T}(undef, size(Y_g, 1), 0)
        end
        if n_exog > 0
            group_X_exog[g] = Matrix{T}(gd.data[:, exog_idx])
        else
            group_X_exog[g] = Matrix{T}(undef, size(Y_g, 1), 0)
        end
        push!(obs_counts, size(Y_g, 1))
    end

    # Build per-group transformed data and instruments
    group_Y_trans = Vector{Matrix{T}}(undef, N)
    group_X_trans = Vector{Matrix{T}}(undef, N)
    group_Z = Vector{Matrix{T}}(undef, N)
    group_Y_sys = system_instruments ? Vector{Matrix{T}}(undef, N) : Matrix{T}[]
    group_X_sys = system_instruments ? Vector{Matrix{T}}(undef, N) : Matrix{T}[]

    for g in 1:N
        Y_g = group_Y_levels[g]
        Ti = size(Y_g, 1)

        # Build level response and lagged regressors
        Y_eff, X_lag = _panel_lag_levels(Y_g, p)
        T_eff = size(Y_eff, 1)

        # Append predetermined and exogenous
        X_full = X_lag
        if n_predet > 0
            X_full = hcat(X_full, group_X_predet[g][(p+1):end, :])
        end
        if n_exog > 0
            X_full = hcat(X_full, group_X_exog[g][(p+1):end, :])
        end

        # Apply transformation
        if transformation == :fd
            Y_trans = _panel_first_difference(Y_eff)
            X_trans = _panel_first_difference(X_full)
        else  # :fod
            Y_trans = _panel_fod(Y_eff)
            X_trans = _panel_fod(X_full)
        end

        group_Y_trans[g] = Y_trans
        group_X_trans[g] = X_trans

        # Build instruments
        if system_instruments
            Z_g = _build_instruments_system(Y_g, p, m_dim;
                                            min_lag=min_lag_endo, max_lag=max_lag_endo,
                                            collapse=collapse,
                                            include_constant=system_constant)
            # Stack transformed + level equations:
            # Transformed eq: Y_trans = X_trans * Phi + e_trans
            # Level eq:       Y_lev  = X_lev  * Phi + e_lev
            T_fd = size(Y_trans, 1)
            Y_lev = Y_eff[2:end, :]  # match transformed period count
            X_lev = X_full[2:end, :]

            # Stack Y and X for system: both have same column count K
            group_Y_trans[g] = vcat(Y_trans, Y_lev)
            group_X_trans[g] = vcat(X_trans, X_lev)
        else
            Z_g = _build_instruments_fd(Y_g, p, m_dim;
                                        min_lag=min_lag_endo, max_lag=max_lag_endo,
                                        collapse=collapse)
        end

        # Trim Z and transformed data to same length
        T_trans = size(group_Y_trans[g], 1)
        T_z = size(Z_g, 1)
        T_common = min(T_trans, T_z)
        group_Y_trans[g] = group_Y_trans[g][end-T_common+1:end, :]
        group_X_trans[g] = group_X_trans[g][end-T_common+1:end, :]
        Z_g = Z_g[end-T_common+1:end, :]

        if pca_instruments
            Z_g = _pca_reduce_instruments(Z_g; max_components=pca_max_components)
        end

        group_Z[g] = Z_g
    end

    # Align the per-group instrument blocks to a common width.
    if system_instruments
        # System GMM [Z_fd | Z_lev]: the level block sits at the right end, so simple
        # right-padding would misalign it — the [T081/M-13] non-system fix does not apply
        # here. Kept as min-truncation (tracked separately).
        min_z_cols = minimum(size(Z, 2) for Z in group_Z)
        for g in 1:N
            if size(group_Z[g], 2) > min_z_cols
                group_Z[g] = group_Z[g][:, 1:min_z_cols]
            end
        end
    else
        # Arellano-Bond block-diagonal instruments are NESTED across groups of different
        # length: block s occupies the same leading column range for every group (its width
        # depends only on p/min_lag/max_lag/s, not on T_i), so the leading columns already
        # align. Zero-pad each shorter group to the common (maximum) width so longer units
        # KEEP their later-period moment conditions. Padded zeros contribute exactly zero to
        # every moment sum (Σ_g Z_g'X_g, Σ_g Z_g'y_g, Σ_g Z_g'Z_g), so a moment condition
        # present in only k<N units is automatically averaged over its k contributing units
        # (was: truncate to min width, discarding every longer unit's later moments).
        max_z_cols = maximum(size(Z, 2) for Z in group_Z)
        for g in 1:N
            ncur = size(group_Z[g], 2)
            if ncur < max_z_cols
                group_Z[g] = hcat(group_Z[g], zeros(T, size(group_Z[g], 1), max_z_cols - ncur))
            end
        end
    end

    n_inst = size(group_Z[1], 2)

    if n_inst > N
        @warn "Too many instruments: PVAR GMM has n_inst=$(n_inst) moment conditions > N=$(N) groups (ratio $(round(n_inst / N, digits=2))). Instrument proliferation overfits the endogenous regressors, biases the two-step weighting matrix toward singularity, and pushes the Hansen J-test toward non-rejection (Roodman 2009, OBES 71(1):135-158). Consider collapse=true or a smaller max_lag_endo."
    end

    # Aggregate cross-products for equation-by-equation GMM
    # Each equation: y_eq = X * phi_eq + error
    # Stacked: vec(Y') = (I_m ⊗ X) vec(Phi') + vec(E')
    # Moment conditions: (I_m ⊗ Z)' vec(E') = 0

    # Compute aggregated sums
    S_ZX = zeros(T, n_inst, K)
    S_Zy = zeros(T, n_inst, m_dim)
    total_obs = 0

    for g in 1:N
        Z_g = group_Z[g]
        X_g = group_X_trans[g]
        Y_g = group_Y_trans[g]
        T_g = size(Y_g, 1)
        total_obs += T_g

        # Trim to common K columns
        X_g_use = X_g[:, 1:min(size(X_g, 2), K)]
        if size(X_g_use, 2) < K
            X_g_use = hcat(X_g_use, zeros(T, T_g, K - size(X_g_use, 2)))
        end

        S_ZX .+= Z_g' * X_g_use
        S_Zy .+= Z_g' * Y_g
    end

    # Equation-by-equation GMM estimation
    Phi = Matrix{T}(undef, m_dim, K)
    SE = Matrix{T}(undef, m_dim, K)
    PVAL = Matrix{T}(undef, m_dim, K)
    group_resid_trans = Vector{Matrix{T}}(undef, N)
    W_final = Matrix{T}(undef, 0, 0)

    # One-step GMM weighting matrix W1 = (1/N Σ_g Z_g' H_g Z_g)^{-1} (Arellano-Bond 1991).
    # First differencing induces an MA(1) error whose covariance is proportional to the band
    # matrix H_g (2 on the diagonal, -1 on the first off-diagonals); this is the efficient
    # one-step weight and matches xtabond2. Forward orthogonal deviations yield homoskedastic
    # errors (H = I), for which Z'Z is already optimal. W1 is equation-invariant, so it is
    # built once here rather than per equation.
    W1_accum = zeros(T, n_inst, n_inst)
    for g in 1:N
        Z_g = group_Z[g]
        if transformation == :fd
            W1_accum .+= Z_g' * (_ab_h_matrix(T, size(Z_g, 1)) * Z_g)
        else
            W1_accum .+= Z_g' * Z_g
        end
    end
    W1_accum ./= N
    W1 = Matrix{T}(robust_inv(Hermitian((W1_accum + W1_accum') / 2)))

    coef_vcov = [zeros(T, K, K) for _ in 1:m_dim]   # full per-equation K×K GMM covariance

    for eq in 1:m_dim
        s_zy_eq = S_Zy[:, eq]

        # Solve one-step
        phi1 = linear_gmm_solve(S_ZX, s_zy_eq, W1)

        if steps == :onestep
            # Robust sandwich variance
            D_e = zeros(T, n_inst, n_inst)
            for g in 1:N
                Z_g = group_Z[g]
                X_g = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
                if size(X_g, 2) < K
                    X_g = hcat(X_g, zeros(T, size(X_g, 1), K - size(X_g, 2)))
                end
                Y_g = group_Y_trans[g]
                e_g = Y_g[:, eq] - X_g * phi1
                Ze = Z_g' * e_g
                D_e .+= Ze * Ze'
            end
            V = gmm_sandwich_vcov(S_ZX, W1, D_e)
            coef_vcov[eq] = V
            Phi[eq, :] = phi1
            se_eq = sqrt.(max.(diag(V), zero(T)))
            SE[eq, :] = se_eq
            W_final = W1
        else
            # Two-step (or iterated): use first-step residuals for optimal weighting
            phi_curr = phi1
            V1 = Matrix{T}(undef, 0, 0)  # first-step variance (for Windmeijer)

            n_steps = steps == :mstep ? max_iter : 1
            for step in 1:n_steps
                # Compute residuals and optimal weighting matrix
                D_e = zeros(T, n_inst, n_inst)
                for g in 1:N
                    Z_g = group_Z[g]
                    X_g = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
                    if size(X_g, 2) < K
                        X_g = hcat(X_g, zeros(T, size(X_g, 1), K - size(X_g, 2)))
                    end
                    Y_g = group_Y_trans[g]
                    e_g = Y_g[:, eq] - X_g * phi_curr
                    Ze = Z_g' * e_g
                    D_e .+= Ze * Ze'
                end
                D_e ./= N

                W2 = Matrix{T}(robust_inv(Hermitian((D_e + D_e') / 2)))

                # Solve two-step
                phi_new = linear_gmm_solve(S_ZX, s_zy_eq, W2)

                # For first iteration, save first-step variance for Windmeijer
                if step == 1
                    V1 = gmm_sandwich_vcov(S_ZX, W1, D_e * N)
                end

                if steps == :mstep && norm(phi_new - phi_curr) < T(1e-8)
                    phi_curr = phi_new
                    W_final = W2
                    break
                end
                phi_curr = phi_new
                W_final = W2
            end

            # Windmeijer (2005) corrected variance for two-step
            # Naive two-step variance
            bread_inv = robust_inv(S_ZX' * W_final * S_ZX)
            V_naive = bread_inv

            # Apply Windmeijer (2005) finite-sample correction: pass both the first-step (phi1)
            # and final (phi_curr) estimates — the correction's weighting-matrix derivative is
            # evaluated at the first step.
            V_corrected = _windmeijer_correct(S_ZX, W_final, group_Z, group_X_trans,
                                               group_Y_trans, phi1, phi_curr, eq, K, N, V1, bread_inv)

            coef_vcov[eq] = V_corrected
            Phi[eq, :] = phi_curr
            se_eq = sqrt.(max.(diag(V_corrected), zero(T)))
            SE[eq, :] = se_eq
        end

        # P-values
        for k in 1:K
            z_stat = SE[eq, k] > 0 ? Phi[eq, k] / SE[eq, k] : T(NaN)
            PVAL[eq, k] = isnan(z_stat) ? T(NaN) : T(2 * (1 - cdf(Normal(), abs(z_stat))))
        end
    end

    # Compute level residuals for Sigma
    for g in 1:N
        Y_g = group_Y_trans[g]
        X_g = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
        if size(X_g, 2) < K
            X_g = hcat(X_g, zeros(T, size(X_g, 1), K - size(X_g, 2)))
        end
        E_g = Y_g - X_g * Phi'
        group_resid_trans[g] = E_g
    end

    # Residual covariance from level residuals (for structural analysis)
    # Use untransformed residuals from level equation
    Sigma = _compute_innovation_sigma(group_Y_levels, group_X_predet, group_X_exog,
                                       Phi, transformation, m_dim, p, K, N, n_predet, n_exog)

    # Panel descriptors
    eff_obs = [size(group_Y_trans[g], 1) for g in 1:N]
    min_obs = minimum(eff_obs)
    max_obs = maximum(eff_obs)
    avg_obs = mean(eff_obs)
    n_periods_max = maximum(obs_counts)

    _pvar_check_boundary_roots("estimate_pvar", Phi, m_dim, p)

    PVARModel{T}(
        Phi, Sigma, SE, PVAL,
        m_dim, p, n_predet, n_exog,
        dep_names, predet_vars, exog_vars,
        method, transformation, steps, system_constant && system_instruments,
        min_lag_endo, max_lag_endo, collapse, pca_instruments, pca_max_components,
        N, n_periods_max, total_obs,
        (min=min_obs, avg=avg_obs, max=max_obs),
        group_Z, group_resid_trans, W_final, n_inst,
        d, coef_vcov
    )
end

"""
Windmeijer (2005) finite-sample correction of the two-step GMM coefficient covariance for
equation `eq`. The naive two-step variance `V₂ = (S_ZX'·W·S_ZX)⁻¹` (`bread_inv`) treats the
estimated optimal weight `W = A_N(φ̂₁)⁻¹` as fixed and is downward biased; the corrected covariance is

    V_c = V₂ + D·V₂ + V₂·D' + D·V₁·D'

with `V₁` the first-step robust variance and the k-th column of `D` given by

    D[:,k] = -V₂·(S_ZX'·W)·(∂A_N/∂φ_k |_{φ̂₁})·W·(Z'ê₂),

where `∂A_N/∂φ_k` is the derivative of the optimal-weighting moment covariance evaluated at the
first-step estimate `φ̂₁`, and `Z'ê₂ = Σ_g Z_g'·ê₂_g` is the second-step moment vector. (audit F-07:
the previous version computed the derivative matrices but discarded them, so no correction applied.)
"""
function _windmeijer_correct(S_ZX::Matrix{T}, W::Matrix{T},
                              group_Z, group_X_trans, group_Y_trans,
                              phi1::Vector{T}, phi2::Vector{T}, eq::Int, K::Int, N::Int,
                              V1::Matrix{T}, bread_inv::Matrix{T}) where {T}
    n_inst = size(S_ZX, 1)
    isempty(V1) && return bread_inv

    # Trimmed/padded regressor block for a group (matches the estimation loop).
    _Xg(g) = begin
        Xg = group_X_trans[g][:, 1:min(size(group_X_trans[g], 2), K)]
        size(Xg, 2) < K ? hcat(Xg, zeros(T, size(Xg, 1), K - size(Xg, 2))) : Xg
    end

    # Second-step moment vector Z'ê₂ = Σ_g Z_g'(Y_g[:,eq] − X_g·φ̂₂)
    Zres2 = zeros(T, n_inst)
    for g in 1:N
        Zres2 .+= group_Z[g]' * (group_Y_trans[g][:, eq] - _Xg(g) * phi2)
    end
    WZr2  = W * Zres2          # n_inst
    SZXtW = S_ZX' * W          # K × n_inst

    # Correctly-scaled efficient two-step variance V₂ = (Ḡ'W₂Ḡ)⁻¹. With the code's weight
    # W = A_N(φ̂₁)⁻¹ = inv((1/N)·Ω₁) this equals the robust sandwich at W with the first-step
    # moment covariance Ω₁ = Σ_g (Z_g'ê₁_g)(Z_g'ê₁_g)' (= N·bread_inv, but computed as a sandwich
    # so it is robust to the weight's scaling). `bread_inv` itself is the (1/N)-scaled inverse and
    # is the right object inside the D formula below.
    Omega1 = zeros(T, n_inst, n_inst)
    for g in 1:N
        g1 = group_Z[g]' * (group_Y_trans[g][:, eq] - _Xg(g) * phi1)
        Omega1 .+= g1 * g1'
    end
    V2 = gmm_sandwich_vcov(S_ZX, W, Omega1)

    # D[:,k] = -bread_inv · SZXtW · (∂A_N/∂φ_k at φ̂₁) · W · Z'ê₂ ; A_N = (1/N) Σ_g (Z_g'e₁_g)(Z_g'e₁_g)'
    D = zeros(T, K, K)
    for k in 1:K
        dA = zeros(T, n_inst, n_inst)
        for g in 1:N
            Z_g = group_Z[g]; X_g = _Xg(g)
            g1  = Z_g' * (group_Y_trans[g][:, eq] - X_g * phi1)   # first-step moment contribution
            dgk = Z_g' * (-X_g[:, k])                             # ∂(Z_g'e_g)/∂φ_k
            dA .+= dgk * g1' + g1 * dgk'
        end
        dA ./= N
        D[:, k] = -bread_inv * (SZXtW * (dA * WZr2))
    end

    V_corrected = V2 + D * V2 + V2 * D' + D * V1 * D'
    V_corrected = (V_corrected + V_corrected') / 2               # enforce symmetry
    @inbounds for i in 1:K
        V_corrected[i, i] <= zero(T) && (V_corrected[i, i] = V2[i, i])   # safety floor
    end
    V_corrected
end

"""Compute level residual covariance Sigma for structural analysis."""
function _compute_innovation_sigma(group_Y_levels::Vector{Matrix{T}},
                                    group_X_predet, group_X_exog,
                                    Phi::Matrix{T}, transformation::Symbol,
                                    m_dim::Int, p::Int, K::Int, N::Int,
                                    n_predet::Int, n_exog::Int) where {T}
    # Structural Σ for IRF/FEVD must be the covariance of the idiosyncratic innovation ε,
    # NOT of the level residual α_i + ε (which inflates Σ by Var(α_i) on the diagonal and
    # by between-unit cross terms off-diagonal). Recompute from the SAME transformation used
    # for estimation, then map the transformed-residual covariance back to the level scale.
    Sigma = zeros(T, m_dim, m_dim)
    total = 0
    for g in 1:N
        Y_g = group_Y_levels[g]
        size(Y_g, 1) <= p + 1 && continue
        Y_eff, X_lag = _panel_lag_levels(Y_g, p)
        X_full = X_lag
        if n_predet > 0
            X_full = hcat(X_full, group_X_predet[g][(p+1):end, :])
        end
        if n_exog > 0
            X_full = hcat(X_full, group_X_exog[g][(p+1):end, :])
        end
        if transformation == :fd
            Yt = _panel_first_difference(Y_eff)
            Xt = _panel_first_difference(X_full)
        else
            Yt = _panel_fod(Y_eff)
            Xt = _panel_fod(X_full)
        end
        Xu = Xt[:, 1:min(size(Xt, 2), K)]
        if size(Xu, 2) < K
            Xu = hcat(Xu, zeros(T, size(Xu, 1), K - size(Xu, 2)))
        end
        E = Yt - Xu * Phi'
        Sigma .+= E' * E
        total += size(E, 1)
    end
    # FD: E[Δε_t Δε_t'] = 2Σ (ε iid, homoskedastic) ⇒ scale 0.5. FOD/Helmert is orthonormal
    # ⇒ transformed-error covariance = Σ exactly ⇒ scale 1.0.
    scale = transformation == :fd ? T(0.5) : one(T)
    total > 0 ? scale .* (Sigma ./ total) : Sigma
end

# =============================================================================
# FE-OLS within estimator
# =============================================================================

"""
    estimate_pvar_feols(d::PanelData{T}, p::Int; kwargs...) -> PVARModel{T}

Estimate Panel VAR(p) via Fixed Effects OLS (within estimator).

Simpler than GMM but subject to Nickell (1981) bias when T is small relative to N.
Uses within-group demeaning to remove fixed effects, then pooled OLS with
cluster-robust standard errors.

# Arguments
- `d::PanelData{T}` — panel data
- `p::Int` — number of lags

# Keyword Arguments
- `dependent_vars::Union{Vector{String},Nothing}=nothing` — endogenous variable names
- `predet_vars::Vector{String}=String[]` — predetermined variable names
- `exog_vars::Vector{String}=String[]` — strictly exogenous variable names

# Examples
```julia
pd = xtset(df, :id, :time)
model = estimate_pvar_feols(pd, 2)
```
"""
function estimate_pvar_feols(d::PanelData{T}, p::Int;
                             dependent_vars::Union{Vector{String},Nothing}=nothing,
                             predet_vars::Vector{String}=String[],
                             exog_vars::Vector{String}=String[]) where {T<:AbstractFloat}
    p < 1 && throw(ArgumentError("Number of lags p must be positive"))

    dep_names = something(dependent_vars, copy(d.varnames))
    dep_idx = [findfirst(==(v), d.varnames) for v in dep_names]
    any(isnothing, dep_idx) && throw(ArgumentError("Some dependent variables not found"))
    dep_idx = Int[i for i in dep_idx]

    predet_idx = Int[]
    for v in predet_vars
        idx = findfirst(==(v), d.varnames)
        idx === nothing && throw(ArgumentError("Predetermined variable '$v' not found"))
        push!(predet_idx, idx)
    end
    exog_idx = Int[]
    for v in exog_vars
        idx = findfirst(==(v), d.varnames)
        idx === nothing && throw(ArgumentError("Exogenous variable '$v' not found"))
        push!(exog_idx, idx)
    end

    m_dim = length(dep_idx)
    n_predet = length(predet_idx)
    n_exog = length(exog_idx)
    K = m_dim * p + n_predet + n_exog

    N = ngroups(d)

    # Collect demeaned data per group, then pool
    Y_pool = Matrix{T}(undef, 0, m_dim)
    X_pool = Matrix{T}(undef, 0, K)
    group_ranges = Vector{UnitRange{Int}}(undef, N)
    obs_counts = Int[]
    row_offset = 0

    for g in 1:N
        gd = group_data(d, g)
        Y_g = Matrix{T}(gd.data[:, dep_idx])
        Ti = size(Y_g, 1)
        push!(obs_counts, Ti)

        Ti <= p && continue

        Y_eff = Y_g[(p+1):end, :]
        X_lag = _panel_lag(Y_g, p)

        X_full = X_lag
        if n_predet > 0
            X_full = hcat(X_full, gd.data[(p+1):end, predet_idx])
        end
        if n_exog > 0
            X_full = hcat(X_full, gd.data[(p+1):end, exog_idx])
        end

        # Demean
        Y_dm = _panel_demean(Y_eff)
        X_dm = _panel_demean(X_full)

        T_eff = size(Y_dm, 1)
        Y_pool = vcat(Y_pool, Y_dm)
        X_pool = vcat(X_pool, X_dm)
        group_ranges[g] = (row_offset+1):(row_offset+T_eff)
        row_offset += T_eff
    end

    total_obs = size(Y_pool, 1)
    total_obs < K && throw(ArgumentError("Not enough observations ($total_obs) for $K parameters"))

    # Pooled OLS equation by equation
    Phi = Matrix{T}(undef, m_dim, K)
    SE = Matrix{T}(undef, m_dim, K)
    PVAL = Matrix{T}(undef, m_dim, K)

    XtX_inv = robust_inv(X_pool' * X_pool)
    coef_vcov = [zeros(T, K, K) for _ in 1:m_dim]   # full per-equation cluster-robust covariance

    for eq in 1:m_dim
        y_eq = Y_pool[:, eq]
        phi_eq = XtX_inv * (X_pool' * y_eq)

        # Cluster-robust standard errors (groups are clusters)
        e_eq = y_eq - X_pool * phi_eq
        meat = zeros(T, K, K)
        for g in 1:N
            if isassigned(group_ranges, g)
                rng = group_ranges[g]
                Xe = X_pool[rng, :]' * e_eq[rng]
                meat .+= Xe * Xe'
            end
        end
        # Small-sample correction: N/(N-1) * (n-1)/(n-K)
        n_eff = total_obs
        correction = T(N) / T(N - 1) * T(n_eff - 1) / T(n_eff - K)
        V_cluster = correction * XtX_inv * meat * XtX_inv
        coef_vcov[eq] = V_cluster

        Phi[eq, :] = phi_eq
        SE[eq, :] = sqrt.(max.(diag(V_cluster), zero(T)))
        for k in 1:K
            z_stat = SE[eq, k] > 0 ? Phi[eq, k] / SE[eq, k] : T(NaN)
            PVAL[eq, k] = isnan(z_stat) ? T(NaN) : T(2 * (1 - cdf(Normal(), abs(z_stat))))
        end
    end

    # Sigma from WITHIN residuals: Y_pool/X_pool are already within-demeaned (lines above),
    # so the unit fixed effect α_i is annihilated and Σ estimates the innovation covariance
    # (not Var(α_i) + Σ, as the old level-residual reconstruction did).
    E_pool = Y_pool - X_pool * Phi'
    Sigma = (E_pool' * E_pool) ./ max(total_obs, 1)

    eff_obs = [length(group_ranges[g]) for g in 1:N if isassigned(group_ranges, g)]
    n_periods_max = maximum(obs_counts)
    empty_Z = [zeros(T, 0, 0) for _ in 1:N]
    empty_E = [zeros(T, 0, 0) for _ in 1:N]

    _pvar_check_boundary_roots("estimate_pvar_feols", Phi, m_dim, p)

    PVARModel{T}(
        Phi, Sigma, SE, PVAL,
        m_dim, p, n_predet, n_exog,
        dep_names, predet_vars, exog_vars,
        :fe_ols, :demean, :onestep, false,
        2, 99, false, false, 0,   # instrument knobs unused for FE-OLS
        N, n_periods_max, total_obs,
        (min=minimum(eff_obs), avg=mean(eff_obs), max=maximum(eff_obs)),
        empty_Z, empty_E, zeros(T, 0, 0), 0,
        d, coef_vcov
    )
end

function _pvar_check_boundary_roots(fn::AbstractString, Phi::AbstractMatrix{T},
                                    m_dim::Int, p::Int) where {T<:AbstractFloat}
    p > 0 && m_dim > 0 || return nothing
    A_block = @view Phi[:, 1:(m_dim * p)]
    all(isfinite, A_block) || return nothing
    np = m_dim * p
    F = zeros(T, np, np)
    for l in 1:p
        cols = ((l - 1) * m_dim + 1):(l * m_dim)
        F[1:m_dim, cols] .= @view A_block[:, cols]
    end
    if p > 1
        for i in 1:(p - 1)
            F[(i * m_dim + 1):((i + 1) * m_dim), ((i - 1) * m_dim + 1):(i * m_dim)] .= I(m_dim)
        end
    end
    max_mod = maximum(abs, eigvals(F))
    if isfinite(max_mod) && max_mod >= 0.999
        @warn "$fn: PVAR companion matrix has maximum eigenvalue modulus $(round(max_mod; digits=5)) (>= 0.999); model may be non-stationary or near unit root."
    end
    return nothing
end
