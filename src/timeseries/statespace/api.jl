# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Public API for the state-space module (EV-37, #445): out-of-sample forecasting via
the state recursion with variance accumulation.
"""

"""
    forecast(ss::StateSpaceModel, h::Integer; conf_level=DEFAULT_CI_MACRO) -> StateSpaceForecast

`h`-step-ahead forecast of a fitted [`StateSpaceModel`](@ref). Iterates the state
recursion `α̂ₜ₊ᵢ = c + T α̂ₜ₊ᵢ₋₁` from the last filtered state `a_{T|T}`, accumulating the
predictive state covariance `Pₜ₊ᵢ = T Pₜ₊ᵢ₋₁ Tᵀ + R Q Rᵀ`, and maps each to the
observation `ŷ = d + Z α̂` with predictive covariance `Z P Zᵀ + H`.

Returns a [`StateSpaceForecast`](@ref) (`<: AbstractForecastResult{T}`).
"""
function forecast(ss::StateSpaceModel{T}, h::Integer;
                  conf_level::Real=DEFAULT_CI_MACRO) where {T<:AbstractFloat}
    isfitted(ss) || throw(ArgumentError("forecast requires a fitted StateSpaceModel (call estimate_statespace / estimate_local_level / … first)"))
    h >= 1 || throw(ArgumentError("forecast horizon h must be ≥ 1, got $h"))
    lv = _validate_conf_level(conf_level)
    n_state, n_obs = ss.n_state, ss.n_obs
    RQR = Matrix{T}(Hermitian(ss.R * ss.Q * ss.R'))
    mean = zeros(T, h, n_obs)
    se = zeros(T, h, n_obs)
    state = zeros(T, h, n_state)
    state_cov = zeros(T, n_state, n_state, h)
    obs_cov = zeros(T, n_obs, n_obs, h)
    if ss.G === nothing
        a = Vector{T}(ss.filtered_state[end, :])
        P = Matrix{T}(ss.filtered_cov[:, :, end])
        for i in 1:h
            a = ss.c .+ ss.Tt * a
            P = ss.Tt * P * ss.Tt' + RQR
            P = (P + P') / 2
            ŷ = ss.d .+ ss.Z * a
            Fy = ss.Z * P * ss.Z' + ss.H
            Fy = (Fy + Fy') / 2
            state[i, :] = a
            state_cov[:, :, i] = P
            mean[i, :] = ŷ
            obs_cov[:, :, i] = Fy
            se[i, :] = sqrt.(max.(diag(Fy), zero(T)))
        end
    else
        # Compute exact (a_{T+1|T}, P_{T+1|T}) accounting for Cov(R η_T, ε_T) = R * G in O(1)
        # using the conditional Gaussian identity:
        #   α_{T+1} | (α_T, y_{T,m}) ~ N(c + Tt α_T + G_m H_m^{-1}(y_{T,m} - d_m - Z_m α_T),
        #                                RQR - G_m H_m^{-1} G_m')
        # so taking moments over α_T | y_{1:T} ~ N(a_{T|T}, P_{T|T}) yields exact
        #   a_{T+1|T} = c + Tt a_{T|T} + G_m H_m^{-1} (y_{T,m} - d_m - Z_m a_{T|T})
        #   P_{T+1|T} = (Tt - G_m H_m^{-1} Z_m) P_{T|T} (Tt - G_m H_m^{-1} Z_m)' + (RQR - G_m H_m^{-1} G_m')
        # without re-filtering 1:T_obs. Falls back to T_obs+1 filter only if H_m is singular.
        G_kern = Matrix{T}(ss.R * ss.G)
        a_T = Vector{T}(ss.filtered_state[end, :])
        P_T = Matrix{T}(ss.filtered_cov[:, :, end])
        y_T = @view ss.y[ss.T_obs, :]
        mask = .!isnan.(y_T)
        m_obs = count(mask)
        computed_o1 = false
        a = Vector{T}(undef, n_state)
        P = Matrix{T}(undef, n_state, n_state)
        if m_obs == 0
            a = ss.c .+ ss.Tt * a_T
            P = ss.Tt * P_T * ss.Tt' + RQR
            P = (P + P') / 2
            computed_o1 = true
        else
            H_m = Matrix{T}(ss.H[mask, mask])
            H_m = (H_m + H_m') / 2
            cf = cholesky(Symmetric(H_m); check=false)
            if issuccess(cf)
                dmin = minimum(abs, diag(cf.factors))
                dmax = maximum(abs, diag(cf.factors))
                if dmin > T(1e-6) * max(dmax, zero(T)) && dmin > zero(T)
                    Z_m = Matrix{T}(ss.Z[mask, :])
                    G_m = Matrix{T}(G_kern[:, mask])
                    e_post = Vector{T}(y_T[mask]) .- ss.d[mask] .- Z_m * a_T
                    GHinv = Matrix{T}((cf \ Matrix{T}(G_m'))')
                    a = ss.c .+ ss.Tt * a_T .+ GHinv * e_post
                    T_eff = ss.Tt - GHinv * Z_m
                    Q_eff = RQR - GHinv * G_m'
                    P = T_eff * P_T * T_eff' + Q_eff
                    P = (P + P') / 2
                    computed_o1 = true
                end
            end
        end
        if !computed_o1
            ykern = hcat(Matrix{T}(permutedims(ss.y)), fill(T(NaN), n_obs, 1))
            Hh = Matrix{T}(Hermitian(ss.H))
            dvec = all(iszero, ss.d) ? nothing : ss.d
            cvec = all(iszero, ss.c) ? nothing : ss.c
            store = KalmanFilterStore{T}(n_state, ss.T_obs + 1; innovations=false)
            _kalman_filter!(store, ykern, ss.Z, ss.Tt, RQR, Hh;
                            d=dvec, b=cvec, a0=ss.a1, P0=ss.P1,
                            scalar=(n_obs == 1), predict_first=false, G=G_kern)
            a = Vector{T}(store.a_pred[:, end])
            P = Matrix{T}((store.P_pred[:, :, end] + store.P_pred[:, :, end]') / 2)
        end
        for i in 1:h
            if i > 1
                a = ss.c .+ ss.Tt * a
                P = ss.Tt * P * ss.Tt' + RQR
                P = (P + P') / 2
            end
            ŷ = ss.d .+ ss.Z * a
            Fy = ss.Z * P * ss.Z' + ss.H
            Fy = (Fy + Fy') / 2
            state[i, :] = a
            state_cov[:, :, i] = P
            mean[i, :] = ŷ
            obs_cov[:, :, i] = Fy
            se[i, :] = sqrt.(max.(diag(Fy), zero(T)))
        end
    end
    z = T(_conf_z(lv))
    ci_lower = mean .- z .* se
    ci_upper = mean .+ z .* se
    return StateSpaceForecast{T}(mean, se, ci_lower, ci_upper, state, state_cov, obs_cov, Int(h), T(lv), ss.dates)
end

"""
    steady_state_kalman(ss::StateSpaceModel) -> SteadyStateKalman

Compute the steady-state Kalman filter for a [`StateSpaceModel`](@ref) using
`RQR = ss.R * ss.Q * ss.R'` and `G = ss.G === nothing ? nothing : ss.R * ss.G`.
"""
function steady_state_kalman(ss::StateSpaceModel{T}) where {T<:AbstractFloat}
    RQR = Matrix{T}(Hermitian(ss.R * ss.Q * ss.R'))
    G_kern = ss.G === nothing ? nothing : Matrix{T}(ss.R * ss.G)
    return steady_state_kalman(ss.Z, ss.H, ss.Tt, RQR; G=G_kern)
end
