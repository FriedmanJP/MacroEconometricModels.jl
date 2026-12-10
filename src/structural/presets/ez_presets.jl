# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Macro-finance and recursive Epstein–Zin DSGE presets (`V2X-01`, #1003):
- [`Presets.caldara_ez_rbc`](@ref): Caldara et al. (2012) EZ-RBC model built via
  `@optimize` (`EpsteinZinIR`) supporting high risk aversion and global projection.
- [`Presets.bansal_yaron_2004`](@ref): Bansal & Yaron (2004) long-run risks
  endowment economy with stochastic volatility and equity/consumption claims.
- [`Presets.rudebusch_swanson_2012`](@ref): Rudebusch & Swanson (2012) sticky-price
  New Keynesian bond-pricing economy with high Epstein–Zin risk aversion.
- [`Presets.basu_bundick_2017`](@ref): Full 33-variable Basu & Bundick (2017)
  sticky-price New Keynesian DSGE with Epstein–Zin utility and demand uncertainty.
"""

"""
    Presets.caldara_ez_rbc(; beta=0.99, gamma=40.0, psi=1.5, alpha=0.36,
                             delta=0.025, rho_z=0.95, sigma_z=0.01) -> Economy

Caldara, Fernández-Villaverde, Rubio-Ramírez & Yao (2012) stochastic-growth
RBC model with recursive Epstein–Zin–Weil preferences, compiled via
[`OptimizeIR`](@ref) + [`EpsteinZinIR`](@ref) into overflow-free log-normalized
certainty-equivalent equations.

Supports extreme risk aversion (``\\gamma = 80``–``100``) without manual
rescaling and solves cleanly via both third-order perturbation and global
Smolyak collocation.

# Keyword Arguments
- `beta::Real=0.99`: subjective discount factor.
- `gamma::Real=40.0`: relative risk aversion coefficient.
- `psi::Real=1.5`: elasticity of intertemporal substitution.
- `alpha::Real=0.36`: capital share in Cobb–Douglas production.
- `delta::Real=0.025`: quarterly capital depreciation rate.
- `rho_z::Real=0.95`: AR(1) persistence of log TFP.
- `sigma_z::Real=0.01`: TFP innovation standard deviation.

# References
- Caldara, D., Fernández-Villaverde, J., Rubio-Ramírez, J. F., & Yao, W. (2012).
  Computing DSGE models with recursive preferences and stochastic volatility.
  *Review of Economic Dynamics*, 15(2), 188–206.
"""
function caldara_ez_rbc(;
    beta::Real=0.99,
    gamma::Real=40.0,
    psi::Real=1.5,
    alpha::Real=0.36,
    delta::Real=0.025,
    rho_z::Real=0.95,
    sigma_z::Real=0.01,
)
    params = Any[
        :beta    => Float64(beta),
        :gamma   => Float64(gamma),
        :psi     => Float64(psi),
        :alpha   => Float64(alpha),
        :delta   => Float64(delta),
        :rho_z   => Float64(rho_z),
        :sigma_z => Float64(sigma_z),
        :K_ss    => :(((1.0 / beta - 1.0 + delta) / alpha)^(1.0 / (alpha - 1.0))),
        :Y_ss    => :(K_ss^alpha),
        :I_ss    => :(delta * K_ss),
        :C_ss    => :(Y_ss - I_ss),
    ]

    vars = Symbol[:C, :K, :Y, :I, :z, :V_ez, :mu_ez, :m_sdf, :rf, :rk]
    shocks = Any[:eps_z => :sigma_z]

    res_con = ConstraintIR(
        :resource,
        :equality,
        parse_symexpr(:(C[t] + K[t])),
        :(==),
        parse_symexpr(:(exp(z[t]) * K[t - 1]^alpha + (1.0 - delta) * K[t - 1])),
    )
    ez_ir = EpsteinZinIR(
        parse_symexpr(:beta),
        parse_symexpr(:gamma),
        parse_symexpr(:psi);
        value_var=:V_ez,
        ce_var=:mu_ez,
    )
    opt = OptimizeIR(
        parse_symexpr(:beta),
        parse_symexpr(:(C[t])),
        Symbol[:C, :K],
        ConstraintIR[res_con];
        recursive=ez_ir,
    )

    eqs = Any[
        :prod     => :(Y[t] = exp(z[t]) * K[t - 1]^alpha),
        :inv_law  => :(I[t] = K[t] - (1.0 - delta) * K[t - 1]),
        :tfp_proc => :(z[t] = rho_z * z[t - 1] + eps_z[t]),
        :cap_ret  => :(rk[t] = alpha * exp(z[t]) * K[t - 1]^(alpha - 1.0) + 1.0 - delta),
        :sdf_def  => :(m_sdf[t] = log(beta) - (1.0 / psi) * (log(C[t]) - log(C[t - 1])) + (1.0 / psi - gamma) * (log(V_ez[t]) - log(mu_ez[t - 1]))),
        :rf_euler => :(1.0 = exp(m_sdf[t + 1] + rf[t])),
    ]

    ss_exprs = Pair{Symbol,Any}[
        :K     => :(K_ss),
        :Y     => :(Y_ss),
        :I     => :(I_ss),
        :C     => :(C_ss),
        :z     => :(0.0),
        :V_ez  => :(C_ss),
        :mu_ez => :(C_ss),
        :m_sdf => :(log(beta)),
        :rf    => :(-log(beta)),
        :rk    => :(1.0 / beta),
    ]

    blk = EquationBlock(
        :caldara_ez_rbc;
        params=params, variables=vars, shocks=shocks,
        equations=eqs, steady_state=ss_exprs, optimize=opt,
    )
    return Economy(blk; name=:caldara_ez_rbc, compile_now=true)
end

"""
    Presets.bansal_yaron_2004(; beta=0.998, gamma=10.0, psi=1.5,
                                mu_c=0.0015, mu_d=0.0015, rho=0.979,
                                phi_e=0.044, sigma_bar=0.0078, nu_1=0.987,
                                sigma_w=0.23e-5, phi_d=3.0, pi_d=4.5,
                                stochastic_volatility=true) -> Economy

Bansal & Yaron (2004) long-run risks endowment asset-pricing economy (monthly
calibration, `annualization=12`) with Epstein–Zin recursive preferences, a
persistent predictable growth component `x`, stochastic consumption volatility
`vol2`, log wealth-consumption ratio `zw`, log price-dividend ratio `zd`, log
SDF `m_sdf`, risk-free rate `rf`, consumption-claim return `r_c`, and levered
dividend equity return `r_m`.

# Keyword Arguments
- `beta::Real=0.998`: monthly subjective discount factor.
- `gamma::Real=10.0`: relative risk aversion coefficient.
- `psi::Real=1.5`: elasticity of intertemporal substitution.
- `mu_c::Real=0.0015`: unconditional mean monthly log consumption growth.
- `mu_d::Real=0.0015`: unconditional mean monthly log dividend growth.
- `rho::Real=0.979`: persistence of the long-run expected growth component `x`.
- `phi_e::Real=0.044`: volatility loading of the long-run growth shock.
- `sigma_bar::Real=0.0078`: steady-state monthly consumption growth standard deviation.
- `nu_1::Real=0.987`: persistence of the conditional variance process `vol2`.
- `sigma_w::Real=0.23e-5`: innovation standard deviation of conditional variance `vol2`.
- `phi_d::Real=3.0`: leverage loading of dividend growth on `x`.
- `pi_d::Real=4.5`: idiosyncratic dividend growth volatility multiple.
- `stochastic_volatility::Bool=true`: set `false` for homoskedastic Case I (`sigma_w = 0`).

# References
- Bansal, R., & Yaron, A. (2004). Risks for the long run: a potential resolution
  of asset pricing puzzles. *Journal of Finance*, 59(4), 1481–1509.
"""
function bansal_yaron_2004(;
    beta::Real=0.998,
    gamma::Real=10.0,
    psi::Real=1.5,
    mu_c::Real=0.0015,
    mu_d::Real=0.0015,
    rho::Real=0.979,
    phi_e::Real=0.044,
    sigma_bar::Real=0.0078,
    nu_1::Real=0.987,
    sigma_w::Real=0.23e-5,
    phi_d::Real=3.0,
    pi_d::Real=4.5,
    stochastic_volatility::Bool=true,
)
    sw = stochastic_volatility ? Float64(sigma_w) : 0.0
    params = Any[
        :beta      => Float64(beta),
        :gamma     => Float64(gamma),
        :psi       => Float64(psi),
        :mu_c      => Float64(mu_c),
        :mu_d      => Float64(mu_d),
        :rho       => Float64(rho),
        :phi_e     => Float64(phi_e),
        :sigma_bar => Float64(sigma_bar),
        :nu_1      => Float64(nu_1),
        :sigma_w   => sw,
        :phi_d     => Float64(phi_d),
        :pi_d      => Float64(pi_d),
        # Derived steady states (smooth across psi == 1 via ifelse)
        :q_ies     => :(1.0 - 1.0 / psi),
        :lv_c_ss   => :(ifelse(abs(q_ies) < 1e-8,
                               (beta / (1.0 - beta)) * mu_c,
                               -(1.0 / q_ies) * log((1.0 - beta * exp(q_ies * mu_c)) / (1.0 - beta)))),
        :lce_c_ss  => :(lv_c_ss + mu_c),
        :m_sdf_ss  => :(log(beta) - mu_c / psi),
        :rf_ss     => :(-m_sdf_ss),
        :zw_ss     => :(log(1.0 / (exp(rf_ss - mu_c) - 1.0))),
        :zd_ss     => :(log(1.0 / (exp(rf_ss - mu_d) - 1.0))),
    ]

    vars = Symbol[:dc, :x, :vol2, :dd, :lv_c, :lce_c, :m_sdf, :rf, :zw, :r_c, :zd, :r_m]
    shocks = Any[
        :eps_c => 1.0,
        :eps_x => 1.0,
        :eps_w => :sigma_w,
        :eps_d => 1.0,
    ]

    eqs = Any[
        :c_growth  => :(dc[t] = mu_c + x[t - 1] + sqrt(vol2[t - 1]) * eps_c[t]),
        :lrr_state => :(x[t] = rho * x[t - 1] + phi_e * sqrt(vol2[t - 1]) * eps_x[t]),
        :vol_proc  => :(vol2[t] = (1.0 - nu_1) * sigma_bar^2 + nu_1 * vol2[t - 1] + eps_w[t]),
        :d_growth  => :(dd[t] = mu_d + phi_d * x[t - 1] + pi_d * sqrt(vol2[t - 1]) * eps_d[t]),
        :ez_ce     => :(0.0 = expm1_div(lv_c[t + 1] + dc[t + 1] - lce_c[t], 1.0 - gamma)),
        :ez_val    => :(0.0 = (1.0 - beta) * expm1_div(-lv_c[t], 1.0 - 1.0 / psi) + beta * expm1_div(lce_c[t] - lv_c[t], 1.0 - 1.0 / psi)),
        :sdf_def   => :(m_sdf[t] = log(beta) - (1.0 / psi) * dc[t] + (1.0 / psi - gamma) * (lv_c[t] + dc[t] - lce_c[t - 1])),
        :rf_euler  => :(1.0 = exp(m_sdf[t + 1] + rf[t])),
        :wc_euler  => :(exp(zw[t]) = exp(m_sdf[t + 1] + dc[t + 1]) * (exp(zw[t + 1]) + 1.0)),
        :rc_def    => :(r_c[t] = log(exp(zw[t]) + 1.0) - zw[t - 1] + dc[t]),
        :pd_euler  => :(exp(zd[t]) = exp(m_sdf[t + 1] + dd[t + 1]) * (exp(zd[t + 1]) + 1.0)),
        :rm_def    => :(r_m[t] = log(exp(zd[t]) + 1.0) - zd[t - 1] + dd[t]),
    ]

    ss_exprs = Pair{Symbol,Any}[
        :dc    => :(mu_c),
        :x     => :(0.0),
        :vol2  => :(sigma_bar^2),
        :dd    => :(mu_d),
        :lv_c  => :(lv_c_ss),
        :lce_c => :(lce_c_ss),
        :m_sdf => :(m_sdf_ss),
        :rf    => :(rf_ss),
        :zw    => :(zw_ss),
        :r_c   => :(rf_ss),
        :zd    => :(zd_ss),
        :r_m   => :(rf_ss),
    ]

    blk = EquationBlock(
        :bansal_yaron_2004;
        params=params, variables=vars, shocks=shocks,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:bansal_yaron_2004, compile_now=true)
end

"""
    Presets.rudebusch_swanson_2012(; beta=0.99, gamma=75.0, psi=0.5, alpha=0.33,
                                     nu=0.35, phi_p=100.0, theta_p=6.0, pi_ss=0.005,
                                     phi_pi=1.53, phi_y=0.25, rho_i=0.73,
                                     rho_a=0.95, sigma_a=0.007, sigma_i=0.0025) -> Economy

Rudebusch & Swanson (2012) sticky-price New Keynesian bond-pricing DSGE model
with recursive Epstein–Zin preferences (high risk aversion ``\\gamma = 75``),
generating upward-sloping nominal yield curves and positive nominal term premia
under supply-driven inflation risk at higher perturbation orders.

# Keyword Arguments
- `beta::Real=0.99`: quarterly subjective discount factor.
- `gamma::Real=75.0`: relative risk aversion coefficient.
- `psi::Real=0.5`: elasticity of intertemporal substitution.
- `alpha::Real=0.33`: fixed-capital exponent in production.
- `nu::Real=0.35`: consumption weight in the Cobb–Douglas consumption-leisure bundle.
- `phi_p::Real=100.0`: Rotemberg quadratic price adjustment cost parameter.
- `theta_p::Real=6.0`: elasticity of substitution across differentiated goods.
- `pi_ss::Real=0.005`: steady-state quarterly net inflation rate (2% annualized).
- `phi_pi::Real=1.53`: Taylor rule response to inflation.
- `phi_y::Real=0.25`: Taylor rule response to output gap.
- `rho_i::Real=0.73`: interest-rate smoothing coefficient.
- `rho_a::Real=0.95`: TFP AR(1) persistence.
- `sigma_a::Real=0.007`: TFP innovation standard deviation.
- `sigma_i::Real=0.0025`: monetary policy shock standard deviation.

# References
- Rudebusch, G. D., & Swanson, E. T. (2012). The bond premium in a DSGE model
  with long-run real and nominal risks. *American Economic Journal:
  Macroeconomics*, 4(1), 105–143.
"""
function rudebusch_swanson_2012(;
    beta::Real=0.99,
    gamma::Real=75.0,
    psi::Real=0.5,
    alpha::Real=0.33,
    nu::Real=0.35,
    phi_p::Real=100.0,
    theta_p::Real=6.0,
    pi_ss::Real=0.005,
    phi_pi::Real=1.53,
    phi_y::Real=0.25,
    rho_i::Real=0.73,
    rho_a::Real=0.95,
    sigma_a::Real=0.007,
    sigma_i::Real=0.0025,
)
    params = Any[
        :beta    => Float64(beta),
        :gamma   => Float64(gamma),
        :psi     => Float64(psi),
        :alpha   => Float64(alpha),
        :nu      => Float64(nu),
        :phi_p   => Float64(phi_p),
        :theta_p => Float64(theta_p),
        :pi_ss   => Float64(pi_ss),
        :phi_pi  => Float64(phi_pi),
        :phi_y   => Float64(phi_y),
        :rho_i   => Float64(rho_i),
        :rho_a   => Float64(rho_a),
        :sigma_a => Float64(sigma_a),
        :sigma_i => Float64(sigma_i),
        :mc_ss   => :((theta_p - 1.0) / theta_p),
        :lratio  => :((nu / (1.0 - nu)) * (1.0 - alpha) * mc_ss),
        :N_ss    => :(lratio / (1.0 + lratio)),
        :Y_ss    => :(N_ss^(1.0 - alpha)),
        :C_ss    => :(Y_ss),
        :w_ss    => :((1.0 - alpha) * mc_ss * Y_ss / N_ss),
        :u_ss    => :(C_ss^nu * (1.0 - N_ss)^(1.0 - nu)),
        :r_nom_ss => :(-log(beta) + log(1.0 + pi_ss)),
    ]

    vars = Symbol[:Y, :C, :N, :w, :mc, :pi, :u_flow, :lv, :lce, :m_sdf, :m_nom, :rf, :r_nom, :a]
    shocks = Any[:eps_a => :sigma_a, :eps_i => :sigma_i]

    eqs = Any[
        :prod      => :(Y[t] = exp(a[t]) * N[t]^(1.0 - alpha)),
        :resource  => :(Y[t] = C[t] + 0.5 * phi_p * (pi[t] - pi_ss)^2 * Y[t]),
        :labor_mrs => :(((1.0 - nu) / nu) * (C[t] / (1.0 - N[t])) = w[t]),
        :mc_def    => :(mc[t] = w[t] / ((1.0 - alpha) * Y[t] / N[t])),
        :nkpc      => :((1.0 - theta_p) + theta_p * mc[t] - phi_p * (pi[t] - pi_ss) * (1.0 + pi[t]) + phi_p * exp(m_sdf[t + 1]) * (pi[t + 1] - pi_ss) * (1.0 + pi[t + 1]) * (Y[t + 1] / Y[t]) = 0.0),
        :flow_def  => :(u_flow[t] = C[t]^nu * (1.0 - N[t])^(1.0 - nu)),
        :ez_ce     => :(0.0 = expm1_div(lv[t + 1] - lce[t], 1.0 - gamma)),
        :ez_val    => :(0.0 = (1.0 - beta) * expm1_div(log(u_flow[t]) - lv[t], 1.0 - 1.0 / psi) + beta * expm1_div(lce[t] - lv[t], 1.0 - 1.0 / psi)),
        :sdf_real  => :(m_sdf[t] = log(beta) + log(C[t - 1]) - log(C[t]) + (1.0 - 1.0 / psi) * (log(u_flow[t]) - log(u_flow[t - 1])) + (1.0 / psi - gamma) * (lv[t] - lce[t - 1])),
        :sdf_nom   => :(m_nom[t] = m_sdf[t] - log(1.0 + pi[t])),
        :rf_euler  => :(1.0 = exp(m_sdf[t + 1] + rf[t])),
        :nom_euler => :(1.0 = exp(m_nom[t + 1] + r_nom[t])),
        :taylor    => :(r_nom[t] = rho_i * r_nom[t - 1] + (1.0 - rho_i) * (r_nom_ss + phi_pi * (pi[t] - pi_ss) + phi_y * log(Y[t] / Y_ss)) + eps_i[t]),
        :tfp_proc  => :(a[t] = rho_a * a[t - 1] + eps_a[t]),
    ]

    ss_exprs = Pair{Symbol,Any}[
        :Y      => :(Y_ss),
        :C      => :(C_ss),
        :N      => :(N_ss),
        :w      => :(w_ss),
        :mc     => :(mc_ss),
        :pi     => :(pi_ss),
        :u_flow => :(u_ss),
        :lv     => :(log(u_ss)),
        :lce    => :(log(u_ss)),
        :m_sdf  => :(log(beta)),
        :m_nom  => :(log(beta) - log(1.0 + pi_ss)),
        :rf     => :(-log(beta)),
        :r_nom  => :(r_nom_ss),
        :a      => :(0.0),
    ]

    blk = EquationBlock(
        :rudebusch_swanson_2012;
        params=params, variables=vars, shocks=shocks,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:rudebusch_swanson_2012, compile_now=true)
end

"""
    Presets.basu_bundick_2017(; beta=0.994, gamma=80.0, psi=0.95, eta=0.3489,
                                alpha=0.333, delta_0=0.025, delta_2=0.00031,
                                phi_k=2.0901, phi_p=100.0, theta_mu=6.0,
                                pi_bar=1.005, rho_r=0.0, rho_pi=1.5, rho_y=0.2,
                                rho_a=0.93564, sigma_a_bar=0.0026251,
                                rho_sigma_a=0.74227, sigma_vol_a=0.0025022,
                                rho_z=0.98793, sigma_z=0.0012857,
                                sigma_r=0.002, delta_c=0.975) -> Economy

Full 33-variable Basu & Bundick (2017) sticky-price New Keynesian DSGE model
with recursive Epstein–Zin preferences (``\\gamma = 80``, ``\\psi = 0.95``),
endogenous capital utilization, investment adjustment costs, fixed production
costs, Rotemberg sticky prices, output-growth Taylor rule, and time-varying
preference/demand uncertainty (`vol_a`, `eps_vol_a`), together with equity and
term-structure pricing variables.

Designed to be solved at third order (`solve(econ; order=3)`) via the sparse
per-equation derivative engine and analyzed around the risky steady state via
`stochastic_steady_state` and `irf(sol, H; from=:stochastic_ss)`.

# Keyword Arguments
- `beta::Real=0.994`: quarterly subjective discount factor.
- `gamma::Real=80.0`: relative risk aversion coefficient.
- `psi::Real=0.95`: elasticity of intertemporal substitution.
- `eta::Real=0.3489`: consumption weight in the Cobb–Douglas consumption-leisure bundle (targeting Frisch elasticity `2.0`).
- `alpha::Real=0.333`: capital share in production.
- `delta_0::Real=0.025`: steady-state quarterly capital depreciation rate.
- `delta_2::Real=0.00031`: convex capital-utilization depreciation curvature.
- `phi_k::Real=2.0901`: quadratic investment-to-capital adjustment cost parameter.
- `phi_p::Real=100.0`: Rotemberg quadratic price adjustment cost parameter.
- `theta_mu::Real=6.0`: elasticity of substitution across differentiated goods.
- `pi_bar::Real=1.005`: steady-state gross quarterly inflation.
- `rho_r::Real=0.0`: Taylor rule interest-rate smoothing.
- `rho_pi::Real=1.5`: Taylor rule inflation response.
- `rho_y::Real=0.2`: Taylor rule output growth response.
- `rho_a::Real=0.93564`: persistence of the preference/demand shock.
- `sigma_a_bar::Real=0.0026251`: steady-state standard deviation of the demand shock.
- `rho_sigma_a::Real=0.74227`: AR(1) persistence of demand volatility `vol_a`.
- `sigma_vol_a::Real=0.0025022`: innovation standard deviation of demand uncertainty `vol_a`.
- `rho_z::Real=0.98793`: persistence of log TFP.
- `sigma_z::Real=0.0012857`: TFP innovation standard deviation.
- `sigma_r::Real=0.002`: monetary policy shock standard deviation.
- `delta_c::Real=0.975`: geometric decay parameter of the long-term nominal consol (40-quarter duration).

# References
- Basu, S., & Bundick, B. (2017). Uncertainty shocks in a model of effective
  demand. *Econometrica*, 85(3), 937–958.
"""
function basu_bundick_2017(;
    beta::Real=0.994,
    gamma::Real=80.0,
    psi::Real=0.95,
    eta::Real=0.3489,
    alpha::Real=0.333,
    delta_0::Real=0.025,
    delta_2::Real=0.00031,
    phi_k::Real=2.0901,
    phi_p::Real=100.0,
    theta_mu::Real=6.0,
    pi_bar::Real=1.005,
    rho_r::Real=0.0,
    rho_pi::Real=1.5,
    rho_y::Real=0.2,
    rho_a::Real=0.93564,
    sigma_a_bar::Real=0.0026251,
    rho_sigma_a::Real=0.74227,
    sigma_vol_a::Real=0.0025022,
    rho_z::Real=0.98793,
    sigma_z::Real=0.0012857,
    sigma_r::Real=0.002,
    delta_c::Real=0.975,
)
    params = Any[
        :beta        => Float64(beta),
        :gamma       => Float64(gamma),
        :psi         => Float64(psi),
        :eta         => Float64(eta),
        :alpha       => Float64(alpha),
        :delta_0     => Float64(delta_0),
        :delta_2     => Float64(delta_2),
        :phi_k       => Float64(phi_k),
        :phi_p       => Float64(phi_p),
        :theta_mu    => Float64(theta_mu),
        :pi_bar      => Float64(pi_bar),
        :rho_r       => Float64(rho_r),
        :rho_pi      => Float64(rho_pi),
        :rho_y       => Float64(rho_y),
        :rho_a       => Float64(rho_a),
        :sigma_a_bar => Float64(sigma_a_bar),
        :rho_sigma_a => Float64(rho_sigma_a),
        :sigma_vol_a => Float64(sigma_vol_a),
        :rho_z       => Float64(rho_z),
        :sigma_z     => Float64(sigma_z),
        :sigma_r     => Float64(sigma_r),
        :delta_c     => Float64(delta_c),
        # Derived closed-form steady state (normalized Y_ss = 1.0, u_cap_ss = 1.0, q_k_ss = 1.0)
        :mc_ss       => :((theta_mu - 1.0) / theta_mu),
        :R_k_ss      => :(1.0 / beta - 1.0 + delta_0),
        :delta_1     => :(R_k_ss),
        :Y_ss        => :(1.0),
        :K_ss        => :(alpha / R_k_ss),
        :I_ss        => :(delta_0 * K_ss),
        :C_ss        => :(Y_ss - I_ss),
        :N_ss        => :((eta / (1.0 - eta)) * (1.0 - alpha) / (C_ss + (eta / (1.0 - eta)) * (1.0 - alpha))),
        :W_ss        => :((1.0 - alpha) / N_ss),
        :A_norm      => :(1.0 / (mc_ss * K_ss^alpha * N_ss^(1.0 - alpha))),
        :Psi_fc      => :((1.0 - mc_ss) * A_norm * K_ss^alpha * N_ss^(1.0 - alpha)),
        :D_eq_ss     => :(Y_ss - W_ss * N_ss - I_ss),
        :u_ss        => :(C_ss^eta * (1.0 - N_ss)^(1.0 - eta)),
        :R_real_ss   => :(1.0 / beta),
        :R_nom_ss    => :(pi_bar / beta),
        :P_eq_ss     => :(D_eq_ss * beta / (1.0 - beta)),
        :P_consol_ss => :((beta / pi_bar) / (1.0 - delta_c * beta / pi_bar)),
        :y_consol_ss => :(1.0 / P_consol_ss + delta_c - 1.0),
    ]

    # 33 endogenous variables spanning macro, EZ preferences, stochastic volatility, and asset pricing
    vars = Symbol[
        :Y, :C, :I, :K, :N, :u_cap, :K_eff, :W, :R_k, :q_k,
        :mc, :pi, :R_nom, :R_real, :D_eq, :markup,
        :u_flow, :lv, :lce, :m_sdf, :m_nom,
        :a_pref, :vol_a, :z_tfp, :m_pol,
        :P_eq, :r_eq, :eq_prem, :q_b1, :q_b2, :P_consol, :y_consol, :term_spread,
    ]
    shocks = Any[
        :eps_a     => 1.0,
        :eps_vol_a => :sigma_vol_a,
        :eps_z     => :sigma_z,
        :eps_r     => :sigma_r,
    ]

    eqs = Any[
        # Macro production (with zero-profit fixed cost Psi_fc), utilization, capital & resource block
        :eff_cap   => :(K_eff[t] = u_cap[t] * K[t - 1]),
        :prod      => :(Y[t] = A_norm * K_eff[t]^alpha * (exp(z_tfp[t]) * N[t])^(1.0 - alpha) - Psi_fc),
        :resource  => :(Y[t] = C[t] + I[t] + 0.5 * phi_p * (pi[t] / pi_bar - 1.0)^2 * Y[t]),
        :cap_acc   => :(K[t] = (1.0 - (delta_0 + delta_1 * (u_cap[t] - 1.0) + 0.5 * delta_2 * (u_cap[t] - 1.0)^2) - 0.5 * phi_k * (I[t] / K[t - 1] - delta_0)^2) * K[t - 1] + I[t]),
        :util_foc  => :(R_k[t] = q_k[t] * (delta_1 + delta_2 * (u_cap[t] - 1.0))),
        :inv_foc   => :(1.0 = q_k[t] * (1.0 - phi_k * (I[t] / K[t - 1] - delta_0))),
        :cap_euler => :(q_k[t] = exp(m_sdf[t + 1]) * (R_k[t + 1] * u_cap[t + 1] + q_k[t + 1] * (1.0 - (delta_0 + delta_1 * (u_cap[t + 1] - 1.0) + 0.5 * delta_2 * (u_cap[t + 1] - 1.0)^2) + 0.5 * phi_k * ((I[t + 1] / K[t])^2 - delta_0^2)))),
        :labor_dem => :(W[t] * N[t] = (1.0 - alpha) * mc[t] * (Y[t] + Psi_fc)),
        :cap_dem   => :(R_k[t] * K_eff[t] = alpha * mc[t] * (Y[t] + Psi_fc)),
        :labor_sup => :(((1.0 - eta) / eta) * (C[t] / (1.0 - N[t])) = W[t]),
        :nkpc      => :((1.0 - theta_mu) + theta_mu * mc[t] - phi_p * (pi[t] / pi_bar - 1.0) * (pi[t] / pi_bar) + phi_p * exp(m_sdf[t + 1]) * (pi[t + 1] / pi_bar - 1.0) * (pi[t + 1] / pi_bar) * (Y[t + 1] / Y[t]) = 0.0),
        :taylor    => :(log(R_nom[t] / R_nom_ss) = rho_r * log(R_nom[t - 1] / R_nom_ss) + (1.0 - rho_r) * (rho_pi * log(pi[t] / pi_bar) + rho_y * log(Y[t] / Y[t - 1])) + m_pol[t]),
        :nom_euler => :(1.0 = exp(m_nom[t + 1]) * R_nom[t]),
        :real_eul  => :(1.0 = exp(m_sdf[t + 1]) * R_real[t]),
        :div_def   => :(D_eq[t] = Y[t] - W[t] * N[t] - I[t] - 0.5 * phi_p * (pi[t] / pi_bar - 1.0)^2 * Y[t]),
        :mkup_def  => :(markup[t] = 1.0 / mc[t]),
        # Overflow-free Epstein-Zin preference & SDF block (Basu & Bundick 2017 eq. 1 demand shock a_pref)
        :flow_def  => :(u_flow[t] = C[t]^eta * (1.0 - N[t])^(1.0 - eta)),
        :ez_ce     => :(0.0 = expm1_div(lv[t + 1] - lce[t], 1.0 - gamma)),
        :ez_val    => :(0.0 = (1.0 - beta) * (exp(a_pref[t]) * expm1_div(log(u_flow[t]) - lv[t], 1.0 - 1.0 / psi) + expm1_div(a_pref[t], 1.0) / (1.0 - 1.0 / psi)) + beta * expm1_div(lce[t] - lv[t], 1.0 - 1.0 / psi)),
        :sdf_real  => :(m_sdf[t] = log(beta) + (a_pref[t] - a_pref[t - 1]) + log(C[t - 1]) - log(C[t]) + (1.0 - 1.0 / psi) * (log(u_flow[t]) - log(u_flow[t - 1])) + (1.0 / psi - gamma) * (lv[t] - lce[t - 1])),
        :sdf_nom   => :(m_nom[t] = m_sdf[t] - log(pi[t])),
        # Exogenous processes & stochastic demand volatility
        :pref_proc => :(a_pref[t] = rho_a * a_pref[t - 1] + vol_a[t - 1] * eps_a[t]),
        :vol_proc  => :(vol_a[t] = (1.0 - rho_sigma_a) * sigma_a_bar + rho_sigma_a * vol_a[t - 1] + eps_vol_a[t]),
        :tfp_proc  => :(z_tfp[t] = rho_z * z_tfp[t - 1] + eps_z[t]),
        :mp_proc   => :(m_pol[t] = eps_r[t]),
        # Asset-pricing & term-structure block
        :eq_price  => :(P_eq[t] = exp(m_sdf[t + 1]) * (P_eq[t + 1] + D_eq[t + 1])),
        :eq_ret    => :(r_eq[t] = log((P_eq[t] + D_eq[t]) / P_eq[t - 1])),
        :eq_prem   => :(eq_prem[t] = r_eq[t + 1] - log(R_real[t])),
        :bond_1q   => :(q_b1[t] = 1.0 / R_real[t]),
        :bond_2q   => :(q_b2[t] = exp(m_sdf[t + 1]) * q_b1[t + 1]),
        :consol_p  => :(P_consol[t] = exp(m_nom[t + 1]) * (1.0 + delta_c * P_consol[t + 1])),
        :consol_y  => :(y_consol[t] = 1.0 / P_consol[t] + delta_c - 1.0),
        :tspread   => :(term_spread[t] = y_consol[t] - (R_nom[t] - 1.0)),
    ]

    ss_exprs = Pair{Symbol,Any}[
        :Y           => :(Y_ss),
        :C           => :(C_ss),
        :I           => :(I_ss),
        :K           => :(K_ss),
        :N           => :(N_ss),
        :u_cap       => :(1.0),
        :K_eff       => :(K_ss),
        :W           => :(W_ss),
        :R_k         => :(R_k_ss),
        :q_k         => :(1.0),
        :mc          => :(mc_ss),
        :pi          => :(pi_bar),
        :R_nom       => :(R_nom_ss),
        :R_real      => :(R_real_ss),
        :D_eq        => :(D_eq_ss),
        :markup      => :(1.0 / mc_ss),
        :u_flow      => :(u_ss),
        :lv          => :(log(u_ss)),
        :lce         => :(log(u_ss)),
        :m_sdf       => :(log(beta)),
        :m_nom       => :(log(beta) - log(pi_bar)),
        :a_pref      => :(0.0),
        :vol_a       => :(sigma_a_bar),
        :z_tfp       => :(0.0),
        :m_pol       => :(0.0),
        :P_eq        => :(P_eq_ss),
        :r_eq        => :(-log(beta)),
        :eq_prem     => :(0.0),
        :q_b1        => :(beta),
        :q_b2        => :(beta^2),
        :P_consol    => :(P_consol_ss),
        :y_consol    => :(y_consol_ss),
        :term_spread => :(y_consol_ss - (R_nom_ss - 1.0)),
    ]

    blk = EquationBlock(
        :basu_bundick_2017;
        params=params, variables=vars, shocks=shocks,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:basu_bundick_2017, compile_now=true)
end
