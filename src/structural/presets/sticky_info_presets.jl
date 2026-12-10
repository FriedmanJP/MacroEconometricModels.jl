# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Canonical Sticky-Information macro presets (`V2X-02`, #1004):
- [`Presets.mankiw_reis_2002`](@ref): Mankiw & Reis (2002) Sticky-Information Phillips Curve (SIPC).
- [`Presets.mankiw_reis_2007`](@ref): Mankiw & Reis (2007) 3-sector pervasive sticky-information DSGE.
- [`Presets.trabandt_2007`](@ref): Trabandt (2007) New Keynesian sticky-information DSGE with Taylor rule.
"""

"""
    Presets.mankiw_reis_2002(; lambda=0.25, alpha=0.1, rho_m=0.5,
                               sigma_m=0.01) -> Economy

Mankiw & Reis (2002) Sticky-Information Phillips Curve (SIPC) economy with
persistent nominal aggregate demand growth `dm` (`Δm_t = ρ_m Δm_{t-1} + ε_{m,t}`),
output gap `y`, and inflation `pi`.

Written in the smooth full-information-limit form
``(1 - \\lambda)\\pi_t = \\lambda\\alpha y_t + (1 - \\lambda)\\mathbb{E}[\\pi_t + \\alpha(y_t - y_{t-1}) \\mid \\text{:firms}, t-1]``
so that `lambda = 1.0` collapses smoothly to classical dichotomy (`y = 0`, `pi = dm`)
while `lambda < 1` generates delayed, hump-shaped inflation and output responses
to monetary shocks.

# Keyword Arguments
- `lambda::Real=0.25`: quarterly probability that a firm updates its information set (in `(0, 1]`).
- `alpha::Real=0.1`: real rigidity / sensitivity of desired relative price to the output gap.
- `rho_m::Real=0.5`: AR(1) persistence of nominal demand growth `dm`.
- `sigma_m::Real=0.01`: innovation standard deviation of the monetary growth shock `eps_m`.

# References
- Mankiw, N. G., & Reis, R. (2002). Sticky information versus sticky prices.
  *Quarterly Journal of Economics*, 117(4), 1295–1328.
"""
function mankiw_reis_2002(;
    lambda::Real=0.25,
    alpha::Real=0.1,
    rho_m::Real=0.5,
    sigma_m::Real=0.01,
)
    params = Any[
        :lambda  => Float64(lambda),
        :alpha   => Float64(alpha),
        :rho_m   => Float64(rho_m),
        :sigma_m => Float64(sigma_m),
    ]
    vars = Symbol[:pi, :y, :dm]
    shocks = Any[:eps_m => :sigma_m]
    info = InformationDecl[
        InformationDecl(:firms, :sticky, nothing, Pair{Symbol,SymExpr}[:lambda => sym_ident(:lambda)],
                        :idiosyncratic, nothing, Pair{Symbol,SymExpr}[]),
    ]
    eqs = Any[
        :sipc   => :((1.0 - lambda) * pi[t] = lambda * alpha * y[t] + (1.0 - lambda) * 𝔼[pi[t] + alpha * (y[t] - y[t - 1]) | :firms, t - 1]),
        :demand => :(y[t] - y[t - 1] = dm[t] - pi[t]),
        :money  => :(dm[t] = rho_m * dm[t - 1] + eps_m[t]),
    ]
    ss_exprs = Pair{Symbol,Any}[
        :pi => :(0.0),
        :y  => :(0.0),
        :dm => :(0.0),
    ]
    blk = EquationBlock(
        :mankiw_reis_2002;
        params=params, variables=vars, shocks=shocks, information=info,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:mankiw_reis_2002, compile_now=true)
end

"""
    Presets.mankiw_reis_2007(; lambda_p=0.25, lambda_w=0.25, lambda_c=0.25,
                               alpha=0.15, psi_w=0.25, sigma_c=1.0,
                               phi_pi=1.5, phi_y=0.25, rho_r=0.5,
                               rho_a=0.85, rho_m=0.5,
                               sigma_a=0.01, sigma_m=0.005) -> Economy

Mankiw & Reis (2007) three-sector pervasive sticky-information general-equilibrium
DSGE model featuring distinct updating frequencies for price-setting firms
(`:firms => StickyInformation(lambda_p)`), wage-setting unions
(`:unions => StickyInformation(lambda_w)`), and consumption-smoothing households
(`:hh => StickyInformation(lambda_c)`).

# Keyword Arguments
- `lambda_p::Real=0.25`: firm price-plan information updating rate.
- `lambda_w::Real=0.25`: union wage-plan information updating rate.
- `lambda_c::Real=0.25`: household consumption-plan information updating rate.
- `alpha::Real=0.15`: price-setting output/real-wage slope.
- `psi_w::Real=0.25`: labor-market wage sensitivity to activity.
- `sigma_c::Real=1.0`: inverse intertemporal elasticity of substitution.
- `phi_pi::Real=1.5`: Taylor rule inflation response.
- `phi_y::Real=0.25`: Taylor rule output gap response.
- `rho_r::Real=0.5`: interest-rate smoothing coefficient.
- `rho_a::Real=0.85`: productivity shock AR(1) persistence.
- `rho_m::Real=0.5`: monetary policy shock AR(1) persistence.
- `sigma_a::Real=0.01`: productivity shock standard deviation.
- `sigma_m::Real=0.005`: monetary shock standard deviation.

# References
- Mankiw, N. G., & Reis, R. (2007). Sticky information in general equilibrium.
  *Journal of the European Economic Association*, 5(2–3), 603–613.
"""
function mankiw_reis_2007(;
    lambda_p::Real=0.25,
    lambda_w::Real=0.25,
    lambda_c::Real=0.25,
    alpha::Real=0.15,
    psi_w::Real=0.25,
    sigma_c::Real=1.0,
    phi_pi::Real=1.5,
    phi_y::Real=0.25,
    rho_r::Real=0.5,
    rho_a::Real=0.85,
    rho_m::Real=0.5,
    sigma_a::Real=0.01,
    sigma_m::Real=0.005,
)
    params = Any[
        :lambda_p => Float64(lambda_p),
        :lambda_w => Float64(lambda_w),
        :lambda_c => Float64(lambda_c),
        :alpha    => Float64(alpha),
        :psi_w    => Float64(psi_w),
        :sigma_c  => Float64(sigma_c),
        :phi_pi   => Float64(phi_pi),
        :phi_y    => Float64(phi_y),
        :rho_r    => Float64(rho_r),
        :rho_a    => Float64(rho_a),
        :rho_m    => Float64(rho_m),
        :sigma_a  => Float64(sigma_a),
        :sigma_m  => Float64(sigma_m),
    ]
    vars = Symbol[:y, :c, :pi, :w, :r_nom, :a_tfp, :m_shk]
    shocks = Any[
        :eps_a => :sigma_a,
        :eps_m => :sigma_m,
    ]
    info = InformationDecl[
        InformationDecl(:firms, :sticky, nothing, Pair{Symbol,SymExpr}[:lambda => sym_ident(:lambda_p)],
                        :idiosyncratic, nothing, Pair{Symbol,SymExpr}[]),
        InformationDecl(:unions, :sticky, nothing, Pair{Symbol,SymExpr}[:lambda => sym_ident(:lambda_w)],
                        :idiosyncratic, nothing, Pair{Symbol,SymExpr}[]),
        InformationDecl(:hh, :sticky, nothing, Pair{Symbol,SymExpr}[:lambda => sym_ident(:lambda_c)],
                        :idiosyncratic, nothing, Pair{Symbol,SymExpr}[]),
    ]
    eqs = Any[
        # Market clearing
        :goods  => :(y[t] = c[t]),
        # Sticky-information household Euler / consumption plan
        :hh_is  => :(c[t] = 𝔼[c[t + 1] - (1.0 / sigma_c) * (r_nom[t] - pi[t + 1]) | :hh]),
        # Sticky-information firm Phillips curve (price inflation reacts to real marginal cost w - a_tfp)
        :firms  => :((1.0 - lambda_p) * pi[t] = lambda_p * (alpha * y[t] + (w[t] - a_tfp[t])) + (1.0 - lambda_p) * 𝔼[pi[t] + alpha * (y[t] - y[t - 1]) + (w[t] - w[t - 1]) - (a_tfp[t] - a_tfp[t - 1]) | :firms, t - 1]),
        # Sticky-information union real-wage setting
        :unions => :(w[t] = 𝔼[psi_w * y[t] + (1.0 - psi_w) * a_tfp[t] | :unions]),
        # Inertial Taylor rule with persistent monetary shock
        :taylor => :(r_nom[t] = rho_r * r_nom[t - 1] + (1.0 - rho_r) * (phi_pi * pi[t] + phi_y * y[t]) + m_shk[t]),
        :tfp    => :(a_tfp[t] = rho_a * a_tfp[t - 1] + eps_a[t]),
        :mp     => :(m_shk[t] = rho_m * m_shk[t - 1] + eps_m[t]),
    ]
    ss_exprs = Pair{Symbol,Any}[
        :y     => :(0.0),
        :c     => :(0.0),
        :pi    => :(0.0),
        :w     => :(0.0),
        :r_nom => :(0.0),
        :a_tfp => :(0.0),
        :m_shk => :(0.0),
    ]
    blk = EquationBlock(
        :mankiw_reis_2007;
        params=params, variables=vars, shocks=shocks, information=info,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:mankiw_reis_2007, compile_now=true)
end

"""
    Presets.trabandt_2007(; lambda_p=0.25, beta=0.99, alpha=0.15, sigma=1.0,
                            h=0.65, phi_pi=1.5, phi_y=0.125, rho_i=0.7,
                            rho_a=0.9, rho_m=0.5,
                            sigma_a=0.01, sigma_m=0.0025) -> Economy

Trabandt (2007) sticky-information New Keynesian DSGE benchmark combining a
habit-augmented dynamic IS curve and inertial Taylor rule with a
sticky-information Phillips curve (`:firms => StickyInformation(lambda_p)`).

# Keyword Arguments
- `lambda_p::Real=0.25`: firm information updating probability.
- `beta::Real=0.99`: subjective discount factor.
- `alpha::Real=0.15`: real rigidity parameter in desired price setting.
- `sigma::Real=1.0`: inverse intertemporal elasticity of substitution.
- `h::Real=0.65`: internal consumption habit formation parameter.
- `phi_pi::Real=1.5`: Taylor rule inflation coefficient.
- `phi_y::Real=0.125`: Taylor rule output gap coefficient.
- `rho_i::Real=0.7`: Taylor rule interest-rate smoothing.
- `rho_a::Real=0.9`: TFP / natural-rate shock persistence.
- `rho_m::Real=0.5`: monetary shock persistence.
- `sigma_a::Real=0.01`: TFP shock standard deviation.
- `sigma_m::Real=0.0025`: monetary shock standard deviation.

# References
- Trabandt, M. (2007). Sticky information vs. sticky prices: A horse race in a
  DSGE framework. *Sveriges Riksbank Working Paper* No. 209.
"""
function trabandt_2007(;
    lambda_p::Real=0.25,
    beta::Real=0.99,
    alpha::Real=0.15,
    sigma::Real=1.0,
    h::Real=0.65,
    phi_pi::Real=1.5,
    phi_y::Real=0.125,
    rho_i::Real=0.7,
    rho_a::Real=0.9,
    rho_m::Real=0.5,
    sigma_a::Real=0.01,
    sigma_m::Real=0.0025,
)
    params = Any[
        :lambda_p => Float64(lambda_p),
        :beta     => Float64(beta),
        :alpha    => Float64(alpha),
        :sigma    => Float64(sigma),
        :h        => Float64(h),
        :phi_pi   => Float64(phi_pi),
        :phi_y    => Float64(phi_y),
        :rho_i    => Float64(rho_i),
        :rho_a    => Float64(rho_a),
        :rho_m    => Float64(rho_m),
        :sigma_a  => Float64(sigma_a),
        :sigma_m  => Float64(sigma_m),
    ]
    vars = Symbol[:y, :pi, :i_nom, :a_tfp, :m_pol]
    shocks = Any[
        :eps_a => :sigma_a,
        :eps_m => :sigma_m,
    ]
    info = InformationDecl[
        InformationDecl(:firms, :sticky, nothing, Pair{Symbol,SymExpr}[:lambda => sym_ident(:lambda_p)],
                        :idiosyncratic, nothing, Pair{Symbol,SymExpr}[]),
    ]
    eqs = Any[
        :is_curve => :(y[t] = (h / (1.0 + h)) * y[t - 1] + (1.0 / (1.0 + h)) * y[t + 1] - ((1.0 - h) / ((1.0 + h) * sigma)) * (i_nom[t] - pi[t + 1]) + (1.0 - rho_a) * a_tfp[t]),
        :sipc     => :((1.0 - lambda_p) * pi[t] = lambda_p * alpha * y[t] + (1.0 - lambda_p) * 𝔼[pi[t] + alpha * (y[t] - y[t - 1]) | :firms, t - 1]),
        :taylor   => :(i_nom[t] = rho_i * i_nom[t - 1] + (1.0 - rho_i) * (phi_pi * pi[t] + phi_y * y[t]) + m_pol[t]),
        :tfp      => :(a_tfp[t] = rho_a * a_tfp[t - 1] + eps_a[t]),
        :mp       => :(m_pol[t] = rho_m * m_pol[t - 1] + eps_m[t]),
    ]
    ss_exprs = Pair{Symbol,Any}[
        :y     => :(0.0),
        :pi    => :(0.0),
        :i_nom => :(0.0),
        :a_tfp => :(0.0),
        :m_pol => :(0.0),
    ]
    blk = EquationBlock(
        :trabandt_2007;
        params=params, variables=vars, shocks=shocks, information=info,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:trabandt_2007, compile_now=true)
end
