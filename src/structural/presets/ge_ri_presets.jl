# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Canonical General-Equilibrium Rational Inattention, Exogenous Dispersed
Information, and Endogenous-Gain HANK-RI presets (`V2X-05`, #1030):
- [`Presets.mackowiak_wiederholt_2015`](@ref): Maćkowiak & Wiederholt (2015) GE business-cycle RI DSGE.
- [`Presets.afrouzi_yang_2021`](@ref): Afrouzi & Yang (2021) GE dynamic RI Phillips curve.
- [`Presets.woodford_2003`](@ref): Woodford (2003) exogenous dispersed-information beauty contest.
- [`Presets.hank_ri`](@ref): Heterogeneous-agent economy with rationally inattentive households.
"""

"""
    Presets.mackowiak_wiederholt_2015(; capacity=3.0, r=0.85, beta=0.99,
                                        rho_m=0.8, sigma_m=0.005,
                                        rho_i=0.6, sigma_i=0.05,
                                        w_agg=1.0, w_idio=1.0) -> Economy

Maćkowiak & Wiederholt (2015) general-equilibrium business-cycle model under
Rational Inattention, coupling multi-block shared-capacity water-filling across
aggregate (`:agg`) and idiosyncratic (`:idio`) firm tracking targets with
general-equilibrium aggregate price (`p_agg`), inflation (`pi`), and real
output (`y`) dynamics.

Under the baseline calibration (`sigma_i ≫ sigma_m`), optimal attention
allocation assigns strictly more capacity to idiosyncratic shocks than aggregate
shocks (``\\kappa_{\\text{idio}} > \\kappa_{\\text{agg}}``), generating
delayed, muted aggregate price responses and persistent real effects of nominal
demand shocks. Setting `capacity=Inf` collapses identically to full-information
rational expectations.

# Keyword Arguments
- `capacity::Real=3.0`: total shared Shannon capacity ``\\kappa`` in bits (`Inf` recovers FIRE).
- `r::Real=0.85`: strategic complementarity in price setting (``r \\in [0, 1)``).
- `beta::Real=0.99`: quarterly discount factor.
- `rho_m::Real=0.8`: AR(1) persistence of nominal aggregate demand `q_nom`.
- `sigma_m::Real=0.005`: innovation standard deviation of nominal aggregate demand.
- `rho_i::Real=0.6`: AR(1) persistence of idiosyncratic firm-level productivity `z_idio`.
- `sigma_i::Real=0.05`: innovation standard deviation of idiosyncratic productivity.
- `w_agg::Real=1.0`: quadratic tracking weight on the aggregate price-setting block.
- `w_idio::Real=1.0`: quadratic tracking weight on the idiosyncratic tracking block.

# References
- Maćkowiak, B., & Wiederholt, M. (2015). Business cycle dynamics under
  rational inattention. *Review of Economic Studies*, 82(4), 1502–1532.
"""
function mackowiak_wiederholt_2015(;
    capacity::Real=3.0,
    r::Real=0.85,
    beta::Real=0.99,
    rho_m::Real=0.8,
    sigma_m::Real=0.005,
    rho_i::Real=0.6,
    sigma_i::Real=0.05,
    w_agg::Real=1.0,
    w_idio::Real=1.0,
)
    params = Any[
        :kappa   => Float64(capacity),
        :r       => Float64(r),
        :beta    => Float64(beta),
        :rho_m   => Float64(rho_m),
        :sigma_m => Float64(sigma_m),
        :rho_i   => Float64(rho_i),
        :sigma_i => Float64(sigma_i),
        :w_agg   => Float64(w_agg),
        :w_idio  => Float64(w_idio),
    ]
    vars = Symbol[:q_nom, :p_agg, :p_star_agg, :y, :pi, :z_idio]
    shocks = Any[
        :eps_m => :sigma_m,
        :eps_i => :sigma_i,
    ]
    info = InformationDecl[
        InformationDecl(
            :firms,
            :shannon,
            nothing,
            Pair{Symbol,SymExpr}[
                :capacity => sym_ident(:kappa),
                :__units => sym_const(1.0),
                :__weight_agg => sym_ident(:w_agg),
                :__weight_idio => sym_ident(:w_idio),
            ],
            :idiosyncratic,
            sym_ident(:beta),
            Pair{Symbol,SymExpr}[
                :agg => parse_symexpr(:(p_star_agg[t])),
                :idio => parse_symexpr(:(z_idio[t])),
            ],
        ),
    ]
    eqs = Any[
        :nom_dem   => :(q_nom[t] = rho_m * q_nom[t - 1] + eps_m[t]),
        :p_star    => :(p_star_agg[t] = (1.0 - r) * q_nom[t] + r * p_agg[t]),
        :pricing   => :(p_agg[t] = 𝔼[p_star_agg[t] | :firms]),
        :output    => :(y[t] = q_nom[t] - p_agg[t]),
        :infl      => :(pi[t] = p_agg[t] - p_agg[t - 1]),
        :idio_proc => :(z_idio[t] = rho_i * z_idio[t - 1] + eps_i[t]),
    ]
    ss_exprs = Pair{Symbol,Any}[
        :q_nom      => :(0.0),
        :p_agg      => :(0.0),
        :p_star_agg => :(0.0),
        :y          => :(0.0),
        :pi         => :(0.0),
        :z_idio     => :(0.0),
    ]
    blk = EquationBlock(
        :mackowiak_wiederholt_2015;
        params=params, variables=vars, shocks=shocks, information=info,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:mackowiak_wiederholt_2015, compile_now=true)
end

"""
    Presets.afrouzi_yang_2021(; omega=1e-6, beta=0.99, alpha=0.15, sigma=1.0,
                                phi_pi=1.5, phi_y=0.125, rho_r=0.5,
                                rho_m=0.5, sigma_m=0.01) -> Economy

Afrouzi & Yang (2021) dynamic general-equilibrium Rational Inattention Phillips
curve economy coupling a forward-looking FIRE dynamic IS curve and Taylor rule
with a rationally inattentive price-setting sector parameterized by marginal
information cost `omega` (per nat).

Setting `omega = 0.0` collapses identically to the full-information 3-equation
New Keynesian DSGE solved by `gensys`/`klein`.

# Keyword Arguments
- `omega::Real=1e-6`: marginal shadow cost of Shannon mutual information (per nat; `0.0` recovers FIRE).
- `beta::Real=0.99`: subjective discount factor.
- `alpha::Real=0.15`: Phillips curve output-gap slope.
- `sigma::Real=1.0`: inverse intertemporal elasticity of substitution.
- `phi_pi::Real=1.5`: Taylor rule inflation response.
- `phi_y::Real=0.125`: Taylor rule output gap response.
- `rho_r::Real=0.5`: Taylor rule interest-rate smoothing.
- `rho_m::Real=0.5`: monetary policy shock AR(1) persistence.
- `sigma_m::Real=0.01`: monetary policy shock innovation standard deviation.

# References
- Afrouzi, H., & Yang, C. (2021). Dynamic rational inattention and the Phillips
  curve. Working Paper.
"""
function afrouzi_yang_2021(;
    omega::Real=1e-6,
    beta::Real=0.99,
    alpha::Real=0.15,
    sigma::Real=1.0,
    phi_pi::Real=1.5,
    phi_y::Real=0.125,
    rho_r::Real=0.5,
    rho_m::Real=0.5,
    sigma_m::Real=0.01,
)
    params = Any[
        :omega   => Float64(omega),
        :beta    => Float64(beta),
        :alpha   => Float64(alpha),
        :sigma   => Float64(sigma),
        :phi_pi  => Float64(phi_pi),
        :phi_y   => Float64(phi_y),
        :rho_r   => Float64(rho_r),
        :rho_m   => Float64(rho_m),
        :sigma_m => Float64(sigma_m),
    ]
    vars = Symbol[:y, :pi, :p_star, :i_nom, :m_pol]
    shocks = Any[:eps_m => :sigma_m]
    info = InformationDecl[
        InformationDecl(
            :firms,
            :shannon,
            nothing,
            Pair{Symbol,SymExpr}[
                :cost => sym_ident(:omega),
                :__units => sym_const(0.0),
            ],
            :idiosyncratic,
            sym_ident(:beta),
            Pair{Symbol,SymExpr}[],
        ),
    ]
    eqs = Any[
        :is_curve => :(y[t] = y[t + 1] - (1.0 / sigma) * (i_nom[t] - pi[t + 1])),
        :p_target => :(p_star[t] = alpha * y[t] + beta * pi[t + 1]),
        :ri_nkpc  => :(pi[t] = 𝔼[p_star[t] | :firms]),
        :taylor   => :(i_nom[t] = rho_r * i_nom[t - 1] + (1.0 - rho_r) * (phi_pi * pi[t] + phi_y * y[t]) + m_pol[t]),
        :mp_proc  => :(m_pol[t] = rho_m * m_pol[t - 1] + eps_m[t]),
    ]
    ss_exprs = Pair{Symbol,Any}[
        :y      => :(0.0),
        :pi     => :(0.0),
        :p_star => :(0.0),
        :i_nom  => :(0.0),
        :m_pol  => :(0.0),
    ]
    blk = EquationBlock(
        :afrouzi_yang_2021;
        params=params, variables=vars, shocks=shocks, information=info,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:afrouzi_yang_2021, compile_now=true)
end

"""
    Presets.woodford_2003(; precision=1.0, r=0.85, rho=0.9, sigma=0.01) -> Economy

Woodford (2003) exogenous dispersed-information beauty-contest economy in which
firms observe private noisy signals ``s_{i,t} = x_t + v_{i,t}``
(``v_{i,t} \\sim \\mathcal{N}(0, 1/\\tau)`` via [`NoisyChannel`](@ref)) of
nominal aggregate demand ``x_t = \\rho x_{t-1} + \\varepsilon_t`` and set
aggregate prices via higher-order consensus expectations
``p_t = (1 - r)\\bar{\\mathbb{E}}_t[x_t] + r\\bar{\\mathbb{E}}_t[p_t]``,
yielding real output ``y_t = x_t - p_t``.

# Keyword Arguments
- `precision::Real=1.0`: private signal precision ``\\tau = 1/\\sigma_v^2 > 0``.
- `r::Real=0.85`: degree of strategic complementarity in ``[0, 1)``.
- `rho::Real=0.9`: AR(1) persistence of nominal demand `x`.
- `sigma::Real=0.01`: innovation standard deviation of `eps_x`.

# References
- Woodford, M. (2003). Imperfect common knowledge and the effects of monetary
  policy. In *Knowledge, Information, and Expectations in Modern Macroeconomics*,
  25–58.
"""
function woodford_2003(;
    precision::Real=1.0,
    r::Real=0.85,
    rho::Real=0.9,
    sigma::Real=0.01,
)
    params = Any[
        :tau   => Float64(precision),
        :r     => Float64(r),
        :rho   => Float64(rho),
        :sigma => Float64(sigma),
    ]
    vars = Symbol[:x, :p, :y]
    shocks = Any[:eps_x => :sigma]
    info = InformationDecl[
        InformationDecl(
            :firms,
            :noisy,
            nothing,
            Pair{Symbol,SymExpr}[
                :precision => sym_ident(:tau),
            ],
            :idiosyncratic,
            nothing,
            Pair{Symbol,SymExpr}[
                :__signal => SymExpr(:var, (:x, 0), SymExpr[]),
            ],
        ),
    ]
    eqs = Any[
        :demand  => :(x[t] = rho * x[t - 1] + eps_x[t]),
        :pricing => :(p[t] = (1.0 - r) * 𝔼[x[t] | :firms] + r * 𝔼[p[t] | :firms]),
        :output  => :(y[t] = x[t] - p[t]),
    ]
    ss_exprs = Pair{Symbol,Any}[
        :x => :(0.0),
        :p => :(0.0),
        :y => :(0.0),
    ]
    blk = EquationBlock(
        :woodford_2003;
        params=params, variables=vars, shocks=shocks, information=info,
        equations=eqs, steady_state=ss_exprs,
    )
    return Economy(blk; name=:woodford_2003, compile_now=true)
end

"""
    Presets.hank_ri(; capacity=0.5, cost=nothing, units=:bits,
                      alpha=0.36, beta=0.986, delta=0.025, sigma=1.0,
                      rho_e=0.966, sd_log_e=0.5, n_e=5, n_a=80,
                      a_min=-2.0, a_max=500.0, rho_z=0.95, sigma_z=0.007) -> Economy

Heterogeneous-agent economy with rationally inattentive households
(`:household` carrying [`Shannon`](@ref)), ready for endogenous-gain general-
equilibrium sequence-space solution via `solve(econ, SSJ(; endogenous_gain=true))`.

Deterministic steady state is strictly invariant to `capacity` / `cost` by
first-order certainty equivalence, while `capacity=Inf` (or `cost=0.0`) recovers
the exact full-information `SSJ` equilibrium.

# Keyword Arguments
- `capacity::Union{Nothing,Real}=0.5`: household Shannon information capacity (ignored if `cost !== nothing`).
- `cost::Union{Nothing,Real}=nothing`: optional marginal information cost (mutually exclusive with `capacity`).
- `units::Symbol=:bits`: information units (`:bits` or `:nats`).
- `alpha`, `beta`, `delta`, `sigma`, `rho_e`, `sd_log_e`, `n_e`, `n_a`, `a_min`, `a_max`, `rho_z`, `sigma_z`:
  standard one-asset heterogeneous-agent parameters forwarded to [`Presets.one_asset_hank`](@ref).

# References
- Auclert, A., Rognlie, M., & Straub, L. (2020). Micro jumps, macro humps:
  Monetary policy and business cycles in an estimated HANK model. NBER Working Paper 26647.
- Pfäuti, O. (2024). Inflation attention thresholds and expectations anchoring.
  Working Paper.
"""
function hank_ri(;
    capacity::Union{Nothing,Real}=0.5,
    cost::Union{Nothing,Real}=nothing,
    units::Symbol=:bits,
    alpha::Real=0.36,
    beta::Real=0.986,
    delta::Real=0.025,
    sigma::Real=1.0,
    rho_e::Real=0.966,
    sd_log_e::Real=0.5,
    n_e::Int=5,
    n_a::Int=80,
    a_min::Real=-2.0,
    a_max::Real=500.0,
    rho_z::Real=0.95,
    sigma_z::Real=0.007,
)
    sh = cost === nothing ?
        Shannon(; capacity=capacity, units=units) :
        Shannon(; cost=cost, units=units)
    base = one_asset_hank(;
        alpha=alpha, beta=beta, delta=delta, sigma=sigma,
        rho_e=rho_e, sd_log_e=sd_log_e, n_e=n_e, n_a=n_a,
        a_min=a_min, a_max=a_max, rho_z=rho_z, sigma_z=sigma_z,
        info=sh,
    )
    return Economy(base.blocks...; name=:hank_ri, metadata=copy(base.ir.metadata))
end
