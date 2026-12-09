# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Representative-agent DSGE and Rational Inattention presets
(`Presets.smets_wouters_2007`, `Presets.sims_2003`, `Presets.luo_2008`,
`Presets.mackowiak_wiederholt_2009`).
"""

"""
    Presets.smets_wouters_2007(; include_observables=true, kwargs...) -> Economy

Medium-scale New Keynesian DSGE model of Smets & Wouters (2007, *AER*) compiled
natively onto the v2.0 `EquationBlock` / `Economy` IR with `:=` derived
steady-state ratios and `@shocks` standard deviations (zero manual closures).

Set `include_observables=false` to build the pure 33-variable structural core
for use with a separate `@observe` `ObservationModel`.

# Keyword Arguments
- `include_observables::Bool=true`: append the seven Smets & Wouters (2007) measurement equations (`dy`, `dc`, `dinve`, `dw`, `pinfobs`, `robs`, `labobs`).
- `ctou::Real=0.025`, `clandaw::Real=1.5`, `cg::Real=0.18`, `curvp::Real=10.0`, `curvw::Real=10.0`: calibrated depreciation, steady-state wage markup, government spending share, and Kimball aggregator curvatures.
- `calfa::Real=0.19280045641815527`, `csigma::Real=1.3951928979514387`, `cfc::Real=1.6149795879763305`, `cgy::Real=0.5261212194708431`, `csadjcost::Real=5.488197009060616`, `chabb::Real=0.7124006351787524`, `csigl::Real=1.9198838416864004`, `czcap::Real=0.5472131292389921`: technology, preference, fixed-cost, habit, investment-adjustment, labor-supply, and capital-utilization parameters.
- `cprobw::Real=0.737541323772002`, `cprobp::Real=0.6562662602975502`, `cindw::Real=0.5919983094973862`, `cindp::Real=0.22835401911534914`: Calvo wage/price stickiness and indexation parameters.
- `crpi::Real=2.029467403441132`, `crr::Real=0.8153248720213849`, `cry::Real=0.08468690532858184`, `crdy::Real=0.22292570806394757`: monetary policy rule coefficients.
- `crhoa::Real=0.9587740953362461`, `crhob::Real=0.18243934512556007`, `crhog::Real=0.9761614150464989`, `crhoqs::Real=0.7095693238736019`, `crhoms::Real=0.1271314763130675`, `crhopinf::Real=0.9038073405580113`, `crhow::Real=0.9718537740244471`, `cmap::Real=0.7448718466831306`, `cmaw::Real=0.8881459266182488`: exogenous AR(1) and MA(1) shock persistence parameters.
- `constepinf::Real=0.8179822205381722`, `constebeta::Real=0.16065411471321542`, `constelab::Real=-0.10306516698580762`, `ctrend::Real=0.43202637481051603`: steady-state inflation, discount-rate, hours, and trend growth constants.
- `stderr_ea::Real=0.45178828166212176`, `stderr_eb::Real=0.24246070101377046`, `stderr_eg::Real=0.5200103192082884`, `stderr_eqs::Real=0.45010690608083065`, `stderr_em::Real=0.23983932548400175`, `stderr_epinf::Real=0.141123850778673`, `stderr_ew::Real=0.24439160123349973`: innovation standard deviations for the seven structural shocks.
"""
function smets_wouters_2007(;
    include_observables::Bool=true,
    ctou::Real=0.025, clandaw::Real=1.5, cg::Real=0.18,
    curvp::Real=10.0, curvw::Real=10.0,
    calfa::Real=0.19280045641815527, csigma::Real=1.3951928979514387,
    cfc::Real=1.6149795879763305, cgy::Real=0.5261212194708431,
    csadjcost::Real=5.488197009060616, chabb::Real=0.7124006351787524,
    cprobw::Real=0.737541323772002, csigl::Real=1.9198838416864004,
    cprobp::Real=0.6562662602975502, cindw::Real=0.5919983094973862,
    cindp::Real=0.22835401911534914, czcap::Real=0.5472131292389921,
    crpi::Real=2.029467403441132, crr::Real=0.8153248720213849,
    cry::Real=0.08468690532858184, crdy::Real=0.22292570806394757,
    crhoa::Real=0.9587740953362461, crhob::Real=0.18243934512556007,
    crhog::Real=0.9761614150464989, crhoqs::Real=0.7095693238736019,
    crhoms::Real=0.1271314763130675, crhopinf::Real=0.9038073405580113,
    crhow::Real=0.9718537740244471, cmap::Real=0.7448718466831306,
    cmaw::Real=0.8881459266182488, constepinf::Real=0.8179822205381722,
    constebeta::Real=0.16065411471321542, constelab::Real=-0.10306516698580762,
    ctrend::Real=0.43202637481051603,
    stderr_ea::Real=0.45178828166212176, stderr_eb::Real=0.24246070101377046,
    stderr_eg::Real=0.5200103192082884, stderr_eqs::Real=0.45010690608083065,
    stderr_em::Real=0.23983932548400175, stderr_epinf::Real=0.141123850778673,
    stderr_ew::Real=0.24439160123349973,
)
    params = Any[
        :ctou => Float64(ctou), :clandaw => Float64(clandaw), :cg => Float64(cg),
        :curvp => Float64(curvp), :curvw => Float64(curvw),
        :calfa => Float64(calfa), :csigma => Float64(csigma), :cfc => Float64(cfc),
        :cgy => Float64(cgy), :csadjcost => Float64(csadjcost), :chabb => Float64(chabb),
        :cprobw => Float64(cprobw), :csigl => Float64(csigl), :cprobp => Float64(cprobp),
        :cindw => Float64(cindw), :cindp => Float64(cindp), :czcap => Float64(czcap),
        :crpi => Float64(crpi), :crr => Float64(crr), :cry => Float64(cry), :crdy => Float64(crdy),
        :crhoa => Float64(crhoa), :crhob => Float64(crhob), :crhog => Float64(crhog),
        :crhoqs => Float64(crhoqs), :crhoms => Float64(crhoms),
        :crhopinf => Float64(crhopinf), :crhow => Float64(crhow),
        :cmap => Float64(cmap), :cmaw => Float64(cmaw),
        :constepinf => Float64(constepinf), :constebeta => Float64(constebeta),
        :constelab => Float64(constelab), :ctrend => Float64(ctrend),
        :stderr_ea => Float64(stderr_ea), :stderr_eb => Float64(stderr_eb),
        :stderr_eg => Float64(stderr_eg), :stderr_eqs => Float64(stderr_eqs),
        :stderr_em => Float64(stderr_em), :stderr_epinf => Float64(stderr_epinf),
        :stderr_ew => Float64(stderr_ew),
        # Derived steady-state ratios (:= DAG)
        :cpie     => :(1.0 + constepinf / 100.0),
        :cgamma   => :(1.0 + ctrend / 100.0),
        :cbeta    => :(1.0 / (1.0 + constebeta / 100.0)),
        :clandap  => :(cfc),
        :cbetabar => :(cbeta * cgamma^(-csigma)),
        :cr       => :(cpie / (cbeta * cgamma^(-csigma))),
        :crk      => :(cbeta^(-1.0) * cgamma^csigma - (1.0 - ctou)),
        :cw       => :((calfa^calfa * (1.0 - calfa)^(1.0 - calfa) / (clandap * crk^calfa))^(1.0 / (1.0 - calfa))),
        :cikbar   => :(1.0 - (1.0 - ctou) / cgamma),
        :cik      => :((1.0 - (1.0 - ctou) / cgamma) * cgamma),
        :clk      => :(((1.0 - calfa) / calfa) * (crk / cw)),
        :cky      => :(cfc * clk^(calfa - 1.0)),
        :ciy      => :(cik * cky),
        :ccy      => :(1.0 - cg - cik * cky),
        :crkky    => :(crk * cky),
        :cwhlc    => :((1.0 / clandaw) * (1.0 - calfa) / calfa * crk * cky / ccy),
        :conster  => :((cr - 1.0) * 100.0),
        :cbg      => :(cbetabar * cgamma),
        :hab      => :(chabb / cgamma),
    ]

    core_vars = Symbol[
        :ewma, :epinfma,
        :zcapf, :rkf, :kf, :pkf, :cf, :invef, :yf, :labf, :wf, :rrf,
        :mc, :zcap, :rk, :k, :pk, :c, :inve, :y, :lab, :pinf, :w, :r,
        :a, :b, :g, :qs, :ms, :spinf, :sw,
        :kpf, :kp,
    ]
    obs_vars = Symbol[:labobs, :robs, :pinfobs, :dy, :dc, :dinve, :dw]
    vars = include_observables ? vcat(obs_vars, core_vars) : core_vars

    shocks = Any[
        :ea => :stderr_ea, :eb => :stderr_eb, :eg => :stderr_eg,
        :eqs => :stderr_eqs, :em => :stderr_em,
        :epinf_sh => :stderr_epinf, :ew_sh => :stderr_ew,
    ]

    eqs = Any[
        :mc_flex    => :(a[t] = calfa * rkf[t] + (1.0 - calfa) * wf[t]),
        :zcap_flex  => :(zcapf[t] = (1.0 / (czcap / (1.0 - czcap))) * rkf[t]),
        :rk_flex    => :(rkf[t] = wf[t] + labf[t] - kf[t]),
        :k_flex     => :(kf[t] = kpf[t - 1] + zcapf[t]),
        :inv_flex   => :(invef[t] = (1.0 / (1.0 + cbg)) * invef[t - 1] + (cbg / (1.0 + cbg)) * invef[t + 1] + (1.0 / (cgamma^2 * csadjcost)) / (1.0 + cbg) * pkf[t] + qs[t]),
        :q_flex     => :(pkf[t] + rrf[t] = (1.0 / ((1.0 - hab) / (csigma * (1.0 + hab)))) * b[t] + (crk / (crk + 1.0 - ctou)) * rkf[t + 1] + ((1.0 - ctou) / (crk + 1.0 - ctou)) * pkf[t + 1]),
        :c_flex     => :(cf[t] = (hab / (1.0 + hab)) * cf[t - 1] + (1.0 / (1.0 + hab)) * cf[t + 1] + ((csigma - 1.0) * cwhlc / (csigma * (1.0 + hab))) * (labf[t] - labf[t + 1]) - ((1.0 - hab) / (csigma * (1.0 + hab))) * rrf[t] + b[t]),
        :res_flex   => :(yf[t] = ccy * cf[t] + ciy * invef[t] + g[t] + crkky * zcapf[t]),
        :prod_flex  => :(yf[t] = cfc * (calfa * kf[t] + (1.0 - calfa) * labf[t] + a[t])),
        :w_flex     => :(wf[t] = csigl * labf[t] + (1.0 / (1.0 - hab)) * cf[t] - (hab / (1.0 - hab)) * cf[t - 1]),
        :kp_flex    => :(kpf[t] = (1.0 - cikbar) * kpf[t - 1] + cikbar * invef[t] + cikbar * cgamma^2 * csadjcost * qs[t]),
        :mc_sticky  => :(mc[t] = calfa * rk[t] + (1.0 - calfa) * w[t] - a[t]),
        :zcap_st    => :(zcap[t] = (1.0 / (czcap / (1.0 - czcap))) * rk[t]),
        :rk_st      => :(rk[t] = w[t] + lab[t] - k[t]),
        :k_st       => :(k[t] = kp[t - 1] + zcap[t]),
        :inv_st     => :(inve[t] = (1.0 / (1.0 + cbg)) * inve[t - 1] + (cbg / (1.0 + cbg)) * inve[t + 1] + (1.0 / (cgamma^2 * csadjcost)) / (1.0 + cbg) * pk[t] + qs[t]),
        :q_st       => :(pk[t] + r[t] - pinf[t + 1] = (1.0 / ((1.0 - hab) / (csigma * (1.0 + hab)))) * b[t] + (crk / (crk + 1.0 - ctou)) * rk[t + 1] + ((1.0 - ctou) / (crk + 1.0 - ctou)) * pk[t + 1]),
        :c_st       => :(c[t] = (hab / (1.0 + hab)) * c[t - 1] + (1.0 / (1.0 + hab)) * c[t + 1] + ((csigma - 1.0) * cwhlc / (csigma * (1.0 + hab))) * (lab[t] - lab[t + 1]) - ((1.0 - hab) / (csigma * (1.0 + hab))) * (r[t] - pinf[t + 1]) + b[t]),
        :res_st     => :(y[t] = ccy * c[t] + ciy * inve[t] + g[t] + crkky * zcap[t]),
        :prod_st    => :(y[t] = cfc * (calfa * k[t] + (1.0 - calfa) * lab[t] + a[t])),
        :nkpc       => :(pinf[t] = (1.0 / (1.0 + cbg * cindp)) * (cbg * pinf[t + 1] + cindp * pinf[t - 1] + (((1.0 - cprobp) * (1.0 - cbg * cprobp) / cprobp) / ((cfc - 1.0) * curvp + 1.0)) * mc[t]) + spinf[t]),
        :wpc        => :(w[t] = (1.0 / (1.0 + cbg)) * w[t - 1] + (cbg / (1.0 + cbg)) * w[t + 1] + (cindw / (1.0 + cbg)) * pinf[t - 1] - ((1.0 + cbg * cindw) / (1.0 + cbg)) * pinf[t] + (cbg / (1.0 + cbg)) * pinf[t + 1] + ((1.0 - cprobw) * (1.0 - cbg * cprobw) / ((1.0 + cbg) * cprobw) * (1.0 / ((clandaw - 1.0) * curvw + 1.0))) * (csigl * lab[t] + (1.0 / (1.0 - hab)) * c[t] - (hab / (1.0 - hab)) * c[t - 1] - w[t]) + sw[t]),
        :taylor     => :(r[t] = crpi * (1.0 - crr) * pinf[t] + cry * (1.0 - crr) * (y[t] - yf[t]) + crdy * (y[t] - yf[t] - y[t - 1] + yf[t - 1]) + crr * r[t - 1] + ms[t]),
        :kp_st      => :(kp[t] = (1.0 - cikbar) * kp[t - 1] + cikbar * inve[t] + cikbar * cgamma^2 * csadjcost * qs[t]),
        :a_proc     => :(a[t] = crhoa * a[t - 1] + ea[t]),
        :b_proc     => :(b[t] = crhob * b[t - 1] + eb[t]),
        :g_proc     => :(g[t] = crhog * g[t - 1] + eg[t] + cgy * ea[t]),
        :qs_proc    => :(qs[t] = crhoqs * qs[t - 1] + eqs[t]),
        :ms_proc    => :(ms[t] = crhoms * ms[t - 1] + em[t]),
        :spinf_proc => :(spinf[t] = crhopinf * spinf[t - 1] + epinf_sh[t] - cmap * epinfma[t - 1]),
        :epinf_ma   => :(epinfma[t] = epinf_sh[t]),
        :sw_proc    => :(sw[t] = crhow * sw[t - 1] + ew_sh[t] - cmaw * ewma[t - 1]),
        :ew_ma      => :(ewma[t] = ew_sh[t]),
    ]

    ss_exprs = Pair{Symbol,Any}[v => :(0.0) for v in core_vars]
    if include_observables
        append!(eqs, Any[
            :dy_obs    => :(dy[t] = y[t] - y[t - 1] + ctrend),
            :dc_obs    => :(dc[t] = c[t] - c[t - 1] + ctrend),
            :dinve_obs => :(dinve[t] = inve[t] - inve[t - 1] + ctrend),
            :dw_obs    => :(dw[t] = w[t] - w[t - 1] + ctrend),
            :pinf_obs  => :(pinfobs[t] = pinf[t] + constepinf),
            :r_obs     => :(robs[t] = r[t] + conster),
            :lab_obs   => :(labobs[t] = lab[t] + constelab),
        ])
        append!(ss_exprs, Pair{Symbol,Any}[
            :dy => :(ctrend), :dc => :(ctrend), :dinve => :(ctrend), :dw => :(ctrend),
            :pinfobs => :(constepinf), :robs => :(conster), :labobs => :(constelab),
        ])
    end

    blk = EquationBlock(
        :smets_wouters_2007;
        params=params, variables=vars, shocks=shocks,
        equations=eqs, steady_state=ss_exprs)
    return Economy(blk; name=:smets_wouters_2007, compile_now=true)
end

"""
    Presets.sims_2003(; rho=0.9, sigma=1.0, beta=0.99, capacity=0.5,
                        cost=nothing, units=:bits, noise=:common) -> Economy

Sims (2003) linear-quadratic-Gaussian rational inattention tracking problem
built via `@optimize` + `@information Shannon(...)`.

# Keyword Arguments
- `rho::Real=0.9`: AR(1) persistence of the target state `x`.
- `sigma::Real=1.0`: innovation standard deviation of `x`.
- `beta::Real=0.99`: per-period discount factor.
- `capacity::Union{Nothing,Real}=0.5`: Shannon information capacity constraint (`nothing` switches to marginal cost `cost`).
- `cost::Union{Nothing,Real}=nothing`: marginal information cost used when `capacity === nothing` (defaults to `0.1`).
- `units::Symbol=:bits`: information units (`:bits` or `:nats`).
- `noise::Symbol=:common`: channel noise structure (`:common` or `:idiosyncratic`).
"""
function sims_2003(; rho::Real=0.9, sigma::Real=1.0, beta::Real=0.99,
                   capacity::Union{Nothing,Real}=0.5,
                   cost::Union{Nothing,Real}=nothing,
                   units::Symbol=:bits, noise::Symbol=:common)
    sh = capacity !== nothing ?
         Shannon(; capacity=Float64(capacity), units=units, noise=noise) :
         Shannon(; cost=Float64(cost === nothing ? 0.1 : cost), units=units, noise=noise)
    info_decl = capacity !== nothing ?
        InformationDecl(:ri, sh; param_bindings=Pair{Symbol,SymExpr}[:capacity => sym_ident(:kappa)]) :
        InformationDecl(:ri, sh; param_bindings=Pair{Symbol,SymExpr}[:cost => sym_ident(:omega)])
    p_list = Pair{Symbol,Any}[:rho => Float64(rho), :sigma => Float64(sigma), :beta => Float64(beta)]
    if capacity !== nothing
        push!(p_list, :kappa => Float64(capacity))
    else
        push!(p_list, :omega => Float64(cost === nothing ? 0.1 : cost))
    end
    opt = OptimizeIR(
        parse_symexpr(:beta),
        parse_symexpr(:(-0.5 * (u[t] - x[t])^2)),
        Symbol[:u],
        ConstraintIR[];
        info=:ri,
    )
    blk = EquationBlock(
        :sims_2003;
        params=p_list,
        variables=[:x, :u],
        shocks=[:eps => :sigma],
        information=[info_decl],
        equations=[:state => :(x[t] = rho * x[t - 1] + eps[t])],
        steady_state=[:x => :(0.0), :u => :(0.0)],
        optimize=opt,
    )
    return Economy(blk; name=:sims_2003, compile_now=true)
end

"""
    Presets.luo_2008(; rho=0.9, sigma=1.0, beta=0.99, capacity=0.5,
                       cost=nothing, units=:bits) -> Economy

Luo (2008) rational-inattention permanent-income tracking economy reproducing
the exact closed-form Kalman gain ``G = 1 - 2^{-2\\kappa}`` under `solve`.

# Keyword Arguments
- `rho::Real=0.9`: AR(1) persistence of permanent income `y`.
- `sigma::Real=1.0`: innovation standard deviation of `y`.
- `beta::Real=0.99`: per-period discount factor.
- `capacity::Union{Nothing,Real}=0.5`: Shannon information capacity constraint (`nothing` switches to marginal cost `cost`).
- `cost::Union{Nothing,Real}=nothing`: marginal information cost used when `capacity === nothing` (defaults to `0.1`).
- `units::Symbol=:bits`: information units (`:bits` or `:nats`).
"""
function luo_2008(; rho::Real=0.9, sigma::Real=1.0, beta::Real=0.99,
                  capacity::Union{Nothing,Real}=0.5,
                  cost::Union{Nothing,Real}=nothing,
                  units::Symbol=:bits)
    sh = capacity !== nothing ?
         Shannon(; capacity=Float64(capacity), units=units, noise=:common) :
         Shannon(; cost=Float64(cost === nothing ? 0.1 : cost), units=units, noise=:common)
    opt = OptimizeIR(
        parse_symexpr(:beta),
        parse_symexpr(:(-0.5 * (c[t] - y[t])^2)),
        Symbol[:c],
        ConstraintIR[];
        info=:pih,
    )
    blk = EquationBlock(
        :luo_2008;
        params=[:rho => Float64(rho), :sigma => Float64(sigma), :beta => Float64(beta)],
        variables=[:y, :c],
        shocks=[:eps_y => :sigma],
        information=[InformationDecl(:pih, sh)],
        equations=[:income => :(y[t] = rho * y[t - 1] + eps_y[t])],
        steady_state=[:y => :(0.0), :c => :(0.0)],
        optimize=opt,
    )
    return Economy(blk; name=:luo_2008, compile_now=true)
end

"""
    Presets.mackowiak_wiederholt_2009(; rho_agg=0.9, sigma_agg=0.01,
                                        rho_idio=0.5, sigma_idio=0.05,
                                        beta=0.99, capacity=1.0,
                                        cost=nothing, units=:bits) -> Economy

Maćkowiak & Wiederholt (2009, *AER*) multi-block rational-inattention price-setting
economy with shared Shannon capacity allocated across aggregate (`:agg`) and
idiosyncratic (`:idio`) shocks.

# Keyword Arguments
- `rho_agg::Real=0.9`: AR(1) persistence of the aggregate shock process `q`.
- `sigma_agg::Real=0.01`: innovation standard deviation of the aggregate process `q`.
- `rho_idio::Real=0.5`: AR(1) persistence of the idiosyncratic shock process `z`.
- `sigma_idio::Real=0.05`: innovation standard deviation of the idiosyncratic process `z`.
- `beta::Real=0.99`: per-period discount factor.
- `capacity::Union{Nothing,Real}=1.0`: total shared Shannon capacity across blocks (`nothing` switches to marginal cost `cost`).
- `cost::Union{Nothing,Real}=nothing`: marginal information cost used when `capacity === nothing` (defaults to `0.05`).
- `units::Symbol=:bits`: information units (`:bits` or `:nats`).
"""
function mackowiak_wiederholt_2009(; rho_agg::Real=0.9, sigma_agg::Real=0.01,
                                   rho_idio::Real=0.5, sigma_idio::Real=0.05,
                                   beta::Real=0.99,
                                   capacity::Union{Nothing,Real}=1.0,
                                   cost::Union{Nothing,Real}=nothing,
                                   units::Symbol=:bits)
    sh = capacity !== nothing ?
         Shannon(; capacity=Float64(capacity), units=units, noise=:idiosyncratic) :
         Shannon(; cost=Float64(cost === nothing ? 0.05 : cost), units=units, noise=:idiosyncratic)
    info_decl = InformationDecl(
        :firms,
        :shannon,
        sh,
        Pair{Symbol,SymExpr}[
            :__weight_agg => sym_const(1.0),
            :__weight_idio => sym_const(1.0),
        ],
        :idiosyncratic,
        parse_symexpr(:beta),
        Pair{Symbol,SymExpr}[
            :agg => parse_symexpr(:(q[t])),
            :idio => parse_symexpr(:(z[t])),
        ],
    )
    blk = EquationBlock(
        :mackowiak_wiederholt_2009;
        params=[
            :rho_agg => Float64(rho_agg), :sigma_agg => Float64(sigma_agg),
            :rho_idio => Float64(rho_idio), :sigma_idio => Float64(sigma_idio),
            :beta => Float64(beta),
        ],
        variables=[:q, :z],
        shocks=[:eps_q => :sigma_agg, :eps_z => :sigma_idio],
        information=[info_decl],
        equations=[
            :agg_proc  => :(q[t] = rho_agg * q[t - 1] + eps_q[t]),
            :idio_proc => :(z[t] = rho_idio * z[t - 1] + eps_z[t]),
        ],
        steady_state=[:q => :(0.0), :z => :(0.0)],
    )
    return Economy(blk; name=:mackowiak_wiederholt_2009, compile_now=true)
end
