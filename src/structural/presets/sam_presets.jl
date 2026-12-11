# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Search-and-Matching (DMP, NK-SAM) and Heterogeneous-Agent Search & Matching
# (HANK-SAM) presets:
# - Presets.dmp_shimer_2005: Shimer (2005) baseline DMP calibration.
# - Presets.dmp_hagedorn_manovskii_2008: Hagedorn & Manovskii (2008) small-surplus DMP.
# - Presets.cet_2016_sam: Christiano, Eichenbaum & Trabandt (2016) alternating-offer NK-SAM.
# - Presets.hank_sam_gkn: Gornemann, Kuester & Nakajima (2021) / Ravn & Sterk (2017) HANK-SAM.

# Internal helper: exact 1D bisection solver for positive steady-state tightness theta > 0
function _solve_dmp_theta_ss(f_res::Function; lo::Float64=1e-6, hi::Float64=1.0)
    flo = f_res(lo)
    fhi = f_res(hi)
    for _ in 1:40
        fhi > 0.0 && break
        hi *= 2.0
        fhi = f_res(hi)
    end
    for _ in 1:40
        flo < 0.0 && break
        lo *= 0.5
        flo = f_res(lo)
    end
    (flo <= 0.0 && fhi >= 0.0) || throw(ArgumentError(
        "DMP steady-state tightness bracket failed (f($lo)=$flo, f($hi)=$fhi); check kappa_v, b_ui, eta."))
    a, b = lo, hi
    for _ in 1:100
        mid = 0.5 * (a + b)
        fm = f_res(mid)
        if abs(fm) < 1e-14 || (b - a) < 1e-14 * max(1.0, mid)
            return mid
        end
        if fm <= 0.0
            a = mid
        else
            b = mid
        end
    end
    return 0.5 * (a + b)
end

function _build_dmp_economy(;
    name::Symbol,
    eta::Real,
    b_ui::Real,
    s_bar::Real,
    alpha_m::Real,
    mu::Real,
    nu::Real,
    beta::Real,
    kappa_v::Real,
    rho_z::Real,
    sigma_z::Real,
    matching::Symbol,
    vacancy_zlb::Bool,
)
    matching in (:cobb_douglas, :drw) || throw(ArgumentError(
        "$name: matching must be :cobb_douglas or :drw, got :$matching."))
    η = Float64(eta)
    b = Float64(b_ui)
    s = Float64(s_bar)
    α = Float64(alpha_m)
    μ = Float64(mu)
    ν = Float64(nu)
    β = Float64(beta)
    κ = Float64(kappa_v)

    q_fn = matching === :drw ?
        (th -> (1.0 + th^ν)^(-1.0 / ν)) :
        (th -> μ * th^(-α))
    f_fn = matching === :drw ?
        (th -> (1.0 + th^(-ν))^(-1.0 / ν)) :
        (th -> μ * th^(1.0 - α))

    # Exact steady-state tightness solving free entry + job value + Nash wage:
    # (1 - beta*(1 - s)) * kappa_v / q(theta) + eta * kappa_v * theta = (1 - eta)*(1 - b)
    θ_ss = _solve_dmp_theta_ss() do th
        (1.0 - β * (1.0 - s)) * κ / q_fn(th) + η * κ * th - (1.0 - η) * (1.0 - b)
    end
    q_ss = q_fn(θ_ss)
    f_ss = f_fn(θ_ss)
    u_ss = s / (s + (1.0 - s) * f_ss)
    n_ss = f_ss / (s + (1.0 - s) * f_ss)
    v_ss = θ_ss * u_ss
    m_ss = f_ss * u_ss
    J_ss = κ / q_ss
    w_ss = η * (1.0 + κ * θ_ss) + (1.0 - η) * b

    match_blk = matching === :drw ?
        drw_matching_block(; nu=ν, dag_ports=false) :
        cobb_douglas_matching_block(; mu=μ, alpha_m=α, dag_ports=false)
    flow_blk = dmp_labor_flow_block(; s_bar=s, dag_ports=false)
    jc_blk = dmp_job_creation_block(; kappa_v=κ, beta=β, vacancy_zlb=vacancy_zlb, dag_ports=false)
    wage_blk = nash_wage_block(; eta=η, b_ui=b, kappa_v=κ, dag_ports=false)
    prod_blk = EquationBlock(
        :production;
        params=Any[:rho_z => Float64(rho_z), :sigma_z => Float64(sigma_z)],
        variables=Symbol[:z, :mpl, :y, :n],
        shocks=Any[:eps_z => :sigma_z],
        equations=Any[
            :tfp     => :(z[t] = (1.0 - rho_z) + rho_z * z[t - 1] + eps_z[t]),
            :mpl_def => :(mpl[t] = z[t]),
            :output  => :(y[t] = z[t] * n[t]),
        ],
    )
    ss_exprs = Pair{Symbol,Any}[
        :z     => 1.0,
        :mpl   => 1.0,
        :s     => s,
        :theta => θ_ss,
        :q     => q_ss,
        :f     => f_ss,
        :u     => u_ss,
        :n     => n_ss,
        :v     => v_ss,
        :m     => m_ss,
        :J     => J_ss,
        :w     => w_ss,
        :y     => n_ss,
    ]
    return Economy(
        match_blk, flow_blk, jc_blk, wage_blk, prod_blk;
        name=name, steady_state=ss_exprs, compile_now=true,
    )
end

"""
    Presets.dmp_shimer_2005(; eta=0.72, b_ui=0.40, s_bar=0.034, alpha_m=0.72,
                              mu=0.45, nu=1.27, beta=0.99, kappa_v=0.213,
                              rho_z=0.95, sigma_z=0.007,
                              matching=:cobb_douglas, vacancy_zlb=false) -> Economy

Shimer (2005) baseline Diamond–Mortensen–Pissarides (DMP) search-and-matching
economy composed from modular matching, labor-flow, job-creation, and Nash
wage-bargaining blocks. With a large fundamental surplus (`1 - b_ui = 0.60`)
and Hosios bargaining share `eta = alpha_m = 0.72`, aggregate productivity
shocks generate low labor-market tightness amplification.

# Keyword Arguments
- `eta::Real=0.72`: worker Nash bargaining power in `(0, 1)`.
- `b_ui::Real=0.40`: flow unemployment / outside-option payoff.
- `s_bar::Real=0.034`: monthly separation probability in `(0, 1)`.
- `alpha_m::Real=0.72`: Cobb–Douglas unemployment matching elasticity.
- `mu::Real=0.45`: Cobb–Douglas matching efficiency parameter.
- `nu::Real=1.27`: Den Haan–Ramey–Watson curvature parameter (used when `matching=:drw`).
- `beta::Real=0.99`: firm subjective discount factor.
- `kappa_v::Real=0.213`: per-period vacancy posting cost.
- `rho_z::Real=0.95`: AR(1) persistence of aggregate labor productivity.
- `sigma_z::Real=0.007`: standard deviation of aggregate productivity innovations.
- `matching::Symbol=:cobb_douglas`: matching block family (`:cobb_douglas` or `:drw`).
- `vacancy_zlb::Bool=false`: attach the non-negativity complementarity `(v[t] >= 0) ⟂ :free_entry`.

# Returns
- [`Economy`](@ref): compiled representative-agent DMP economy.

# References
- Shimer, Robert. 2005. "The Cyclical Behavior of Equilibrium Unemployment and
  Vacancies." *American Economic Review* 95 (1): 25–49.

# See Also
[`Presets.dmp_hagedorn_manovskii_2008`](@ref), [`Presets.cet_2016_sam`](@ref),
[`Presets.hank_sam_gkn`](@ref)
"""
function dmp_shimer_2005(;
    eta::Real=0.72,
    b_ui::Real=0.40,
    s_bar::Real=0.034,
    alpha_m::Real=0.72,
    mu::Real=0.45,
    nu::Real=1.27,
    beta::Real=0.99,
    kappa_v::Real=0.213,
    rho_z::Real=0.95,
    sigma_z::Real=0.007,
    matching::Symbol=:cobb_douglas,
    vacancy_zlb::Bool=false,
)
    return _build_dmp_economy(;
        name=:dmp_shimer_2005, eta=eta, b_ui=b_ui, s_bar=s_bar, alpha_m=alpha_m,
        mu=mu, nu=nu, beta=beta, kappa_v=kappa_v, rho_z=rho_z, sigma_z=sigma_z,
        matching=matching, vacancy_zlb=vacancy_zlb,
    )
end

"""
    Presets.dmp_hagedorn_manovskii_2008(; eta=0.052, b_ui=0.955, s_bar=0.034,
                                          nu=1.27, alpha_m=0.72, mu=0.45,
                                          beta=0.99, kappa_v=0.42, rho_z=0.95,
                                          sigma_z=0.007, matching=:drw,
                                          vacancy_zlb=false) -> Economy

Hagedorn & Manovskii (2008) small-surplus DMP search-and-matching economy with
high unemployment value `b_ui = 0.955`, low worker bargaining share `eta = 0.052`,
and Den Haan–Ramey–Watson (2000) probability-bounded matching. The small
fundamental match surplus amplifies productivity shocks into large vacancy and
tightness fluctuations relative to [`Presets.dmp_shimer_2005`](@ref).

# Keyword Arguments
- `eta::Real=0.052`: worker Nash bargaining share in `(0, 1)`.
- `b_ui::Real=0.955`: flow value of non-market activity (`b_ui < 1`).
- `s_bar::Real=0.034`: separation probability in `(0, 1)`.
- `nu::Real=1.27`: Den Haan–Ramey–Watson matching curvature parameter.
- `alpha_m::Real=0.72`: Cobb–Douglas matching elasticity (used when `matching=:cobb_douglas`).
- `mu::Real=0.45`: Cobb–Douglas matching efficiency (used when `matching=:cobb_douglas`).
- `beta::Real=0.99`: firm discount factor.
- `kappa_v::Real=0.42`: vacancy posting cost calibrated to interior steady-state tightness.
- `rho_z::Real=0.95`: AR(1) persistence of aggregate labor productivity.
- `sigma_z::Real=0.007`: standard deviation of aggregate productivity innovations.
- `matching::Symbol=:drw`: matching block family (`:drw` default or `:cobb_douglas`).
- `vacancy_zlb::Bool=false`: attach the non-negativity complementarity `(v[t] >= 0) ⟂ :free_entry`.

# Returns
- [`Economy`](@ref): compiled representative-agent DMP economy.

# References
- Hagedorn, Marcus, and Iourii Manovskii. 2008. "The Cyclical Behavior of
  Equilibrium Unemployment and Vacancies Revisited." *American Economic Review*
  98 (4): 1692–1706.
- Den Haan, Wouter J., Garey Ramey, and Joel Watson. 2000. "Job Destruction and
  Propagation of Shocks." *American Economic Review* 90 (3): 482–498.

# See Also
[`Presets.dmp_shimer_2005`](@ref), [`Presets.cet_2016_sam`](@ref),
[`Presets.hank_sam_gkn`](@ref)
"""
function dmp_hagedorn_manovskii_2008(;
    eta::Real=0.052,
    b_ui::Real=0.955,
    s_bar::Real=0.034,
    nu::Real=1.27,
    alpha_m::Real=0.72,
    mu::Real=0.45,
    beta::Real=0.99,
    kappa_v::Real=0.42,
    rho_z::Real=0.95,
    sigma_z::Real=0.007,
    matching::Symbol=:drw,
    vacancy_zlb::Bool=false,
)
    return _build_dmp_economy(;
        name=:dmp_hagedorn_manovskii_2008, eta=eta, b_ui=b_ui, s_bar=s_bar, alpha_m=alpha_m,
        mu=mu, nu=nu, beta=beta, kappa_v=kappa_v, rho_z=rho_z, sigma_z=sigma_z,
        matching=matching, vacancy_zlb=vacancy_zlb,
    )
end

"""
    Presets.cet_2016_sam(; beta=0.99, sigma_c=1.0, habit=0.0, nu=1.27,
                           s_bar=0.034, kappa_v=0.55, gamma_ao=0.04,
                           delta_ao=0.05, b_ui=0.88, kappa_p=0.08,
                           rho_i=0.80, phi_pi=1.50, phi_y=0.15,
                           rho_z=0.95, sigma_z=0.007, sigma_m=0.0025) -> Economy

Christiano, Eichenbaum & Trabandt (2016) New Keynesian search-and-matching
(NK-SAM) DSGE economy combining Den Haan–Ramey–Watson matching, alternating-offer
wage bargaining ([`cet_alternating_offer_wage_block`](@ref)), optional
consumption habit formation, wholesale marginal-cost New Keynesian Phillips
curve, and an inertial Taylor rule driven by productivity (`eps_z`) and monetary
policy (`eps_m`) shocks.

# Keyword Arguments
- `beta::Real=0.99`: subjective discount factor in `(0, 1)`.
- `sigma_c::Real=1.0`: relative risk aversion parameter (`> 0`).
- `habit::Real=0.0`: consumption habit formation parameter in `[0, 1)`.
- `nu::Real=1.27`: Den Haan–Ramey–Watson matching curvature parameter.
- `s_bar::Real=0.034`: job separation probability in `(0, 1)`.
- `kappa_v::Real=0.55`: per-period vacancy posting cost.
- `gamma_ao::Real=0.04`: firm per-round alternating-offer counteroffer delay cost.
- `delta_ao::Real=0.05`: per-round exogenous bargaining breakdown probability.
- `b_ui::Real=0.88`: flow worker unemployment / outside-option payoff.
- `kappa_p::Real=0.08`: slope of the New Keynesian Phillips curve in real marginal cost.
- `rho_i::Real=0.80`: interest-rate smoothing coefficient in the Taylor rule.
- `phi_pi::Real=1.50`: Taylor-rule inflation response coefficient (`> 1`).
- `phi_y::Real=0.15`: Taylor-rule output-gap response coefficient.
- `rho_z::Real=0.95`: AR(1) persistence of aggregate TFP.
- `sigma_z::Real=0.007`: standard deviation of aggregate TFP shocks.
- `sigma_m::Real=0.0025`: standard deviation of monetary policy shocks.

# Returns
- [`Economy`](@ref): compiled 19-equation NK-SAM DSGE economy.

# References
- Christiano, Lawrence J., Martin S. Eichenbaum, and Mathias Trabandt. 2016.
  "Unemployment and Business Cycles." *Econometrica* 84 (4): 1523–1569.

# See Also
[`cet_alternating_offer_wage_block`](@ref), [`drw_matching_block`](@ref),
[`Presets.hank_sam_gkn`](@ref)
"""
function cet_2016_sam(;
    beta::Real=0.99,
    sigma_c::Real=1.0,
    habit::Real=0.0,
    nu::Real=1.27,
    s_bar::Real=0.034,
    kappa_v::Real=0.55,
    gamma_ao::Real=0.04,
    delta_ao::Real=0.05,
    b_ui::Real=0.88,
    kappa_p::Real=0.08,
    rho_i::Real=0.80,
    phi_pi::Real=1.50,
    phi_y::Real=0.15,
    rho_z::Real=0.95,
    sigma_z::Real=0.007,
    sigma_m::Real=0.0025,
)
    β = Float64(beta)
    σc = Float64(sigma_c)
    h = Float64(habit)
    ν = Float64(nu)
    s = Float64(s_bar)
    κ = Float64(kappa_v)
    γ_ao = Float64(gamma_ao)
    δ_ao = Float64(delta_ao)
    b = Float64(b_ui)

    q_fn(th) = (1.0 + th^ν)^(-1.0 / ν)
    f_fn(th) = (1.0 + th^(-ν))^(-1.0 / ν)

    # Exact steady state with mc_ss = 1.0 => mpl_ss = 1.0:
    # (1 - beta*(1 - s)) * J + (1 - beta*(1 - s - delta_ao*f)) * S_w = 1 - b
    θ_ss = _solve_dmp_theta_ss() do th
        J_th = κ / q_fn(th)
        Sw_th = (1.0 - δ_ao) * J_th + (2.0 - δ_ao) * γ_ao
        (1.0 - β * (1.0 - s)) * J_th + (1.0 - β * (1.0 - s - δ_ao * f_fn(th))) * Sw_th - (1.0 - b)
    end
    q_ss = q_fn(θ_ss)
    f_ss = f_fn(θ_ss)
    u_ss = s / (s + (1.0 - s) * f_ss)
    n_ss = f_ss / (s + (1.0 - s) * f_ss)
    v_ss = θ_ss * u_ss
    m_ss = f_ss * u_ss
    J_ss = κ / q_ss
    Sw_ss = (1.0 - δ_ao) * J_ss + (2.0 - δ_ao) * γ_ao
    w_ss = b + (1.0 - β * (1.0 - s - δ_ao * f_ss)) * Sw_ss
    y_ss = n_ss
    c_ss = y_ss - κ * v_ss
    c_ss > 0.0 || throw(ArgumentError("cet_2016_sam: steady-state consumption c_ss = $c_ss <= 0; reduce kappa_v."))
    lam_ss = (c_ss * (1.0 - h))^(-σc)
    i_ss = 1.0 / β - 1.0

    match_blk = drw_matching_block(; nu=ν, dag_ports=false)
    flow_blk = dmp_labor_flow_block(; s_bar=s, dag_ports=false)
    jc_blk = dmp_job_creation_block(; kappa_v=κ, beta=β, dag_ports=false)
    wage_blk = cet_alternating_offer_wage_block(; gamma_ao=γ_ao, delta_ao=δ_ao, b_ui=b, beta=β, dag_ports=false)
    nk_blk = EquationBlock(
        :nk_macro;
        params=Any[
            :beta    => β,
            :sigma_c => σc,
            :habit   => h,
            :kappa_v => κ,
            :kappa_p => Float64(kappa_p),
            :rho_i   => Float64(rho_i),
            :phi_pi  => Float64(phi_pi),
            :phi_y   => Float64(phi_y),
            :rho_z   => Float64(rho_z),
            :sigma_z => Float64(sigma_z),
            :sigma_m => Float64(sigma_m),
            :y_ss_p  => y_ss,
        ],
        variables=Symbol[:z, :y, :c, :lam, :mpl, :mc, :pi, :i_rate, :n, :v],
        shocks=Any[:eps_z => :sigma_z, :eps_m => :sigma_m],
        equations=Any[
            :tfp           => :(z[t] = (1.0 - rho_z) + rho_z * z[t - 1] + eps_z[t]),
            :output        => :(y[t] = z[t] * n[t]),
            :resource      => :(c[t] = y[t] - kappa_v * v[t]),
            :marginal_util => :(lam[t] = (c[t] - habit * c[t - 1])^(-sigma_c)),
            :euler         => :(lam[t] = beta * ((1.0 + i_rate[t]) / (1.0 + pi[t + 1])) * lam[t + 1]),
            :wholesale_mpl => :(mpl[t] = mc[t] * z[t]),
            :nkpc          => :(pi[t] = beta * pi[t + 1] + kappa_p * log(mc[t])),
            :taylor        => :(i_rate[t] = (1.0 - rho_i) * (1.0 / beta - 1.0 + phi_pi * pi[t] + phi_y * log(y[t] / (z[t] * y_ss_p))) + rho_i * i_rate[t - 1] + eps_m[t]),
        ],
    )
    ss_exprs = Pair{Symbol,Any}[
        :z      => 1.0,
        :mc     => 1.0,
        :mpl    => 1.0,
        :s      => s,
        :theta  => θ_ss,
        :q      => q_ss,
        :f      => f_ss,
        :u      => u_ss,
        :n      => n_ss,
        :v      => v_ss,
        :m      => m_ss,
        :J      => J_ss,
        :S_w    => Sw_ss,
        :w      => w_ss,
        :y      => y_ss,
        :c      => c_ss,
        :lam    => lam_ss,
        :pi     => 0.0,
        :i_rate => i_ss,
    ]
    return Economy(
        match_blk, flow_blk, jc_blk, wage_blk, nk_blk;
        name=:cet_2016_sam, steady_state=ss_exprs, compile_now=true,
    )
end

# Internal helper: bracket and bisect steady-state interest rate clearing A(r) = b_supply
function _solve_hank_sam_r_ss(hh_blk::EndogenousMarkovHAAgentBlock{Float64},
                              b_supply::Float64, beta::Float64)
    r_hi = 1.0 / beta - 1.0 - 2e-4
    r_lo = -0.025
    eval_ed(r) = block_steady_state(
        hh_blk,
        Dict{Symbol,Float64}(:r => r, :w => 1.0, :tau => r * b_supply,
                             :f => hh_blk.process.f_ss, :s => hh_blk.process.s_ss),
        hh_blk.params,
    )[:A] - b_supply

    ed_lo = eval_ed(r_lo)
    ed_hi = eval_ed(r_hi)
    for _ in 1:6
        ed_lo <= 0.0 && break
        r_lo -= 0.015
        ed_lo = eval_ed(r_lo)
    end
    for _ in 1:6
        ed_hi >= 0.0 && break
        r_hi = 0.5 * (r_hi + (1.0 / beta - 1.0 - 1e-5))
        ed_hi = eval_ed(r_hi)
    end
    (ed_lo <= 0.0 && ed_hi >= 0.0) || throw(ArgumentError(
        "hank_sam_gkn: failed to bracket asset-market clearing r_ss (ed($r_lo)=$ed_lo, ed($r_hi)=$ed_hi)."))
    a, b = r_lo, r_hi
    r_mid = 0.5 * (a + b)
    for _ in 1:60
        r_mid = 0.5 * (a + b)
        ed = eval_ed(r_mid)
        if abs(ed) < 1e-10 || (b - a) < 1e-12
            break
        end
        if ed < 0.0
            a = r_mid
        else
            b = r_mid
        end
    end
    aggs = block_steady_state(
        hh_blk,
        Dict{Symbol,Float64}(:r => r_mid, :w => 1.0, :tau => r_mid * b_supply,
                             :f => hh_blk.process.f_ss, :s => hh_blk.process.s_ss),
        hh_blk.params,
    )
    return r_mid, aggs[:C], aggs[:A]
end

"""
    Presets.hank_sam_gkn(; endogenous_risk=true, beta=0.985, sigma=2.0,
                           n_a=50, a_min=0.0, a_max=80.0, f_ss=0.45,
                           s_bar=0.034, u_income=0.40, e_income=1.0,
                           b_supply=1.5, chi_f=2.0, gamma_w=0.25,
                           phi_y=0.15, rho_m=0.75, sigma_m=0.0025,
                           block_only=false) -> Economy

Gornemann, Kuester & Nakajima (2021) / Ravn & Sterk (2017) Heterogeneous-Agent
New Keynesian Search-and-Matching (`HANK-SAM`) economy built on an acyclic
sequence-space DAG with an [`EndogenousMarkovHAAgentBlock`](@ref) household
facing [`TwoStateEmployment`](@ref) unemployment risk.

When `endogenous_risk=true` (default), a contractionary monetary policy shock
(`m_shock > 0`) lowers aggregate demand `Y_t` and job-finding probability `f_t`,
inducing wealth-poor households to build buffer-stock savings and amplifying the
aggregate consumption downturn relative to the fixed-risk benchmark
(`endogenous_risk=false`), which shares the exact same deterministic steady state.

# Keyword Arguments
- `endogenous_risk::Bool=true`: allow household job-finding probability `f_t` to respond endogenously to aggregate demand (`false` fixes the Markov transition at `(f_ss, s_bar)` for controlled amplification comparisons).
- `beta::Real=0.985`: household subjective discount factor in `(0, 1)`.
- `sigma::Real=2.0`: household CRRA risk aversion (`> 0`).
- `n_a::Int=50`: number of asset grid points (`>= 10`).
- `a_min::Real=0.0`: household borrowing constraint.
- `a_max::Real=80.0`: upper bound of the asset grid.
- `f_ss::Real=0.45`: steady-state job-finding probability in `(0, 1)`.
- `s_bar::Real=0.034`: steady-state job-separation probability in `(0, 1)`.
- `u_income::Real=0.40`: unemployment benefit / home-production income in state 1.
- `e_income::Real=1.0`: employed labor endowment in state 2.
- `b_supply::Real=1.5`: steady-state real public liquid-bond supply.
- `chi_f::Real=2.0`: logistic sensitivity of job-finding probability `f_t` to aggregate demand `Y_t - Y_ss`.
- `gamma_w::Real=0.25`: real-wage elasticity with respect to aggregate demand.
- `phi_y::Real=0.15`: Taylor-rule real-rate response to aggregate output deviations.
- `rho_m::Real=0.75`: AR(1) persistence of monetary policy shocks `m_shock`.
- `sigma_m::Real=0.0025`: standard deviation of monetary policy shock innovations.
- `block_only::Bool=false`: return only the household agent block instead of the composed [`Economy`](@ref).

# Returns
- [`Economy`](@ref) (or [`EndogenousMarkovHAAgentBlock`](@ref) / [`DiscreteHAAgentBlock`](@ref) when `block_only=true`).

# References
- Gornemann, Nils, Keith Kuester, and Makoto Nakajima. 2021. "Doves for the
  Rich, Hawks for the Poor? Distributional Consequences of Systematic Monetary
  Policy." Working Paper.
- Ravn, Morten O., and Vincent Sterk. 2017. "Job Uncertainty and Deep
  Recessions." *Journal of Monetary Economics* 90: 125–141.

# See Also
[`EndogenousMarkovHAAgentBlock`](@ref), [`TwoStateEmployment`](@ref),
[`MacroEconometricModels.SSJ`](@ref), [`Presets.cet_2016_sam`](@ref)
"""
function hank_sam_gkn(;
    endogenous_risk::Bool=true,
    beta::Real=0.985,
    sigma::Real=2.0,
    n_a::Int=50,
    a_min::Real=0.0,
    a_max::Real=80.0,
    f_ss::Real=0.45,
    s_bar::Real=0.034,
    u_income::Real=0.40,
    e_income::Real=1.0,
    b_supply::Real=1.5,
    chi_f::Real=2.0,
    gamma_w::Real=0.25,
    phi_y::Real=0.15,
    rho_m::Real=0.75,
    sigma_m::Real=0.0025,
    block_only::Bool=false,
)
    β = Float64(beta)
    σ = Float64(sigma)
    bsup = Float64(b_supply)
    fss = Float64(f_ss)
    sbar = Float64(s_bar)
    u, up, upi = _crra_utility(σ)
    proc = TwoStateEmployment(; find=:f, sep=:s, f_ss=fss, s_ss=sbar,
                              u_income=Float64(u_income), e_income=Float64(e_income))
    grid = HAGrid(; assets=(Float64(a_min), Float64(a_max), n_a), income_states=2,
                    grid_type=:geometric)
    ip = IndividualProblem{Float64}(u, up, upi, β, _sam_hh_budget,
                                    [Float64(a_min)], nothing, 1)
    base_params = Dict{Symbol,Float64}(
        :beta => β, :sigma => σ, :b_supply => bsup,
        :f_ss => fss, :s_bar => sbar, :r_ss => 0.005, :w_ss => 1.0,
        :rho_m => Float64(rho_m), :sigma_m => Float64(sigma_m),
    )
    endo_hh = EndogenousMarkovHAAgentBlock(
        :household, Symbol[:r, :w, :tau, :f, :s], Symbol[:A, :C],
        ip, grid, proc, base_params, FullInformation(), 1e-4,
    )
    r_ss, C_ss, _ = _solve_hank_sam_r_ss(endo_hh, bsup, β)
    Y_ss = C_ss
    logit_f = log(fss / (1.0 - fss))

    hh_params = copy(base_params)
    hh_params[:r_ss] = r_ss
    hh_params[:Y_ss] = Y_ss

    hh_blk = if endogenous_risk
        EndogenousMarkovHAAgentBlock(
            :household, Symbol[:r, :w, :tau, :f, :s], Symbol[:A, :C],
            ip, grid, proc, hh_params, FullInformation(), 1e-4,
        )
    else
        inc_fixed = discretize_process(proc)
        DiscreteHAAgentBlock(
            :household, Symbol[:r, :w, :tau], Symbol[:A, :C],
            ip, grid, inc_fixed, hh_params, :huggett, :young, FullInformation(), 1e-4,
        )
    end
    block_only && return hh_blk

    sam_policy = EquationBlock(
        :sam_policy;
        inputs=Symbol[:Y, :r, :m_shock],
        outputs=Symbol[:w, :tau, :f, :s, :taylor_res],
        params=Any[
            :Y_ss     => Y_ss,
            :r_ss     => r_ss,
            :b_supply => bsup,
            :logit_f  => logit_f,
            :chi_f    => Float64(chi_f),
            :s_bar    => sbar,
            :gamma_w  => Float64(gamma_w),
            :phi_y    => Float64(phi_y),
        ],
        variables=Symbol[:Y, :r, :m_shock, :w, :tau, :f, :s, :taylor_res],
        equations=Any[
            :wage       => :(w[t] = 1.0 + gamma_w * (Y[t] - Y_ss)),
            :fiscal_tax => :(tau[t] = r[t] * b_supply),
            :job_find   => :(f[t] = 1.0 / (1.0 + exp(-(logit_f + chi_f * (Y[t] - Y_ss))))),
            :separation => :(s[t] = s_bar),
            :taylor     => :(taylor_res[t] = r[t] - (r_ss + phi_y * (Y[t] - Y_ss) + m_shock[t])),
        ],
    )
    goods_mkt = EquationBlock(
        :goods_market;
        inputs=Symbol[:C, :Y],
        outputs=Symbol[:goods_mkt],
        variables=Symbol[:C, :Y, :goods_mkt],
        equations=Any[
            :goods_mkt => :(goods_mkt[t] = C[t] - Y[t]),
        ],
    )
    meta = Pair{Symbol,Any}[
        :ge_unknowns  => Symbol[:Y, :r],
        :ge_targets   => Symbol[:goods_mkt, :taylor_res],
        :ge_shocks    => Symbol[:m_shock],
        :ge_exogenous => Dict{Symbol,Float64}(:m_shock => 0.0),
        :ge_guess     => Float64[Y_ss, r_ss],
        :shock_rho    => Float64(rho_m),
        :shock_sigma  => Float64(sigma_m),
    ]
    return Economy(sam_policy, hh_blk, goods_mkt; name=:hank_sam_gkn, metadata=meta)
end
