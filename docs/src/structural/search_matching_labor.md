# [Labor Search Economies](@id search_matching_labor)

Search-and-matching frictions explain involuntary equilibrium unemployment, job-finding cyclicality, and precautionary saving amplification across representative-agent and heterogeneous-agent business-cycle economies [shimer2005, christiano_eichenbaum_trabandt2016, ravn_sterk2017](@cite). **MacroEconometricModels.jl** provides modular Diamond–Mortensen–Pissarides (DMP) and New Keynesian search-and-matching (NK-SAM) `EquationBlock` constructors—spanning Cobb–Douglas and Den Haan–Ramey–Watson matching, exogenous or endogenous separation, free-entry job creation, and swappable wage-setting rules—alongside endogenous aggregate-driven Markov processes (`TwoStateEmployment`, `MarkovTransition`) that plug straight into `@agent` heterogeneous-agent economies (`Presets.dmp_shimer_2005`, `Presets.dmp_hagedorn_manovskii_2008`, `Presets.cet_2016_sam`, and `Presets.hank_sam_gkn` offer pre-packaged convenience equivalents).

```@setup sam_doc
using MacroEconometricModels, LinearAlgebra, Random, Statistics
rng = Xoshiro(2026)

function solve_theta_ss(f_res::Function; lo::Float64=1e-6, hi::Float64=1.0)
    flo, fhi = f_res(lo), f_res(hi)
    for _ in 1:40; fhi > 0.0 && break; hi *= 2.0; fhi = f_res(hi); end
    for _ in 1:40; flo < 0.0 && break; lo *= 0.5; flo = f_res(lo); end
    a, b = lo, hi
    for _ in 1:100
        mid = 0.5 * (a + b)
        fm = f_res(mid)
        (abs(fm) < 1e-14 || (b - a) < 1e-14 * max(1.0, mid)) && return mid
        fm <= 0.0 ? (a = mid) : (b = mid)
    end
    return 0.5 * (a + b)
end
```

## Syntax

```julia
# Modular DMP and NK-SAM EquationBlock builders
m_cd  = cobb_douglas_matching_block(; mu=1.355, alpha_m=0.72, name=:matching, dag_ports=false)
m_drw = drw_matching_block(; nu=1.27, name=:matching, dag_ports=false)
flow  = dmp_labor_flow_block(; s_bar=0.034, endogenous_separation=false,
                             sep_elasticity=1.5, name=:labor_flow, dag_ports=false)
jc    = dmp_job_creation_block(; kappa_v=0.213, beta=0.99, vacancy_zlb=false,
                               use_sdf=false, name=:job_creation, dag_ports=false)

# Swappable wage-setting blocks
w_nash = nash_wage_block(; eta=0.72, b_ui=0.40, kappa_v=0.213, name=:wage, dag_ports=false)
w_hall = hall_wage_norm_block(; gamma_w=0.80, w_norm=nothing, eta=0.50,
                              b_ui=0.40, kappa_v=0.213, name=:wage, dag_ports=false)
w_gt   = gertler_trigari_wage_block(; lambda_w=0.75, eta=0.50, b_ui=0.70,
                                    beta=0.99, s_bar=0.034, kappa_v=0.213,
                                    name=:wage, dag_ports=false)
w_cet  = cet_alternating_offer_wage_block(; gamma_ao=0.04, delta_ao=0.05,
                                          b_ui=0.70, beta=0.99, name=:wage, dag_ports=false)

# Endogenous aggregate-driven Markov transitions for HANK-SAM @agent blocks
proc2 = TwoStateEmployment(; find=:f, sep=:s, f_ss=0.45, s_ss=0.034,
                           u_income=0.4, e_income=1.0, rematch=false)
procN = MarkovTransition(states, transition_fn; inputs=Symbol[:f, :s],
                         default_inputs=Dict(:f => 0.45, :s => 0.034))
Pi    = evaluate_transition(proc2, Dict(:f => 0.40, :s => 0.04))

# Matching probability bounds diagnostic
chk = check_matching_probabilities(f_path, q_path; warn=true)
```

## Quick Start

Assemble the small-surplus Hagedorn–Manovskii (2008) DMP economy [hagedorn_manovskii2008](@cite) directly from modular matching, labor-flow, job-creation, Nash-wage, and `@block` production components, then report impulse responses to a productivity shock:

```@example sam_doc
nu_hm, s_hm, kappa_hm, beta_hm, eta_hm, b_hm = 1.27, 0.034, 0.42, 0.99, 0.052, 0.955
q_drw(th) = (1.0 + th^nu_hm)^(-1.0 / nu_hm)
f_drw(th) = (1.0 + th^(-nu_hm))^(-1.0 / nu_hm)
th_hm = solve_theta_ss(th -> (1.0 - beta_hm * (1.0 - s_hm)) * kappa_hm / q_drw(th) +
    eta_hm * kappa_hm * th - (1.0 - eta_hm) * (1.0 - b_hm))
q_hm, f_hm = q_drw(th_hm), f_drw(th_hm)
u_hm, n_hm = s_hm / (s_hm + (1.0 - s_hm) * f_hm), f_hm / (s_hm + (1.0 - s_hm) * f_hm)
prod_hm = @block ProductionHM begin
    @parameters begin
        rho_z = 0.95
        sigma_z = 0.007
    end
    @variables z, mpl, y, n
    @shocks eps_z ~ Normal(0, sigma_z)
    @equations begin
        :tfp     => z[t] = (1.0 - rho_z) + rho_z * z[t - 1] + eps_z[t]
        :mpl_def => mpl[t] = z[t]
        :output  => y[t] = z[t] * n[t]
    end
end
ss_hm = Pair{Symbol,Any}[
    :z => 1.0, :mpl => 1.0, :s => s_hm, :theta => th_hm, :q => q_hm, :f => f_hm,
    :u => u_hm, :n => n_hm, :v => th_hm * u_hm, :m => f_hm * u_hm,
    :J => kappa_hm / q_hm, :w => eta_hm * (1.0 + kappa_hm * th_hm) + (1.0 - eta_hm) * b_hm,
    :y => n_hm]
e_hm = Economy(drw_matching_block(; nu=nu_hm), dmp_labor_flow_block(; s_bar=s_hm),
    dmp_job_creation_block(; kappa_v=kappa_hm, beta=beta_hm),
    nash_wage_block(; eta=eta_hm, b_ui=b_hm, kappa_v=kappa_hm), prod_hm;
    name=:dmp_hm, steady_state=ss_hm, compile_now=true)
sol_hm = solve(e_hm)
report(irf(sol_hm, 10))
```

Compose the 19-equation Christiano–Eichenbaum–Trabandt (2016) alternating-offer New Keynesian search-and-matching economy [christiano_eichenbaum_trabandt2016](@cite) with an explicit `@block` NK macro closure and solve its first-order equilibrium:

```@example sam_doc
nu_c, s_c, kappa_c, beta_c, g_ao, d_ao, b_c = 1.27, 0.034, 0.55, 0.99, 0.04, 0.05, 0.88
th_c = solve_theta_ss() do th
    qt = (1.0 + th^nu_c)^(-1.0 / nu_c)
    ft = (1.0 + th^(-nu_c))^(-1.0 / nu_c)
    Jt = kappa_c / qt
    Sw = (1.0 - d_ao) * Jt + (2.0 - d_ao) * g_ao
    (1.0 - beta_c * (1.0 - s_c)) * Jt + (1.0 - beta_c * (1.0 - s_c - d_ao * ft)) * Sw - (1.0 - b_c)
end
q_c, f_c = (1.0 + th_c^nu_c)^(-1.0 / nu_c), (1.0 + th_c^(-nu_c))^(-1.0 / nu_c)
u_c, n_c = s_c / (s_c + (1.0 - s_c) * f_c), f_c / (s_c + (1.0 - s_c) * f_c)
v_c, J_c = th_c * u_c, kappa_c / q_c
Sw_c = (1.0 - d_ao) * J_c + (2.0 - d_ao) * g_ao
w_c = b_c + (1.0 - beta_c * (1.0 - s_c - d_ao * f_c)) * Sw_c
c_c = n_c - kappa_c * v_c
nk_blk = @block NKMacro begin
    @parameters begin
        beta = beta_c; sigma_c = 1.0; habit = 0.0; kappa_v = kappa_c
        kappa_p = 0.08; rho_i = 0.80; phi_pi = 1.50; phi_y = 0.15
        rho_z = 0.95; sigma_z = 0.007; sigma_m = 0.0025; y_ss_p = n_c
    end
    @variables z, y, c, lam, mpl, mc, pi, i_rate, n, v
    @shocks begin
        eps_z ~ Normal(0, sigma_z)
        eps_m ~ Normal(0, sigma_m)
    end
    @equations begin
        :tfp           => z[t] = (1.0 - rho_z) + rho_z * z[t - 1] + eps_z[t]
        :output        => y[t] = z[t] * n[t]
        :resource      => c[t] = y[t] - kappa_v * v[t]
        :marginal_util => lam[t] = c[t]^(-sigma_c)
        :euler         => lam[t] = beta * ((1.0 + i_rate[t]) / (1.0 + pi[t + 1])) * lam[t + 1]
        :wholesale_mpl => mpl[t] = mc[t] * z[t]
        :nkpc          => pi[t] = beta * pi[t + 1] + kappa_p * log(mc[t])
        :taylor        => i_rate[t] = (1.0 - rho_i) * (1.0 / beta - 1.0 + phi_pi * pi[t] + phi_y * log(y[t] / (z[t] * y_ss_p))) + rho_i * i_rate[t - 1] + eps_m[t]
    end
end
ss_c = Pair{Symbol,Any}[
    :z => 1.0, :mc => 1.0, :mpl => 1.0, :s => s_c, :theta => th_c, :q => q_c, :f => f_c,
    :u => u_c, :n => n_c, :v => v_c, :m => f_c * u_c, :J => J_c, :S_w => Sw_c, :w => w_c,
    :y => n_c, :c => c_c, :lam => c_c^(-1.0), :pi => 0.0, :i_rate => 1.0 / beta_c - 1.0]
e_cet = Economy(drw_matching_block(; nu=nu_c), dmp_labor_flow_block(; s_bar=s_c),
    dmp_job_creation_block(; kappa_v=kappa_c, beta=beta_c),
    cet_alternating_offer_wage_block(; gamma_ao=g_ao, delta_ao=d_ao, b_ui=b_c, beta=beta_c),
    nk_blk; name=:cet_2016_sam, steady_state=ss_c, compile_now=true)
sol_cet = solve(e_cet)
report(sol_cet)
```

## Model Specification

In the modular DMP labor market [shimer2005, den_haan_ramey_watson2000](@cite), unemployed job seekers ``u_t`` and open vacancies ``v_t`` meet via a constant-returns matching function ``m(u_t, v_t)`` defining labor-market tightness ``\theta_t = v_t / u_t``, job-finding rate ``f_t = m_t / u_t``, and vacancy-filling rate ``q_t = m_t / v_t``:

```math
u_t = 1 - (1 - s_t) n_{t-1}, \qquad
n_t = (1 - s_t) n_{t-1} + m_t, \qquad
\kappa_v = q_t J_t, \qquad
J_t = \text{mpl}_t - w_t + \beta (1 - s_{t+1})\, \mathbb{E}_t[J_{t+1}],
```

where:
- ``s_t`` is the job separation probability (constant ``\bar{s}`` or countercyclical endogenous separation via `endogenous_separation=true`),
- ``\kappa_v > 0`` is the per-period vacancy posting cost and ``J_t`` is the firm's asset value of a filled match,
- under Den Haan–Ramey–Watson matching (`drw_matching_block`), ``m_t = u_t v_t (u_t^\nu + v_t^\nu)^{-1/\nu}`` guarantees ``f_t, q_t \in (0, 1)`` globally without clipping discontinuities,
- setting `vacancy_zlb=true` attaches the complementarity condition ``v_t \ge 0 \perp (\kappa_v - q_t J_t)`` for deep-recession vacancy freezes [petrosky_nadeau_zhang2017](@cite).

Wage formation is decoupled into swappable blocks: continuous Nash bargaining [shimer2005, hagedorn_manovskii2008](@cite), sticky real-wage norms [hall2005](@cite), Calvo staggered multi-period Nash bargaining [gertler_trigari2009](@cite), or subgame-perfect alternating-offer bargaining [hall_milgrom2008, christiano_eichenbaum_trabandt2016](@cite).

In heterogeneous-agent search economies (HANK-SAM) [gornemann_kuester_nakajima2021, ravn_sterk2017](@cite), idiosyncratic employment transitions depend endogenously on aggregate job-finding and separation rates through [`TwoStateEmployment`](@ref):

```math
\Pi(f_t, s_t) = \begin{pmatrix} 1 - f_t & f_t \\ s_t & 1 - s_t \end{pmatrix},
\qquad
\mathcal{J}_{O, I}^{\text{total}} = \mathcal{J}_{O, I}^{\text{policy}} + \mathcal{J}_{O, I}^{\text{transition}},
```

where:
- ``\Pi(f_t, s_t)`` maps beginning-of-period unemployment and employment states across periods (with optional same-period rematching when `rematch=true`),
- ``\mathcal{J}_{O, I}^{\text{total}}`` is the sequence-space Jacobian of household aggregate output ``O \in \{A, C\}`` with respect to aggregate inputs ``I \in \{r, w, \tau, f, s\}``, incorporating both policy-rule anticipation of future unemployment risk and direct density transitions ``\mathrm{d}\Pi_t``.

## Empirical Usage

### Shimer Volatility Puzzle vs Small-Surplus Amplification

With a large fundamental match surplus (`b_ui = 0.40, eta = 0.72`), the Shimer (2005) Cobb–Douglas calibration absorbs productivity shocks primarily through wages rather than vacancies. Swapping to the Hagedorn–Manovskii (2008) small-surplus block in Quick Start (`b_ui = 0.955, eta = 0.052`) amplifies tightness and unemployment volatility several-fold under the same productivity shock process:

```@example sam_doc
mu_sh, am_sh, s_sh, kap_sh, beta_sh, eta_sh, b_sh = 0.45, 0.72, 0.034, 0.213, 0.99, 0.72, 0.40
q_cd(th) = mu_sh * th^(-am_sh)
f_cd(th) = mu_sh * th^(1.0 - am_sh)
th_sh = solve_theta_ss(th -> (1.0 - beta_sh * (1.0 - s_sh)) * kap_sh / q_cd(th) +
    eta_sh * kap_sh * th - (1.0 - eta_sh) * (1.0 - b_sh))
q_sh, f_sh = q_cd(th_sh), f_cd(th_sh)
u_sh, n_sh = s_sh / (s_sh + (1.0 - s_sh) * f_sh), f_sh / (s_sh + (1.0 - s_sh) * f_sh)
ss_sh = Pair{Symbol,Any}[
    :z => 1.0, :mpl => 1.0, :s => s_sh, :theta => th_sh, :q => q_sh, :f => f_sh,
    :u => u_sh, :n => n_sh, :v => th_sh * u_sh, :m => f_sh * u_sh,
    :J => kap_sh / q_sh, :w => eta_sh * (1.0 + kap_sh * th_sh) + (1.0 - eta_sh) * b_sh,
    :y => n_sh]
e_sh = Economy(cobb_douglas_matching_block(; mu=mu_sh, alpha_m=am_sh),
    dmp_labor_flow_block(; s_bar=s_sh),
    dmp_job_creation_block(; kappa_v=kap_sh, beta=beta_sh),
    nash_wage_block(; eta=eta_sh, b_ui=b_sh, kappa_v=kap_sh), prod_hm;
    name=:dmp_shimer, steady_state=ss_sh, compile_now=true)
sol_sh = solve(e_sh)
report(irf(sol_sh, 10))
```

### Precautionary Savings Amplification in HANK-SAM

Declare a HANK-SAM household transparently inside [`@agent`](@ref) using [`TwoStateEmployment`](@ref), close the acyclic sequence-space DAG with `@block` policy and goods-market equations, locate the bond-market clearing rate ``r_{\text{ss}}`` via `block_steady_state`, and solve via [`SSJ`](@ref):

```@example sam_doc
proc_emp = TwoStateEmployment(; find=:f, sep=:s, f_ss=0.45, s_ss=0.034, u_income=0.40, e_income=1.0)
hh_sam = @agent SAMHousehold begin
    @time discrete infinite
    @inputs r, w, tau, f, s
    @outputs A, C
    @parameters begin
        beta = 0.985
        sigma = 2.0
    end
    @states begin
        @state a ∈ [0.0, 80.0] grid=GeometricGrid(35)
    end
    @shocks begin
        e ~ proc_emp
    end
    @controls c
    @objective discount=beta flow=(c^(1.0 - sigma) / (1.0 - sigma))
    @transition begin
        a' = (1.0 + r) * a + w * e - tau - c
    end
    @aggregate begin
        A := ∫(a)
        C := ∫(c)
    end
end
b_sup = 1.5
pe_gkn(r) = block_steady_state(hh_sam,
    Dict(:r => r, :w => 1.0, :tau => r * b_sup, :f => 0.45, :s => 0.034),
    Dict{Symbol,Float64}())
r_gkn, Y_gkn = let r_lo = -0.025, r_hi = 1.0 / 0.985 - 1.0 - 2e-4
    for _ in 1:50
        rm = 0.5 * (r_lo + r_hi)
        ed = pe_gkn(rm)[:A] - b_sup
        if abs(ed) < 1e-10
            r_lo = r_hi = rm
            break
        end
        if ed < 0.0
            r_lo = rm
        else
            r_hi = rm
        end
    end
    r_star = 0.5 * (r_lo + r_hi)
    (r_star, pe_gkn(r_star)[:C])
end
sam_policy = @block SAMPolicy begin
    @inputs Y, r, m_shock
    @outputs w, tau, f, s, taylor_res
    @parameters begin
        Y_ss = Y_gkn; r_ss = r_gkn; b_supply = b_sup
        logit_f = log(0.45 / 0.55); chi_f = 2.0; s_bar = 0.034
        gamma_w = 0.25; phi_y = 0.15
    end
    @variables Y, r, m_shock, w, tau, f, s, taylor_res
    @equations begin
        :wage       => w[t] = 1.0 + gamma_w * (Y[t] - Y_ss)
        :fiscal_tax => tau[t] = r[t] * b_supply
        :job_find   => f[t] = 1.0 / (1.0 + exp(-(logit_f + chi_f * (Y[t] - Y_ss))))
        :separation => s[t] = s_bar
        :taylor     => taylor_res[t] = r[t] - (r_ss + phi_y * (Y[t] - Y_ss) + m_shock[t])
    end
end
goods_mkt = @block GoodsMarket begin
    @inputs C, Y
    @outputs goods_mkt
    @variables C, Y, goods_mkt
    @equations begin
        :goods_mkt => goods_mkt[t] = C[t] - Y[t]
    end
end
econ_gkn = Economy(sam_policy, hh_sam, goods_mkt; name=:hank_sam_gkn,
    metadata=Pair{Symbol,Any}[
        :ge_unknowns => [:Y, :r], :ge_targets => [:goods_mkt, :taylor_res],
        :ge_shocks => [:m_shock], :ge_exogenous => Dict(:m_shock => 0.0),
        :ge_guess => [Y_gkn, r_gkn], :shock_rho => 0.75, :shock_sigma => 0.0025])
ss_gkn = steady_state(econ_gkn)
sol_gkn = solve(econ_gkn, SSJ(; T_horizon=24, n_reduced=6); ss=ss_gkn)
report(irf(sol_gkn, 8))
```

Contractionary monetary policy lowers aggregate demand ``Y_t`` and the job-finding rate ``f_t``, inducing wealth-poor households to raise buffer-stock saving against heightened unemployment risk and amplifying the aggregate consumption drop relative to an otherwise identical fixed-risk economy.

## Options

### Matching, Labor-Flow, and Job-Creation Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `mu` | `Real` | `1.355` | Cobb–Douglas matching efficiency scale (`cobb_douglas_matching_block`). |
| `alpha_m` | `Real` | `0.72` | Cobb–Douglas unemployment matching elasticity in ``(0, 1)``. |
| `nu` | `Real` | `1.27` | Den Haan–Ramey–Watson matching curvature (`drw_matching_block`). |
| `s_bar` | `Real` | `0.034` | Steady-state job separation probability in ``(0, 1)``. |
| `endogenous_separation` | `Bool` | `false` | Enable countercyclical separation ``s_t = \bar{s}\exp(-\epsilon_s (\text{mpl}_t - 1))``. |
| `sep_elasticity` | `Real` | `1.5` | Semi-elasticity of endogenous separation with respect to match productivity. |
| `kappa_v` | `Real` | `0.213` | Per-period vacancy posting cost (`dmp_job_creation_block`). |
| `vacancy_zlb` | `Bool` | `false` | Attach non-negativity complementarity `(v[t] >= 0) ⟂ :free_entry`. |
| `use_sdf` | `Bool` | `false` | Discount future match values by time-varying `sdf[t + 1]` instead of constant `beta`. |
| `dag_ports` | `Bool` | `false` | Expose acyclic DAG `@inputs`/`@outputs` ports for sequence-space composition. |

### Wage-Block and Endogenous-Markov Keywords

| Keyword | Type | Default | Description |
|---|---|---|---|
| `eta` | `Real` | `0.72` | Worker Nash bargaining share in `nash_wage_block` (`0.50` in `hall_wage_norm_block` and `gertler_trigari_wage_block`). |
| `gamma_w` | `Real` | `0.80` | Sticky wage-norm weight in `hall_wage_norm_block`. |
| `lambda_w` | `Real` | `0.75` | Calvo non-renegotiation probability in `gertler_trigari_wage_block`. |
| `gamma_ao` | `Real` | `0.04` | Firm per-round counteroffer delay cost in `cet_alternating_offer_wage_block`. |
| `delta_ao` | `Real` | `0.05` | Per-round exogenous bargaining breakdown probability in `cet_alternating_offer_wage_block`. |
| `find` | `Symbol` | `:f` | Job-finding input port symbol in `TwoStateEmployment`. |
| `sep` | `Symbol` | `:s` | Separation input port symbol in `TwoStateEmployment`. |
| `f_ss` | `Real` | `0.45` | Steady-state job-finding probability in `TwoStateEmployment`. |
| `s_ss` | `Real` | `0.034` | Steady-state separation probability in `TwoStateEmployment`. |
| `rematch` | `Bool` | `false` | Allow newly separated workers to rematch within the same period. |

## Stored Results

| Type | Key Fields | Accessors and Reporting |
|---|---|---|
| `TwoStateEmployment{T}` | `find_sym`, `sep_sym`, `f_ss`, `s_ss`, `u_income`, `e_income`, `rematch` | `evaluate_transition`, `discretize_process` |
| `MarkovTransition{T,F}` | `states`, `inputs`, `transition_fn`, `default_inputs` | `evaluate_transition`, `discretize_process` |
| `EndogenousMarkovHAAgentBlock{T,P,I}` | `name`, `inputs`, `outputs`, `individual`, `grid`, `process`, `params`, `information`, `dx` | `block_steady_state`, `block_transition`, `block_jacobian`, `solve(..., SSJ())` |
| `DSGESolution{T}` | `G1`, `impact`, `C_sol`, `eu`, `method`, `eigenvalues`, `spec`, `linear` | `report`, `irf`, `fevd`, `simulate` |
| `SSJEconomySolution{T,E}` | `unknowns`, `targets`, `T_horizon`, `H_U`, `H_Z`, `G_U`, `G1`, `impact` | `report`, `irf`, `fevd`, `simulate` |

## Methodology

### Endogenous-Transition Fake-News SSJ Algorithm

Standard sequence-space Jacobians hold the idiosyncratic Markov matrix ``\Pi`` constant and differentiate only policy rules [auclert_etal2021](@cite). For `@agent` households driven by [`TwoStateEmployment`](@ref) (or [`EndogenousMarkovHAAgentBlock`](@ref)), a date-``s`` perturbation to an aggregate transition input ``I_s`` affects both backward Euler expectations (through ``\Pi_{t+1}`` in the EGM continuation value) and the forward Young-lottery density step at date ``s`` (through ``\mathrm{d}\Pi_s = (\Pi(I_{\text{ss}} + \epsilon) - \Pi(I_{\text{ss}} - \epsilon)) / (2\epsilon)``). The fast-path fake-news kernel evaluates both channels in a single backward sweep and forward expectation-vector recursion, reducing ``T \times T`` Jacobian construction from ``O(T^2)`` to ``O(T)`` operations.

### Error Diagnostics

- **`ArgumentError`**: raised if matching or separation parameters lie outside their admissible open intervals (`alpha_m`, `s_bar`, `eta`, `f_ss`, `s_ss`, `delta_ao` in `(0, 1)`, `mu`, `nu`, `kappa_v` strictly positive), or if a custom `MarkovTransition` returns negative or zero-sum rows.
- **`DimensionMismatch`**: raised when `MarkovTransition`'s `transition_fn` returns a matrix whose size does not match `length(states) × length(states)`.
- **`SpecificationError`**: raised when invoking representative-agent perturbation verbs on a HANK-SAM `@agent` economy instead of `SSJ()`.

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```

**See also:** [Sequence-Space General Equilibrium](@ref sequence_space_jacobian), [Idiosyncratic Agent Problems](@ref idiosyncratic_agent_blocks), [Occasionally Binding Constraints](@ref occbin), [Custom Model Extensions](@ref extending_blocks), [Structural Macroeconomics API](@ref api_structural).
