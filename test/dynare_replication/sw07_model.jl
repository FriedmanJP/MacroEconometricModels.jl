# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Smets & Wouters (2007) — Native v2.0 @model + @observe + @priors Specification
# Reference: Smets, Frank and Wouters, Rafael (2007): "Shocks and Frictions
#   in US Business Cycles: A Bayesian DSGE Approach",
#   American Economic Review, 97(3), 586-606.

# ═══════════════════════════════════════════════════════════════════════════
# Parameters — posterior mode values from SW07 Table 1A/1B
# ═══════════════════════════════════════════════════════════════════════════

# Fixed parameters
const ctou     = 0.025
const clandaw  = 1.5
const cg       = 0.18
const curvp    = 10.0
const curvw    = 10.0

# Estimated structural parameters (posterior mode)
const calfa       = 0.19280045641815527
const csigma      = 1.3951928979514387
const cfc         = 1.6149795879763305
const cgy         = 0.5261212194708431
const csadjcost   = 5.488197009060616
const chabb       = 0.7124006351787524
const cprobw      = 0.737541323772002
const csigl       = 1.9198838416864004
const cprobp      = 0.6562662602975502
const cindw       = 0.5919983094973862
const cindp       = 0.22835401911534914
const czcap       = 0.5472131292389921
const crpi        = 2.029467403441132
const crr         = 0.8153248720213849
const cry         = 0.08468690532858184
const crdy        = 0.22292570806394757

# Estimated AR parameters
const crhoa       = 0.9587740953362461
const crhob       = 0.18243934512556007
const crhog       = 0.9761614150464989
const crhoqs      = 0.7095693238736019
const crhoms      = 0.1271314763130675
const crhopinf    = 0.9038073405580113
const crhow       = 0.9718537740244471

# Estimated MA and observation parameters
const cmap        = 0.7448718466831306
const cmaw        = 0.8881459266182488
const constepinf  = 0.8179822205381722
const constebeta  = 0.16065411471321542
const constelab   = -0.10306516698580762
const ctrend      = 0.43202637481051603

# Shock standard deviations
const stderr_ea     = 0.45178828166212176
const stderr_eb     = 0.24246070101377046
const stderr_eg     = 0.5200103192082884
const stderr_eqs    = 0.45010690608083065
const stderr_em     = 0.23983932548400175
const stderr_epinf  = 0.141123850778673
const stderr_ew     = 0.24439160123349973

# ═══════════════════════════════════════════════════════════════════════════
# 1. Pure 33-variable Structural Core (@model) + Decoupled @observe + @priors
# ═══════════════════════════════════════════════════════════════════════════

sw07_core = @model SmetsWouters2007Core linear=true begin
    @parameters begin
        ctou_p       = 0.025
        clandaw_p    = 1.5
        cg_p         = 0.18
        curvp_p      = 10.0
        curvw_p      = 10.0
        calfa_p      = 0.19280045641815527
        csigma_p     = 1.3951928979514387
        cfc_p        = 1.6149795879763305
        cgy_p        = 0.5261212194708431
        csadjcost_p  = 5.488197009060616
        chabb_p      = 0.7124006351787524
        cprobw_p     = 0.737541323772002
        csigl_p      = 1.9198838416864004
        cprobp_p     = 0.6562662602975502
        cindw_p      = 0.5919983094973862
        cindp_p      = 0.22835401911534914
        czcap_p      = 0.5472131292389921
        crpi_p       = 2.029467403441132
        crr_p        = 0.8153248720213849
        cry_p        = 0.08468690532858184
        crdy_p       = 0.22292570806394757
        crhoa_p      = 0.9587740953362461
        crhob_p      = 0.18243934512556007
        crhog_p      = 0.9761614150464989
        crhoqs_p     = 0.7095693238736019
        crhoms_p     = 0.1271314763130675
        crhopinf_p   = 0.9038073405580113
        crhow_p      = 0.9718537740244471
        cmap_p       = 0.7448718466831306
        cmaw_p       = 0.8881459266182488
        constepinf_p = 0.8179822205381722
        constebeta_p = 0.16065411471321542
        constelab_p  = -0.10306516698580762
        ctrend_p     = 0.43202637481051603
        sig_ea       = 0.45178828166212176
        sig_eb       = 0.24246070101377046
        sig_eg       = 0.5200103192082884
        sig_eqs      = 0.45010690608083065
        sig_em       = 0.23983932548400175
        sig_epinf    = 0.141123850778673
        sig_ew       = 0.24439160123349973
        # Derived steady-state ratios (:= DAG)
        cpie_p     := 1.0 + constepinf_p / 100.0
        cgamma_p   := 1.0 + ctrend_p / 100.0
        cbeta_p    := 1.0 / (1.0 + constebeta_p / 100.0)
        clandap_p  := cfc_p
        cbetabar_p := cbeta_p * cgamma_p^(-csigma_p)
        cr_p       := cpie_p / (cbeta_p * cgamma_p^(-csigma_p))
        crk_p      := cbeta_p^(-1.0) * cgamma_p^csigma_p - (1.0 - ctou_p)
        cw_p       := (calfa_p^calfa_p * (1.0 - calfa_p)^(1.0 - calfa_p) / (clandap_p * crk_p^calfa_p))^(1.0 / (1.0 - calfa_p))
        cikbar_p   := 1.0 - (1.0 - ctou_p) / cgamma_p
        cik_p      := (1.0 - (1.0 - ctou_p) / cgamma_p) * cgamma_p
        clk_p      := ((1.0 - calfa_p) / calfa_p) * (crk_p / cw_p)
        cky_p      := cfc_p * clk_p^(calfa_p - 1.0)
        ciy_p      := cik_p * cky_p
        ccy_p      := 1.0 - cg_p - cik_p * cky_p
        crkky_p    := crk_p * cky_p
        cwhlc_p    := (1.0 / clandaw_p) * (1.0 - calfa_p) / calfa_p * crk_p * cky_p / ccy_p
        conster_p  := (cr_p - 1.0) * 100.0
        cbg_p      := cbetabar_p * cgamma_p
        hab_p      := chabb_p / cgamma_p
    end

    @variables ewma, epinfma,
               zcapf, rkf, kf, pkf, cf, invef, yf, labf, wf, rrf,
               mc, zcap, rk, k, pk, c, inve, y, lab, pinf, w, r,
               a, b, g, qs, ms, spinf, sw,
               kpf, kp

    @shocks begin
        ea       ~ Normal(0, sig_ea)
        eb       ~ Normal(0, sig_eb)
        eg       ~ Normal(0, sig_eg)
        eqs      ~ Normal(0, sig_eqs)
        em       ~ Normal(0, sig_em)
        epinf_sh ~ Normal(0, sig_epinf)
        ew_sh    ~ Normal(0, sig_ew)
    end

    @equations begin
        :mc_flex    => a[t] = calfa_p * rkf[t] + (1.0 - calfa_p) * wf[t]
        :zcap_flex  => zcapf[t] = (1.0 / (czcap_p / (1.0 - czcap_p))) * rkf[t]
        :rk_flex    => rkf[t] = wf[t] + labf[t] - kf[t]
        :k_flex     => kf[t] = kpf[t - 1] + zcapf[t]
        :inv_flex   => invef[t] = (1.0 / (1.0 + cbg_p)) * invef[t - 1] + (cbg_p / (1.0 + cbg_p)) * 𝔼[invef[t + 1]] + (1.0 / (cgamma_p^2 * csadjcost_p)) / (1.0 + cbg_p) * pkf[t] + qs[t]
        :q_flex     => pkf[t] + rrf[t] = (1.0 / ((1.0 - hab_p) / (csigma_p * (1.0 + hab_p)))) * b[t] + (crk_p / (crk_p + 1.0 - ctou_p)) * 𝔼[rkf[t + 1]] + ((1.0 - ctou_p) / (crk_p + 1.0 - ctou_p)) * 𝔼[pkf[t + 1]]
        :c_flex     => cf[t] = (hab_p / (1.0 + hab_p)) * cf[t - 1] + (1.0 / (1.0 + hab_p)) * 𝔼[cf[t + 1]] + ((csigma_p - 1.0) * cwhlc_p / (csigma_p * (1.0 + hab_p))) * (labf[t] - 𝔼[labf[t + 1]]) - ((1.0 - hab_p) / (csigma_p * (1.0 + hab_p))) * rrf[t] + b[t]
        :res_flex   => yf[t] = ccy_p * cf[t] + ciy_p * invef[t] + g[t] + crkky_p * zcapf[t]
        :prod_flex  => yf[t] = cfc_p * (calfa_p * kf[t] + (1.0 - calfa_p) * labf[t] + a[t])
        :w_flex     => wf[t] = csigl_p * labf[t] + (1.0 / (1.0 - hab_p)) * cf[t] - (hab_p / (1.0 - hab_p)) * cf[t - 1]
        :kp_flex    => kpf[t] = (1.0 - cikbar_p) * kpf[t - 1] + cikbar_p * invef[t] + cikbar_p * cgamma_p^2 * csadjcost_p * qs[t]
        :mc_sticky  => mc[t] = calfa_p * rk[t] + (1.0 - calfa_p) * w[t] - a[t]
        :zcap_st    => zcap[t] = (1.0 / (czcap_p / (1.0 - czcap_p))) * rk[t]
        :rk_st      => rk[t] = w[t] + lab[t] - k[t]
        :k_st       => k[t] = kp[t - 1] + zcap[t]
        :inv_st     => inve[t] = (1.0 / (1.0 + cbg_p)) * inve[t - 1] + (cbg_p / (1.0 + cbg_p)) * 𝔼[inve[t + 1]] + (1.0 / (cgamma_p^2 * csadjcost_p)) / (1.0 + cbg_p) * pk[t] + qs[t]
        :q_st       => pk[t] + r[t] - 𝔼[pinf[t + 1]] = (1.0 / ((1.0 - hab_p) / (csigma_p * (1.0 + hab_p)))) * b[t] + (crk_p / (crk_p + 1.0 - ctou_p)) * 𝔼[rk[t + 1]] + ((1.0 - ctou_p) / (crk_p + 1.0 - ctou_p)) * 𝔼[pk[t + 1]]
        :c_st       => c[t] = (hab_p / (1.0 + hab_p)) * c[t - 1] + (1.0 / (1.0 + hab_p)) * 𝔼[c[t + 1]] + ((csigma_p - 1.0) * cwhlc_p / (csigma_p * (1.0 + hab_p))) * (lab[t] - 𝔼[lab[t + 1]]) - ((1.0 - hab_p) / (csigma_p * (1.0 + hab_p))) * (r[t] - 𝔼[pinf[t + 1]]) + b[t]
        :res_st     => y[t] = ccy_p * c[t] + ciy_p * inve[t] + g[t] + crkky_p * zcap[t]
        :prod_st    => y[t] = cfc_p * (calfa_p * k[t] + (1.0 - calfa_p) * lab[t] + a[t])
        :nkpc       => pinf[t] = (1.0 / (1.0 + cbg_p * cindp_p)) * (cbg_p * 𝔼[pinf[t + 1]] + cindp_p * pinf[t - 1] + (((1.0 - cprobp_p) * (1.0 - cbg_p * cprobp_p) / cprobp_p) / ((cfc_p - 1.0) * curvp_p + 1.0)) * mc[t]) + spinf[t]
        :wpc        => w[t] = (1.0 / (1.0 + cbg_p)) * w[t - 1] + (cbg_p / (1.0 + cbg_p)) * 𝔼[w[t + 1]] + (cindw_p / (1.0 + cbg_p)) * pinf[t - 1] - ((1.0 + cbg_p * cindw_p) / (1.0 + cbg_p)) * pinf[t] + (cbg_p / (1.0 + cbg_p)) * 𝔼[pinf[t + 1]] + ((1.0 - cprobw_p) * (1.0 - cbg_p * cprobw_p) / ((1.0 + cbg_p) * cprobw_p) * (1.0 / ((clandaw_p - 1.0) * curvw_p + 1.0))) * (csigl_p * lab[t] + (1.0 / (1.0 - hab_p)) * c[t] - (hab_p / (1.0 - hab_p)) * c[t - 1] - w[t]) + sw[t]
        :taylor     => r[t] = crpi_p * (1.0 - crr_p) * pinf[t] + cry_p * (1.0 - crr_p) * (y[t] - yf[t]) + crdy_p * (y[t] - yf[t] - y[t - 1] + yf[t - 1]) + crr_p * r[t - 1] + ms[t]
        :kp_st      => kp[t] = (1.0 - cikbar_p) * kp[t - 1] + cikbar_p * inve[t] + cikbar_p * cgamma_p^2 * csadjcost_p * qs[t]
        :a_proc     => a[t] = crhoa_p * a[t - 1] + ea[t]
        :b_proc     => b[t] = crhob_p * b[t - 1] + eb[t]
        :g_proc     => g[t] = crhog_p * g[t - 1] + eg[t] + cgy_p * ea[t]
        :qs_proc    => qs[t] = crhoqs_p * qs[t - 1] + eqs[t]
        :ms_proc    => ms[t] = crhoms_p * ms[t - 1] + em[t]
        :spinf_proc => spinf[t] = crhopinf_p * spinf[t - 1] + epinf_sh[t] - cmap_p * epinfma[t - 1]
        :epinf_ma   => epinfma[t] = epinf_sh[t]
        :sw_proc    => sw[t] = crhow_p * sw[t - 1] + ew_sh[t] - cmaw_p * ewma[t - 1]
        :ew_ma      => ewma[t] = ew_sh[t]
    end
end

const _sw07_cpie    = 1.0 + constepinf / 100.0
const _sw07_cgamma  = 1.0 + ctrend / 100.0
const _sw07_cbeta   = 1.0 / (1.0 + constebeta / 100.0)
const _sw07_conster = (_sw07_cpie / (_sw07_cbeta * _sw07_cgamma^(-csigma)) - 1.0) * 100.0

sw07_obs = @observe SW07Obs begin
    @parameters begin
        ctrend_obs     = 0.43202637481051603
        constepinf_obs = 0.8179822205381722
        conster_obs    = 1.584478051588351
        constelab_obs  = -0.10306516698580762
        sigma_me       = 1e-4
    end
    dy_obs[t]      ~ y[t] - y[t - 1] + ctrend_obs + Normal(0, sigma_me)
    dc_obs[t]      ~ c[t] - c[t - 1] + ctrend_obs + Normal(0, sigma_me)
    dinve_obs[t]   ~ inve[t] - inve[t - 1] + ctrend_obs + Normal(0, sigma_me)
    dw_obs[t]      ~ w[t] - w[t - 1] + ctrend_obs + Normal(0, sigma_me)
    pinfobs_obs[t] ~ pinf[t] + constepinf_obs + Normal(0, sigma_me)
    robs_obs[t]    ~ r[t] + conster_obs + Normal(0, sigma_me)
    labobs_obs[t]  ~ lab[t] + constelab_obs + Normal(0, sigma_me)
end

sw07_priors = @priors begin
    crhoa_p ~ BetaMS(0.5, 0.2) in (0.01, 0.999)
    crhob_p ~ BetaMS(0.5, 0.2) in (0.01, 0.999)
    crr_p   ~ BetaMS(0.75, 0.1) in (0.01, 0.999)
end

# ═══════════════════════════════════════════════════════════════════════════
# 2. Full 40-variable SW07 @model (includes observation identities for
#    1-to-1 comparison against reference steady_state / IRFs / VD)
# ═══════════════════════════════════════════════════════════════════════════

sw07_econ = @model SmetsWouters2007 linear=true begin
    @parameters begin
        ctou_p       = 0.025
        clandaw_p    = 1.5
        cg_p         = 0.18
        curvp_p      = 10.0
        curvw_p      = 10.0
        calfa_p      = 0.19280045641815527
        csigma_p     = 1.3951928979514387
        cfc_p        = 1.6149795879763305
        cgy_p        = 0.5261212194708431
        csadjcost_p  = 5.488197009060616
        chabb_p      = 0.7124006351787524
        cprobw_p     = 0.737541323772002
        csigl_p      = 1.9198838416864004
        cprobp_p     = 0.6562662602975502
        cindw_p      = 0.5919983094973862
        cindp_p      = 0.22835401911534914
        czcap_p      = 0.5472131292389921
        crpi_p       = 2.029467403441132
        crr_p        = 0.8153248720213849
        cry_p        = 0.08468690532858184
        crdy_p       = 0.22292570806394757
        crhoa_p      = 0.9587740953362461
        crhob_p      = 0.18243934512556007
        crhog_p      = 0.9761614150464989
        crhoqs_p     = 0.7095693238736019
        crhoms_p     = 0.1271314763130675
        crhopinf_p   = 0.9038073405580113
        crhow_p      = 0.9718537740244471
        cmap_p       = 0.7448718466831306
        cmaw_p       = 0.8881459266182488
        constepinf_p = 0.8179822205381722
        constebeta_p = 0.16065411471321542
        constelab_p  = -0.10306516698580762
        ctrend_p     = 0.43202637481051603
        sig_ea       = 0.45178828166212176
        sig_eb       = 0.24246070101377046
        sig_eg       = 0.5200103192082884
        sig_eqs      = 0.45010690608083065
        sig_em       = 0.23983932548400175
        sig_epinf    = 0.141123850778673
        sig_ew       = 0.24439160123349973
        # Derived steady-state ratios (:= DAG)
        cpie_p     := 1.0 + constepinf_p / 100.0
        cgamma_p   := 1.0 + ctrend_p / 100.0
        cbeta_p    := 1.0 / (1.0 + constebeta_p / 100.0)
        clandap_p  := cfc_p
        cbetabar_p := cbeta_p * cgamma_p^(-csigma_p)
        cr_p       := cpie_p / (cbeta_p * cgamma_p^(-csigma_p))
        crk_p      := cbeta_p^(-1.0) * cgamma_p^csigma_p - (1.0 - ctou_p)
        cw_p       := (calfa_p^calfa_p * (1.0 - calfa_p)^(1.0 - calfa_p) / (clandap_p * crk_p^calfa_p))^(1.0 / (1.0 - calfa_p))
        cikbar_p   := 1.0 - (1.0 - ctou_p) / cgamma_p
        cik_p      := (1.0 - (1.0 - ctou_p) / cgamma_p) * cgamma_p
        clk_p      := ((1.0 - calfa_p) / calfa_p) * (crk_p / cw_p)
        cky_p      := cfc_p * clk_p^(calfa_p - 1.0)
        ciy_p      := cik_p * cky_p
        ccy_p      := 1.0 - cg_p - cik_p * cky_p
        crkky_p    := crk_p * cky_p
        cwhlc_p    := (1.0 / clandaw_p) * (1.0 - calfa_p) / calfa_p * crk_p * cky_p / ccy_p
        conster_p  := (cr_p - 1.0) * 100.0
        cbg_p      := cbetabar_p * cgamma_p
        hab_p      := chabb_p / cgamma_p
    end

    @variables labobs, robs, pinfobs, dy, dc, dinve, dw,
               ewma, epinfma,
               zcapf, rkf, kf, pkf, cf, invef, yf, labf, wf, rrf,
               mc, zcap, rk, k, pk, c, inve, y, lab, pinf, w, r,
               a, b, g, qs, ms, spinf, sw,
               kpf, kp

    @shocks begin
        ea       ~ Normal(0, sig_ea)
        eb       ~ Normal(0, sig_eb)
        eg       ~ Normal(0, sig_eg)
        eqs      ~ Normal(0, sig_eqs)
        em       ~ Normal(0, sig_em)
        epinf_sh ~ Normal(0, sig_epinf)
        ew_sh    ~ Normal(0, sig_ew)
    end

    @equations begin
        :mc_flex    => a[t] = calfa_p * rkf[t] + (1.0 - calfa_p) * wf[t]
        :zcap_flex  => zcapf[t] = (1.0 / (czcap_p / (1.0 - czcap_p))) * rkf[t]
        :rk_flex    => rkf[t] = wf[t] + labf[t] - kf[t]
        :k_flex     => kf[t] = kpf[t - 1] + zcapf[t]
        :inv_flex   => invef[t] = (1.0 / (1.0 + cbg_p)) * invef[t - 1] + (cbg_p / (1.0 + cbg_p)) * 𝔼[invef[t + 1]] + (1.0 / (cgamma_p^2 * csadjcost_p)) / (1.0 + cbg_p) * pkf[t] + qs[t]
        :q_flex     => pkf[t] + rrf[t] = (1.0 / ((1.0 - hab_p) / (csigma_p * (1.0 + hab_p)))) * b[t] + (crk_p / (crk_p + 1.0 - ctou_p)) * 𝔼[rkf[t + 1]] + ((1.0 - ctou_p) / (crk_p + 1.0 - ctou_p)) * 𝔼[pkf[t + 1]]
        :c_flex     => cf[t] = (hab_p / (1.0 + hab_p)) * cf[t - 1] + (1.0 / (1.0 + hab_p)) * 𝔼[cf[t + 1]] + ((csigma_p - 1.0) * cwhlc_p / (csigma_p * (1.0 + hab_p))) * (labf[t] - 𝔼[labf[t + 1]]) - ((1.0 - hab_p) / (csigma_p * (1.0 + hab_p))) * rrf[t] + b[t]
        :res_flex   => yf[t] = ccy_p * cf[t] + ciy_p * invef[t] + g[t] + crkky_p * zcapf[t]
        :prod_flex  => yf[t] = cfc_p * (calfa_p * kf[t] + (1.0 - calfa_p) * labf[t] + a[t])
        :w_flex     => wf[t] = csigl_p * labf[t] + (1.0 / (1.0 - hab_p)) * cf[t] - (hab_p / (1.0 - hab_p)) * cf[t - 1]
        :kp_flex    => kpf[t] = (1.0 - cikbar_p) * kpf[t - 1] + cikbar_p * invef[t] + cikbar_p * cgamma_p^2 * csadjcost_p * qs[t]
        :mc_sticky  => mc[t] = calfa_p * rk[t] + (1.0 - calfa_p) * w[t] - a[t]
        :zcap_st    => zcap[t] = (1.0 / (czcap_p / (1.0 - czcap_p))) * rk[t]
        :rk_st      => rk[t] = w[t] + lab[t] - k[t]
        :k_st       => k[t] = kp[t - 1] + zcap[t]
        :inv_st     => inve[t] = (1.0 / (1.0 + cbg_p)) * inve[t - 1] + (cbg_p / (1.0 + cbg_p)) * 𝔼[inve[t + 1]] + (1.0 / (cgamma_p^2 * csadjcost_p)) / (1.0 + cbg_p) * pk[t] + qs[t]
        :q_st       => pk[t] + r[t] - 𝔼[pinf[t + 1]] = (1.0 / ((1.0 - hab_p) / (csigma_p * (1.0 + hab_p)))) * b[t] + (crk_p / (crk_p + 1.0 - ctou_p)) * 𝔼[rk[t + 1]] + ((1.0 - ctou_p) / (crk_p + 1.0 - ctou_p)) * 𝔼[pk[t + 1]]
        :c_st       => c[t] = (hab_p / (1.0 + hab_p)) * c[t - 1] + (1.0 / (1.0 + hab_p)) * 𝔼[c[t + 1]] + ((csigma_p - 1.0) * cwhlc_p / (csigma_p * (1.0 + hab_p))) * (lab[t] - 𝔼[lab[t + 1]]) - ((1.0 - hab_p) / (csigma_p * (1.0 + hab_p))) * (r[t] - 𝔼[pinf[t + 1]]) + b[t]
        :res_st     => y[t] = ccy_p * c[t] + ciy_p * inve[t] + g[t] + crkky_p * zcap[t]
        :prod_st    => y[t] = cfc_p * (calfa_p * k[t] + (1.0 - calfa_p) * lab[t] + a[t])
        :nkpc       => pinf[t] = (1.0 / (1.0 + cbg_p * cindp_p)) * (cbg_p * 𝔼[pinf[t + 1]] + cindp_p * pinf[t - 1] + (((1.0 - cprobp_p) * (1.0 - cbg_p * cprobp_p) / cprobp_p) / ((cfc_p - 1.0) * curvp_p + 1.0)) * mc[t]) + spinf[t]
        :wpc        => w[t] = (1.0 / (1.0 + cbg_p)) * w[t - 1] + (cbg_p / (1.0 + cbg_p)) * 𝔼[w[t + 1]] + (cindw_p / (1.0 + cbg_p)) * pinf[t - 1] - ((1.0 + cbg_p * cindw_p) / (1.0 + cbg_p)) * pinf[t] + (cbg_p / (1.0 + cbg_p)) * 𝔼[pinf[t + 1]] + ((1.0 - cprobw_p) * (1.0 - cbg_p * cprobw_p) / ((1.0 + cbg_p) * cprobw_p) * (1.0 / ((clandaw_p - 1.0) * curvw_p + 1.0))) * (csigl_p * lab[t] + (1.0 / (1.0 - hab_p)) * c[t] - (hab_p / (1.0 - hab_p)) * c[t - 1] - w[t]) + sw[t]
        :taylor     => r[t] = crpi_p * (1.0 - crr_p) * pinf[t] + cry_p * (1.0 - crr_p) * (y[t] - yf[t]) + crdy_p * (y[t] - yf[t] - y[t - 1] + yf[t - 1]) + crr_p * r[t - 1] + ms[t]
        :kp_st      => kp[t] = (1.0 - cikbar_p) * kp[t - 1] + cikbar_p * inve[t] + cikbar_p * cgamma_p^2 * csadjcost_p * qs[t]
        :a_proc     => a[t] = crhoa_p * a[t - 1] + ea[t]
        :b_proc     => b[t] = crhob_p * b[t - 1] + eb[t]
        :g_proc     => g[t] = crhog_p * g[t - 1] + eg[t] + cgy_p * ea[t]
        :qs_proc    => qs[t] = crhoqs_p * qs[t - 1] + eqs[t]
        :ms_proc    => ms[t] = crhoms_p * ms[t - 1] + em[t]
        :spinf_proc => spinf[t] = crhopinf_p * spinf[t - 1] + epinf_sh[t] - cmap_p * epinfma[t - 1]
        :epinf_ma   => epinfma[t] = epinf_sh[t]
        :sw_proc    => sw[t] = crhow_p * sw[t - 1] + ew_sh[t] - cmaw_p * ewma[t - 1]
        :ew_ma      => ewma[t] = ew_sh[t]
        :dy_obs     => dy[t] = y[t] - y[t - 1] + ctrend_p
        :dc_obs     => dc[t] = c[t] - c[t - 1] + ctrend_p
        :dinve_obs  => dinve[t] = inve[t] - inve[t - 1] + ctrend_p
        :dw_obs     => dw[t] = w[t] - w[t - 1] + ctrend_p
        :pinf_obs   => pinfobs[t] = pinf[t] + constepinf_p
        :r_obs      => robs[t] = r[t] + conster_p
        :lab_obs    => labobs[t] = lab[t] + constelab_p
    end
end

econ = sw07_econ
sol = solve(sw07_econ; method=:gensys)
spec = sol.spec
endog = spec.endog
exog = spec.exog
vi = Dict(s => i for (i, s) in enumerate(endog))
ei = Dict(s => i for (i, s) in enumerate(exog))
param_values = spec.param_values
n_expect = spec.n_expect

println("\nSW07 v2 @model built: $(length(endog)) endogenous, $(length(exog)) exogenous")
println("Forward-looking variables: $n_expect")
println("is_determined = ", is_determined(sol))
println("is_stable     = ", is_stable(sol))
