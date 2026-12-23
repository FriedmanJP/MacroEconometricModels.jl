# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Per-type `reproduce` methods for randomized estimators (RSER-13 / #786).
# Loaded after every result type so the methods can dispatch.

function _reproduce_or_decline(x, howto::AbstractString)
    m = x.manifest
    m === nothing && return _no_manifest_report(string(nameof(typeof(x))))
    m.seed === nothing && return _no_seed_report(m, howto)
    return m
end

function reproduce(m::SVModel)
    man = _reproduce_or_decline(m, "estimate_sv(y; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    fresh = estimate_sv(m.y;
                        n_draws=m.n_samples,
                        burnin=Int(get(s, "burnin", 1000)),
                        dist=m.dist,
                        leverage=m.leverage,
                        quantiles=m.quantile_levels,
                        seed=man.seed)
    diffs = [_repro_field_diff("h_draws", m.h_draws, fresh.h_draws),
             _repro_field_diff("mu_post", m.mu_post, fresh.mu_post),
             _repro_field_diff("phi_post", m.phi_post, fresh.phi_post),
             _repro_field_diff("sigma_eta_post", m.sigma_eta_post, fresh.sigma_eta_post)]
    return _finalize_repro(diffs, man)
end

function reproduce(post::TVPVARPosterior)
    man = _reproduce_or_decline(post, "estimate_tvpvar(Y, p; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    fresh = estimate_tvpvar(post.Y, post.p;
                            tvp=post.tvp, sv=post.sv,
                            n_draws=Int(get(s, "n_draws", size(post.B_draws, 1))),
                            burnin=Int(get(s, "burnin", get(s, "n_burn", 0))),
                            thin=Int(get(s, "thin", 1)),
                            n_train=Int(get(s, "n_train", post.n_train)),
                            k_Q=get(s, "k_Q", 0.01),
                            k_S=get(s, "k_S", 0.1),
                            k_W=get(s, "k_W", 0.01),
                            varnames=post.varnames,
                            seed=man.seed)
    diffs = [_repro_field_diff("B_draws", post.B_draws, fresh.B_draws),
             _repro_field_diff("H_draws", post.H_draws, fresh.H_draws)]
    return _finalize_repro(diffs, man)
end

function reproduce(model::PVARModel)
    man = _reproduce_or_decline(model, "irf(model, H; ci_method=:bootstrap, seed=N)")
    man isa ReproReport && return man
    model.boot_draws === nothing && return _no_manifest_report("PVARModel (no bootstrap draws)")
    s = man.settings
    fresh = _pvar_bootstrap_irf(model, Int(get(s, "H", size(model.boot_irf, 1) - 1));
                                method=Symbol(get(s, "method", get(s, "irf_type", "oirf"))),
                                n_boot=Int(get(s, "n_boot", get(s, "n_draws", size(model.boot_draws, 1)))),
                                conf_level=get(s, "conf_level", get(s, "ci", DEFAULT_CI_MACRO)),
                                seed=man.seed)
    diffs = [_repro_field_diff("draws", model.boot_draws, fresh.draws),
             _repro_field_diff("irf", model.boot_irf, fresh.irf)]
    return _finalize_repro(diffs, man)
end

function reproduce(ir::ImpulseResponse, model::PVARModel)
    man = _reproduce_or_decline(ir, "irf(model, H; ci_method=:bootstrap, seed=N)")
    man isa ReproReport && return man
    s = man.settings
    H = Int(get(s, "H", ir.horizon - 1))
    fresh = irf(model, H;
                method=Symbol(get(s, "method", get(s, "irf_type", "oirf"))),
                ci_method=:bootstrap,
                n_boot=Int(get(s, "n_boot", get(s, "n_draws", 500))),
                conf_level=get(s, "conf_level", get(s, "ci", DEFAULT_CI_MACRO)),
                seed=man.seed)
    diffs = [_repro_field_diff("values", ir.values, fresh.values),
             _repro_field_diff("ci_lower", ir.ci_lower, fresh.ci_lower),
             _repro_field_diff("ci_upper", ir.ci_upper, fresh.ci_upper)]
    return _finalize_repro(diffs, man)
end

function reproduce(r::DIDResult, pd::PanelData)
    man = _reproduce_or_decline(r, "estimate_did(pd, y, d; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, pd, "PanelData")
    hchk !== nothing && return hchk
    s = man.settings
    covs = get(s, "covariates", String[])
    covs = covs isa AbstractVector ? String[string(c) for c in covs] : String[]
    fresh = estimate_did(pd, Symbol(s["outcome"]), Symbol(s["treatment"]);
                         method=Symbol(get(s, "method", "did_multiplegt")),
                         leads=Int(get(s, "leads", 0)),
                         horizon=Int(get(s, "horizon", 5)),
                         covariates=covs,
                         control_group=Symbol(get(s, "control_group", "never_treated")),
                         cluster=Symbol(get(s, "cluster", "unit")),
                         conf_level=get(s, "conf_level", DEFAULT_CI_MICRO),
                         n_boot=Int(get(s, "n_boot", 200)),
                         base_period=Symbol(get(s, "base_period", "varying")),
                         seed=man.seed)
    diffs = [_repro_field_diff("att", r.att, fresh.att),
             _repro_field_diff("se", r.se, fresh.se)]
    return _finalize_repro(diffs, man)
end

reproduce(::DIDResult) =
    _needs_source_report("DIDResult", "reproduce(res, panel_data)")

function reproduce(fc::MSForecast, m::MSModel)
    man = _reproduce_or_decline(fc, "forecast(ms, h; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, m, "MSModel")
    hchk !== nothing && return hchk
    s = man.settings
    fresh = forecast(m, Int(get(s, "h", fc.horizon));
                     n_sim=Int(get(s, "n_sim", get(s, "reps", fc.reps))),
                     conf_level=get(s, "conf_level", get(s, "level", fc.conf_level)),
                     seed=man.seed)
    diffs = [_repro_field_diff("forecast", fc.forecast, fresh.forecast),
             _repro_field_diff("ci_lower", fc.ci_lower, fresh.ci_lower),
             _repro_field_diff("ci_upper", fc.ci_upper, fresh.ci_upper)]
    return _finalize_repro(diffs, man)
end

function reproduce(fc::MSForecast{T}, m::MSModel, X_new::AbstractMatrix) where {T}
    man = _reproduce_or_decline(fc, "forecast(ms, X_new; seed=N)")
    man isa ReproReport && return man
    Xf = Matrix{T}(X_new)
    hchk = _verify_repro_source_hash(man, (m, Xf), "(MSModel, X_new)")
    hchk !== nothing && return hchk
    s = man.settings
    fresh = forecast(m, Xf;
                     n_sim=Int(get(s, "n_sim", get(s, "reps", fc.reps))),
                     conf_level=get(s, "conf_level", get(s, "level", fc.conf_level)),
                     seed=man.seed)
    diffs = [_repro_field_diff("forecast", fc.forecast, fresh.forecast),
             _repro_field_diff("ci_lower", fc.ci_lower, fresh.ci_lower),
             _repro_field_diff("ci_upper", fc.ci_upper, fresh.ci_upper)]
    return _finalize_repro(diffs, man)
end

reproduce(::MSForecast) =
    _needs_source_report("MSForecast", "reproduce(fc, ms_model) or reproduce(fc, ms_model, X_new)")

function _opp_repro_zw_rw(s::AbstractDict, H::Int, z_wedge, ridge_weights)
    zw = if z_wedge !== nothing
        z_wedge
    elseif haskey(s, "z_wedge_flat") && haskey(s, "z_wedge_n")
        fl = Float64.(s["z_wedge_flat"])
        nz = Int(s["z_wedge_n"])
        [fl[((j - 1) * H + 1):(j * H)] for j in 1:nz]
    else
        nothing
    end
    rw = if ridge_weights !== nothing
        ridge_weights
    elseif haskey(s, "ridge_weights_scalar")
        Float64(s["ridge_weights_scalar"])
    elseif haskey(s, "ridge_weights_vec")
        Float64.(s["ridge_weights_vec"])
    elseif haskey(s, "ridge_weights_flat") && haskey(s, "ridge_weights_dim")
        dm = Int(s["ridge_weights_dim"])
        reshape(Float64.(s["ridge_weights_flat"]), dm, dm)
    else
        nothing
    end
    return zw, rw
end

function reproduce(r::OPPResult, fc::PolicyForecast, ce::PolicyCausalEffects, loss::PolicyLoss;
                   z_wedge=nothing, ridge_weights=nothing)
    man = _reproduce_or_decline(r, "estimate_opp(fc, ce, loss; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, (fc, ce, loss), "(PolicyForecast, PolicyCausalEffects, PolicyLoss)")
    hchk !== nothing && return hchk
    s = man.settings
    lv = get(s, "levels", [0.60, 0.75, 0.90])
    levels = lv isa AbstractVector ? Tuple(Float64.(lv)) : Tuple(lv)
    ip = r.P_base === nothing ? nothing :
         [r.instruments[k] => r.P_base[k] for k in eachindex(r.instruments)]
    zw, rw = _opp_repro_zw_rw(s, r.H, z_wedge, ridge_weights)
    fresh = estimate_opp(fc, ce, loss;
                         instrument_path=ip,
                         z_wedge=zw,
                         ridge=Float64(get(s, "ridge", 0.0)),
                         ridge_weights=rw,
                         n_sim=Int(get(s, "n_sim", 2000)),
                         independent=Bool(get(s, "independent", true)),
                         levels=levels,
                         seed=man.seed)
    diffs = [_repro_field_diff("delta_draws", r.delta_draws, fresh.delta_draws),
             _repro_field_diff("delta", r.delta, fresh.delta)]
    return _finalize_repro(diffs, man)
end

reproduce(::OPPResult) =
    _needs_source_report("OPPResult", "reproduce(res, fc, ce, loss)")

function reproduce(cr::ConstrainedOPPResult, fc::PolicyForecast, ce::PolicyCausalEffects,
                   loss::PolicyLoss, constraints=nothing; z_wedge=nothing)
    man = _reproduce_or_decline(cr, "constrained_opp(fc, ce, loss, constraints; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, (fc, ce, loss), "(PolicyForecast, PolicyCausalEffects, PolicyLoss)")
    hchk !== nothing && return hchk
    s = man.settings
    lv = get(s, "levels", [0.60, 0.75, 0.90])
    levels = lv isa AbstractVector ? Tuple(Float64.(lv)) : Tuple(lv)
    r = cr.result
    ip = r.P_base === nothing ?
         throw(ArgumentError("reproduce(::ConstrainedOPPResult) requires P_base on cr.result")) :
         [r.instruments[k] => r.P_base[k] for k in eachindex(r.instruments)]
    cons_use = if constraints !== nothing
        constraints
    elseif haskey(s, "floor_instruments")
        fi = s["floor_instruments"]
        fv = s["floor_values"]
        h1 = s["floor_h_first"]
        h2 = s["floor_h_last"]
        OPPConstraint[PathFloorConstraint(Symbol(fi[i]), Float64(fv[i]), Int(h1[i]):Int(h2[i]))
                      for i in eachindex(fi)]
    else
        throw(ArgumentError(
            "reproduce(::ConstrainedOPPResult) requires `constraints` argument when custom FunctionConstraint objects were used"))
    end
    zw, _ = _opp_repro_zw_rw(s, r.H, z_wedge, nothing)
    d0 = haskey(s, "delta0") ? Float64.(s["delta0"]) : nothing
    fresh = constrained_opp(fc, ce, loss, cons_use;
                            instrument_path=ip,
                            z_wedge=zw,
                            method=Symbol(get(s, "method", "auto")),
                            delta0=d0,
                            multistart=Int(get(s, "multistart", 8)),
                            n_sim=Int(get(s, "n_sim", 0)),
                            independent=Bool(get(s, "independent", true)),
                            levels=levels,
                            seed=man.seed)
    diffs = [_repro_field_diff("delta", cr.result.delta, fresh.result.delta),
             _repro_field_diff("kkt_residual", cr.kkt_residual, fresh.kkt_residual)]
    if cr.result.delta_draws !== nothing && fresh.result.delta_draws !== nothing
        push!(diffs, _repro_field_diff("delta_draws", cr.result.delta_draws, fresh.result.delta_draws))
    end
    return _finalize_repro(diffs, man)
end

reproduce(::ConstrainedOPPResult) =
    _needs_source_report("ConstrainedOPPResult", "reproduce(res, fc, ce, loss[, constraints])")

function reproduce(post::MFVARPosterior)
    man = _reproduce_or_decline(post, "estimate_mfvar(data, p; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    hyper_kw = if haskey(s, "hyper_tau")
        MinnesotaHyperparameters(;
            tau=Float64(s["hyper_tau"]),
            decay=Float64(get(s, "hyper_decay", 0.5)),
            lambda=Float64(get(s, "hyper_lambda", 5.0)),
            mu=Float64(get(s, "hyper_mu", 2.0)),
            omega=Float64(get(s, "hyper_omega", 1.0)),
        )
    else
        nothing
    end
    fresh = estimate_mfvar(post.data, post.p;
                           low_freq=post.low_freq, freq_ratio=post.freq_ratio,
                           aggregation=length(post.aggregation) == 1 ? post.aggregation[1] : post.aggregation,
                           n_draws=Int(get(s, "n_draws", size(post.B_draws, 1))),
                           burnin=Int(get(s, "burnin", get(s, "n_burn", 0))),
                           prior=Symbol(get(s, "prior", "minnesota")),
                           hyper=hyper_kw,
                           varnames=post.varnames, seed=man.seed)
    diffs = [_repro_field_diff("B_draws", post.B_draws, fresh.B_draws),
             _repro_field_diff("Sigma_draws", post.Sigma_draws, fresh.Sigma_draws)]
    return _finalize_repro(diffs, man)
end

function reproduce(fc::STARForecast, m::STARModel)
    man = _reproduce_or_decline(fc, "forecast(star, h; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, m, "STARModel")
    hchk !== nothing && return hchk
    s = man.settings
    fresh = forecast(m, Int(get(s, "h", fc.horizon));
                     n_sim=Int(get(s, "n_sim", get(s, "reps", fc.reps))),
                     conf_level=get(s, "conf_level", get(s, "level", fc.conf_level)), seed=man.seed)
    diffs = [_repro_field_diff("forecast", fc.forecast, fresh.forecast),
             _repro_field_diff("ci_lower", fc.ci_lower, fresh.ci_lower),
             _repro_field_diff("ci_upper", fc.ci_upper, fresh.ci_upper)]
    return _finalize_repro(diffs, man)
end

reproduce(::STARForecast) =
    _needs_source_report("STARForecast", "reproduce(fc, star_model)")

function reproduce(fc::ThresholdForecast, m::ThresholdModel)
    man = _reproduce_or_decline(fc, "forecast(setar, h; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, m, "ThresholdModel")
    hchk !== nothing && return hchk
    s = man.settings
    fresh = forecast(m, Int(get(s, "h", fc.horizon));
                     n_sim=Int(get(s, "n_sim", get(s, "reps", fc.reps))),
                     conf_level=get(s, "conf_level", get(s, "level", fc.conf_level)), seed=man.seed)
    diffs = [_repro_field_diff("forecast", fc.forecast, fresh.forecast),
             _repro_field_diff("ci_lower", fc.ci_lower, fresh.ci_lower),
             _repro_field_diff("ci_upper", fc.ci_upper, fresh.ci_upper)]
    return _finalize_repro(diffs, man)
end

reproduce(::ThresholdForecast) =
    _needs_source_report("ThresholdForecast", "reproduce(fc, threshold_model)")

function reproduce(t::HansenLinearityTest{T}, y::AbstractVector, X::AbstractMatrix, q::AbstractVector) where {T}
    man = _reproduce_or_decline(t, "test_hansen_linearity(y, X, q; seed=N)")
    man isa ReproReport && return man
    yv = Vector{T}(y)
    Xm = Matrix{T}(X)
    qv = Vector{T}(q)
    hchk = _verify_repro_source_hash(man, (yv, Xm, qv), "(y, X, q)")
    hchk !== nothing && return hchk
    s = man.settings
    fresh = test_hansen_linearity(yv, Xm, qv;
                                  trim=get(s, "trim", t.trim),
                                  n_boot=Int(get(s, "n_boot", get(s, "reps", t.reps))), seed=man.seed)
    diffs = [_repro_field_diff("sup_lm", t.sup_lm, fresh.sup_lm),
             _repro_field_diff("pvalue_lm", t.pvalue_lm, fresh.pvalue_lm)]
    return _finalize_repro(diffs, man)
end

reproduce(::HansenLinearityTest) =
    _needs_source_report("HansenLinearityTest", "reproduce(test, y, X, q)")

function reproduce(sim::BayesianDSGESimulation, post::BayesianDSGE)
    man = _reproduce_or_decline(sim, "simulate(post, T_periods; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, post, "BayesianDSGE")
    hchk !== nothing && return hchk
    s = man.settings
    q_raw = get(s, "quantiles", sim.quantile_levels)
    qs = Float64[Float64(q) for q in q_raw]
    skw = _nt_from_settings(get(s, "solver_kwargs", Dict{String,Any}()))
    fresh = simulate(post, Int(get(s, "T_periods", sim.T_periods));
                     n_draws=Int(get(s, "n_draws", size(sim.all_paths, 1))),
                     quantiles=qs,
                     solver=Symbol(get(s, "solver", "gensys")),
                     solver_kwargs=skw,
                     seed=man.seed)
    diffs = [_repro_field_diff("all_paths", sim.all_paths, fresh.all_paths),
             _repro_field_diff("point_estimate", sim.point_estimate, fresh.point_estimate),
             _repro_field_diff("quantiles", sim.quantiles, fresh.quantiles)]
    return _finalize_repro(diffs, man)
end

reproduce(::BayesianDSGESimulation) =
    _needs_source_report("BayesianDSGESimulation", "reproduce(sim, post)")

function reproduce(b::WildClusterBootstrap)
    man = _reproduce_or_decline(b, "wild_cluster_bootstrap(model, coef; seed=N)")
    man isa ReproReport && return man
    return _needs_source_report("WildClusterBootstrap",
        "wild_cluster_bootstrap(model, coefficient; seed=N) (source regression is not retained)")
end

function reproduce(post::BayesianFAVARPosterior)
    man = _reproduce_or_decline(post, "estimate_favar(X, Y_key, r, p; method=:bayesian, seed=N)")
    man isa ReproReport && return man
    s = man.settings
    Y_key = post.data[:, (post.n_factors + 1):end]
    fresh = estimate_favar(post.X_panel, Y_key, post.n_factors, post.p;
                           method=:bayesian,
                           panel_varnames=post.panel_varnames,
                           n_draws=Int(get(s, "n_draws", size(post.B_draws, 1))),
                           burnin=Int(get(s, "burnin", 1000)),
                           seed=man.seed)
    diffs = [_repro_field_diff("B_draws", post.B_draws, fresh.B_draws),
             _repro_field_diff("Sigma_draws", post.Sigma_draws, fresh.Sigma_draws),
             _repro_field_diff("factor_draws", post.factor_draws, fresh.factor_draws)]
    return _finalize_repro(diffs, man)
end

function reproduce(m::StructuralDFM;
                   sign_check=nothing, sign_restrictions=nothing,
                   narrative_check=nothing, restrictions=nothing,
                   transition_var=nothing, regime_indicator=nothing)
    man = _reproduce_or_decline(m, "estimate_structural_dfm(gdfm; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    id = m.identification
    if id === :sign && sign_check === nothing && sign_restrictions === nothing
        return _needs_callable_report("StructuralDFM (identification=:sign)",
            "reproduce(m; sign_check=...) or reproduce(m; sign_restrictions=...)")
    elseif id === :narrative && (sign_check === nothing || narrative_check === nothing)
        return _needs_callable_report("StructuralDFM (identification=:narrative)",
            "reproduce(m; sign_check=..., narrative_check=...)")
    elseif id in (:arias, :uhlig) && restrictions === nothing && sign_restrictions === nothing
        return _needs_callable_report("StructuralDFM (identification=:$id)",
            "reproduce(m; restrictions=...)")
    elseif id === :smooth_transition && transition_var === nothing
        return _needs_callable_report("StructuralDFM (identification=:smooth_transition)",
            "reproduce(m; transition_var=...)")
    elseif id === :external_volatility && regime_indicator === nothing
        return _needs_callable_report("StructuralDFM (identification=:external_volatility)",
            "reproduce(m; regime_indicator=...)")
    elseif id === :proxy && m.instrument === nothing
        return _needs_callable_report("StructuralDFM (identification=:proxy)",
            "estimate_structural_dfm(m.gdfm; identification=:proxy, instrument=..., seed=N)")
    end

    p_raw = get(s, "p", m.p_var)
    p_kw = p_raw isa AbstractString ? Symbol(p_raw) : Int(p_raw)
    p_max_raw = get(s, "p_max", nothing)
    p_max_kw = p_max_raw === nothing ? nothing : Int(p_max_raw)
    ord_raw = get(s, "order", nothing)
    ord_kw = ord_raw === nothing ? nothing : Int[Int(x) for x in ord_raw]
    tv_raw = get(s, "target_vars", nothing)
    tv_kw = tv_raw === nothing ? nothing : Int[Int(x) for x in tv_raw]
    norm_kw = (haskey(s, "normalize_var") && haskey(s, "normalize_val")) ?
        (s["normalize_var"], Float64(s["normalize_val"])) : nothing
    id_kw_pairs = Pair{Symbol,Any}[]
    if id === :max_share
        haskey(s, "max_share_horizons") && push!(id_kw_pairs, :horizons => Int[Int(x) for x in s["max_share_horizons"]])
        if haskey(s, "max_share_band")
            b_v = s["max_share_band"]
            push!(id_kw_pairs, :band => (Float64(b_v[1]), Float64(b_v[2])))
        end
        haskey(s, "max_share_cumulative") && push!(id_kw_pairs, :cumulative => Bool(s["max_share_cumulative"]))
        haskey(s, "max_share_n_shocks") && push!(id_kw_pairs, :n_shocks => Int(s["max_share_n_shocks"]))
    end
    id_kw = NamedTuple(id_kw_pairs)
    tgt_kw = get(s, "max_share_target", nothing)

    fresh = estimate_structural_dfm(
        m.gdfm;
        identification=id,
        p=p_kw,
        p_max=p_max_kw,
        check_stability=Bool(get(s, "check_stability", true)),
        H=Int(get(s, "H", size(m.structural_irf, 1))),
        r=m.r,
        method=m.method,
        n_perm=Int(get(s, "n_perm", 30)),
        order=ord_kw,
        units=m.units,
        sign_check=sign_check,
        sign_restrictions=sign_restrictions,
        restriction_space=Symbol(get(s, "restriction_space", "panel")),
        store_all=Bool(get(s, "store_all", m.identified_set !== nothing)),
        max_draws=Int(get(s, "max_draws", 1000)),
        narrative_check=narrative_check,
        target_vars=tv_kw,
        target=tgt_kw,
        restrictions=restrictions,
        transition_var=transition_var,
        regime_indicator=regime_indicator,
        varnames=m.varnames,
        shock_names=m.shock_names,
        standardize=Bool(get(s, "standardized", m.gdfm.standardized)),
        instrument=m.instrument,
        normalize=norm_kw,
        id_kwargs=id_kw,
        seed=man.seed,
    )
    diffs = [_repro_field_diff("B0", m.B0, fresh.B0),
             _repro_field_diff("Q", m.Q, fresh.Q),
             _repro_field_diff("structural_irf", m.structural_irf, fresh.structural_irf)]
    return _finalize_repro(diffs, man)
end

function reproduce(::SMMModel)
    _needs_source_report("SMMModel", "estimate_smm(simulator, moments, theta0, data; seed=N)")
end

function reproduce(m::QuantileRegModel)
    man = _reproduce_or_decline(m, "estimate_qreg(y, X, taus; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    cl = Float64(get(s, "conf_level", 1 - Float64(m.alpha)))
    mi_raw = get(s, "max_iter", nothing)
    mi = mi_raw === nothing ? nothing : Int(mi_raw)
    fresh = estimate_qreg(m.y, m.X, m.taus;
                          cov_type=m.se_type,
                          solver=Symbol(get(s, "solver", "ipm")),
                          varnames=m.varnames,
                          n_boot=Int(get(s, "n_boot", 500)),
                          conf_level=cl,
                          max_iter=mi,
                          seed=man.seed)
    diffs = [_repro_field_diff("beta", m.beta, fresh.beta),
             _repro_field_diff("stderr", m.stderr, fresh.stderr),
             _repro_field_diff("objective", m.objective, fresh.objective)]
    return _finalize_repro(diffs, man)
end

function reproduce(m::RobustRegModel)
    man = _reproduce_or_decline(m, "estimate_robust(y, X; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    fresh = estimate_robust(m.y, m.X;
                            psi=m.psi,
                            method=m.method,
                            k=m.tuning,
                            max_iter=Int(get(s, "max_iter", get(s, "maxiter", 50))),
                            tol=Float64(get(s, "tol", 1e-6)),
                            scale_update=Symbol(get(s, "scale_update", "mad")),
                            n_resample=Int(get(s, "n_resample", 500)),
                            varnames=m.varnames,
                            depvar=m.depvar,
                            seed=man.seed)
    diffs = [_repro_field_diff("beta", m.beta, fresh.beta),
             _repro_field_diff("scale", [m.scale], [fresh.scale]),
             _repro_field_diff("vcov_mat", m.vcov_mat, fresh.vcov_mat)]
    return _finalize_repro(diffs, man)
end

function reproduce(m::ThresholdModel)
    man = _reproduce_or_decline(m, "estimate_threshold(y, X, q; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    fresh = estimate_threshold(m.y, m.X, m.q;
                               trim=m.trim,
                               linearity=(m.linearity !== nothing),
                               n_boot=Int(get(s, "n_boot", get(s, "reps", 1000))),
                               conf_level=m.gamma_ci_level,
                               het=Bool(get(s, "het", false)),
                               xnames=m.xnames,
                               qname=m.qname,
                               p=m.p,
                               d=m.d,
                               is_setar=m.is_setar,
                               seed=man.seed)
    diffs = [_repro_field_diff("gamma", [m.gamma], [fresh.gamma]),
             _repro_field_diff("beta1", m.beta1, fresh.beta1),
             _repro_field_diff("beta2", m.beta2, fresh.beta2)]
    if m.linearity !== nothing && fresh.linearity !== nothing
        push!(diffs, _repro_field_diff("linearity.pvalue_lm",
                                       [m.linearity.pvalue_lm], [fresh.linearity.pvalue_lm]))
    end
    return _finalize_repro(diffs, man)
end

function reproduce(m::STARModel{T}) where {T}
    s = m.manifest === nothing ? Dict{String,Any}() : m.manifest.settings
    y_full = vcat(m.z[1, 2:end][end:-1:1], m.y)
    s_arg = if m.sname == "y[t-$(m.d)]" && m.d <= m.p
        nothing
    else
        vcat(zeros(T, m.p), m.s)
    end
    ttype = Symbol(get(s, "type", String(m.trans_type)))
    fresh = estimate_star(y_full, m.p;
                          s=s_arg,
                          d=m.d,
                          type=ttype,
                          n_gamma=Int(get(s, "n_gamma", 15)),
                          n_c=Int(get(s, "n_c", 15)),
                          max_iter=Int(get(s, "max_iter", 1000)))
    diffs = [_repro_field_diff("phi1", m.phi1, fresh.phi1),
             _repro_field_diff("phi2", m.phi2, fresh.phi2),
             _repro_field_diff("gamma", [m.gamma], [fresh.gamma]),
             _repro_field_diff("c", m.c, fresh.c)]
    matched = all(d.matched for d in diffs)
    tc = Threads.nthreads()
    note = matched ?
        "STARModel is a deterministic NLS estimator; re-estimated via estimate_star(...) and matched bit-for-bit." :
        "STARModel is a deterministic NLS estimator, but re-estimation via estimate_star(...) differed (code or dependency version may have changed)."
    return ReproReport(matched, diffs, nothing, tc, tc, note)
end

function reproduce(slp::StructuralLP;
                   check_func=nothing, narrative_check=nothing,
                   transition_var=nothing, regime_indicator=nothing)
    man = _reproduce_or_decline(slp, "estimate_structural_lp(Y, H; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    meth = slp.method
    if meth === :sign && check_func === nothing
        return _needs_callable_report("StructuralLP (method=:sign)",
            "reproduce(slp; check_func=...)")
    elseif meth === :narrative && (check_func === nothing || narrative_check === nothing)
        return _needs_callable_report("StructuralLP (method=:narrative)",
            "reproduce(slp; check_func=..., narrative_check=...)")
    elseif meth === :smooth_transition && transition_var === nothing
        return _needs_callable_report("StructuralLP (method=:smooth_transition)",
            "reproduce(slp; transition_var=...)")
    elseif meth === :external_volatility && regime_indicator === nothing
        return _needs_callable_report("StructuralLP (method=:external_volatility)",
            "reproduce(slp; regime_indicator=...)")
    end
    cl = Float64(get(s, "conf_level", DEFAULT_CI_MACRO))
    fresh = estimate_structural_lp(
        slp.var_model.Y, slp.irf.horizon - 1;
        method=meth,
        lags=slp.lags,
        var_lags=slp.var_model.p,
        cov_type=slp.cov_type,
        conf_level=cl,
        ci_method=Symbol(get(s, "ci_method", String(slp.irf.ci_type))),
        n_boot=Int(get(s, "n_boot", max(slp.n_requested, 200))),
        check_func=check_func,
        narrative_check=narrative_check,
        max_draws=Int(get(s, "max_draws", 1000)),
        transition_var=transition_var,
        regime_indicator=regime_indicator,
        varnames=slp.var_model.varnames,
        shock_names=slp.irf.shocks,
        seed=man.seed,
    )
    diffs = [_repro_field_diff("irf.values", slp.irf.values, fresh.irf.values),
             _repro_field_diff("irf.ci_lower", slp.irf.ci_lower, fresh.irf.ci_lower),
             _repro_field_diff("irf.ci_upper", slp.irf.ci_upper, fresh.irf.ci_upper),
             _repro_field_diff("se", slp.se, fresh.se)]
    return _finalize_repro(diffs, man)
end

function reproduce(::ConditionalForecast)
    _needs_source_report("ConditionalForecast", "conditional_forecast(model, conditions, h; seed=N)")
end

function reproduce(::BayesianHistoricalDecomposition)
    _needs_source_report("BayesianHistoricalDecomposition",
        "historical_decomposition(post; seed=N)")
end

function reproduce(::OPPSequence)
    _needs_source_report("OPPSequence", "opp_sequence(forecasts, ce, loss; seed=N)")
end

function reproduce(ce::PolicyCausalEffects, source)
    man = _reproduce_or_decline(ce, "policy_causal_effects(source, ...; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, (source,), "(source,)")
    hchk !== nothing && return hchk
    s = man.settings
    H = Int(s["H"])
    norm_sym = Symbol(get(s, "normalize", "none"))
    nd = Int(get(s, "n_draws", 500))
    os = s["outcome_syms"]; oi = s["outcome_idx"]
    is = s["instrument_syms"]; ii = s["instrument_idx"]
    outcomes = Pair{Symbol,Int}[Symbol(os[i]) => Int(oi[i]) for i in eachindex(os)]
    instruments = Pair{Symbol,Int}[Symbol(is[i]) => Int(ii[i]) for i in eachindex(is)]
    shocks = Int.(s["shock_idx"])
    fresh = if source isa Union{AriasSVARResult,BayesianSetIdentifiedSVAR,StructuralLP}
        policy_causal_effects(source, shocks, outcomes, instruments;
                              H=H, normalize=norm_sym, n_draws=nd, seed=man.seed)
    elseif source isa StateLPModel
        reg = Symbol(get(s, "regime", "expansion"))
        policy_causal_effects(source, outcomes, instruments;
                              regime=reg, H=H, normalize=norm_sym, n_draws=nd, seed=man.seed)
    else
        policy_causal_effects(source, outcomes, instruments;
                              H=H, normalize=norm_sym, n_draws=nd, seed=man.seed)
    end
    diffs = [_repro_field_diff("Theta_x", ce.Theta_x, fresh.Theta_x)]
    if ce.Theta_x_draws !== nothing && fresh.Theta_x_draws !== nothing
        push!(diffs, _repro_field_diff("Theta_x_draws", ce.Theta_x_draws, fresh.Theta_x_draws))
    end
    return _finalize_repro(diffs, man)
end

function reproduce(ce::PolicyCausalEffects,
                   members::AbstractVector{<:ModelBankMember},
                   probs::AbstractVector{<:Real})
    man = _reproduce_or_decline(ce, "model_average(members, probs; seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, (members, probs), "(members, probs)")
    hchk !== nothing && return hchk
    s = man.settings
    sub_raw = get(s, "subset", nothing)
    sub = sub_raw === nothing ? nothing : Int.(sub_raw)
    fresh = model_average(members, probs;
                          n_pool=Int(get(s, "n_pool", 1000)),
                          subset=sub,
                          seed=man.seed)
    diffs = [_repro_field_diff("Theta_x", ce.Theta_x, fresh.Theta_x)]
    if ce.Theta_x_draws !== nothing && fresh.Theta_x_draws !== nothing
        push!(diffs, _repro_field_diff("Theta_x_draws", ce.Theta_x_draws, fresh.Theta_x_draws))
    end
    return _finalize_repro(diffs, man)
end

function reproduce(::PolicyCausalEffects)
    _needs_source_report("PolicyCausalEffects", "reproduce(ce, source) or reproduce(ce, members, probs)")
end

function reproduce(::PolicyForecast)
    _needs_source_report("PolicyForecast", "policy_forecast(...; seed=N)")
end

function reproduce(::SpanningDiagnostic)
    _needs_source_report("SpanningDiagnostic", "spanning_diagnostic(...; seed=N)")
end

function reproduce(::ModelBankMember)
    _needs_source_report("ModelBankMember", "estimate_irf_matching(...; seed=N)")
end

function reproduce(::NARDLMultipliers)
    _needs_source_report("NARDLMultipliers", "dynamic_multipliers(m, H; seed=N)")
end

function reproduce(m::QuantileFactorModel)
    man = _reproduce_or_decline(m, "estimate_qfm(X, r, tau; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    bw_raw = get(s, "bandwidth", "auto")
    bw = bw_raw isa AbstractString ? Symbol(bw_raw) : Float64(bw_raw)
    hbw_raw = get(s, "hac_bandwidth", "auto")
    hbw = hbw_raw isa AbstractString ? Symbol(hbw_raw) : Float64(hbw_raw)
    fresh = estimate_qfm(m.X, m.r, m.tau;
                         standardize=m.standardized,
                         robust_scale=Bool(get(s, "robust_scale", true)),
                         init=Symbol(get(s, "init", "pca")),
                         n_starts=Int(get(s, "n_starts", 3)),
                         max_iter=Int(get(s, "max_iter", 200)),
                         tol=Float64(get(s, "tol", 1e-7)),
                         threaded=Bool(get(s, "threaded", true)),
                         varnames=m.varnames,
                         method=m.method,
                         bandwidth=bw,
                         kernel=Symbol(get(s, "kernel", "gaussian")),
                         cov_type=Symbol(get(s, "cov_type", get(s, "se", "none"))),
                         hac_bandwidth=hbw,
                         n_boot=Int(get(s, "n_boot", 200)),
                         seed=man.seed)
    diffs = [_repro_field_diff("factors", m.factors, fresh.factors),
             _repro_field_diff("loadings", m.loadings, fresh.loadings),
             _repro_field_diff("objective", [m.objective], [fresh.objective])]
    return _finalize_repro(diffs, man)
end

function reproduce(m::FHLZModel{T}, X_raw::AbstractMatrix) where {T}
    man = _reproduce_or_decline(m, "estimate_gdfm_fhlz(X, q; seed=N)")
    man isa ReproReport && return man
    Xm = Matrix{T}(X_raw)
    if man.data_sha256 !== nothing
        hchk = _verify_repro_source_hash(man, Xm, "Matrix")
        hchk !== nothing && return hchk
    end
    s = man.settings
    fresh = estimate_gdfm_fhlz(Xm, m.q;
                               bandwidth=m.bandwidth,
                               kernel=m.kernel,
                               p_max=Int(get(s, "p_max", 5)),
                               lag_criterion=Symbol(get(s, "lag_criterion", "bic")),
                               n_perm=m.n_perm,
                               irf_horizon=Int(get(s, "irf_horizon", size(m.impulse_filters, 1))),
                               standardize=m.standardized,
                               threaded=Bool(get(s, "threaded", true)),
                               varnames=m.varnames,
                               allow_missing=Bool(get(s, "allow_missing", false)),
                               em_max_iter=Int(get(s, "em_max_iter", 50)),
                               em_tol=Float64(get(s, "em_tol", 1e-4)),
                               seed=man.seed)
    diffs = [_repro_field_diff("X", m.X, fresh.X),
             _repro_field_diff("common_component", m.common_component, fresh.common_component),
             _repro_field_diff("innovations", m.innovations, fresh.innovations),
             _repro_field_diff("impulse_filters", m.impulse_filters, fresh.impulse_filters)]
    return _finalize_repro(diffs, man)
end

function reproduce(m::FHLZModel)
    man = _reproduce_or_decline(m, "estimate_gdfm_fhlz(X, q; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    if Bool(get(s, "has_missing", false))
        return _needs_source_report(
            "FHLZModel (estimated with allow_missing=true; m.X stores the EM-imputed panel)",
            "reproduce(m, X_raw)")
    end
    fresh = estimate_gdfm_fhlz(m.X, m.q;
                               bandwidth=m.bandwidth,
                               kernel=m.kernel,
                               p_max=Int(get(s, "p_max", 5)),
                               lag_criterion=Symbol(get(s, "lag_criterion", "bic")),
                               n_perm=m.n_perm,
                               irf_horizon=Int(get(s, "irf_horizon", size(m.impulse_filters, 1))),
                               standardize=m.standardized,
                               threaded=Bool(get(s, "threaded", true)),
                               varnames=m.varnames,
                               allow_missing=Bool(get(s, "allow_missing", false)),
                               em_max_iter=Int(get(s, "em_max_iter", 50)),
                               em_tol=Float64(get(s, "em_tol", 1e-4)),
                               seed=man.seed)
    diffs = [_repro_field_diff("common_component", m.common_component, fresh.common_component),
             _repro_field_diff("innovations", m.innovations, fresh.innovations),
             _repro_field_diff("impulse_filters", m.impulse_filters, fresh.impulse_filters)]
    return _finalize_repro(diffs, man)
end

function reproduce(r::LMSSVARResult)
    man = _reproduce_or_decline(r, "estimate_lms_svar(model; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    d_raw = get(s, "input_distributions", get(s, "distributions", String.(r.distributions)))
    dists_kw = Symbol[Symbol(x) for x in d_raw]
    tol_raw = get(s, "tol", nothing)
    tol_kw = tol_raw === nothing ? nothing : Float64(tol_raw)
    fresh = estimate_lms_svar(r.var_ols;
                              distributions=dists_kw,
                              method=r.method,
                              cov_type=r.se_type,
                              n_starts=Int(get(s, "n_starts", 5)),
                              max_iter=Int(get(s, "max_iter", 500)),
                              tol=tol_kw,
                              shock_names=r.shock_names,
                              seed=man.seed)
    diffs = [_repro_field_diff("B0", r.B0, fresh.B0),
             _repro_field_diff("theta", r.theta, fresh.theta),
             _repro_field_diff("loglik", [r.loglik], [fresh.loglik])]
    return _finalize_repro(diffs, man)
end

function reproduce(m::RILogitModel)
    s = m.manifest === nothing ? Dict{String,Any}() : m.manifest.settings
    tol_kw = Float64(get(s, "tol", 1e-10))
    mi_kw = Int(get(s, "max_iter", max(400, m.iterations)))
    fresh = estimate_ri_logit(
        m.choices, m.menu_attributes, m.env_id;
        state_id=m.state_id, priors=m.priors,
        base_payoff=m.base_payoff, normalize=m.normalize,
        cov_type=m.cov_type, varnames=m.varnames,
        tol=tol_kw, max_iter=mi_kw,
    )
    diffs = [
        _repro_field_diff("beta", m.beta, fresh.beta),
        _repro_field_diff("omega", m.omega, fresh.omega),
        _repro_field_diff("loglik", m.loglik, fresh.loglik),
    ]
    matched = all(d.matched for d in diffs)
    tc = Threads.nthreads()
    note = matched ?
        "RILogitModel is a deterministic MLE estimator; re-estimated via estimate_ri_logit(choices, menu_attributes, env_id; ...) and matched bit-for-bit." :
        "RILogitModel is a deterministic MLE estimator, but re-estimation via estimate_ri_logit(...) differed (code or dependency version may have changed)."
    return ReproReport(matched, diffs, nothing, tc, tc, note)
end

function reproduce(::SVARHypothesisTest)
    _needs_source_report("SVARHypothesisTest", "test_svar_hypothesis(res, hyp; seed=N)")
end

# --- Wave-4 v1.1.0 (#887, #888, #896, #904, #920) ---
const _QFM_SYMBOL_KWS = (:init, :method, :kernel, :cov_type, :se, :criterion)

function _restore_qfm_kwargs(raw::AbstractDict)
    out = Pair{Symbol,Any}[]
    for (k_str, v) in raw
        ks = Symbol(k_str)
        if ks in _QFM_SYMBOL_KWS && v isa AbstractString
            push!(out, ks => Symbol(v))
        elseif (ks === :bandwidth || ks === :hac_bandwidth)
            push!(out, ks => (v isa AbstractString ? Symbol(v) : Float64(v)))
        else
            push!(out, ks => v)
        end
    end
    return NamedTuple(out)
end

function reproduce(g::QuantileFactorGrid)
    man = _reproduce_or_decline(g, "estimate_qfm(X, r_spec, taus; seed=N)")
    man isa ReproReport && return man
    isempty(g.models) && return _no_manifest_report("QuantileFactorGrid (empty models)")
    s = man.settings
    X = g.models[1].X
    r_raw = get(s, "r_spec", g.r_by_tau)
    r_spec = if r_raw isa AbstractString
        Symbol(r_raw)
    elseif r_raw isa Integer
        Int(r_raw)
    else
        Int[Int(x) for x in r_raw]
    end
    fwd_raw = get(s, "fwd_kwargs", Dict{String,Any}())
    fwd_nt = fwd_raw isa AbstractDict ? _restore_qfm_kwargs(fwd_raw) : NamedTuple()
    fresh = estimate_qfm(X, r_spec, g.taus;
                         varnames=g.varnames,
                         threaded=Bool(get(s, "threaded", true)),
                         seed=man.seed,
                         fwd_nt...)
    diffs = ReproFieldDiff[_repro_field_diff("r_by_tau", g.r_by_tau, fresh.r_by_tau)]
    for j in eachindex(g.models)
        push!(diffs, _repro_field_diff("models[$j].factors", g.models[j].factors, fresh.models[j].factors))
        push!(diffs, _repro_field_diff("models[$j].loadings", g.models[j].loadings, fresh.models[j].loadings))
        push!(diffs, _repro_field_diff("models[$j].objective", [g.models[j].objective], [fresh.models[j].objective]))
    end
    return _finalize_repro(diffs, man)
end

function reproduce(::QFMLoadingConstancyTest)
    _needs_source_report("QFMLoadingConstancyTest", "test_qfm_loading_constancy(grid, tau1, tau2; seed=N)")
end

function reproduce(::QuantileFactorPanelModel)
    _needs_source_report("QuantileFactorPanelModel", "estimate_panel_qfm(pd, y, x; seed=N)")
end

function reproduce(m::CointegratedGDFM; sign_check=nothing, instrument=nothing)
    man = _reproduce_or_decline(m, "estimate_gdfm_i1(X, q; seed=N)")
    man isa ReproReport && return man
    if m.identification === :sign && sign_check === nothing
        return _needs_callable_report("CointegratedGDFM (identification=:sign)",
            "reproduce(m; sign_check=...)")
    elseif m.identification === :proxy && instrument === nothing
        return _needs_callable_report("CointegratedGDFM (identification=:proxy)",
            "reproduce(m; instrument=...)")
    end
    s = man.settings
    ord_raw = get(s, "order", nothing)
    ord_kw = ord_raw === nothing ? nothing : Int[Int(x) for x in ord_raw]
    tv_raw = get(s, "target_vars", nothing)
    tv_kw = tv_raw === nothing ? nothing :
        (all(x -> x isa Integer, tv_raw) ? Int[Int(x) for x in tv_raw] : String[string(x) for x in tv_raw])
    norm_kw = (haskey(s, "normalize_var") && haskey(s, "normalize_val")) ?
        (s["normalize_var"], Float64(s["normalize_val"])) : nothing
    fresh = estimate_gdfm_i1(m.X, m.q;
                             p_max=Int(get(s, "p_max", 4)),
                             n_perm=m.n_perm,
                             bandwidth=m.bandwidth,
                             kernel=m.kernel,
                             trend=m.trend,
                             irf_horizon=m.irf_horizon,
                             identification=m.identification,
                             n_permanent=m.n_permanent,
                             order=ord_kw,
                             target_vars=tv_kw,
                             sign_check=sign_check,
                             instrument=instrument,
                             normalize=norm_kw,
                             max_draws=Int(get(s, "max_draws", 1000)),
                             lag_criterion=Symbol(get(s, "lag_criterion", "bic")),
                             standardize=Bool(get(s, "standardize", true)),
                             threaded=Bool(get(s, "threaded", true)),
                             varnames=m.varnames,
                             shock_names=m.shock_names,
                             seed=man.seed)
    diffs = [_repro_field_diff("common_levels", m.common_levels, fresh.common_levels),
             _repro_field_diff("irf_matrices", m.irf_matrices, fresh.irf_matrices),
             _repro_field_diff("B0", m.B0, fresh.B0)]
    return _finalize_repro(diffs, man)
end

function reproduce(r::LanneLuotoGMMResult)
    man = _reproduce_or_decline(r, "estimate_lanne_luoto_gmm(model; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    bw_raw = get(s, "bandwidth", "auto")
    bw_kw = bw_raw isa AbstractString ? Symbol(bw_raw) : Int(bw_raw)
    ms_kw = Symbol(get(s, "moment_selection", r.selection === nothing ? "none" : String(r.selection.method)))
    ap_kw = r.selection === nothing ? r.asym_pairs : :auto
    sp_kw = r.selection === nothing ? r.sym_pairs : :auto
    fresh = estimate_lanne_luoto_gmm(r.var_ols;
                                     form=r.form,
                                     weighting=r.weighting,
                                     asym_pairs=ap_kw,
                                     sym_pairs=sp_kw,
                                     moment_selection=ms_kw,
                                     kernel=r.kernel,
                                     bandwidth=bw_kw,
                                     max_iter=Int(get(s, "max_iter", 100)),
                                     tol=Float64(get(s, "tol", 1e-7)),
                                     n_starts=Int(get(s, "n_starts", 5)),
                                     shock_names=r.shock_names,
                                     seed=man.seed)
    diffs = [_repro_field_diff("B0", r.B0, fresh.B0),
             _repro_field_diff("theta", r.theta, fresh.theta),
             _repro_field_diff("J_stat", [r.J_stat], [fresh.J_stat])]
    return _finalize_repro(diffs, man)
end

function reproduce(::RIEstimationResult)
    _needs_source_report("RIEstimationResult", "estimate_ri(prob, Y; seed=N)")
end

# --- Wave-5 v1.1.0 (#889, #890) ---
function reproduce(r::GrowthAtRiskResult{T}, source::Union{AbstractMatrix,QuantileFactorGrid}) where {T}
    man = _reproduce_or_decline(r, "growth_at_risk(source, target, h; seed=N)")
    man isa ReproReport && return man
    src_chk = source isa AbstractMatrix ? Matrix{T}(source) : source
    hchk = _verify_repro_source_hash(man, src_chk, source isa AbstractMatrix ? "Matrix" : "QuantileFactorGrid")
    hchk !== nothing && return hchk
    s = man.settings
    tc_raw = get(s, "target_col", nothing)
    target_arg = tc_raw === nothing ? r.y : tc_raw
    fresh = if source isa QuantileFactorGrid
        growth_at_risk(source, target_arg, r.horizon;
                       taus=r.taus,
                       lags=r.lags,
                       rearrange=r.rearrange,
                       alpha=r.alpha,
                       density=r.density,
                       oos_split=r.oos_split,
                       seed=man.seed)
    else
        r_raw = get(s, "r", 2)
        r_val = r_raw isa AbstractString ? Symbol(r_raw) : Int(r_raw)
        growth_at_risk(src_chk, target_arg, r.horizon;
                       r=r_val,
                       taus=r.taus,
                       lags=r.lags,
                       rearrange=r.rearrange,
                       alpha=r.alpha,
                       density=r.density,
                       standardize=Bool(get(s, "standardize", true)),
                       oos_split=r.oos_split,
                       seed=man.seed)
    end
    diffs = [_repro_field_diff("fitted_quantiles", r.fitted_quantiles, fresh.fitted_quantiles),
             _repro_field_diff("gar", r.gar, fresh.gar),
             _repro_field_diff("expected_shortfall", r.expected_shortfall, fresh.expected_shortfall),
             _repro_field_diff("oos_quantiles", r.oos_quantiles, fresh.oos_quantiles)]
    return _finalize_repro(diffs, man)
end

reproduce(::GrowthAtRiskResult) =
    _needs_source_report("GrowthAtRiskResult", "reproduce(res, X_or_grid)")

function reproduce(m::QuantileVARModel)
    man = _reproduce_or_decline(m, "estimate_qvar(Y, p, taus; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    if get(s, "method", nothing) in ("twostep", "vb")
        return _needs_source_report(
            "embedded QuantileFAVAR.qvar (fitted on quantile-specific factors)",
            "reproduce(qfavar)")
    end
    fresh = estimate_qvar(m.Y, m.p, m.taus;
                          ordering=m.ordering,
                          cov_type=Symbol(get(s, "cov_type", get(s, "se", "asymptotic"))),
                          n_boot=Int(get(s, "n_boot", 199)),
                          varnames=m.varnames,
                          seed=man.seed)
    diffs = ReproFieldDiff[]
    for j in eachindex(m.taus)
        push!(diffs, _repro_field_diff("A0_list[$j]", m.A0_list[j], fresh.A0_list[j]))
        push!(diffs, _repro_field_diff("B_list[$j]", m.B_list[j], fresh.B_list[j]))
        push!(diffs, _repro_field_diff("se_list[$j]", m.se_list[j], fresh.se_list[j]))
    end
    return _finalize_repro(diffs, man)
end

function reproduce(m::QuantileFAVAR)
    man = _reproduce_or_decline(m, "estimate_qfavar(X_panel, Y_key, r, p; seed=N)")
    man isa ReproReport && return man
    s = man.settings
    y_arg = isempty(m.Y_key_indices) ? m.Y_key : m.Y_key_indices
    knames = m.varnames[(m.n_factors + 1):end]
    fresh = estimate_qfavar(m.X_panel, y_arg, m.n_factors, m.p, m.taus;
                            method=:two_step,
                            standardize=m.standardize,
                            panel_varnames=m.panel_varnames,
                            key_names=knames,
                            cov_type=Symbol(get(s, "cov_type", get(s, "se", "none"))),
                            n_draws=Int(get(s, "n_draws", 200)),
                            seed=man.seed)
    diffs = ReproFieldDiff[]
    for j in eachindex(m.taus)
        push!(diffs, _repro_field_diff("factors_list[$j]", m.factors_list[j], fresh.factors_list[j]))
        push!(diffs, _repro_field_diff("loadings_list[$j]", m.loadings_list[j], fresh.loadings_list[j]))
        push!(diffs, _repro_field_diff("qvar.A0_list[$j]", m.qvar.A0_list[j], fresh.qvar.A0_list[j]))
        push!(diffs, _repro_field_diff("qvar.B_list[$j]", m.qvar.B_list[j], fresh.qvar.B_list[j]))
        push!(diffs, _repro_field_diff("qvar.se_list[$j]", m.qvar.se_list[j], fresh.qvar.se_list[j]))
    end
    return _finalize_repro(diffs, man)
end

function reproduce(m::VBQuantileFAVARPosterior)
    man = _reproduce_or_decline(m, "estimate_qfavar(X_panel, Y_key, r, p; method=:vb, seed=N)")
    man isa ReproReport && return man
    s = man.settings
    y_arg = isempty(m.Y_key_indices) ? m.Y_key : m.Y_key_indices
    knames = m.varnames[(m.n_factors + 1):end]
    fresh = estimate_qfavar(m.X_panel, y_arg, m.n_factors, m.p, m.taus;
                            method=:vb,
                            standardize=m.standardize,
                            panel_varnames=m.panel_varnames,
                            key_names=knames,
                            vb_maxiter=Int(get(s, "vb_maxiter", 100)),
                            vb_tol=Float64(get(s, "vb_tol", 1e-4)),
                            n_draws=Int(get(s, "n_draws", size(m.A0_draws[1], 1))),
                            seed=man.seed)
    diffs = ReproFieldDiff[]
    for j in eachindex(m.taus)
        push!(diffs, _repro_field_diff("A0_draws[$j]", m.A0_draws[j], fresh.A0_draws[j]))
        push!(diffs, _repro_field_diff("B_draws[$j]", m.B_draws[j], fresh.B_draws[j]))
        push!(diffs, _repro_field_diff("factors_mean[$j]", m.factors_mean[j], fresh.factors_mean[j]))
    end
    return _finalize_repro(diffs, man)
end

# --- Wave-5B J2 (#1112): SovereignMoments, SovereignEventStudy, QFMICResult, GMMMomentSelectionResult ---

function reproduce(m::SovereignMoments, sol::SovereignDefaultSolution)
    man = _reproduce_or_decline(m, "sovereign_moments(sol; seed=N)")
    man isa ReproReport && return man
    if man.data_sha256 !== nothing
        hchk = _verify_repro_source_hash(man, sol, "SovereignDefaultSolution")
        hchk !== nothing && return hchk
    end
    s = man.settings
    fresh = sovereign_moments(sol;
                              T_sim=Int(get(s, "T_sim", m.T_sim)),
                              burnin=Int(get(s, "burnin", 1_000)),
                              n_paths=Int(get(s, "n_paths", m.n_paths)),
                              seed=man.seed)
    diffs = [
        _repro_field_diff("default_rate_ann", [m.default_rate_ann], [fresh.default_rate_ann]),
        _repro_field_diff("mean_spread_bps", [m.mean_spread_bps], [fresh.mean_spread_bps]),
        _repro_field_diff("mean_debt_to_gdp", [m.mean_debt_to_gdp], [fresh.mean_debt_to_gdp]),
        _repro_field_diff("corr_spread_y", [m.corr_spread_y], [fresh.corr_spread_y]),
    ]
    return _finalize_repro(diffs, man)
end

reproduce(::SovereignMoments) =
    _needs_source_report("SovereignMoments", "reproduce(mom, sol)")

function reproduce(ev::SovereignEventStudy, sol::SovereignDefaultSolution)
    man = _reproduce_or_decline(ev, "default_event_study(sol; seed=N)")
    man isa ReproReport && return man
    if man.data_sha256 !== nothing
        hchk = _verify_repro_source_hash(man, sol, "SovereignDefaultSolution")
        hchk !== nothing && return hchk
    end
    s = man.settings
    pre_w = Int(get(s, "pre_window", isempty(ev.horizons) ? 12 : -first(ev.horizons)))
    post_w = Int(get(s, "post_window", isempty(ev.horizons) ? 8 : last(ev.horizons)))
    fresh = default_event_study(sol;
                                pre_window=pre_w,
                                post_window=post_w,
                                T_sim=Int(get(s, "T_sim", 50_000)),
                                burnin=Int(get(s, "burnin", 1_000)),
                                seed=man.seed)
    diffs = [
        _repro_field_diff("n_events", [ev.n_events], [fresh.n_events]),
        _repro_field_diff("output", ev.output, fresh.output),
        _repro_field_diff("spread_bps", ev.spread_bps, fresh.spread_bps),
        _repro_field_diff("debt_to_gdp", ev.debt_to_gdp, fresh.debt_to_gdp),
    ]
    return _finalize_repro(diffs, man)
end

reproduce(::SovereignEventStudy) =
    _needs_source_report("SovereignEventStudy", "reproduce(ev, sol)")

function reproduce(ic::QFMICResult{T}, X::AbstractMatrix) where {T}
    man = _reproduce_or_decline(ic, "select_qfm_factors(X, r_max, tau; seed=N)")
    man isa ReproReport && return man
    Xm = Matrix{T}(X)
    if man.data_sha256 !== nothing
        hchk = _verify_repro_source_hash(man, Xm, "Matrix")
        hchk !== nothing && return hchk
    end
    s = man.settings
    fwd_dict = Dict{String,Any}()
    for (k, v) in s
        k in ("method", "threshold_scale", "warn_boundary", "r_max", "tau") && continue
        fwd_dict[k] = v
    end
    fwd_nt = _restore_qfm_kwargs(fwd_dict)
    fresh = select_qfm_factors(Xm, ic.r_max, ic.tau;
                               method=Symbol(get(s, "method", "iqr")),
                               threshold_scale=Float64(get(s, "threshold_scale", 1.0)),
                               warn_boundary=Bool(get(s, "warn_boundary", true)),
                               seed=man.seed,
                               fwd_nt...)
    diffs = [
        _repro_field_diff("r_rank", [ic.r_rank], [fresh.r_rank]),
        _repro_field_diff("sigma_sq", ic.sigma_sq, fresh.sigma_sq),
        _repro_field_diff("loss", ic.loss, fresh.loss),
        _repro_field_diff("IC1", ic.IC1, fresh.IC1),
    ]
    return _finalize_repro(diffs, man)
end

reproduce(::QFMICResult) =
    _needs_source_report("QFMICResult", "reproduce(ic, X)")

function reproduce(sel::GMMMomentSelectionResult, model::VARModel)
    man = _reproduce_or_decline(sel, "select_gmm_moments(model; seed=N)")
    man isa ReproReport && return man
    if man.data_sha256 !== nothing
        hchk = _verify_repro_source_hash(man, model, "VARModel")
        hchk !== nothing && return hchk
    end
    s = man.settings
    bw_raw = get(s, "bandwidth", "auto")
    bw_kw = bw_raw isa AbstractString ? Symbol(bw_raw) : Int(bw_raw)
    fsp_raw = get(s, "fixed_sym_pairs", nothing)
    fsp_kw = fsp_raw === nothing ? nothing : Tuple{Int,Int}[(Int(p[1]), Int(p[2])) for p in fsp_raw]
    fap_raw = get(s, "fixed_asym_pairs", nothing)
    fap_kw = fap_raw === nothing ? nothing : Tuple{Int,Int}[(Int(p[1]), Int(p[2])) for p in fap_raw]
    fresh = select_gmm_moments(model;
                               form=Symbol(get(s, "form", "b_model")),
                               weighting=Symbol(get(s, "weighting", "two_step")),
                               method=Symbol(get(s, "method", String(sel.method))),
                               kernel=Symbol(get(s, "kernel", "bartlett")),
                               bandwidth=bw_kw,
                               alpha=Float64(get(s, "alpha", 0.05)),
                               max_iter=Int(get(s, "max_iter", 100)),
                               tol=Float64(get(s, "tol", 1e-7)),
                               n_starts=Int(get(s, "n_starts", 5)),
                               fixed_sym_pairs=fsp_kw,
                               fixed_asym_pairs=fap_kw,
                               seed=man.seed)
    diffs = [
        _repro_field_diff("asym_pairs", sel.asym_pairs, fresh.asym_pairs),
        _repro_field_diff("sym_pairs", sel.sym_pairs, fresh.sym_pairs),
        _repro_field_diff("msc_score", [sel.msc_score], [fresh.msc_score]),
        _repro_field_diff("rmsc_score", [sel.rmsc_score], [fresh.rmsc_score]),
        _repro_field_diff("J_stat", [sel.J_stat], [fresh.J_stat]),
    ]
    return _finalize_repro(diffs, man)
end

reproduce(::GMMMomentSelectionResult) =
    _needs_source_report("GMMMomentSelectionResult", "reproduce(sel, model)")

# --- Source-dependent repro_script() templates (J2) ---
_repro_script_body(::ImpulseResponse, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "model = load_model(\"source_model.jld2\")  # source VARModel or PVARModel\n" *
    "rep = reproduce(res, model)"

_repro_script_body(::DIDResult, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "pd = load_model(\"source_panel.jld2\")  # source PanelData\n" *
    "rep = reproduce(res, pd)"

_repro_script_body(::MSForecast, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "model = load_model(\"source_ms_model.jld2\")  # source MSModel\n" *
    "rep = reproduce(res, model)"

_repro_script_body(::STARForecast, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "model = load_model(\"source_star_model.jld2\")  # source STARModel\n" *
    "rep = reproduce(res, model)"

_repro_script_body(::ThresholdForecast, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "model = load_model(\"source_threshold_model.jld2\")  # source ThresholdModel\n" *
    "rep = reproduce(res, model)"

_repro_script_body(::HansenLinearityTest, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "# Provide the original (y, X, q) data passed to test_hansen_linearity\n" *
    "rep = reproduce(res, y, X, q)"

_repro_script_body(::OPPResult, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "fc, ce, loss = load_model(\"source_opp_inputs.jld2\")  # (PolicyForecast, PolicyCausalEffects, PolicyLoss)\n" *
    "rep = reproduce(res, fc, ce, loss)"

_repro_script_body(::ConstrainedOPPResult, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "fc, ce, loss = load_model(\"source_opp_inputs.jld2\")  # (PolicyForecast, PolicyCausalEffects, PolicyLoss)\n" *
    "rep = reproduce(res, fc, ce, loss)"

_repro_script_body(::BayesianDSGESimulation, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "post = load_model(\"source_bayesian_dsge.jld2\")  # source BayesianDSGE\n" *
    "rep = reproduce(res, post)"

_repro_script_body(::GrowthAtRiskResult, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "# Provide the original data matrix X or QuantileFactorGrid\n" *
    "rep = reproduce(res, source)"

_repro_script_body(::Union{SovereignMoments,SovereignEventStudy}, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "sol = load_model(\"source_sovereign_solution.jld2\")  # source SovereignDefaultSolution\n" *
    "rep = reproduce(res, sol)"

_repro_script_body(::QFMICResult, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "# Provide the original panel matrix X passed to select_qfm_factors\n" *
    "rep = reproduce(res, X)"

_repro_script_body(::GMMMomentSelectionResult, ::ReproManifest, path::AbstractString) =
    "res = load_model($(repr(String(path))))\n" *
    "model = load_model(\"source_var_model.jld2\")  # source VARModel\n" *
    "rep = reproduce(res, model)"

function _repro_script_body(::FHLZModel, m::ReproManifest, path::AbstractString)
    p_repr = repr(String(path))
    if Bool(get(m.settings, "has_missing", false))
        return "res = load_model($p_repr)\n" *
               "# Estimated with allow_missing=true; provide the raw pre-imputation panel X_raw\n" *
               "rep = reproduce(res, X_raw)"
    end
    return "res = load_model($p_repr)\nrep = reproduce(res)"
end

# --- Wave Batch 2 (#1125): MultipleImputationData ---

function reproduce(mi::MultipleImputationData, d::AbstractMacroData)
    man = _reproduce_or_decline(mi, "impute_multiple(d; M=$(mi.m), method=$(repr(mi.method)), seed=N)")
    man isa ReproReport && return man
    hchk = _verify_repro_source_hash(man, d, string(nameof(typeof(d))))
    hchk !== nothing && return hchk
    s = man.settings
    vars_kw = haskey(s, "vars") ? String[string(v) for v in s["vars"]] : nothing
    r_kw = haskey(s, "r") ? Int(s["r"]) : nothing
    p_kw = haskey(s, "p") ? Int(s["p"]) : nothing
    lam_kw = haskey(s, "lambda") ? Float64(s["lambda"]) : nothing
    mg_kw = haskey(s, "max_gap") ? Int(s["max_gap"]) : nothing
    s_kw = haskey(s, "s") ? Int(s["s"]) : nothing
    fresh = impute_multiple(
        d;
        M=Int(get(s, "M", mi.m)),
        method=Symbol(get(s, "method", string(mi.method))),
        vars=vars_kw,
        max_cycles=Int(get(s, "max_cycles", 10)),
        k_donors=Int(get(s, "k_donors", 5)),
        continuous_method=Symbol(get(s, "continuous_method", "pmm")),
        preserve_domain=Bool(get(s, "preserve_domain", true)),
        r=r_kw,
        p=p_kw,
        lambda=lam_kw,
        tcode_transform=Bool(get(s, "tcode_transform", true)),
        fill_edges=Bool(get(s, "fill_edges", true)),
        max_gap=mg_kw,
        s=s_kw,
        seasonal=Symbol(get(s, "seasonal", "dummy")),
        p_ar=Int(get(s, "p_ar", 1)),
        d_ar=Int(get(s, "d_ar", 1)),
        q_ar=Int(get(s, "q_ar", 0)),
        seed=man.seed,
    )
    same_len = length(mi.datasets) == length(fresh.datasets)
    all_eq = same_len
    max_diff = same_len ? 0.0 : Inf
    if same_len
        for m in eachindex(mi.datasets, fresh.datasets)
            a = mi.datasets[m].data
            b = fresh.datasets[m].data
            if !isequal(a, b)
                all_eq = false
            end
            if size(a) == size(b)
                @inbounds for idx in eachindex(a, b)
                    av = Float64(a[idx])
                    bv = Float64(b[idx])
                    if isnan(av) && isnan(bv)
                        continue
                    elseif isnan(av) || isnan(bv)
                        max_diff = Inf
                    else
                        dv = abs(av - bv)
                        dv > max_diff && (max_diff = dv)
                    end
                end
            else
                max_diff = Inf
            end
        end
    end
    diffs = [
        ReproFieldDiff("datasets", all_eq, max_diff),
        _repro_field_diff("imputed_mask", mi.imputed_mask, fresh.imputed_mask),
        _repro_field_diff("converged", mi.converged, fresh.converged),
    ]
    return _finalize_repro(diffs, man)
end

function reproduce(mi::MultipleImputationData)
    man = _reproduce_or_decline(mi, "impute_multiple(d; M=$(mi.m), method=$(repr(mi.method)), seed=N)")
    man isa ReproReport && return man
    isempty(mi.datasets) && return _needs_source_report(
        "MultipleImputationData", "reproduce(mi, data)")
    d_orig = _mi_rebuild_container(mi.datasets[1], copy(mi.original_data))
    return reproduce(mi, d_orig)
end
