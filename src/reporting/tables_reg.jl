# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# ─────────────────────────────────────────────────────────────────────────────
# v1.1.0 Series Models, Tests, State-Space, DSGE-VAR, and Rational Inattention
# ─────────────────────────────────────────────────────────────────────────────

_safe_labels(names::AbstractVector{<:AbstractString}, n::Int, prefix::String) =
    length(names) == n ? String[string(s) for s in names] : String["$(prefix)_$i" for i in 1:n]

# -- QFM & QFAVAR series --

function _coef_nt(m::QuantileFactorModel)
    N, r = size(m.loadings)
    vn = _safe_labels(m.varnames, N, "var")
    r == 0 && return (
        variable=vn, factor=fill(0, N), tau=fill(Float64(m.tau), N),
        loading=fill(NaN, N), std_error=Vector{Union{Missing,Float64}}(fill(missing, N)),
        pseudo_r2=Float64.(collect(m.pseudo_r2)),
    )
    variable = String[]; factor = Int[]; tau = Float64[]
    loading = Float64[]; std_error = Union{Missing,Float64}[]; pseudo_r2 = Float64[]
    has_se = m.se_loadings !== nothing && size(m.se_loadings) == (N, r)
    pr2 = length(m.pseudo_r2) == N ? m.pseudo_r2 : fill(NaN, N)
    for k in 1:r, j in 1:N
        push!(variable, vn[j]); push!(factor, k); push!(tau, Float64(m.tau))
        push!(loading, Float64(m.loadings[j, k]))
        push!(std_error, has_se ? Float64(m.se_loadings[j, k]) : missing)
        push!(pseudo_r2, Float64(pr2[j]))
    end
    return (; variable, factor, tau, loading, std_error, pseudo_r2)
end

function _coef_nt(ic::QFMICResult)
    rmax = ic.r_max
    nr = rmax + 1
    rs = collect(0:rmax)
    sig = Float64[k == 0 ? NaN : (k <= length(ic.sigma_sq) ? Float64(ic.sigma_sq[k]) : NaN) for k in rs]
    return (
        r=rs,
        tau=fill(Float64(ic.tau), nr),
        sigma_sq=sig,
        loss=Float64.(collect(ic.loss[1:nr])),
        IC1=Float64.(collect(ic.IC1[1:nr])),
        IC2=Float64.(collect(ic.IC2[1:nr])),
        IC3=Float64.(collect(ic.IC3[1:nr])),
        r_IC1=fill(ic.r_IC1, nr),
        r_IC2=fill(ic.r_IC2, nr),
        r_IC3=fill(ic.r_IC3, nr),
        r_rank=fill(ic.r_rank, nr),
    )
end

function _coef_nt(g::QuantileFactorGrid)
    nt = length(g.taus)
    return (
        tau=Float64.(collect(g.taus)),
        r=Int.(collect(g.r_by_tau)),
        mean_pseudo_r2=Float64[mean(m.pseudo_r2) for m in g.models],
        converged=Bool[m.converged for m in g.models],
    )
end

function _coef_nt(s::QFMSpanningResult)
    tau = Float64[]; ols_r2 = Float64[]; quantile_r1 = Float64[]
    cancor = Float64[]; unspanned = Bool[]
    for (ti, t) in enumerate(s.taus)
        m = length(s.ols_r2[ti])
        for k in 1:m
            push!(tau, Float64(t))
            push!(ols_r2, Float64(s.ols_r2[ti][k]))
            push!(quantile_r1, Float64(s.quantile_r1[ti][min(k, end)]))
            push!(cancor, Float64(s.cancor[ti][min(k, end)]))
            push!(unspanned, Bool(s.unspanned[ti][min(k, end)]))
        end
    end
    return (tau=tau, factor=reduce(vcat, (collect(1:length(s.ols_r2[ti])) for ti in eachindex(s.taus)); init=Int[]),
            ols_r2=ols_r2, quantile_r1=quantile_r1, cancor=cancor, unspanned=unspanned)
end

function _coef_nt(t::QFMLoadingConstancyTest)
    return (
        test=["QFM loading constancy"],
        tau1=[Float64(t.tau1)],
        tau2=[Float64(t.tau2)],
        statistic=[Float64(t.statistic)],
        p_value=[Float64(t.pvalue)],
        n_boot=[t.n_boot],
        dof=[t.dof],
    )
end

function _coef_nt(g::GrowthAtRiskResult)
    T_eff = length(g.gar)
    act = length(g.actual_target) == T_eff ? Float64.(collect(g.actual_target)) : fill(NaN, T_eff)
    return (
        period=collect(1:T_eff),
        target=fill(g.target_name, T_eff),
        gar=Float64.(collect(g.gar)),
        expected_shortfall=Float64.(collect(g.expected_shortfall)),
        upside_entropy=Float64.(collect(g.upside_entropy)),
        downside_entropy=Float64.(collect(g.downside_entropy)),
        actual_target=act,
    )
end

function _coef_nt(m::QuantileVARModel)
    n = size(m.Y, 2)
    vn = _safe_labels(m.varnames, n, "y")
    k_lag = isempty(m.B_list) ? 0 : size(m.B_list[1], 1)
    tnames = vcat(["const"], ["L$(lag)_$v" for lag in 1:m.p for v in vn])
    length(tnames) == k_lag || (tnames = ["coef_$i" for i in 1:k_lag])
    tau = Float64[]; equation = String[]; term = String[]
    estimate = Float64[]; std_error = Float64[]
    for (ti, t) in enumerate(m.taus)
        B = m.B_list[ti]; SE = m.se_list[ti]
        for eq in 1:n, c in 1:size(B, 1)
            push!(tau, Float64(t)); push!(equation, vn[eq]); push!(term, tnames[c])
            push!(estimate, Float64(B[c, eq])); push!(std_error, Float64(SE[c, eq]))
        end
    end
    return (; tau, equation, term, estimate, std_error)
end

function _coef_nt(q::QuantileImpulseResponse)
    df = long_table(q)
    return NamedTuple{Tuple(Symbol.(names(df)))}(Tuple(df[!, col] for col in names(df)))
end

function _coef_nt(m::QuantileFAVAR)
    df = long_table(m)
    return NamedTuple{Tuple(Symbol.(names(df)))}(Tuple(df[!, col] for col in names(df)))
end

function _coef_nt(m::VBQuantileFAVARPosterior)
    df = long_table(m)
    return NamedTuple{Tuple(Symbol.(names(df)))}(Tuple(df[!, col] for col in names(df)))
end

# -- GDFM & Factor Test series --

function _coef_nt(m::FHLZModel)
    nv, nq = size(m.impulse_filters, 2), size(m.impulse_filters, 3)
    vn = _safe_labels(m.varnames, nv, "var")
    ve = length(m.variance_explained)
    horizon = Int[]; variable = String[]; shock = String[]; value = Float64[]; var_explained = Float64[]
    H = size(m.impulse_filters, 1)
    for s in 1:nq, v in 1:nv, h in 1:H
        push!(horizon, h - 1); push!(variable, vn[v]); push!(shock, "u_$s")
        push!(value, Float64(m.impulse_filters[h, v, s]))
        push!(var_explained, s <= ve ? Float64(m.variance_explained[s]) : NaN)
    end
    return (; horizon, variable, shock, value, var_explained)
end

function _coef_nt(r::OnatskiQTestResult)
    return (
        test=["Onatski (2009) dynamic rank q-test"],
        k0=[r.k0], k1=[r.k1],
        statistic=[Float64(r.statistic)],
        p_value=[Float64(r.pvalue)],
        crit_05=[isempty(r.crit_vals) ? NaN : Float64(r.crit_vals[min(2, end)])],
        rejected_05=[r.rejected_05],
    )
end

function _coef_nt(r::AhnHorensteinResult)
    kmax = min(r.k_max, length(r.er) - 1, length(r.gr) - 1, length(r.eigenvalues))
    nr = kmax + 1
    ks = collect(0:kmax)
    evals = Float64[k == 0 ? Float64(r.mock_eigenvalue) : Float64(r.eigenvalues[k]) for k in ks]
    return (
        k=ks,
        eigenvalue=evals,
        er=Float64.(collect(r.er[1:nr])),
        gr=Float64.(collect(r.gr[1:nr])),
        r_er=fill(r.r_er, nr),
        r_gr=fill(r.r_gr, nr),
    )
end

function _coef_nt(r::OnatskiEDResult)
    n = length(r.eigenvalues)
    return (
        k=collect(1:n),
        eigenvalue=Float64.(collect(r.eigenvalues)),
        delta=fill(Float64(r.delta), n),
        r_ed=fill(r.r_ed, n),
        converged=fill(r.converged, n),
    )
end

function _coef_nt(m::CointegratedGDFM)
    H, nv, nq = size(m.irf_matrices)
    vn = _safe_labels(m.varnames, nv, "var")
    sn = _safe_labels(m.shock_names, nq, "shock")
    horizon = Int[]; variable = String[]; shock = String[]; value = Float64[]
    for h in 1:H, v in 1:nv, s in 1:nq
        push!(horizon, h - 1); push!(variable, vn[v]); push!(shock, sn[s])
        push!(value, Float64(m.irf_matrices[h, v, s]))
    end
    return (; horizon, variable, shock, value)
end

function _coef_nt(r::BandPassGDFMResult)
    N = length(r.variance_share)
    return (
        variable=_safe_labels(r.varnames, N, "var"),
        variance_share=Float64.(collect(r.variance_share)),
        r=fill(r.r, N),
        band_low=fill(Float64(r.band[1]), N),
        band_high=fill(Float64(r.band[2]), N),
    )
end

function _coef_nt(r::EurocoinResult)
    T_eff = length(r.indicator)
    tlp = length(r.target_lowpass) == T_eff ? Float64.(collect(r.target_lowpass)) : fill(NaN, T_eff)
    return (
        period=collect(1:T_eff),
        indicator=Float64.(collect(r.indicator)),
        target_lowpass=tlp,
        r2=fill(Float64(r.r2), T_eff),
        cutoff=fill(Float64(r.cutoff), T_eff),
    )
end

function _coef_nt(r::SpectralFEVDResult)
    nv, ns = size(r.shares)
    vn = _safe_labels(r.varnames, nv, "var")
    sn = _safe_labels(r.shock_names, ns, "shock")
    variable = String[]; shock = String[]; share = Float64[]; power_band = Float64[]
    for v in 1:nv, s in 1:ns
        push!(variable, vn[v]); push!(shock, sn[s])
        push!(share, Float64(r.shares[v, s]))
        push!(power_band, Float64(r.power_band[v, s]))
    end
    return (; variable, shock, share, power_band)
end

function _coef_nt(m::TimeVaryingGDFM)
    T_obs, q = size(m.variance_share_path)
    time = Int[]; factor = Int[]; variance_share = Float64[]
    for k in 1:q, t in 1:T_obs
        push!(time, t); push!(factor, k); push!(variance_share, Float64(m.variance_share_path[t, k]))
    end
    return (; time, factor, variance_share)
end

function _coef_nt(r::GDFMNowcastResult)
    n = length(r.nowcast)
    return (
        variable=_safe_labels(r.varnames, n, "var"),
        nowcast=Float64.(collect(r.nowcast)),
        std_error=Float64.(collect(r.se)),
        horizon=fill(r.horizon, n),
        observed=Bool.(collect(r.observed_mask[1:min(n, end)])),
    )
end

# -- NGID & SSVARMA series --

function _ngsvar_b0_nt(r; level::Real=default_ci_level(r), extra::NamedTuple=NamedTuple())
    B0 = r.B0
    n = size(B0, 1)
    k_cols = size(B0, 2)
    vn = hasproperty(r, :varnames) ? _safe_labels(r.varnames, n, "y") : String["y$i" for i in 1:n]
    sn = hasproperty(r, :shock_names) ? _safe_labels(r.shock_names, k_cols, "shock") : String["shock_$j" for j in 1:k_cols]
    n_el = n * k_cols
    param = String[]
    estimate = Float64[]
    std_error = Float64[]
    se_mat = hasproperty(r, :se) && r.se isa AbstractMatrix && size(r.se) == (n, k_cols) ? r.se : nothing
    v_se = se_mat === nothing && hasproperty(r, :vcov) && r.vcov isa AbstractMatrix && size(r.vcov, 1) >= n_el ?
        _diag_se(r.vcov, n_el) : nothing
    idx = 0
    for j in 1:k_cols, i in 1:n
        idx += 1
        push!(param, "B0[$(vn[i]),$(sn[j])]")
        push!(estimate, Float64(B0[i, j]))
        if se_mat !== nothing
            push!(std_error, Float64(se_mat[i, j]))
        elseif v_se !== nothing
            push!(std_error, v_se[idx])
        else
            push!(std_error, NaN)
        end
    end
    base = _coef_nt_simple(param, estimate, std_error, :z, 0; level=level)
    nt = (
        parameter=base.term, estimate=base.estimate, std_error=base.std_error,
        stat=base.stat, p_value=base.p_value, ci_lower=base.ci_lower, ci_upper=base.ci_upper,
    )
    isempty(extra) && return nt
    np = length(param)
    ex_cols = NamedTuple{keys(extra)}(map(v -> fill(v, np), values(extra)))
    return merge(nt, ex_cols)
end

function _setid_irf_nt(draws::AbstractArray, varnames, shock_names, weights, level::Real)
    lv = _validate_conf_level(level)
    if isempty(draws) || ndims(draws) != 4
        return (horizon=Int[], variable=String[], shock=String[],
                median=Float64[], ci_lower=Float64[], ci_upper=Float64[])
    end
    nd, H, nv, ns = size(draws)
    vn = _safe_labels(varnames, nv, "y")
    sn = _safe_labels(shock_names, ns, "shock")
    q_lo, q_med, q_hi = _conf_level_to_quantiles(lv)
    use_w = weights !== nothing && length(weights) == nd && all(isfinite, weights) && sum(weights) > 0
    horizon = Int[]; variable = String[]; shock = String[]
    med = Float64[]; lo = Float64[]; hi = Float64[]
    for h in 1:H, v in 1:nv, s in 1:ns
        col = Float64.(vec(@view draws[:, h, v, s]))
        push!(horizon, h - 1); push!(variable, vn[v]); push!(shock, sn[s])
        if use_w
            w = Float64.(weights)
            push!(med, Float64(_weighted_quantile(col, w, q_med)))
            push!(lo, Float64(_weighted_quantile(col, w, q_lo)))
            push!(hi, Float64(_weighted_quantile(col, w, q_hi)))
        else
            push!(med, Float64(quantile(col, q_med)))
            push!(lo, Float64(quantile(col, q_lo)))
            push!(hi, Float64(quantile(col, q_hi)))
        end
    end
    return (horizon=horizon, variable=variable, shock=shock,
            median=med, ci_lower=lo, ci_upper=hi)
end

_coef_nt(r::ICASVARResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(method=string(r.method), converged=r.converged))
_coef_nt(r::NonGaussianMLResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(distribution=string(r.distribution), loglik=Float64(r.loglik)))
_coef_nt(r::NonGaussianGMMResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(J=Float64(r.J), J_pvalue=Float64(r.J_pvalue)))
_coef_nt(r::LewisTVVResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(J=Float64(r.J), J_pvalue=Float64(r.J_pvalue),
                                         weak_id=r.weak_id, id_strength=Float64(r.id_strength)))
_coef_nt(r::MarkovSwitchingSVARResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(n_regimes=r.n_regimes, loglik=Float64(r.loglik)))
_coef_nt(r::GARCHSVARResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(loglik=Float64(r.loglik), converged=r.converged))
_coef_nt(r::SmoothTransitionSVARResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(gamma=Float64(r.gamma), threshold=Float64(r.threshold),
                                         loglik=Float64(r.loglik)))
_coef_nt(r::ExternalVolatilitySVARResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(loglik=Float64(r.loglik),))
_coef_nt(r::SVSVARResult; level::Real=default_ci_level(r)) =
    _ngsvar_b0_nt(r; level=level, extra=(converged=r.converged,))

function _coef_nt(r::MaxShareResult)
    nr, nc = size(r.Q)
    vn = _safe_labels(r.varnames, nr, "y")
    sn = _safe_labels(r.shock_names, nc, "shock")
    variable = String[]; shock = String[]; loading = Float64[]
    for j in 1:nc, i in 1:nr
        push!(variable, vn[i]); push!(shock, sn[j]); push!(loading, Float64(r.Q[i, j]))
    end
    m = length(loading)
    return (variable=variable, shock=shock, loading=loading,
            share=fill(Float64(r.share), m), is_partial=fill(r.is_partial, m))
end

_coef_nt(r::AriasSVARResult; level::Real=default_ci_level(r)) =
    _setid_irf_nt(r.irf_draws, r.varnames, r.shock_names, r.weights, level)

function _coef_nt(r::UhligSVARResult)
    H, nv, ns = size(r.irf)
    vn = _safe_labels(r.varnames, nv, "y")
    sn = _safe_labels(r.shock_names, ns, "shock")
    horizon = Int[]; variable = String[]; shock = String[]; value = Float64[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h - 1); push!(variable, vn[v]); push!(shock, sn[s])
        push!(value, Float64(r.irf[h, v, s]))
    end
    return (horizon=horizon, variable=variable, shock=shock, value=value,
            penalty=fill(Float64(r.penalty), length(value)))
end

function _coef_nt(r::BayesianSetIdentifiedSVAR; level::Real=default_ci_level(r))
    if !isempty(r.irf_draws)
        ns = size(r.irf_draws, 4)
        return _setid_irf_nt(r.irf_draws, r.varnames, ["shock_$s" for s in 1:ns], r.weights, level)
    end
    isempty(r.irf_mean) && return (horizon=Int[], variable=String[], shock=String[],
                                   mean=Float64[], ci_lower=Float64[], ci_upper=Float64[])
    H, nv, ns = size(r.irf_mean)
    vn = _safe_labels(r.varnames, nv, "y")
    sn = ["shock_$s" for s in 1:ns]
    nq = size(r.irf_quantiles, 4)
    horizon = Int[]; variable = String[]; shock = String[]
    mn = Float64[]; lo = Float64[]; hi = Float64[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h - 1); push!(variable, vn[v]); push!(shock, sn[s])
        push!(mn, Float64(r.irf_mean[h, v, s]))
        push!(lo, nq > 0 ? Float64(r.irf_quantiles[h, v, s, 1]) : NaN)
        push!(hi, nq > 0 ? Float64(r.irf_quantiles[h, v, s, nq]) : NaN)
    end
    return (horizon=horizon, variable=variable, shock=shock,
            mean=mn, ci_lower=lo, ci_upper=hi)
end

_coef_nt(r::SignIdentifiedSet; level::Real=default_ci_level(r)) =
    _setid_irf_nt(r.irf_draws, r.variables, r.shocks, r.weights, level)

function _coef_nt(r::RobustBayesResult)
    H, nv, ns = size(r.lower)
    vn = _safe_labels(r.varnames, nv, "y")
    sn = _safe_labels(r.shock_names, ns, "shock")
    horizon = Int[]; variable = String[]; shock = String[]
    lo = Float64[]; hi = Float64[]; rlo = Float64[]; rhi = Float64[]
    slo = Float64[]; shi = Float64[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h - 1); push!(variable, vn[v]); push!(shock, sn[s])
        push!(lo, Float64(r.lower[h, v, s])); push!(hi, Float64(r.upper[h, v, s]))
        push!(rlo, Float64(r.robust_lower[h, v, s])); push!(rhi, Float64(r.robust_upper[h, v, s]))
        push!(slo, Float64(r.single_prior_lower[h, v, s])); push!(shi, Float64(r.single_prior_upper[h, v, s]))
    end
    return (horizon=horizon, variable=variable, shock=shock,
            lower=lo, upper=hi, robust_lower=rlo, robust_upper=rhi,
            single_prior_lower=slo, single_prior_upper=shi,
            level=fill(Float64(r.level), length(lo)))
end

function _coef_nt(r::IdentifiabilityTestResult)
    c = _test_push!(_new_test_cols(), string(r.test_name), r.statistic, r.pvalue, nothing, :p)
    return merge(c, (identified=[r.identified],))
end

function _coef_nt(m::LMSSVARResult; level::Real=default_ci_level(m))
    n = size(m.B0, 1)
    sn = _safe_labels(m.shock_names, n, "shock")
    param = String[]; estimate = Float64[]; std_error = Float64[]
    for j in 1:n, i in 1:n
        push!(param, "B0[$i,$(sn[j])]")
        push!(estimate, Float64(m.B0[i, j]))
        push!(std_error, Float64(m.se_B0[i, j]))
    end
    for j in 1:length(m.sigma)
        push!(param, "sigma[$(sn[j])]")
        push!(estimate, Float64(m.sigma[j]))
        push!(std_error, j <= length(m.se_sigma) ? Float64(m.se_sigma[j]) : NaN)
    end
    base = _coef_nt_simple(param, estimate, std_error, :z, 0; level=level)
    return (
        parameter=base.term, estimate=base.estimate, std_error=base.std_error,
        stat=base.stat, p_value=base.p_value, ci_lower=base.ci_lower, ci_upper=base.ci_upper,
    )
end

function _coef_nt(t::SVARHypothesisTest)
    return (
        test=[string(t.hypothesis_kind, " (", t.test_type, ")")],
        statistic=[Float64(t.statistic)],
        p_value=[Float64(t.pvalue)],
        bootstrap_pvalue=[t.bootstrap_pvalue === nothing ? missing : Float64(t.bootstrap_pvalue)],
        df=[t.df],
        nobs=[t.nobs],
        converged=[t.converged],
    )
end

function _coef_nt(d::NonGaussianDiagnostics)
    n = length(d.jb_stats)
    return (
        shock=_safe_labels(d.shock_names, n, "shock"),
        jb_stat=Float64.(collect(d.jb_stats)),
        jb_pval=Float64.(collect(d.jb_pvals)),
        jb_pval_holm=Float64.(collect(d.jb_pvals_holm)),
        skewness=Float64.(collect(d.skewness)),
        excess_kurtosis=Float64.(collect(d.excess_kurtosis)),
        lb_levels_pval=Float64.(collect(d.lb_levels_pvals)),
        lb_squares_pval=Float64.(collect(d.lb_squares_pvals)),
        bds_pval=Float64.(collect(d.bds_pvals)),
    )
end

function _coef_nt(m::LanneLuotoGMMResult; level::Real=default_ci_level(m))
    n = size(m.B0, 1)
    sn = _safe_labels(m.shock_names, n, "shock")
    param = String[]; estimate = Float64[]; std_error = Float64[]
    for j in 1:n, i in 1:n
        push!(param, "B0[$i,$(sn[j])]")
        push!(estimate, Float64(m.B0[i, j]))
        push!(std_error, Float64(m.se_B0[i, j]))
    end
    base = _coef_nt_simple(param, estimate, std_error, :z, 0; level=level)
    np = length(param)
    return (
        parameter=base.term, estimate=base.estimate, std_error=base.std_error,
        stat=base.stat, p_value=base.p_value, ci_lower=base.ci_lower, ci_upper=base.ci_upper,
        J_stat=fill(Float64(m.J_stat), np), J_pvalue=fill(Float64(m.J_pvalue), np),
    )
end

function _coef_nt(r::GMMMomentSelectionResult)
    isempty(r.candidates) && return (
        n_asym=[length(r.msc_asym_pairs)], n_sym=[length(r.msc_sym_pairs)],
        n_moments=[r.n_moments], df=[r.df],
        J_stat=[Float64(r.J_stat)], J_pvalue=[Float64(r.J_pvalue)],
        msc=[Float64(r.msc_score)], rmsc=[Float64(r.rmsc_score)],
    )
    return (
        n_asym=[length(c.asym_pairs) for c in r.candidates],
        n_sym=[length(c.sym_pairs) for c in r.candidates],
        n_moments=[c.n_moments for c in r.candidates],
        df=[c.df for c in r.candidates],
        J_stat=[Float64(c.J_stat) for c in r.candidates],
        J_pvalue=[Float64(c.J_pvalue) for c in r.candidates],
        msc=[Float64(c.msc) for c in r.candidates],
        rmsc=[Float64(c.rmsc) for c in r.candidates],
        rank_ok=[c.rank_ok for c in r.candidates],
    )
end

function _coef_nt(m::SVARMAModel; level::Real=default_ci_level(m))
    n = length(m.mu)
    vn = _safe_labels(m.varnames, n, "y")
    sn = _safe_labels(m.shock_names, n, "shock")
    param = String[]; estimate = Float64[]
    for i in 1:n
        push!(param, "mu[$(vn[i])]")
        push!(estimate, Float64(m.mu[i]))
    end
    for l in 1:size(m.Phi, 3), j in 1:n, i in 1:n
        push!(param, "Phi$(l)[$(vn[i]),$(vn[j])]")
        push!(estimate, Float64(m.Phi[i, j, l]))
    end
    for l in 1:size(m.Theta, 3), j in 1:n, i in 1:n
        push!(param, "Theta$(l)[$(vn[i]),$(sn[j])]")
        push!(estimate, Float64(m.Theta[i, j, l]))
    end
    for j in 1:n, i in 1:n
        push!(param, "C[$(vn[i]),$(sn[j])]")
        push!(estimate, Float64(m.C[i, j]))
    end
    np = length(param)
    se = if length(m.se) == np
        Float64.(m.se)
    elseif size(m.vcov, 1) >= np && size(m.vcov, 2) >= np
        _diag_se(m.vcov, np)
    else
        fill(NaN, np)
    end
    base = _coef_nt_simple(param, estimate, se, :z, 0; level=level)
    return (
        parameter=base.term, estimate=base.estimate, std_error=base.std_error,
        stat=base.stat, p_value=base.p_value, ci_lower=base.ci_lower, ci_upper=base.ci_upper,
        regime=fill(string(m.regime), np), loglik=fill(Float64(m.loglik), np),
    )
end

function _coef_nt(r::FundamentalnessTestResult)
    k = length(r.lag_statistics)
    k == 0 && return (
        lag=[0], statistic=[Float64(r.statistic)], p_value=[Float64(r.pvalue)],
        overall_statistic=[Float64(r.statistic)], overall_pvalue=[Float64(r.pvalue)],
    )
    return (
        lag=collect(1:k),
        statistic=Float64.(collect(r.lag_statistics)),
        p_value=Float64.(collect(r.lag_pvalues)),
        overall_statistic=fill(Float64(r.statistic), k),
        overall_pvalue=fill(Float64(r.pvalue), k),
    )
end

function _coef_nt(r::SufficientInformationTestResult)
    k = length(r.r_grid)
    k == 0 && return (
        r=[0], f_statistic=[Float64(r.statistic)], f_pvalue=[Float64(r.pvalue)],
        wald_statistic=[Float64(r.wald_statistic)], wald_pvalue=[Float64(r.wald_pvalue)],
    )
    return (
        r=Int.(collect(r.r_grid)),
        f_statistic=Float64.(collect(r.f_statistics)),
        f_pvalue=Float64.(collect(r.f_pvalues)),
        wald_statistic=Float64.(collect(r.wald_statistics)),
        wald_pvalue=Float64.(collect(r.wald_pvalues)),
    )
end

# -- ABCD & DSGE-VAR series --

function _coef_nt(sys::ABCDSystem)
    eigs = size(sys.A, 1) > 0 ? Complex{Float64}.(eigvals(sys.A)) : Complex{Float64}[]
    n = length(eigs)
    n == 0 && return (eigen_index=[0], re=[NaN], im=[NaN], modulus=[NaN],
                      n_states=[size(sys.A, 1)], n_obs=[size(sys.C, 1)], n_shocks=[size(sys.B, 2)])
    return (
        eigen_index=collect(1:n),
        re=real.(eigs),
        im=imag.(eigs),
        modulus=abs.(eigs),
        n_states=fill(size(sys.A, 1), n),
        n_obs=fill(size(sys.C, 1), n),
        n_shocks=fill(size(sys.B, 2), n),
    )
end

function _coef_nt(r::InvertibilityResult)
    n = length(r.zero_re)
    n == 0 && return (
        zero_index=[0], re=[NaN], im=[NaN], modulus=[NaN],
        invertible=[r.invertible], status=[string(r.status)], max_modulus=[Float64(r.max_modulus)],
    )
    re = Float64.(collect(r.zero_re))
    im_v = Float64.(collect(r.zero_im))
    return (
        zero_index=collect(1:n),
        re=re,
        im=im_v,
        modulus=hypot.(re, im_v),
        invertible=fill(r.invertible, n),
        status=fill(string(r.status), n),
        max_modulus=fill(Float64(r.max_modulus), n),
    )
end

function _coef_nt(innov::InnovationsRepresentation)
    n_s, k = size(innov.K)
    sn = _safe_labels(innov.state_names, n_s, "state")
    on = _safe_labels(innov.obs_names, k, "obs")
    n_s == 0 && return (state=["none"], obs=["none"], K_gain=[0.0],
                        invertible=[innov.invertible], dare_residual=[Float64(innov.dare_residual)])
    state = String[]; obs = String[]; K_gain = Float64[]
    for j in 1:k, i in 1:n_s
        push!(state, sn[i]); push!(obs, on[j]); push!(K_gain, Float64(innov.K[i, j]))
    end
    m = length(K_gain)
    return (state=state, obs=obs, K_gain=K_gain,
            invertible=fill(innov.invertible, m),
            dare_residual=fill(Float64(innov.dare_residual), m))
end

function _coef_nt(r::ShockRecoverabilityResult)
    df = long_table(r)
    return NamedTuple{Tuple(Symbol.(names(df)))}(Tuple(df[!, col] for col in names(df)))
end

function _coef_nt(a::DSGEVARIRFAudit)
    H = a.horizon
    return (
        horizon=collect(0:(H - 1)),
        total_rmse=Float64.(collect(a.rmse_by_horizon)),
        noninv_wedge=Float64.(collect(a.noninv_by_horizon)),
        trunc_wedge=Float64.(collect(a.trunc_by_horizon)),
        id_wedge=Float64.(collect(a.id_by_horizon)),
        is_invertible=fill(a.is_invertible, H),
    )
end

function _coef_nt(p::DSGEVARPrior)
    k, n = size(p.Phi_star)
    on = _safe_labels(p.obs_names, n, "obs")
    eq = String[]; row = Int[]; phi_star = Float64[]
    for j in 1:n, i in 1:k
        push!(eq, on[j]); push!(row, i); push!(phi_star, Float64(p.Phi_star[i, j]))
    end
    m = length(phi_star)
    return (equation=eq, regressor=row, phi_star=phi_star,
            lambda=fill(Float64(p.lambda), m), lambda_min=fill(Float64(p.lambda_min), m))
end

function _coef_nt(pr::DSGEVARLambdaProfile)
    m = length(pr.lambdas)
    return (
        lambda=Float64.(collect(pr.lambdas)),
        log_marginal_likelihood=Float64.(collect(pr.log_marginal_likelihoods)),
        lambda_hat=fill(Float64(pr.lambda_hat), m),
        logml_hat=fill(Float64(pr.logml_hat), m),
        logml_inf=fill(Float64(pr.logml_inf), m),
    )
end

function _coef_nt(post::DSGEVARPosterior; level::Real=default_ci_level(post))
    qs = _conf_level_to_quantiles(level)
    q_lo, q_med, q_hi = qs[1], qs[2], qs[3]
    if post.theta_draws !== nothing && !isempty(post.param_names) && size(post.theta_draws, 2) == length(post.param_names)
        pnames = String[string(s) for s in post.param_names]
        vals = [Float64.(vec(post.theta_draws[:, j])) for j in 1:length(pnames)]
        return (
            parameter=pnames,
            mean=Float64[mean(v) for v in vals],
            std=Float64[std(v) for v in vals],
            ci_lower=Float64[quantile(v, q_lo) for v in vals],
            median=Float64[quantile(v, q_med) for v in vals],
            ci_upper=Float64[quantile(v, q_hi) for v in vals],
        )
    end
    k, n, nd = size(post.B_draws)
    on = _safe_labels(post.varnames, n, "y")
    param = String[]; mn = Float64[]; sd = Float64[]; lo = Float64[]; med = Float64[]; hi = Float64[]
    for j in 1:n, i in 1:k
        v = Float64.(vec(post.B_draws[i, j, :]))
        push!(param, "B[$i,$(on[j])]")
        push!(mn, mean(v)); push!(sd, std(v))
        push!(lo, quantile(v, q_lo)); push!(med, quantile(v, q_med)); push!(hi, quantile(v, q_hi))
    end
    return (parameter=param, mean=mn, std=sd, ci_lower=lo, median=med, ci_upper=hi)
end

# -- Rational Inattention & SteadyStateKalman series --

function _coef_nt(ssk::SteadyStateKalman)
    n = length(ssk.closed_loop_eigs)
    eigs = Complex{Float64}.(ssk.closed_loop_eigs)
    return (
        eigen_index=collect(1:n),
        re=real.(eigs),
        im=imag.(eigs),
        modulus=abs.(eigs),
        mean_K_diag=[i <= size(ssk.K_gain, 1) && i <= size(ssk.K_gain, 2) ? Float64(ssk.K_gain[i, i]) : NaN for i in 1:n],
    )
end

function _coef_nt(prob::RationalInattentionProblem)
    m = size(prob.A, 1)
    sn = _safe_labels(prob.state_names, m, "state")
    return (
        state=sn,
        A_diag=Float64[prob.A[i, i] for i in 1:m],
        beta=fill(Float64(prob.beta), m),
        capacity=Vector{Union{Missing,Float64}}(fill(prob.capacity === nothing ? missing : Float64(prob.capacity), m)),
        omega=Vector{Union{Missing,Float64}}(fill(prob.omega === nothing ? missing : Float64(prob.omega), m)),
        units=fill(string(prob.units), m),
    )
end

function _coef_nt(sol::SimsKalmanSolution)
    m, k = size(sol.K_gain)
    sn = _safe_labels(sol.problem.state_names, m, "state")
    state = String[]; signal = Int[]; K_gain = Float64[]
    for j in 1:k, i in 1:m
        push!(state, sn[i]); push!(signal, j); push!(K_gain, Float64(sol.K_gain[i, j]))
    end
    if isempty(K_gain)
        return (state=["none"], signal=[0], K_gain=[0.0], omega=[Float64(sol.omega)],
                capacity_bits=[Float64(sol.capacity_bits)], signal_rank=[sol.signal_rank],
                expected_loss=[Float64(sol.expected_loss)])
    end
    len = length(K_gain)
    return (state=state, signal=signal, K_gain=K_gain,
            omega=fill(Float64(sol.omega), len),
            capacity_bits=fill(Float64(sol.capacity_bits), len),
            signal_rank=fill(sol.signal_rank, len),
            expected_loss=fill(Float64(sol.expected_loss), len))
end

function _coef_nt(sol::DynamicRISolution)
    return (
        period=collect(1:sol.T_path),
        omega=Float64.(collect(sol.omega_path)),
        capacity_bits=Float64.(collect(sol.capacity_bits_path)),
        capacity_nats=Float64.(collect(sol.capacity_nats_path)),
        signal_rank=Int.(collect(sol.signal_rank_path)),
        converged=fill(sol.converged, sol.T_path),
    )
end

function _coef_nt(r::RIEstimationResult; level::Real=default_ci_level(r))
    lv = _validate_conf_level(level)
    isempty(r.params) && return (
        term=["omega"], estimate=[Float64(r.omega)], std_error=[NaN],
        stat=[NaN], p_value=[NaN], ci_lower=[NaN], ci_upper=[NaN],
    )
    if r.method === :bayes && size(r.draws, 1) >= 2
        k = length(r.params)
        alpha_lv = 1.0 - Float64(lv)
        est = Float64.(r.params)
        se = Float64.(r.stderr)
        ci_lo = Float64[Float64(quantile(@view(r.draws[:, j]), alpha_lv / 2)) for j in 1:k]
        ci_hi = Float64[Float64(quantile(@view(r.draws[:, j]), 1.0 - alpha_lv / 2)) for j in 1:k]
        stat = Float64[(!isfinite(se[j]) || se[j] <= 0.0 || !isfinite(est[j])) ? NaN : est[j] / se[j] for j in 1:k]
        pval = [isfinite(stat[j]) ? 2.0 * ccdf(Normal(), abs(stat[j])) : NaN for j in 1:k]
        return (
            term=copy(r.param_names),
            estimate=est,
            std_error=se,
            stat=stat,
            p_value=pval,
            ci_lower=ci_lo,
            ci_upper=ci_hi,
        )
    end
    return _coef_nt_simple(r.param_names, r.params, r.stderr, :z, 0; level=lv)
end

function _coef_nt(r::CGTestResult)
    t_alpha = (!isfinite(r.se_alpha) || r.se_alpha <= 0.0 || !isfinite(r.alpha)) ? NaN : Float64(r.alpha / r.se_alpha)
    dof_r = max(1, r.n_obs - 2)
    p_alpha = isfinite(t_alpha) ? 2.0 * ccdf(TDist(dof_r), abs(t_alpha)) : NaN
    return (
        parameter=["alpha", "beta_cg"],
        estimate=[Float64(r.alpha), Float64(r.beta_cg)],
        std_error=[Float64(r.se_alpha), Float64(r.se_cg)],
        t_stat=[t_alpha, Float64(r.t_stat)],
        p_value=[p_alpha, Float64(r.pvalue)],
        implied_gain=[Float64(r.implied_gain), Float64(r.implied_gain)],
        implied_capacity=[Float64(r.implied_capacity), Float64(r.implied_capacity)],
    )
end

function _coef_nt(prob::MultiBlockRIProblem)
    K = length(prob.blocks)
    return (
        block=String[string(nm) for nm in prob.block_names],
        n_states=Int[size(b.A, 1) for b in prob.blocks],
        n_shocks=Int[size(b.B, 2) for b in prob.blocks],
        strategic_complementarity=Float64.(prob.strategic_complementarities),
        horizon=fill(prob.horizon, K),
    )
end

function _coef_nt(r::MultiBlockRISolution)
    H = size(r.price_irfs[1], 1)
    return (
        horizon=collect(0:(H - 1)),
        agg_price_irf=Float64.(collect(r.agg_price_irf)),
        idio_price_irf=Float64.(collect(r.idio_price_irf)),
        real_output_irf=Float64.(collect(r.real_output_irf)),
        kappa_agg=fill(Float64(r.kappa_agg), H),
        kappa_idio=fill(Float64(r.kappa_idio), H),
        omega=fill(Float64(r.omega), H),
    )
end

function _coef_nt(sol::RIDiscreteChoiceSolution)
    J, S = size(sol.cond_probs)
    state = Int[]; action = Int[]; payoff = Float64[]; cond_prob = Float64[]; uncond_prob = Float64[]
    for j in 1:J, s in 1:S
        push!(state, s); push!(action, j)
        push!(payoff, Float64(sol.payoffs[j, s]))
        push!(cond_prob, Float64(sol.cond_probs[j, s]))
        push!(uncond_prob, Float64(sol.uncond_probs[j]))
    end
    return (; state, action, payoff, cond_prob, uncond_prob)
end

function _coef_nt(d::RIIIADiagnostic)
    return (
        diagnostic=["IIA Violation"],
        max_iia_violation=[Float64(d.max_iia_violation)],
        cond_odds_ratio_max_diff=[Float64(d.cond_odds_ratio_max_diff)],
        base_info_bits=[Float64(d.base_solution.mutual_info_bits)],
        expanded_info_bits=[Float64(d.expanded_solution.mutual_info_bits)],
    )
end

function _coef_nt(m::RILogitModel; level::Real=default_ci_level(m))
    _validate_conf_level(level)
    K = length(m.beta)
    Kp1 = K + 1
    names = vcat(_safe_labels(m.varnames, K, "x"), ["omega"])
    est = vcat(Float64.(m.beta), [Float64(m.omega)])
    se = size(m.vcov_mat) == (Kp1, Kp1) ?
        _diag_se(m.vcov_mat, Kp1) :
        fill(NaN, Kp1)
    return _coef_nt_simple(names, est, se, :z, 0; level=level)
end

# ─────────────────────────────────────────────────────────────────────────────
# Public configurable coefficient table (CI-01 / #936)
# ─────────────────────────────────────────────────────────────────────────────

"""
    coef_table(m; conf_level=default_ci_level(m)) -> NamedTuple

Return a `Tables.jl`-compatible `NamedTuple` (convertible directly via
`DataFrame(coef_table(m; conf_level=...))`) of parameter estimates, standard errors,
test statistics, p-values, and confidence/credible interval bounds `(ci_lower, ci_upper)`
evaluated at `conf_level ∈ (0, 1)`.

By default `conf_level = default_ci_level(m)`:
- `0.68` ([`DEFAULT_CI_MACRO`](@ref)) for macroeconometric, time-series, dynamic,
  Bayesian, and LP-DiD results.
- `0.90` ([`DEFAULT_CI_MICRO`](@ref)) for microeconometric, cross-sectional, discrete-choice,
  count, quantile, micro-panel, RDD, systems, and non-LP DiD results (or the estimation-time
  confidence level stored on the result).

# Examples
```julia
m = estimate_reg(y, X)
DataFrame(coef_table(m))                    # 90% CIs (default for RegModel)
DataFrame(coef_table(m; conf_level=0.95))   # 95% CIs
```
"""
function coef_table(m; conf_level::Real=default_ci_level(m))
    lv = _validate_conf_level(conf_level)
    if m isa QuantileFactorPanelModel
        return _qfm_pan_coef_nt(m; level=lv)
    elseif applicable(_coef_nt, m)
        # Prefer the level-parameterized method when available
        if hasmethod(_coef_nt, Tuple{typeof(m)}, (:level,))
            return _coef_nt(m; level=lv)
        end
        return _coef_nt(m)
    else
        # Fallback for any StatsAPI model implementing coef/stderror/confint
        b = Float64.(vec(collect(coef(m))))
        s_raw = Float64.(vec(collect(stderror(m))))
        s = Float64[(!isfinite(s_raw[i]) || s_raw[i] <= 0.0) ? NaN : s_raw[i] for i in eachindex(s_raw)]
        ci = StatsAPI.confint(m; level=lv)
        stat = Float64[(!isfinite(s[i]) || !isfinite(b[i])) ? NaN : b[i] / s[i] for i in eachindex(b)]
        pval = Float64[isnan(z) ? NaN : 2 * (1 - cdf(Normal(), abs(z))) for z in stat]
        ci_lo = Float64[(!isfinite(s[i]) || !isfinite(b[i])) ? NaN : Float64(ci[i, 1]) for i in eachindex(b)]
        ci_hi = Float64[(!isfinite(s[i]) || !isfinite(b[i])) ? NaN : Float64(ci[i, 2]) for i in eachindex(b)]
        names = hasproperty(m, :varnames) && getproperty(m, :varnames) isa AbstractVector{<:AbstractString} &&
                length(getproperty(m, :varnames)) == length(b) ?
                String.(getproperty(m, :varnames)) :
                ["x$i" for i in eachindex(b)]
        return (
            term=names,
            estimate=b,
            std_error=s,
            stat=stat,
            p_value=pval,
            ci_lower=ci_lo,
            ci_upper=ci_hi,
        )
    end
end

const _V110_TABLE_TYPES = (
    QuantileFactorModel, QFMICResult, QuantileFactorGrid, QFMSpanningResult,
    QFMLoadingConstancyTest, GrowthAtRiskResult, QuantileVARModel,
    QuantileImpulseResponse, QuantileFAVAR, VBQuantileFAVARPosterior,
    FHLZModel, OnatskiQTestResult, AhnHorensteinResult, OnatskiEDResult,
    CointegratedGDFM, BandPassGDFMResult, EurocoinResult, SpectralFEVDResult,
    TimeVaryingGDFM, GDFMNowcastResult,
    ICASVARResult, NonGaussianMLResult, NonGaussianGMMResult, LewisTVVResult,
    MarkovSwitchingSVARResult, GARCHSVARResult, SmoothTransitionSVARResult,
    ExternalVolatilitySVARResult, SVSVARResult, MaxShareResult,
    AriasSVARResult, UhligSVARResult, BayesianSetIdentifiedSVAR,
    SignIdentifiedSet, RobustBayesResult, IdentifiabilityTestResult,
    LMSSVARResult, SVARHypothesisTest, NonGaussianDiagnostics,
    LanneLuotoGMMResult, GMMMomentSelectionResult, SVARMAModel,
    FundamentalnessTestResult, SufficientInformationTestResult,
    ABCDSystem, InvertibilityResult, InnovationsRepresentation,
    ShockRecoverabilityResult, DSGEVARIRFAudit, DSGEVARPrior,
    DSGEVARLambdaProfile, DSGEVARPosterior,
    SteadyStateKalman, RationalInattentionProblem, SimsKalmanSolution,
    DynamicRISolution, RIEstimationResult, CGTestResult,
    MultiBlockRIProblem, MultiBlockRISolution,
    RIDiscreteChoiceSolution, RIIIADiagnostic, RILogitModel,
)

for MT in _V110_TABLE_TYPES
    @eval Tables.istable(::Type{<:$MT}) = true
    @eval Tables.columnaccess(::Type{<:$MT}) = true
    @eval Tables.rowaccess(::Type{<:$MT}) = true
    @eval Tables.columns(m::$MT) = _coef_nt(m)
    @eval Tables.rows(m::$MT) = Tables.rows(Tables.columns(m))
    @eval Tables.schema(m::$MT) = Tables.schema(_coef_nt(m))
end

# ─────────────────────────────────────────────────────────────────────────────
# long_table — tidy/long views of array-valued results
# ─────────────────────────────────────────────────────────────────────────────

"""
    long_table(result) -> DataFrame

Return a tidy (long) table with one row per cell of an array-valued result.
Every returned table carries explicit index columns so downstream scripts are
uniform across result types.

| Result type | Columns |
|---|---|
| `ImpulseResponse` | `horizon, variable, shock, value, lower, upper` |
| `BayesianImpulseResponse` | `horizon, variable, shock, value, lower, upper` |
| `FEVD` | `horizon, variable, shock, value` |
| `BayesianFEVD` | `horizon, variable, shock, value, lower, upper` |
| `LPImpulseResponse` | `horizon, variable, shock, value, se, lower, upper` |
| `LPFEVD` | `horizon, variable, shock, value, se, lower, upper` |
| `HistoricalDecomposition` | `time, variable, shock, value` |
| `BayesianHistoricalDecomposition` | `time, variable, shock, value, lower, upper` |
| `AbstractForecastResult` (VAR/BVAR/VECM/LP) | `horizon, variable, value, lower, upper` |
| `MIDASForecast` | `horizon, variable, value, se, lower, upper` (direct `h`) |
| ordered `marginal_effects` NamedTuple | `variable, category, estimate, std_error, ...` |
| `QuantileImpulseResponse` | `horizon, variable, shock, tau, value, lower, upper` |
| `QuantileFactorModel` / `QuantileFactorGrid` | `(tau), variable, factor, loading, std_error, pseudo_r2` |
| `GrowthAtRiskResult` | `time, tau, fitted_quantile, gar, expected_shortfall, actual` |
| `QuantileFAVAR` / `VBQuantileFAVARPosterior` | `tau, variable, component, estimate` |
| `FHLZModel` / `CointegratedGDFM` | `horizon, variable, shock, value` |
| `BandPassGDFMResult` / `TimeVaryingGDFM` | `time, variable/factor, ...` |
| `SpectralFEVDResult` | `variable, shock, share, power_band` |
| `DSGEVARIRFAudit` / `ShockRecoverabilityResult` | `horizon/lead, variable/shock, ...` |
| `DynamicRISolution` / `RIDiscreteChoiceSolution` | `period/state, ..., value` |

IRF horizons are 0-based (`0:H-1`); forecast and FEVD horizons are 1-based (`1:H`);
time-indexed tables use column name `:time`. `lower`/`upper` are `missing` when the
result carries no uncertainty bands (`ci_type == :none` / `ci_method == :none`). The
result is a `DataFrame`, so it round-trips directly to CSV via [`write_csv`](@ref) or to
any Tables.jl sink.

```julia
model = estimate_var(Y, 2)
irf = compute_irf(model, compute_Q(model, :cholesky; horizon=20), 20)
df = long_table(irf)     # (horizon, variable, shock, value, lower, upper)
```
"""
function long_table end

function long_table(irf::ImpulseResponse)
    H = size(irf.values, 1)
    nv = length(irf.variables)
    ns = length(irf.shocks)
    has_ci = irf.ci_type != :none
    horizon = Int[]
    variable = String[]
    shock = String[]
    value = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h - 1)
        push!(variable, irf.variables[v])
        push!(shock, irf.shocks[s])
        push!(value, irf.values[h, v, s])
        push!(lower, has_ci ? irf.ci_lower[h, v, s] : missing)
        push!(upper, has_ci ? irf.ci_upper[h, v, s] : missing)
    end
    return DataFrame(; horizon, variable, shock, value, lower, upper)
end

function long_table(irf::BayesianImpulseResponse)
    H = size(irf.point_estimate, 1)
    nv = length(irf.variables)
    ns = length(irf.shocks)
    nq = size(irf.quantiles, 4)
    horizon = Int[]
    variable = String[]
    shock = String[]
    value = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h - 1)
        push!(variable, irf.variables[v])
        push!(shock, irf.shocks[s])
        push!(value, irf.point_estimate[h, v, s])
        push!(lower, nq > 0 ? irf.quantiles[h, v, s, 1] : missing)
        push!(upper, nq > 0 ? irf.quantiles[h, v, s, nq] : missing)
    end
    return DataFrame(; horizon, variable, shock, value, lower, upper)
end

function long_table(f::FEVD)
    nv, ns, H = size(f.proportions)     # (variable, shock, horizon)
    horizon = Int[]
    variable = String[]
    shock = String[]
    value = Float64[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h)
        push!(variable, f.variables[v])
        push!(shock, f.shocks[s])
        push!(value, f.proportions[v, s, h])
    end
    return DataFrame(; horizon, variable, shock, value)
end

function long_table(irf::LPImpulseResponse)
    H1, nresp = size(irf.values)         # (horizon 0..H stored in rows, response)
    horizon = Int[]
    variable = String[]
    shock = String[]
    value = Float64[]
    se = Float64[]
    lower = Float64[]
    upper = Float64[]
    for h in 1:H1, v in 1:nresp
        push!(horizon, h - 1)
        push!(variable, irf.response_vars[v])
        push!(shock, irf.shock_var)
        push!(value, irf.values[h, v])
        push!(se, irf.se[h, v])
        push!(lower, irf.ci_lower[h, v])
        push!(upper, irf.ci_upper[h, v])
    end
    return DataFrame(; horizon, variable, shock, value, se, lower, upper)
end

function long_table(f::AbstractForecastResult)
    # Univariate forecasts (ARIMA/Volatility) store an h-vector; multivariate ones a (h, n)
    # matrix. Reshape to a common (h, n) so a single implementation covers both.
    _as_mat(x) = x isa AbstractVector ? reshape(x, :, 1) : x
    pf = _as_mat(point_forecast(f))
    H, nv = size(pf)
    names = if f isa LPForecast
        String[(1 <= rv <= length(f.varnames)) ? f.varnames[rv] : "y$rv" for rv in f.response_vars]
    elseif hasproperty(f, :varnames) && length(f.varnames) == nv
        f.varnames
    else
        ["y$i" for i in 1:nv]
    end
    has_ci = !((hasproperty(f, :ci_method) && getproperty(f, :ci_method) === :none) ||
               (hasproperty(f, :ci_type) && getproperty(f, :ci_type) === :none))
    lo = has_ci ? _as_mat(lower_bound(f)) : nothing
    up = has_ci ? _as_mat(upper_bound(f)) : nothing
    has_ci = has_ci && lo !== nothing && size(lo) == size(pf)
    fc_dts = forecast_dates(f)
    has_dt = fc_dts !== nothing && length(fc_dts) == H
    horizon = Int[]
    date = String[]
    variable = String[]
    value = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    for h in 1:H, v in 1:nv
        push!(horizon, h)
        has_dt && push!(date, fc_dts[h])
        push!(variable, names[v])
        push!(value, pf[h, v])
        push!(lower, has_ci ? lo[h, v] : missing)
        push!(upper, has_ci ? up[h, v] : missing)
    end
    return has_dt ?
        DataFrame(; horizon, date, variable, value, lower, upper) :
        DataFrame(; horizon, variable, value, lower, upper)
end

# MIDASForecast — direct h-step forecast: single-element vectors plus the TRUE direct
# horizon. The generic method would size H from the array (length 1) and mislabel the
# row horizon=1; label f.horizon instead and carry the prediction se. (#867)
function long_table(f::MIDASForecast)
    n = length(f.forecast)
    horizon = n == 1 ? [Int(f.horizon)] : collect(1:n)
    fc_dts = forecast_dates(f)
    variable = fill("y1", n)
    value = Float64.(collect(f.forecast))
    se = Float64.(collect(f.se))
    lower = Float64.(collect(f.ci_lower))
    upper = Float64.(collect(f.ci_upper))
    if fc_dts !== nothing && length(fc_dts) == n
        return DataFrame(; horizon, date=copy(fc_dts), variable, value, se, lower, upper)
    end
    return DataFrame(; horizon, variable, value, se, lower, upper)
end

function long_table(f::GARCHMIDASForecast)
    horizon = collect(1:f.horizon)
    fc_dts = forecast_dates(f)
    if fc_dts !== nothing && length(fc_dts) == f.horizon
        return DataFrame(
            horizon = horizon,
            date = copy(fc_dts),
            forecast = Float64.(f.forecast),
            long_run = Float64.(f.long_run),
            short_run = Float64.(f.short_run),
        )
    end
    return DataFrame(
        horizon = horizon,
        forecast = Float64.(f.forecast),
        long_run = Float64.(f.long_run),
        short_run = Float64.(f.short_run),
    )
end

function long_table(f::MGARCHForecast)
    H, n = f.horizon, f.n
    fc_dts = forecast_dates(f)
    has_dt = fc_dts !== nothing && length(fc_dts) == H
    horizon = Int[]
    date = String[]
    var_i = Int[]
    var_j = Int[]
    value = Float64[]
    for h in 1:H, i in 1:n, j in 1:n
        push!(horizon, h)
        has_dt && push!(date, fc_dts[h])
        push!(var_i, i)
        push!(var_j, j)
        push!(value, Float64(f.covariance[i, j, h]))
    end
    return has_dt ? DataFrame(; horizon, date, var_i, var_j, value) :
                    DataFrame(; horizon, var_i, var_j, value)
end

# HistoricalDecomposition — shock contributions in the same (time, variable, shock,
# value) long shape as FEVD. (#862)
function long_table(hd::HistoricalDecomposition)
    Teff, nv, ns = size(hd.contributions)     # (time, variable, shock)
    has_dt = hd.dates !== nothing && length(hd.dates) == Teff
    time = Int[]
    date = String[]
    variable = String[]
    shock = String[]
    value = Float64[]
    for t in 1:Teff, v in 1:nv, s in 1:ns
        push!(time, t)
        has_dt && push!(date, hd.dates[t])
        push!(variable, hd.variables[v])
        push!(shock, hd.shock_names[s])
        push!(value, hd.contributions[t, v, s])
    end
    return has_dt ? DataFrame(; time, date, variable, shock, value) :
                    DataFrame(; time, variable, shock, value)
end

function long_table(hd::BayesianHistoricalDecomposition)
    Teff, nv, ns = size(hd.point_estimate)    # (time, variable, shock)
    nq = size(hd.quantiles, 4)
    has_dt = hd.dates !== nothing && length(hd.dates) == Teff
    time = Int[]
    date = String[]
    variable = String[]
    shock = String[]
    value = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    for t in 1:Teff, v in 1:nv, s in 1:ns
        push!(time, t)
        has_dt && push!(date, hd.dates[t])
        push!(variable, hd.variables[v])
        push!(shock, hd.shock_names[s])
        push!(value, hd.point_estimate[t, v, s])
        push!(lower, nq > 0 ? hd.quantiles[t, v, s, 1] : missing)
        push!(upper, nq > 0 ? hd.quantiles[t, v, s, nq] : missing)
    end
    return has_dt ? DataFrame(; time, date, variable, shock, value, lower, upper) :
                    DataFrame(; time, variable, shock, value, lower, upper)
end

# BayesianFEVD — same (horizon, variable, shock) keys as FEVD plus the outer
# posterior-quantile interval. (#864)
function long_table(f::BayesianFEVD)
    nv, ns, H = size(f.point_estimate)        # (variable, shock, horizon)
    nq = size(f.quantiles, 4)
    horizon = Int[]
    variable = String[]
    shock = String[]
    value = Float64[]
    lower = Union{Missing,Float64}[]
    upper = Union{Missing,Float64}[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h)
        push!(variable, f.variables[v])
        push!(shock, f.shocks[s])
        push!(value, f.point_estimate[v, s, h])
        push!(lower, nq > 0 ? f.quantiles[v, s, h, 1] : missing)
        push!(upper, nq > 0 ? f.quantiles[v, s, h, nq] : missing)
    end
    return DataFrame(; horizon, variable, shock, value, lower, upper)
end

# LPFEVD — same (horizon, variable, shock) keys as FEVD; value is the
# bias-corrected headline estimate with bootstrap se/CI. (#865)
function long_table(f::LPFEVD)
    vals = f.bias_correction ? f.bias_corrected : f.proportions
    nv, ns, H = size(vals)                    # (variable, shock, horizon)
    horizon = Int[]
    variable = String[]
    shock = String[]
    value = Float64[]
    se = Float64[]
    lower = Float64[]
    upper = Float64[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h)
        push!(variable, f.variables[v])
        push!(shock, f.shocks[s])
        push!(value, vals[v, s, h])
        push!(se, f.se[v, s, h])
        push!(lower, f.ci_lower[v, s, h])
        push!(upper, f.ci_upper[v, s, h])
    end
    return DataFrame(; horizon, variable, shock, value, se, lower, upper)
end

# Ordered-model `marginal_effects` returns a bare NamedTuple (no display struct),
# so it cannot be a Tables.jl source (that would pirate Base.NamedTuple) — expose
# the same long (variable, category) shape via `long_table` instead. All J
# categories are kept: ordered AMEs have no base normalization. (#863)
function long_table(nt::NamedTuple{(:effects, :se, :varnames, :categories)})
    cols = _marginal_effects_long(
        nt.effects, nt.se, nt.varnames, nt.categories; skip_first=false,
    )
    return DataFrame(; cols...)
end

function long_table(irf::QuantileImpulseResponse)
    H, nv, ns = size(irf.values)
    vn = _safe_labels(irf.variables, nv, "var")
    sn = _safe_labels(irf.shocks, ns, "shock")
    has_ci = irf.ci_type != :none
    horizon = Int[]; variable = String[]; shock = String[]; tau = Float64[]
    value = Float64[]; lower = Union{Missing,Float64}[]; upper = Union{Missing,Float64}[]
    ci_type = Symbol[]; conf_level = Float64[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h - 1); push!(variable, vn[v]); push!(shock, sn[s])
        push!(tau, Float64(irf.tau_profile[min(h, end)]))
        push!(value, Float64(irf.values[h, v, s]))
        push!(lower, has_ci ? Float64(irf.ci_lower[h, v, s]) : missing)
        push!(upper, has_ci ? Float64(irf.ci_upper[h, v, s]) : missing)
        push!(ci_type, irf.ci_type)
        push!(conf_level, Float64(irf.conf_level))
    end
    return DataFrame(; horizon, variable, shock, tau, value, lower, upper, ci_type, conf_level)
end

long_table(m::QuantileFactorModel) = DataFrame(_coef_nt(m))

function long_table(g::QuantileFactorGrid)
    tau = Float64[]; variable = String[]; factor = Int[]; loading = Float64[]; r_at_tau = Int[]
    for (ti, m) in enumerate(g.models)
        N, r = size(m.loadings)
        vn = _safe_labels(m.varnames, N, "var")
        t = Float64(g.taus[ti]); rk = g.r_by_tau[ti]
        for k in 1:r, j in 1:N
            push!(tau, t); push!(variable, vn[j]); push!(factor, k)
            push!(loading, Float64(m.loadings[j, k])); push!(r_at_tau, rk)
        end
    end
    return DataFrame(; tau, variable, factor, loading, r_at_tau)
end

function long_table(g::GrowthAtRiskResult)
    Teff, nq = size(g.fitted_quantiles)
    act = length(g.actual_target) == Teff ? g.actual_target : fill(NaN, Teff)
    has_dt = g.dates !== nothing && length(g.dates) == Teff
    time = Int[]; date = String[]; tau = Float64[]; fitted_quantile = Float64[]
    gar = Float64[]; expected_shortfall = Float64[]; actual = Float64[]
    for q in 1:nq, t in 1:Teff
        push!(time, t)
        has_dt && push!(date, g.dates[t])
        push!(tau, Float64(g.taus[min(q, end)]))
        push!(fitted_quantile, Float64(g.fitted_quantiles[t, q]))
        push!(gar, Float64(g.gar[t]))
        push!(expected_shortfall, Float64(g.expected_shortfall[t]))
        push!(actual, Float64(act[t]))
    end
    return has_dt ?
        DataFrame(; time, date, tau, fitted_quantile, gar, expected_shortfall, actual) :
        DataFrame(; time, tau, fitted_quantile, gar, expected_shortfall, actual)
end

function long_table(m::QuantileFAVAR)
    tau = Float64[]; variable = String[]; component = String[]; estimate = Float64[]
    N = size(m.X_panel, 2)
    pvn = _safe_labels(m.panel_varnames, N, "panel")
    for (ti, t) in enumerate(m.taus)
        L = m.loadings_list[ti]; Ly = m.lambda_y_list[ti]
        for k in 1:size(L, 2), i in 1:size(L, 1)
            push!(tau, Float64(t)); push!(variable, pvn[min(i, end)])
            push!(component, "factor_$k"); push!(estimate, Float64(L[i, k]))
        end
        for k in 1:size(Ly, 2), i in 1:size(Ly, 1)
            push!(tau, Float64(t)); push!(variable, pvn[min(i, end)])
            push!(component, "key_$k"); push!(estimate, Float64(Ly[i, k]))
        end
    end
    return DataFrame(; tau, variable, component, estimate)
end

function long_table(m::VBQuantileFAVARPosterior)
    tau = Float64[]; variable = String[]; component = String[]; estimate = Float64[]
    N = size(m.X_panel, 2)
    pvn = _safe_labels(m.panel_varnames, N, "panel")
    for (ti, t) in enumerate(m.taus)
        L = m.loadings_mean[ti]; Ly = m.lambda_y_mean[ti]
        for k in 1:size(L, 2), i in 1:size(L, 1)
            push!(tau, Float64(t)); push!(variable, pvn[min(i, end)])
            push!(component, "factor_$k"); push!(estimate, Float64(L[i, k]))
        end
        for k in 1:size(Ly, 2), i in 1:size(Ly, 1)
            push!(tau, Float64(t)); push!(variable, pvn[min(i, end)])
            push!(component, "key_$k"); push!(estimate, Float64(Ly[i, k]))
        end
    end
    return DataFrame(; tau, variable, component, estimate)
end

long_table(m::FHLZModel) = DataFrame(_coef_nt(m))
long_table(m::CointegratedGDFM) = DataFrame(_coef_nt(m))

function long_table(r::BandPassGDFMResult)
    Teff, N = size(r.common_twosided)
    vn = _safe_labels(r.varnames, N, "var")
    time = Int[]; variable = String[]; twosided = Float64[]; onesided = Float64[]
    for j in 1:N, t in 1:Teff
        push!(time, t); push!(variable, vn[j])
        push!(twosided, Float64(r.common_twosided[t, j]))
        push!(onesided, Float64(r.common_onesided[t, j]))
    end
    return DataFrame(; time, variable, twosided, onesided)
end

long_table(r::SpectralFEVDResult) = DataFrame(_coef_nt(r))
long_table(m::TimeVaryingGDFM) = DataFrame(_coef_nt(m))

function long_table(a::DSGEVARIRFAudit)
    H, nv, ns = size(a.irf_dsge)
    vn = _safe_labels(a.obs_names, nv, "obs")
    sn = _safe_labels(a.shock_names, ns, "shock")
    horizon = Int[]; variable = String[]; shock = String[]
    dsge_irf = Float64[]; wold_best_irf = Float64[]; wold_id_irf = Float64[]; svar_irf = Float64[]
    for h in 1:H, v in 1:nv, s in 1:ns
        push!(horizon, h - 1); push!(variable, vn[v]); push!(shock, sn[s])
        push!(dsge_irf, Float64(a.irf_dsge[h, v, s]))
        push!(wold_best_irf, Float64(a.irf_wold_best[h, v, s]))
        push!(wold_id_irf, Float64(a.irf_wold_id[h, v, s]))
        push!(svar_irf, Float64(a.irf_svar[h, v, s]))
    end
    return DataFrame(; horizon, variable, shock, dsge_irf, wold_best_irf, wold_id_irf, svar_irf)
end

function long_table(r::ShockRecoverabilityResult)
    L, m = size(r.r2_matrix)
    sn = _safe_labels(r.shock_names, m, "shock")
    lead = Int[]; shock = String[]; r2 = Float64[]
    for l in 1:L, s in 1:m
        push!(lead, l - 1); push!(shock, sn[s]); push!(r2, Float64(r.r2_matrix[l, s]))
    end
    return DataFrame(; lead, shock, r2)
end

long_table(sol::DynamicRISolution) = DataFrame(_coef_nt(sol))
long_table(sol::RIDiscreteChoiceSolution) = DataFrame(_coef_nt(sol))

# ─────────────────────────────────────────────────────────────────────────────
# write_csv — export any Tables-compatible result or long_table to CSV
# ─────────────────────────────────────────────────────────────────────────────

# Coerce a result to a Tables.jl-compatible object: coefficient models and DataFrames
# are already tables; array-valued results route through long_table.
_tabular(x) = x
_tabular(x::ImpulseResponse) = long_table(x)
_tabular(x::BayesianImpulseResponse) = long_table(x)
_tabular(x::FEVD) = long_table(x)
_tabular(x::BayesianFEVD) = long_table(x)
_tabular(x::LPImpulseResponse) = long_table(x)
_tabular(x::LPFEVD) = long_table(x)
_tabular(x::HistoricalDecomposition) = long_table(x)
_tabular(x::BayesianHistoricalDecomposition) = long_table(x)
_tabular(x::AbstractForecastResult) = long_table(x)
_tabular(x::QuantileImpulseResponse) = long_table(x)
_tabular(x::QuantileFactorGrid) = long_table(x)
_tabular(x::GrowthAtRiskResult) = long_table(x)
_tabular(x::FHLZModel) = long_table(x)
_tabular(x::CointegratedGDFM) = long_table(x)
_tabular(x::BandPassGDFMResult) = long_table(x)
_tabular(x::SpectralFEVDResult) = long_table(x)
_tabular(x::TimeVaryingGDFM) = long_table(x)
_tabular(x::DSGEVARIRFAudit) = long_table(x)
_tabular(x::ShockRecoverabilityResult) = long_table(x)
_tabular(x::DynamicRISolution) = long_table(x)
_tabular(x::RIDiscreteChoiceSolution) = long_table(x)
_tabular(x::QuantileFAVAR) = long_table(x)
_tabular(x::VBQuantileFAVARPosterior) = long_table(x)
_tabular(x::StructuralLP) = long_table(x)

_csv_cell(::Missing) = ""
_csv_cell(::Nothing) = ""
_csv_cell(x::Real) = string(x)
function _csv_cell(x)
    s = string(x)
    return (occursin(',', s) || occursin('"', s) || occursin('\n', s) || occursin('\r', s)) ?
        '"' * replace(s, '"' => "\"\"") * '"' : s
end

"""
    write_csv(result, path) -> path

Write a result or data container to an RFC-4180 comma-separated file at `path`.
Coefficient-bearing models (`RegModel`, `LogitModel`, the PanelReg family,
`MarginalEffects`, `DIDResult`, …) are written as their coefficient table;
data containers (`TimeSeriesData`, `PanelData`, `CrossSectionData`, `IOData`,
`DataSummary`, `DataDiagnostic`) are written as their tabular columns; array-valued
results (`ImpulseResponse`, `FEVD`, `LPImpulseResponse`, forecasts) are written as
their [`long_table`](@ref). Any other Tables.jl-compatible object (a `DataFrame`,
a `NamedTuple` of vectors) is written as-is.

Header names and cell values containing a comma, double quote, carriage return, or
newline are quoted per RFC 4180 with embedded double quotes doubled (`""`). Uses
pure `Base` I/O — no `CSV.jl` or `DelimitedFiles` dependency.

```julia
m = estimate_reg(y, X)
# term,estimate,std_error,stat,p_value,ci_lower,ci_upper
write_csv(m, "coefficients.csv")
# or pass the result directly: write_csv(irf, "irf.csv")
write_csv(long_table(irf), "irf.csv")
```
"""
function write_csv(result, path::AbstractString)
    tbl = Tables.columns(_tabular(result))
    colnames = collect(Tables.columnnames(tbl))
    vecs = [Tables.getcolumn(tbl, nm) for nm in colnames]
    nrow = isempty(vecs) ? 0 : length(vecs[1])
    open(path, "w") do io
        println(io, join((_csv_cell(nm) for nm in colnames), ","))
        for i in 1:nrow
            println(io, join((_csv_cell(v[i]) for v in vecs), ","))
        end
    end
    return path
end
