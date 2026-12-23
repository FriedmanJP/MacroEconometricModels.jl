# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — report() displays (CF-21, #401)
#
# Every public result type speaks report() (publication-style tables via
# _pretty_table/_coef_table) with the honesty diagnostics — implementation
# error, spanning verdict, band polarity — carried into what users actually
# read. Base.show stays the cheap one-liner (types.jl); the rich content
# lives on report(io, x).

report(x::Union{AbstractCounterfactual,PolicyForecast,PolicyRule,PolicyLoss}; repro::Bool=false) =
    report(stdout, x; repro=repro)
report(io::IO, x::Union{AbstractCounterfactual,PolicyForecast,PolicyRule,PolicyLoss}; repro::Bool=false) =
    (show(IOContext(io, :repro => repro), x); nothing)

_cf_hsel(H::Int) = sort(unique(filter(<=(H), [1, 4, 8, 16, H])))

const _OPP_POLARITY_NOTE = "60/75/90% credible bands; rejection at LOWER levels is the conservative choice for a policymaker averse to non-optimality"

function report(io::IO, ce::PolicyCausalEffects{T}; repro::Bool=false) where {T}
    spec = Any["Source" string(ce.source);
               "Horizon H" (ce.H > 0 ? "$(ce.H) (h = 0..$(ce.H - 1))" : "0");
               "Shock columns n_s" n_shocks(ce);
               "Menu shape" (is_square(ce) ? "square (full news menu)" : "thin (identified subset)");
               "Draws" n_draws(ce)]
    _pretty_table(io, spec; title="Policy Causal Effects",
                  column_labels=["", ""], alignment=[:l, :r])
    n_show = min(n_shocks(ce), 5)
    vars = vcat(ce.outcomes, ce.instruments)
    mats = vcat(ce.Theta_x, ce.Theta_z)
    data = Matrix{Any}(undef, length(vars), 1 + n_show)
    for (v, sym) in enumerate(vars)
        data[v, 1] = string(sym)
        for k in 1:n_show
            data[v, k+1] = _fmt(mats[v][1, k])
        end
    end
    note = n_show < n_shocks(ce) ? " (first $n_show of $(n_shocks(ce)))" : ""
    _pretty_table(io, data; title="Impact responses (h = 0)$note",
                  column_labels=vcat(["Variable"], [ce.shock_labels[k] for k in 1:n_show]),
                  alignment=vcat([:l], fill(:r, n_show)))
    _manifest_footer(IOContext(io, :repro => repro), ce.manifest)
    return nothing
end

function report(io::IO, pc::PolicyCounterfactual{T}; repro::Bool=false) where {T}
    spec = Any["Rule / loss" pc.rule_name;
               "Horizon H" pc.H;
               "Draws used (failed)" "$(pc.n_draws_used) ($(pc.n_draws_failed))"]
    if !isnan(pc.loss_cf)
        spec = vcat(spec, Any["Loss baseline → counterfactual" "$(_fmt(pc.loss_base)) → $(_fmt(pc.loss_cf))";
                              "‖FOC‖ at optimum" _cf_fmt_diag(pc.foc_norm)])
    end
    _pretty_table(io, spec; title="Policy Counterfactual (McKay–Wolf)",
                  column_labels=["", ""], alignment=[:l, :r])

    hs = _cf_hsel(pc.H)
    has_b = pc.x_bands !== nothing
    for (i, sym) in enumerate(pc.outcomes)
        ncol = has_b ? 5 : 3
        data = Matrix{Any}(undef, length(hs), ncol)
        for (r, h) in enumerate(hs)
            data[r, 1] = h
            data[r, 2] = _fmt(pc.x_base[i][h])
            data[r, 3] = _fmt(pc.x_cf[i][h])
            if has_b
                data[r, 4] = _fmt(pc.x_bands[i][h, 1])
                data[r, 5] = _fmt(pc.x_bands[i][h, end])
            end
        end
        _pretty_table(io, data; title="$(sym)",
                      column_labels=has_b ? ["Horizon", "Baseline", "Counterfactual", "Lower", "Upper"] :
                                    ["Horizon", "Baseline", "Counterfactual"],
                      alignment=fill(:r, ncol))
    end
    has_zb = pc.z_bands !== nothing
    for (k, sym) in enumerate(pc.instruments)
        ncol = has_zb ? 5 : 3
        data = Matrix{Any}(undef, length(hs), ncol)
        for (r, h) in enumerate(hs)
            data[r, 1] = h
            data[r, 2] = _fmt(pc.z_base[k][h])
            data[r, 3] = _fmt(pc.z_cf[k][h])
            if has_zb
                data[r, 4] = _fmt(pc.z_bands[k][h, 1])
                data[r, 5] = _fmt(pc.z_bands[k][h, end])
            end
        end
        _pretty_table(io, data; title="$(sym) (instrument)",
                      column_labels=has_zb ? ["Horizon", "Baseline", "Counterfactual", "Lower", "Upper"] :
                                    ["Horizon", "Baseline", "Counterfactual"],
                      alignment=fill(:r, ncol))
    end

    # diagnostics block — the MW honesty signal must be un-missable
    n_show = min(length(pc.nu), 8)
    nud = Matrix{Any}(undef, n_show, 2)
    for k in 1:n_show
        nud[k, 1] = pc.shock_labels[k]
        nud[k, 2] = _fmt(pc.nu[k])
    end
    _pretty_table(io, nud;
                  title="Enforcing shock vector ν*" *
                        (n_show < length(pc.nu) ? " (first $n_show of $(length(pc.nu)))" : ""),
                  column_labels=["Shock", "ν"], alignment=[:l, :r])
    verdict = _yesno(pc.spanned)
    _show_note(io, "Rule enforceable within shock span: $verdict (rel. residual = $(_cf_fmt_diag(pc.rel_residual)))")
    pc.spanned || _show_note(io, "Warning: the counterfactual is a best approximation — inspect error_path.")
    return nothing
end

function report(io::IO, r::OPPResult{T}; repro::Bool=false) where {T}
    origin = isempty(r.origin) ? "—" : r.origin
    spec = Any["Forecast origin" origin;
               "Horizon H" r.H;
               "Loss announced → perturbed" "$(_fmt(r.loss_base)) → $(_fmt(r.loss_opp))";
               "‖gradient‖ (FOC statistic)" _cf_fmt_diag(norm(r.gradient))]
    if r.delta_draws !== nothing && isfinite(r.wald_stat)
        spec = vcat(spec, Any["Joint Wald χ²($(r.wald_df))" "$(_fmt(r.wald_stat)) (p = $(_format_pvalue(r.pvalue)))"])
    end
    _pretty_table(io, spec; title="Optimal Policy Perturbation (Barnichon–Mesters)",
                  column_labels=["", ""], alignment=[:l, :r])
    n_s = length(r.delta)
    if r.bands === nothing
        data = Matrix{Any}(undef, n_s, 2)
        for k in 1:n_s
            data[k, 1] = r.shock_labels[k]
            data[k, 2] = _fmt(r.delta[k])
        end
        _pretty_table(io, data; title="OPP δ* (plug-in)",
                      column_labels=["Shock Direction", "δ"], alignment=[:l, :r])
    else
        lv = sort(collect(keys(r.bands)))
        data = Matrix{Any}(undef, n_s, 3 + 2 * length(lv) + 1)
        for k in 1:n_s
            data[k, 1] = r.shock_labels[k]
            data[k, 2] = _fmt(r.delta[k])
            data[k, 3] = _fmt(r.delta_plugin[k])
            for (j, l) in enumerate(lv)
                data[k, 2+2j] = _fmt(r.bands[l][k, 1])
                data[k, 3+2j] = _fmt(r.bands[l][k, 2])
            end
            data[k, end] = join([string(round(Int, 100l)) for l in lv if r.reject[l][k]], "/")
        end
        labels = vcat(["Shock Direction", "δ (Median)", "δ (Plug-in)"],
                      reduce(vcat, [["$(round(Int, 100l))% Low", "$(round(Int, 100l))% High"] for l in lv]),
                      ["Rejects At"])
        _pretty_table(io, data; title="OPP δ* with credible bands ($(size(r.delta_draws, 2)) sims, $(r.n_failed) failed)",
                      column_labels=labels, alignment=vcat([:l], fill(:r, size(data, 2) - 2), [:l]))
        _show_note(io, string("Note: ", _OPP_POLARITY_NOTE, "."))
    end
    _manifest_footer(IOContext(io, :repro => repro), r.manifest)
    return nothing
end

function report(io::IO, sq::OPPSequence{T}; repro::Bool=false) where {T}
    n_s, n_d = size(sq.delta)
    ok = [t for t in 1:n_d if all(isfinite, @view(sq.delta[:, t]))]
    spec = Any["Loss" sq.loss_name;
               "Dates (valid)" "$n_d ($(length(ok)))";
               "Shock directions" n_s]
    _pretty_table(io, spec; title="OPP Sequence", column_labels=["", ""],
                  alignment=[:l, :r])
    if sq.reject !== nothing && !isempty(ok)
        lv = sort(collect(keys(sq.reject)))
        data = Matrix{Any}(undef, length(lv), 2)
        for (j, l) in enumerate(lv)
            share = count(t -> any(@view(sq.reject[l][:, t])), ok) / length(ok)
            data[j, 1] = "$(round(Int, 100l))%"
            data[j, 2] = _fmt(100 * share) * "%"
        end
        _pretty_table(io, data; title="Share of dates rejecting optimality",
                      column_labels=["Band Level", "Share"], alignment=[:l, :r])
        _show_note(io, string("Note: ", _OPP_POLARITY_NOTE, "."))
    end
    if !isempty(ok)
        mags = [(maximum(abs, @view(sq.delta[:, t])), t) for t in ok]
        top = sort(mags; rev=true)[1:min(3, length(mags))]
        data = Matrix{Any}(undef, length(top), 2)
        for (j, (m, t)) in enumerate(top)
            data[j, 1] = sq.dates[t]
            data[j, 2] = _fmt(m)
        end
        _pretty_table(io, data; title="Largest |δ| episodes",
                      column_labels=["Date", "Max |δ|"], alignment=[:l, :r])
    end
    _manifest_footer(IOContext(io, :repro => repro), sq.manifest)
    return nothing
end

function report(io::IO, cm::CounterfactualMoments{T}; repro::Bool=false) where {T}
    n = length(cm.varnames)
    data = Matrix{Any}(undef, n, 4)
    for v in 1:n
        data[v, 1] = string(cm.varnames[v])
        data[v, 2] = _fmt(cm.sd_base[v])
        data[v, 3] = _fmt(cm.sd_cf[v])
        data[v, 4] = _fmt(cm.sd_base[v] > 0 ? cm.sd_cf[v] / cm.sd_base[v] : T(NaN))
    end
    band = cm.freq_band === nothing ? "" :
           " (band ω ∈ [$(_fmt(cm.freq_band[1])), $(_fmt(cm.freq_band[2]))])"
    _pretty_table(io, data; title="Second-Moment Counterfactual \"$(cm.policy_name)\"$band",
                  column_labels=["Variable", "SD Baseline", "SD Counterfactual", "Ratio"],
                  alignment=[:l, :r, :r, :r])
    if cm.sd_cf_bands !== nothing
        bd = Matrix{Any}(undef, n, 3)
        for v in 1:n
            bd[v, 1] = string(cm.varnames[v])
            bd[v, 2] = _fmt(cm.sd_cf_bands[v, 1])
            bd[v, 3] = _fmt(cm.sd_cf_bands[v, end])
        end
        _pretty_table(io, bd; title="SD Bands",
                      column_labels=["Variable", "Lower", "Upper"],
                      alignment=[:l, :r, :r])
    end
    tail = "VMA tail share (last 10 rows): $(_fmt(100 * cm.tail_share))%"
    _show_note(io, cm.tail_share > T(0.01) ?
        "Warning: $tail — the VMA sum has NOT converged; increase H." : tail)
    return nothing
end

function report(io::IO, sd::SpanningDiagnostic{T}; repro::Bool=false) where {T}
    verdict = sd.spanned ? "Data suffice — the model choice does not matter for this counterfactual" :
              "NOT spanned — the counterfactual loads on directions outside the empirical span"
    spec = Any["Verdict" verdict;
               "Loading inside empirical span" _fmt(sd.loading_inside);
               "Thin-solve rel. residual" _cf_fmt_diag(sd.rel_residual_emp)]
    _pretty_table(io, spec; title="Spanning Diagnostic (\"do we need a structural model?\")",
                  column_labels=["", ""], alignment=[:l, :r])
    data = Matrix{Any}(undef, length(sd.outcomes), 3)
    for (i, sym) in enumerate(sd.outcomes)
        data[i, 1] = string(sym)
        data[i, 2] = _fmt(sd.gap[i])
        data[i, 3] = _fmt(sd.gap_rel[i])
    end
    _pretty_table(io, data; title="Empirical-vs-model counterfactual gap",
                  column_labels=["Outcome", "Max |Gap|", "Relative L2 Gap"],
                  alignment=[:l, :r, :r])
    _manifest_footer(IOContext(io, :repro => repro), sd.manifest)
    return nothing
end

function report(io::IO, fs::ForecastSufficiency{T}; repro::Bool=false) where {T}
    spec = Any["Invertible (exact one-step)" _yesno(fs.invertible);
               "Max FEV ratio over h ≤ $(fs.H)" _fmt(maximum(fs.fev_ratio))]
    _pretty_table(io, spec; title="Forecast Sufficiency (invertibility laboratory)",
                  column_labels=["", ""], alignment=[:l, :r])
    data = Matrix{Any}(undef, length(fs.observables), 2)
    for (j, sym) in enumerate(fs.observables)
        data[j, 1] = string(sym)
        data[j, 2] = _fmt(fs.one_step_ratio[j])
    end
    _pretty_table(io, data; title="One-step FEV ratios (Wold / full information)",
                  column_labels=["Observable", "Ratio"], alignment=[:l, :r])
    _show_note(io, "Invertibility is sufficient, not necessary: ratios ≈ 1 are what counterfactuals require.")
    return nothing
end

function report(io::IO, mb::ModelBankMember{T}; repro::Bool=false) where {T}
    spec = Any["Model" mb.name;
               "Kept draws" size(mb.theta_draws, 1);
               "Log marginal likelihood" _fmt(mb.log_marglik);
               "Acceptance rate" _fmt(mb.acceptance_rate);
               "News horizons matched (H_news)" mb.H_news]
    _pretty_table(io, spec; title="Model Bank Member (IRF matching)",
                  column_labels=["", ""], alignment=[:l, :r])
    np = length(mb.param_names)
    data = Matrix{Any}(undef, np, 4)
    for p in 1:np
        v = @view mb.theta_draws[:, p]
        data[p, 1] = string(mb.param_names[p])
        data[p, 2] = _fmt(median(v))
        data[p, 3] = _fmt(quantile(v, 0.16))
        data[p, 4] = _fmt(quantile(v, 0.84))
    end
    _pretty_table(io, data; title="Posterior (limited-information)",
                  column_labels=["Parameter", "Median", "16%", "84%"],
                  alignment=[:l, :r, :r, :r])
    _manifest_footer(IOContext(io, :repro => repro), mb.manifest)
    return nothing
end

"""
    report([io::IO], members::AbstractVector{<:ModelBankMember};
           prior=fill(1 / length(members), length(members)))

Print a posterior model-probability table across a bank of estimated
[`ModelBankMember`](@ref) models.

# Arguments
- `io::IO=stdout`: destination output stream.
- `members::AbstractVector{<:ModelBankMember}`: estimated model-bank members.

# Keyword Arguments
- `prior::AbstractVector{<:Real}=fill(1 / length(members), length(members))`: nonnegative prior model weights forwarded to [`posterior_model_probs`](@ref).
"""
report(members::AbstractVector{<:ModelBankMember};
       prior::AbstractVector{<:Real}=fill(1 / length(members), length(members))) =
    report(stdout, members; prior=prior)
function report(io::IO, members::AbstractVector{<:ModelBankMember};
                prior::AbstractVector{<:Real}=fill(1 / length(members), length(members)))
    probs = posterior_model_probs(members; prior=prior)
    data = Matrix{Any}(undef, length(members), 3)
    for (j, m) in enumerate(members)
        data[j, 1] = m.name
        data[j, 2] = _fmt(m.log_marglik)
        data[j, 3] = _fmt(probs[j])
    end
    _pretty_table(io, data; title="Posterior Model Probabilities",
                  column_labels=["Model", "Log ML", "Probability"],
                  alignment=[:l, :r, :r])
    return nothing
end

function report(io::IO, ch::CounterfactualHistory{T}; repro::Bool=false) where {T}
    spec = Any["Policy" ch.policy_name;
               "Window" "$(first(ch.dates)) … $(last(ch.dates)) ($(length(ch.dates)) dates)";
               "Max per-date rel. residual" _cf_fmt_diag(maximum(ch.rel_residual; init=zero(T)));
               "Draws used (failed)" "$(ch.n_draws_used) ($(ch.n_draws_failed))"]
    _pretty_table(io, spec; title="Historical Counterfactual",
                  column_labels=["", ""], alignment=[:l, :r])
    n_v = length(ch.varnames)
    data = Matrix{Any}(undef, n_v, 4)
    for v in 1:n_v
        gapv = ch.cf[:, v] - ch.realized[:, v]
        data[v, 1] = string(ch.varnames[v])
        data[v, 2] = _fmt(sum(ch.realized[:, v]) / size(ch.realized, 1))
        data[v, 3] = _fmt(sum(ch.cf[:, v]) / size(ch.cf, 1))
        data[v, 4] = _fmt(maximum(abs, gapv))
    end
    _pretty_table(io, data; title="Realized vs counterfactual (window means)",
                  column_labels=["Variable", "Mean Realized", "Mean Counterfactual", "Max |Gap|"],
                  alignment=[:l, :r, :r, :r])
    return nothing
end

function report(io::IO, cr::ConstrainedOPPResult{T}; repro::Bool=false) where {T}
    bstr = isempty(cr.binding) ? "none" :
           (length(cr.binding) <= 4 ? join(cr.binding, ", ") :
            join(cr.binding[1:4], ", ") * " (+$(length(cr.binding) - 4) more)")
    spec = Any["Solver method" string(cr.method_used);
               "Warm-start feasible" _yesno(cr.warm_start_feasible);
               "Binding constraints" "$(length(cr.binding)) ($bstr)";
               "KKT residual" _cf_fmt_diag(cr.kkt_residual)]
    _pretty_table(io, spec; title="Constrained Optimal Policy Perturbation",
                  column_labels=["", ""], alignment=[:l, :r])
    report(io, cr.result; repro=false)
    _manifest_footer(IOContext(io, :repro => repro), cr.manifest)
    return nothing
end

function report(io::IO, md::ModestyDiagnostic{T}; repro::Bool=false) where {T}
    verdict = md.modest ? "Modest (|η| ≤ $(_fmt(md.threshold)) across all variables & horizons)" :
              "IMMODEST (|η| > $(_fmt(md.threshold)); intervention likely shifts expectation rules)"
    spec = Any["Policy" md.rule_name;
               "Horizon H" md.H;
               "Threshold" _fmt(md.threshold);
               "Max |η|" _fmt(md.overall_max_eta);
               "Verdict" verdict;
               "Mahalanobis χ²($(md.mahalanobis_df))" "$(_fmt(md.mahalanobis)) (p = $(_format_pvalue(md.mahalanobis_pvalue)))"]
    _pretty_table(io, spec; title="Leeper–Zha (2003) Modesty Diagnostic",
                  column_labels=["", ""], alignment=[:l, :r])
    n_v = length(md.varnames)
    data = Matrix{Any}(undef, n_v, 4)
    for (i, sym) in enumerate(md.varnames)
        col = @view md.eta[:, i]
        h_max = argmax(abs.(col))
        m_abs = abs(col[h_max])
        data[i, 1] = string(sym)
        data[i, 2] = _fmt(m_abs)
        data[i, 3] = h_max
        data[i, 4] = _yesno(m_abs <= md.threshold)
    end
    _pretty_table(io, data; title="Per-variable modesty statistics",
                  column_labels=["Variable", "Max |η|", "Peak Horizon", "Modest"],
                  alignment=[:l, :r, :r, :r])
    return nothing
end

function report(io::IO, lw::LucasWedgeDecomposition{T}; repro::Bool=false) where {T}
    spec = Any["Rule" lw.rule_name;
               "Horizon H" lw.H;
               "Outcomes" length(lw.outcomes)]
    _pretty_table(io, spec; title="Sims–Zha / Lucas Expectations-Wedge Decomposition",
                  column_labels=["", ""], alignment=[:l, :r])
    n_o = length(lw.outcomes)
    sum_data = Matrix{Any}(undef, n_o, 3)
    for (i, sym) in enumerate(lw.outcomes)
        sum_data[i, 1] = string(sym)
        sum_data[i, 2] = _fmt(norm(lw.x_wedge[i]))
        sum_data[i, 3] = _fmt(lw.wedge_l2_share[i])
    end
    _pretty_table(io, sum_data; title="Expectations-wedge magnitude (news − surprise)",
                  column_labels=["Outcome", "Wedge L2 Norm", "Wedge Share"],
                  alignment=[:l, :r, :r])
    hs = _cf_hsel(lw.H)
    for (i, sym) in enumerate(lw.outcomes)
        data = Matrix{Any}(undef, length(hs), 5)
        for (r, h) in enumerate(hs)
            data[r, 1] = h
            data[r, 2] = _fmt(lw.x_base[i][h])
            data[r, 3] = _fmt(lw.x_surprise[i][h])
            data[r, 4] = _fmt(lw.x_news[i][h])
            data[r, 5] = _fmt(lw.x_wedge[i][h])
        end
        _pretty_table(io, data; title="$(sym) (path decomposition)",
                      column_labels=["Horizon", "Baseline", "Surprise", "News", "Wedge"],
                      alignment=fill(:r, 5))
    end
    return nothing
end

function report(io::IO, pf::PolicyForecast{T}; repro::Bool=false) where {T}
    origin = isempty(pf.origin) ? "—" : pf.origin
    spec = Any["Origin" origin;
               "Horizon H" pf.H;
               "Outcomes (gaps)" join(string.(pf.outcomes), ", ");
               "Draws" n_draws(pf)]
    _pretty_table(io, spec; title="Policy Forecast (Objective Gaps)",
                  column_labels=["", ""], alignment=[:l, :r])
    hs = _cf_hsel(pf.H)
    lo = lower_bound(pf)
    hi = upper_bound(pf)
    has_b = lo !== nothing && hi !== nothing
    for (i, sym) in enumerate(pf.outcomes)
        ncol = has_b ? 4 : 2
        data = Matrix{Any}(undef, length(hs), ncol)
        for (r, h) in enumerate(hs)
            data[r, 1] = h
            data[r, 2] = _fmt(pf.values[i][h])
            if has_b
                data[r, 3] = _fmt(lo[h, i])
                data[r, 4] = _fmt(hi[h, i])
            end
        end
        _pretty_table(io, data; title="$(sym) (gap forecast)",
                      column_labels=has_b ? ["Horizon", "Gap", "Lower", "Upper"] : ["Horizon", "Gap"],
                      alignment=fill(:r, ncol))
    end
    _manifest_footer(IOContext(io, :repro => repro), pf.manifest)
    return nothing
end

function report(io::IO, bp::BaselinePath{T}; repro::Bool=false) where {T}
    lbl = isempty(bp.label) ? "—" : bp.label
    spec = Any["Scenario label" lbl;
               "Horizon H" bp.H;
               "Outcomes" (isempty(bp.outcomes) ? "—" : join(string.(bp.outcomes), ", "));
               "Instruments" (isempty(bp.instruments) ? "—" : join(string.(bp.instruments), ", "));
               "Draws" n_draws(bp)]
    _pretty_table(io, spec; title="Baseline Path",
                  column_labels=["", ""], alignment=[:l, :r])
    hs = _cf_hsel(bp.H)
    qlo = T(0.5 * (1.0 - Float64(DEFAULT_CI_MACRO)))
    qhi = one(T) - qlo
    for (i, sym) in enumerate(bp.outcomes)
        has_b = bp.x_draws !== nothing && size(bp.x_draws[i], 2) >= 2
        ncol = has_b ? 4 : 2
        data = Matrix{Any}(undef, length(hs), ncol)
        for (r, h) in enumerate(hs)
            data[r, 1] = h
            data[r, 2] = _fmt(bp.x[i][h])
            if has_b
                row = @view bp.x_draws[i][h, :]
                data[r, 3] = _fmt(quantile(row, qlo))
                data[r, 4] = _fmt(quantile(row, qhi))
            end
        end
        _pretty_table(io, data; title="$(sym) (outcome)",
                      column_labels=has_b ? ["Horizon", "Baseline", "Lower", "Upper"] : ["Horizon", "Baseline"],
                      alignment=fill(:r, ncol))
    end
    for (k, sym) in enumerate(bp.instruments)
        has_b = bp.z_draws !== nothing && size(bp.z_draws[k], 2) >= 2
        ncol = has_b ? 4 : 2
        data = Matrix{Any}(undef, length(hs), ncol)
        for (r, h) in enumerate(hs)
            data[r, 1] = h
            data[r, 2] = _fmt(bp.z[k][h])
            if has_b
                row = @view bp.z_draws[k][h, :]
                data[r, 3] = _fmt(quantile(row, qlo))
                data[r, 4] = _fmt(quantile(row, qhi))
            end
        end
        _pretty_table(io, data; title="$(sym) (instrument)",
                      column_labels=has_b ? ["Horizon", "Baseline", "Lower", "Upper"] : ["Horizon", "Baseline"],
                      alignment=fill(:r, ncol))
    end
    return nothing
end

function report(io::IO, wr::WoldRepresentation{T}; repro::Bool=false) where {T}
    H, n, n_sh = size(wr.Theta)
    spec = Any["Horizon H" "$H (h = 0..$(H - 1))";
               "Observables n" n;
               "Innovations" n_sh;
               "Draws" n_draws(wr)]
    _pretty_table(io, spec; title="Wold Representation",
                  column_labels=["", ""], alignment=[:l, :r])
    n_show = min(n_sh, 6)
    data = Matrix{Any}(undef, n, 1 + n_show)
    for i in 1:n
        data[i, 1] = wr.varnames[i]
        for j in 1:n_show
            data[i, j + 1] = _fmt(wr.Theta[1, i, j])
        end
    end
    _pretty_table(io, data; title="Impact multiplier Θ₀",
                  column_labels=vcat(["Observable"], ["e_$j" for j in 1:n_show]),
                  alignment=vcat([:l], fill(:r, n_show)))
    return nothing
end

function report(io::IO, r::PolicyRule{T}; repro::Bool=false) where {T}
    H = _rule_horizon(r)
    nr = n_rules(r)
    spec = Any["Rule name" r.name;
               "Horizon H" H;
               "Stacked equations" nr;
               "Wedge norm ‖w‖₂" _fmt(norm(r.wedge))]
    _pretty_table(io, spec; title="Policy Rule (Sequence Space)",
                  column_labels=["", ""], alignment=[:l, :r])
    rows = Vector{Any}[]
    for (i, sym) in enumerate(r.outcomes)
        push!(rows, Any[string(sym), "Outcome", _fmt(norm(r.A_x[i]))])
    end
    for (k, sym) in enumerate(r.instruments)
        push!(rows, Any[string(sym), "Instrument", _fmt(norm(r.A_z[k]))])
    end
    data = Matrix{Any}(undef, length(rows), 3)
    for (idx, rw) in enumerate(rows), c in 1:3
        data[idx, c] = rw[c]
    end
    _pretty_table(io, data; title="Sequence-space loading norms",
                  column_labels=["Variable", "Role", "Frobenius Norm"],
                  alignment=[:l, :l, :r])
    return nothing
end

function report(io::IO, l::PolicyLoss{T}; repro::Bool=false) where {T}
    H = _loss_horizon(l)
    spec = Any["Loss name" l.name;
               "Horizon H" H;
               "Discount factor β" _fmt(l.beta);
               "Instrument penalty" _yesno(l.W_z !== nothing)]
    _pretty_table(io, spec; title="Policy Loss Function",
                  column_labels=["", ""], alignment=[:l, :r])
    rows = Vector{Any}[]
    for (i, sym) in enumerate(l.outcomes)
        push!(rows, Any[string(sym), "Outcome", _fmt(l.W_x[i][1, 1]), _fmt(tr(l.W_x[i]))])
    end
    if l.W_z !== nothing
        for (k, sym) in enumerate(l.instruments)
            push!(rows, Any[string(sym), "Instrument", _fmt(l.W_z[k][1, 1]), _fmt(tr(l.W_z[k]))])
        end
    end
    data = Matrix{Any}(undef, length(rows), 4)
    for (idx, rw) in enumerate(rows), c in 1:4
        data[idx, c] = rw[c]
    end
    _pretty_table(io, data; title="Quadratic weight matrices",
                  column_labels=["Variable", "Role", "W[1,1]", "tr(W)"],
                  alignment=[:l, :l, :r, :r])
    return nothing
end
