# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pillar 11 Rational Inattention visualizers (`src/plotting/structural/ri.jl`):
- `plot_result(::RationalInattentionProblem)`
- `plot_result(::SimsKalmanSolution)` (`:irf_by_capacity` warm-started & honoring `units`, `:fevd`, `:water_filling`, `:gains`)
- `plot_result(::DynamicRISolution)` (`:attention_path`, `:omega`)
- `plot_result(::MultiBlockRISolution)` (`:irf`, `:capacity_split`)
- `plot_result(::RIEstimationResult)` (posterior quantile credible intervals for `:bayes`, delta-method CIs for `:mle`)
- `plot_result(::CGTestResult)` (`TDist(n_obs - 2)` HAC confidence intervals)
"""

function _ri_conf_crit(conf_level::Real)
    lv = _validate_conf_level(conf_level)
    return _conf_z(lv), _ci_pct(lv)
end

function _ri_coef_bounds_json(names::AbstractVector{<:AbstractString},
                              ests::AbstractVector{<:Real},
                              los::AbstractVector{<:Real},
                              his::AbstractVector{<:Real})
    rows = Vector{Pair{String,String}}[]
    for i in eachindex(names)
        push!(rows, [
            "name"   => _json(String(names[i])),
            "effect" => _json(ests[i]),
            "ci_lo"  => _json(los[i]),
            "ci_hi"  => _json(his[i]),
        ])
    end
    _json_array_of_objects(rows)
end

# Exact full-information (κ = ∞) action IRF array of size H × d × m (honoring LQG Separation Principle).
function _ri_fullinfo_action_irf(prob::RationalInattentionProblem{T}, H::Int) where {T}
    lqg = _ri_effective_lqg(Float64, prob)
    B = lqg.B
    F = lqg.F_policy
    Acl = lqg.A_cl
    d = size(F, 1)
    m = size(B, 2)
    out = Array{Float64,3}(undef, H, d, m)
    for si in 1:m
        x = copy(@view B[:, si])
        out[1, :, si] .= F * x
        for h in 2:H
            x = Acl * x
            out[h, :, si] .= F * x
        end
    end
    out
end

# Assemble capacity-indexed action IRF panels for SimsKalmanSolution (warm-started & honoring prob.units).
function _plot_ri_irf_by_capacity(sol::SimsKalmanSolution{T};
                                  capacities::AbstractVector{<:Real},
                                  horizon::Int,
                                  var::Union{Integer,AbstractString,Symbol,Nothing},
                                  shock::Union{Integer,AbstractString,Symbol,Nothing},
                                  ncols::Int,
                                  title::String) where {T}
    horizon >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))
    for c in capacities
        isnan(c) && throw(ArgumentError("capacities cannot contain NaN"))
        c >= 0 || throw(ArgumentError("capacities entries must be >= 0 (or Inf), got $c"))
    end

    prob = sol.problem
    u_sym = prob.units
    u_lbl = string(u_sym)
    d = size(prob.H, 2)
    m = size(prob.B, 2)
    vars_to_plot = var === nothing ? collect(1:d) : [_resolve_var(var, prob.action_names)]
    shocks_to_plot = shock === nothing ? collect(1:m) : [_resolve_var(shock, prob.shock_names)]

    cur_cap = Float64(u_sym === :bits ? sol.capacity_bits : sol.capacity_nats)
    cur_irf = Float64.(irf(sol, horizon; observables=:actions).values[:, :, 1:m])

    # Deduplicate and sort finite positive capacities ascending so warm-starts march smoothly
    dedup_caps = Float64[]
    for c_raw in capacities
        c = Float64(c_raw)
        any(x -> (isinf(x) && isinf(c)) || (isfinite(x) && isfinite(c) && isapprox(x, c; atol=1e-4)), dedup_caps) && continue
        push!(dedup_caps, c)
    end
    sort!(dedup_caps)

    entries = NamedTuple{(:cap, :label, :vals, :dash), Tuple{Float64, String, Array{Float64,3}, String}}[]
    matched_current = false
    warm_prev = nothing

    for c in dedup_caps
        if isinf(c)
            push!(entries, (cap=Inf, label="Full info (κ = ∞)", vals=_ri_fullinfo_action_irf(prob, horizon), dash="5,3"))
        elseif isfinite(cur_cap) && isapprox(c, cur_cap; atol=1e-4)
            matched_current = true
            warm_prev = sol
            push!(entries, (cap=cur_cap, label="κ = $(_fmt(cur_cap; digits=3)) $(u_lbl) (current)", vals=cur_irf, dash=""))
        elseif c == 0.0
            push!(entries, (cap=0.0, label="κ = 0 $(u_lbl)", vals=zeros(Float64, horizon, d, m), dash="2,2"))
        else
            try
                prob_c = RationalInattentionProblem(
                    Matrix{Float64}(prob.A), Matrix{Float64}(prob.B), Matrix{Float64}(prob.H);
                    M=Matrix{Float64}(prob.M),
                    B_u=prob.B_u === nothing ? nothing : Matrix{Float64}(prob.B_u),
                    Q_x=prob.Q_x === nothing ? nothing : Matrix{Float64}(prob.Q_x),
                    N_xu=prob.N_xu === nothing ? nothing : Matrix{Float64}(prob.N_xu),
                    R_u=prob.R_u === nothing ? nothing : Matrix{Float64}(prob.R_u),
                    beta=Float64(prob.beta), capacity=c, units=u_sym,
                    state_names=prob.state_names, action_names=prob.action_names, shock_names=prob.shock_names,
                )
                sol_c = solve_ri_kalman(prob_c; warm_state=warm_prev)
                warm_prev = sol_c
                vals_c = Float64.(irf(sol_c, horizon; observables=:actions).values[:, :, 1:m])
                push!(entries, (cap=c, label="κ = $(_fmt(c; digits=3)) $(u_lbl)", vals=vals_c, dash=""))
            catch e
                e isa ArgumentError || rethrow()
            end
        end
    end

    if !matched_current
        push!(entries, (cap=cur_cap, label="κ = $(_fmt(cur_cap; digits=3)) $(u_lbl) (current)", vals=cur_irf, dash=""))
    end
    sort!(entries; by=e -> e.cap)

    labels = String[e.label for e in entries]
    colors = _colors_for(labels)
    dashes = String[e.dash for e in entries]
    keys = String["k$(ci)" for ci in eachindex(entries)]
    s_json = _series_json(labels, colors; keys=keys, dash=dashes)
    xs = collect(0:(horizon - 1))
    refs = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"

    panels = _PanelSpec[]
    for ai in vars_to_plot
        for si in shocks_to_plot
            id = _next_plot_id("ri_cap_irf")
            cols = Pair{String,Vector{Float64}}[keys[ci] => entries[ci].vals[:, ai, si] for ci in eachindex(entries)]
            data_json = _keyed_rows_json(xs, cols)
            js = _render_line_js(id, data_json, s_json;
                                 ref_lines_json=refs, integer_x=true,
                                 xlabel="Horizon", ylabel="Action Response")
            push!(panels, _PanelSpec(id, "$(prob.action_names[ai]) ← $(prob.shock_names[si])", js))
        end
    end

    ncols_eff = ncols <= 0 ? (length(shocks_to_plot) == 1 ? min(length(vars_to_plot), 3) : length(shocks_to_plot)) : ncols
    ftitle = isempty(title) ?
        "RI Action IRFs by Capacity (current κ = $(_fmt(cur_cap; digits=3)) $(u_lbl))" : title
    _make_plot(panels; title=ftitle, ncols=ncols_eff)
end

function _ri_wf_spectrum(M::Matrix{Float64}, Oeff::Matrix{Float64})
    n = size(M, 1)
    (all(isfinite, M) && all(isfinite, Oeff)) || return fill(NaN, n)
    _, _, d, _ = _ri_whitened_modes(M, Oeff)
    return d
end

function _plot_ri_water_filling(sol::SimsKalmanSolution{T}; title::String) where {T}
    n = size(sol.Sigma_prior, 1)
    Sp = _symmetrize(Matrix{Float64}(sol.Sigma_prior))
    Spost = _symmetrize(Matrix{Float64}(sol.Sigma_post))
    Oeff = _symmetrize(Matrix{Float64}(sol.Omega_benefit))
    d_prior = _ri_wf_spectrum(Sp, Oeff)
    d_post = _ri_wf_spectrum(Spost, Oeff)

    rows = Vector{Pair{String,String}}[]
    for i in 1:n
        push!(rows, ["x" => _json(i), "y" => _json(d_prior[i]), "group" => _json("Prior eigenvalue")])
        push!(rows, ["x" => _json(i), "y" => _json(d_post[i]), "group" => _json("Posterior eigenvalue")])
    end
    data_json = _json_array_of_objects(rows)
    groups_json = "[{\"name\":\"Prior eigenvalue\",\"color\":$(_json(_PLOT_SERIES[1]))}," *
                  "{\"name\":\"Posterior eigenvalue\",\"color\":$(_json(_PLOT_SERIES[2]))}]"

    curves_json = if n >= 2
        pts_prior = _json_array_of_objects([["x" => _json(i), "y" => _json(d_prior[i])] for i in 1:n])
        pts_post = _json_array_of_objects([["x" => _json(i), "y" => _json(d_post[i])] for i in 1:n])
        "[{\"points\":$(pts_prior),\"color\":$(_json(_PLOT_SERIES[1])),\"dash\":\"\"}," *
        "{\"points\":$(pts_post),\"color\":$(_json(_PLOT_SERIES[2])),\"dash\":\"5,3\"}]"
    else
        "[]"
    end

    thresh = Float64(sol.omega) / 2
    ref_lines = isfinite(thresh) ?
        "[{\"value\":$(_json(thresh)),\"axis\":\"y\",\"color\":$(_json(_PLOT_ALERT)),\"dash\":\"6,3\"}]" :
        "[]"

    id = _next_plot_id("ri_wf")
    js = _render_scatter_js(id, data_json, groups_json;
                            ref_lines_json=ref_lines,
                            curve_overlays_json=curves_json,
                            integer_x=true,
                            xlabel="Mode", ylabel="Marginal Value of Precision")
    ptitle = "Water-Filling Spectrum (dashed: ω/2 = $(_fmt(thresh; digits=4)), active rank = $(sol.signal_rank)/$(n))"
    ftitle = isempty(title) ? "RI Water-Filling Precision Eigenvalues" : title
    _make_plot([_PanelSpec(id, ptitle, js)]; title=ftitle, ncols=1)
end

function _plot_ri_gains(sol::SimsKalmanSolution{T}; title::String) where {T}
    prob = sol.problem
    snames = prob.state_names
    n = length(snames)
    G_mat = sol.signal_rank == 0 ? zeros(Float64, n, n) :
            Matrix{Float64}(sol.K_gain) * Matrix{Float64}(sol.Y_signal')

    id1 = _next_plot_id("ri_gain_proj")
    data1 = _matrix_heat_json(G_mat, snames, snames)
    js1 = _render_heatmap_js(id1, data1, _json(snames), _json(snames);
                             scale=:diverging, midpoint=0,
                             xlabel="State Observed", ylabel="State Belief", tip_label="K Y'")
    panels = _PanelSpec[_PanelSpec(id1, "Kalman Gain Projection G = K Y'", js1)]

    if sol.signal_rank > 0
        sig_names = ["s$(j)" for j in 1:sol.signal_rank]
        id2 = _next_plot_id("ri_gain_k")
        data2 = _matrix_heat_json(Matrix{Float64}(sol.K_gain), snames, sig_names)
        js2 = _render_heatmap_js(id2, data2, _json(snames), _json(sig_names);
                                 scale=:diverging, midpoint=0,
                                 xlabel="Signal", ylabel="State Belief", tip_label="K")
        push!(panels, _PanelSpec(id2, "Endogenous Signal Gain K (rank $(sol.signal_rank))", js2))
    end

    ftitle = isempty(title) ?
        "Sims Kalman Gain Matrix (κ = $(_fmt(sol.capacity_bits; digits=3)) bits)" : title
    _make_plot(panels; title=ftitle, ncols=length(panels))
end

"""
    plot_result(prob::RationalInattentionProblem; title="", save_path=nothing)

Plot a 2-panel diverging heatmap of the state transition matrix `A` and
target action loading matrix `H`.
"""
function plot_result(prob::RationalInattentionProblem{T};
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    snames = prob.state_names
    anames = prob.action_names

    id1 = _next_plot_id("ri_A")
    data1 = _matrix_heat_json(Matrix{Float64}(prob.A), snames, snames)
    js1 = _render_heatmap_js(id1, data1, _json(snames), _json(snames);
                             scale=:diverging, midpoint=0,
                             xlabel="From State", ylabel="To State", tip_label="A")
    p1 = _PanelSpec(id1, "State Transition A", js1)

    id2 = _next_plot_id("ri_H")
    data2 = _matrix_heat_json(Matrix{Float64}(prob.H), snames, anames)
    js2 = _render_heatmap_js(id2, data2, _json(snames), _json(anames);
                             scale=:diverging, midpoint=0,
                             xlabel="Action", ylabel="State", tip_label="H")
    p2 = _PanelSpec(id2, "Target Action Loading H", js2)

    if isempty(title)
        spec_str = prob.capacity !== nothing ?
            "κ = $(_fmt(prob.capacity; digits=3)) $(prob.units)" :
            "ω = $(_fmt(prob.omega; digits=3)) / $(prob.units === :bits ? "bit" : "nat")"
        title = "Rational Inattention Problem ($(spec_str))"
    end
    p = _make_plot([p1, p2]; title=title, ncols=2)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(sol::SimsKalmanSolution; view=:irf_by_capacity,
                capacities=[0.25, 1.0, Inf], horizon=20,
                var=nothing, shock=nothing, ncols=0,
                title="", save_path=nothing)

Visualize a steady-state LQG Rational Inattention Kalman solution (`SimsKalmanSolution`).
`view` selects `:irf_by_capacity` (default, warm-started & honoring `prob.units`),
`:fevd`, `:water_filling`, or `:gains`.

# Keyword Arguments
- `view::Symbol=:irf_by_capacity`: chart view (`:irf_by_capacity`, `:fevd`, `:water_filling`, or `:gains`).
- `capacities::AbstractVector{<:Real}=[0.25, 1.0, Inf]`: sequence of information capacities
  (in `prob.units`) overlaid in `view=:irf_by_capacity`.
- `horizon::Int=20`: impulse-response or FEVD horizon (`>= 1`).
- `var::Union{Integer,AbstractString,Symbol,Nothing}=nothing`: optional single action/variable selector.
- `shock::Union{Integer,AbstractString,Symbol,Nothing}=nothing`: optional single structural shock selector.
- `ncols::Int=0`: panel grid column count (`0` for automatic layout).
- `title::String=""`: optional figure title override.
- `save_path::Union{AbstractString,Nothing}=nothing`: optional output file path for [`save_plot`](@ref).
"""
function plot_result(sol::SimsKalmanSolution{T};
                     view::Symbol=:irf_by_capacity,
                     capacities::AbstractVector{<:Real}=[0.25, 1.0, Inf],
                     horizon::Int=20,
                     var::Union{Integer,AbstractString,Symbol,Nothing}=nothing,
                     shock::Union{Integer,AbstractString,Symbol,Nothing}=nothing,
                     ncols::Int=0,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    p = if view === :irf_by_capacity
        _plot_ri_irf_by_capacity(sol; capacities=capacities, horizon=horizon,
                                 var=var, shock=shock, ncols=ncols, title=title)
    elseif view === :fevd
        shock === nothing || throw(ArgumentError(
            "shock does not apply to view=:fevd (all shocks are stacked)"))
        horizon >= 1 || throw(ArgumentError("horizon must be >= 1, got $horizon"))
        f = fevd(sol, horizon; observables=:actions)
        ftitle = isempty(title) ?
            "RI Action FEVD — Fundamental vs. Processing Noise (κ = $(_fmt(sol.capacity_bits; digits=3)) bits)" : title
        plot_result(f; var=var, ncols=ncols, title=ftitle)
    elseif view === :water_filling
        (var === nothing && shock === nothing) || throw(ArgumentError(
            "var and shock do not apply to view=:water_filling"))
        _plot_ri_water_filling(sol; title=title)
    elseif view === :gains
        (var === nothing && shock === nothing) || throw(ArgumentError(
            "var and shock do not apply to view=:gains"))
        _plot_ri_gains(sol; title=title)
    else
        throw(ArgumentError(
            "Unknown view :$view. Valid views: :irf_by_capacity, :fevd, :water_filling, :gains"))
    end
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(sol::DynamicRISolution; view=:attention_path, title="", save_path=nothing)

Visualize an Afrouzi–Yang (2021) dynamic Rational Inattention transition path (`DynamicRISolution`):
- `:attention_path` (default): per-period information flow and prior/posterior trace.
- `:omega`: shadow cost path `omega_path` and active signal rank `signal_rank_path`.
"""
function plot_result(sol::DynamicRISolution{T};
                     view::Symbol=:attention_path,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    xs = collect(1:sol.T_path)
    refs_zero = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"

    panels = if view === :attention_path
        id1 = _next_plot_id("dynri_cap")
        data1 = _keyed_rows_json(xs, ["cap" => sol.capacity_bits_path])
        s1 = _series_json(["Capacity (bits)"], [_PLOT_SERIES[1]]; keys=["cap"])
        js1 = _render_line_js(id1, data1, s1; ref_lines_json=refs_zero, integer_x=true,
                              xlabel="Period", ylabel="Capacity (bits)")
        p1 = _PanelSpec(id1, "Endogenous Information Flow", js1)

        tr_prior = Float64[tr(@view sol.Sigma_prior_path[:, :, t]) for t in xs]
        tr_post = Float64[tr(@view sol.Sigma_post_path[:, :, t]) for t in xs]
        id2 = _next_plot_id("dynri_tr")
        data2 = _keyed_rows_json(xs, ["prior" => tr_prior, "post" => tr_post])
        s2 = _series_json(["Prior tr(Σ_{t|t-1})", "Posterior tr(Σ_{t|t})"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                          keys=["prior", "post"], dash=["6,3", ""])
        js2 = _render_line_js(id2, data2, s2; ref_lines_json=refs_zero, integer_x=true,
                              xlabel="Period", ylabel="Trace")
        p2 = _PanelSpec(id2, "State Uncertainty Trace", js2)
        [p1, p2]
    elseif view === :omega
        id1 = _next_plot_id("dynri_om")
        data1 = _keyed_rows_json(xs, ["om" => sol.omega_path])
        s1 = _series_json(["Shadow cost ω_t"], [_PLOT_SERIES[1]]; keys=["om"])
        js1 = _render_line_js(id1, data1, s1; ref_lines_json=refs_zero, integer_x=true,
                              xlabel="Period", ylabel="Shadow Cost ω_t (/nat)")
        p1 = _PanelSpec(id1, "Marginal Attention Shadow Cost", js1)

        id2 = _next_plot_id("dynri_rk")
        data2 = _keyed_rows_json(xs, ["rk" => Float64.(sol.signal_rank_path)])
        s2 = _series_json(["Signal rank r_s"], [_PLOT_SERIES[3]]; keys=["rk"])
        js2 = _render_line_js(id2, data2, s2; ref_lines_json=refs_zero, integer_x=true,
                              xlabel="Period", ylabel="Active Rank")
        p2 = _PanelSpec(id2, "Endogenous Signal Rank", js2)
        [p1, p2]
    else
        throw(ArgumentError(
            "Unknown view :$view. Valid views: :attention_path, :omega"))
    end

    if isempty(title)
        title = view === :attention_path ?
            "Dynamic RI Attention & Uncertainty Path (T = $(sol.T_path))" :
            "Dynamic RI Shadow Cost & Signal Rank (T = $(sol.T_path))"
    end
    p = _make_plot(panels; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::MultiBlockRISolution; view=:irf, title="", save_path=nothing)

Visualize a Maćkowiak–Wiederholt (2009, 2015) multi-block RI equilibrium:
- `:irf` (default): 2-panel price & real output impulse-response figure.
- `:capacity_split`: horizontal bar chart of equilibrium Shannon capacity allocated
  to each block `1..K` in `r.units`.
"""
function plot_result(r::MultiBlockRISolution{T};
                     view::Symbol=:irf,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    if view === :capacity_split
        K = length(r.block_names)
        u_lbl = string(r.units)
        rows = Vector{Pair{String,String}}[]
        for k in 1:K
            sh = r.total_kappa > zero(T) ? Float64(100 * r.block_capacities[k] / r.total_kappa) : 0.0
            lbl = "$(r.block_names[k]) ($(_fmt(sh; digits=1))%)"
            push!(rows, ["x" => _json(lbl), "cap" => _json(Float64(r.block_capacities[k]))])
        end
        data_json = _json_array_of_objects(rows)
        s_json = _series_json(["Capacity ($(u_lbl))"], [_PLOT_SERIES[1]]; keys=["cap"])
        id = _next_plot_id("mw_split")
        js = _render_bar_js(id, data_json, s_json;
                            mode="grouped", orientation="h",
                            xlabel="Allocated Capacity ($(u_lbl))", ylabel="")
        ftitle = isempty(title) ?
            "Multi-Block Attention Split (Total κ = $(_fmt(r.total_kappa; digits=3)) $(u_lbl), ω = $(_fmt(r.omega; digits=4)))" : title
        p = _make_plot([_PanelSpec(id, "Optimal Water-Filling Capacity Allocation", js)];
                       title=ftitle, ncols=1)
        save_path !== nothing && save_plot(p, save_path)
        return p
    elseif view !== :irf
        throw(ArgumentError("Unknown view :$view. Valid views: :irf, :capacity_split"))
    end

    H = size(r.price_irfs[1], 1)
    hs = collect(0:(H - 1))
    refs_zero = "[{\"value\":0,\"color\":\"#999\",\"dash\":\"4,3\"}]"

    id1 = _next_plot_id("mw_price")
    K = length(r.block_names)
    if K == 2
        data1 = _keyed_rows_json(hs, ["agg" => r.agg_price_irf, "idio" => r.idio_price_irf])
        s1 = _series_json(["Aggregate price p_h", "Idiosyncratic price p_h^idio"],
                          [_PLOT_SERIES[1], _PLOT_SERIES[2]];
                          keys=["agg", "idio"], dash=["", "6,3"])
    else
        keys1 = String["b$(k)" for k in 1:K]
        lbls1 = String["Block :$(r.block_names[k]) p_h" for k in 1:K]
        cols1 = Pair{String,Vector{T}}[keys1[k] => vec(r.price_irfs[k][:, 1]) for k in 1:K]
        data1 = _keyed_rows_json(hs, cols1)
        s1 = _series_json(lbls1, _colors_for(lbls1); keys=keys1)
    end
    js1 = _render_line_js(id1, data1, s1; ref_lines_json=refs_zero, integer_x=true,
                          xlabel="Horizon", ylabel="Price Response")
    p1 = _PanelSpec(id1, "Price Impulse Responses (1-s.d. Shocks)", js1)

    id2 = _next_plot_id("mw_output")
    data2 = _keyed_rows_json(hs, ["out" => r.real_output_irf])
    s2 = _series_json(["Real output y_h"], [_PLOT_SERIES[3]]; keys=["out"])
    js2 = _render_line_js(id2, data2, s2; ref_lines_json=refs_zero, integer_x=true,
                          xlabel="Horizon", ylabel="Output Response")
    p2 = _PanelSpec(id2, "Real Output Response (y_h = q_h − p_h)", js2)

    if isempty(title)
        title = "Maćkowiak–Wiederholt Equilibrium (κ_agg = $(_fmt(r.kappa_agg; digits=3)), κ_idio = $(_fmt(r.kappa_idio; digits=3)) $(r.units), r = $(_fmt(r.strategic_complementarity; digits=2)))"
    end
    p = _make_plot([p1, p2]; title=title, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::RIEstimationResult; conf_level=DEFAULT_CI_MACRO, title="", save_path=nothing)

Horizontal dot-and-whisker coefficient plot of the estimated Rational Inattention
parameters. Uses exact posterior quantile credible intervals `[q_{α/2}, q_{1-α/2}]`
for `method === :bayes` and delta-method normal intervals `± z * stderr` for `:mle`.
"""
function plot_result(r::RIEstimationResult{T};
                     conf_level::Real=DEFAULT_CI_MACRO,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    lv = _validate_conf_level(conf_level)
    pct = _ci_pct(lv)
    id = _next_plot_id("ri_est")

    data_json = if r.method === :bayes && size(r.draws, 1) >= 2
        k = length(r.params)
        alpha_lv = 1.0 - Float64(lv)
        los = Float64[Float64(quantile(@view(r.draws[:, j]), alpha_lv / 2)) for j in 1:k]
        his = Float64[Float64(quantile(@view(r.draws[:, j]), 1.0 - alpha_lv / 2)) for j in 1:k]
        _ri_coef_bounds_json(r.param_names, r.params, los, his)
    else
        z = _conf_z(lv)
        _ri_coef_data_json(r.param_names, r.params, r.stderr, z)
    end

    js = _render_coef_plot_js(id, data_json; ref_value=0, xlabel="Estimate", ylabel="")
    meth = r.method === :mle ? "MLE" : "Bayesian"
    ci_lbl = r.method === :bayes ? "CrI" : "CI"
    ptitle = "Parameter Estimates ($(meth), $(pct)% $(ci_lbl); κ = $(_fmt(r.capacity; digits=3)), LR p = $(_format_pvalue(r.lr_pvalue)))"
    ftitle = isempty(title) ? "Rational Inattention Estimation" : title
    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=ftitle, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end

"""
    plot_result(r::CGTestResult; conf_level=DEFAULT_CI_MACRO, title="", save_path=nothing)

Horizontal dot-and-whisker coefficient plot of the Coibion–Gorodnichenko
regression estimates `[alpha, beta_cg]` with exact `TDist(n_obs - 2)` HAC
confidence intervals at `conf_level`.
"""
function plot_result(r::CGTestResult{T};
                     conf_level::Real=DEFAULT_CI_MACRO,
                     title::String="",
                     save_path::Union{AbstractString,Nothing}=nothing) where {T}
    lv = _validate_conf_level(conf_level)
    pct = _ci_pct(lv)
    dof_r = max(1, r.n_obs - 2)
    t_crit = quantile(TDist(dof_r), 1.0 - (1.0 - Float64(lv)) / 2.0)

    id = _next_plot_id("ri_cg")
    data_json = _ri_coef_data_json(
        ["α (Intercept)", "β_CG (Revision)"],
        [r.alpha, r.beta_cg],
        [r.se_alpha, r.se_cg],
        t_crit,
    )
    js = _render_coef_plot_js(id, data_json; ref_value=0, xlabel="Coefficient", ylabel="")
    gain_str = isfinite(r.implied_gain) ? _fmt(r.implied_gain; digits=3) : "N/A"
    cap_str = isfinite(r.implied_capacity) ? "$(_fmt(r.implied_capacity; digits=3)) bits" : "N/A"
    ptitle = "CG Regression Estimates ($(pct)% HAC CI; Ĝ = $(gain_str), κ̂ = $(cap_str), p = $(_format_pvalue(r.pvalue)))"
    ftitle = isempty(title) ? "Coibion–Gorodnichenko Information Rigidity Test" : title
    p = _make_plot([_PanelSpec(id, ptitle, js)]; title=ftitle, ncols=1)
    save_path !== nothing && save_plot(p, save_path)
    p
end
