# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — OPP sequences, time consistency, λ sensitivity
# (CF-16, #396)
#
# Running the OPP at every decision date produces a policy-evaluation history
# (BM §4.4, Fig. 1). Revisions decompose EXACTLY (finite-H form) into
#     δ_t − δ_{t−1} = news + pref + aging,
#     news_t  = D_t·(EY_t − EY_{t−1→t})          (forecast revision)
#     pref_t  = (D_t − D_{t−1})·EY_{t−1→t}       (operator/preference change)
#     aging_t = D_{t−1}·(EY_{t−1→t} − EY_{t−1})  (mechanical horizon roll)
# with D = −(R'WR)⁻¹R'W and EY_{t−1→t} the date-(t−1) forecast shifted one
# period forward onto date-t's calendar (the classic off-by-one). BM's
# eq. (32) has two terms because their stationary infinite-horizon operator
# absorbs the aging term; under truncation it is real, so we surface it
# (deviation from the issue's two-term statement — the identity is exact).
# The time-consistent OPP revises on news (and aging) only:
# δ_tc = δ − pref. BM find time-inconsistency empirically negligible.

# Date-(t−1) forecast shifted one period forward onto date-t's calendar:
# drop the first period, append 0 (values only — draws are not needed).
function _shift_forecast(fc::PolicyForecast{T}) where {T<:AbstractFloat}
    vals = [vcat(v[2:end], zero(T)) for v in fc.values]
    PolicyForecast{T}(copy(fc.outcomes), vals, nothing, fc.H, fc.origin)
end

function _shift_instrument_paths(ip::Union{Nothing,AbstractVector}, loss::PolicyLoss{T},
                                 H::Int) where {T<:AbstractFloat}
    (loss.W_z === nothing || ip === nothing) && return zeros(T, 0)
    p_syms = Symbol[first(p) for p in ip]
    parts = Vector{Vector{T}}(undef, length(loss.instruments))
    for (k, s) in enumerate(loss.instruments)
        idx = findfirst(==(s), p_syms)
        idx === nothing && throw(ArgumentError(
            "opp_sequence: loss instrument :$s has no announced path in instrument_paths"))
        v = Vector{T}(last(ip[idx]))
        length(v) == H || throw(ArgumentError(
            "opp_sequence: instrument_paths[:$s]: expected length H = $H, got $(length(v))"))
        parts[k] = vcat(v[2:end], zero(T))
    end
    return reduce(vcat, parts)
end

function _stack_loss_instruments(ip::Union{Nothing,AbstractVector}, loss::PolicyLoss{T},
                                 H::Int) where {T<:AbstractFloat}
    (loss.W_z === nothing || ip === nothing) && return zeros(T, 0)
    p_syms = Symbol[first(p) for p in ip]
    parts = Vector{Vector{T}}(undef, length(loss.instruments))
    for (k, s) in enumerate(loss.instruments)
        idx = findfirst(==(s), p_syms)
        idx === nothing && throw(ArgumentError(
            "opp_sequence: loss instrument :$s has no announced path in instrument_paths"))
        v = Vector{T}(last(ip[idx]))
        length(v) == H || throw(ArgumentError(
            "opp_sequence: instrument_paths[:$s]: expected length H = $H, got $(length(v))"))
        parts[k] = v
    end
    return reduce(vcat, parts)
end

# The linear OPP operator δ_t = D_{y,t}·EY_t + D_{z,t}·EP_t + d_{w,t} on the
# stacked loss-outcome forecast EY_t and (when loss.W_z !== nothing) stacked
# announced instrument paths EP_t, with denominator
#     M_t = Σ_j Θ_{x,j}' W_{x,j} Θ_{x,j} + Σ_k Θ_{z,k}' W_{z,k} Θ_{z,k}.
# Including the W_z denominator and D_z / d_w terms preserves the exact
# three-part revision identity δ_t − δ_{t−1} = news_t + pref_t + aging_t even
# under instrument-smoothing penalties and date-varying announced rate paths.
function _opp_operator_full(ce::PolicyCausalEffects{T}, loss::PolicyLoss{T};
                            z_wedge::Union{Nothing,AbstractVector{<:AbstractVector{<:Real}}}=nothing) where {T<:AbstractFloat}
    n_s = n_shocks(ce)
    M = zeros(T, n_s, n_s)
    Ky_list = Vector{Matrix{T}}(undef, length(loss.outcomes))
    for (j, sym) in enumerate(loss.outcomes)
        Th = ce.Theta_x[findfirst(==(sym), ce.outcomes)]
        TW = Th' * loss.W_x[j]
        M .+= TW * Th
        Ky_list[j] = TW
    end
    Kz = nothing
    if loss.W_z !== nothing
        Kz_list = Vector{Matrix{T}}(undef, length(loss.instruments))
        for (k, sym) in enumerate(loss.instruments)
            Thz = ce.Theta_z[findfirst(==(sym), ce.instruments)]
            TWz = Thz' * loss.W_z[k]
            M .+= TWz * Thz
            Kz_list[k] = TWz
        end
        Kz = reduce(hcat, Kz_list)
    end
    cw = zeros(T, n_s)
    if z_wedge !== nothing
        for (k, sym) in enumerate(loss.instruments)
            Thz = ce.Theta_z[findfirst(==(sym), ce.instruments)]
            cw .+= Thz' * Vector{T}(z_wedge[k])
        end
    end
    Minv = Matrix{T}(robust_inv(Hermitian((M + M') ./ T(2))))
    Dy = -Minv * reduce(hcat, Ky_list)
    Dz = Kz === nothing ? nothing : (-Minv * Kz)
    dw = z_wedge === nothing ? zeros(T, n_s) : (Minv * cw)
    return Dy, Dz, dw
end

# Legacy 2-argument helper returning D_y with the corrected W_z denominator.
_opp_operator(ce::PolicyCausalEffects{T}, loss::PolicyLoss{T}) where {T<:AbstractFloat} =
    _opp_operator_full(ce, loss)[1]

_stack_loss_forecast(fc::PolicyForecast{T}, loss::PolicyLoss{T}) where {T} =
    reduce(vcat, (Vector{T}(fc.values[findfirst(==(s), fc.outcomes)]) for s in loss.outcomes))

"""
    opp_sequence(forecasts, ce, loss; dates=nothing, ce_by_date=nothing,
                 instrument_paths=nothing, constraints=OPPConstraint[],
                 z_wedge=nothing, n_sim=0, levels=(0.6, 0.75, 0.9),
                 independent=true, rng=Random.default_rng()) -> OPPSequence

Run the OPP at every decision date (BM §4.4). `forecasts` is a vector of
[`PolicyForecast`](@ref)s (entries may be `missing` — real forecast panels
have gaps; missing/failed dates become `NaN` columns with a summary warning).
`ce_by_date` supplies per-date IRF containers (default: the single `ce`, the
BM convention); `instrument_paths` per-date `instrument_path` vectors;
nonempty `constraints` route each date through [`constrained_opp`](@ref);
`n_sim > 0` adds CF-14 bands per date (quantiles stored, not raw draws).

The revision decomposition (exact, three terms — see the file header) is
computed from the plug-in linear operator `D_t`; with constraints active it
describes the *unconstrained* revisions. `delta_tc = delta − pref_part`.

# Keyword Arguments
- `dates::Union{Nothing,AbstractVector{<:AbstractString}}=nothing`: optional date labels matching `forecasts`.
- `ce_by_date::Union{Nothing,AbstractVector}=nothing`: optional per-date [`PolicyCausalEffects`](@ref) containers overriding `ce`.
- `instrument_paths::Union{Nothing,AbstractVector}=nothing`: optional per-date announced instrument path vectors.
- `constraints::AbstractVector{<:OPPConstraint}=OPPConstraint[]`: optional constraints routed through [`constrained_opp`](@ref) at each date.
- `z_wedge::Union{Nothing,AbstractVector{<:AbstractVector{<:Real}}}=nothing`: optional instrument target wedges entering the quadratic loss.
- `n_sim::Int=0`: number of resampling draws per date for uncertainty bands (`0` disables bands).
- `levels::Union{Tuple,AbstractVector}=(0.6, 0.75, 0.9)`: band coverage levels when `n_sim > 0`.
- `independent::Bool=true`: resample forecast and causal-effect draws independently when `n_sim > 0`.
- `seed::Union{Integer,Nothing}=nothing`: optional RNG seed recorded in `manifest`.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for per-date simulation draws.
"""
function opp_sequence(forecasts::AbstractVector, ce::PolicyCausalEffects{T},
                      loss::PolicyLoss{T};
                      dates::Union{Nothing,AbstractVector{<:AbstractString}}=nothing,
                      ce_by_date::Union{Nothing,AbstractVector}=nothing,
                      instrument_paths::Union{Nothing,AbstractVector}=nothing,
                      constraints::AbstractVector{<:OPPConstraint}=OPPConstraint[],
                      z_wedge::Union{Nothing,AbstractVector{<:AbstractVector{<:Real}}}=nothing,
                      n_sim::Int=0,
                      levels::Union{Tuple,AbstractVector}=(0.6, 0.75, 0.9),
                      independent::Bool=true,
                      seed::Union{Integer,Nothing}=nothing,
                      rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng = _resolve_repro_rng(rng, seed)
    n_d = length(forecasts)
    n_d >= 1 || throw(ArgumentError("forecasts: expected at least one date"))
    dts = dates === nothing ? [string("t", t) for t in 1:n_d] : String.(collect(dates))
    length(dts) == n_d || throw(ArgumentError(
        "dates: expected $n_d labels, got $(length(dts))"))
    ce_by_date === nothing || length(ce_by_date) == n_d || throw(ArgumentError(
        "ce_by_date: expected $n_d containers, got $(length(ce_by_date))"))
    instrument_paths === nothing || length(instrument_paths) == n_d || throw(ArgumentError(
        "instrument_paths: expected $n_d entries, got $(length(instrument_paths))"))

    n_sim >= 0 || throw(ArgumentError("n_sim: expected >= 0, got $n_sim"))
    n_sim == 1 && throw(ArgumentError("n_sim: expected 0 or >= 2, got 1"))
    all(l -> 0 < l < 1, levels) || throw(ArgumentError(
        "levels: expected band levels strictly between 0 and 1, got $levels"))
    H = ce.H
    _loss_horizon(loss) == H || throw(ArgumentError(
        "loss H = $(_loss_horizon(loss)) does not match container H = $H"))
    for sym in loss.outcomes
        sym in ce.outcomes || throw(ArgumentError(
            "loss outcome :$sym not found in container outcomes $(ce.outcomes)"))
    end
    use_z = loss.W_z !== nothing || z_wedge !== nothing
    if use_z
        isempty(loss.instruments) && throw(ArgumentError(
            "loss has instrument penalties (W_z / z_wedge) but no instruments"))
        z_wedge === nothing || length(z_wedge) == length(loss.instruments) || throw(ArgumentError(
            "z_wedge: expected $(length(loss.instruments)) vectors (one per loss instrument), got $(length(z_wedge))"))
        for w in (z_wedge === nothing ? () : z_wedge)
            length(w) == H || throw(ArgumentError(
                "z_wedge: expected length H = $H, got $(length(w))"))
        end
    end

    n_s = n_shocks(ce)
    # Upfront structural validation of forecasts, ce_by_date, and instrument_paths
    # so programmer / shape / type errors are never silently swallowed into NaN.
    for t in 1:n_d
        fc_t = forecasts[t]
        if fc_t === missing || fc_t === nothing
            continue
        end
        fc_t isa PolicyForecast || throw(ArgumentError(
            "forecasts[$t]: expected PolicyForecast or missing, got $(typeof(fc_t))"))
        fc_t.H == H || throw(ArgumentError(
            "forecasts[$t].H = $(fc_t.H) does not match container H = $H"))
        for sym in loss.outcomes
            sym in fc_t.outcomes || throw(ArgumentError(
                "forecasts[$t]: loss outcome :$sym not found in forecast outcomes $(fc_t.outcomes)"))
        end
        ce_t = ce_by_date === nothing ? ce : ce_by_date[t]
        ce_t isa PolicyCausalEffects || throw(ArgumentError(
            "ce_by_date[$t]: expected PolicyCausalEffects, got $(typeof(ce_t))"))
        ce_t.H == H || throw(ArgumentError(
            "ce_by_date[$t].H = $(ce_t.H) does not match H = $H"))
        n_shocks(ce_t) == n_s || throw(ArgumentError(
            "ce_by_date[$t]: expected n_s = $n_s shock columns, got $(n_shocks(ce_t))"))
        for sym in loss.outcomes
            sym in ce_t.outcomes || throw(ArgumentError(
                "ce_by_date[$t]: loss outcome :$sym not found in outcomes $(ce_t.outcomes)"))
        end
        ip_t = instrument_paths === nothing ? nothing : instrument_paths[t]
        if use_z || !isempty(constraints)
            ip_t !== nothing || throw(ArgumentError(
                "opp_sequence: instrument_paths[$t] is required when instrument penalties or constraints are active"))
        end
        if ip_t !== nothing
            ip_t isa AbstractVector{<:Pair} || throw(ArgumentError(
                "instrument_paths[$t]: expected AbstractVector{<:Pair}, got $(typeof(ip_t))"))
            p_syms_t = Symbol[first(p) for p in ip_t]
            for (s, v) in zip(p_syms_t, (last(p) for p in ip_t))
                s in ce_t.instruments || throw(ArgumentError(
                    "instrument_paths[$t]: :$s not found in container instruments $(ce_t.instruments)"))
                length(v) == H || throw(ArgumentError(
                    "instrument_paths[$t][:$s]: expected length H = $H, got $(length(v))"))
            end
            if use_z
                for s in loss.instruments
                    s in p_syms_t || throw(ArgumentError(
                        "instrument_paths[$t]: loss instrument :$s has no announced path"))
                    s in ce_t.instruments || throw(ArgumentError(
                        "ce_by_date[$t]: loss instrument :$s not found in instruments $(ce_t.instruments)"))
                end
            end
        end
    end

    delta = fill(T(NaN), n_s, n_d)
    qlev = collect(T, levels)
    bands = n_sim > 0 ? Dict{T,Array{T,3}}(l => fill(T(NaN), n_s, 2, n_d) for l in qlev) : nothing
    reject = n_sim > 0 ? Dict{T,Matrix{Bool}}(l => fill(false, n_s, n_d) for l in qlev) : nothing
    n_skipped = 0
    for t in 1:n_d
        fc_t = forecasts[t]
        if fc_t === missing || fc_t === nothing
            n_skipped += 1
            continue
        end
        ce_t = ce_by_date === nothing ? ce : ce_by_date[t]
        ip_t = instrument_paths === nothing ? nothing : instrument_paths[t]
        try
            r = _suppress_warnings() do
                if !isempty(constraints)
                    constrained_opp(fc_t, ce_t, loss, constraints;
                                    instrument_path=ip_t, z_wedge=z_wedge,
                                    n_sim=n_sim, levels=levels,
                                    independent=independent, rng=rng).result
                elseif n_sim > 0
                    estimate_opp(fc_t, ce_t, loss; instrument_path=ip_t,
                                 z_wedge=z_wedge, levels=levels, n_sim=n_sim,
                                 independent=independent, rng=rng)
                else
                    opp(fc_t, ce_t, loss; instrument_path=ip_t, z_wedge=z_wedge)
                end
            end
            delta[:, t] = r.delta
            if n_sim > 0 && r.bands !== nothing
                for l in qlev
                    bands[l][:, :, t] = r.bands[l]
                    reject[l][:, t] = r.reject[l]
                end
            end
        catch e
            if e isa SingularException || e isa LAPACKException || e isa PosDefException ||
               (e isa ArgumentError && (occursin("infeasible", lowercase(e.msg)) ||
                                        occursin("simulation draw", lowercase(e.msg))))
                n_skipped += 1
            else
                rethrow(e)
            end
        end
    end
    n_skipped > 0 && @warn "opp_sequence: $n_skipped of $n_d dates skipped (missing forecasts or failed solves) — NaN columns"

    # exact three-part revision decomposition on the plug-in operator, with
    # segment-wise cumulative preference purging so δ_tc[:, t] − δ_tc[:, t−1] ==
    # news[:, t] + aging[:, t] holds identically for all t >= 2.
    news = zeros(T, n_s, n_d)
    pref = zeros(T, n_s, n_d)
    aging = zeros(T, n_s, n_d)
    delta_tc = fill(T(NaN), n_s, n_d)
    Dy_prev = nothing
    Dz_prev = nothing
    dw_prev = nothing
    fc_prev = nothing
    ip_prev = nothing
    cum_pref = zeros(T, n_s)
    for t in 1:n_d
        fc_t = forecasts[t]
        if fc_t === missing || fc_t === nothing || !all(isfinite, @view(delta[:, t]))
            Dy_prev = nothing
            Dz_prev = nothing
            dw_prev = nothing
            fc_prev = nothing
            ip_prev = nothing
            fill!(cum_pref, zero(T))
            continue
        end
        ce_t = ce_by_date === nothing ? ce : ce_by_date[t]
        ip_t = instrument_paths === nothing ? nothing : instrument_paths[t]
        Dy_t, Dz_t, dw_t = _opp_operator_full(ce_t, loss; z_wedge=z_wedge)
        if Dy_prev !== nothing
            ey_t = _stack_loss_forecast(fc_t, loss)
            ey_prev = _stack_loss_forecast(fc_prev, loss)
            ey_shift = _stack_loss_forecast(_shift_forecast(fc_prev), loss)
            news_t = Dy_t * (ey_t - ey_shift)
            pref_t = (Dy_t - Dy_prev) * ey_shift + (dw_t - dw_prev)
            aging_t = Dy_prev * (ey_shift - ey_prev)
            if Dz_t !== nothing && Dz_prev !== nothing
                ep_t = _stack_loss_instruments(ip_t, loss, H)
                ep_prev = _stack_loss_instruments(ip_prev, loss, H)
                ep_shift = _shift_instrument_paths(ip_prev, loss, H)
                news_t .+= Dz_t * (ep_t - ep_shift)
                pref_t .+= (Dz_t - Dz_prev) * ep_shift
                aging_t .+= Dz_prev * (ep_shift - ep_prev)
            end
            news[:, t] = news_t
            pref[:, t] = pref_t
            aging[:, t] = aging_t
            cum_pref .+= pref_t
        else
            fill!(cum_pref, zero(T))
        end
        delta_tc[:, t] = delta[:, t] - cum_pref
        Dy_prev = Dy_t
        Dz_prev = Dz_t
        dw_prev = dw_t
        fc_prev = fc_t
        ip_prev = ip_t
    end

    result = OPPSequence{T}(dts, delta, delta_tc, news, pref, aging, bands, reject,
                            copy(ce.shock_labels), loss.name)
    return _with_manifest(result, capture_manifest(; seed=seed,
        settings=Dict{String,Any}("n_sim" => n_sim, "independent" => independent)))
end

"""
    opp_sensitivity(forecasts, ce, H; lambda_grid, build_loss, kwargs...)
        -> Vector{OPPSequence}

Preference-weight sensitivity (BM §4.4): rerun the [`opp_sequence`](@ref)
over `lambda_grid`, mapping each `λ` through the user's
`build_loss(λ) -> PolicyLoss` (BM: `λ ∈ 0.2…2` on unemployment). Returns one
sequence per grid point; dates are independent across the grid, so callers
can thread over `lambda_grid` if needed.
"""
function opp_sensitivity(forecasts::AbstractVector, ce::PolicyCausalEffects{T}, H::Int;
                         lambda_grid::AbstractVector{<:Real},
                         build_loss::Function, kwargs...) where {T<:AbstractFloat}
    H == ce.H || throw(ArgumentError("H = $H does not match the container H = $(ce.H)"))
    isempty(lambda_grid) && throw(ArgumentError("lambda_grid: expected at least one value"))
    return [opp_sequence(forecasts, ce, build_loss(l); kwargs...) for l in lambda_grid]
end

"""
    robust_weights(seq_builder, theta_grid) -> (theta_hat, criterion_path)

BM's robust-preferences extraction (web appendix S5): pick the loss weight
that makes past policy look most optimal,
`θ̂ = argmin_θ ‖(1/n)Σ_t δ_t(θ)‖²`. `seq_builder(θ)` must return an
[`OPPSequence`](@ref) (or a `n_s × n_dates` δ-matrix); `NaN` columns are
skipped. Returns the argmin and the criterion evaluated on the grid.
"""
function robust_weights(seq_builder::Function, theta_grid::AbstractVector{<:Real})
    isempty(theta_grid) && throw(ArgumentError("theta_grid: expected at least one value"))
    crit = Vector{Float64}(undef, length(theta_grid))
    for (i, th) in enumerate(theta_grid)
        out = seq_builder(th)
        dl = out isa OPPSequence ? out.delta : out
        ok = [t for t in 1:size(dl, 2) if all(isfinite, @view(dl[:, t]))]
        isempty(ok) && throw(ArgumentError(
            "robust_weights: seq_builder($(th)) produced no valid dates"))
        m = vec(sum(dl[:, ok]; dims=2)) ./ length(ok)
        crit[i] = sum(abs2, m)
    end
    return (theta_hat=theta_grid[argmin(crit)], criterion_path=crit)
end
