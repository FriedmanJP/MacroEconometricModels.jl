# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Counterfactual module — empirical causal-effect & baseline-path adapters
# (CF-04, #384 / #1120)
#
# Lossless extractors from the package's empirical & structural-VAR / LP / VECM
# machinery into `PolicyCausalEffects`, `BaselinePath`, and `WoldRepresentation`,
# supporting uniform `Int` / `String` / `Symbol` / direct `[:π, :y]` selectors,
# importance-weighted Systematic Importance Resampling (SIR) for Arias et al.
# (2018) SVARs, and cross-horizon / cross-variable joint LP covariance draws.

# --- uniform selector resolution: Int, String, Symbol, or direct list ---------

function _cf_resolve(sel::Integer, names::Vector{String}, what::String)
    1 <= sel <= length(names) || throw(ArgumentError(
        "$what index $sel out of bounds 1:$(length(names))"))
    return Int(sel)
end

function _cf_resolve(sel::AbstractString, names::Vector{String}, what::String)
    idx = findfirst(==(String(sel)), names)
    idx === nothing && throw(ArgumentError(
        "$what \"$sel\" not found among $(names)"))
    return idx
end

_cf_resolve(sel::Symbol, names::Vector{String}, what::String) =
    _cf_resolve(String(sel), names, what)

_cf_resolve(sel, names::Vector{String}, what::String) = throw(ArgumentError(
    "$what selector must be an Int, String, or Symbol, got $(typeof(sel))"))

_cf_resolve(sel, names::Vector{String}; what::String="variable") =
    _cf_resolve(sel, names, what)

function _cf_normalize_var_pairs(xs::AbstractVector)
    out = Pair{Symbol,Any}[]
    for x in xs
        if x isa Pair
            push!(out, Symbol(first(x)) => last(x))
        elseif x isa Symbol
            push!(out, x => String(x))
        elseif x isa AbstractString
            push!(out, Symbol(x) => String(x))
        else
            throw(ArgumentError(
                "variable selector must be Symbol => (Int|String|Symbol), Symbol, or String, got $(typeof(x))"))
        end
    end
    return out
end

_cf_normalize_shocks(shocks::AbstractVector) = shocks
_cf_normalize_shocks(shock::Union{Integer,AbstractString,Symbol}) = [shock]
_cf_normalize_shocks(other) = throw(ArgumentError(
    "shock selector must be Int, String, Symbol, or Vector thereof, got $(typeof(other))"))

# --- draw-layout permutation (package (draw, h, var, shock) -> container) -----

_pce_draws_slice(D::AbstractArray{T,4}, H::Int, vi::Int, shock_idx::Vector{Int}) where {T} =
    permutedims(D[:, 1:H, vi, shock_idx], (2, 3, 1))

_bp_draws_slice(D::AbstractArray{T,4}, H::Int, vi::Int, si::Int) where {T} =
    permutedims(D[:, 1:H, vi, si], (2, 1))

function _cf_check_horizon(H::Int, avail_H::Int; what::String="irf")
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    H <= avail_H || throw(ArgumentError(
        "H = $H exceeds the available $what horizon $avail_H; re-run $what with a longer horizon — the solve horizon must exceed the reporting horizon (McKay–Wolf use H = 100)"))
    return nothing
end

# --- normalization: rescale so the FIRST instrument's impact response is +1 ---

function _pce_normalize!(Theta_x::Vector{Matrix{T}}, Theta_z::Vector{Matrix{T}},
                         Dx::Union{Nothing,Vector{Array{T,3}}},
                         Dz::Union{Nothing,Vector{Array{T,3}}},
                         labels::Vector{String}, instruments::Vector{Symbol}) where {T}
    isempty(Theta_z) && throw(ArgumentError(
        "normalize = :instrument_impact requires at least one instrument"))
    n_s = size(Theta_z[1], 2)
    guard = T(1e-10)
    for k in 1:n_s
        cscale = Theta_z[1][1, k]
        abs(cscale) >= guard || throw(ArgumentError(
            "cannot normalize: point impact response of :$(instruments[1]) to shock \"$(labels[k])\" is $cscale (|·| < 1e-10)"))
        for M in Theta_x
            M[:, k] ./= cscale
        end
        for M in Theta_z
            M[:, k] ./= cscale
        end
    end
    (Dx === nothing && Dz === nothing) && return (Dx, Dz)
    Dz === nothing && throw(ArgumentError(
        "normalize = :instrument_impact with draws requires instrument draws (Theta_z_draws) for the per-draw rescaling"))
    nd = size(Dz[1], 3)
    keep = fill(true, nd)
    for d in 1:nd, k in 1:n_s
        abs(Dz[1][1, k, d]) < guard && (keep[d] = false)
    end
    n_drop = nd - count(keep)
    if n_drop > 0
        @warn "instrument-impact normalization dropped $n_drop of $nd draws with near-zero impact response (|·| < 1e-10) of :$(instruments[1])"
    end
    kept = findall(keep)
    scale_of = (d, k) -> Dz[1][1, k, d]
    function _renorm(arrs)
        arrs === nothing && return nothing
        out = Vector{Array{T,3}}(undef, length(arrs))
        for (i, A) in enumerate(arrs)
            B = A[:, :, kept]
            for (jd, d) in enumerate(kept), k in 1:n_s
                B[:, k, jd] ./= scale_of(d, k)
            end
            out[i] = B
        end
        return out
    end
    Dx2 = _renorm(Dx)
    Dz2 = _renorm(Dz)
    return (Dx2, Dz2)
end

# --- shared builder for (values, package-layout draws) sources ----------------

function _pce_build(values::AbstractArray{T,3}, draws4::Union{Nothing,AbstractArray{T,4}},
                    variables::Vector{String}, shocknames::Vector{String},
                    shocks, outcomes::AbstractVector,
                    instruments::AbstractVector;
                    H::Int, normalize::Symbol, source::Symbol,
                    manifest::Union{ReproManifest,Nothing}=nothing) where {T<:AbstractFloat}
    normalize in (:none, :instrument_impact, :unit) || throw(ArgumentError(
        "normalize: expected :none, :instrument_impact, or :unit, got :$normalize"))
    _cf_check_horizon(H, size(values, 1))
    shk_vec = _cf_normalize_shocks(shocks)
    isempty(shk_vec) && throw(ArgumentError("shocks: expected at least one policy shock"))
    out_pairs = _cf_normalize_var_pairs(outcomes)
    ins_pairs = _cf_normalize_var_pairs(instruments)
    isempty(out_pairs) && throw(ArgumentError("outcomes: expected at least one outcome"))

    shock_idx = Int[_cf_resolve(s, shocknames, "shock") for s in shk_vec]
    out_syms = Symbol[first(p) for p in out_pairs]
    out_idx = Int[_cf_resolve(last(p), variables, "variable") for p in out_pairs]
    ins_syms = Symbol[first(p) for p in ins_pairs]
    ins_idx = Int[_cf_resolve(last(p), variables, "variable") for p in ins_pairs]

    Theta_x = [Matrix{T}(values[1:H, vi, shock_idx]) for vi in out_idx]
    Theta_z = [Matrix{T}(values[1:H, vi, shock_idx]) for vi in ins_idx]
    Dx = draws4 === nothing ? nothing :
         Array{T,3}[_pce_draws_slice(draws4, H, vi, shock_idx) for vi in out_idx]
    Dz = draws4 === nothing ? nothing :
         Array{T,3}[_pce_draws_slice(draws4, H, vi, shock_idx) for vi in ins_idx]
    labels = shocknames[shock_idx]

    if normalize === :instrument_impact || normalize === :unit
        Dx, Dz = _pce_normalize!(Theta_x, Theta_z, Dx, Dz, labels, ins_syms)
    end
    PolicyCausalEffects{T}(out_syms, ins_syms, Theta_x, Theta_z, Dx, Dz, H, labels, source, manifest)
end

function _bp_build(values::AbstractArray{T,3}, draws4::Union{Nothing,AbstractArray{T,4}},
                   variables::Vector{String}, shocknames::Vector{String},
                   nonpolicy_shock, outcomes::AbstractVector,
                   instruments::AbstractVector;
                   H::Int, negate::Bool) where {T<:AbstractFloat}
    _cf_check_horizon(H, size(values, 1))
    out_pairs = _cf_normalize_var_pairs(outcomes)
    ins_pairs = _cf_normalize_var_pairs(instruments)
    si = _cf_resolve(nonpolicy_shock, shocknames, "shock")
    out_syms = Symbol[first(p) for p in out_pairs]
    out_idx = Int[_cf_resolve(last(p), variables, "variable") for p in out_pairs]
    ins_syms = Symbol[first(p) for p in ins_pairs]
    ins_idx = Int[_cf_resolve(last(p), variables, "variable") for p in ins_pairs]
    sgn = negate ? -one(T) : one(T)
    x = [sgn .* Vector{T}(values[1:H, vi, si]) for vi in out_idx]
    z = [sgn .* Vector{T}(values[1:H, vi, si]) for vi in ins_idx]
    x_draws = draws4 === nothing ? nothing :
              Matrix{T}[sgn .* _bp_draws_slice(draws4, H, vi, si) for vi in out_idx]
    z_draws = draws4 === nothing ? nothing :
              Matrix{T}[sgn .* _bp_draws_slice(draws4, H, vi, si) for vi in ins_idx]
    label = shocknames[si] * (negate ? " (negated)" : "")
    BaselinePath{T}(out_syms, ins_syms, x, z, x_draws, z_draws, H, label)
end

# =============================================================================
# Core ImpulseResponse, BayesianImpulseResponse, SignIdentifiedSet
# =============================================================================

policy_causal_effects(ir::ImpulseResponse{T}, shocks,
                      outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Int}[];
                      H::Int=ir.horizon, normalize::Symbol=:none,
                      source::Symbol=:var) where {T<:AbstractFloat} =
    _pce_build(ir.values, ir._draws, ir.variables, ir.shocks,
               shocks, outcomes, instruments; H=H, normalize=normalize, source=source)

function policy_causal_effects(bir::BayesianImpulseResponse{T}, shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=bir.horizon, normalize::Symbol=:none,
                               source::Symbol=:bvar) where {T<:AbstractFloat}
    bir._draws === nothing && throw(ArgumentError(
        "BayesianImpulseResponse carries no stored posterior draws; re-run irf(post, horizon) on the BVARPosterior (draws are stored on the main path)"))
    _pce_build(bir.point_estimate, bir._draws, bir.variables, bir.shocks,
               shocks, outcomes, instruments; H=H, normalize=normalize, source=source)
end

policy_causal_effects(s::SignIdentifiedSet{T}, shocks,
                      outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Int}[];
                      H::Int=size(s.irf_draws, 2), normalize::Symbol=:none) where {T<:AbstractFloat} =
    _pce_build(irf_median(s), s.irf_draws, s.variables, s.shocks,
               shocks, outcomes, instruments; H=H, normalize=normalize, source=:sign_set)

"""
    baseline_path(source, nonpolicy_shock, outcomes, instruments=[]; H=..., kwargs...) -> BaselinePath{T}

Extract a baseline non-policy shock impulse trajectory (`x`, `z`, and optional uncertainty draws)
from an empirical SVAR/BVAR/VECM/LP estimate or structural DSGE/HANK/OccBin solution for policy
counterfactual evaluation.

# Arguments
- `source`: estimated model, impulse-response object, or structural solution (`ImpulseResponse`, `BayesianImpulseResponse`, `SignIdentifiedSet`, `AriasSVARResult`, `BayesianSetIdentifiedSVAR`, `SVARModel`, `ProxySVARResult`, `VARModel`, `BVARPosterior`, `VECMModel`, `LPModel` family, `SSJEconomySolution`, `Economy`, `DSGESolution`, `PerturbationSolution`, `BayesianDSGE`, `OccBinIRF`).
- `nonpolicy_shock`: driving non-policy shock index, `Symbol`, or `String` name (omitted for single-shock objects such as `SSJImpulseResponse`, `LPImpulseResponse`, and `OccBinIRF`).
- `outcomes::AbstractVector`: outcome selectors (`[:π => 1, :y => 2]` or direct `[:π, :y]`).
- `instruments::AbstractVector=Pair{Symbol,Int}[]`: policy instrument selectors (`[:i => 3]` or `[:i]`).

# Keyword Arguments
- `H::Union{Int,Nothing}=nothing`: truncation horizon (defaults to the source horizon or `T_horizon`).
- `T_horizon::Int=50`: sequence-space horizon when solving an `Economy` via `SSJ`.
- `negate::Bool=false`: flip the impulse sign so contractionary/adverse shocks follow desired sign conventions.
- `n_draws::Int=200`: number of posterior, bootstrap, or SIR draws for uncertainty bands.
- `n_boot::Int=0`: residual bootstrap replications on frequentist `VARModel` / `VECMModel` dispatches.
- `ci_method::Symbol=:bootstrap`: confidence-draw scheme (`:none`, `:bootstrap`, `:theoretical`).
- `var_model::Union{VARModel,Nothing}=nothing`: companion `VARModel` when pairing standalone SVAR results.
- `regime::Symbol=:expansion`: state-dependent LP regime (`:expansion` or `:recession`).
- `closure::Symbol=:default`: HANK sequence-space closure (`:default`, `:administered`, or `:market`).
- `solver::Symbol=:gensys`: linear rational-expectations solver (`:gensys`, `:klein`, `:blanchard_kahn`).
- `method::Union{Symbol,Nothing}=nothing`: solver alias overriding `solver` when provided.
- `dx::Union{AbstractVector,Nothing}=nothing`: initial state deviation for higher-order `PerturbationSolution`.
- `max_draws::Int=200`: maximum posterior parameter draws evaluated on `BayesianDSGE`.
- `outcomes::Union{AbstractVector,Nothing}=nothing`: keyword outcome selector on single-shock wrappers.
- `instruments::AbstractVector=Symbol[]`: keyword instrument selector on single-shock wrappers.
- `seed::Union{Integer,Nothing}=nothing`: integer seed overriding `rng` for deterministic resampling.
- `rng::AbstractRNG=Random.default_rng()`: random number generator for bootstrap or SIR draws.
- `from`: representation source (`:solution` or `:economy`) for extracting policy news matrices.
- `label`: optional parameter configuration.
- `state`: optional parameter configuration.

# Returns
- `BaselinePath{T}`: baseline outcome and instrument impulse trajectories with optional uncertainty draws.

# References
- McKay, Alisdair, and Christian K. Wolf. 2023. "What Can Time-Series Regressions Tell Us About Policy Counterfactuals?" *Econometrica* 91 (5): 1695–1725.

# See Also
[`BaselinePath`](@ref), [`policy_causal_effects`](@ref), [`counterfactual_rule`](@ref)
"""
baseline_path(ir::ImpulseResponse{T}, nonpolicy_shock,
              outcomes::AbstractVector,
              instruments::AbstractVector=Pair{Symbol,Int}[];
              H::Int=ir.horizon, negate::Bool=false) where {T<:AbstractFloat} =
    _bp_build(ir.values, ir._draws, ir.variables, ir.shocks, nonpolicy_shock,
              outcomes, instruments; H=H, negate=negate)

baseline_path(bir::BayesianImpulseResponse{T}, nonpolicy_shock,
              outcomes::AbstractVector,
              instruments::AbstractVector=Pair{Symbol,Int}[];
              H::Int=bir.horizon, negate::Bool=false) where {T<:AbstractFloat} =
    _bp_build(bir.point_estimate, bir._draws, bir.variables, bir.shocks, nonpolicy_shock,
              outcomes, instruments; H=H, negate=negate)

baseline_path(s::SignIdentifiedSet{T}, nonpolicy_shock,
              outcomes::AbstractVector,
              instruments::AbstractVector=Pair{Symbol,Int}[];
              H::Int=size(s.irf_draws, 2), negate::Bool=false) where {T<:AbstractFloat} =
    _bp_build(irf_median(s), s.irf_draws, s.variables, s.shocks, nonpolicy_shock,
              outcomes, instruments; H=H, negate=negate)

# =============================================================================
# Importance-Weighted AriasSVARResult & BayesianSetIdentifiedSVAR (SIR)
# =============================================================================

function _arias_normalize_weights(w::AbstractVector{T}) where {T<:AbstractFloat}
    isempty(w) && throw(ArgumentError("Arias/set-identified SVAR result contains 0 accepted draws"))
    w_clean = T[isfinite(x) && x > zero(T) ? x : zero(T) for x in w]
    s = sum(w_clean)
    s > zero(T) || throw(ArgumentError("Arias/set-identified SVAR importance weights sum to zero"))
    return w_clean ./ s
end

# Kitagawa (1996) variance-minimizing Systematic Importance Resampling (SIR):
# preserves every draw 1:N without duplication when weights are uniform, and
# resamples proportionally to ARRW volume/narrative weights when non-uniform.
function _systematic_resample_indices(w_norm::Vector{T}, n_out::Int, rng::AbstractRNG) where {T<:AbstractFloat}
    n_out >= 1 || throw(ArgumentError("n_draws: expected >= 1, got $n_out"))
    N = length(w_norm)
    cdf_w = cumsum(w_norm)
    cdf_w[end] = one(T)
    u0 = T(rand(rng)) / T(n_out)
    idxs = Vector{Int}(undef, n_out)
    j = 1
    @inbounds for k in 1:n_out
        u = u0 + T(k - 1) / T(n_out)
        while j < N && cdf_w[j] < u
            j += 1
        end
        idxs[k] = j
    end
    return idxs
end

function _arias_weighted_median_irf(irf_draws::Array{T,4}, w_norm::Vector{T}, H::Int) where {T<:AbstractFloat}
    _, _, n_v, n_sh = size(irf_draws)
    med = Array{T,3}(undef, H, n_v, n_sh)
    @inbounds for s in 1:n_sh, v in 1:n_v, h in 1:H
        med[h, v, s] = _weighted_quantile(@view(irf_draws[:, h, v, s]), w_norm, T(0.5))
    end
    return med
end

function _cf_pce_manifest_settings(varnames::AbstractVector{<:AbstractString},
                                   snames::AbstractVector{<:AbstractString},
                                   shocks, outcomes, instruments;
                                   H::Int, normalize::Symbol, n_draws::Int,
                                   extra...)
    vns = String[String(v) for v in varnames]
    sns = String[String(s) for s in snames]
    op = _cf_normalize_var_pairs(outcomes)
    ip = _cf_normalize_var_pairs(instruments)
    sh = _cf_normalize_shocks(shocks)
    d = Dict{String,Any}(
        "H" => H,
        "normalize" => String(normalize),
        "n_draws" => n_draws,
        "shock_idx" => Int[_cf_resolve(s, sns, "shock") for s in sh],
        "outcome_syms" => String[string(first(p)) for p in op],
        "outcome_idx" => Int[_cf_resolve(last(p), vns, "outcome") for p in op],
        "instrument_syms" => String[string(first(p)) for p in ip],
        "instrument_idx" => Int[_cf_resolve(last(p), vns, "instrument") for p in ip],
    )
    for (k, v) in extra
        d[string(k)] = v
    end
    return d
end

"""
    policy_causal_effects(r::Union{AriasSVARResult,BayesianSetIdentifiedSVAR},
                          shocks, outcomes, instruments=[];
                          H=..., normalize=:none, n_draws=size(r.irf_draws, 1),
                          seed=nothing, rng=Random.default_rng()) -> PolicyCausalEffects

Importance-weighted set-identified SVAR adapter (Arias, Rubio-Ramírez & Waggoner
2018): point estimates use the exact importance-weighted posterior median over
`r.weights`, and uncertainty draws are drawn via Kitagawa (1996) Systematic
Importance Resampling (SIR) honoring `r.weights` rather than treating `r.irf_draws`
as unweighted.

# Keyword Arguments
- `ci_method`: uncertainty-draw scheme (`:none`, `:bootstrap`, or `:theoretical`).
- `closure`: heterogeneous-agent sequence-space policy closure (`:default`, `:administered`, or `:market`).
- `dx`: optional initial state-vector perturbation for higher-order pruned `PerturbationSolution` impulses.
- `instruments`: policy instrument variable selectors (`[:i => idx]` or `[:i]`).
- `n_boot`: number of bootstrap replications (`0` disables bootstrap draws).
- `n_draws`: number of Monte Carlo, posterior, or SIR draws retained for uncertainty bands.
- `normalize`: shock normalization convention (`:none`, `:instrument_impact`, or alias `:unit`).
- `outcomes`: target outcome variable selectors (`[:π => idx, :y => idx]` or `[:π, :y]`).
- `regime`: regime selector (`:expansion` or `:recession`) for state-dependent local projections.
- `rng`: explicit `AbstractRNG` stream used for deterministic simulation or resampling.
- `seed`: optional integer seed overriding `rng` via `_resolve_repro_rng` for deterministic execution.
- `var_model`: optional companion `VARModel` supplying reduced-form dynamics for standalone SVAR identification results.
"""
function policy_causal_effects(r::AriasSVARResult{T}, shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=size(r.irf_draws, 2),
                               normalize::Symbol=:none,
                               n_draws::Int=size(r.irf_draws, 1),
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    _cf_check_horizon(H, size(r.irf_draws, 2))
    w_norm = _arias_normalize_weights(r.weights)
    pt = _arias_weighted_median_irf(r.irf_draws, w_norm, H)
    sir_idx = _systematic_resample_indices(w_norm, n_draws, rng_use)
    draws_sir = r.irf_draws[sir_idx, 1:H, :, :]
    man = capture_manifest(; seed=seed, rng=rng, data=(r,),
        settings=_cf_pce_manifest_settings(r.varnames, r.shock_names, shocks, outcomes, instruments;
                                           H=H, normalize=normalize, n_draws=n_draws))
    return _pce_build(pt, draws_sir, r.varnames, r.shock_names,
                      shocks, outcomes, instruments; H=H, normalize=normalize,
                      source=:sign_set, manifest=man)
end

function policy_causal_effects(r::BayesianSetIdentifiedSVAR{T}, shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=size(r.irf_draws, 2),
                               normalize::Symbol=:none,
                               n_draws::Int=size(r.irf_draws, 1),
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    _cf_check_horizon(H, size(r.irf_draws, 2))
    w_norm = _arias_normalize_weights(r.weights)
    pt = _arias_weighted_median_irf(r.irf_draws, w_norm, H)
    sir_idx = _systematic_resample_indices(w_norm, n_draws, rng_use)
    snames = [string("Shock ", j) for j in 1:size(r.irf_draws, 4)]
    draws_sir = r.irf_draws[sir_idx, 1:H, :, :]
    man = capture_manifest(; seed=seed, rng=rng, data=(r,),
        settings=_cf_pce_manifest_settings(r.varnames, snames, shocks, outcomes, instruments;
                                           H=H, normalize=normalize, n_draws=n_draws))
    return _pce_build(pt, draws_sir, r.varnames, snames,
                      shocks, outcomes, instruments; H=H, normalize=normalize,
                      source=:bvar, manifest=man)
end

function baseline_path(r::AriasSVARResult{T}, nonpolicy_shock,
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=size(r.irf_draws, 2), negate::Bool=false,
                       n_draws::Int=size(r.irf_draws, 1),
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    _cf_check_horizon(H, size(r.irf_draws, 2))
    w_norm = _arias_normalize_weights(r.weights)
    pt = _arias_weighted_median_irf(r.irf_draws, w_norm, H)
    sir_idx = _systematic_resample_indices(w_norm, n_draws, rng_use)
    return _bp_build(pt, r.irf_draws[sir_idx, 1:H, :, :], r.varnames, r.shock_names,
                     nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
end

function baseline_path(r::BayesianSetIdentifiedSVAR{T}, nonpolicy_shock,
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=size(r.irf_draws, 2), negate::Bool=false,
                       n_draws::Int=size(r.irf_draws, 1),
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    _cf_check_horizon(H, size(r.irf_draws, 2))
    w_norm = _arias_normalize_weights(r.weights)
    pt = _arias_weighted_median_irf(r.irf_draws, w_norm, H)
    sir_idx = _systematic_resample_indices(w_norm, n_draws, rng_use)
    snames = [string("Shock ", j) for j in 1:size(r.irf_draws, 4)]
    return _bp_build(pt, r.irf_draws[sir_idx, 1:H, :, :], r.varnames, snames,
                     nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
end

# =============================================================================
# SVARModel, UhligSVARResult, RobustBayesResult, ProxySVARResult, MaxShareResult,
# AbstractNonGaussianSVAR, VARModel, BVARPosterior, VECMModel, TVPVARPosterior
# =============================================================================

function policy_causal_effects(svar::SVARModel{T}, shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=20, normalize::Symbol=:none,
                               var_model::Union{Nothing,VARModel{T}}=svar.model,
                               ci_method::Symbol=:none, n_boot::Int=200,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    if svar.model !== nothing
        ir = irf(svar, H; ci_method=ci_method, n_boot=n_boot, rng=rng_use)
        return policy_causal_effects(ir, shocks, outcomes, instruments; H=H, normalize=normalize)
    end
    var_model !== nothing || throw(ArgumentError(
        "SVARModel carries no underlying VARModel; pass var_model=m"))
    P_imp = Matrix{T}(svar.A \ svar.B)
    return _pce_from_var_impact(var_model, P_imp, svar.shock_names, shocks, outcomes, instruments;
                                H=H, normalize=normalize, n_boot=(ci_method === :bootstrap ? n_boot : 0),
                                seed=seed, rng=rng)
end

function baseline_path(svar::SVARModel{T}, nonpolicy_shock,
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=20, negate::Bool=false,
                       var_model::Union{Nothing,VARModel{T}}=svar.model,
                       ci_method::Symbol=:none, n_boot::Int=200,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    if svar.model !== nothing
        ir = irf(svar, H; ci_method=ci_method, n_boot=n_boot, rng=rng_use)
        return baseline_path(ir, nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
    end
    var_model !== nothing || throw(ArgumentError(
        "SVARModel carries no underlying VARModel; pass var_model=m"))
    P_imp = Matrix{T}(svar.A \ svar.B)
    A = extract_ar_coefficients(var_model.B, nvars(var_model), var_model.p)
    vals = _cf_structural_ma(A, P_imp, H)
    return _bp_build(vals, nothing, var_model.varnames, svar.shock_names,
                     nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
end

policy_causal_effects(r::UhligSVARResult{T}, shocks,
                      outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Int}[];
                      H::Int=size(r.irf, 1), normalize::Symbol=:none) where {T<:AbstractFloat} =
    _pce_build(r.irf, nothing, r.varnames, r.shock_names,
               shocks, outcomes, instruments; H=H, normalize=normalize, source=:sign_set)

baseline_path(r::UhligSVARResult{T}, nonpolicy_shock,
              outcomes::AbstractVector,
              instruments::AbstractVector=Pair{Symbol,Int}[];
              H::Int=size(r.irf, 1), negate::Bool=false) where {T<:AbstractFloat} =
    _bp_build(r.irf, nothing, r.varnames, r.shock_names, nonpolicy_shock,
              outcomes, instruments; H=H, negate=negate)

function _robust_bayes_grid_draws(r::RobustBayesResult{T}, H::Int, n_draws::Int) where {T<:AbstractFloat}
    n_draws >= 2 || throw(ArgumentError("n_draws: expected >= 2, got $n_draws"))
    _, nv, ns = size(r.lower)
    D = Array{T,4}(undef, n_draws, H, nv, ns)
    @inbounds for d in 1:n_draws
        w = T(d - 1) / T(n_draws - 1)
        for s in 1:ns, v in 1:nv, h in 1:H
            D[d, h, v, s] = (one(T) - w) * r.robust_lower[h, v, s] + w * r.robust_upper[h, v, s]
        end
    end
    return D
end

function policy_causal_effects(r::RobustBayesResult{T}, shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=size(r.lower, 1), normalize::Symbol=:none,
                               n_draws::Int=101) where {T<:AbstractFloat}
    _cf_check_horizon(H, size(r.lower, 1))
    pt = (r.lower .+ r.upper) ./ T(2)
    draws4 = _robust_bayes_grid_draws(r, H, n_draws)
    return _pce_build(pt, draws4, r.varnames, r.shock_names,
                      shocks, outcomes, instruments; H=H, normalize=normalize, source=:sign_set)
end

function baseline_path(r::RobustBayesResult{T}, nonpolicy_shock,
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=size(r.lower, 1), negate::Bool=false,
                       n_draws::Int=101) where {T<:AbstractFloat}
    _cf_check_horizon(H, size(r.lower, 1))
    pt = (r.lower .+ r.upper) ./ T(2)
    draws4 = _robust_bayes_grid_draws(r, H, n_draws)
    return _bp_build(pt, draws4, r.varnames, r.shock_names, nonpolicy_shock,
                     outcomes, instruments; H=H, negate=negate)
end

function _pce_from_var_impact(m::VARModel{T}, B0::AbstractMatrix{T},
                              snames::Vector{String}, shocks,
                              outcomes::AbstractVector, instruments::AbstractVector;
                              H::Int=20, normalize::Symbol=:none,
                              B0_vcov::Union{Nothing,AbstractMatrix{T}}=nothing,
                              n_boot::Int=0,
                              seed::Union{Integer,Nothing}=nothing,
                              rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    rng_use = _resolve_repro_rng(rng, seed)
    n = nvars(m)
    A = extract_ar_coefficients(m.B, n, m.p)
    vals = _cf_structural_ma(A, B0, H)

    draws4 = nothing
    man = nothing
    if n_boot > 0
        draws4 = Array{T,4}(undef, n_boot, H, n, size(B0, 2))
        b_seeds = rand(rng_use, UInt64, n_boot)
        has_b0_cov = B0_vcov !== nothing && size(B0_vcov) == (length(B0), length(B0)) && all(isfinite, B0_vcov)
        C_b0 = has_b0_cov ? Matrix{T}(safe_cholesky(Matrix{T}((B0_vcov + B0_vcov') ./ T(2)))) : Matrix{T}(undef, 0, 0)
        U_pool = if size(m.Y, 1) - m.p > n * m.p + 1
            U_raw = size(m.U, 1) > 0 ? m.U : begin
                Y_dep, X_reg = construct_var_matrices(m.Y, m.p)
                Y_dep - X_reg * m.B
            end
            all(iszero, U_raw) ? Matrix{T}(undef, 0, n) :
                _bootstrap_residual_pool(U_raw, size(m.B, 1); center=true, dof_adjust=true)
        else
            Matrix{T}(undef, 0, n)
        end
        _parallel_for(n_boot) do b
            local_rng = Random.Xoshiro(b_seeds[b])
            B_b = _cf18_bootstrap_var_B(m, m.Y, local_rng; U_pool=U_pool)
            A_b = extract_ar_coefficients(B_b, n, m.p)
            B0_b = has_b0_cov ? reshape(vec(Matrix{T}(B0)) + C_b0 * randn(local_rng, T, length(B0)), size(B0)) : Matrix{T}(B0)
            draws4[b, :, :, :] = _cf_structural_ma(A_b, B0_b, H)
        end
        man = capture_manifest(; seed=seed, rng=rng, data=(m, Matrix{T}(B0)),
            settings=_cf_pce_manifest_settings(m.varnames, snames, shocks, outcomes, instruments;
                                               H=H, normalize=normalize, n_draws=n_boot,
                                               n_boot=n_boot))
    end
    return _pce_build(vals, draws4, m.varnames, snames, shocks, outcomes, instruments;
                      H=H, normalize=normalize, source=:var, manifest=man)
end

function _extract_ident_impact(m::VARModel{T}, r) where {T<:AbstractFloat}
    n = nvars(m)
    B0 = if hasproperty(r, :B0) && getproperty(r, :B0) isa AbstractMatrix
        Matrix{T}(getproperty(r, :B0))
    elseif hasproperty(r, :Q) && getproperty(r, :Q) isa AbstractMatrix
        Matrix{T}(safe_cholesky(m.Sigma)) * Matrix{T}(getproperty(r, :Q))
    else
        throw(ArgumentError("cannot extract structural impact B0 or rotation Q from $(typeof(r))"))
    end
    snames = hasproperty(r, :shock_names) ? String.(getproperty(r, :shock_names)) :
             [string("shock ", j) for j in 1:size(B0, 2)]
    b0_vcov = (hasproperty(r, :vcov) && getproperty(r, :vcov) isa AbstractMatrix &&
               size(getproperty(r, :vcov)) == (length(B0), length(B0))) ?
              Matrix{T}(getproperty(r, :vcov)) : nothing
    return B0, snames, b0_vcov
end

const _VarPairedSVARResult = Union{ProxySVARResult, MaxShareResult, AbstractNonGaussianSVAR}

function policy_causal_effects(m::VARModel{T}, r::_VarPairedSVARResult, shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=20, normalize::Symbol=:none,
                               n_boot::Int=0,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    B0, snames, b0_vcov = _extract_ident_impact(m, r)
    return _pce_from_var_impact(m, B0, snames, shocks, outcomes, instruments;
                                H=H, normalize=normalize, B0_vcov=b0_vcov,
                                n_boot=n_boot, seed=seed, rng=rng)
end

function policy_causal_effects(r::_VarPairedSVARResult, shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               var_model::Union{Nothing,VARModel}=nothing,
                               kwargs...)
    m = var_model !== nothing ? var_model :
        (hasproperty(r, :model) && getproperty(r, :model) isa VARModel ? getproperty(r, :model) : nothing)
    m !== nothing || throw(ArgumentError(
        "$(nameof(typeof(r))) carries no reduced-form VAR dynamics; pass var_model=m or call policy_causal_effects(m, r, ...)"))
    return policy_causal_effects(m, r, shocks, outcomes, instruments; kwargs...)
end

function baseline_path(m::VARModel{T}, r::_VarPairedSVARResult, nonpolicy_shock,
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=20, negate::Bool=false) where {T<:AbstractFloat}
    B0, snames, _ = _extract_ident_impact(m, r)
    A = extract_ar_coefficients(m.B, nvars(m), m.p)
    vals = _cf_structural_ma(A, B0, H)
    return _bp_build(vals, nothing, m.varnames, snames, nonpolicy_shock,
                     outcomes, instruments; H=H, negate=negate)
end

function baseline_path(r::_VarPairedSVARResult, nonpolicy_shock,
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       var_model::Union{Nothing,VARModel}=nothing,
                       kwargs...)
    m = var_model !== nothing ? var_model :
        (hasproperty(r, :model) && getproperty(r, :model) isa VARModel ? getproperty(r, :model) : nothing)
    m !== nothing || throw(ArgumentError(
        "$(nameof(typeof(r))) carries no reduced-form VAR dynamics; pass var_model=m or call baseline_path(m, r, ...)"))
    return baseline_path(m, r, nonpolicy_shock, outcomes, instruments; kwargs...)
end

const _CFShockSelector = Union{Integer,Symbol,AbstractString,AbstractVector}

# Direct convenience dispatches on VARModel, BVARPosterior, VECMModel, TVPVARPosterior, SVARMAModel
function policy_causal_effects(m::VARModel{T}, shocks::_CFShockSelector, outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=20, normalize::Symbol=:none,
                               ci_method::Symbol=:none, n_boot::Int=200,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng(), irf_kwargs...) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    ir = irf(m, H; ci_method=ci_method, n_boot=n_boot, rng=rng_use, irf_kwargs...)
    return policy_causal_effects(ir, shocks, outcomes, instruments; H=H, normalize=normalize)
end

function baseline_path(m::VARModel{T}, nonpolicy_shock::_CFShockSelector, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=20, negate::Bool=false,
                       ci_method::Symbol=:none, n_boot::Int=200,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng(), irf_kwargs...) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    ir = irf(m, H; ci_method=ci_method, n_boot=n_boot, rng=rng_use, irf_kwargs...)
    return baseline_path(ir, nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
end

function policy_causal_effects(post::BVARPosterior, shocks::_CFShockSelector, outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=20, normalize::Symbol=:none, irf_kwargs...)
    bir = irf(post, H; irf_kwargs...)
    return policy_causal_effects(bir, shocks, outcomes, instruments; H=H, normalize=normalize)
end

function baseline_path(post::BVARPosterior, nonpolicy_shock::_CFShockSelector, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=20, negate::Bool=false, irf_kwargs...)
    bir = irf(post, H; irf_kwargs...)
    return baseline_path(bir, nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
end

policy_causal_effects(vecm::VECMModel, shocks::_CFShockSelector, outcomes::AbstractVector,
                      instruments::AbstractVector=Pair{Symbol,Int}[]; kwargs...) =
    policy_causal_effects(to_var(vecm), shocks, outcomes, instruments; kwargs...)

baseline_path(vecm::VECMModel, nonpolicy_shock::_CFShockSelector, outcomes::AbstractVector,
              instruments::AbstractVector=Pair{Symbol,Int}[]; kwargs...) =
    baseline_path(to_var(vecm), nonpolicy_shock, outcomes, instruments; kwargs...)

wold_representation(vecm::VECMModel; H::Int, orthogonalize::Symbol=:cholesky) =
    wold_representation(to_var(vecm); H=H, orthogonalize=orthogonalize)

function policy_causal_effects(post::TVPVARPosterior, shocks::_CFShockSelector, outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=20, normalize::Symbol=:none,
                               t::Int=post.T_eff, n_draws::Int=min(500, size(post.B_draws, 1)))
    bir = irf(post, H; t=t, n_draws=n_draws)
    return policy_causal_effects(bir, shocks, outcomes, instruments; H=H, normalize=normalize)
end

function baseline_path(post::TVPVARPosterior, nonpolicy_shock::_CFShockSelector, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=20, negate::Bool=false,
                       t::Int=post.T_eff, n_draws::Int=min(500, size(post.B_draws, 1)))
    bir = irf(post, H; t=t, n_draws=n_draws)
    return baseline_path(bir, nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
end

function policy_causal_effects(m::SVARMAModel, shocks::_CFShockSelector, outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=20, normalize::Symbol=:none)
    return policy_causal_effects(irf(m, H), shocks, outcomes, instruments; H=H, normalize=normalize)
end

function baseline_path(m::SVARMAModel, nonpolicy_shock::_CFShockSelector, outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=20, negate::Bool=false)
    return baseline_path(irf(m, H), nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
end

# =============================================================================
# Local Projection Families — Cross-Horizon & Cross-Variable Joint Covariance Draws
# =============================================================================

function _cov_to_corr_matrix(S::AbstractMatrix{T}) where {T<:AbstractFloat}
    m = size(S, 1)
    C = Matrix{T}(I, m, m)
    d = T[sqrt(max(S[i, i], zero(T))) for i in 1:m]
    @inbounds for j in 1:m, i in 1:m
        if i == j
            C[i, j] = one(T)
        elseif d[i] > zero(T) && d[j] > zero(T)
            C[i, j] = clamp(S[i, j] / (d[i] * d[j]), -one(T), one(T))
        else
            C[i, j] = zero(T)
        end
    end
    return Symmetric((C + C') ./ T(2))
end

# Build joint (n_resp * H) × (n_resp * H) influence-function correlation matrix across
# all response variables and horizons 0:(H-1) for an `LPModel`.
function _lp_joint_influence_corr(lp::LPModel{T}, H::Int) where {T<:AbstractFloat}
    T_obs = size(lp.Y, 1)
    T_span = T_obs - lp.lags
    nr = length(lp.response_vars)
    K = nr * H
    (T_span <= 2 || K == 0) && return Matrix{T}(I, K, K)

    ctrl_vars = _lp_control_vars(lp)
    shock_idx = 2
    Psi = zeros(T, T_span, K)
    bw = zeros(Int, K)
    cov_est = lp.cov_estimator
    is_white = cov_est isa WhiteEstimator
    is_dk = cov_est isa DriscollKraayEstimator
    fixed_bw = (cov_est isa NeweyWestEstimator || is_dk) ? cov_est.bandwidth : 0

    for h in 0:(H - 1)
        Y_h, X_h, valid_idx = construct_lp_matrices(lp.Y, lp.shock_var, h, lp.lags;
                                                    response_vars=lp.response_vars,
                                                    control_vars=ctrl_vars)
        T_h, k_h = size(X_h)
        XtXinv = _equilibrated_gram_inv(X_h' * X_h)
        B_h = XtXinv * (X_h' * Y_h)
        c = XtXinv[shock_idx, :]
        for jcol in 1:nr
            col_k = (jcol - 1) * H + (h + 1)
            u = Y_h[:, jcol] - X_h * B_h[:, jcol]
            if is_white
                variant = cov_est.variant
                hc1_scale = variant === :hc1 ? sqrt(T(T_h) / T(max(T_h - k_h, 1))) : one(T)
                @inbounds for (i, t) in enumerate(valid_idx)
                    xi = @view X_h[i, :]
                    fac = if variant === :hc0
                        one(T)
                    elseif variant === :hc1
                        hc1_scale
                    else
                        h_tt = dot(xi, XtXinv * xi)
                        denom = max(one(T) - h_tt, T(1e-10))
                        variant === :hc2 ? inv(sqrt(denom)) : inv(denom)
                    end
                    Psi[t - lp.lags, col_k] = fac * dot(c, xi) * u[i]
                end
            else
                @inbounds for (i, t) in enumerate(valid_idx)
                    Psi[t - lp.lags, col_k] = dot(c, @view X_h[i, :]) * u[i]
                end
                if is_dk && T_h > 0
                    active = 1:T_h
                    m_h = mean(@view Psi[active, col_k])
                    @inbounds for i in active
                        Psi[i, col_k] -= m_h
                    end
                end
                bw[col_k] = fixed_bw > 0 ? fixed_bw :
                            (h > 0 ? max(optimal_bandwidth_andrews(u), h + 1) : optimal_bandwidth_andrews(u))
            end
        end
    end

    Sigma = if is_white
        S0 = Matrix{T}(Psi' * Psi)
        (S0 + S0') ./ T(2)
    else
        L_common = maximum(bw; init=0)
        k_sym = (cov_est isa NeweyWestEstimator || is_dk) ? cov_est.kernel : :bartlett
        S0 = _hac_meat(Psi, L_common, k_sym)
        (S0 + S0') ./ T(2)
    end
    return Matrix{T}(_cov_to_corr_matrix(Sigma))
end

# Empirical cross-horizon & cross-response correlation from per-horizon regression
# residuals (used for LPIVModel, StateLPModel, PropensityLPModel).
function _lp_corr_from_residuals(residuals::Vector{Matrix{T}}, H::Int, nr::Int) where {T<:AbstractFloat}
    K = nr * H
    (isempty(residuals) || K == 0) && return Matrix{T}(I, K, K)
    T_max = maximum(size(U, 1) for U in @view(residuals[1:H]))
    T_max <= 2 && return Matrix{T}(I, K, K)
    U_pad = zeros(T, T_max, K)
    for h in 1:H
        Uh = residuals[h]
        Th = size(Uh, 1)
        for j in 1:min(nr, size(Uh, 2))
            col_k = (j - 1) * H + h
            u_j = @view Uh[:, j]
            mu_j = mean(u_j)
            @inbounds for i in 1:Th
                U_pad[i, col_k] = u_j[i] - mu_j
            end
        end
    end
    L_bw = max(1, min(H, T_max ÷ 4))
    S0 = _hac_meat(U_pad, L_bw, :bartlett)
    return Matrix{T}(_cov_to_corr_matrix((S0 + S0') ./ T(2)))
end

function _lp_smooth_corr(m::SmoothLPModel{T}, H::Int) where {T<:AbstractFloat}
    nr = length(m.response_vars)
    nb = size(m.theta, 1)
    B_sub = Matrix{T}(@view m.spline_basis.basis_matrix[1:H, :])
    # Block-diagonal B-spline projection I_nr ⊗ B_sub acting on m.vcov_theta
    P_proj = zeros(T, nr * H, nr * nb)
    for j in 1:nr
        P_proj[((j - 1) * H + 1):(j * H), ((j - 1) * nb + 1):(j * nb)] .= B_sub
    end
    V_irf = P_proj * m.vcov_theta * P_proj'
    return Matrix{T}(_cov_to_corr_matrix((V_irf + V_irf') ./ T(2)))
end

# Sample `n_draws × H × nr × 1` joint Gaussian LP draws matching marginal `se_mat[1:H, 1:nr]`
# while honoring the cross-horizon & cross-variable correlation matrix `C_joint`.
function _lp_joint_draws_1shock(values_mat::AbstractMatrix{T}, se_mat::AbstractMatrix{T},
                                C_joint::AbstractMatrix{T}, H::Int, n_draws::Int,
                                rng::AbstractRNG) where {T<:AbstractFloat}
    n_draws >= 1 || throw(ArgumentError("n_draws: expected n_draws >= 1, got $n_draws"))
    nr = size(values_mat, 2)
    K = nr * H
    se_vec = Vector{T}(undef, K)
    mu_vec = Vector{T}(undef, K)
    @inbounds for j in 1:nr, h in 1:H
        idx = (j - 1) * H + h
        mu_vec[idx] = values_mat[h, j]
        se_vec[idx] = max(se_mat[h, j], zero(T))
    end
    Sigma = Diagonal(se_vec) * Matrix{T}(C_joint) * Diagonal(se_vec)
    Sigma = (Sigma + Sigma') ./ T(2)
    # PSD eigen square root so zero-SE entries (e.g. impact restrictions) never get auto-jittered
    E = eigen(Symmetric(Sigma))
    L_fac = E.vectors * Diagonal(sqrt.(max.(E.values, zero(T))))
    D = Array{T,4}(undef, n_draws, H, nr, 1)
    z = Vector{T}(undef, K)
    draw_vec = Vector{T}(undef, K)
    for d in 1:n_draws
        randn!(rng, z)
        mul!(draw_vec, L_fac, z)
        draw_vec .+= mu_vec
        @inbounds for j in 1:nr, h in 1:H
            D[d, h, j, 1] = draw_vec[(j - 1) * H + h]
        end
    end
    return D
end

function _lpr_corr_matrix(lpr::LPImpulseResponse{T}, H::Int; rho_fallback::Real=0.5) where {T<:AbstractFloat}
    nr = size(lpr.values, 2)
    K = nr * H
    if lpr._cross_cov !== nothing && length(lpr._cross_cov) == nr
        C = zeros(T, K, K)
        for j in 1:nr
            rows = ((j - 1) * H + 1):(j * H)
            C[rows, rows] = _cov_to_corr_matrix(@view lpr._cross_cov[j][1:H, 1:H])
        end
        return C
    end
    rho = T(clamp(rho_fallback, 0.0, 0.99))
    C = zeros(T, K, K)
    for j in 1:nr, h2 in 1:H, h1 in 1:H
        C[(j - 1) * H + h1, (j - 1) * H + h2] = rho^abs(h1 - h2)
    end
    return C
end

function policy_causal_effects(lpr::LPImpulseResponse{T},
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=size(lpr.values, 1), normalize::Symbol=:none,
                               n_draws::Int=500,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    _cf_check_horizon(H, size(lpr.values, 1); what="LP irf")
    C_joint = _lpr_corr_matrix(lpr, H)
    draws4 = _lp_joint_draws_1shock(@view(lpr.values[1:H, :]), @view(lpr.se[1:H, :]),
                                    C_joint, H, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(lpr.values[1:H, :])), H, size(lpr.values, 2), 1)
    man = capture_manifest(; seed=seed, rng=rng, data=(lpr,),
        settings=_cf_pce_manifest_settings(lpr.response_vars, [lpr.shock_var], [1], outcomes, instruments;
                                           H=H, normalize=normalize, n_draws=n_draws))
    return _pce_build(values3, draws4, lpr.response_vars, [lpr.shock_var],
                      [1], outcomes, instruments; H=H, normalize=normalize,
                      source=:lp, manifest=man)
end

function policy_causal_effects(m::LPModel{T},
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Union{Nothing,Int}=nothing,
                               normalize::Symbol=:none,
                               n_draws::Int=500,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    lpr = irf(m)
    H_use = H === nothing ? size(lpr.values, 1) : H
    _cf_check_horizon(H_use, size(lpr.values, 1); what="LPModel")
    C_joint = _lp_joint_influence_corr(m, H_use)
    draws4 = _lp_joint_draws_1shock(@view(lpr.values[1:H_use, :]), @view(lpr.se[1:H_use, :]),
                                    C_joint, H_use, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(lpr.values[1:H_use, :])), H_use, size(lpr.values, 2), 1)
    man = capture_manifest(; seed=seed, rng=rng, data=(m,),
        settings=_cf_pce_manifest_settings(lpr.response_vars, [lpr.shock_var], [1], outcomes, instruments;
                                           H=H_use, normalize=normalize, n_draws=n_draws))
    return _pce_build(values3, draws4, lpr.response_vars, [lpr.shock_var],
                      [1], outcomes, instruments; H=H_use, normalize=normalize,
                      source=:lp, manifest=man)
end

function policy_causal_effects(m::LPIVModel{T},
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Union{Nothing,Int}=nothing,
                               normalize::Symbol=:none,
                               n_draws::Int=500,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    lpr = irf(m)
    H_use = H === nothing ? size(lpr.values, 1) : H
    _cf_check_horizon(H_use, size(lpr.values, 1); what="LPIVModel")
    C_joint = _lp_corr_from_residuals(m.residuals, H_use, length(m.response_vars))
    draws4 = _lp_joint_draws_1shock(@view(lpr.values[1:H_use, :]), @view(lpr.se[1:H_use, :]),
                                    C_joint, H_use, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(lpr.values[1:H_use, :])), H_use, size(lpr.values, 2), 1)
    man = capture_manifest(; seed=seed, rng=rng, data=(m,),
        settings=_cf_pce_manifest_settings(lpr.response_vars, [lpr.shock_var], [1], outcomes, instruments;
                                           H=H_use, normalize=normalize, n_draws=n_draws))
    return _pce_build(values3, draws4, lpr.response_vars, [lpr.shock_var],
                      [1], outcomes, instruments; H=H_use, normalize=normalize,
                      source=:lp, manifest=man)
end

function policy_causal_effects(m::SmoothLPModel{T},
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Union{Nothing,Int}=nothing,
                               normalize::Symbol=:none,
                               n_draws::Int=500,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    lpr = irf(m)
    H_use = H === nothing ? size(lpr.values, 1) : H
    _cf_check_horizon(H_use, size(lpr.values, 1); what="SmoothLPModel")
    C_joint = _lp_smooth_corr(m, H_use)
    draws4 = _lp_joint_draws_1shock(@view(lpr.values[1:H_use, :]), @view(lpr.se[1:H_use, :]),
                                    C_joint, H_use, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(lpr.values[1:H_use, :])), H_use, size(lpr.values, 2), 1)
    man = capture_manifest(; seed=seed, rng=rng, data=(m,),
        settings=_cf_pce_manifest_settings(lpr.response_vars, [lpr.shock_var], [1], outcomes, instruments;
                                           H=H_use, normalize=normalize, n_draws=n_draws))
    return _pce_build(values3, draws4, lpr.response_vars, [lpr.shock_var],
                      [1], outcomes, instruments; H=H_use, normalize=normalize,
                      source=:lp, manifest=man)
end

function policy_causal_effects(m::StateLPModel{T},
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               regime::Symbol=:expansion,
                               H::Union{Nothing,Int}=nothing,
                               normalize::Symbol=:none,
                               n_draws::Int=500,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    regime in (:expansion, :recession) || throw(ArgumentError(
        "regime: expected :expansion or :recession for StateLPModel policy_causal_effects, got :$regime"))
    rng_use = _resolve_repro_rng(rng, seed)
    nt = irf(m, m.horizon; regime=regime)
    H_use = H === nothing ? size(nt.values, 1) : H
    _cf_check_horizon(H_use, size(nt.values, 1); what="StateLPModel")
    C_joint = _lp_corr_from_residuals(m.residuals, H_use, length(m.response_vars))
    draws4 = _lp_joint_draws_1shock(@view(nt.values[1:H_use, :]), @view(nt.se[1:H_use, :]),
                                    C_joint, H_use, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(nt.values[1:H_use, :])), H_use, size(nt.values, 2), 1)
    rnames = m.varnames[m.response_vars]
    sname = "$(m.varnames[m.shock_var]) ($(regime))"
    man = capture_manifest(; seed=seed, rng=rng, data=(m,),
        settings=_cf_pce_manifest_settings(rnames, [sname], [1], outcomes, instruments;
                                           H=H_use, normalize=normalize, n_draws=n_draws,
                                           regime=String(regime)))
    return _pce_build(values3, draws4, rnames, [sname],
                      [1], outcomes, instruments; H=H_use, normalize=normalize,
                      source=:lp, manifest=man)
end

function policy_causal_effects(m::PropensityLPModel{T},
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Union{Nothing,Int}=nothing,
                               normalize::Symbol=:none,
                               n_draws::Int=500,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    lpr = irf(m)
    H_use = H === nothing ? size(lpr.values, 1) : H
    _cf_check_horizon(H_use, size(lpr.values, 1); what="PropensityLPModel")
    C_joint = _lp_corr_from_residuals(m.residuals, H_use, length(m.response_vars))
    draws4 = _lp_joint_draws_1shock(@view(lpr.values[1:H_use, :]), @view(lpr.se[1:H_use, :]),
                                    C_joint, H_use, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(lpr.values[1:H_use, :])), H_use, size(lpr.values, 2), 1)
    man = capture_manifest(; seed=seed, rng=rng, data=(m,),
        settings=_cf_pce_manifest_settings(lpr.response_vars, [lpr.shock_var], [1], outcomes, instruments;
                                           H=H_use, normalize=normalize, n_draws=n_draws))
    return _pce_build(values3, draws4, lpr.response_vars, [lpr.shock_var],
                      [1], outcomes, instruments; H=H_use, normalize=normalize,
                      source=:lp, manifest=man)
end

function _slp_joint_draws(slp::StructuralLP{T}, H::Int, n_draws::Int, rng::AbstractRNG) where {T<:AbstractFloat}
    ir = slp.irf
    if ir._draws !== nothing && size(ir._draws, 1) > 0 && size(ir._draws, 2) >= H
        return ir._draws[:, 1:H, :, :]
    end
    n_draws >= 1 || throw(ArgumentError("n_draws: expected >= 1, got $n_draws"))
    _, nv, ns = size(ir.values)
    D = Array{T,4}(undef, n_draws, H, nv, ns)
    for s in 1:ns
        C_s = s <= length(slp.lp_models) ? _lp_joint_influence_corr(slp.lp_models[s], H) :
              Matrix{T}(I, nv * H, nv * H)
        D_s = _lp_joint_draws_1shock(@view(ir.values[1:H, :, s]), @view(slp.se[1:H, :, s]),
                                     C_s, H, n_draws, rng)
        D[:, :, :, s] .= @view D_s[:, :, :, 1]
    end
    return D
end

function policy_causal_effects(slp::StructuralLP{T}, shocks,
                               outcomes::AbstractVector,
                               instruments::AbstractVector=Pair{Symbol,Int}[];
                               H::Int=slp.irf.horizon, normalize::Symbol=:none,
                               n_draws::Int=500,
                               seed::Union{Integer,Nothing}=nothing,
                               rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    ir = slp.irf
    _cf_check_horizon(H, size(ir.values, 1); what="StructuralLP")
    draws4 = _slp_joint_draws(slp, H, n_draws, rng_use)
    man = ir._draws !== nothing ? nothing :
          capture_manifest(; seed=seed, rng=rng, data=(slp,),
              settings=_cf_pce_manifest_settings(ir.variables, ir.shocks, shocks, outcomes, instruments;
                                                 H=H, normalize=normalize, n_draws=n_draws))
    return _pce_build(@view(ir.values[1:H, :, :]), draws4, ir.variables, ir.shocks,
                      shocks, outcomes, instruments; H=H, normalize=normalize,
                      source=:lp, manifest=man)
end

# `baseline_path` across StructuralLP and all single-shock LP families (preserving cross-horizon draws!)
function baseline_path(slp::StructuralLP{T}, nonpolicy_shock,
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=slp.irf.horizon, negate::Bool=false,
                       n_draws::Int=500,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    ir = slp.irf
    _cf_check_horizon(H, size(ir.values, 1); what="StructuralLP")
    draws4 = _slp_joint_draws(slp, H, n_draws, rng_use)
    return _bp_build(@view(ir.values[1:H, :, :]), draws4, ir.variables, ir.shocks,
                     nonpolicy_shock, outcomes, instruments; H=H, negate=negate)
end

function baseline_path(lpr::LPImpulseResponse{T},
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Int=size(lpr.values, 1), negate::Bool=false,
                       n_draws::Int=500,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    rng_use = _resolve_repro_rng(rng, seed)
    _cf_check_horizon(H, size(lpr.values, 1); what="LP irf")
    C_joint = _lpr_corr_matrix(lpr, H)
    draws4 = _lp_joint_draws_1shock(@view(lpr.values[1:H, :]), @view(lpr.se[1:H, :]),
                                    C_joint, H, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(lpr.values[1:H, :])), H, size(lpr.values, 2), 1)
    return _bp_build(values3, draws4, lpr.response_vars, [lpr.shock_var],
                     1, outcomes, instruments; H=H, negate=negate)
end

function baseline_path(m::Union{LPModel,LPIVModel,SmoothLPModel,PropensityLPModel},
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       H::Union{Nothing,Int}=nothing, negate::Bool=false,
                       n_draws::Int=500,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng())
    T = eltype(m.Y)
    rng_use = _resolve_repro_rng(rng, seed)
    lpr = irf(m)
    H_use = H === nothing ? size(lpr.values, 1) : H
    _cf_check_horizon(H_use, size(lpr.values, 1); what=string(nameof(typeof(m))))
    C_joint = m isa LPModel ? _lp_joint_influence_corr(m, H_use) :
              m isa SmoothLPModel ? _lp_smooth_corr(m, H_use) :
              _lp_corr_from_residuals(m.residuals, H_use, length(m.response_vars))
    draws4 = _lp_joint_draws_1shock(@view(lpr.values[1:H_use, :]), @view(lpr.se[1:H_use, :]),
                                    C_joint, H_use, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(lpr.values[1:H_use, :])), H_use, size(lpr.values, 2), 1)
    return _bp_build(values3, draws4, lpr.response_vars, [lpr.shock_var],
                     1, outcomes, instruments; H=H_use, negate=negate)
end

function baseline_path(m::StateLPModel{T},
                       outcomes::AbstractVector,
                       instruments::AbstractVector=Pair{Symbol,Int}[];
                       regime::Symbol=:expansion,
                       H::Union{Nothing,Int}=nothing, negate::Bool=false,
                       n_draws::Int=500,
                       seed::Union{Integer,Nothing}=nothing,
                       rng::AbstractRNG=Random.default_rng()) where {T<:AbstractFloat}
    regime in (:expansion, :recession) || throw(ArgumentError(
        "regime: expected :expansion or :recession, got :$regime"))
    rng_use = _resolve_repro_rng(rng, seed)
    nt = irf(m, m.horizon; regime=regime)
    H_use = H === nothing ? size(nt.values, 1) : H
    _cf_check_horizon(H_use, size(nt.values, 1); what="StateLPModel")
    C_joint = _lp_corr_from_residuals(m.residuals, H_use, length(m.response_vars))
    draws4 = _lp_joint_draws_1shock(@view(nt.values[1:H_use, :]), @view(nt.se[1:H_use, :]),
                                    C_joint, H_use, n_draws, rng_use)
    values3 = reshape(Matrix{T}(@view(nt.values[1:H_use, :])), H_use, size(nt.values, 2), 1)
    rnames = m.varnames[m.response_vars]
    sname = "$(m.varnames[m.shock_var]) ($(regime))"
    return _bp_build(values3, draws4, rnames, [sname],
                     1, outcomes, instruments; H=H_use, negate=negate)
end

# =============================================================================
# Wold representation
# =============================================================================

"""
    wold_representation(m; H::Int, orthogonalize::Symbol=:cholesky, max_draws::Int=...) -> WoldRepresentation{T}

Compute the structural or reduced-form Wold moving-average representation up to horizon `H`
from an estimated `VARModel` or `BVARPosterior`.

# Arguments
- `m::Union{VARModel{T},BVARPosterior{T}}`: estimated frequentist VAR or Bayesian VAR posterior.

# Keyword Arguments
- `H::Int`: number of moving-average horizons (`0..H-1`).
- `orthogonalize::Symbol=:cholesky`: impact orthogonalization (`:cholesky` or `:none`).
- `max_draws::Int=post.n_draws`: maximum posterior draws retained on `BVARPosterior`.

# Returns
- `WoldRepresentation{T}`: moving-average tensor `(H, n, n)` with innovation covariance and optional posterior draws.

# See Also
[`WoldRepresentation`](@ref), [`policy_causal_effects`](@ref)
"""
function wold_representation(m::VARModel{T}; H::Int,
                             orthogonalize::Symbol=:cholesky) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    orthogonalize in (:cholesky, :none) || throw(ArgumentError(
        "orthogonalize: expected :cholesky or :none, got :$orthogonalize"))
    n = nvars(m)
    A = extract_ar_coefficients(m.B, n, m.p)
    P = orthogonalize == :cholesky ? Matrix{T}(safe_cholesky(m.Sigma)) : Matrix{T}(I, n, n)
    Theta = _cf_structural_ma(A, P, H)
    WoldRepresentation{T}(Theta, copy(m.Sigma), copy(m.varnames), nothing)
end

function wold_representation(post::BVARPosterior{T}; H::Int,
                             orthogonalize::Symbol=:cholesky,
                             max_draws::Int=post.n_draws) where {T<:AbstractFloat}
    H >= 1 || throw(ArgumentError("H: expected H >= 1, got $H"))
    orthogonalize in (:cholesky, :none) || throw(ArgumentError(
        "orthogonalize: expected :cholesky or :none, got :$orthogonalize"))
    max_draws >= 0 || throw(ArgumentError("max_draws: expected max_draws >= 0, got $max_draws"))
    n = post.n
    p = post.p
    B_bar = dropdims(mean(post.B_draws, dims=1), dims=1)
    Sigma_bar = Matrix{T}((dropdims(mean(post.Sigma_draws, dims=1), dims=1) .+
                           dropdims(mean(post.Sigma_draws, dims=1), dims=1)') ./ 2)
    A_bar = extract_ar_coefficients(B_bar, n, p)
    P_bar = orthogonalize == :cholesky ? Matrix{T}(safe_cholesky(Sigma_bar)) : Matrix{T}(I, n, n)
    Theta = _cf_structural_ma(A_bar, P_bar, H)

    max_draws == 0 && return WoldRepresentation{T}(Theta, Sigma_bar, copy(post.varnames), nothing)

    nd = min(max_draws, post.n_draws)
    draws = Array{T,4}(undef, H, n, n, nd)
    for d in 1:nd
        Bd = Matrix{T}(post.B_draws[d, :, :])
        Sd = Matrix{T}(post.Sigma_draws[d, :, :])
        Ad = extract_ar_coefficients(Bd, n, p)
        Pd = orthogonalize == :cholesky ? Matrix{T}(safe_cholesky(Sd)) : Matrix{T}(I, n, n)
        draws[:, :, :, d] = _cf_structural_ma(Ad, Pd, H)
    end
    WoldRepresentation{T}(Theta, Sigma_bar, copy(post.varnames), draws)
end

# --- variable-major stacking (shared with OPP CF-13 and IRF matching CF-06) ---

function _stack(blocks::AbstractDict{Symbol,<:AbstractVecOrMat}, order::AbstractVector{Symbol})
    isempty(order) && throw(ArgumentError("_stack: expected at least one block symbol"))
    for s in order
        haskey(blocks, s) || throw(ArgumentError(
            "_stack: block :$s missing from $(sort!(collect(keys(blocks))))"))
    end
    return reduce(vcat, (blocks[s] for s in order))
end
