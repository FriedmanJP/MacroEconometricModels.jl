# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Open-world stochastic processes (`AbstractStochasticProcess`), state-space grids
(`AbstractGrid`), and the unified domain-agnostic [`@agent`](@ref) macro front-end
lowering directly to [`AgentBlockIR`](@ref) / [`AgentBlock`](@ref) (`DSL-03`, #999).

Supports discrete 1-asset and 2-asset infinite-horizon HA, continuous-time
HJB-KFE, finite-age OLG, discrete-continuous choice (DCEGM), and generic
non-convex firm/intermediary dynamic optimization problems inside one orthogonal
grammar.
"""

# =============================================================================
# Open-World Stochastic Processes (<: AbstractStochasticProcess)
# =============================================================================

"""
    RouwenhorstProcess{T<:AbstractFloat} <: AbstractStochasticProcess

Rouwenhorst (1995) finite-state Markov approximation of an AR(1) idiosyncratic
process with optional unit-mean lognormal normalization.

# Fields
- `rho::T`: AR(1) persistence parameter satisfying `abs(rho) < 1`.
- `sigma::T`: standard deviation parameter (`sigma > 0`), interpreted according to `sigma_is`.
- `n::Int`: number of discrete Markov states (`n >= 2`).
- `sigma_is::Symbol`: whether `sigma` specifies `:unconditional` or `:innovation` standard deviation.
- `normalize_mean::Bool`: if `true`, scales exponentiated states so the stationary mean equals `1`.

# See Also
[`Rouwenhorst`](@ref), [`TauchenProcess`](@ref), [`discretize_process`](@ref)
"""
struct RouwenhorstProcess{T<:AbstractFloat} <: AbstractStochasticProcess
    rho::T
    sigma::T
    n::Int
    sigma_is::Symbol
    normalize_mean::Bool

    function RouwenhorstProcess{T}(rho::T, sigma::T, n::Int, sigma_is::Symbol,
                                   normalize_mean::Bool) where {T<:AbstractFloat}
        abs(rho) < one(T) || throw(ArgumentError("Rouwenhorst: |rho| must be < 1, got $rho."))
        sigma > zero(T) || throw(ArgumentError("Rouwenhorst: sigma must be > 0, got $sigma."))
        n >= 2 || throw(ArgumentError("Rouwenhorst: n must be >= 2, got $n."))
        sigma_is in (:innovation, :unconditional) || throw(ArgumentError(
            "Rouwenhorst: sigma_is must be :innovation or :unconditional, got :$sigma_is."))
        new{T}(rho, sigma, n, sigma_is, normalize_mean)
    end
end

"""
    Rouwenhorst(rho, sigma, n; sigma_is=:unconditional, normalize_mean=true) -> RouwenhorstProcess
    Rouwenhorst(; rho=0.966, sigma=0.5, n=7, sigma_is=:unconditional, normalize_mean=true) -> RouwenhorstProcess

Construct a pure-data [`RouwenhorstProcess`](@ref) specification for use in
[`@agent`](@ref) `@shocks` declarations.

# Arguments
- `rho::Real`: AR(1) persistence parameter (`abs(rho) < 1`).
- `sigma::Real`: positive standard deviation (`sigma > 0`).
- `n::Int`: number of discrete Markov grid states (`n >= 2`).

# Keyword Arguments
- `rho::Real=0.966`: AR(1) persistence parameter in the all-keyword constructor.
- `sigma::Real=0.5`: standard deviation parameter in the all-keyword constructor.
- `n::Int=7`: number of discrete Markov states in the all-keyword constructor.
- `sigma_is::Symbol=:unconditional`: interprets `sigma` as `:unconditional` or `:innovation` standard deviation.
- `normalize_mean::Bool=true`: if `true`, normalizes the exponentiated state grid to unit stationary mean.

# Returns
- `RouwenhorstProcess{T}`: validated Markov discretization descriptor.

# Throws
- `ArgumentError`: if `abs(rho) >= 1`, `sigma <= 0`, `n < 2`, or `sigma_is` is unrecognized.

# References
- Rouwenhorst, K. G. (1995). Asset Pricing Implications of Equilibrium Business Cycle Models. In *Frontiers of Business Cycle Research*, 294–330.

# See Also
[`RouwenhorstProcess`](@ref), [`Tauchen`](@ref), [`discretize_process`](@ref)
"""
function Rouwenhorst(rho::Real, sigma::Real, n::Int;
                     sigma_is::Symbol=:unconditional,
                     normalize_mean::Bool=true)
    T = float(promote_type(typeof(rho), typeof(sigma)))
    return RouwenhorstProcess{T}(T(rho), T(sigma), n, sigma_is, normalize_mean)
end

function Rouwenhorst(; rho::Real=0.966, sigma::Real=0.5, n::Int=7,
                     sigma_is::Symbol=:unconditional,
                     normalize_mean::Bool=true)
    return Rouwenhorst(rho, sigma, n; sigma_is=sigma_is, normalize_mean=normalize_mean)
end

"""
    TauchenProcess{T<:AbstractFloat} <: AbstractStochasticProcess

Tauchen (1986) finite-state Markov approximation of an AR(1) idiosyncratic
process with optional unit-mean lognormal normalization.

# Fields
- `rho::T`: AR(1) persistence parameter satisfying `abs(rho) < 1`.
- `sigma::T`: standard deviation parameter (`sigma > 0`), interpreted according to `sigma_is`.
- `n::Int`: number of discrete Markov states (`n >= 2`).
- `m::T`: grid half-width measured in unconditional standard deviations (`m > 0`).
- `sigma_is::Symbol`: whether `sigma` specifies `:unconditional` or `:innovation` standard deviation.
- `normalize_mean::Bool`: if `true`, scales exponentiated states so the stationary mean equals `1`.

# See Also
[`Tauchen`](@ref), [`RouwenhorstProcess`](@ref), [`discretize_process`](@ref)
"""
struct TauchenProcess{T<:AbstractFloat} <: AbstractStochasticProcess
    rho::T
    sigma::T
    n::Int
    m::T
    sigma_is::Symbol
    normalize_mean::Bool

    function TauchenProcess{T}(rho::T, sigma::T, n::Int, m::T, sigma_is::Symbol,
                               normalize_mean::Bool) where {T<:AbstractFloat}
        abs(rho) < one(T) || throw(ArgumentError("Tauchen: |rho| must be < 1, got $rho."))
        sigma > zero(T) || throw(ArgumentError("Tauchen: sigma must be > 0, got $sigma."))
        n >= 2 || throw(ArgumentError("Tauchen: n must be >= 2, got $n."))
        m > zero(T) || throw(ArgumentError("Tauchen: m must be > 0, got $m."))
        sigma_is in (:innovation, :unconditional) || throw(ArgumentError(
            "Tauchen: sigma_is must be :innovation or :unconditional, got :$sigma_is."))
        new{T}(rho, sigma, n, m, sigma_is, normalize_mean)
    end
end

"""
    Tauchen(rho, sigma, n; m=3.0, sigma_is=:unconditional, normalize_mean=true) -> TauchenProcess
    Tauchen(; rho=0.95, sigma=0.2, n=7, m=3.0, sigma_is=:unconditional, normalize_mean=true) -> TauchenProcess

Construct a pure-data [`TauchenProcess`](@ref) specification for use in
[`@agent`](@ref) `@shocks` declarations.

# Arguments
- `rho::Real`: AR(1) persistence parameter (`abs(rho) < 1`).
- `sigma::Real`: positive standard deviation (`sigma > 0`).
- `n::Int`: number of discrete Markov grid states (`n >= 2`).

# Keyword Arguments
- `rho::Real=0.95`: AR(1) persistence parameter in the all-keyword constructor.
- `sigma::Real=0.2`: standard deviation parameter in the all-keyword constructor.
- `n::Int=7`: number of discrete Markov states in the all-keyword constructor.
- `m::Real=3.0`: grid half-width in unconditional standard deviations (`m > 0`).
- `sigma_is::Symbol=:unconditional`: interprets `sigma` as `:unconditional` or `:innovation` standard deviation.
- `normalize_mean::Bool=true`: if `true`, normalizes the exponentiated state grid to unit stationary mean.

# Returns
- `TauchenProcess{T}`: validated Markov discretization descriptor.

# Throws
- `ArgumentError`: if `abs(rho) >= 1`, `sigma <= 0`, `n < 2`, `m <= 0`, or `sigma_is` is unrecognized.

# References
- Tauchen, G. (1986). Finite State Markov-Chain Approximations to Univariate and Vector Autoregressions. *Economics Letters*, 20(2), 177–181.

# See Also
[`TauchenProcess`](@ref), [`Rouwenhorst`](@ref), [`discretize_process`](@ref)
"""
function Tauchen(rho::Real, sigma::Real, n::Int;
                 m::Real=3.0,
                 sigma_is::Symbol=:unconditional,
                 normalize_mean::Bool=true)
    T = float(promote_type(typeof(rho), typeof(sigma), typeof(m)))
    return TauchenProcess{T}(T(rho), T(sigma), n, T(m), sigma_is, normalize_mean)
end

function Tauchen(; rho::Real=0.95, sigma::Real=0.2, n::Int=7,
                 m::Real=3.0,
                 sigma_is::Symbol=:unconditional,
                 normalize_mean::Bool=true)
    return Tauchen(rho, sigma, n; m=m, sigma_is=sigma_is, normalize_mean=normalize_mean)
end

"""
    PoissonJump{T<:AbstractFloat} <: AbstractStochasticProcess

Continuous-time Poisson jump idiosyncratic productivity process with discrete
levels `states` and switching intensities `rates`.

# Fields
- `states::Vector{T}`: discrete productivity levels (at least 2 states).
- `rates::Vector{T}`: finite non-negative Poisson switching intensities of the same length as `states`.

# Constructors
- `PoissonJump(states, rates)`: converts and validates state and intensity vectors.
- `PoissonJump(; states=[0.1, 0.2], rates=[0.5, 0.5])`: keyword constructor with two-state defaults.

# See Also
[`AbstractStochasticProcess`](@ref), [`discretize_process`](@ref), [`ContinuousTimeAgentBlock`](@ref)
"""
struct PoissonJump{T<:AbstractFloat} <: AbstractStochasticProcess
    states::Vector{T}
    rates::Vector{T}

    function PoissonJump{T}(states::Vector{T}, rates::Vector{T}) where {T<:AbstractFloat}
        length(states) >= 2 || throw(ArgumentError(
            "PoissonJump: requires at least 2 states, got $(length(states))."))
        length(rates) == length(states) || throw(DimensionMismatch(
            "PoissonJump: length(rates)=$(length(rates)) must equal length(states)=$(length(states))."))
        all(x -> isfinite(x) && x >= zero(T), rates) || throw(ArgumentError(
            "PoissonJump: switching rates must be finite and non-negative."))
        new{T}(states, rates)
    end
end

function PoissonJump(states::AbstractVector{<:Real}, rates::AbstractVector{<:Real})
    T = float(promote_type(eltype(states), eltype(rates)))
    return PoissonJump{T}(collect(T, states), collect(T, rates))
end

PoissonJump(; states::AbstractVector{<:Real}=[0.1, 0.2],
            rates::AbstractVector{<:Real}=[0.5, 0.5]) = PoissonJump(states, rates)

"""
    DiscreteMarkov{T<:AbstractFloat} <: AbstractStochasticProcess

Explicit finite-state discrete-time Markov chain with state levels `states`,
row-stochastic `transition` matrix, and stationary distribution `stationary_dist`.

# Fields
- `states::Vector{T}`: non-empty vector of discrete state values of length `n`.
- `transition::Matrix{T}`: `n × n` row-stochastic Markov transition matrix.
- `stationary_dist::Vector{T}`: length-`n` stationary probability vector.

# Constructors
- `DiscreteMarkov(states, transition; stationary_dist=nothing)`: computes the stationary distribution by power iteration when `stationary_dist=nothing`.

# See Also
[`AbstractStochasticProcess`](@ref), [`RouwenhorstProcess`](@ref), [`discretize_process`](@ref)
"""
struct DiscreteMarkov{T<:AbstractFloat} <: AbstractStochasticProcess
    states::Vector{T}
    transition::Matrix{T}
    stationary_dist::Vector{T}

    function DiscreteMarkov{T}(states::Vector{T}, transition::Matrix{T},
                               stationary_dist::Vector{T}) where {T<:AbstractFloat}
        n = length(states)
        n >= 1 || throw(ArgumentError("DiscreteMarkov: states must be non-empty."))
        size(transition) == (n, n) || throw(DimensionMismatch(
            "DiscreteMarkov: transition must be $(n)×$(n), got $(size(transition))."))
        length(stationary_dist) == n || throw(DimensionMismatch(
            "DiscreteMarkov: stationary_dist length must equal $n."))
        new{T}(states, transition, stationary_dist)
    end
end

function DiscreteMarkov(states::AbstractVector{<:Real},
                        transition::AbstractMatrix{<:Real};
                        stationary_dist::Union{Nothing,AbstractVector{<:Real}}=nothing)
    T = float(promote_type(eltype(states), eltype(transition)))
    P = Matrix{T}(transition)
    st = collect(T, states)
    n = length(st)
    if stationary_dist === nothing
        pi_v = fill(one(T) / T(n), n)
        for _ in 1:2000
            pi_new = P' * pi_v
            s = sum(pi_new)
            s > zero(T) && (pi_new ./= s)
            maximum(abs, pi_new .- pi_v) < T(1e-13) && (pi_v = pi_new; break)
            pi_v = pi_new
        end
        sd = pi_v
    else
        sd = collect(T, stationary_dist)
    end
    return DiscreteMarkov{T}(st, P, sd)
end

"""
    UniformProcess{T<:AbstractFloat} <: AbstractStochasticProcess
    UniformProcess(low::Real, high::Real; n::Int=5) -> UniformProcess

I.i.d. uniform idiosyncratic draw on `[low, high]` discretized on `n` equally
weighted nodes (e.g., fixed adjustment costs in lumpy-investment models).

# Fields
- `low::T`: lower bound of the uniform support.
- `high::T`: upper bound of the uniform support (`high >= low`).
- `n::Int`: number of discrete quadrature nodes (`n >= 1`).

# Keyword Arguments
- `n::Int=5`: number of discrete quadrature nodes used by `UniformProcess(low, high; n=5)`.

# See Also
[`AbstractStochasticProcess`](@ref), [`discretize_process`](@ref), [`LumpyFirmAgentBlock`](@ref)
"""
struct UniformProcess{T<:AbstractFloat} <: AbstractStochasticProcess
    low::T
    high::T
    n::Int

    function UniformProcess{T}(low::T, high::T, n::Int) where {T<:AbstractFloat}
        high >= low || throw(ArgumentError("UniformProcess: high ($high) must be >= low ($low)."))
        n >= 1 || throw(ArgumentError("UniformProcess: n must be >= 1, got $n."))
        new{T}(low, high, n)
    end
end

function UniformProcess(low::Real, high::Real; n::Int=5)
    T = float(promote_type(typeof(low), typeof(high)))
    return UniformProcess{T}(T(low), T(high), n)
end

function Base.:(==)(a::PoissonJump, b::PoissonJump)
    return a.states == b.states && a.rates == b.rates
end
function Base.:(==)(a::DiscreteMarkov, b::DiscreteMarkov)
    return a.states == b.states && a.transition == b.transition && a.stationary_dist == b.stationary_dist
end

"""
    discretize_process(p::AbstractStochasticProcess)

Convert an [`AbstractStochasticProcess`](@ref) into its discretized transition
representation (`IncomeProcess{Float64}` for discrete-time processes or
`CTPoissonIncome{Float64}` for `PoissonJump`). External packages can implement
`discretize_process(::MyProcess)` to plug custom processes into [`@agent`](@ref).
"""
function discretize_process(p::AbstractStochasticProcess)
    throw(SpecificationError(
        "discretize_process is not implemented for $(typeof(p)).";
        context="AbstractStochasticProcess"))
end

# =============================================================================
# Open-World Discretization Grids (<: AbstractGrid)
# =============================================================================

"""
    DoubleExpGrid(n::Int) <: AbstractGrid

Double-exponential 1D state-space grid clustering nodes densely near the lower
bound (e.g., near a borrowing constraint).

# Fields
- `n::Int`: number of grid points (`n >= 2`).

# See Also
[`AbstractGrid`](@ref), [`build_grid`](@ref), [`GeometricGrid`](@ref), [`PowerGrid`](@ref)
"""
struct DoubleExpGrid <: AbstractGrid
    n::Int
    function DoubleExpGrid(n::Int)
        n >= 2 || throw(ArgumentError("DoubleExpGrid: n must be >= 2, got $n."))
        new(n)
    end
end

"""
    GeometricGrid(n::Int) <: AbstractGrid

Pivot-geometric 1D state-space grid concentrating resolution near the lower
bound while covering large upper tails.

# Fields
- `n::Int`: number of grid points (`n >= 2`).

# See Also
[`AbstractGrid`](@ref), [`build_grid`](@ref), [`DoubleExpGrid`](@ref), [`PowerGrid`](@ref)
"""
struct GeometricGrid <: AbstractGrid
    n::Int
    function GeometricGrid(n::Int)
        n >= 2 || throw(ArgumentError("GeometricGrid: n must be >= 2, got $n."))
        new(n)
    end
end

"""
    UniformGrid(n::Int) <: AbstractGrid

Uniformly spaced 1D state-space discretization grid.

# Fields
- `n::Int`: number of grid points (`n >= 2`).

# See Also
[`AbstractGrid`](@ref), [`build_grid`](@ref), [`DoubleExpGrid`](@ref), [`PowerGrid`](@ref)
"""
struct UniformGrid <: AbstractGrid
    n::Int
    function UniformGrid(n::Int)
        n >= 2 || throw(ArgumentError("UniformGrid: n must be >= 2, got $n."))
        new(n)
    end
end

"""
    PowerGrid(n::Int, curvature::Float64=2.0) <: AbstractGrid

Power-spaced 1D state-space grid with nodes
``a_i = \\underline{a} + (\\bar{a} - \\underline{a}) ((i - 1) / (n - 1))^p``.

# Fields
- `n::Int`: number of grid points (`n >= 2`).
- `curvature::Float64`: positive grid-clustering exponent ``p > 0`` (`1.0` yields uniform spacing; larger values cluster points near ``\\underline{a}``).

# See Also
[`AbstractGrid`](@ref), [`build_grid`](@ref), [`DoubleExpGrid`](@ref), [`UniformGrid`](@ref)
"""
struct PowerGrid <: AbstractGrid
    n::Int
    curvature::Float64
    function PowerGrid(n::Int, curvature::Real=2.0)
        n >= 2 || throw(ArgumentError("PowerGrid: n must be >= 2, got $n."))
        curvature > 0 || throw(ArgumentError("PowerGrid: curvature must be > 0, got $curvature."))
        new(n, Float64(curvature))
    end
end

"""
    build_grid(g::AbstractGrid, lb::Real, ub::Real) -> Vector{Float64}
    build_grid(kind::Symbol, lb::Real, ub::Real, n::Int) -> Vector{Float64}

Construct sorted 1D state-space grid nodes spanning `[lb, ub]`.

# Arguments
- `g::AbstractGrid`: concrete grid specification ([`DoubleExpGrid`](@ref), [`GeometricGrid`](@ref), [`UniformGrid`](@ref), [`PowerGrid`](@ref), or a user subtype).
- `kind::Symbol`: shorthand grid kind (`:double_exp`, `:geometric`, `:linear`, `:uniform`, or `:power`) for the symbol-dispatch method.
- `lb::Real`: lower grid endpoint.
- `ub::Real`: upper grid endpoint.
- `n::Int`: number of grid points (`n >= 2`) for the symbol-dispatch method.

# Returns
- `Vector{Float64}`: sorted vector of grid nodes starting at `lb` and ending at `ub`.

# Throws
- `ArgumentError`: if `kind` is not a recognized grid symbol or `n < 2`.

# See Also
[`AbstractGrid`](@ref), [`DoubleExpGrid`](@ref), [`GeometricGrid`](@ref), [`UniformGrid`](@ref), [`PowerGrid`](@ref)
"""
function build_grid(g::UniformGrid, lb::Real, ub::Real)
    return collect(range(Float64(lb), Float64(ub); length=g.n))
end

function build_grid(g::PowerGrid, lb::Real, ub::Real)
    lo, hi = Float64(lb), Float64(ub)
    u = range(0.0, 1.0; length=g.n)
    return Float64[lo + (hi - lo) * (ui^g.curvature) for ui in u]
end

function build_grid(g::DoubleExpGrid, lb::Real, ub::Real)
    lo, hi = Float64(lb), Float64(ub)
    span = hi - lo
    span <= 0.0 && return fill(lo, g.n)
    u = range(0.0, log(1.0 + log(1.0 + span)); length=g.n)
    pts = Float64[lo + exp(exp(ui) - 1.0) - 1.0 for ui in u]
    pts[1] = lo
    pts[end] = hi
    return pts
end

function build_grid(g::GeometricGrid, lb::Real, ub::Real)
    lo, hi = Float64(lb), Float64(ub)
    span = hi - lo
    span <= 0.0 && return fill(lo, g.n)
    pivot = 0.25
    u = range(log(pivot), log(span + pivot); length=g.n)
    pts = Float64[lo + exp(ui) - pivot for ui in u]
    pts[1] = lo
    pts[end] = hi
    return pts
end

function build_grid(kind::Symbol, lb::Real, ub::Real, n::Int)
    if kind === :double_exp
        return build_grid(DoubleExpGrid(n), lb, ub)
    elseif kind === :geometric
        return build_grid(GeometricGrid(n), lb, ub)
    elseif kind === :linear || kind === :uniform
        return build_grid(UniformGrid(n), lb, ub)
    elseif kind === :power
        return build_grid(PowerGrid(n, 2.0), lb, ub)
    else
        throw(ArgumentError(
            "build_grid: unknown grid kind `:$kind`; expected :double_exp, :geometric, :linear/:uniform, or :power."))
    end
end

_grid_symbol(::DoubleExpGrid) = :double_exp
_grid_symbol(::GeometricGrid) = :geometric
_grid_symbol(::UniformGrid) = :uniform
_grid_symbol(::PowerGrid) = :power
_grid_symbol(::AbstractGrid) = :custom
_grid_npoints(g::Union{DoubleExpGrid,GeometricGrid,UniformGrid,PowerGrid}) = g.n

# =============================================================================
# @agent Macro Parsing Helpers
# =============================================================================

function _parse_agent_time_directive(args, mod)
    clean = Any[a for a in args if !(a isa LineNumberNode)]
    isempty(clean) && throw(SpecificationError("@time requires arguments."; context="@agent"))
    clock = :discrete
    horizon = :infinite
    ages_expr = :(nothing)
    for a in clean
        if a === :discrete
            clock = :discrete
        elseif a === :continuous
            clock = :continuous
        elseif a === :infinite
            horizon = :infinite
        elseif a === :finite
            horizon = :finite
        elseif a isa Expr && (a.head === :(=) || a.head === :kw) && a.args[1] === :ages
            horizon = :finite
            ages_expr = :(UnitRange{Int}($(esc(a.args[2]))))
        else
            throw(SpecificationError(
                "@time: unexpected token `$a`; expected `discrete`, `continuous`, `infinite`, `finite`, or `ages=1:J`.";
                context="@agent"))
        end
    end
    return clock, horizon, ages_expr
end

function _parse_agent_state_stmt(stmt, mod)
    # Supports:
    #   @state a ∈ [lb, ub] grid=:double_exp n=100
    #   @state a in [lb, ub] grid=DoubleExpGrid(100)
    #   @discrete d ∈ (:work, :retire) absorbing=(:retire,) taste_scale=0.05
    if stmt isa Expr && stmt.head === :macrocall
        mname = stmt.args[1]
        margs = Any[a for a in stmt.args[2:end] if !(a isa LineNumberNode)]
        if mname === Symbol("@state")
            isempty(margs) && throw(SpecificationError("@state requires a variable declaration."; context="@agent"))
            spec = margs[1]
            vname = nothing
            lb_ex = :(0.0)
            ub_ex = :(1.0)
            if spec isa Expr && spec.head === :call && length(spec.args) == 3 &&
               (spec.args[1] === :∈ || spec.args[1] === :in) && spec.args[2] isa Symbol
                vname = spec.args[2]::Symbol
                dom = spec.args[3]
                if dom isa Expr && (dom.head === :vect || dom.head === :tuple) && length(dom.args) == 2
                    lb_ex = esc(dom.args[1])
                    ub_ex = esc(dom.args[2])
                else
                    throw(SpecificationError(
                        "@state `:$vname`: expected `[lb, ub]` bounds, got `$dom`."; context="@agent"))
                end
            elseif spec isa Symbol
                vname = spec
            else
                throw(SpecificationError("@state: invalid declaration `$spec`."; context="@agent"))
            end
            grid_ex = :(:double_exp)
            n_ex = :(100)
            has_n = false
            for extra in margs[2:end]
                if extra isa Expr && extra.head === :(=) && length(extra.args) == 2 && extra.args[1] isa Symbol
                    k, v = extra.args[1]::Symbol, extra.args[2]
                    if k === :grid
                        grid_ex = esc(v)
                    elseif k === :n || k === :n_points
                        n_ex = :(Int($(esc(v))))
                        has_n = true
                    else
                        throw(SpecificationError("@state `:$vname`: unknown option `:$k`."; context="@agent"))
                    end
                else
                    throw(SpecificationError("@state `:$vname`: unexpected option `$extra`."; context="@agent"))
                end
            end
            return quote
                let _g = $grid_ex, _lb = Float64($lb_ex), _ub = Float64($ub_ex)
                    _gsym = _g isa Symbol ? _g : $mod._grid_symbol(_g)
                    _npts = $(has_n ? n_ex : :(_g isa $mod.AbstractGrid ? $mod._grid_npoints(_g) : $n_ex))
                    $mod.AgentStateDecl($(QuoteNode(vname)); bounds=(_lb, _ub), grid=_gsym, n_points=_npts)
                end
            end
        elseif mname === Symbol("@discrete")
            isempty(margs) && throw(SpecificationError("@discrete requires a state declaration."; context="@agent"))
            spec = margs[1]
            vname = nothing
            vals = Symbol[]
            if spec isa Expr && spec.head === :call && length(spec.args) == 3 &&
               (spec.args[1] === :∈ || spec.args[1] === :in) && spec.args[2] isa Symbol
                vname = spec.args[2]::Symbol
                dom = spec.args[3]
                if dom isa Expr && (dom.head === :tuple || dom.head === :vect)
                    for el in dom.args
                        s = el isa QuoteNode ? el.value : el
                        s isa Symbol || throw(SpecificationError(
                            "@discrete `:$vname`: regime labels must be symbols, got `$el`."; context="@agent"))
                        push!(vals, s)
                    end
                else
                    throw(SpecificationError(
                        "@discrete `:$vname`: expected tuple/vector of regime symbols, got `$dom`."; context="@agent"))
                end
            else
                throw(SpecificationError("@discrete: invalid declaration `$spec`."; context="@agent"))
            end
            absorbing = Symbol[]
            taste_ex = :(0.0)
            for extra in margs[2:end]
                if extra isa Expr && extra.head === :(=) && length(extra.args) == 2 && extra.args[1] isa Symbol
                    k, v = extra.args[1]::Symbol, extra.args[2]
                    if k === :absorbing
                        if v isa QuoteNode && v.value isa Symbol
                            push!(absorbing, v.value)
                        elseif v isa Expr && (v.head === :tuple || v.head === :vect)
                            for el in v.args
                                s = el isa QuoteNode ? el.value : el
                                s isa Symbol && push!(absorbing, s)
                            end
                        end
                    elseif k === :taste_scale
                        taste_ex = :(Float64($(esc(v))))
                    else
                        throw(SpecificationError("@discrete `:$vname`: unknown option `:$k`."; context="@agent"))
                    end
                end
            end
            return :($mod.AgentStateDecl($(QuoteNode(vname));
                        discrete=true,
                        values=$(QuoteNode(vals)),
                        absorbing=$(QuoteNode(absorbing)),
                        taste_scale=$taste_ex))
        end
    end
    throw(SpecificationError(
        "@states: expected `@state name ∈ [lb, ub] ...` or `@discrete name ∈ (...) ...`, got `$stmt`.";
        context="@agent"))
end

function _parse_agent_shock_stmt(stmt, mod, shock_exprs, proc_exprs)
    if stmt isa Expr && stmt.head === :call && length(stmt.args) == 3 &&
       stmt.args[1] === :~ && stmt.args[2] isa Symbol
        sname = stmt.args[2]::Symbol
        rhs = stmt.args[3]
        if rhs isa Expr && rhs.head === :call && rhs.args[1] === :Normal
            _parse_shock_stmt(stmt, mod, shock_exprs, Any[])
            return
        elseif rhs isa Expr && rhs.head === :call && rhs.args[1] === :Uniform && length(rhs.args) >= 3
            push!(proc_exprs, :($(QuoteNode(sname)) => $mod.UniformProcess($(esc(rhs.args[2])), $(esc(rhs.args[3])))))
            return
        else
            push!(proc_exprs, :($(QuoteNode(sname)) => $(esc(rhs))))
            return
        end
    elseif stmt isa Symbol
        push!(shock_exprs, :($mod.ShockDecl($(QuoteNode(stmt)))))
        return
    end
    throw(SpecificationError(
        "@shocks: invalid agent shock `$stmt`; expected `e ~ Rouwenhorst(...)`, `Tauchen(...)`, `PoissonJump(...)`, `DiscreteMarkov(...)`, `Uniform(a, b)`, or `Normal(0, σ)`.";
        context="@agent"))
end

function _parse_agent_transition_stmt(stmt, mod; is_drift::Bool=false)
    if stmt isa Expr && (stmt.head === :(=) || (stmt.head === :call && length(stmt.args) == 3 && stmt.args[1] === :(==)))
        lhs = stmt.head === :(=) ? stmt.args[1] : stmt.args[2]
        rhs = _unwrap_single_block(stmt.head === :(=) ? stmt.args[2] : stmt.args[3])
        sname = if lhs isa Expr && lhs.head === Symbol("'") && length(lhs.args) == 1 && lhs.args[1] isa Symbol
            lhs.args[1]::Symbol
        elseif lhs isa Expr && lhs.head === :call && length(lhs.args) == 2 &&
               lhs.args[1] ∈ (:∂, :d, :dot) && lhs.args[2] isa Symbol
            lhs.args[2]::Symbol
        elseif lhs isa Symbol
            s = string(lhs)
            if endswith(s, "_next")
                Symbol(s[1:end-5])
            elseif is_drift && startswith(s, "d") && length(s) >= 2
                Symbol(s[2:end])
            else
                lhs
            end
        else
            throw(SpecificationError(
                "$(is_drift ? "@drift" : "@transition"): invalid LHS `$lhs`; expected `a' = ...` or `∂(a) = ...`.";
                context="@agent"))
        end
        se = parse_symexpr(rhs)
        return :($(QuoteNode(sname)) => $(QuoteNode(se)))
    end
    throw(SpecificationError(
        "$(is_drift ? "@drift" : "@transition"): expected assignment `a' = rhs` or `∂(a) = rhs`, got `$stmt`.";
        context="@agent"))
end

function _strip_integral_wrapper(ex)
    if ex isa Expr && ex.head === :call && length(ex.args) == 2 &&
       (ex.args[1] === :∫ || ex.args[1] === :integral || ex.args[1] === :mean)
        return ex.args[2]
    end
    return ex
end

function _parse_agent_aggregate_stmt(stmt, mod)
    if stmt isa Expr && (stmt.head === :(:=) || stmt.head === :(=)) && length(stmt.args) == 2 && stmt.args[1] isa Symbol
        oname = stmt.args[1]::Symbol
        rhs = _strip_integral_wrapper(_unwrap_single_block(stmt.args[2]))
        se = parse_symexpr(rhs)
        return oname, :($(QuoteNode(oname)) => $(QuoteNode(se)))
    end
    throw(SpecificationError(
        "@aggregate: expected `Out := ∫(expr)` or `Out = ∫(expr)`, got `$stmt`.";
        context="@agent"))
end

function _parse_agent_constraint_stmt(stmt, mod, idx::Int)
    lbl = Symbol("acon_", idx)
    inner = stmt
    if stmt isa Expr && stmt.head === :call && length(stmt.args) == 3 && stmt.args[1] === :(=>) &&
       stmt.args[2] isa QuoteNode && stmt.args[2].value isa Symbol
        lbl = stmt.args[2].value
        inner = _unwrap_single_block(stmt.args[3])
    end
    if inner isa Expr && inner.head === :call && length(inner.args) == 3 && inner.args[1] ∈ (:>=, :<=, :>, :<)
        op_raw = inner.args[1]::Symbol
        op = op_raw === :> ? :>= : (op_raw === :< ? :<= : op_raw)
        lhs_raw = inner.args[2]
        # Allow a' >= 0 or a >= 0
        lhs_norm = (lhs_raw isa Expr && lhs_raw.head === Symbol("'") && length(lhs_raw.args) == 1) ? lhs_raw.args[1] : lhs_raw
        lhs_se = parse_symexpr(lhs_norm)
        rhs_se = parse_symexpr(inner.args[3])
        kind = (lhs_se.kind === :ident || lhs_se.kind === :ref) ? :box : :inequality
        return :($mod.ConstraintIR($(QuoteNode(lbl)), $(QuoteNode(kind)), $(QuoteNode(lhs_se)), $(QuoteNode(op)), $(QuoteNode(rhs_se))))
    end
    throw(SpecificationError("@constraints: invalid agent constraint `$stmt`."; context="@agent"))
end

function _parse_agent_body(name::Symbol, body, mod)
    clock = :discrete
    horizon = :infinite
    ages_expr = :(nothing)
    inputs = Symbol[]
    outputs = Symbol[]
    param_exprs = Any[]
    state_exprs = Any[]
    shock_exprs = Any[]
    proc_exprs = Any[]
    controls = Symbol[]
    discount_se = nothing
    flow_se = nothing
    trans_exprs = Any[]
    terminal_se = nothing
    demo_exprs = Any[]
    cons_exprs = Any[]
    agg_exprs = Any[]
    agg_names = Symbol[]
    info_exprs = Any[]

    for stmt in _unwrap_block_stmts(body)
        stmt isa Expr && stmt.head === :macrocall || throw(SpecificationError(
            "@agent `:$name`: expected sub-directive (`@time`, `@inputs`, `@outputs`, `@parameters`, `@states`, `@shocks`, `@controls`, `@objective`, `@transition`, `@drift`, `@terminal`, `@demographics`, `@constraints`, `@aggregate`, `@information`), got `$stmt`.";
            context="@agent"))
        mname = stmt.args[1]
        margs = Any[a for a in stmt.args[2:end] if !(a isa LineNumberNode)]

        if mname === Symbol("@time")
            clock, horizon, ages_expr = _parse_agent_time_directive(margs, mod)
        elseif mname === Symbol("@inputs")
            append!(inputs, _extract_symbol_list(margs))
        elseif mname === Symbol("@outputs")
            append!(outputs, _extract_symbol_list(margs))
        elseif mname === Symbol("@parameters")
            for a in margs
                for s in _unwrap_block_stmts(a)
                    append!(param_exprs, _parse_param_stmt(s, mod))
                end
            end
        elseif mname === Symbol("@states")
            for a in margs
                for s in _unwrap_block_stmts(a)
                    push!(state_exprs, _parse_agent_state_stmt(s, mod))
                end
            end
        elseif mname === Symbol("@state") || mname === Symbol("@discrete")
            push!(state_exprs, _parse_agent_state_stmt(stmt, mod))
        elseif mname === Symbol("@shocks")
            for a in margs
                for s in _unwrap_block_stmts(a)
                    _parse_agent_shock_stmt(s, mod, shock_exprs, proc_exprs)
                end
            end
        elseif mname === Symbol("@controls")
            append!(controls, _extract_symbol_list(margs))
        elseif mname === Symbol("@objective")
            for a in margs
                for s in _unwrap_block_stmts(a)
                    if s isa Expr && (s.head === :(=) || s.head === :kw) && length(s.args) == 2 && s.args[1] isa Symbol
                        k = s.args[1]::Symbol
                        v = _unwrap_single_block(s.args[2])
                        if k === :discount || k === :beta || k === :rho
                            discount_se = parse_symexpr(v)
                        elseif k === :flow || k === :utility || k === :payoff
                            flow_se = parse_symexpr(v)
                        else
                            throw(SpecificationError("@objective: unknown key `:$k`."; context="@agent"))
                        end
                    end
                end
            end
        elseif mname === Symbol("@transition")
            for a in margs
                for s in _unwrap_block_stmts(a)
                    push!(trans_exprs, _parse_agent_transition_stmt(s, mod; is_drift=false))
                end
            end
        elseif mname === Symbol("@drift")
            clock = :continuous
            for a in margs
                for s in _unwrap_block_stmts(a)
                    push!(trans_exprs, _parse_agent_transition_stmt(s, mod; is_drift=true))
                end
            end
        elseif mname === Symbol("@terminal")
            length(margs) == 1 || throw(SpecificationError("@terminal requires a single expression."; context="@agent"))
            terminal_se = parse_symexpr(_unwrap_single_block(margs[1]))
        elseif mname === Symbol("@demographics")
            for a in margs
                for s in _unwrap_block_stmts(a)
                    if s isa Expr && s.head === :(=) && length(s.args) == 2 && s.args[1] isa Symbol
                        push!(demo_exprs, :($(QuoteNode(s.args[1]::Symbol)) => $(esc(s.args[2]))))
                    else
                        throw(SpecificationError("@demographics: expected `key = value`, got `$s`."; context="@agent"))
                    end
                end
            end
        elseif mname === Symbol("@constraints")
            for a in margs
                for s in _unwrap_block_stmts(a)
                    push!(cons_exprs, _parse_agent_constraint_stmt(s, mod, length(cons_exprs) + 1))
                end
            end
        elseif mname === Symbol("@aggregate")
            for a in margs
                for s in _unwrap_block_stmts(a)
                    oname, pair_ex = _parse_agent_aggregate_stmt(s, mod)
                    push!(agg_names, oname)
                    push!(agg_exprs, pair_ex)
                end
            end
        elseif mname === Symbol("@information")
            _parse_information_directive(margs, mod, info_exprs)
        else
            throw(SpecificationError(
                "@agent `:$name`: unrecognized sub-directive `$mname`."; context="@agent"))
        end
    end

    final_outputs = isempty(outputs) ? agg_names : outputs
    info_ex = isempty(info_exprs) ? :(nothing) : info_exprs[1]

    return quote
        $mod.AgentBlock(
            $mod.AgentBlockIR(
                $(QuoteNode(name));
                clock=$(QuoteNode(clock)),
                horizon=$(QuoteNode(horizon)),
                ages=$ages_expr,
                inputs=$(QuoteNode(inputs)),
                outputs=$(QuoteNode(final_outputs)),
                parameters=$mod.ParameterDecl[$(param_exprs...)],
                states=$mod.AgentStateDecl[$(state_exprs...)],
                shocks=$mod.ShockDecl[$(shock_exprs...)],
                controls=$(QuoteNode(controls)),
                discount=$(QuoteNode(discount_se)),
                flow=$(QuoteNode(flow_se)),
                transitions=Pair{Symbol,$mod.SymExpr}[$(trans_exprs...)],
                terminal=$(QuoteNode(terminal_se)),
                constraints=$mod.ConstraintIR[$(cons_exprs...)],
                aggregates=Pair{Symbol,$mod.SymExpr}[$(agg_exprs...)],
                information=$info_ex,
                demographics=Pair{Symbol,Any}[$(demo_exprs...)],
                processes=Pair{Symbol,Any}[$(proc_exprs...)],
            ),
        )
    end
end

"""
    @agent Name begin ... end -> AgentBlock

Define a domain-agnostic heterogeneous-agent population block lowering to
[`AgentBlockIR`](@ref) / [`AgentBlock`](@ref).

Supports discrete 1-asset/2-asset infinite-horizon HA, continuous-time HJB-KFE,
finite-age life-cycle OLG, discrete-continuous choice (DCEGM), and generic
non-convex firm/intermediary problems through orthogonal sub-directives:
`@time`, `@inputs`, `@outputs`, `@parameters`, `@states` (`@state` / `@discrete`),
`@shocks`, `@controls`, `@objective`, `@transition` / `@drift`, `@terminal`,
`@demographics`, `@constraints`, `@aggregate`, and `@information`.
"""
macro agent(name, body)
    name isa Symbol || throw(SpecificationError(
        "@agent: first argument must be a block name Symbol, got `$name`.";
        context="@agent"))
    return _parse_agent_body(name, body, MacroEconometricModels)
end
