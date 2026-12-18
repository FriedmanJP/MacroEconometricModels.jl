# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

@isdefined(TestContracts) || include(joinpath(@__DIR__, "contracts.jl"))

"""
Worker-level shared test fixtures for the MacroEconometricModels.jl test suite.

Included once per `ParallelTestRunner` worker (via `init_worker_code`) and exposed
to every test sandbox through `using Main.TestFixtures`. Everything here is either
a pure data generator taking an explicit seed or a `Base.OncePerProcess` lazy cache
(built on first use, then reused by every test file that runs on the same worker).
Cached values are treated as immutable: tests must not mutate them.
"""
module TestFixtures

using Random, LinearAlgebra, Statistics, Distributions, DataFrames, SparseArrays, DelimitedFiles
using MacroEconometricModels
import ..TestContracts: ContractEntry

const _MEM = MacroEconometricModels

export make_var1_data, make_ar1_data, make_random_walk, make_cointegrated_data,
       make_factor_data, simulate_arch1, simulate_garch11, _tprint,
       fixture_fred_md, fixture_fred_qd, fixture_pwt, fixture_dataset,
       fixture_var, fixture_bvar, fixture_reg, fixture_panel,
       fixture_dsge_nk, fixture_nk_econ,
       fixture_ha_huggett, fixture_ha_ss,
       register_contract!, all_contract_entries, contract_entries

# Plain println (no IOError swallowing: a closed pipe is a real failure).
_tprint(args...) = println(args...)

# =============================================================================
# Data generators (explicit seed → explicit rng)
# =============================================================================

"""
    make_var1_data(; T=200, n=3, seed=42) -> Matrix{Float64}

VAR(1) with `A = 0.5*I`, burn-in and Cholesky-scaled innovations via `dgp_var`.
"""
function make_var1_data(; T::Int=200, n::Int=3, seed::Int=42)
    dgp_var(Random.Xoshiro(seed); A=Matrix{Float64}(0.5 * I(n)),
            B0=Matrix{Float64}(I(n)), T=T).Y
end

"""
    make_ar1_data(; n=500, phi=0.7, c=0.5, sigma=1.0, seed=42) -> Vector{Float64}

Stationary AR(1) process: yₜ = c + φ yₜ₋₁ + σ εₜ.
"""
function make_ar1_data(; n::Int=500, phi::Float64=0.7, c::Float64=0.5,
                        sigma::Float64=1.0, seed::Int=42)
    rng = Random.Xoshiro(seed)
    y = zeros(n)
    y[1] = c / (1 - phi) + randn(rng)
    for t in 2:n
        y[t] = c + phi * y[t-1] + sigma * randn(rng)
    end
    y
end

"""
    make_random_walk(; n=200, seed=42) -> Vector{Float64}

I(1) random walk: yₜ = yₜ₋₁ + εₜ.
"""
function make_random_walk(; n::Int=200, seed::Int=42)
    rng = Random.Xoshiro(seed)
    cumsum(randn(rng, n))
end

"""
    make_cointegrated_data(; T_obs=200, n=3, rank=1, seed=42, alpha=nothing,
                            beta=nothing, Gamma=nothing) -> Matrix{Float64}

Parametrised VECM via `dgp_vecm` (moderate adjustment, non-zero `Gamma`, distinct trends).
"""
function make_cointegrated_data(; T_obs::Int=200, n::Int=3, rank::Int=1, seed::Int=42,
                                alpha=nothing, beta=nothing, Gamma=nothing)
    r = min(rank, n - 1)
    # Default β: each of columns 2..r+1 cointegrates against y₁ (distinct trends).
    be = if beta === nothing
        B = zeros(n, r)
        B[1, :] .= 1.0
        for j in 1:r
            B[j + 1, j] = -1.0
        end
        B
    else
        beta
    end
    al = if alpha === nothing
        # +0.3 (not −0.3): with β[j+1, j] = −1 the error-correction rate is
        # β′α = −0.3 < 0 (EC root 0.7 modulo short-run). A −0.3 here gives
        # β′α = +0.3, i.e. an EXPLOSIVE root 1.3, not cointegration.
        A = zeros(n, r)
        for j in 1:r
            A[j + 1, j] = 0.3
        end
        A
    else
        alpha
    end
    Ga = Gamma === nothing ? [Matrix{Float64}(0.2 * I, n, n)] : Gamma
    dgp_vecm(Random.Xoshiro(seed); alpha=al, beta=be, Gamma=Ga, T=T_obs).Y
end

"""
    make_factor_data(; T=200, N=20, r=3, noise=0.5, seed=42) -> (X, F_true, Lambda_true, A)

Dynamic-factor panel (VAR(1) factors) via `dgp_dynamic_factors`.
"""
function make_factor_data(; T::Int=200, N::Int=20, r::Int=3,
                           noise::Float64=0.5, seed::Int=42)
    A = Matrix{Float64}(0.7 * I, r, r)
    d = dgp_dynamic_factors(Random.Xoshiro(seed); A=A, r=r, N=N, T=T,
                            idio_sd=noise, signal_share=1.0 / (1.0 + noise^2))
    (X=d.X, F_true=d.F, Lambda_true=d.Lambda, A=d.A[1])
end

"""
    simulate_arch1(; n=1000, omega=0.1, alpha1=0.3, mu=0.0, seed=42) -> Vector{Float64}

ARCH(1) with burn-in via `dgp_garch_family`.
"""
function simulate_arch1(; n::Int=1000, omega::Float64=0.1, alpha1::Float64=0.3,
                         mu::Float64=0.0, seed::Int=42)
    dgp_garch_family(Random.Xoshiro(seed); kind=:arch, omega=omega,
                     alpha=alpha1, beta=0.0, mu=mu, T=n).y
end

"""
    simulate_garch11(; n=1000, omega=0.01, alpha1=0.05, beta1=0.90, mu=0.0, seed=42) -> Vector{Float64}

GARCH(1,1) with burn-in via `dgp_garch_family`.
"""
function simulate_garch11(; n::Int=1000, omega::Float64=0.01, alpha1::Float64=0.05,
                           beta1::Float64=0.90, mu::Float64=0.0, seed::Int=42)
    dgp_garch_family(Random.Xoshiro(seed); kind=:garch, omega=omega,
                     alpha=alpha1, beta=beta1, mu=mu, T=n).y
end

# =============================================================================
# Worker-cached datasets
# =============================================================================

const _DATASETS = Base.Lockable(Dict{Symbol,Any}())

"""
    fixture_dataset(name::Symbol)

Worker-cached `load_example(name)` (thread-safe). Treat the result as read-only.
"""
function fixture_dataset(name::Symbol)
    lock(_DATASETS) do d
        haskey(d, name) || (d[name] = load_example(name))
        d[name]
    end
end

fixture_fred_md() = fixture_dataset(:fred_md)
fixture_fred_qd() = fixture_dataset(:fred_qd)
fixture_pwt() = fixture_dataset(:pwt)

# =============================================================================
# Canonical estimated-model fixtures (fixed seeds, built lazily once per worker)
# =============================================================================

const _VAR = Base.OncePerProcess{Any}(() -> estimate_var(make_var1_data(; T=200, n=3, seed=42), 2))

"VAR(2) on a 3-variable VAR(1) DGP (`make_var1_data(T=200, n=3, seed=42)`)."
fixture_var() = _VAR()

const _BVAR = Base.OncePerProcess{Any}() do
    estimate_bvar(make_var1_data(; T=120, n=3, seed=43), 2;
                  n_draws=100, seed=4343)
end

"Small Bayesian VAR(2) posterior (100 draws)."
fixture_bvar() = _BVAR()

const _REG = Base.OncePerProcess{Any}() do
    rng = Random.Xoshiro(44)
    X = hcat(ones(120), randn(rng, 120, 2))
    y = X * [1.0, 0.5, -0.3] .+ 0.2 .* randn(rng, 120)
    estimate_reg(y, X)
end

"OLS regression `y = 1 + 0.5 x₁ − 0.3 x₂ + 0.2 ε` (n = 120)."
fixture_reg() = _REG()

const _PANEL = Base.OncePerProcess{Any}() do
    estimate_panel_reg(load_example(:grunfeld), :invest, [:value, :capital])
end

"Fixed-effects panel regression on the Grunfeld investment panel."
fixture_panel() = _PANEL()

# =============================================================================
# DSGE fixture: canonical 4-equation linear NK model
# =============================================================================

const _NK_ECON = Base.OncePerProcess{Any}() do
    @model FixtureNK begin
        @parameters begin
            beta = 0.99
            kappa = 0.15
            phi_pi = 1.5
            rho_a = 0.8
            sigma_a = 0.01
        end
        @variables y, pi, r, a
        @shocks eps_a ~ Normal(0, sigma_a)
        @equations begin
            :is     => y[t] = 𝔼[y[t + 1]] - (r[t] - 𝔼[pi[t + 1]]) + a[t]
            :nkpc   => pi[t] = beta * 𝔼[pi[t + 1]] + kappa * y[t]
            :taylor => r[t] = phi_pi * pi[t]
            :tfp    => a[t] = rho_a * a[t - 1] + eps_a[t]
        end
    end
end

"Canonical 4-equation linear NK economy (`@model FixtureNK`, built lazily once per worker)."
fixture_nk_econ() = _NK_ECON()

const _DSGE_NK = Base.OncePerProcess{Any}() do
    econ = fixture_nk_econ()
    solve(econ, Perturbation(; order=1); ss=steady_state(econ))
end

"First-order perturbation solution of the canonical NK model (`fixture_nk_econ()`)."
fixture_dsge_nk() = _DSGE_NK()

const _HA_HUGGETT = Base.OncePerProcess{Any}() do
    _MEM._huggett_example(; credit_limit=-2.0, a_max=8.0, n_a=30)
end

"Compact Huggett heterogeneous-agent model (`n_a=30`, built once per worker)."
fixture_ha_huggett() = _HA_HUGGETT()

const _HA_SS = Base.OncePerProcess{Any}() do
    _MEM._suppress_warnings() do
        compute_steady_state(fixture_ha_huggett(); max_iter=40, tol=1e-4, grid_check=:none)
    end
end

"Steady state of `fixture_ha_huggett()` (built once per worker)."
fixture_ha_ss() = _HA_SS()

# =============================================================================
# Declarative parametric contract catalog (TEST-02, #1019)
# =============================================================================

const _CONTRACT_ENTRIES = ContractEntry[]
_EMPTY_SOURCES() = ()

function register_contract!(pillar::Symbol, name::String, @nospecialize(build::Function);
                            serial::Bool=true, serial_mode::Symbol=:standard,
                            skip_fields::Vector{Symbol}=Symbol[],
                            statsapi::Union{Bool,Symbol}=:auto,
                            check_decomp::Union{Bool,Symbol}=:auto,
                            tables::Union{Bool,Symbol}=:auto,
                            repro::Union{Bool,Symbol}=:auto,
                            @nospecialize(repro_sources::Function=_EMPTY_SOURCES),
                            @nospecialize(parallel_fn::Union{Nothing,Function}=nothing),
                            reporting::Union{Bool,Symbol}=:auto,
                            reporting_table::Union{Bool,Symbol}=:auto,
                            plotting::Union{Bool,Symbol}=:auto,
                            @nospecialize(plot_kwargs::NamedTuple=(;)))
    push!(_CONTRACT_ENTRIES, ContractEntry(
        pillar, name, build, serial, serial_mode, skip_fields,
        statsapi, check_decomp, tables, repro, repro_sources, parallel_fn,
        reporting, reporting_table, plotting, plot_kwargs))
    return nothing
end

const _ALL_CATALOG_FILES = (
    "catalog_data_ts.jl",
    "catalog_multivariate.jl",
    "catalog_reg_teststat_io.jl",
    "catalog_structural_dsl_ra.jl",
    "catalog_structural_ha.jl",
)

const _PILLAR_CATALOG_FILE = Dict{Symbol,String}(
    :data              => "catalog_data_ts.jl",
    :math              => "catalog_data_ts.jl",
    :timeseries        => "catalog_data_ts.jl",
    :multivariate      => "catalog_multivariate.jl",
    :regression        => "catalog_reg_teststat_io.jl",
    :teststat          => "catalog_reg_teststat_io.jl",
    :io                => "catalog_reg_teststat_io.jl",
    :structural_dsl_ra => "catalog_structural_dsl_ra.jl",
    :structural_ha     => "catalog_structural_ha.jl",
)

const _LOADED_CATALOGS = Base.Lockable(Set{String}())

function _ensure_catalog_files!(files)
    lock(_LOADED_CATALOGS) do loaded
        for f in files
            if !(f in loaded)
                Base.include(@__MODULE__, joinpath(@__DIR__, f))
                push!(loaded, f)
            end
        end
    end
    return nothing
end

function all_contract_entries()
    _ensure_catalog_files!(_ALL_CATALOG_FILES)
    return _CONTRACT_ENTRIES
end

function contract_entries(pillars::Symbol...)
    files = String[]
    for p in pillars
        f = get(_PILLAR_CATALOG_FILE, p, nothing)
        if f === nothing
            _ensure_catalog_files!(_ALL_CATALOG_FILES)
            empty!(files)
            break
        elseif !(f in files)
            push!(files, f)
        end
    end
    isempty(files) || _ensure_catalog_files!(files)
    return filter(e -> e.pillar in pillars, _CONTRACT_ENTRIES)
end

end # module TestFixtures
