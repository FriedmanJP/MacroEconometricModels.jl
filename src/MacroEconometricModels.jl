# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
    MacroEconometricModels

Pure-Julia macroeconometrics, time-series, multivariate, regression, panel,
input-output, and structural equilibrium modeling suite.
"""
module MacroEconometricModels

# Dependencies
using LinearAlgebra
using Random
using Statistics
using DataFrames
using StatsAPI
using StatsAPI: fit, coef, vcov, residuals, predict, fitted, r2, adjr2, aic, bic,
                dof, dof_residual, nobs, loglikelihood, nullloglikelihood,
                deviance, nulldeviance, confint, stderror, islinear,
                coefnames, coeftable, isfitted, modelmatrix, response,
                responsename, weights
using Distributions
using Distributions: loggamma
using SpecialFunctions
using PrettyTables
using Base.ScopedValues: ScopedValue, with
using SparseArrays
using FFTW
using Dates
using Printf
using Downloads
import SHA
import TOML
using DelimitedFiles
import ForwardDiff
import NLopt
import Optim
import JLD2
import MadNLPCore
import SuiteSparse
import NLPModels
using Logging
import Tables
import resvg_jll
import svg2pdf_jll

# 11-Pillar Source Includes (dependency-ordered across cross-pillar phases)
include("core/includes.jl")
include("reporting/display.jl")
include("math/includes.jl")
include("data/includes.jl")
include("io/includes.jl")
include("regression/includes_core.jl")
include("timeseries/includes_early.jl")
include("multivariate/includes_var.jl")
include("teststat/includes_core.jl")
include("multivariate/includes_vecm.jl")
include("teststat/includes_diagnostics.jl")
include("multivariate/includes_svar_factors.jl")
include("timeseries/includes_spectral.jl")
include("multivariate/includes_factor_ext.jl")
include("teststat/includes_panel.jl")
include("multivariate/includes_nowcast.jl")
include("structural/includes_core.jl")
include("regression/includes_gmm.jl")
include("timeseries/includes_models.jl")
include("regression/includes_nonparametric.jl")
include("teststat/includes_spec.jl")
include("multivariate/includes_pvar.jl")
include("regression/includes_panel.jl")
include("core/includes_cov.jl")
include("timeseries/includes_coint.jl")
include("teststat/includes_coint.jl")
include("multivariate/includes_lp.jl")
include("regression/includes_did.jl")
include("multivariate/includes_innovation.jl")
include("structural/includes_full.jl")

# Cross-cutting late dispatches (after all model and result types)
include("core/ci_dispatch.jl")
include("reporting/includes.jl")
include("core/includes_late.jl")
include("data/includes_late.jl")
include("plotting/includes.jl")

# Centralized public surface, GPL license notices, and precompilation workload
include("exports.jl")
include("license_notices.jl")
include("precompile.jl")

end # module
