# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

include("types.jl")
include("v22_types.jl")
include("ergonomics.jl")
include("cross_section.jl")
include("validation.jl")
include("transform.jl")
include("growth_rolling.jl")
include("frequency.jl")
include("outliers.jl")
include("panel.jl")
include("summary_stats.jl")
include("examples.jl")
include("dgp/dgp_var.jl")
include("dgp/dgp_svar_nongauss.jl")
include("dgp/dgp_univariate.jl")
include("dgp/dgp_cointegration.jl")
include("dgp/dgp_volatility.jl")
include("dgp/dgp_factors.jl")
include("dgp/dgp_gdfm.jl")
include("dgp/dgp_lp.jl")
include("dgp/dgp_regression.jl")
include("dgp/dgp_regime.jl")
include("dgp/dgp_gmm.jl")
include("dgp/dgp_truth.jl")
