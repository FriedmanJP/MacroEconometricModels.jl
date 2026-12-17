# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# PrecompileTools workload (#253, #988, #1113): lean high-leverage core entry points
# on tiny seeded synthetic inputs to cut first-call latency (TTFX) for core matrix,
# VAR, Cholesky IRF, OLS, and HP-filter workflows while keeping clean-depot precompile
# peak RSS well below 2.2 GB and wall-clock compile time fast (avoiding `irf`/`fevd`'s
# 25-branch `compute_Q` SVAR monolith as well as Optim/ForwardDiff/DataFrames/DSL).

using PrecompileTools: @setup_workload, @compile_workload

@setup_workload begin
    # Seeded so precompile inputs are deterministic (and rng-lint clean, #243).
    rng = Random.Xoshiro(0)
    Y = randn(rng, 40, 2)
    X = Y[:, 2:2]
    yv = collect(@view Y[:, 1])
    @compile_workload begin
        m = estimate_var(Y, 1)
        compute_irf(m, identify_cholesky(m), 4)
        estimate_reg(yv, X)
        filter_hp(yv)
    end
end
