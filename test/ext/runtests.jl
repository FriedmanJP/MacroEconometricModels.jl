# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# Isolated optional weakdep extension runner (`test/ext/Project.toml`, TEST-05 #1022).
# Run from repo root:
#   OPENBLAS_NUM_THREADS=1 julia --project=test/ext --check-bounds=yes test/ext/runtests.jl

using Test

@testset "MacroEconometricModels Weakdep Extensions (test/ext)" begin
    for fname in ("test_preferences_ext.jl", "test_constrained_ext.jl", "test_io_ext.jl",
                  "test_distributed_ext.jl")
        mod = Module(gensym(:ExtTest))
        Base.include(mod, joinpath(@__DIR__, fname))
    end
end
