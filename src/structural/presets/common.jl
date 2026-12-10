# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Shared composable aggregate [`EquationBlock`](@ref) builders reused across all
[`Presets`](@ref) economies (eliminating duplicated Cobb–Douglas production and
market-clearing boilerplate).
"""

"""
    cobb_douglas_firm_block(; alpha=0.36, delta=0.025, L=1.0,
                              endogenous_labor=false, name=:firms) -> EquationBlock

Canonical competitive Cobb–Douglas production block mapping `(K, Z)` (or
`(K, L, Z)` when `endogenous_labor=true`) to factor prices and output `(r, w, Y)`.

# Keyword Arguments
- `alpha::Real=0.36`: capital income share in Cobb–Douglas production.
- `delta::Real=0.025`: per-period capital depreciation rate.
- `L::Real=1.0`: fixed aggregate labor supply used when `endogenous_labor=false`.
- `endogenous_labor::Bool=false`: treat aggregate labor `L` as a time-varying input instead of fixed `L_bar`.
- `name::Symbol=:firms`: block identifier in the composed [`Economy`](@ref).
"""
function cobb_douglas_firm_block(; alpha::Real=0.36, delta::Real=0.025,
                                 L::Real=1.0, endogenous_labor::Bool=false,
                                 name::Symbol=:firms)
    if endogenous_labor
        return EquationBlock(
            name;
            inputs=[:K, :L, :Z],
            outputs=[:r, :w, :Y],
            params=[:alpha => Float64(alpha), :delta => Float64(delta)],
            variables=[:K, :L, :Z, :r, :w, :Y],
            equations=[
                :r => :(r[t] = alpha * Z[t] * (K[t - 1] / L[t])^(alpha - 1.0) - delta),
                :w => :(w[t] = (1.0 - alpha) * Z[t] * (K[t - 1] / L[t])^alpha),
                :Y => :(Y[t] = Z[t] * K[t - 1]^alpha * L[t]^(1.0 - alpha)),
            ],
        )
    end
    return EquationBlock(
        name;
        inputs=[:K, :Z],
        outputs=[:r, :w, :Y],
        params=[:alpha => Float64(alpha), :delta => Float64(delta), :L_bar => Float64(L)],
        variables=[:K, :Z, :r, :w, :Y],
        equations=[
            :r => :(r[t] = alpha * Z[t] * (K[t - 1] / L_bar)^(alpha - 1.0) - delta),
            :w => :(w[t] = (1.0 - alpha) * Z[t] * (K[t - 1] / L_bar)^alpha),
            :Y => :(Y[t] = Z[t] * K[t - 1]^alpha * L_bar^(1.0 - alpha)),
        ],
    )
end

"""
    two_asset_firm_block(; alpha=0.36, delta=0.025, L=1.0, B_supply=2.0,
                           name=:firms) -> EquationBlock

Competitive Cobb–Douglas production and liquid government-bond fiscal block
mapping `(K, r_b, Z)` to `(r_a, w, Y, tau)` for two-asset economies.

# Keyword Arguments
- `alpha::Real=0.36`: capital income share.
- `delta::Real=0.025`: capital depreciation rate.
- `L::Real=1.0`: fixed aggregate labor supply.
- `B_supply::Real=2.0`: net supply of liquid government bonds financed by lump-sum taxes `tau = r_b * B_supply`.
- `name::Symbol=:firms`: block identifier in the composed [`Economy`](@ref).
"""
function two_asset_firm_block(; alpha::Real=0.36, delta::Real=0.025,
                              L::Real=1.0, B_supply::Real=2.0,
                              name::Symbol=:firms)
    return EquationBlock(
        name;
        inputs=[:K, :r_b, :Z],
        outputs=[:r_a, :w, :Y, :tau],
        params=[:alpha => Float64(alpha), :delta => Float64(delta),
                :L_bar => Float64(L), :B_supply => Float64(B_supply)],
        variables=[:K, :r_b, :Z, :r_a, :w, :Y, :tau],
        equations=[
            :r_a => :(r_a[t] = alpha * Z[t] * (K[t - 1] / L_bar)^(alpha - 1.0) - delta),
            :w   => :(w[t] = (1.0 - alpha) * Z[t] * (K[t - 1] / L_bar)^alpha),
            :Y   => :(Y[t] = Z[t] * K[t - 1]^alpha * L_bar^(1.0 - alpha)),
            :tau => :(tau[t] = r_b[t] * B_supply),
        ],
    )
end

"""
    asset_market_block(; endogenous_labor=false, name=:asset_market) -> EquationBlock

Market-clearing residual block defining `asset_mkt = A - K` (and `labor_mkt = L_s - L`
when `endogenous_labor=true`).

# Keyword Arguments
- `endogenous_labor::Bool=false`: include the labor-market clearing residual `labor_mkt = L_s - L`.
- `name::Symbol=:asset_market`: block identifier in the composed [`Economy`](@ref).
"""
function asset_market_block(; endogenous_labor::Bool=false, name::Symbol=:asset_market)
    if endogenous_labor
        return EquationBlock(
            name;
            inputs=[:A, :K, :L_s, :L],
            outputs=[:asset_mkt, :labor_mkt],
            variables=[:A, :K, :L_s, :L, :asset_mkt, :labor_mkt],
            equations=[
                :asset_mkt => :(asset_mkt[t] = A[t] - K[t]),
                :labor_mkt => :(labor_mkt[t] = L_s[t] - L[t]),
            ],
        )
    end
    return EquationBlock(
        name;
        inputs=[:A, :K],
        outputs=[:asset_mkt],
        variables=[:A, :K, :asset_mkt],
        equations=[:asset_mkt => :(asset_mkt[t] = A[t] - K[t])],
    )
end

"""
    bond_market_block(; B_supply=0.0, name=:bond_market) -> EquationBlock

Pure-exchange risk-free bond market-clearing residual block defining
`bond_mkt = A - B_supply`.

# Keyword Arguments
- `B_supply::Real=0.0`: net supply of risk-free bonds (`0.0` for Huggett pure exchange).
- `name::Symbol=:bond_market`: block identifier in the composed [`Economy`](@ref).
"""
function bond_market_block(; B_supply::Real=0.0, name::Symbol=:bond_market)
    return EquationBlock(
        name;
        inputs=[:A],
        outputs=[:bond_mkt],
        params=[:B_supply => Float64(B_supply)],
        variables=[:A, :bond_mkt],
        equations=[:bond_mkt => :(bond_mkt[t] = A[t] - B_supply)],
    )
end

"""
    two_asset_market_block(; B_supply=2.0, name=:markets) -> EquationBlock

Simultaneous illiquid-capital (`asset_mkt = A - K`) and liquid-bond
(`bond_mkt = B - B_supply`) market-clearing residual block.

# Keyword Arguments
- `B_supply::Real=2.0`: net supply of liquid government bonds.
- `name::Symbol=:markets`: block identifier in the composed [`Economy`](@ref).
"""
function two_asset_market_block(; B_supply::Real=2.0, name::Symbol=:markets)
    return EquationBlock(
        name;
        inputs=[:A, :K, :B],
        outputs=[:asset_mkt, :bond_mkt],
        params=[:B_supply => Float64(B_supply)],
        variables=[:A, :K, :B, :asset_mkt, :bond_mkt],
        equations=[
            :asset_mkt => :(asset_mkt[t] = A[t] - K[t]),
            :bond_mkt  => :(bond_mkt[t] = B[t] - B_supply),
        ],
    )
end

"""
    kt_wage_clearing_block(; phi=2.400, name=:labor_market) -> EquationBlock

Representative Hansen–Rogerson labor-market clearing block defining
`wage_mkt = w - phi * C` for the Khan & Thomas (2008) heterogeneous-plant economy.

# Keyword Arguments
- `phi::Real=2.400`: marginal disutility of labor parameter in the Hansen–Rogerson preference specification.
- `name::Symbol=:labor_market`: block identifier in the composed [`Economy`](@ref).
"""
function kt_wage_clearing_block(; phi::Real=2.400, name::Symbol=:labor_market)
    return EquationBlock(
        name;
        inputs=[:w, :C],
        outputs=[:wage_mkt],
        params=[:phi => Float64(phi)],
        variables=[:w, :C, :wage_mkt],
        equations=[:wage_mkt => :(wage_mkt[t] = w[t] - phi * C[t])],
    )
end

"""
    credit_market_block(; alpha=0.36, name=:credit_market) -> EquationBlock

Credit-market clearing residual block defining
`credit_mkt = L - (alpha * Z / rk)^(1 / (1 - alpha))` for heterogeneous
intermediary economies (Jamilov & Monacelli 2026).

# Keyword Arguments
- `alpha::Real=0.36`: capital share determining aggregate credit demand from firms.
- `name::Symbol=:credit_market`: block identifier in the composed [`Economy`](@ref).
"""
function credit_market_block(; alpha::Real=0.36, name::Symbol=:credit_market)
    return EquationBlock(
        name;
        inputs=[:L, :rk, :Z],
        outputs=[:credit_mkt],
        params=[:alpha => Float64(alpha)],
        variables=[:L, :rk, :Z, :credit_mkt],
        equations=[
            :credit_mkt => :(credit_mkt[t] = L[t] - (alpha * Z[t] / rk[t])^(1.0 / (1.0 - alpha))),
        ],
    )
end
