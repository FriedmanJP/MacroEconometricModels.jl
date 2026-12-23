# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# show.jl — display methods for IO types (publication style)

function Base.show(io::IO, d::IOData)
    if get(io, :compact, false)
        print(io, "IOData($(nsectors(d)) sectors × $(nregions(d)) regions)")
        return
    end
    nshow = min(6, length(d.sectors))
    suffix = length(d.sectors) > nshow ? " …" : ""
    rows = Any[
        "Sectors" nsectors(d);
        "Regions" nregions(d);
    ]
    !isempty(d.source) && (rows = vcat(rows, Any["Source" d.source]))
    d.year !== nothing && (rows = vcat(rows, Any["Year" d.year]))
    !isempty(d.unit) && (rows = vcat(rows, Any["Unit" d.unit]))
    rows = vcat(rows, Any["Sector labels" string(join(d.sectors[1:nshow], ", "), suffix)])
    isempty(d.extensions) ||
        (rows = vcat(rows, Any["Extensions" join(sort(collect(keys(d.extensions))), ", ")]))
    _pretty_table(io, rows;
        title="Input-Output Table (IOData)",
        column_labels=["", ""],
        alignment=[:l, :r])
end

function Base.show(io::IO, m::IOMultipliers)
    if get(io, :compact, false)
        print(io, "IOMultipliers(:$(m.type), :$(m.kind), $(length(m.sectors)) sectors)")
        return
    end
    data = hcat(m.sectors, _fmt.(m.values))
    _pretty_table(io, data;
        title="$(_label(m.type)) $(_label(m.kind)) Multipliers",
        column_labels=["Sector", "Multiplier"], alignment=[:l, :r])
end

function Base.show(io::IO, lk::LinkageResult)
    if get(io, :compact, false)
        print(io, "LinkageResult($(length(lk.sectors)) sectors)")
        return
    end
    data = hcat(lk.sectors, _fmt.(lk.Ui), _fmt.(lk.Uj), string.(lk.classification))
    _pretty_table(io, data;
        title="Linkages (Rasmussen Dispersion Indices)",
        column_labels=["Sector", "U_i (backward)", "U_j (forward)", "Class"],
        alignment=[:l, :r, :r, :l])
end

function Base.show(io::IO, m::LeontiefModel)
    if get(io, :compact, false)
        print(io, "LeontiefModel($(length(m.x)) sectors)")
        return
    end
    n = length(m.x)
    spec = Any[
        "Sectors"      n;
        "Total output" _fmt(sum(m.x));
    ]
    _pretty_table(io, spec;
        title="Leontief Demand-Driven Model",
        column_labels=["", ""],
        alignment=[:l, :r])
    nshow = min(12, n)
    secs = m.io.sectors[1:nshow]
    lbl = nshow < n ? "Leontief Inverse L (first $nshow of $n sectors)" : "Leontief Inverse L"
    _matrix_table(io, @view(m.L[1:nshow, 1:nshow]), lbl;
        row_labels=secs, col_labels=secs)
    nshow < n && _show_note(io, "Showing first $nshow of $n sectors.")
end

function Base.show(io::IO, m::GhoshModel)
    if get(io, :compact, false)
        print(io, "GhoshModel($(length(m.x)) sectors)")
        return
    end
    n = length(m.x)
    spec = Any[
        "Sectors"      n;
        "Total output" _fmt(sum(m.x));
    ]
    _pretty_table(io, spec;
        title="Ghosh Supply-Driven Model",
        column_labels=["", ""],
        alignment=[:l, :r])
    nshow = min(12, n)
    secs = m.io.sectors[1:nshow]
    lbl = nshow < n ? "Ghosh Inverse G (first $nshow of $n sectors)" : "Ghosh Inverse G"
    _matrix_table(io, @view(m.G[1:nshow, 1:nshow]), lbl;
        row_labels=secs, col_labels=secs)
    nshow < n && _show_note(io, "Showing first $nshow of $n sectors.")
end

function Base.show(io::IO, r::ExtractionResult)
    if get(io, :compact, false)
        print(io, "ExtractionResult(:$(r.mode), loss=$(_fmt(r.total_loss)))")
        return
    end
    spec = Any[
        "Extracted sector(s)" join(r.extracted, ", ");
        "Mode"                _label(r.mode);
        "Extraction share"    _fmt(r.share);
        "Total output loss"   _fmt(r.total_loss);
        "Share of GO"         _fmt_pct(r.loss_pct_go);
        "Share of GDP"        _fmt_pct(r.loss_pct_gdp);
    ]
    _pretty_table(io, spec;
        title="Hypothetical Extraction",
        column_labels=["", ""],
        alignment=[:l, :r])
end

function Base.show(io::IO, r::PriceModelResult)
    if get(io, :compact, false)
        print(io, "PriceModelResult(:$(r.mode), $(length(r.sectors)) sectors)")
        return
    end
    data = hcat(r.sectors, _fmt.(r.dv), _fmt.(r.dp), _fmt.(r.p))
    _pretty_table(io, data;
        title="Price Model ($(_label(r.mode)))",
        column_labels=["Sector", "Δv", "Δp", "p"],
        alignment=[:l, :r, :r, :r])
end

function Base.show(io::IO, r::ImpactResult)
    if get(io, :compact, false)
        print(io, "ImpactResult(:$(r.type), :$(r.kind), total=$(_fmt(r.total)))")
        return
    end
    spec = Any[
        "Type"         _label(r.type);
        "Kind"         _label(r.kind);
        "Total impact" _fmt(r.total);
    ]
    isempty(r.fixed) || (spec = vcat(spec, Any["Fixed sectors (mixed)" join(r.fixed, ", ")]))
    _pretty_table(io, spec;
        title="Input-Output Impact Analysis",
        column_labels=["", ""],
        alignment=[:l, :r])
    data = hcat(r.sectors, _fmt.(r.dy), _fmt.(r.by_sector))
    _pretty_table(io, data;
        title="Sectoral Impacts",
        column_labels=["Sector", "Δy", "Impact"],
        alignment=[:l, :r, :r])
end

function Base.show(io::IO, r::NetworkStatsResult)
    if get(io, :compact, false)
        print(io, "NetworkStatsResult($(length(r.sectors)) sectors, H=$(_fmt(r.herfindahl)))")
        return
    end
    left = Pair[
        "Sectors"       => length(r.sectors),
        "Herfindahl(λ)" => _fmt(r.herfindahl),
    ]
    right = Pair[
        "Multiplier SD" => _fmt(r.multiplier_dispersion),
    ]
    _estimation_header(io, "Input-Output Network Statistics", left, right)
    data = hcat(r.sectors, _fmt.(r.domar), _fmt.(r.multipliers),
                _fmt.(r.upstreamness), _fmt.(r.downstreamness),
                _fmt.(r.in_degree), _fmt.(r.out_degree))
    _pretty_table(io, data;
        title="Sectoral Centralities",
        column_labels=["Sector", "Domar λ", "Mult.", "Upstr.", "Downstr.",
                       "In-deg", "Out-deg"],
        alignment=[:l, :r, :r, :r, :r, :r, :r])
end

function Base.show(io::IO, r::SDAResult)
    on_str = r.on isa Symbol ? String(r.on) : string(r.on)
    if get(io, :compact, false)
        print(io, "SDAResult(:$(r.method), on=$(on_str), factors=$(length(r.factors)))")
        return
    end
    spec = Any[
        "Method"     _label(r.method);
        "Target"     on_str;
        "Factors"    join(string.(r.factors), ", ");
        "Components" length(r.total);
    ]
    _pretty_table(io, spec;
        title="Structural Decomposition Analysis",
        column_labels=["", ""],
        alignment=[:l, :r])

    ordered = Symbol[k for k in r.factors if haskey(r.effects, k)]
    for k in sort(collect(keys(r.effects)))
        k in ordered || push!(ordered, k)
    end
    n = length(r.total)
    consistent = n > 0 && length(r.residual) == n &&
                 all(length(r.effects[k]) == n for k in ordered)
    is_mult = r.method === :multiplicative
    # Multiplicative SDA factors are ratios: geometric mean preserves product identity
    # (gmean(L) * gmean(Y) == gmean(Total)); additive discrepancies (Residual) have no
    # positive-ratio geometric mean.
    fmt_agg(v; is_residual::Bool=false) = if !is_mult
        _fmt(sum(v))
    elseif is_residual || !all(x -> isfinite(x) && x > zero(eltype(v)), v)
        "—"
    else
        _fmt(exp(mean(log.(v))))
    end
    agg_lbl = is_mult ? "Geo. Mean" : "Sum"
    if consistent && n <= 8
        nrows = length(ordered) + 2
        data = Matrix{Any}(undef, nrows, n + 2)
        for (ri, k) in enumerate(ordered)
            v = r.effects[k]
            data[ri, 1] = string(_label(k), " effect")
            for j in 1:n
                data[ri, j + 1] = _fmt(v[j])
            end
            data[ri, end] = fmt_agg(v)
        end
        data[end - 1, 1] = "Residual"
        data[end, 1] = "Total"
        for j in 1:n
            data[end - 1, j + 1] = _fmt(r.residual[j])
            data[end, j + 1] = _fmt(r.total[j])
        end
        data[end - 1, end] = fmt_agg(r.residual; is_residual=true)
        data[end, end] = fmt_agg(r.total)
        _pretty_table(io, data;
            title=(is_mult ? "Factor Effects (Multiplicative Ratios)" : "Factor Effects"),
            column_labels=vcat(["Factor"], ["[$j]" for j in 1:n], [agg_lbl]),
            alignment=vcat([:l], fill(:r, n + 1)))
    elseif consistent
        nrows = length(ordered) + 2
        data = Matrix{Any}(undef, nrows, 5)
        for (ri, k) in enumerate(ordered)
            v = r.effects[k]
            data[ri, 1] = string(_label(k), " effect")
            data[ri, 2] = fmt_agg(v)
            data[ri, 3] = _fmt(mean(v))
            data[ri, 4] = _fmt(minimum(v))
            data[ri, 5] = _fmt(maximum(v))
        end
        for (offset, lbl, v, is_res) in ((1, "Residual", r.residual, true),
                                         (0, "Total", r.total, false))
            idx = nrows - offset
            data[idx, 1] = lbl
            data[idx, 2] = fmt_agg(v; is_residual=is_res)
            data[idx, 3] = _fmt(mean(v))
            data[idx, 4] = _fmt(minimum(v))
            data[idx, 5] = _fmt(maximum(v))
        end
        _pretty_table(io, data;
            title=(is_mult ? "Factor Effects Summary (Multiplicative Ratios)" : "Factor Effects Summary"),
            column_labels=["Factor", agg_lbl, "Mean", "Min", "Max"],
            alignment=[:l, :r, :r, :r, :r])
    end
end

function Base.show(io::IO, r::RASResult)
    if get(io, :compact, false)
        status = r.converged ? "converged" : "not converged"
        print(io, "RASResult(:$(r.method), $(size(r.X, 1))×$(size(r.X, 2)), $status)")
        return
    end
    max_u = isempty(r.residual_u) ? zero(eltype(r.X)) : maximum(abs, r.residual_u)
    max_v = isempty(r.residual_v) ? zero(eltype(r.X)) : maximum(abs, r.residual_v)
    spec = Any[
        "Method"             _label(r.method);
        "Dimensions"         "$(size(r.X, 1)) × $(size(r.X, 2))";
        "Converged"          _yesno(r.converged);
        "Iterations"         r.iterations;
        "Max |row residual|" _fmt_diag(max_u);
        "Max |col residual|" _fmt_diag(max_v);
    ]
    _pretty_table(io, spec;
        title="RAS / Matrix Balancing Result",
        column_labels=["", ""],
        alignment=[:l, :r])
end

function Base.show(io::IO, net::ProductionNetwork)
    if get(io, :compact, false)
        print(io, "ProductionNetwork(:$(net.nests), n=$(net.n), M=$(net.M), F=$(net.F))")
        return
    end
    has_wedges = any(m -> m > 1 + 1e-14, net.mu)
    left = Pair[
        "Nesting"   => string(net.nests),
        "Sectors"   => net.n,
        "Producers" => net.M,
    ]
    right = Pair[
        "Factors"        => net.F,
        "Wedges (μ ≠ 1)" => _yesno(has_wedges),
        "λ̃₁ (household)" => _fmt(net.lambda[1]),
    ]
    _estimation_header(io, "ProductionNetwork — Production Network", left, right)

    nshow = min(6, net.n)
    λ_out = [net.lambda[g] for g in net.outer_nodes]
    λ_rev = [net.lambda_rev[g] for g in net.outer_nodes]
    μ_out = [net.mu[g - 1] for g in net.outer_nodes]
    if has_wedges
        data = hcat(net.io.sectors[1:nshow], _fmt.(λ_out[1:nshow]),
                    _fmt.(λ_rev[1:nshow]), _fmt.(μ_out[1:nshow]))
        _pretty_table(io, data;
            title="Base Domar Weights (Real Sectors)",
            column_labels=["Sector", "λ̃ (cost)", "λ (rev)", "μ"],
            alignment=[:l, :r, :r, :r])
    else
        data = hcat(net.io.sectors[1:nshow], _fmt.(λ_out[1:nshow]))
        _pretty_table(io, data;
            title="Base Domar Weights (Real Sectors)",
            column_labels=["Sector", "λ̃"], alignment=[:l, :r])
    end
    nshow < net.n && _show_note(io, "Showing first $nshow of $(net.n) sectors.")

    Λ = net.lambda[net.M+2:net.M+1+net.F]
    Λr = net.lambda_rev[net.M+2:net.M+1+net.F]
    fnames = length(net.node_names) >= net.M + 1 + net.F ?
        net.node_names[net.M+2:net.M+1+net.F] : ["factor$f" for f in 1:net.F]
    if has_wedges
        fdata = vcat(
            hcat(fnames, _fmt.(Λ), _fmt.(Λr)),
            Any["Sum" _fmt(sum(Λ)) _fmt(sum(Λr))],
        )
        _pretty_table(io, fdata;
            title="Factor Income Shares",
            column_labels=["Factor", "Λ̃ (cost)", "Λ (rev)"],
            alignment=[:l, :r, :r])
    else
        fdata = vcat(
            hcat(fnames, _fmt.(Λ)),
            Any["Sum" _fmt(sum(Λ))],
        )
        _pretty_table(io, fdata;
            title="Factor Income Shares",
            column_labels=["Factor", "Λ̃"],
            alignment=[:l, :r])
    end
end

function Base.show(io::IO, eq::BFEquilibrium)
    if get(io, :compact, false)
        status = eq.converged ? "converged" : "NOT CONVERGED"
        print(io, "BFEquilibrium($status, dlogY=$(_fmt(eq.dlogY)))")
        return
    end
    left = Pair[
        "dlog Y"       => _fmt(eq.dlogY),
        "Hulten"       => _fmt(eq.hulten),
        "Technology"   => _fmt(eq.technology),
        "Allocative"   => _fmt(eq.allocative),
    ]
    right = Pair[
        "Profit share" => _fmt(eq.profit_share),
        "Converged"    => _yesno(eq.converged),
        "Iterations"   => eq.iterations,
        "Residual"     => _fmt_diag(eq.residual),
    ]
    warn = eq.converged ? nothing :
        "WARNING: Equilibrium solver did not converge (residual = $(_fmt_diag(eq.residual)))."
    _estimation_header(io, "BFEquilibrium — Baqaee–Farhi Equilibrium (technology & allocative)", left, right;
        banner_warning=warn)

    nshow = min(6, length(eq.sectors))
    data = hcat(eq.sectors[1:nshow], _fmt.(eq.dlog_p[1:nshow]),
                _fmt.(eq.dlog_x[1:nshow]))
    _pretty_table(io, data;
        title="Real-Sector Price & Output Changes",
        column_labels=["Sector", "dlog p", "dlog x"],
        alignment=[:l, :r, :r])
    nshow < length(eq.sectors) && _show_note(io, "Showing first $nshow of $(length(eq.sectors)) sectors.")

    nf = length(eq.w)
    if nf > 0
        fdata = hcat(["factor$f" for f in 1:nf], _fmt.(eq.w), _fmt.(eq.Lambda))
        _pretty_table(io, fdata;
            title="Factor Wages & Revenue Shares",
            column_labels=["Factor", "Wage w", "Share Λ (rev)"],
            alignment=[:l, :r, :r])
    end
end

function Base.show(io::IO, w::BFWedgeDecomp)
    if get(io, :compact, false)
        print(io, "BFWedgeDecomp(dlogY=$(_fmt(w.dlogY)), tech=$(_fmt(w.technology)), alloc=$(_fmt(w.allocative)))")
        return
    end
    spec = Any[
        "dlog Y"             _fmt(w.dlogY);
        "Technology"         _fmt(w.technology);
        "Allocative (total)" _fmt(w.allocative);
        "  Markups (μ)"      _fmt(w.allocative_mu);
        "  Factors (Λ)"      _fmt(w.allocative_factor);
    ]
    if abs(w.factor_supply) > 1e-14
        spec = vcat(spec, Any["Factor supply (Λ̃'dlogL)" _fmt(w.factor_supply)])
    end
    _pretty_table(io, spec;
        title="Baqaee–Farhi (2020) Theorem 1 — Wedge Decomposition",
        column_labels=["", ""],
        alignment=[:l, :r])
    nshow = min(6, length(w.sectors))
    data = hcat(w.sectors[1:nshow], _fmt.(w.lambda_cost[1:nshow]),
                _fmt.(w.lambda_rev[1:nshow]), _fmt.(w.mu[1:nshow]))
    _pretty_table(io, data;
        title="Cost vs Revenue Domar Weights & Markups",
        column_labels=["Sector", "λ̃ (cost)", "λ (rev)", "μ"],
        alignment=[:l, :r, :r, :r])
    nshow < length(w.sectors) && _show_note(io, "Showing first $nshow of $(length(w.sectors)) sectors.")
end

function Base.show(io::IO, m::BFMisallocation)
    if get(io, :compact, false)
        print(io, "BFMisallocation(:$(m.point), distance=$(_fmt(m.distance)))")
        return
    end
    has_H = !isempty(m.H_mu)
    spec = Any[
        "Evaluation point"   string(m.point);
        "Distance log(Y*/Y)" _fmt(m.distance);
        "Second-order term"  _fmt(m.second_order);
        "First-order term"   _fmt(m.first_order);
        "Hessian H_μ"        (has_H ? "$(size(m.H_mu, 1)) × $(size(m.H_mu, 2))" : "Omitted");
    ]
    _pretty_table(io, spec;
        title="Baqaee–Farhi (2020) Proposition 5 — Misallocation",
        column_labels=["", ""],
        alignment=[:l, :r])
    nshow = min(6, length(m.sectors))
    data = hcat(m.sectors[1:nshow], _fmt.(m.delta_logmu[1:nshow]),
                _fmt.(m.mu[1:nshow]))
    _pretty_table(io, data;
        title="Sectoral Markups & Δlogμ",
        column_labels=["Sector", "Δlogμ", "μ"],
        alignment=[:l, :r, :r])
    note = m.point === :efficient ?
        "Distance exact to efficient frontier; second-order term is Harberger −½ v′H_μ v." :
        "Local curvature evaluated at observed markups μ (includes eq. 14 first-order term)."
    _show_note(io, note)
end

function Base.show(io::IO, bf::BFLocal)
    n = length(bf.first_order)
    if get(io, :compact, false)
        print(io, "BFLocal(:$(bf.nests), n=$n)")
        return
    end
    has_H = !isempty(bf.second_order)
    spec = Any[
        "Nesting" string(bf.nests);
        "Sectors" n;
        "Hessian" (has_H ? "$(size(bf.second_order, 1)) × $(size(bf.second_order, 2))" : "Omitted");
    ]
    if has_H
        spec = vcat(spec, Any[
            "tr(H)" _fmt(tr(bf.second_order));
            "‖H‖_F" _fmt(norm(bf.second_order));
        ])
    end
    if bf.elasticities !== nothing
        spec = vcat(spec, Any[
            "Elasticities" "$(size(bf.elasticities.dlogw_dlogA, 1)) × $(size(bf.elasticities.dlogw_dlogA, 2))";
        ])
    end
    _pretty_table(io, spec;
        title="Baqaee–Farhi Local Approximation",
        column_labels=["", ""],
        alignment=[:l, :r])

    nshow = min(6, n)
    data = hcat(bf.sectors[1:nshow], _fmt.(bf.first_order[1:nshow]))
    _pretty_table(io, data;
        title="Hulten First-Order (Domar λ̃)",
        column_labels=["Sector", "λ̃"], alignment=[:l, :r])
    nshow < n && _show_note(io, "Showing first $nshow of $n sectors.")

    nf = length(bf.Lambda)
    if nf > 0
        fnames = bf.elasticities !== nothing && length(bf.elasticities.factor_names) == nf ?
            bf.elasticities.factor_names : ["factor$f" for f in 1:nf]
        fdata = vcat(hcat(fnames, _fmt.(bf.Lambda)), Any["Sum" _fmt(sum(bf.Lambda))])
        _pretty_table(io, fdata;
            title="Factor Cost Shares (Λ̃)",
            column_labels=["Factor", "Λ̃"],
            alignment=[:l, :r])
    end
end

function Base.show(io::IO, e::BFElasticities)
    nf, ns = size(e.dlogw_dlogA)
    if get(io, :compact, false)
        print(io, "BFElasticities($nf factors × $ns sectors)")
        return
    end
    spec = Any[
        "Factors" nf;
        "Sectors" ns;
    ]
    _pretty_table(io, spec;
        title="Baqaee–Farhi Distributional Elasticities",
        column_labels=["", ""],
        alignment=[:l, :r])
    nshow = min(6, length(e.sectors))
    # Show first factor's wage incidence across sectors
    if nf >= 1 && nshow >= 1
        data = hcat(e.sectors[1:nshow],
                    _fmt.(e.dlogw_dlogA[1, 1:nshow]),
                    _fmt.(e.dlogp_dlogA[1:nshow, 1]))
        fname = isempty(e.factor_names) ? "factor1" : e.factor_names[1]
        _pretty_table(io, data;
            title="Incidence (sample): ∂log $fname / ∂log A_j  &  ∂log p_j / ∂log A_1",
            column_labels=["Sector", "dlogw/dlogA", "dlogp/dlogA₁"],
            alignment=[:l, :r, :r])
    end
end

function Base.show(io::IO, sc::BFShockCurve)
    if get(io, :compact, false)
        print(io, "BFShockCurve($(sc.sector), $(length(sc.shocks)) points)")
        return
    end
    spec = Any[
        "Sector"      "$(sc.sector) (index $(sc.sector_index))";
        "Grid points" length(sc.shocks);
    ]
    _pretty_table(io, spec;
        title="Baqaee–Farhi Shock Sweep",
        column_labels=["", ""],
        alignment=[:l, :r])
    if !isempty(sc.shocks)
        n = length(sc.shocks)
        idxs = n <= 5 ? collect(1:n) : unique([1, cld(n, 2), n])
        data = Matrix{Any}(undef, length(idxs), 4)
        for (ri, idx) in enumerate(idxs)
            data[ri, 1] = _fmt(sc.shocks[idx])
            data[ri, 2] = _fmt(sc.exact[idx])
            data[ri, 3] = _fmt(sc.hulten[idx])
            data[ri, 4] = _fmt(sc.second_order[idx])
        end
        _pretty_table(io, data;
            title="Output Response Comparison",
            column_labels=["Δlog A", "Exact Δlog Y", "Hulten (1st)", "2nd Order"],
            alignment=[:r, :r, :r, :r])
    end
end

function Base.show(io::IO, fp::FootprintResult)
    if get(io, :compact, false)
        print(io, "FootprintResult($(fp.name), $(length(fp.stressors)) stressors)")
        return
    end
    data = hcat(fp.stressors, [_fmt(sum(fp.total[i, :])) for i in 1:length(fp.stressors)])
    _pretty_table(io, data;
        title="Footprint ($(fp.name)) — Consumption-Based Account",
        column_labels=["Stressor", "Total"], alignment=[:l, :r])
end

function Base.show(io::IO, fp::RegionalFootprintResult)
    if get(io, :compact, false)
        print(io, "RegionalFootprintResult($(fp.name), $(length(fp.stressors)) × $(length(fp.regions)))")
        return
    end
    n_s = length(fp.stressors)
    rows = String[]
    prod = String[]
    cons = String[]
    for i in 1:n_s, r in 1:length(fp.regions)
        push!(rows, "$(fp.stressors[i]) / $(fp.regions[r])")
        push!(prod, _fmt(fp.production[i, r]))
        push!(cons, _fmt(fp.consumption[i, r]))
    end
    data = hcat(rows, prod, cons)
    _pretty_table(io, data;
        title="Regional Footprint ($(fp.name)) — Production vs Consumption",
        column_labels=["Stressor / Region", "Production", "Consumption"],
        alignment=[:l, :r, :r])
end

function Base.show(io::IO, vs::VerticalSpecialization)
    if get(io, :compact, false)
        print(io, "VerticalSpecialization($(vs.region), VS=$(_fmt(vs.vs)))")
        return
    end
    spec = Any[
        "Region"                 vs.region;
        "Gross exports"          _fmt(vs.gross_exports);
        "VS (foreign content)"   _fmt(vs.vs);
        "VS share"               _fmt_pct(vs.vs_share);
        "Domestic content"       _fmt(vs.domestic_content);
        "Domestic content share" _fmt_pct(vs.dc_share);
        "VS1 (indirect exports)" _fmt(vs.vs1);
    ]
    _pretty_table(io, spec;
        title="Vertical Specialization ($(vs.region))",
        column_labels=["", ""],
        alignment=[:l, :r])
end

function Base.show(io::IO, ed::ExportDecomposition)
    if get(io, :compact, false)
        print(io, "ExportDecomposition($(ed.region), gross=$(_fmt(ed.gross_exports)))")
        return
    end
    spec = Any[
        "Region"        ed.region;
        "Gross exports" _fmt(ed.gross_exports);
        "VAX ratio"     _fmt(ed.vax_ratio);
    ]
    _pretty_table(io, spec;
        title="Export Decomposition KWW (2014) — $(ed.region)",
        column_labels=["", ""],
        alignment=[:l, :r])
    s = ed.dva + ed.rdv + ed.fva + ed.pdc
    data = vcat(
        hcat(["DVA", "RDV", "FVA", "PDC"], _fmt.([ed.dva, ed.rdv, ed.fva, ed.pdc])),
        Any["Total (DVA+RDV+FVA+PDC)" _fmt(s)],
    )
    _pretty_table(io, data;
        title="Value-Added Components",
        column_labels=["Component", "Value"], alignment=[:l, :r])
end
