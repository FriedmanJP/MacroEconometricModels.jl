# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Typed Scene Intermediate Representation (IR) for MacroEconometricModels plots.
Every chart renderer emits both D3/HTML JavaScript and an immutable concrete
`<: _AbstractPanelSpec` value consumed by pure-Julia static SVG/PNG/PDF export.
"""

# =============================================================================
# Primitive Spec Sub-Components
# =============================================================================

struct _SeriesSpec
    name::String
    key::String
    color::String
    dash::String
end

struct _BandSpec
    lo_key::String
    hi_key::String
    color::String
    alpha::Float64
    name::String
end

struct _RefLineSpec
    value::Float64
    axis::Symbol
    color::String
    dash::String
end

struct _RegionSpec
    x0::Float64
    x1::Float64
    color::String
    alpha::Float64
end

struct _TickSpec
    v::Float64
    label::String
end

struct _LineOverlaySpec
    x1::Float64
    y1::Float64
    x2::Float64
    y2::Float64
    color::String
    dash::String
end

struct _CurveOverlaySpec
    xs::Vector{Float64}
    ys::Vector{Float64}
    los::Vector{Float64}
    his::Vector{Float64}
    color::String
    dash::String
    band::Bool
    alpha::Float64
end

struct _RefShapeSpec
    shape::Symbol
    cx::Float64
    cy::Float64
    r::Float64
    color::String
    dash::String
end

struct _BoxSpec
    group::String
    whislo::Float64
    q1::Float64
    med::Float64
    q3::Float64
    whishi::Float64
    mean_val::Float64
    outliers::Vector{Float64}
end

struct _WhiskerPoint
    x::Float64
    y::Float64
    lo::Float64
    hi::Float64
    is_ref::Bool
end

struct _CoefItem
    name::String
    effect::Float64
    ci_lo::Float64
    ci_hi::Float64
    color::String
end
_CoefItem(name::String, effect::Float64, ci_lo::Float64, ci_hi::Float64) =
    _CoefItem(name, effect, ci_lo, ci_hi, "")

struct _FanBandSpec
    lo_key::String
    hi_key::String
    label::String
    alpha::Float64
    color::String
end

# =============================================================================
# 12 Concrete Panel Specs + Figure Spec
# =============================================================================

struct _LinePanelSpec <: _AbstractPanelSpec
    id::String
    xs::Vector{Float64}
    series::Vector{_SeriesSpec}
    yvals::Dict{String,Vector{Float64}}
    bands::Vector{_BandSpec}
    band_vals::Vector{Tuple{Vector{Float64},Vector{Float64}}}
    ref_lines::Vector{_RefLineSpec}
    regions::Vector{_RegionSpec}
    x_ticks::Vector{_TickSpec}
    integer_x::Bool
    xlabel::String
    ylabel::String
    y_domain::Union{Nothing,Tuple{Float64,Float64}}
    frame::Symbol
    ci_style::Symbol
end

struct _AreaPanelSpec <: _AbstractPanelSpec
    id::String
    xs::Vector{Float64}
    series::Vector{_SeriesSpec}
    yvals::Vector{Vector{Float64}}
    x_ticks::Vector{_TickSpec}
    integer_x::Bool
    xlabel::String
    ylabel::String
    frame::Symbol
end

struct _BarPanelSpec <: _AbstractPanelSpec
    id::String
    categories::Vector{String}
    series::Vector{_SeriesSpec}
    values::Matrix{Float64}
    mode::Symbol
    orientation::Symbol
    logscale::Bool
    xlabel::String
    ylabel::String
    frame::Symbol
    regions::Vector{_RegionSpec}
end
_BarPanelSpec(id::String, categories::Vector{String}, series::Vector{_SeriesSpec},
              values::Matrix{Float64}, mode::Symbol, orientation::Symbol,
              logscale::Bool, xlabel::String, ylabel::String, frame::Symbol) =
    _BarPanelSpec(id, categories, series, values, mode, orientation,
                  logscale, xlabel, ylabel, frame, _RegionSpec[])

struct _HeatmapPanelSpec <: _AbstractPanelSpec
    id::String
    row_labels::Vector{String}
    col_labels::Vector{String}
    values::Matrix{Float64}
    scale::Symbol
    midpoint::Float64
    color_domain::Union{Nothing,Tuple{Float64,Float64}}
    best_cell::Union{Nothing,Tuple{String,String}}
    xlabel::String
    ylabel::String
    discrete::Vector{Tuple{Float64,String,String}}
end
_HeatmapPanelSpec(id::String, row_labels::Vector{String}, col_labels::Vector{String},
                  values::Matrix{Float64}, scale::Symbol, midpoint::Float64,
                  color_domain::Union{Nothing,Tuple{Float64,Float64}},
                  best_cell::Union{Nothing,Tuple{String,String}},
                  xlabel::String, ylabel::String) =
    _HeatmapPanelSpec(id, row_labels, col_labels, values, scale, midpoint,
                      color_domain, best_cell, xlabel, ylabel,
                      Tuple{Float64,String,String}[])

struct _ScatterPanelSpec <: _AbstractPanelSpec
    id::String
    xs::Vector{Float64}
    ys::Vector{Float64}
    groups::Vector{String}
    group_specs::Vector{_SeriesSpec}
    ref_lines::Vector{_RefLineSpec}
    line_overlays::Vector{_LineOverlaySpec}
    curve_overlays::Vector{_CurveOverlaySpec}
    ref_shapes::Vector{_RefShapeSpec}
    integer_x::Bool
    aspect::Symbol
    xlabel::String
    ylabel::String
    frame::Symbol
end

struct _VBarPanelSpec <: _AbstractPanelSpec
    id::String
    xs::Vector{Float64}
    ys::Vector{Float64}
    bar_color::String
    ref_lines::Vector{_RefLineSpec}
    integer_x::Bool
    xlabel::String
    ylabel::String
    frame::Symbol
end

struct _HistogramPanelSpec <: _AbstractPanelSpec
    id::String
    x0s::Vector{Float64}
    x1s::Vector{Float64}
    ys::Vector{Float64}
    bar_name::String
    bar_color::String
    density_xs::Vector{Float64}
    density_ys::Vector{Float64}
    density_name::String
    density_color::String
    ref_lines::Vector{_RefLineSpec}
    xlabel::String
    ylabel::String
    frame::Symbol
end

struct _BoxPanelSpec <: _AbstractPanelSpec
    id::String
    boxes::Vector{_BoxSpec}
    orientation::Symbol
    xlabel::String
    ylabel::String
    frame::Symbol
end

struct _FanPanelSpec <: _AbstractPanelSpec
    id::String
    xs::Vector{Float64}
    central::Vector{Float64}
    fan_bands::Vector{_FanBandSpec}
    band_vals::Vector{Tuple{Vector{Float64},Vector{Float64}}}
    central_label::String
    ref_lines::Vector{_RefLineSpec}
    regions::Vector{_RegionSpec}
    x_ticks::Vector{_TickSpec}
    integer_x::Bool
    xlabel::String
    ylabel::String
    y_domain::Union{Nothing,Tuple{Float64,Float64}}
    frame::Symbol
    ci_style::Symbol
end

struct _WhiskerPanelSpec <: _AbstractPanelSpec
    id::String
    points::Vector{_WhiskerPoint}
    color::String
    point_label::String
    ref_lines::Vector{_RefLineSpec}
    integer_x::Bool
    xlabel::String
    ylabel::String
    frame::Symbol
end

struct _CoefPanelSpec <: _AbstractPanelSpec
    id::String
    items::Vector{_CoefItem}
    color::String
    logx::Bool
    ref_value::Float64
    xlabel::String
    ylabel::String
    frame::Symbol
end

struct _OccBinPanelSpec <: _AbstractPanelSpec
    id::String
    hs::Vector{Float64}
    lin::Vector{Float64}
    pw::Vector{Float64}
    bind::Vector{Bool}
    lin_label::String
    pw_label::String
    bind_label::String
    lin_color::String
    pw_color::String
    bind_color::String
    integer_x::Bool
    xlabel::String
    ylabel::String
    frame::Symbol
end

struct _FigureSpec <: _AbstractFigureSpec
    panels::Vector{_PanelSpec}
    title::String
    subtitle::String
    ncols::Int
    source::String
    note::String
    profile::Symbol
    share_y::Symbol
end
