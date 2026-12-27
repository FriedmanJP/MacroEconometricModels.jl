# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

# X-13ARIMA-SEATS main API (internal)

function _x13_regressor_names(spec::_X13RegressionSpec)
    names = String[]
    if spec.trading_day
        for i in 1:6; push!(names, "TD$i"); end
    end
    spec.easter && push!(names, "Easter")
    if length(spec.user) > 0
        for j in 1:size(spec.user, 2); push!(names, "User$j"); end
    end
    return names
end

function _x13_outlier_name(o::_X13Outlier)
    prefix = o.type == _X13_AO ? "AO" : (o.type == _X13_LS ? "LS" : "TC")
    return "$(prefix)_$(o.position)"
end

function _x13_run(y::Vector{Float64};
                  frequency::Int=12, start::Tuple{Int,Int}=(1,1),
                  transform::Symbol=:auto,
                  model::Union{_X13ARIMASpec,Symbol}=:auto,
                  trading_day::Bool=false, easter::Bool=false, easter_window::Int=8,
                  user_regressors::Matrix{Float64}=Matrix{Float64}(undef, 0, 0),
                  outliers::Bool=true,
                  outlier_types::Vector{_X13OutlierType}=_X13OutlierType[_X13_AO, _X13_LS, _X13_TC],
                  critical_value::Float64=0.0,
                  x11::Bool=true, x11_mode::Symbol=:auto,
                  x11_seasonal_filter::Symbol=:auto, x11_henderson::Int=0,
                  seats::Bool=true, forecast_horizon::Int=0)
    ts = _X13TimeSeries(copy(y), start, frequency)
    n = length(y)
    working_y = copy(y); selected_transform = _X13_NONE
    if transform == :auto
        all(y .> 0) && (selected_transform, _ = _x13_auto_transform(y, frequency))
    elseif transform == :log
        any(v -> v <= 0.0, y) && throw(ArgumentError("transform=:log requires strictly positive data"))
        selected_transform = _X13_LOG
    end
    selected_transform == _X13_LOG && (working_y = log.(y))
    reg_spec = _X13RegressionSpec(trading_day=trading_day, easter=easter,
                                  easter_window=easter_window, user=user_regressors)
    X = _x13_build_regressors(ts, reg_spec)
    cal_names = _x13_regressor_names(reg_spec)
    n_cal = size(X, 2)

    detected_outliers = _X13Outlier[]
    local est_model::_X13ARIMAModel
    if model === :auto
        est_model, detected_outliers = _x13_auto_model(working_y, frequency;
            X=X, outliers=outliers, outlier_types=outlier_types, critical_value=critical_value)
    else
        est_model = _X13ARIMAModel(model)
        # Include an intercept column for stationary (d == 0, D == 0) models so the
        # series mean is not mistaken for a level shift outlier at t = 1 (EMP-022).
        X_est = (model.d == 0 && model.D == 0) ? hcat(X, ones(Float64, n, 1)) : X
        _x13_estimate!(est_model, working_y, X_est)
        if outliers
            detected_outliers = _x13_detect_outliers!(est_model, working_y, X_est;
                types=outlier_types, critical_value=critical_value)
        end
    end

    # Joint regARIMA GLS estimation & linearization (calendar + outlier pre-adjustment).
    # Retain an intercept column whenever d == 0 && D == 0 so GLS separates the series
    # mean from calendar and outlier coefficients (never absorbed into LS_1, EMP-022).
    needs_intercept = (est_model.spec.d == 0 && est_model.spec.D == 0)
    n_int = needs_intercept ? 1 : 0
    n_otl = length(detected_outliers)
    X_otl = n_otl > 0 ? hcat([_x13_make_outlier_regressor(o.type, o.position, n) for o in detected_outliers]...) :
                        Matrix{Float64}(undef, n, 0)
    X_parts = Matrix{Float64}[]
    n_cal > 0 && push!(X_parts, X)
    needs_intercept && push!(X_parts, ones(Float64, n, 1))
    n_otl > 0 && push!(X_parts, X_otl)
    X_all = isempty(X_parts) ? Matrix{Float64}(undef, n, 0) : hcat(X_parts...)

    reg_coefs = Dict{String,Float64}()
    cal_effect = zeros(n)
    ls_effect = zeros(n)
    ao_effect = zeros(n)
    if size(X_all, 2) > 0
        _, beta_all, _ = _x13_filtered_gls(est_model, working_y, X_all; drop_ma=false)
        if length(beta_all) == size(X_all, 2)
            for j in 1:n_cal
                reg_coefs[cal_names[j]] = beta_all[j]
                cal_effect .+= beta_all[j] .* @view(X[:, j])
            end
            if needs_intercept
                reg_coefs["Constant"] = beta_all[n_cal + 1]
            end
            for j in 1:n_otl
                o = detected_outliers[j]
                b_o = beta_all[n_cal + n_int + j]
                detected_outliers[j] = _X13Outlier(o.type, o.position, o.tstat, b_o)
                reg_coefs[_x13_outlier_name(o)] = b_o
                eff_j = b_o .* @view(X_otl[:, j])
                if o.type == _X13_LS
                    ls_effect .+= eff_j
                else
                    ao_effect .+= eff_j
                end
            end
        end
    end

    # Linearized series (clean of calendar & outlier shocks) for forecasting & decomposition
    y_lin = working_y .- cal_effect .- ls_effect .- ao_effect
    residuals_vec = _x13_compute_final_residuals(est_model, working_y, X_all)

    h = forecast_horizon > 0 ? forecast_horizon : frequency
    fc = try _x13_forecast(est_model, y_lin, h) catch _err; (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err); fill(y_lin[end], h) end
    bc = try _x13_backcast(est_model, y_lin, h) catch _err; (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err); fill(y_lin[1], h) end

    # Resolve X-11 mode consistently with selected_transform (:none => :additive, :log => :multiplicative)
    resolved_x11_mode = x11_mode == :auto ?
        (selected_transform == _X13_LOG ? :multiplicative : :additive) : x11_mode

    x11_result = nothing
    if x11
        x11_spec = _X13X11Spec(mode=resolved_x11_mode, seasonal_filter=x11_seasonal_filter,
                                henderson_length=x11_henderson)
        x11_y = selected_transform == _X13_LOG ? exp.(y_lin) : y_lin
        x11_fc = selected_transform == _X13_LOG ? exp.(fc) : fc
        x11_bc = selected_transform == _X13_LOG ? exp.(bc) : bc
        try
            raw_x11 = _x13_x11(x11_y, frequency, x11_spec; forecasts=x11_fc, backcasts=x11_bc)
            # Re-integrate pre-adjustment effects per Census X-13 convention:
            # LS -> trend, calendar -> seasonal, AO/TC -> irregular (so SA = T + I or T * I, T+S+I = y)
            if selected_transform == _X13_LOG && resolved_x11_mode == :multiplicative
                tr_out = raw_x11.trend .* exp.(ls_effect)
                se_out = raw_x11.seasonal .* exp.(cal_effect)
                ir_out = raw_x11.irregular .* exp.(ao_effect)
                sa_out = tr_out .* ir_out
                x11_result = _X13X11Result(se_out, sa_out, tr_out, ir_out)
            elseif selected_transform == _X13_NONE && resolved_x11_mode == :additive
                tr_out = raw_x11.trend .+ ls_effect
                se_out = raw_x11.seasonal .+ cal_effect
                ir_out = raw_x11.irregular .+ ao_effect
                sa_out = tr_out .+ ir_out
                x11_result = _X13X11Result(se_out, sa_out, tr_out, ir_out)
            else
                x11_result = raw_x11
            end
        catch _err; (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err); end
    end
    seats_result = nothing
    if seats
        seats_spec = _X13SEATSSpec()
        try
            raw_seats = _x13_seats(est_model, y_lin, frequency, seats_spec; strict_admissible=true)
            # Re-integrate on working_y (additive / log) scale: LS -> trend, cal -> seasonal, AO/TC -> irregular
            tr_out = raw_seats.trend .+ ls_effect
            se_out = raw_seats.seasonal .+ cal_effect
            ir_out = raw_seats.irregular .+ ao_effect
            seats_result = _X13SEATSResult(tr_out, se_out, ir_out,
                                           raw_seats.trend_filter, raw_seats.seasonal_filter)
        catch _err
            if _err isa SpecificationError
                @warn "SEATS decomposition unavailable; falling back to X-11: $(_err.msg)"
            elseif !(_is_optimizer_fallback_error(_err) || _err isa DataValidationError)
                rethrow(_err)
            end
        end
    end
    return _X13InternalResult(ts, selected_transform, est_model, residuals_vec,
                              detected_outliers, reg_coefs, x11_result, seats_result)
end

function _x13_compute_final_residuals(model, y, X)
    n = length(y)
    try
        filtered_y, filtered_X, na, _, info = _x13_armafl!(copy(y), model, copy(X))
        (info != 0 || na == 0) && return zeros(n)
        if size(filtered_X, 2) > 0
            ncxy = size(filtered_X, 2) + 1
            Xy = hcat(filtered_X, filtered_y)
            b = zeros(size(filtered_X, 2))
            pxpx = ncxy * (ncxy + 1) ÷ 2; chlxpx = zeros(pxpx)
            _x13_olsreg!(Xy, na, ncxy, ncxy, b, chlxpx, pxpx)
            r = zeros(na)
            _x13_compute_residuals!(Xy, na, ncxy, ncxy, 1, ncxy-1, -1.0, b, r)
            return vcat(zeros(n - na), r)
        else
            return vcat(zeros(n - length(filtered_y)), filtered_y)
        end
    catch _err; (_is_optimizer_fallback_error(_err) || _err isa DataValidationError || _err isa SpecificationError) || rethrow(_err); return zeros(n); end
end
