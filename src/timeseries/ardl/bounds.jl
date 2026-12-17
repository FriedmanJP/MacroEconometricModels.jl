# MacroEconometricModels.jl
# Copyright (C) 2025-2026 Wookyung Chung <chung@friedman.jp>
#
# This file is part of MacroEconometricModels.jl.
# Licensed under GPL-3.0-only. See LICENSE for details.

"""
Pesaran–Shin–Smith (2001) bounds test for the existence of a level (long-run)
relationship. The `F`-statistic is a joint Wald/F test that all error-correction
level terms are zero; the `t`-statistic is the Dickey–Fuller-type `t`-ratio on
the lagged level of the dependent variable. Both are compared **only** to the
asymptotic I(0)/I(1) critical-value bounds — the null distributions are
non-standard, so no p-value is defined or reported.

The critical-value tables are transcribed from Pesaran, Shin & Smith (2001),
*Journal of Applied Econometrics* 16, 289–326, Tables CI(i)–CI(v) (`F`) and
CII(i)/CII(iii)/CII(v) (`t`). Row `k` is the number of distributed-lag
regressors; columns are the four significance levels 10 / 5 / 2.5 / 1 %.
Case III (unrestricted intercept, no trend) is the default; its k=1 5% `F`-bounds
(4.94, 5.73) and `t`-bounds (−2.86, −3.22) are the canonical, widely-reproduced
reference values asserted in the test suite.
"""


# Significance levels the tables are indexed by (descending significance risk).
const _PSS_LEVELS = [0.10, 0.05, 0.025, 0.01]
const _NARAYAN_LEVELS = [0.10, 0.05, 0.01]
const _NARAYAN_NS = [30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]

# -----------------------------------------------------------------------------
# F-statistic bounds — PSS (2001) Tables CI(i)–CI(v).
# Each matrix row is one k (1..10); the 8 columns are
#   [I0_10, I1_10, I0_5, I1_5, I0_2.5, I1_2.5, I0_1, I1_1].
# -----------------------------------------------------------------------------

# Case I — no intercept, no trend  (CI(i))
const _PSS_F1 = [
    2.44 3.28  3.15 4.11  3.88 4.92  4.81 6.02
    2.17 3.19  2.72 3.83  3.22 4.50  3.88 5.30
    2.01 3.10  2.45 3.63  2.87 4.16  3.42 4.84
    1.90 3.01  2.26 3.48  2.62 3.90  3.07 4.44
    1.81 2.93  2.14 3.34  2.44 3.71  2.82 4.21
    1.75 2.87  2.04 3.24  2.32 3.59  2.66 4.05
    1.70 2.83  1.97 3.18  2.22 3.49  2.54 3.91
    1.66 2.79  1.91 3.11  2.15 3.40  2.45 3.79
    1.63 2.75  1.86 3.05  2.08 3.33  2.34 3.68
    1.60 2.72  1.82 2.99  2.02 3.27  2.26 3.60
]

# Case II — restricted intercept, no trend  (CI(ii))
const _PSS_F2 = [
    3.02 3.51  3.62 4.16  4.18 4.79  4.94 5.58
    2.63 3.35  3.10 3.87  3.55 4.38  4.13 5.00
    2.37 3.20  2.79 3.67  3.15 4.08  3.65 4.66
    2.20 3.09  2.56 3.49  2.88 3.87  3.29 4.37
    2.08 3.00  2.39 3.38  2.70 3.73  3.06 4.15
    1.99 2.94  2.27 3.28  2.55 3.61  2.88 3.99
    1.92 2.89  2.17 3.21  2.43 3.51  2.73 3.90
    1.85 2.85  2.11 3.15  2.33 3.42  2.62 3.77
    1.80 2.80  2.04 3.08  2.24 3.35  2.50 3.68
    1.76 2.77  1.98 3.04  2.18 3.28  2.41 3.61
]

# Case III — unrestricted intercept, no trend  (CI(iii)) — DEFAULT
const _PSS_F3 = [
    4.04 4.78  4.94 5.73  5.77 6.68  6.84 7.84
    3.17 4.14  3.79 4.85  4.41 5.52  5.15 6.36
    2.72 3.77  3.23 4.35  3.69 4.89  4.29 5.61
    2.45 3.52  2.86 4.01  3.25 4.49  3.74 5.06
    2.26 3.35  2.62 3.79  2.96 4.18  3.41 4.68
    2.12 3.23  2.45 3.61  2.75 3.99  3.15 4.43
    2.03 3.13  2.32 3.50  2.60 3.84  2.96 4.26
    1.95 3.06  2.22 3.39  2.48 3.70  2.79 4.10
    1.88 2.99  2.14 3.30  2.37 3.60  2.65 3.97
    1.83 2.94  2.06 3.24  2.27 3.50  2.54 3.86
]

# Case IV — unrestricted intercept, restricted trend  (CI(iv))
const _PSS_F4 = [
    4.05 4.49  4.68 5.15  5.30 5.83  6.10 6.73
    3.38 4.02  3.88 4.61  4.37 5.16  5.00 5.90
    2.97 3.74  3.38 4.23  3.80 4.68  4.30 5.23
    2.68 3.53  3.05 3.97  3.40 4.36  3.81 4.92
    2.49 3.38  2.81 3.76  3.11 4.13  3.50 4.63
    2.33 3.25  2.63 3.62  2.90 3.94  3.27 4.39
    2.22 3.17  2.50 3.50  2.76 3.81  3.07 4.23
    2.13 3.09  2.38 3.41  2.62 3.70  2.93 4.06
    2.05 3.02  2.30 3.33  2.52 3.60  2.79 3.93
    1.98 2.97  2.22 3.26  2.42 3.52  2.68 3.84
]

# Case V — unrestricted intercept + trend  (CI(v))
const _PSS_F5 = [
    5.59 6.26  6.56 7.30  7.46 8.27  8.74 9.63
    4.19 5.06  4.87 5.85  5.49 6.59  6.34 7.52
    3.47 4.45  4.01 4.98  4.52 5.46  5.17 6.36
    3.03 4.06  3.47 4.57  3.89 5.07  4.40 5.72
    2.75 3.79  3.12 4.25  3.47 4.67  3.93 5.23
    2.53 3.59  2.87 4.00  3.19 4.38  3.60 4.90
    2.38 3.45  2.69 3.83  2.98 4.16  3.34 4.63
    2.26 3.34  2.55 3.68  2.82 3.99  3.15 4.43
    2.16 3.24  2.43 3.56  2.67 3.87  2.97 4.24
    2.07 3.16  2.33 3.46  2.56 3.76  2.84 4.15
]

const _PSS_F = Dict(1 => _PSS_F1, 2 => _PSS_F2, 3 => _PSS_F3, 4 => _PSS_F4, 5 => _PSS_F5)

# -----------------------------------------------------------------------------
# t-statistic bounds — PSS (2001) Tables CII(i)/CII(iii)/CII(v).
# The bounds test t-ratio is only tabulated for the three cases without a
# restricted deterministic (I, III, V); cases II and IV have no standard t-bounds.
# Columns: [I0_10, I1_10, I0_5, I1_5, I0_2.5, I1_2.5, I0_1, I1_1].
# The I(0) (lower) bound depends only on the case, not on k.
# -----------------------------------------------------------------------------

# Case I — no intercept, no trend  (CII(i))
const _PSS_T1 = [
    -1.62 -2.28  -1.95 -2.60  -2.25 -2.90  -2.58 -3.22
    -1.62 -2.68  -1.95 -3.02  -2.25 -3.31  -2.58 -3.66
    -1.62 -3.00  -1.95 -3.33  -2.25 -3.64  -2.58 -3.97
    -1.62 -3.26  -1.95 -3.60  -2.25 -3.89  -2.58 -4.23
    -1.62 -3.49  -1.95 -3.83  -2.25 -4.12  -2.58 -4.44
    -1.62 -3.70  -1.95 -4.04  -2.25 -4.34  -2.58 -4.67
    -1.62 -3.90  -1.95 -4.23  -2.25 -4.54  -2.58 -4.88
    -1.62 -4.09  -1.95 -4.43  -2.25 -4.72  -2.58 -5.07
    -1.62 -4.26  -1.95 -4.61  -2.25 -4.89  -2.58 -5.25
    -1.62 -4.42  -1.95 -4.76  -2.25 -5.06  -2.58 -5.44
]

# Case III — unrestricted intercept, no trend  (CII(iii)) — DEFAULT
const _PSS_T3 = [
    -2.57 -2.91  -2.86 -3.22  -3.13 -3.50  -3.43 -3.82
    -2.57 -3.21  -2.86 -3.53  -3.13 -3.80  -3.43 -4.10
    -2.57 -3.46  -2.86 -3.78  -3.13 -4.05  -3.43 -4.37
    -2.57 -3.66  -2.86 -3.99  -3.13 -4.26  -3.43 -4.60
    -2.57 -3.86  -2.86 -4.19  -3.13 -4.46  -3.43 -4.79
    -2.57 -4.04  -2.86 -4.38  -3.13 -4.66  -3.43 -4.99
    -2.57 -4.23  -2.86 -4.57  -3.13 -4.85  -3.43 -5.19
    -2.57 -4.40  -2.86 -4.72  -3.13 -5.02  -3.43 -5.37
    -2.57 -4.56  -2.86 -4.88  -3.13 -5.18  -3.43 -5.54
    -2.57 -4.69  -2.86 -5.03  -3.13 -5.34  -3.43 -5.68
]

# Case V — unrestricted intercept + trend  (CII(v))
const _PSS_T5 = [
    -3.13 -3.40  -3.41 -3.69  -3.65 -3.96  -3.96 -4.26
    -3.13 -3.63  -3.41 -3.95  -3.65 -4.20  -3.96 -4.53
    -3.13 -3.84  -3.41 -4.16  -3.65 -4.42  -3.96 -4.73
    -3.13 -4.04  -3.41 -4.36  -3.65 -4.62  -3.96 -4.96
    -3.13 -4.21  -3.41 -4.52  -3.65 -4.79  -3.96 -5.13
    -3.13 -4.37  -3.41 -4.69  -3.65 -4.96  -3.96 -5.31
    -3.13 -4.53  -3.41 -4.85  -3.65 -5.12  -3.96 -5.47
    -3.13 -4.68  -3.41 -4.99  -3.65 -5.26  -3.96 -5.61
    -3.13 -4.82  -3.41 -5.13  -3.65 -5.40  -3.96 -5.75
    -3.13 -4.96  -3.41 -5.27  -3.65 -5.54  -3.96 -5.89
]

const _PSS_T = Dict(1 => _PSS_T1, 3 => _PSS_T3, 5 => _PSS_T5)

# -----------------------------------------------------------------------------
# F-statistic finite-sample bounds — Narayan (2005), Applied Economics 37(17),
# 1979–1990, Cases II–V (Case I is not tabulated in Narayan 2005).
# Rows correspond to n = 30, 35, ..., 80 (Case IV: n = 30, 35, ..., 75, because
# the printed Case IV n=80 row in Narayan 2005 erroneously duplicates Case II;
# for n > 75 in Case IV and n > 80 in Cases II/III/V, we smoothly interpolate
# in 1/n toward the exact asymptotic PSS (2001) limit).
# Columns are [I0_k1, I1_k1, ..., I0_k7, I1_k7] for k = 1..7.
# -----------------------------------------------------------------------------

const _NARAYAN_F2_10 = [
     3.303  3.797  2.915  3.695  2.676  3.586  2.525  3.560  2.407  3.517  2.334  3.515  2.277  3.498
     3.223  3.757  2.845  3.623  2.618  3.532  2.460  3.460  2.331  3.417  2.254  3.388  2.196  3.370
     3.210  3.730  2.835  3.585  2.592  3.454  2.427  3.395  2.306  3.353  2.218  3.314  2.152  3.296
     3.190  3.730  2.788  3.540  2.560  3.428  2.402  3.345  2.276  3.297  2.188  3.254  2.131  3.223
     3.177  3.653  2.788  3.513  2.538  3.398  2.372  3.320  2.259  3.264  2.170  3.220  2.099  3.181
     3.143  3.670  2.748  3.495  2.508  3.356  2.345  3.280  2.226  3.241  2.139  3.204  2.069  3.148
     3.127  3.650  2.738  3.465  2.496  3.346  2.323  3.273  2.204  3.210  2.114  3.153  2.044  3.104
     3.143  3.623  2.740  3.455  2.492  3.350  2.335  3.252  2.209  3.201  2.120  3.145  2.043  3.094
     3.120  3.623  2.730  3.445  2.482  3.310  2.320  3.232  2.193  3.161  2.100  3.121  2.024  3.079
     3.133  3.597  2.725  3.455  2.482  3.334  2.313  3.228  2.196  3.166  2.103  3.111  2.023  3.068
     3.113  3.610  2.713  3.453  2.474  3.312  2.303  3.220  2.180  3.154  2.088  3.103  2.017  3.052
]
const _NARAYAN_F2_05 = [
     4.090  4.663  3.538  4.428  3.272  4.306  3.058  4.223  2.910  4.193  2.794  4.148  2.730  4.163
     3.957  4.530  3.478  4.335  3.164  4.194  2.947  4.088  2.804  4.013  2.685  3.960  2.597  3.907
     3.937  4.523  3.435  4.260  3.100  4.088  2.893  4.000  2.734  3.920  2.618  3.863  2.523  3.829
     3.877  4.460  3.368  4.203  3.078  4.022  2.850  3.905  2.694  3.829  2.591  3.766  2.504  3.723
     3.860  4.440  3.368  4.178  3.048  4.002  2.823  3.872  2.670  3.781  2.550  3.708  2.457  3.650
     3.790  4.393  3.303  4.100  2.982  3.942  2.763  3.813  2.617  3.743  2.490  3.658  2.414  3.608
     3.803  4.363  3.288  4.070  2.962  3.910  2.743  3.792  2.589  3.683  2.456  3.598  2.373  3.540
     3.787  4.343  3.285  4.070  2.976  3.896  2.750  3.755  2.596  3.677  2.473  3.583  2.373  3.519
     3.780  4.327  3.243  4.043  2.924  3.860  2.725  3.718  2.564  3.650  2.451  3.559  2.351  3.498
     3.777  4.320  3.253  4.065  2.946  3.862  2.725  3.718  2.574  3.641  2.449  3.550  2.360  3.478
     3.740  4.303  3.235  4.053  2.920  3.838  2.688  3.698  2.550  3.606  2.431  3.518  2.336  3.458
]
const _NARAYAN_F2_01 = [
     6.027  6.760  5.155  6.265  4.614  5.966  4.280  5.840  4.134  5.761  3.976  5.691  3.864  5.694
     5.763  6.480  4.948  6.028  4.428  5.816  4.093  5.532  3.900  5.419  3.713  5.326  3.599  5.230
     5.593  6.333  4.770  5.855  4.310  5.544  3.967  5.455  3.657  5.256  3.505  5.121  3.402  5.031
     5.607  6.193  4.800  5.725  4.270  5.412  3.892  5.173  3.674  5.019  3.540  4.931  3.383  4.832
     5.503  6.240  4.695  5.758  4.188  5.328  3.845  5.150  3.593  4.981  3.424  4.880  3.282  4.730
     5.377  6.047  4.610  5.563  4.118  5.200  3.738  4.947  3.543  4.839  3.330  4.708  3.194  4.562
     5.383  6.033  4.558  5.590  4.068  5.250  3.710  4.965  3.451  4.764  3.293  4.615  3.129  4.507
     5.350  6.017  4.538  5.475  4.056  5.158  3.725  4.940  3.430  4.721  3.225  4.571  3.092  4.478
     5.157  5.957  4.398  5.463  3.916  5.088  3.608  4.860  3.373  4.717  3.180  4.596  3.034  4.426
     5.260  5.957  4.458  5.410  4.048  5.092  3.687  4.842  3.427  4.620  3.219  4.526  3.057  4.413
     5.157  5.917  4.358  5.393  3.908  5.004  3.602  4.787  3.351  4.587  3.173  4.485  3.021  4.350
]

const _NARAYAN_F3_10 = [
     4.290  5.080  3.437  4.470  3.008  4.150  2.752  3.994  2.578  3.858  2.457  3.797  2.384  3.728
     4.225  5.050  3.393  4.410  2.958  4.100  2.696  3.898  2.508  3.763  2.387  3.671  2.300  3.606
     4.235  5.000  3.373  4.377  2.933  4.020  2.660  3.838  2.483  3.708  2.353  3.599  2.260  3.534
     4.225  5.020  3.330  4.347  2.893  3.983  2.638  3.772  2.458  3.647  2.327  3.541  2.238  3.461
     4.190  4.940  3.333  4.313  2.873  3.973  2.614  3.746  2.435  3.600  2.309  3.507  2.205  3.421
     4.155  4.925  3.280  4.273  2.843  3.920  2.578  3.710  2.393  3.583  2.270  3.486  2.181  3.398
     4.145  4.950  3.270  4.260  2.838  3.923  2.568  3.712  2.385  3.565  2.253  3.436  2.155  3.353
     4.175  4.930  3.300  4.250  2.843  3.923  2.574  3.682  2.397  3.543  2.256  3.430  2.156  3.334
     4.125  4.880  3.250  4.237  2.818  3.880  2.552  3.648  2.363  3.510  2.233  3.407  2.138  3.325
     4.150  4.885  3.277  4.243  2.838  3.898  2.558  3.654  2.380  3.515  2.244  3.397  2.134  3.313
     4.135  4.895  3.260  4.247  2.823  3.885  2.548  3.644  2.355  3.500  2.236  3.381  2.129  3.289
]
const _NARAYAN_F3_05 = [
     5.395  6.350  4.267  5.473  3.710  5.018  3.354  4.774  3.125  4.608  2.970  4.499  2.875  4.445
     5.290  6.175  4.183  5.333  3.615  4.913  3.276  4.630  3.037  4.443  2.864  4.324  2.753  4.209
     5.260  6.160  4.133  5.260  3.548  4.803  3.202  4.544  2.962  4.338  2.797  4.211  2.676  4.130
     5.235  6.135  4.083  5.207  3.535  4.733  3.178  4.450  2.922  4.268  2.764  4.123  2.643  4.004
     5.220  6.070  4.070  5.190  3.500  4.700  3.136  4.416  2.900  4.218  2.726  4.057  2.593  3.941
     5.125  6.045  3.987  5.090  3.408  4.623  3.068  4.334  2.848  4.160  2.676  3.999  2.556  3.904
     5.125  6.000  4.000  5.057  3.415  4.615  3.062  4.314  2.817  4.097  2.643  3.939  2.513  3.823
     5.130  5.980  4.010  5.080  3.435  4.583  3.068  4.274  2.835  4.090  2.647  3.921  2.525  3.808
     5.055  5.915  3.947  5.020  3.370  4.545  3.022  4.256  2.788  4.073  2.629  3.906  2.494  3.786
     5.140  5.920  3.983  5.060  3.408  4.550  3.042  4.244  2.802  4.065  2.637  3.900  2.503  3.768
     5.060  5.930  3.940  5.043  3.363  4.515  3.010  4.216  2.787  4.015  2.627  3.864  2.476  3.746
]
const _NARAYAN_F3_01 = [
     8.170  9.285  6.183  7.873  5.333  7.063  4.768  6.670  4.537  6.370  4.270  6.211  4.104  6.151
     7.870  8.960  6.140  7.607  5.198  6.845  4.590  6.368  4.257  6.040  4.016  5.797  3.841  5.686
     7.625  8.825  5.893  7.337  5.018  6.610  4.428  6.250  4.045  5.898  3.800  5.643  3.644  5.464
     7.740  8.650  5.920  7.197  4.983  6.423  4.394  5.914  4.030  5.598  3.790  5.411  3.595  5.225
     7.560  8.685  5.817  7.303  4.865  6.360  4.306  5.874  3.955  5.583  3.656  5.331  3.498  5.149
     7.435  8.460  5.707  6.977  4.828  6.195  4.244  5.726  3.928  5.408  3.636  5.169  3.424  4.989
     7.400  8.510  5.697  6.987  4.748  6.188  4.176  5.676  3.783  5.338  3.531  5.081  3.346  4.895
     7.320  8.435  5.583  6.853  4.690  6.143  4.188  5.694  3.783  5.300  3.501  5.051  3.310  4.871
     7.170  8.405  5.487  6.880  4.635  6.055  4.098  5.570  3.747  5.285  3.436  5.044  3.261  4.821
     7.225  8.300  5.513  6.860  4.725  6.080  4.168  5.548  3.772  5.213  3.496  4.966  3.266  4.801
     7.095  8.260  5.407  6.783  4.568  5.960  4.096  5.512  3.725  5.163  3.457  4.943  3.233  4.760
]

const _NARAYAN_F4_10 = [
     4.427  4.957  3.770  4.535  3.378  4.274  3.097  4.118  2.907  4.010  2.781  3.941  2.681  3.887
     4.380  4.867  3.698  4.420  3.290  4.176  3.035  3.997  2.831  3.879  2.685  3.785  2.578  3.710
     4.343  4.823  3.663  4.378  3.264  4.094  2.985  3.918  2.781  3.813  2.634  3.719  2.517  3.650
     4.300  4.780  3.625  4.330  3.226  4.054  2.950  3.862  2.750  3.739  2.606  3.644  2.484  3.570
     4.230  4.740  3.573  4.288  3.174  4.004  2.905  3.822  2.703  3.697  2.550  3.609  2.440  3.523
     4.230  4.730  3.553  4.238  3.132  3.956  2.868  3.782  2.674  3.659  2.538  3.560  2.420  3.481
     4.203  4.693  3.540  4.235  3.130  3.968  2.852  3.773  2.653  3.637  2.510  3.519  2.392  3.444
     4.187  4.660  3.535  4.208  3.122  3.942  2.848  3.743  2.647  3.603  2.499  3.490  2.379  3.406
     4.173  4.647  3.505  4.198  3.098  3.920  2.832  3.738  2.631  3.589  2.485  3.473  2.363  3.394
     4.193  4.647  3.505  4.213  3.110  3.900  2.832  3.717  2.636  3.579  2.486  3.469  2.372  3.370
]
const _NARAYAN_F4_05 = [
     5.377  5.963  4.535  5.415  4.048  5.090  3.715  4.878  3.504  4.743  3.326  4.653  3.194  4.604
     5.233  5.777  4.433  5.245  3.936  4.918  3.578  4.668  3.353  4.500  3.174  4.383  3.057  4.319
     5.180  5.733  4.360  5.138  3.850  4.782  3.512  4.587  3.257  4.431  3.070  4.309  2.933  4.224
     5.130  5.680  4.335  5.078  3.822  4.714  3.470  4.470  3.211  4.309  3.025  4.198  2.899  4.087
     5.043  5.607  4.225  5.030  3.730  4.666  3.383  4.432  3.149  4.293  2.975  4.143  2.832  4.012
     5.013  5.547  4.183  4.955  3.692  4.582  3.358  4.365  3.131  4.206  2.946  4.065  2.791  3.950
     4.980  5.527  4.180  4.938  3.684  4.584  3.323  4.333  3.086  4.154  2.900  3.999  2.756  3.892
     4.950  5.467  4.123  4.903  3.626  4.538  3.300  4.280  3.063  4.123  2.880  3.978  2.730  3.879
     4.930  5.457  4.100  4.900  3.600  4.512  3.272  4.272  3.043  4.100  2.860  3.951  2.711  3.842
     4.937  5.443  4.120  4.855  3.624  4.488  3.298  4.260  3.054  4.079  2.874  3.914  2.718  3.807
]
const _NARAYAN_F4_01 = [
     7.593  8.350  6.428  7.505  5.666  6.988  5.205  6.640  4.850  6.473  4.689  6.358  4.490  6.328
     # Narayan (2005) Case IV 1% n=35 printed I(1) entries at k=6,7 (5.698, 5.064) contain
     # non-monotone errata below n=40 (5.699, 5.486); corrected via 1/n interpolation from n=30,40.
     7.477  8.213  6.328  7.408  5.654  6.926  5.147  6.617  4.849  6.511  4.629  5.981  4.489  5.847
     7.207  7.860  5.980  6.973  5.258  6.526  4.763  6.200  4.427  5.837  4.154  5.699  3.971  5.486
     7.133  7.820  5.878  6.870  5.150  6.280  4.628  5.865  4.251  5.596  3.998  5.463  3.829  5.313
     7.017  7.727  5.805  6.790  5.050  6.182  4.557  5.793  4.214  5.520  3.983  5.345  3.762  5.172
     6.893  7.537  5.678  6.578  4.990  6.018  4.455  5.615  4.111  5.329  3.870  5.171  3.643  5.021
     6.780  7.377  5.620  6.503  4.928  5.950  4.412  5.545  4.013  5.269  3.775  5.086  3.584  4.922
     6.707  7.360  5.545  6.453  4.848  5.842  4.347  5.552  4.020  5.263  3.758  5.040  3.557  4.902
     6.577  7.313  5.448  6.435  4.760  5.798  4.293  5.460  3.966  5.234  3.720  5.004  3.509  4.808
     6.613  7.253  5.505  6.298  4.808  5.786  4.300  5.377  3.984  5.153  3.728  4.954  3.511  4.789
]

const _NARAYAN_F5_10 = [
     6.010  6.780  4.577  5.600  3.868  4.965  3.430  4.624  3.157  4.412  2.977  4.260  2.843  4.160
     5.950  6.680  4.517  5.480  3.800  4.888  3.374  4.512  3.087  4.277  2.879  4.114  2.729  3.985
     5.915  6.630  4.477  5.420  3.760  4.795  3.334  4.438  3.032  4.213  2.831  4.040  2.668  3.920
     5.880  6.640  4.437  5.377  3.740  4.780  3.298  4.378  3.012  4.147  2.796  3.970  2.635  3.838
     5.780  6.540  4.380  5.350  3.673  4.715  3.240  4.350  2.950  4.110  2.750  3.944  2.590  3.789
     5.800  6.515  4.370  5.303  3.640  4.670  3.210  4.294  2.927  4.068  2.724  3.893  2.573  3.760
     5.765  6.500  4.350  5.283  3.645  4.678  3.200  4.310  2.912  4.047  2.709  3.856  2.551  3.716
     5.755  6.470  4.353  5.257  3.638  4.643  3.196  4.262  2.897  4.022  2.690  3.830  2.531  3.685
     5.765  6.455  4.330  5.243  3.615  4.635  3.182  4.258  2.893  4.008  2.683  3.807  2.519  3.669
     5.765  6.470  4.323  5.273  3.618  4.630  3.182  4.248  2.890  3.993  2.681  3.800  2.530  3.648
     5.725  6.450  4.307  5.223  3.588  4.605  3.160  4.230  2.867  3.975  2.657  3.776  2.504  3.631
]
const _NARAYAN_F5_05 = [
     7.360  8.265  5.550  6.747  4.683  5.980  4.154  5.540  3.818  5.253  3.576  5.065  3.394  4.939
     7.210  8.055  5.457  6.570  4.568  5.795  4.036  5.304  3.673  5.002  3.426  4.790  3.251  4.640
     7.135  7.980  5.387  6.437  4.510  5.643  3.958  5.226  3.577  4.923  3.327  4.700  3.121  4.564
     7.080  7.910  5.360  6.373  4.450  5.560  3.890  5.104  3.532  4.800  3.267  4.584  3.091  4.413
     6.985  7.860  5.247  6.303  4.368  5.545  3.834  5.064  3.480  4.782  3.229  4.536  3.039  4.339
     6.930  7.785  5.190  6.223  4.313  5.425  3.794  4.986  3.442  4.690  3.197  4.460  2.989  4.271
     6.905  7.735  5.190  6.200  4.298  5.445  3.772  4.956  3.407  4.632  3.137  4.393  2.956  4.230
     6.890  7.660  5.137  6.173  4.268  5.415  3.732  4.920  3.372  4.613  3.137  4.363  2.924  4.206
     6.860  7.645  5.110  6.190  4.235  5.363  3.720  4.904  3.368  4.590  3.107  4.343  2.913  4.168
     6.880  7.675  5.140  6.153  4.253  5.333  3.724  4.880  3.382  4.567  3.111  4.310  2.915  4.143
     6.820  7.670  5.067  6.103  4.203  5.320  3.678  4.840  3.335  4.535  3.077  4.284  2.885  4.111
]
const _NARAYAN_F5_01 = [
    10.605 11.650  7.977  9.413  6.643  8.313  5.856  7.578  5.347  7.242  5.046  6.930  4.779  6.821
    10.365 11.295  7.643  9.063  6.380  7.730  5.604  7.172  5.095  6.770  4.704  6.537  4.459  6.206
    10.150 11.230  7.527  8.803  6.238  7.740  5.376  7.092  4.885  6.550  4.527  6.263  4.310  5.965
     9.890 10.965  7.317  8.720  6.053  7.458  5.224  6.696  4.715  6.293  4.364  6.006  4.109  5.785
     9.895 10.965  7.337  8.643  5.995  7.335  5.184  6.684  4.672  6.232  4.310  5.881  4.055  5.640
     9.800 10.675  7.227  8.340  5.955  7.225  5.108  6.494  4.608  5.977  4.230  5.713  3.955  5.474
     9.585 10.420  7.057  8.243  5.835  7.108  5.066  6.394  4.505  5.920  4.117  5.597  3.870  5.338
     9.475 10.515  7.013  8.230  5.795  7.053  4.974  6.378  4.482  5.923  4.111  5.586  3.835  5.339
     9.370 10.320  6.873  8.163  5.663  6.953  4.922  6.328  4.428  5.898  4.070  5.534  3.774  5.248
     9.325 10.325  6.930  8.027  5.698  6.970  4.932  6.224  4.393  5.788  4.060  5.459  3.768  5.229
     9.170 10.240  6.730  8.053  5.620  6.908  4.890  6.164  4.375  5.703  4.000  5.397  3.728  5.160
]

const _NARAYAN_F = Dict(
    2 => (_NARAYAN_F2_10, _NARAYAN_F2_05, _NARAYAN_F2_01),
    3 => (_NARAYAN_F3_10, _NARAYAN_F3_05, _NARAYAN_F3_01),
    4 => (_NARAYAN_F4_10, _NARAYAN_F4_05, _NARAYAN_F4_01),
    5 => (_NARAYAN_F5_10, _NARAYAN_F5_05, _NARAYAN_F5_01),
)

# -----------------------------------------------------------------------------
# Table lookup
# -----------------------------------------------------------------------------

"""Return `(f_lower, f_upper, t_lower, t_upper)` bound vectors (one entry per level in
`_PSS_LEVELS`) for a given `case`/`k`. `t_*` are `NaN` when the case has no t-bounds."""
function _pss_bounds(case::Int, k::Int)
    (1 <= case <= 5) || throw(ArgumentError("case must be in 1:5; got $case"))
    haskey(_PSS_F, case) || throw(ArgumentError("no F-bounds tabulated for case $case"))
    FT = _PSS_F[case]
    (1 <= k <= size(FT, 1)) ||
        throw(ArgumentError("PSS bounds are tabulated for k ∈ 1:$(size(FT,1)); got k=$k"))
    frow = @view FT[k, :]
    f_lower = collect(frow[1:2:end])
    f_upper = collect(frow[2:2:end])
    if haskey(_PSS_T, case)
        trow = @view _PSS_T[case][k, :]
        t_lower = collect(trow[1:2:end])
        t_upper = collect(trow[2:2:end])
    else
        t_lower = fill(NaN, length(_PSS_LEVELS))
        t_upper = fill(NaN, length(_PSS_LEVELS))
    end
    (f_lower, f_upper, t_lower, t_upper)
end

"""Return `(f_lower, f_upper, t_lower, t_upper)` bound vectors for Narayan (2005)
finite-sample `F`-bounds at sample size `n` (levels `0.10, 0.05, 0.01`; `t_*` are `NaN`).
Exact table values are returned on the tabulated grid `n ∈ {30, 35, …, 80}` (`30..75` for
Case IV); interior sample sizes interpolate linearly in `1/n`, `n < 30` clamps to `n = 30`,
and `n > n_max` interpolates smoothly in `1/n` toward the asymptotic PSS (2001) bound."""
function _narayan_bounds(case::Int, k::Int, n::Int)
    haskey(_NARAYAN_F, case) || throw(ArgumentError(
        "Narayan (2005) finite-sample bounds are tabulated for cases 2:5 only " *
        "(case $case is not tabulated); use cv_source=:pss for case 1."))
    (1 <= k <= 7) || throw(ArgumentError(
        "Narayan (2005) finite-sample bounds are tabulated for k ∈ 1:7; got k=$k"))
    tbls = _NARAYAN_F[case]
    pss_row = @view _PSS_F[case][k, :]
    pss_cols = ((1, 2), (3, 4), (7, 8))   # 10%, 5%, 1% columns in _PSS_F
    c_lo = 2 * k - 1
    c_hi = 2 * k
    f_lower = Vector{Float64}(undef, 3)
    f_upper = Vector{Float64}(undef, 3)
    for j in 1:3
        M = tbls[j]
        nrows = size(M, 1)
        ns = @view _NARAYAN_NS[1:nrows]
        n_min = ns[1]
        n_max = ns[end]
        if n <= n_min
            f_lower[j] = M[1, c_lo]
            f_upper[j] = M[1, c_hi]
        elseif n >= n_max
            w = Float64(n_max) / Float64(n)
            p_lo = pss_row[pss_cols[j][1]]
            p_hi = pss_row[pss_cols[j][2]]
            f_lower[j] = w * M[nrows, c_lo] + (1.0 - w) * p_lo
            f_upper[j] = w * M[nrows, c_hi] + (1.0 - w) * p_hi
        else
            idx = searchsortedlast(ns, n)
            if ns[idx] == n
                f_lower[j] = M[idx, c_lo]
                f_upper[j] = M[idx, c_hi]
            else
                inv_lo = 1.0 / Float64(ns[idx])
                inv_hi = 1.0 / Float64(ns[idx + 1])
                w = (1.0 / Float64(n) - inv_hi) / (inv_lo - inv_hi)
                f_lower[j] = w * M[idx, c_lo] + (1.0 - w) * M[idx + 1, c_lo]
                f_upper[j] = w * M[idx, c_hi] + (1.0 - w) * M[idx + 1, c_hi]
            end
        end
    end
    t_nan = fill(NaN, 3)
    (f_lower, f_upper, t_nan, copy(t_nan))
end

# -----------------------------------------------------------------------------
# Restriction machinery + public bounds_test
# -----------------------------------------------------------------------------

"""Build the level-restriction matrix `R` and target `r0` (`R·coef = r0` under H₀ of no
level relationship) plus the row `r_ρ` selecting the lagged-y level functional Σφ, for
the requested Pesaran–Shin–Smith deterministic `case`."""
function _bounds_restrictions(m::ARDLModel{T}, case::Int=m.case) where {T<:AbstractFloat}
    # Validate compatibility between requested bounds `case` and estimated deterministics.
    if case == 1
        (m.intercept_col == 0 && m.trend_col == 0) || throw(ArgumentError(
            "test_bounds: case=1 requires a model with no intercept and no trend " *
            "(estimated model has case=$(m.case))."))
    elseif case == 2 || case == 3
        (m.intercept_col > 0 && m.trend_col == 0) || throw(ArgumentError(
            "test_bounds: case=$case requires an intercept and no trend " *
            "(estimated model has case=$(m.case))."))
    elseif case == 4 || case == 5
        (m.intercept_col > 0 && m.trend_col > 0) || throw(ArgumentError(
            "test_bounds: case=$case requires both an intercept and a linear trend " *
            "(estimated model has case=$(m.case))."))
    else
        throw(ArgumentError("case must be in 1:5; got $case"))
    end

    K = m.K
    rows = Vector{Vector{T}}()
    r0 = T[]

    # ρ = 0  ⇔  Σφ = 1  (Dickey–Fuller-type restriction on the lagged y level)
    r_rho = zeros(T, K)
    for c in m.ar_idx
        r_rho[c] = one(T)
    end
    push!(rows, copy(r_rho)); push!(r0, one(T))

    # restricted deterministic under the null: intercept (case II) or trend (case IV)
    if case == 2
        e = zeros(T, K); e[m.intercept_col] = one(T); push!(rows, e); push!(r0, zero(T))
    elseif case == 4
        e = zeros(T, K); e[m.trend_col] = one(T); push!(rows, e); push!(r0, zero(T))
    end

    # δ_j = Σ_ℓ β_{jℓ} = 0 for every regressor
    for idxj in m.x_idx
        e = zeros(T, K)
        for c in idxj
            e[c] = one(T)
        end
        push!(rows, e); push!(r0, zero(T))
    end

    R = permutedims(reduce(hcat, rows))               # (m_r × K)
    (R, r0, r_rho)
end

_decide(stat, lo, hi) = stat > hi ? :cointegrated :
                        stat < lo ? :not_cointegrated : :inconclusive
# t-statistic decision: more negative than the (negative) I(1) bound ⇒ cointegrated.
_decide_t(t, lo, hi) = t < hi ? :cointegrated :
                       t > lo ? :not_cointegrated : :inconclusive

"""
    test_bounds(m::ARDLModel; case=m.case, alpha=0.05, cv_source=:pss) -> ARDLBoundsTest

Pesaran–Shin–Smith (2001) bounds test on an [`ARDLModel`](@ref).

The `F`-statistic is the joint Wald/F test that every error-correction **level**
coefficient is zero — the lagged dependent level `y_{t-1}` (equivalently the
restriction `Σφ = 1`) and each lagged regressor level `x_{j,t-1}` (`Σ_ℓ β_{jℓ}=0`),
plus the restricted intercept (case II) or trend (case IV). The `t`-statistic is
the classical `t`-ratio on the lagged `y` level.

Both statistics are compared **only** to the tabulated I(0)/I(1) bounds: a value
above the I(1) upper bound ⇒ `:cointegrated`; below the I(0) lower bound ⇒
`:not_cointegrated`; in between ⇒ `:inconclusive`. **No p-value is defined** — the
null distributions are non-standard functionals of Brownian motion, not `F`/`t`.

# Keyword Arguments
- `case::Int=m.case` — deterministic case selecting both the level restriction matrix `R`
  and the bounds table (defaults to the model's own case). Must be compatible with the
  deterministic columns included in `m` (e.g., `case ∈ (2, 3)` for an intercept-only fit,
  `case ∈ (4, 5)` for an intercept+trend fit).
- `alpha::Real=0.05` — significance level used for the returned decision (`0.10`, `0.05`,
  `0.025`, or `0.01` for `:pss`; `0.10`, `0.05`, or `0.01` for `:narayan`).
- `cv_source::Symbol=:pss` — critical-value source: `:pss` for asymptotic Pesaran–Shin–Smith
  (2001) `F`- and `t`-bounds (`k ∈ 1:10`, cases 1–5), or `:narayan` for finite-sample
  Narayan (2005) `F`-bounds (`k ∈ 1:7`, cases 2–5, tabulated for `n = 30..80` with `1/n`
  interpolation; `t_decision` is `:undefined` since Narayan 2005 tabulates `F`-bounds only).

# References
- Pesaran, M. H., Shin, Y. & Smith, R. J. (2001). *Journal of Applied Econometrics* 16, 289–326.
- Narayan, P. K. (2005). *Applied Economics* 37(17), 1979–1990.
"""
function test_bounds(m::ARDLModel{T}; case::Int=m.case, alpha::Real=0.05,
                     cv_source::Symbol=:pss) where {T<:AbstractFloat}
    cv_source in (:pss, :narayan) ||
        throw(ArgumentError("cv_source must be :pss or :narayan; got :$cv_source"))
    (1 <= case <= 5) || throw(ArgumentError("case must be in 1:5; got $case"))
    levels = cv_source === :narayan ? _NARAYAN_LEVELS : _PSS_LEVELS
    lev_idx = findfirst(≈(alpha), levels)
    lev_idx === nothing &&
        throw(ArgumentError("alpha for cv_source=:$cv_source must be one of $(levels); got $alpha"))

    k = length(m.q)
    R, r0, r_rho = _bounds_restrictions(m, case)
    b = m.coef
    V = m.vcov
    m_r = size(R, 1)

    # Joint Wald / F on the level block: (Rb−r0)'(RVR')⁻¹(Rb−r0) / m_r.
    d = R * b .- r0
    RVR = Symmetric(R * V * transpose(R))
    wald = dot(d, Matrix{T}(robust_inv(RVR)) * d)
    fstat = wald / m_r

    # t-ratio on the lagged y level: (Σφ − 1) / se(Σφ).
    rho = dot(r_rho, b) - one(T)
    se_rho = sqrt(max(dot(r_rho, V * r_rho), zero(T)))
    tstat = rho / se_rho

    f_lower, f_upper, t_lower, t_upper = cv_source === :narayan ?
        _narayan_bounds(case, k, m.n) : _pss_bounds(case, k)
    f_decision = _decide(fstat, f_lower[lev_idx], f_upper[lev_idx])
    t_decision = isnan(t_lower[lev_idx]) ? :undefined :
                 _decide_t(tstat, t_lower[lev_idx], t_upper[lev_idx])

    ARDLBoundsTest{T}(T(fstat), T(tstat), k, case, cv_source, T.(levels),
                     T.(f_lower), T.(f_upper), T.(t_lower), T.(t_upper),
                     T(alpha), f_decision, t_decision, m.n)
end

# =============================================================================
# Display
# =============================================================================

# Format a significance level as a percent label, keeping the ".5" for 2.5%.
function _pct_label(l::Real)
    v = 100 * l
    r = round(Int, v)
    return isapprox(v, r; atol=1e-9) ? "$(r)%" : "$(round(v; digits=1))%"
end

const _DECISION_LABEL = Dict(
    :cointegrated => "cointegrated (reject H₀: no level relationship)",
    :not_cointegrated => "no cointegration (do not reject H₀)",
    :inconclusive => "inconclusive (statistic between the bounds)",
    :undefined => "not defined for this case",
)

function Base.show(io::IO, r::ARDLBoundsTest{T}) where {T}
    lev_pct = _pct_label(r.level)
    li = findfirst(≈(r.level), r.levels)

    stat_title = r.cv_source === :narayan ? "Narayan (2005) finite-sample bounds test" :
                                            "PSS (2001) bounds test"
    spec = Any[
        "Statistic"       stat_title;
        "Case"            get(_ARDL_CASE_DESC, r.case, string(r.case));
        "Regressors (k)"  r.k;
        "Observations"    r.n;
        "CV source"       uppercase(string(r.cv_source));
        "Decision level"  lev_pct
    ]
    _pretty_table(io, spec; title="ARDL Bounds Test", column_labels=["", ""],
                  alignment=[:l, :r])

    # F-statistic against its bounds at the decision level
    fdata = Any[
        "F-statistic"         _fmt(r.fstat);
        "I(0) bound ($(lev_pct))"  _fmt(r.f_lower[li]);
        "I(1) bound ($(lev_pct))"  _fmt(r.f_upper[li]);
        "Decision (F)"        _DECISION_LABEL[r.f_decision]
    ]
    _pretty_table(io, fdata; title="Bounds F-test (level relationship)",
                  column_labels=["", "Value"], alignment=[:l, :r])

    # t-statistic block (only when tabulated for the case)
    if !isnan(r.t_lower[li])
        tdata = Any[
            "t-statistic"         _fmt(r.tstat);
            "I(0) bound ($(lev_pct))"  _fmt(r.t_lower[li]);
            "I(1) bound ($(lev_pct))"  _fmt(r.t_upper[li]);
            "Decision (t)"        _DECISION_LABEL[r.t_decision]
        ]
        _pretty_table(io, tdata; title="Bounds t-test (on lagged y level)",
                      column_labels=["", "Value"], alignment=[:l, :r])
    end

    # Full bounds table across all significance levels
    lvls = [_pct_label(l) for l in r.levels]
    tbl = Matrix{Any}(undef, length(r.levels), 5)
    for i in eachindex(r.levels)
        tbl[i, 1] = lvls[i]
        tbl[i, 2] = _fmt(r.f_lower[i]); tbl[i, 3] = _fmt(r.f_upper[i])
        tbl[i, 4] = isnan(r.t_lower[i]) ? "—" : _fmt(r.t_lower[i])
        tbl[i, 5] = isnan(r.t_upper[i]) ? "—" : _fmt(r.t_upper[i])
    end
    cv_title = r.cv_source === :narayan ?
        "Critical-value bounds (Narayan 2005, n=$(r.n))" :
        "Critical-value bounds (PSS 2001)"
    _pretty_table(io, tbl; title=cv_title,
                  column_labels=["Level", "F I(0)", "F I(1)", "t I(0)", "t I(1)"],
                  alignment=[:l, :r, :r, :r, :r])

    _show_note(io, "Non-standard test: compare the statistic to the I(0)/I(1) bounds " *
                   "only — no p-value is defined. Above I(1) ⇒ level relationship; " *
                   "below I(0) ⇒ none; between ⇒ inconclusive.")
end

"""
    report(r::ARDLBoundsTest)

Print the bounds `F`- and `t`-statistics with their bracketing I(0)/I(1) critical
values and the cointegration decision. Emits **no p-value** — the bounds test is a
non-standard test compared only to the tabulated bounds.
"""
report(r::ARDLBoundsTest) = show(stdout, r)
report(io::IO, r::ARDLBoundsTest) = show(io, r)
