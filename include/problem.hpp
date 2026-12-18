#pragma once

#include <cmath>

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

constexpr double X_MIN = -2.1;
constexpr double X_MAX = 2.1;
constexpr double Y_MIN = -2.1;
constexpr double Y_MAX = 2.1;
constexpr double PRECISION = 1e-8;

HD inline int point_in_region(double x, double y)
{
    double c = x * x + (y - 2) * (y - 2);
    if (fabs(x) >= 2 || fabs(y) >= 2 || c < 1)
        return -1;
    if (fabs(c - 1) < 1e-6)
        return 0;
    return 1;
}

HD inline double boundary_value(double x, double y)
{
    return sin(x + y);
}

HD inline int corner_weight(int inside)
{
    return inside * (1 + inside);
}

HD inline void node_coeffs(int i, int j, double hx, double hy, double &D, double &B)
{
    double x = X_MIN + i * hx, y = Y_MIN + j * hy;
    double area = hx * hy;
    double h = hx > hy ? hx : hy;
    double eps = h * h;
    int sum = corner_weight(point_in_region(x - 0.5 * hx, y - 0.5 * hy))
            + corner_weight(point_in_region(x + 0.5 * hx, y - 0.5 * hy))
            + corner_weight(point_in_region(x - 0.5 * hx, y + 0.5 * hy))
            + corner_weight(point_in_region(x + 0.5 * hx, y + 0.5 * hy));
    double S = (area / 8.0) * sum;
    double Q = (area - S) / (area * eps * eps);
    D = Q + 2.0 / (hx * hx) + 2.0 / (hy * hy);
    B = 1 + Q * boundary_value(x, y);
}
