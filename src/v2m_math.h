// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// v2m_math.h -- exp, log, sin, atan2, .. from + - * / and sqrt alone.
//
// IEEE 754 fixes the result of those five, but not of the C library's functions:
// glibc's, macOS's and the Windows runtime's differ in the last bit now and then,
// and one bit in a node's position gives another mesh. Whatever can reach a mesh
// uses these instead of std:: (float versions for the device and the host:
// v2m_grid_body.cl), so the same input gives the same mesh on every system. They
// need -ffp-contract=off (CMakeLists.txt). Within ~1 ulp of the exact result; sin
// and cos for |x| < 1e5.
//
// The polynomials and the reductions of exp, log, sin, cos, atan and acos are
// fdlibm's:
//   Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//   Developed at SunPro, a Sun Microsystems, Inc. business.
//   Permission to use, copy, modify, and distribute this software is freely
//   granted, provided that this notice is preserved.

#ifndef V2MESH_MATH_H
#define V2MESH_MATH_H

#include <cmath>
#include <limits>

namespace tn {
namespace pm {

inline double exp(double x) {
    if (x != x) {
        return x;
    }

    if (x > 709.7) {
        return std::numeric_limits<double>::infinity();
    }

    if (x < -745.0) {
        return 0.0;
    }

    const double k = std::floor(x * 1.44269504088896338700e+00 + 0.5);
    const double hi = x - k * 6.93147180369123816490e-01, lo = k * 1.90821492927058770002e-10;
    const double r = hi - lo, t = r * r;
    const double c = r - t * (1.66666666666666019037e-01 + t * (-2.77777777770155933842e-03 + t * (6.61375632143793436117e-05 +
                              t * (-1.65339022054652515390e-06 + t * 4.13813679705723846039e-08))));
    const double y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    return std::ldexp(y, static_cast<int>(k));
}

inline double log(double x) {
    if (!(x > 0.0)) {
        return x == 0.0 ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::quiet_NaN();
    }

    if (x > std::numeric_limits<double>::max()) {
        return x;
    }

    int e = 0;
    double m = std::frexp(x, &e);   // exact

    if (m < 7.07106781186547524401e-01) {
        m *= 2.0;
        --e;
    }

    const double k = e, f = m - 1.0, s = f / (2.0 + f), z = s * s, w = z * z;
    const double t1 = w * (3.999999999940941908e-01 + w * (2.222219843214978396e-01 + w * 1.531383769920937332e-01));
    const double t2 = z * (6.666666666666735130e-01 + w * (2.857142874366239149e-01 + w * (1.818357216161805012e-01 +
                           w * 1.479819860511658591e-01)));
    const double h = 0.5 * f * f, R = t1 + t2;
    return k * 6.93147180369123816490e-01 - ((h - (s * (h + R) + k * 1.90821492927058770002e-10)) - f);
}

// x = n pi/2 + (y0 + y1), |y0| <= pi/4; returns n mod 4
inline int rem_pio2(double x, double& y0, double& y1) {
    const double n = std::floor(x * 6.36619772367581382433e-01 + 0.5);
    const double t = x - n * 1.57079632673412561417e+00;   // pi/2's first 33 bits: exact
    double w = n * 6.07710050630396597660e-11;             // ... the next 33
    const double r = t - w;
    w = n * 2.02226624879595063154e-21 - ((t - r) - w);
    y0 = r - w;
    y1 = (r - y0) - w;
    const double q = n - 4.0 * std::floor(n * 0.25);
    return static_cast<int>(q);
}

inline double ksin(double x, double y) {
    const double z = x * x, v = z * x;
    const double r = 8.33333333332248946124e-03 + z * (-1.98412698298579493134e-04 + z * (2.75573137070700676789e-06 +
                     z * (-2.50507602534068634195e-08 + z * 1.58969099521155010221e-10)));
    return x - ((z * (0.5 * y - v * r) - y) - v * -1.66666666666666324348e-01);
}

inline double kcos(double x, double y) {
    const double z = x * x;
    const double r = z * (4.16666666666666019037e-02 + z * (-1.38888888888741095749e-03 + z * (2.48015872894767294178e-05 +
                          z * (-2.75573143513906633035e-07 + z * (2.08757232129817482790e-09 + z * -1.13596475577881948265e-11)))));
    const double hz = 0.5 * z, w = 1.0 - hz;
    return w + (((1.0 - w) - hz) + (z * r - x * y));
}

inline double sin(double x) {
    double y0, y1;

    switch (rem_pio2(x, y0, y1)) {
        case 0:
            return ksin(y0, y1);

        case 1:
            return kcos(y0, y1);

        case 2:
            return -ksin(y0, y1);

        default:
            return -kcos(y0, y1);
    }
}

inline double cos(double x) {
    double y0, y1;

    switch (rem_pio2(x, y0, y1)) {
        case 0:
            return kcos(y0, y1);

        case 1:
            return -ksin(y0, y1);

        case 2:
            return -kcos(y0, y1);

        default:
            return ksin(y0, y1);
    }
}

inline double tan(double x) {
    return pm::sin(x) / pm::cos(x);
}

inline double atan(double x) {
    static const double hi[4] = { 4.63647609000806093515e-01, 7.85398163397448278999e-01, 9.82793723247329054082e-01,
                                  1.57079632679489655800e+00
                                };
    static const double lo[4] = { 2.26987774529616870924e-17, 3.06161699786838301793e-17, 1.39033110312309984516e-17,
                                  6.12323399573676603587e-17
                                };

    if (x != x) {
        return x;
    }

    double a = std::fabs(x);
    int id = -1;

    if (a > 1e18) {
        return x > 0 ? hi[3] + lo[3] : -hi[3] - lo[3];
    }

    if (a >= 0.4375) {
        if (a < 0.6875) {
            id = 0;
            a = (2.0 * a - 1.0) / (2.0 + a);
        } else if (a < 1.1875) {
            id = 1;
            a = (a - 1.0) / (a + 1.0);
        } else if (a < 2.4375) {
            id = 2;
            a = (a - 1.5) / (1.0 + 1.5 * a);
        } else {
            id = 3;
            a = -1.0 / a;
        }
    }

    const double z = a * a, w = z * z;
    const double s1 = z * (3.33333333333329318027e-01 + w * (1.42857142725034663711e-01 + w * (9.09088713343650656196e-02 +
                           w * (6.66107313738753120669e-02 + w * (4.97687799461593236017e-02 + w * 1.62858201153657823623e-02)))));
    const double s2 = w * (-1.99999999998764832476e-01 + w * (-1.11111104054623557880e-01 + w * (-7.69187620504482999495e-02 +
                           w * (-5.83357013379057348645e-02 + w * -3.65315727442169155270e-02))));
    const double r = id < 0 ? a - a * (s1 + s2) : hi[id] - ((a * (s1 + s2) - lo[id]) - a);
    return x < 0 ? -r : r;
}

inline double atan2(double y, double x) {
    const double pi = 3.1415926535897931160e+00, pi_lo = 1.2246467991473531772e-16;

    if (x != x || y != y) {
        return x + y;
    }

    if (y == 0.0) {
        return x > 0 || (x == 0 && !std::signbit(x)) ? y : std::signbit(y) ? -pi : pi;
    }

    if (x == 0.0) {
        return y > 0 ? 0.5 * pi : -0.5 * pi;
    }

    const double z = pm::atan(std::fabs(y / x));
    const double r = x > 0 ? z : pi - (z - pi_lo);
    return y > 0 ? r : -r;
}

inline double acos(double x) {
    const double pio2_hi = 1.57079632679489655800e+00, pio2_lo = 6.12323399573676603587e-17;
    const double a = std::fabs(x);

    if (!(a < 1.0)) {
        return x == 1.0 ? 0.0 : x == -1.0 ? 2.0 * pio2_hi : std::numeric_limits<double>::quiet_NaN();
    }

    const double z = a < 0.5 ? x * x : (1.0 - a) * 0.5;
    const double p = z * (1.66666666666666657415e-01 + z * (-3.25565818622400915405e-01 + z * (2.01212532134862925881e-01 +
                          z * (-4.00555345006794114027e-02 + z * (7.91534994289814532176e-04 + z * 3.47933107596021167570e-05)))));
    const double q = 1.0 + z * (-2.40339491173441421878e+00 + z * (2.02094576023350569471e+00 + z * (-6.88283971605453293030e-01 +
                                z * 7.70381505559019352791e-02)));
    const double r = p / q;

    if (a < 0.5) {
        return pio2_hi - (x - (pio2_lo - x * r));
    }

    const double s = std::sqrt(z);

    if (x < 0) {
        return 2.0 * (pio2_hi - (s + (r * s - pio2_lo)));
    }

    // (fdlibm splits s into a high and a low half; 2 (s + r s) is within ~1 ulp)
    return 2.0 * (s + r * s);
}

inline double cbrt(double x) {
    if (x == 0.0 || x != x || std::fabs(x) > std::numeric_limits<double>::max()) {
        return x;
    }

    int e = 0;
    double m = std::frexp(std::fabs(x), &e);   // [0.5, 1)

    while (e % 3 != 0) {   // [0.125, 1)
        m *= 0.5;
        ++e;
    }

    double y = 0.3812513 + m * (1.0578 - m * 0.4461);

    for (int k = 0; k < 4; ++k) {   // Newton: 2e-2 -> below an ulp
        y = y - (y - m / (y * y)) / 3.0;
    }

    y = std::ldexp(y, e / 3);
    return x < 0 ? -y : y;
}

inline double hypot(double x, double y) {
    return std::sqrt(x * x + y * y);
}

}  // namespace pm
}  // namespace tn

#endif  // V2MESH_MATH_H
