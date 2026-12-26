// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// v2m_del_body.cl -- filtered geometric predicates of the GPU Delaunay, shared by
// the OpenCL kernels (v2m_del_kernels.cl) and the host (the sign-convention test).
// These are the floating-point FILTERS of the vendored Diazzi/Attene predicates
// (third_party/cdt: orient3d_filtered, inSphere_filtered), transcribed verbatim so
// that every sign they certify equals the one the exact CPU Delaunay computes.
// They return 0 when the filter cannot certify the sign; the device then DEFERS
// the point to the exact CPU insertion (no exact arithmetic on the device), so
// the result is exactly Diazzi's symbolically-perturbed Delaunay tetrahedrization.
// Must be compiled without FMA contraction (#pragma OPENCL FP_CONTRACT OFF).

#ifndef V2M_DEL_BODY_CL
#define V2M_DEL_BODY_CL

// orient3d_filtered(p, q, r, s): +1 / -1, 0 = uncertain
inline int v2m_o3d_f(const double* p, const double* q, const double* r, const double* s) {
    double fadx = q[0] - p[0], fbdx = r[0] - p[0], fcdx = s[0] - p[0];
    double fady = q[1] - p[1], fbdy = r[1] - p[1], fcdy = s[1] - p[1];
    double fadz = q[2] - p[2], fbdz = r[2] - p[2], fcdz = s[2] - p[2];
    double fbdxcdy = fbdx * fcdy * fadz, fcdxbdy = fcdx * fbdy * fadz;
    double fcdxady = fcdx * fady * fbdz, fadxcdy = fadx * fcdy * fbdz;
    double fadxbdy = fadx * fbdy * fcdz, fbdxady = fbdx * fady * fcdz;
    double det = (fbdxcdy - fcdxbdy) + (fcdxady - fadxcdy) + (fadxbdy - fbdxady);
    double eb = 7.7715611723761027e-016 * (fabs(fbdxcdy) + fabs(fcdxbdy) + fabs(fcdxady) + fabs(fadxcdy) +
                                           fabs(fadxbdy) + fabs(fbdxady));
    return (det >= eb) - (-det >= eb);
}

// inSphere_filtered(a, b, c, d, e): +1 / -1, 0 = uncertain
inline int v2m_isp_f(const double* pa, const double* pb, const double* pc, const double* pd, const double* pe) {
    const double aex = pa[0] - pe[0], aey = pa[1] - pe[1], aez = pa[2] - pe[2];
    const double bex = pb[0] - pe[0], bey = pb[1] - pe[1], bez = pb[2] - pe[2];
    const double cex = pc[0] - pe[0], cey = pc[1] - pe[1], cez = pc[2] - pe[2];
    const double dex = pd[0] - pe[0], dey = pd[1] - pe[1], dez = pd[2] - pe[2];
    const double aexbey = aex * bey, bexaey = bex * aey, ab = aexbey - bexaey;
    const double bexcey = bex * cey, cexbey = cex * bey, bc = bexcey - cexbey;
    const double cexdey = cex * dey, dexcey = dex * cey, cd = cexdey - dexcey;
    const double dexaey = dex * aey, aexdey = aex * dey, da = dexaey - aexdey;
    const double aexcey = aex * cey, cexaey = cex * aey, ac = aexcey - cexaey;
    const double bexdey = bex * dey, dexbey = dex * bey, bd = bexdey - dexbey;
    const double abc1 = aez * bc, abc2 = bez * ac, abc3 = cez * ab;
    const double abc4 = abc1 + abc3, abc = abc4 - abc2;
    const double bcd1 = bez * cd, bcd2 = cez * bd, bcd3 = dez * bc;
    const double bcd4 = bcd1 + bcd3, bcd = bcd4 - bcd2;
    const double cda1 = cez * da, cda2 = dez * ac, cda3 = aez * cd;
    const double cda4 = cda1 + cda3, cda = cda4 + cda2;
    const double dab1 = dez * ab, dab2 = aez * bd, dab3 = bez * da;
    const double dab4 = dab1 + dab3, dab = dab4 + dab2;
    const double al1 = aex * aex, al2 = aey * aey, al3 = aez * aez;
    const double al4 = al1 + al2, alift = al4 + al3;
    const double bl1 = bex * bex, bl2 = bey * bey, bl3 = bez * bez;
    const double bl4 = bl1 + bl2, blift = bl4 + bl3;
    const double cl1 = cex * cex, cl2 = cey * cey, cl3 = cez * cez;
    const double cl4 = cl1 + cl2, clift = cl4 + cl3;
    const double dl1 = dex * dex, dl2 = dey * dey, dl3 = dez * dez;
    const double dl4 = dl1 + dl2, dlift = dl4 + dl3;
    const double ds1 = dlift * abc, ds2 = clift * dab, dl = ds2 - ds1;
    const double dr1 = blift * cda, dr2 = alift * bcd, dr = dr2 - dr1;
    const double det = dl + dr;
    double m = 0.0, t;

    if ((t = fabs(aex)) > m) m = t;
    if ((t = fabs(aey)) > m) m = t;
    if ((t = fabs(aez)) > m) m = t;
    if ((t = fabs(bex)) > m) m = t;
    if ((t = fabs(bey)) > m) m = t;
    if ((t = fabs(bez)) > m) m = t;
    if ((t = fabs(cex)) > m) m = t;
    if ((t = fabs(cey)) > m) m = t;
    if ((t = fabs(cez)) > m) m = t;
    if ((t = fabs(dex)) > m) m = t;
    if ((t = fabs(dey)) > m) m = t;
    if ((t = fabs(dez)) > m) m = t;

    double eps = m;
    eps *= eps;
    eps *= eps;
    eps *= m;
    eps *= 1.145750161413163e-13;

    if (det > eps) {
        return 1;
    }

    if (-det > eps) {
        return -1;
    }

    return 0;
}

// The same two signs in SINGLE precision, for coordinates that are exact floats:
// +1 / -1 is certified, 0 = undecided (the caller then runs the double filter).
// The bounds are Shewchuk's static ones, (7 + 56 u) u and (16 + 224 u) u times the
// permanent with u = 2^-24, rounded up to cover the evaluation of the bound itself.
// (The max^5 bound of the double filter is too loose here: on flat faces it left
// 1 in-sphere test in 6 undecided, the permanent 1 in 5000.) A bound so small that
// an underflow could matter, or an overflow (inf / nan), is undecided.
inline int v2m_o3d_s(const float* p, const float* q, const float* r, const float* s) {
    const float ax = q[0] - p[0], bx = r[0] - p[0], cx = s[0] - p[0];
    const float ay = q[1] - p[1], by = r[1] - p[1], cy = s[1] - p[1];
    const float az = q[2] - p[2], bz = r[2] - p[2], cz = s[2] - p[2];
    const float t1 = bx * cy * az, t2 = cx * by * az, t3 = cx * ay * bz;
    const float t4 = ax * cy * bz, t5 = ax * by * cz, t6 = bx * ay * cz;
    const float det = (t1 - t2) + (t3 - t4) + (t5 - t6);
    const float eb = 4.18e-7f * (fabs(t1) + fabs(t2) + fabs(t3) + fabs(t4) + fabs(t5) + fabs(t6));

    if (!(eb > 1e-25f)) {
        return 0;
    }

    return (det > eb) - (-det > eb);
}

inline int v2m_isp_s(const float* pa, const float* pb, const float* pc, const float* pd, const float* pe) {
    const float aex = pa[0] - pe[0], aey = pa[1] - pe[1], aez = pa[2] - pe[2];
    const float bex = pb[0] - pe[0], bey = pb[1] - pe[1], bez = pb[2] - pe[2];
    const float cex = pc[0] - pe[0], cey = pc[1] - pe[1], cez = pc[2] - pe[2];
    const float dex = pd[0] - pe[0], dey = pd[1] - pe[1], dez = pd[2] - pe[2];
    const float ab1 = aex * bey, ab2 = bex * aey, bc1 = bex * cey, bc2 = cex * bey;
    const float cd1 = cex * dey, cd2 = dex * cey, da1 = dex * aey, da2 = aex * dey;
    const float ac1 = aex * cey, ac2 = cex * aey, bd1 = bex * dey, bd2 = dex * bey;
    const float ab = ab1 - ab2, bc = bc1 - bc2, cd = cd1 - cd2;
    const float da = da1 - da2, ac = ac1 - ac2, bd = bd1 - bd2;
    const float abc = (aez * bc + cez * ab) - bez * ac, bcd = (bez * cd + dez * bc) - cez * bd;
    const float cda = (cez * da + aez * cd) + dez * ac, dab = (dez * ab + bez * da) + aez * bd;
    const float al = aex * aex + aey * aey + aez * aez, bl = bex * bex + bey * bey + bez * bez;
    const float cl = cex * cex + cey * cey + cez * cez, dl = dex * dex + dey * dey + dez * dez;
    const float det = (cl * dab - dl * abc) + (al * bcd - bl * cda);
    const float za = fabs(aez), zb = fabs(bez), zc = fabs(cez), zd = fabs(dez);
    const float pab = fabs(ab1) + fabs(ab2), pbc = fabs(bc1) + fabs(bc2), pcd = fabs(cd1) + fabs(cd2);
    const float pda = fabs(da1) + fabs(da2), pac = fabs(ac1) + fabs(ac2), pbd = fabs(bd1) + fabs(bd2);
    const float eb = 9.6e-7f * ((pcd * zb + pbd * zc + pbc * zd) * al + (pda * zc + pac * zd + pcd * za) * bl +
                                (pab * zd + pbd * za + pda * zb) * cl + (pbc * za + pac * zb + pab * zc) * dl);

    if (!(eb > 1e-20f)) {
        return 0;
    }

    return (det > eb) - (-det > eb);
}

#endif  // V2M_DEL_BODY_CL
