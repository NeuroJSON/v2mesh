// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// v2m_mesh_kernels.cl -- the optimiser's data-parallel parts on the device (host
// driver: v2m_meshcl.cpp): vertex -> tets CSR, face adjacency, per-tet minimum
// dihedral, and the multi-colour guarded smoothing. The same rules,
// priorities and order as v2m_opt.cpp's; only acos rounds differently.

// ---- exclusive scan (as in v2m_kernels.cl) ----
#define SCAN_LS 256
#define SCAN_B (2 * SCAN_LS)
__kernel void m_scan_block(__global const int* in, __global int* out, int n, __global int* sums) {
    __local int s[SCAN_B];
    const int lid = get_local_id(0), g = get_group_id(0);
    const int base = g * SCAN_B;
    s[2 * lid] = base + 2 * lid < n ? in[base + 2 * lid] : 0;
    s[2 * lid + 1] = base + 2 * lid + 1 < n ? in[base + 2 * lid + 1] : 0;
    int off = 1;
    for (int dd = SCAN_B >> 1; dd > 0; dd >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < dd) {
            s[off * (2 * lid + 2) - 1] += s[off * (2 * lid + 1) - 1];
        }
        off <<= 1;
    }
    if (lid == 0) {
        sums[g] = s[SCAN_B - 1];
        s[SCAN_B - 1] = 0;
    }
    for (int dd = 1; dd < SCAN_B; dd <<= 1) {
        off >>= 1;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < dd) {
            const int ai = off * (2 * lid + 1) - 1, bi = off * (2 * lid + 2) - 1;
            const int t = s[ai];
            s[ai] = s[bi];
            s[bi] += t;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (base + 2 * lid < n) {
        out[base + 2 * lid] = s[2 * lid];
    }
    if (base + 2 * lid + 1 < n) {
        out[base + 2 * lid + 1] = s[2 * lid + 1];
    }
}
__kernel void m_scan_add(__global int* out, int n, __global const int* sums) {
    const int i = get_global_id(0);
    if (i < n) {
        out[i] += sums[i / SCAN_B];
    }
}

// ---- vertex -> tets CSR; keep: only tets with keep[t] > 0 (masked = 1) ----
__kernel void m_count(__global const int* tets, int nt, int masked, __global const int* keep, __global int* cnt) {
    const int t = get_global_id(0);
    if (t >= nt || (masked && keep[t] <= 0)) {
        return;
    }
    for (int k = 0; k < 4; ++k) {
        atomic_inc(&cnt[tets[4 * t + k]]);
    }
}
__kernel void m_fill(__global const int* tets, int nt, int masked, __global const int* keep, __global int* cur, __global int* vt) {
    const int t = get_global_id(0);
    if (t >= nt || (masked && keep[t] <= 0)) {
        return;
    }
    for (int k = 0; k < 4; ++k) {
        vt[atomic_inc(&cur[tets[4 * t + k]])] = t;
    }
}
__kernel void m_sortv(__global const int* vs, int nv, __global int* vt) {
    const int v = get_global_id(0);
    if (v >= nv) {
        return;
    }
    const int b = vs[v], e = vs[v + 1];
    for (int i = b + 1; i < e; ++i) {
        const int x = vt[i];
        int j = i - 1;
        while (j >= b && vt[j] > x) {
            vt[j + 1] = vt[j];
            --j;
        }
        vt[j + 1] = x;
    }
}

// the neighbour across each face: the other tet around the face's vertex of least
// degree that holds all three (sorted lists: the first two of a non-manifold face
// see each other, any further one sees the first)
__kernel void m_adj(__global const int* tets, int nt, __global const int* vs, __global const int* vt, __global int* neigh) {
    const int t = get_global_id(0);
    if (t >= nt) {
        return;
    }
    const int4 tv = vload4(t, tets);
    int4 r = (int4)(-1);
    for (int f = 0; f < 4; ++f) {
        const int a = f == 0 ? tv.s1 : tv.s0, b = f <= 1 ? tv.s2 : tv.s1, c = f == 3 ? tv.s2 : tv.s3;
        int p = a, q = b, s = c, best = vs[a + 1] - vs[a];
        if (vs[b + 1] - vs[b] < best) {
            best = vs[b + 1] - vs[b];
            p = b;
            q = a;
            s = c;
        }
        if (vs[c + 1] - vs[c] < best) {
            p = c;
            q = a;
            s = b;
        }
        int nb = -1;
        for (int i = vs[p]; i < vs[p + 1]; ++i) {
            const int u = vt[i];
            const int4 w = vload4(u, tets);
            if (u != t && any(w == (int4)(q)) && any(w == (int4)(s))) {
                nb = u;
                break;
            }
        }
        if (f == 0) {
            r.s0 = nb;
        } else if (f == 1) {
            r.s1 = nb;
        } else if (f == 2) {
            r.s2 = nb;
        } else {
            r.s3 = nb;
        }
    }
    vstore4(r, t, neigh);
}

// ---- quality: the cosine of a tet's minimum dihedral angle, as
// b2m_tet_min_dihedral up to its acos (monotone: the angles compare as the cosines
// do, reversed; deg() where degrees are wanted)
// (written out: the built-in dot / cross may fuse)
inline double dot_(double3 a, double3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline double3 cross_(double3 a, double3 b) {
    return (double3)(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
inline double edge_cos(double3 o, double3 e, double3 a, double3 b) {
    const double3 ev = e - o, n1 = cross_(ev, a - o), n2 = cross_(ev, b - o);
    return dot_(n1, n2) / (sqrt(dot_(n1, n1)) * sqrt(dot_(n2, n2)) + 1e-300);
}
// acos as v2m_math.h's (the built-in one may differ from the host's in the last bit)
inline double acos_(double x) {
    const double pio2_hi = 1.57079632679489655800e+00, pio2_lo = 6.12323399573676603587e-17;
    const double a = fabs(x);

    if (!(a < 1.0)) {
        return x > 0 ? 0.0 : 2.0 * pio2_hi;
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

    const double s = sqrt(z);
    return x < 0 ? 2.0 * (pio2_hi - (s + (r * s - pio2_lo))) : 2.0 * (s + r * s);
}
inline double deg(double c) {
    return acos_(c) * 57.29577951308232;
}
inline double max_cos(double3 a, double3 b, double3 c, double3 d) {
    double m = fmax(-1.0, edge_cos(a, b, c, d));
    m = fmax(m, edge_cos(a, c, b, d));
    m = fmax(m, edge_cos(a, d, b, c));
    m = fmax(m, edge_cos(b, c, a, d));
    m = fmax(m, edge_cos(b, d, a, c));
    m = fmax(m, edge_cos(c, d, a, b));
    return fmin(m, 1.0);
}
__kernel void m_qual(__global const int* tets, int nt, __global const double* P, __global double* q) {
    const int t = get_global_id(0);
    if (t < nt) {
        const int4 v = vload4(t, tets);
        q[t] = max_cos(vload3(v.s0, P), vload3(v.s1, P), vload3(v.s2, P), vload3(v.s3, P));
    }
}

__kernel void m_deg(int nt, __global double* q) {
    const int t = get_global_id(0);
    if (t < nt) {
        q[t] = deg(q[t]);
    }
}

// ---- smoothing (q: the cosines, kept current by m_move) ----
inline ulong patch_sig(int v, __global const int* tets, __global const int* vs, __global const int* vt, __global const double* P) {
    ulong h = 1469598103934665603UL ^ (ulong)(vs[v + 1] - vs[v]);
    for (int i = vs[v]; i < vs[v + 1]; ++i) {
        ulong ht = 0;
        for (int k = 0; k < 4; ++k) {
            const int w = tets[4 * vt[i] + k];
            ulong x = (ulong)(uint)w * 0x9E3779B97F4A7C15UL;
            x ^= as_ulong(P[3 * w]) * 0xC2B2AE3D27D4EB4FUL ^ (as_ulong(P[3 * w + 1]) << 1) * 0x165667B19E3779F9UL ^
                 (as_ulong(P[3 * w + 2]) << 2) * 0x27D4EB2F165667C5UL;
            ht += x ^ (x >> 29);
        }
        h += ht * 0xFF51AFD7ED558CCDUL;
    }
    return h;
}
// col: -2 not a candidate, -1 a candidate without colour, else its colour
__kernel void m_cand(int nv, __global const int* tets, __global const int* vs, __global const int* vt, __global const double* P,
                     __global const double* q, __global const uchar* fixd, __global const uchar* dirty, __global const uchar* failed,
                     __global const ulong* sig, __global int* col, __global int* list, __global int* cnt) {
    const int v = get_global_id(0);
    if (v >= nv) {
        return;
    }
    col[v] = -2;
    if (!dirty[v] || fixd[v] || vs[v] == vs[v + 1]) {
        return;
    }
    double mc = -1.0;
    for (int i = vs[v]; i < vs[v + 1]; ++i) {
        mc = fmax(mc, q[vt[i]]);
    }
    if (deg(mc) >= 25.0 || (failed[v] && sig[v] == patch_sig(v, tets, vs, vt, P))) {
        return;
    }
    col[v] = -1;
    list[atomic_inc(cnt)] = v;
}
inline ulong prio(int v) {
    ulong x = (ulong)(uint)v * 0x9E3779B97F4A7C15UL;
    x ^= x >> 31;
    return (x << 32) | (uint)v;
}
// one Jones-Plassmann round: ncol[i] = the colour list[i] takes now, else -1
__kernel void m_color(int n, __global const int* list, __global const int* tets, __global const int* vs, __global const int* vt,
                      __global const int* col, __global int* ncol) {
    const int i = get_global_id(0);
    if (i >= n) {
        return;
    }
    ncol[i] = -1;
    const int v = list[i];
    if (col[v] != -1) {
        return;
    }
    const ulong pv = prio(v);
    ulong used = 0;
    int big = -1;
    for (int j = vs[v]; j < vs[v + 1]; ++j) {
        for (int k = 0; k < 4; ++k) {
            const int w = tets[4 * vt[j] + k];
            const int cw = col[w];
            if (w == v || cw == -2) {
                continue;
            }
            if (cw >= 0) {
                if (cw < 64) {
                    used |= 1UL << cw;
                } else {
                    big = max(big, cw);
                }
            } else if (prio(w) > pv) {
                return;
            }
        }
    }
    int c = 0;
    while (c < 64 && ((used >> c) & 1UL)) {
        ++c;
    }
    ncol[i] = c == 64 ? max(big + 1, 64) : c;
}
__kernel void m_commit(int n, __global const int* list, __global const int* ncol, __global int* col, __global int* lcol,
                       __global int* left) {
    const int i = get_global_id(0);
    if (i >= n) {
        return;
    }
    const int v = list[i];
    if (ncol[i] >= 0) {
        col[v] = ncol[i];
    }
    lcol[i] = col[v];
    if (col[v] < 0) {
        atomic_inc(left);
    }
}
inline double vol6(double3 a, double3 b, double3 c, double3 d) {
    b -= a;
    c -= a;
    d -= a;
    return b.x * (c.y * d.z - c.z * d.y) - b.y * (c.x * d.z - c.z * d.x) + b.z * (c.x * d.y - c.y * d.x);
}
#define LOADQ(q, tv, v, pos)                                  \
    const double3 q##0 = tv.s0 == v ? pos : vload3(tv.s0, P); \
    const double3 q##1 = tv.s1 == v ? pos : vload3(tv.s1, P); \
    const double3 q##2 = tv.s2 == v ? pos : vload3(tv.s2, P); \
    const double3 q##3 = tv.s3 == v ? pos : vload3(tv.s3, P)
// the vertices of one colour (order[off .. off + n)): no two share a tet
__kernel void m_move(int off, int n, __global const int* order, __global const int* tets, __global const int* vs,
                     __global const int* vt, __global double* P, __global double* Q, double vcap, __global uchar* moved, __global uchar* failed,
                     __global ulong* sig, __global int* nmoved) {
    const int g = get_global_id(0);
    if (g >= n) {
        return;
    }
    const int v = order[off + g];
    const double3 p0 = vload3(v, P);
    double cc = -1.0;
    for (int i = vs[v]; i < vs[v + 1]; ++i) {
        cc = fmax(cc, Q[vt[i]]);
    }
    const double cur = deg(cc);
    double bc = cc;   // the best position's cosine: a trial stops at the first tet no better
    double3 bp = p0;
    if (cur < 25.0) {
        double3 cen = (double3)(0.0);
        for (int i = vs[v]; i < vs[v + 1]; ++i) {
            for (int k = 0; k < 4; ++k) {
                const int w = tets[4 * vt[i] + k];
                if (w != v) {
                    cen += vload3(w, P);
                }
            }
        }
        cen /= (double)(3 * (vs[v + 1] - vs[v]));
        for (int ai = 0; ai < 3; ++ai) {
            const double3 np = p0 + (ai == 0 ? 1.0 : ai == 1 ? 0.6 : 0.3) * (cen - p0);
            int ok = 1;
            for (int i = vs[v]; ok && i < vs[v + 1]; ++i) {
                const int4 tv = vload4(vt[i], tets);
                LOADQ(q, tv, v, p0);
                LOADQ(r, tv, v, np);
                const double o = vol6(q0, q1, q2, q3), w = vol6(r0, r1, r2, r3);
                ok = (w > 0) == (o > 0) && fabs(w) >= 1e-12 && !(vcap > 0.0 && fabs(w) / 6.0 > vcap);
            }
            double mc = -1.0;
            for (int i = vs[v]; ok && i < vs[v + 1]; ++i) {
                const int4 tv = vload4(vt[i], tets);
                LOADQ(r, tv, v, np);
                mc = fmax(mc, max_cos(r0, r1, r2, r3));
                ok = mc < bc;
            }
            if (ok) {
                bc = mc;
                bp = np;
            }
        }
    }
    if (bc < cc && deg(bc) > cur + 1e-6) {
        for (int i = vs[v]; i < vs[v + 1]; ++i) {
            const int4 tv = vload4(vt[i], tets);
            LOADQ(r, tv, v, bp);
            Q[vt[i]] = max_cos(r0, r1, r2, r3);
        }
        vstore3(bp, v, P);
        moved[v] = 1;
        failed[v] = 0;
        atomic_inc(nmoved);
    } else {
        failed[v] = 1;
        sig[v] = patch_sig(v, tets, vs, vt, P);
    }
}
__kernel void m_dirty(int n, __global const int* list, __global const int* tets, __global const int* vs, __global const int* vt,
                      __global uchar* moved, __global uchar* dirty) {
    const int i = get_global_id(0);
    if (i >= n || !moved[list[i]]) {
        return;
    }
    const int v = list[i];
    moved[v] = 0;
    for (int j = vs[v]; j < vs[v + 1]; ++j) {
        for (int k = 0; k < 4; ++k) {
            dirty[tets[4 * vt[j] + k]] = 1;
        }
    }
}
