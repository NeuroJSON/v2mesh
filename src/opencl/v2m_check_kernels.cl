// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// v2m_check_kernels.cl -- the first round's tet labels and the edges through label 0
// on the device (host driver: v2m_meshcl.cpp; the rules are tessellate_once's)
#define C_FIELD_ARGS __global const ushort* L, __global const int* bl_cnt, __global const ushort* bl_lab, \
    __global const int* bl_slot, __global const float* phi, __global const float* gI, __global const float* gTW, int gm, V2mDims d

inline int c_labels(int v, __global const uchar* typ, __global const ushort* lab, __global const ushort* part,
                    __global const ushort* part3, int* S) {
    S[0] = lab[v];
    int n = 1;
    if (typ[v] != V2M_INTERIOR) {
        S[n++] = part[2 * v];
    }
    if (typ[v] >= V2M_JUNCTION) {
        S[n++] = part[2 * v + 1];
    }
    if (typ[v] == V2M_CORNER) {
        S[n++] = part3[v];
    }
    return n;
}
// out: -1 a ghost, else label | conflict << 30
__kernel void c_label(C_FIELD_ARGS, int voxmode, int nt, __global const uint* node, __global const float* P,
                      __global const uchar* typ, __global const ushort* lab, __global const ushort* part,
                      __global const ushort* part3, __global int* out) {
    const int t = get_global_id(0);
    if (t >= nt) {
        return;
    }
    const uint4 v = vload4(t, node);
    if (any(v == (uint4)(0xFFFFFFFFu))) {
        out[t] = -1;
        return;
    }
    const double3 o = 0.25 * (convert_double3(vload3(v.s0, P)) + convert_double3(vload3(v.s1, P)) +
                              convert_double3(vload3(v.s2, P)) + convert_double3(vload3(v.s3, P)));
    const float3 c = convert_float3(o);
    int I[4], S[4];
    const int vv[4] = { (int)v.s0, (int)v.s1, (int)v.s2, (int)v.s3 };
    int ni = c_labels(vv[0], typ, lab, part, part3, I);
    for (int k = 1; k < 4 && ni > 0; ++k) {
        const int ns = c_labels(vv[k], typ, lab, part, part3, S);
        int m = 0;
        for (int x = 0; x < ni; ++x) {
            for (int y = 0; y < ns; ++y) {
                if (I[x] == S[y]) {
                    I[m++] = I[x];
                    break;
                }
            }
        }
        ni = m;
    }
    if (ni == 1) {   // most tets: no field lookup at all
        out[t] = I[0];
        return;
    }
    int sec;
    float mg;
    const int lc = v2m_label_of(d, L, bl_cnt, bl_lab, bl_slot, phi, gI, gTW, gm, voxmode, c.x, c.y, c.z, &sec, &mg);
    if (ni == 0) {
        out[t] = lc | (1 << 30);
        return;
    }
    int best = I[0];
    float pb = -1.0f;
    for (int x = 0; x < ni; ++x) {
        if (I[x] == lc) {
            best = lc;
            break;
        }
        const float w = v2m_phi_f(d, L, bl_cnt, bl_lab, bl_slot, phi, gI, gTW, gm, I[x], c.x, c.y, c.z);
        if (w > pb) {
            pb = w;
            best = I[x];
        }
    }
    out[t] = best;
}

inline int c_near0(V2mDims d, __global const int* bl_cnt, __global const ushort* bl_lab, float x, float y, float z) {
    const int i = min(d.nx - 1, max(0, (int)floor(x / d.vx + 0.5f))), j = min(d.ny - 1, max(0, (int)floor(y / d.vy + 0.5f))),
              k = min(d.nz - 1, max(0, (int)floor(z / d.vz + 0.5f)));
    const int b = v2m_brick_of(d, i, j, k);
    for (int e = 0; e < bl_cnt[b] && e < V2M_BL; ++e) {
        if (bl_lab[b * V2M_BL + e] == 0) {
            return 1;
        }
    }
    return 0;
}
#define C_NS(p, q, vmin) max(2, (int)ceil(4.0f * sqrt((q[0] - p[0]) * (q[0] - p[0]) + (q[1] - p[1]) * (q[1] - p[1]) + \
                                                      (q[2] - p[2]) * (q[2] - p[2])) / vmin))
// each edge x < y of the kept tets once, if a sample's brick knows label 0
#define C_MAXY 160
__kernel void c_edges(V2mDims d, __global const int* bl_cnt, __global const ushort* bl_lab, float vmin, int nv,
                      __global const uint* node, __global const int* vs, __global const int* vt, __global const float* P,
                      int cap, __global int* elist, __global int* ne) {
    const int x = get_global_id(0);
    if (x >= nv) {
        return;
    }
    int ys[C_MAXY], n = 0;
    const float p[3] = { P[3 * x], P[3 * x + 1], P[3 * x + 2] };
    for (int i = vs[x]; i < vs[x + 1]; ++i) {
        for (int k = 0; k < 4; ++k) {
            const int y = (int)node[4 * vt[i] + k];
            if (y <= x) {
                continue;
            }
            int j = 0;
            while (j < n && ys[j] != y) {
                ++j;
            }
            if (j < n) {
                continue;
            }
            if (n < C_MAXY) {   // (past it: tested again, the host drops the copies)
                ys[n++] = y;
            }
            const float q[3] = { P[3 * y], P[3 * y + 1], P[3 * y + 2] };
            const int ns = C_NS(p, q, vmin);
            for (int s = 1; s < ns; ++s) {
                const float tt = (float)s / ns;
                if (c_near0(d, bl_cnt, bl_lab, p[0] + tt * (q[0] - p[0]), p[1] + tt * (q[1] - p[1]), p[2] + tt * (q[2] - p[2]))) {
                    const int e = atomic_inc(ne);
                    if (e < cap) {
                        elist[2 * e] = x;
                        elist[2 * e + 1] = y;
                    }
                    break;
                }
            }
        }
    }
}
__kernel void c_eout(C_FIELD_ARGS, int voxmode, float vmin, int nlab, __global const float* h, int ne, __global const int* elist,
                     __global const float* P, int cap, __global int* bad, __global int* nbad) {
    const int e = get_global_id(0);
    if (e >= ne) {
        return;
    }
    const int x = elist[2 * e], y = elist[2 * e + 1];
    const float p[3] = { P[3 * x], P[3 * x + 1], P[3 * x + 2] }, q[3] = { P[3 * y], P[3 * y + 1], P[3 * y + 2] };
    const int ns = C_NS(p, q, vmin);
    const int hi = min(max((int)floor(p[0] / d.vx + 0.5f), 0), d.nx - 1), hj = min(max((int)floor(p[1] / d.vy + 0.5f), 0), d.ny - 1),
              hk = min(max((int)floor(p[2] / d.vz + 0.5f), 0), d.nz - 1);
    const float thr = 0.2f * h[hi + (size_t)d.nx * (hj + (size_t)d.ny * hk)] + 0.87f * vmin;
    for (int s = 1; s < ns; ++s) {
        const float tt = (float)s / ns;
        const float r[3] = { p[0] + tt * (q[0] - p[0]), p[1] + tt * (q[1] - p[1]), p[2] + tt * (q[2] - p[2]) };
        if (!c_near0(d, bl_cnt, bl_lab, r[0], r[1], r[2])) {
            continue;
        }
        int sec;
        float mg;
        if (v2m_label_of(d, L, bl_cnt, bl_lab, bl_slot, phi, gI, gTW, gm, voxmode, r[0], r[1], r[2], &sec, &mg) != 0) {
            continue;
        }
        // deep_outside
        if (v2m_label_at(L, d.nx, d.ny, d.nz, (int)floor(r[0] / d.vx + 0.5f), (int)floor(r[1] / d.vy + 0.5f),
                        (int)floor(r[2] / d.vz + 0.5f)) != 0) {
            continue;
        }
        int deep = 1;
        if (sec != V2M_NOLAB && sec != 0) {
            float yv[3];
            for (int l = 0; l < nlab && deep; ++l) {
                const int b = l == 0 ? sec : l;
                if (l > 0 && b == sec) {
                    continue;
                }
                const float d2 = v2m_vox_nearest(d, L, 0, b, V2M_NOLAB, r, 3, yv);
                deep = !(d2 >= 0.0f && d2 <= thr * thr);
            }
        }
        if (deep) {
            const int k = atomic_inc(nbad);
            if (k < cap) {
                bad[2 * k] = x;
                bad[2 * k + 1] = y;
            }
            return;
        }
    }
}
