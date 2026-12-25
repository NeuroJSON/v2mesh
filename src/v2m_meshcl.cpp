// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// v2m_meshcl.cpp -- see v2m_meshcl.h (kernels: opencl/v2m_mesh_kernels.cl,
// opencl/v2m_check_kernels.cl)

#include "v2m_meshcl.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>

#include "v2m_cl_host.h"
#include "v2m_cl_sources.h"
#include "v2m_grid.h"
#include "v2m_particles.h"

namespace tn {

namespace {

typedef std::chrono::steady_clock clk;
double since(clk::time_point a) {
    return std::chrono::duration<double, std::milli>(clk::now() - a).count();
}

int g_dev = -2;
bool g_failed = false;   // a call failed: the CPU until the next mcl_set_device

bool prof() {
    static const bool p = std::getenv("V2M_MCL_PROFILE") != nullptr;
    return p;
}

std::string cl_file(const char* name, const char* const* parts) {
    std::string s;

    if (const char* d = std::getenv("V2M_CL_DIR")) {
        std::ifstream f(std::string(d) + "/" + name);
        std::stringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

    for (; *parts; ++parts) {
        s += *parts;
    }

    return s;
}

struct K {
    cl_kernel k = nullptr;
    int na = 0;
    template <typename T>
    K& a(const T& v) {
        cl_check(clSetKernelArg(k, na++, sizeof(T), &v), "clSetKernelArg");
        return *this;
    }
    void run(cl_command_queue q, size_t n, size_t ls = 128) {
        const size_t gs = (n + ls - 1) / ls * ls;

        if (gs) {
            cl_check(clEnqueueNDRangeKernel(q, k, 1, nullptr, &gs, &ls, 0, nullptr, nullptr), "mesh kernel");
        }

        na = 0;
    }
};

// a program's kernels by name, and device buffers by name that only grow
struct Engine {
    ClCtx& ctx;
    cl_command_queue q;
    std::map<std::string, K> ker;
    std::map<std::string, std::pair<cl_mem, size_t>> bufs;
    explicit Engine(ClCtx& c) : ctx(c), q(c.queue()) {
        all().push_back(this);
    }
    static std::vector<Engine*>& all() {
        static std::vector<Engine*> v;
        return v;
    }
    void release() {
        for (auto& b : bufs)
            if (b.second.first) {
                clReleaseMemObject(b.second.first);
            }

        bufs.clear();
    }
    void build(const std::string& src, const char* opts, const std::vector<const char*>& names) {
        cl_program p = ctx.build(src, opts);

        for (const char* n : names) {
            cl_int e;
            ker[n].k = clCreateKernel(p, n, &e);
            cl_check(e, n);
        }
    }
    K& operator[](const char* n) {
        K& k = ker.at(n);
        k.na = 0;
        return k;
    }
    cl_mem buf(const char* n, size_t bytes) {
        std::pair<cl_mem, size_t>& b = bufs[n];

        if (b.second < bytes) {
            if (b.first) {
                clReleaseMemObject(b.first);
            }

            b = std::pair<cl_mem, size_t>(nullptr, 0);
            const size_t want = bytes + bytes / 16 + 64;
            b.first = ctx.alloc(want);
            b.second = want;
        }

        return b.first;
    }
    cl_mem up(const char* n, const void* p, size_t bytes) {
        cl_mem m = buf(n, std::max<size_t>(bytes, 4));

        if (bytes) {
            ctx.write(m, p, bytes);
        }

        return m;
    }
    template <typename T>
    void fill(cl_mem m, T v, size_t n) {
        if (n) {
            cl_check(clEnqueueFillBuffer(q, m, &v, sizeof v, 0, n * sizeof v, 0, nullptr, nullptr), "fill");
        }
    }
    int geti(cl_mem m) {
        int v;
        ctx.read(m, &v, 4);
        return v;
    }
    void scan(cl_mem in, cl_mem out, int m, int lev = 0) {
        const int nb = (m + 511) / 512;
        const std::string nm = "sum" + std::to_string(lev);
        cl_mem s = buf(nm.c_str(), static_cast<size_t>(nb) * 4);
        (*this)["m_scan_block"].a(in).a(out).a(m).a(s).run(q, static_cast<size_t>(nb) * 256, 256);

        if (nb > 1) {
            scan(s, s, nb, lev + 1);
            (*this)["m_scan_add"].a(out).a(m).a(s).run(q, static_cast<size_t>(m), 256);
        }
    }
    // vertex -> tets lists, each ascending; returns through dVs / dVt
    void csr(cl_mem dT, int nt, int nv, cl_mem keep, cl_mem& dVs, cl_mem& dVt) {
        cl_mem c = buf("cnt", (static_cast<size_t>(nv) + 1) * 4), cur = buf("cur", (static_cast<size_t>(nv) + 1) * 4);
        dVs = buf("vs", (static_cast<size_t>(nv) + 1) * 4);
        dVt = buf("vt", static_cast<size_t>(nt) * 16);
        const int masked = keep ? 1 : 0;
        cl_mem kp = keep ? keep : c;
        fill(c, 0, static_cast<size_t>(nv) + 1);
        (*this)["m_count"].a(dT).a(nt).a(masked).a(kp).a(c).run(q, nt);
        scan(c, dVs, nv + 1);
        cl_check(clEnqueueCopyBuffer(q, dVs, cur, 0, 0, (static_cast<size_t>(nv) + 1) * 4, 0, nullptr, nullptr), "copy");
        (*this)["m_fill"].a(dT).a(nt).a(masked).a(kp).a(cur).a(dVt).run(q, nt);
        (*this)["m_sortv"].a(dVs).a(nv).a(dVt).run(q, nv);
    }
    void lap(const char* what, clk::time_point& t) {
        if (prof()) {
            ctx.finish();
            std::fprintf(stderr, "[mcl]   %-12s %7.1f ms\n", what, since(t));
            t = clk::now();
        }
    }
};

Engine& mesh_engine() {
    static Engine* E = nullptr;

    if (!E) {
        const clk::time_point t0 = clk::now();
        Engine* e = new Engine(cl_shared_ctx(g_dev));
        e->build("#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n" +
        cl_file("v2m_mesh_kernels.cl", v2m_mesh_kernels_cl), "-cl-std=CL1.2", {
            "m_scan_block", "m_scan_add", "m_count", "m_fill", "m_sortv", "m_adj", "m_qual", "m_deg", "m_cand",
            "m_color", "m_commit", "m_move", "m_dirty"
        });
        E = e;

        if (prof()) {
            std::fprintf(stderr, "[mcl] mesh program %.0f ms\n", since(t0));
        }
    }

    return *E;
}

// the field program: one kind of field and trapping, as relax_cl's
Engine& check_engine(int gm, bool vox) {
    static std::map<int, Engine*> all;
    Engine*& E = all[(gm < 0 ? 0 : gm > 0 ? 2 : 1) * 2 + (vox ? 1 : 0)];

    if (!E) {
        const clk::time_point t0 = clk::now();
        Engine* e = new Engine(cl_shared_ctx(g_dev));
        e->build(std::string("#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n#pragma OPENCL FP_CONTRACT OFF\n#define V2M_SDF_ON(gm) ") +
                 (gm < 0 ? "1" : "0") + "\n#define V2M_GRAY_ON(gm) " + (gm > 0 ? "1" : "0") + "\n" +
                 (vox ? "" : "#define V2M_NO_VOXMODE\n") +
                 "#define V2M_NOINLINE __attribute__((noinline))\n#define V2M_G __global\n#define V2M_L __local\n" +
                 cl_file("v2m_grid_body.cl", v2m_grid_body_cl) + cl_file("v2m_sdf_body.cl", v2m_sdf_body_cl) +
                 cl_file("v2m_seed_body.cl", v2m_seed_body_cl) + cl_file("v2m_particle_body.cl", v2m_particle_body_cl) +
                 cl_file("v2m_check_kernels.cl", v2m_check_kernels_cl),
                 "-cl-fp32-correctly-rounded-divide-sqrt -cl-std=CL1.2", { "c_label", "c_edges", "c_eout" });
        E = e;

        if (prof()) {
            std::fprintf(stderr, "[mcl] check program %.0f ms\n", since(t0));
        }
    }

    return *E;
}

struct ClDims {
    int nx, ny, nz, nbx, nby, nbz;
    float vx, vy, vz;
};

// the field's buffers as kernel arguments (uploaded at each use: ~15 ms for 160 MB)
struct Field {
    cl_mem L, cnt, lab, slot, phi, gI, gTW;
    int gm;
    ClDims d;
    Field(Engine& E, const Grid& g) {
        const float z = 0.0f;
        const size_t nv = static_cast<size_t>(g.nx) * g.ny * g.nz;
        L = E.up("L", g.L->data(), nv * 2);
        cnt = E.up("blcnt", g.bl_cnt.data(), g.bl_cnt.size() * 4);
        lab = E.up("bllab", g.bl_lab.data(), g.bl_lab.size() * 2);
        slot = E.up("blslot", g.bl_slot.data(), g.bl_slot.size() * 4);
        phi = E.up("phi", g.phi.data(), g.phi.size() * 4);
        gI = g.gm > 0 ? E.up("gI", g.gI, nv * 4) : E.up("gI", &z, 4);
        gTW = E.up("gTW", g.gTW.data(), g.gTW.size() * 4);
        gm = g.gm;
        d = { g.nx, g.ny, g.nz, g.nbx, g.nby, g.nbz, g.vs[0], g.vs[1], g.vs[2] };
    }
    K& args(K& k) const {
        return k.a(L).a(cnt).a(lab).a(slot).a(phi).a(gI).a(gTW).a(gm).a(d);
    }
};

// any OpenCL failure: the CPU from here on
template <class F>
bool guarded(const char* what, const F& f) {
    try {
        return f();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "v2mesh: %s on the device failed (%s); on the CPU\n", what, e.what());
        g_failed = true;
        return false;
    }
}

}  // namespace

void mcl_set_device(int device) {
    g_dev = device;
    g_failed = false;
}

bool mcl_on(int what) {
    static const int m = std::getenv("V2M_GPU_MESH") ? std::atoi(std::getenv("V2M_GPU_MESH")) : MCL_SMOOTH + MCL_ADJ + MCL_CHECK;
    return g_dev > -2 && !g_failed && (m & what) != 0;
}

void mcl_release() {
    for (Engine* e : Engine::all()) {
        e->release();
    }
}

bool mcl_smooth(std::vector<double>& P, const std::vector<int>& tets, const std::vector<char>& fixed, double vcap, int passes,
                std::vector<double>& qual, std::vector<unsigned char>& failed, std::vector<uint64_t>& sig, int& moved) {
    return guarded("smoothing", [&]() {
        Engine& E = mesh_engine();
        cl_command_queue q = E.q;
        const int nv = static_cast<int>(P.size() / 3), nt = static_cast<int>(tets.size() / 4);
        const size_t sv = nv, st = nt;
        const clk::time_point t0 = clk::now();
        clk::time_point tl = t0;
        cl_mem dT = E.up("tets", tets.data(), st * 16), dP = E.up("P", P.data(), sv * 24), dF = E.up("fixed", fixed.data(), sv),
               dFl = E.up("failed", failed.data(), sv), dS = E.up("sig", sig.data(), sv * 8);
        cl_mem dQ = E.buf("q", st * 8), dD = E.buf("dirty", sv), dM = E.buf("moved", sv), dC = E.buf("col", sv * 4),
               dLi = E.buf("list", sv * 4), dNc = E.buf("ncol", sv * 4), dLc = E.buf("lcol", sv * 4), dO = E.buf("order", sv * 4),
               dN = E.buf("counter", 4), dVs, dVt;
        E.lap("upload", tl);
        E.fill(dD, static_cast<cl_uchar>(1), sv);
        E.fill(dM, static_cast<cl_uchar>(0), sv);
        E.csr(dT, nt, nv, nullptr, dVs, dVt);
        E.lap("v2t", tl);
        std::vector<int> list, lcol, order, first;
        moved = 0;

        E["m_qual"].a(dT).a(nt).a(dP).a(dQ).run(q, nt, 64);
        E.lap("quality", tl);

        for (int pass = 0; pass < passes; ++pass) {
            E.fill(dN, 0, 1);
            E["m_cand"].a(nv).a(dT).a(dVs).a(dVt).a(dP).a(dQ).a(dF).a(dD).a(dFl).a(dS).a(dC).a(dLi).a(dN).run(q, nv, 64);
            const int nc = E.geti(dN);
            E.lap("candidates", tl);

            if (nc == 0) {
                break;
            }

            for (int left = nc; left > 0;) {
                E.fill(dN, 0, 1);
                E["m_color"].a(nc).a(dLi).a(dT).a(dVs).a(dVt).a(dC).a(dNc).run(q, nc, 64);
                E["m_commit"].a(nc).a(dLi).a(dNc).a(dC).a(dLc).a(dN).run(q, nc, 64);
                const int l = E.geti(dN);

                if (l == left) {
                    throw std::runtime_error("colouring stalled");
                }

                left = l;
            }

            list.resize(nc);
            lcol.resize(nc);
            order.resize(nc);
            E.ctx.read(dLi, list.data(), static_cast<size_t>(nc) * 4);
            E.ctx.read(dLc, lcol.data(), static_cast<size_t>(nc) * 4);
            first.assign(static_cast<size_t>(*std::max_element(lcol.begin(), lcol.end())) + 2, 0);

            for (int c : lcol) {
                ++first[c + 1];
            }

            for (size_t c = 1; c < first.size(); ++c) {
                first[c] += first[c - 1];
            }

            std::vector<int> at(first);

            for (int i = 0; i < nc; ++i) {
                order[at[lcol[i]]++] = list[i];
            }

            E.ctx.write(dO, order.data(), static_cast<size_t>(nc) * 4);
            E.lap("colouring", tl);
            E.fill(dN, 0, 1);

            for (size_t c = 0; c + 1 < first.size(); ++c) {
                const int off = first[c], n = first[c + 1] - off;
                E["m_move"].a(off).a(n).a(dO).a(dT).a(dVs).a(dVt).a(dP).a(dQ).a(vcap).a(dM).a(dFl).a(dS).a(dN).run(q, n, 32);
            }

            const int nm = E.geti(dN);
            E.lap("moves", tl);
            moved += nm;
            E.fill(dD, static_cast<cl_uchar>(0), sv);
            E["m_dirty"].a(nc).a(dLi).a(dT).a(dVs).a(dVt).a(dM).a(dD).run(q, nc, 64);
            E.lap("dirty", tl);

            if (prof()) {
                std::fprintf(stderr, "[mcl] smooth pass %d: %d candidates, %zu colours, %d moved\n", pass, nc, first.size() - 1, nm);
            }

            if (nm == 0) {
                break;
            }
        }

        E["m_deg"].a(nt).a(dQ).run(q, nt, 64);
        E.ctx.read(dP, P.data(), sv * 24);   // first: once it is in, the caller only has to drop the rest
        qual.resize(st);
        E.ctx.read(dQ, qual.data(), st * 8);
        E.ctx.read(dFl, failed.data(), sv);
        E.ctx.read(dS, sig.data(), sv * 8);
        E.lap("download", tl);

        if (prof()) {
            std::fprintf(stderr, "[mcl] smooth %.1f ms\n", since(t0));
        }

        return true;
    });
}

bool mcl_adjacency(const std::vector<int>& tets, int64_t nv, std::vector<int>& neigh) {
    return guarded("adjacency", [&]() {
        Engine& E = mesh_engine();
        const clk::time_point t0 = clk::now();
        clk::time_point tl = t0;
        const int nt = static_cast<int>(tets.size() / 4);
        cl_mem dT = E.up("tets", tets.data(), static_cast<size_t>(nt) * 16), dNb = E.buf("neigh", static_cast<size_t>(nt) * 16), dVs, dVt;
        E.lap("upload", tl);
        E.csr(dT, nt, static_cast<int>(nv), nullptr, dVs, dVt);
        E.lap("v2t", tl);
        E["m_adj"].a(dT).a(nt).a(dVs).a(dVt).a(dNb).run(E.q, nt, 64);
        E.lap("match", tl);
        neigh.resize(static_cast<size_t>(nt) * 4);
        E.ctx.read(dNb, neigh.data(), static_cast<size_t>(nt) * 16);
        E.lap("download", tl);

        if (prof()) {
            std::fprintf(stderr, "[mcl] adjacency %.1f ms\n", since(t0));
        }

        return true;
    });
}

bool mcl_labels(const Grid& g, const Nodes& nd, bool voxel_mode, const uint32_t* node, int64_t nt64, std::vector<int>& out) {
    if (!g.feat.empty()) {
        return false;   // (shape input: several samples per tet, on the CPU)
    }

    return guarded("labelling", [&]() {
        Engine& E = check_engine(g.gm, voxel_mode);
        const clk::time_point t0 = clk::now();
        clk::time_point tl = t0;
        const int nt = static_cast<int>(nt64), vm = voxel_mode ? 1 : 0;
        const size_t st = nt;
        const Field F(E, g);
        const uint16_t z = 0;
        cl_mem dN = E.up("node", node, st * 16), dP = E.up("P", nd.P.data(), nd.P.size() * 4), dTy = E.up("typ", nd.typ.data(), nd.typ.size()),
               dL = E.up("nlab", nd.lab.data(), nd.lab.size() * 2), dPa = E.up("part", nd.part.data(), nd.part.size() * 2),
               dP3 = nd.part3.empty() ? E.up("part3", &z, 2) : E.up("part3", nd.part3.data(), nd.part3.size() * 2),
               dO = E.buf("out", st * 4);
        E.lap("upload", tl);
        F.args(E["c_label"]).a(vm).a(nt).a(dN).a(dP).a(dTy).a(dL).a(dPa).a(dP3).a(dO).run(E.q, st, 64);
        E.lap("label", tl);
        out.resize(st);
        E.ctx.read(dO, out.data(), st * 4);
        E.lap("download", tl);

        if (prof()) {
            std::fprintf(stderr, "[mcl] labels %.1f ms\n", since(t0));
        }

        return true;
    });
}

bool mcl_bad_edges(const Grid& g, const Nodes& nd, bool voxel_mode, const uint32_t* node, const std::vector<int>& kept,
                   std::vector<std::pair<int, int>>& bad) {
    return guarded("edge checks", [&]() {
        Engine& M = mesh_engine();
        Engine& E = check_engine(g.gm, voxel_mode);
        const clk::time_point t0 = clk::now();
        clk::time_point tl = t0;
        const int nt = static_cast<int>(kept.size()), n = static_cast<int>(nd.size()), vm = voxel_mode ? 1 : 0;
        const size_t st = nt;
        const float vmin = std::min(g.vs[0], std::min(g.vs[1], g.vs[2]));
        const Field F(E, g);
        cl_mem dN = E.up("node", node, st * 16), dK = E.up("kept", kept.data(), st * 4), dP = E.up("P", nd.P.data(), nd.P.size() * 4),
               dH = E.up("h", g.h.data(), g.h.size() * 4), dVs, dVt;
        E.lap("upload", tl);
        M.csr(dN, nt, n, dK, dVs, dVt);
        E.lap("v2t", tl);
        const int cap = 8 * n, bcap = 1 << 22;
        cl_mem dE = E.buf("edges", static_cast<size_t>(cap) * 8), dB = E.buf("bad", static_cast<size_t>(bcap) * 8), dC = E.buf("counter", 4);
        E.fill(dC, 0, 1);
        E["c_edges"].a(F.d).a(F.cnt).a(F.lab).a(vmin).a(n).a(dN).a(dVs).a(dVt).a(dP).a(cap).a(dE).a(dC).run(E.q, n, 64);
        const int ne = E.geti(dC);
        E.lap("edges", tl);

        if (ne > cap) {
            return false;
        }

        E.fill(dC, 0, 1);
        F.args(E["c_eout"]).a(vm).a(vmin).a(g.nlab).a(dH).a(ne).a(dE).a(dP).a(bcap).a(dB).a(dC).run(E.q, ne, 64);
        const int nb = E.geti(dC);
        E.lap("edges-out", tl);

        if (nb > bcap) {
            return false;
        }

        std::vector<int> r(static_cast<size_t>(nb) * 2);

        if (nb) {
            E.ctx.read(dB, r.data(), r.size() * 4);
        }

        bad.clear();

        for (int i = 0; i < nb; ++i) {
            bad.emplace_back(r[2 * i], r[2 * i + 1]);
        }

        std::sort(bad.begin(), bad.end());
        bad.erase(std::unique(bad.begin(), bad.end()), bad.end());

        if (prof()) {
            std::fprintf(stderr, "[mcl] edge checks %.1f ms (%d edges near label 0, %zu bad)\n", since(t0), ne, bad.size());
        }

        return true;
    });
}

}  // namespace tn
