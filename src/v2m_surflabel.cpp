// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// v2m_surflabel.cpp -- see v2m_surflabel.h.

#include "v2m_surflabel.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "v2m_cdt.h"
#include "v2m_modes.h"

namespace tn {

std::vector<int> solve_cell_labels(int ncells, const std::vector<int>& side, const std::vector<std::vector<int>>& labels,
                                   const std::vector<double>& vol, const SurfLabelOptions& o, SurfLabelStats& st) {
    const size_t nf = labels.size();
    std::vector<int> lab(static_cast<size_t>(std::max(ncells, 1)), -1);
    lab[0] = 0;
    bool any = false;

    for (const auto& L : labels) {
        any = any || !L.empty();
    }

    auto cvol = [&](int c) {
        return static_cast<size_t>(c) < vol.size() ? vol[static_cast<size_t>(c)] : 0.0;
    };

    if (!any) {
        // unlabelled: the depth of each cell (surfaces crossed from the exterior)
        std::vector<int> depth(lab.size(), -1);
        std::vector<std::vector<int>> nb(lab.size());

        for (size_t f = 0; f < nf; ++f) {
            const int a = side[2 * f], b = side[2 * f + 1];

            if (a >= 0 && b >= 0 && a != b) {
                nb[static_cast<size_t>(a)].push_back(b);
                nb[static_cast<size_t>(b)].push_back(a);
            }
        }

        std::vector<int> q(1, 0);
        depth[0] = 0;

        for (size_t h = 0; h < q.size(); ++h)
            for (int c : nb[static_cast<size_t>(q[h])])
                if (depth[static_cast<size_t>(c)] < 0) {
                    depth[static_cast<size_t>(c)] = depth[static_cast<size_t>(q[h])] + 1;
                    q.push_back(c);
                }

        for (auto& d : depth)
            if (d < 0) {
                d = 1;
            }

        // the winding number of each cell, if the faces' orientation gives one:
        // crossing a face against its normal (positive -> negative side) enters
        // one more surface. Outward shells -- nested, or touching themselves --
        // agree everywhere: the cells they wind 0 times are exterior (pockets,
        // cavities), and the winding is the depth. Where the counts disagree
        // around a cell (sheets between regions, oriented from one to the
        // other), the orientation says nothing: every cell is a region.
        std::vector<int> w(lab.size(), INT32_MIN);
        bool consistent = true;
        {
            std::vector<std::vector<std::pair<int, int>>> wn(lab.size());   // (neighbour, its winding - mine)

            for (size_t f = 0; f < nf; ++f) {
                const int a = side[2 * f], b = side[2 * f + 1];   // a: negative side (inside), b: positive

                if (a >= 0 && b >= 0 && a != b) {
                    wn[static_cast<size_t>(b)].push_back(std::make_pair(a, 1));
                    wn[static_cast<size_t>(a)].push_back(std::make_pair(b, -1));
                }
            }

            std::vector<int> qq(1, 0);
            w[0] = 0;

            for (size_t h = 0; h < qq.size() && consistent; ++h) {
                const int c = qq[h];

                for (const auto& e : wn[static_cast<size_t>(c)]) {
                    const int want = w[static_cast<size_t>(c)] + e.second;

                    if (w[static_cast<size_t>(e.first)] == INT32_MIN) {
                        w[static_cast<size_t>(e.first)] = want;
                        qq.push_back(e.first);
                    } else if (w[static_cast<size_t>(e.first)] != want) {
                        consistent = false;
                        break;
                    }
                }
            }

            int lo = 0, hi = 0;

            for (size_t c = 1; c < w.size(); ++c) {
                if (w[c] == INT32_MIN) {
                    consistent = false;
                } else {
                    lo = std::min(lo, w[c]);
                    hi = std::max(hi, w[c]);
                }
            }

            if (lo < 0 && hi > 0) {
                consistent = false;   // wound both ways
            }

            if (consistent && hi == 0 && lo == 0) {
                consistent = false;
            }

            if (consistent && lo < 0)   // oriented inward throughout
                for (auto& x : w) {
                    x = -x;
                }
        }

        if (consistent) {
            for (size_t c = 1; c < lab.size(); ++c) {
                depth[c] = w[c];
            }
        }

        if (o.auto_labels == "depth") {
            for (size_t c = 1; c < lab.size(); ++c) {
                lab[c] = depth[c];
            }
        } else {
            std::vector<int> order;

            for (int c = 1; c < ncells; ++c)
                if (depth[static_cast<size_t>(c)] > 0) {
                    order.push_back(c);
                } else {
                    lab[static_cast<size_t>(c)] = 0;   // wound 0 times: a pocket of the exterior
                }

            std::sort(order.begin(), order.end(), [&](int a, int b) {
                if (depth[static_cast<size_t>(a)] != depth[static_cast<size_t>(b)]) {
                    return depth[static_cast<size_t>(a)] < depth[static_cast<size_t>(b)];
                }

                return cvol(a) != cvol(b) ? cvol(a) > cvol(b) : a < b;
            });

            for (size_t k = 0; k < order.size(); ++k) {
                lab[static_cast<size_t>(order[k])] = static_cast<int>(k) + 1;
            }
        }

        for (size_t c = 1; c < lab.size(); ++c) {
            st.unresolved += lab[c] == 0;
        }

        st.oriented = consistent;
        return lab;
    }

    // labelled: outward from the exterior, a layer of cells at a time (so no cell
    // is decided by the order the faces come in)
    std::vector<char> unl(lab.size(), 0), notl(lab.size(), 0);

    for (;;) {
        for (;;) {
            std::vector<std::map<int, int>> votes(lab.size());

            for (size_t f = 0; f < nf; ++f) {
                const int a = side[2 * f], b = side[2 * f + 1];

                if (a < 0 || b < 0 || a == b) {
                    continue;
                }

                for (int s = 0; s < 2; ++s) {
                    const int x = s ? b : a, y = s ? a : b;

                    if (lab[static_cast<size_t>(x)] < 0 || lab[static_cast<size_t>(y)] >= 0) {
                        continue;
                    }

                    const std::vector<int>& L = labels[f];
                    bool gave = false;

                    for (int l : L)
                        if (l != lab[static_cast<size_t>(x)]) {
                            ++votes[static_cast<size_t>(y)][l];
                            gave = true;
                        }

                    if (!gave) {
                        (L.empty() ? unl : notl)[static_cast<size_t>(y)] = 1;
                    }
                }
            }

            bool any_new = false;

            for (size_t c = 0; c < lab.size(); ++c) {
                if (votes[c].empty()) {
                    continue;
                }

                int best = -1, bn = -1;

                for (const auto& kv : votes[c])
                    if (kv.second > bn) {   // (ties: the lower label; std::map is ordered)
                        bn = kv.second;
                        best = kv.first;
                    }

                st.conflicts += votes[c].size() > 1;
                lab[c] = best;
                any_new = true;
            }

            if (!any_new) {
                break;
            }
        }

        // cells reached only across their neighbour's own label: cavities (0);
        // they may lead on to more cells
        bool cav = false;

        for (size_t c = 1; c < lab.size(); ++c)
            if (lab[c] < 0 && notl[c] && !unl[c]) {
                lab[c] = 0;
                ++st.unresolved;
                cav = true;
            }

        if (!cav) {
            break;
        }
    }

    // what no label reached (unlabelled faces among labelled ones): regions of
    // their own, after the labels given, largest first
    int top = 0;

    for (int l : lab) {
        top = std::max(top, l);
    }

    std::vector<int> rest;

    for (int c = 1; c < ncells; ++c)
        if (lab[static_cast<size_t>(c)] < 0) {
            rest.push_back(c);
        }

    std::sort(rest.begin(), rest.end(), [&](int a, int b) {
        return cvol(a) != cvol(b) ? cvol(a) > cvol(b) : a < b;
    });

    for (int c : rest) {
        lab[static_cast<size_t>(c)] = ++top;
    }

    return lab;
}

namespace {

double extent_of(const std::vector<double>& X) {
    double ext = 0;

    for (int a = 0; a < 3; ++a) {
        double lo = 1e300, hi = -1e300;

        for (size_t v = 0; v < X.size() / 3; ++v) {
            lo = std::min(lo, X[3 * v + a]);
            hi = std::max(hi, X[3 * v + a]);
        }

        ext = std::max(ext, hi - lo);
    }

    return ext;
}

// nodes closer than tol -> one (the first); returns the map
std::vector<int32_t> weld_nodes(const std::vector<double>& X, double tol, size_t& welded) {
    const size_t nv = X.size() / 3;
    std::vector<int32_t> rep(nv);
    std::unordered_map<int64_t, std::vector<int32_t>> grid;
    auto key = [&](double x, double y, double z, int dx, int dy, int dz) {
        const int64_t i = static_cast<int64_t>(std::floor(x / tol)) + dx, j = static_cast<int64_t>(std::floor(y / tol)) + dy,
                      k = static_cast<int64_t>(std::floor(z / tol)) + dz;
        return (i * 73856093LL) ^ (j * 19349663LL) ^ (k * 83492791LL);
    };
    welded = 0;

    for (size_t v = 0; v < nv; ++v) {
        const double x = X[3 * v], y = X[3 * v + 1], z = X[3 * v + 2];
        int32_t r = -1;

        for (int dz = -1; dz <= 1 && r < 0; ++dz)
            for (int dy = -1; dy <= 1 && r < 0; ++dy)
                for (int dx = -1; dx <= 1 && r < 0; ++dx) {
                    auto it = grid.find(key(x, y, z, dx, dy, dz));

                    if (it == grid.end()) {
                        continue;
                    }

                    for (int32_t u : it->second) {
                        const double ex = X[3 * static_cast<size_t>(u)] - x, ey = X[3 * static_cast<size_t>(u) + 1] - y,
                                     ez = X[3 * static_cast<size_t>(u) + 2] - z;

                        if (ex * ex + ey * ey + ez * ez <= tol * tol) {
                            r = u;
                            break;
                        }
                    }
                }

        if (r < 0) {
            rep[v] = static_cast<int32_t>(v);
            grid[key(x, y, z, 0, 0, 0)].push_back(static_cast<int32_t>(v));
        } else {
            rep[v] = r;
            ++welded;
        }
    }

    return rep;
}

typedef std::unordered_set<uint64_t> EdgeSet;

uint64_t edge_key(int32_t a, int32_t b) {
    const uint64_t x = static_cast<uint32_t>(std::min(a, b)), y = static_cast<uint32_t>(std::max(a, b));
    return (x << 32) | y;
}

// a polygon (nodes p, closed) -> the triangulation of least area (a dynamic program
// over its chords, O(n^3)); of equal ones, as in a plane, that of the shortest edges.
// Chords that are edges of the surface already (edge) only if nothing else is left
void least_area(const std::vector<double>& X, const std::vector<int32_t>& p, const EdgeSet& edge, std::vector<std::array<int32_t, 3>>& out) {
    const size_t n = p.size();

    if (n < 3) {
        return;
    }

    auto cost = [&](size_t i, size_t j, size_t k) {
        const double* a = &X[3 * static_cast<size_t>(p[i])], *b = &X[3 * static_cast<size_t>(p[j])], *c = &X[3 * static_cast<size_t>(p[k])];
        const double u[3] = { b[0] - a[0], b[1] - a[1], b[2] - a[2] }, v[3] = { c[0] - a[0], c[1] - a[1], c[2] - a[2] };
        const double w[3] = { c[0] - b[0], c[1] - b[1], c[2] - b[2] };
        const double x = u[1] * v[2] - u[2] * v[1], y = u[2] * v[0] - u[0] * v[2], z = u[0] * v[1] - u[1] * v[0];
        const double e2 = u[0] * u[0] + u[1] * u[1] + u[2] * u[2] + v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
        return 0.5 * std::sqrt(x * x + y * y + z * z) + 1e-5 * e2;
    };
    double taken = 1.0;   // more than any triangulation without such a chord

    for (size_t i = 1; i + 1 < n; ++i) {
        taken += cost(0, i, i + 1);
    }

    std::vector<double> best(n * n, 0.0);
    std::vector<int32_t> via(n * n, -1);

    for (size_t len = 2; len < n; ++len)
        for (size_t i = 0; i + len < n; ++i) {
            const size_t k = i + len;
            double b = 1e300;
            size_t at = i + 1;

            for (size_t j = i + 1; j < k; ++j) {
                const double c = best[i * n + j] + best[j * n + k] + cost(i, j, k);

                if (c < b) {
                    b = c;
                    at = j;
                }
            }

            if (len + 1 < n && edge.count(edge_key(p[i], p[k]))) {
                b += taken;
            }

            best[i * n + k] = b;
            via[i * n + k] = static_cast<int32_t>(at);
        }

    std::vector<std::pair<size_t, size_t>> todo(1, std::make_pair(static_cast<size_t>(0), n - 1));

    while (!todo.empty()) {
        const size_t i = todo.back().first, k = todo.back().second;
        todo.pop_back();

        if (k - i < 2) {
            continue;
        }

        const size_t j = static_cast<size_t>(via[i * n + k]);
        out.push_back({ { p[i], p[j], p[k] } });
        todo.emplace_back(i, j);
        todo.emplace_back(j, k);
    }
}

// a rim of any length: a long one by runs of its nodes, each closed by its chord,
// then the polygon of the chords
void cap_rim(const std::vector<double>& X, const std::vector<int32_t>& p, const EdgeSet& edge, std::vector<std::array<int32_t, 3>>& out) {
    const size_t n = p.size(), most = 300;

    if (n <= most) {
        least_area(X, p, edge, out);
        return;
    }

    const size_t run = (n + most - 1) / most;
    std::vector<int32_t> coarse;

    for (size_t i = 0; i < n; i += run) {
        std::vector<int32_t> q;

        for (size_t k = i; k <= std::min(i + run, n); ++k) {
            q.push_back(p[k % n]);
        }

        coarse.push_back(p[i]);
        least_area(X, q, edge, out);
    }

    cap_rim(X, coarse, edge, out);
}

}  // namespace

bool close_holes(Mesh& m, SurfLabelStats& st) {
    const size_t nf = m.tris.size() / 3;
    const bool labelled = m.tri_labels.size() == 2 * nf && nf > 0;
    st.holes = st.rim_edges = 0;
    st.hole_size = 0;

    if (nf == 0) {
        return false;
    }

    size_t welded = 0;
    std::vector<double>& X = m.nodes;
    std::vector<int32_t> rep = weld_nodes(X, 1e-7 * std::max(extent_of(X), 1e-300), welded);
    struct Rim {
        int32_t a, b;   // as its face has it: a -> b
        size_t face;
    };
    // the edges on one face only (a face given twice, once per region, is one), in
    // the order of the faces
    auto rims = [&]() {
        std::map<std::array<int32_t, 3>, char> seen;
        std::unordered_map<uint64_t, int> count;
        std::vector<Rim> e, r;

        for (size_t f = 0; f < nf; ++f) {
            const std::array<int32_t, 3> t = { { rep[static_cast<size_t>(m.tris[3 * f])], rep[static_cast<size_t>(m.tris[3 * f + 1])],
                                                 rep[static_cast<size_t>(m.tris[3 * f + 2])] } };
            std::array<int32_t, 3> s = t;
            std::sort(s.begin(), s.end());

            if (s[0] == s[1] || s[1] == s[2] || !seen.emplace(s, 1).second) {
                continue;
            }

            for (int k = 0; k < 3; ++k) {
                e.push_back({ t[k], t[(k + 1) % 3], f });
                ++count[edge_key(t[k], t[(k + 1) % 3])];
            }
        }

        for (const Rim& x : e)
            if (count[edge_key(x.a, x.b)] == 1) {
                r.push_back(x);
            }

        return r;
    };
    std::vector<Rim> rim = rims();

    if (rim.empty()) {
        return false;
    }

    // cracks: rim nodes much closer to each other than the rim's edges are long
    {
        std::map<int32_t, double> len;   // each rim node's shortest rim edge
        double longest = 0;

        for (const Rim& x : rim) {
            double d2 = 0;

            for (int k = 0; k < 3; ++k) {
                const double d = X[3 * static_cast<size_t>(x.a) + k] - X[3 * static_cast<size_t>(x.b) + k];
                d2 += d * d;
            }

            const double l = std::sqrt(d2);
            longest = std::max(longest, l);

            for (int32_t v : {
                        x.a, x.b
                    }) {
                const auto it = len.emplace(v, l).first;
                it->second = std::min(it->second, l);
            }
        }

        std::vector<std::pair<double, int32_t>> byx;   // sorted along x: the near ones are neighbours

        for (const auto& kv : len) {
            byx.emplace_back(X[3 * static_cast<size_t>(kv.first)], kv.first);
        }

        std::sort(byx.begin(), byx.end());
        std::map<int32_t, int32_t> to;

        for (size_t i = 0; i < byx.size(); ++i) {
            const int32_t v = byx[i].second;

            if (to.count(v)) {
                continue;
            }

            for (size_t j = i + 1; j < byx.size() && byx[j].first - byx[i].first <= 0.05 * longest; ++j) {
                const int32_t u = byx[j].second;
                const double tol = 0.05 * std::min(len[u], len[v]);
                double d2 = 0;

                for (int k = 0; k < 3; ++k) {
                    const double d = X[3 * static_cast<size_t>(u) + k] - X[3 * static_cast<size_t>(v) + k];
                    d2 += d * d;
                }

                if (d2 <= tol * tol && !to.count(u)) {
                    to[u] = v;
                }
            }
        }

        if (!to.empty()) {
            for (int32_t& r : rep) {
                const auto it = to.find(r);

                if (it != to.end()) {
                    r = it->second;
                }
            }

            rim = rims();
        }
    }

    // the rims as arcs between the nodes where they meet or end (not two rim edges),
    // or whole loops
    std::map<int32_t, std::vector<size_t>> at;

    for (size_t i = 0; i < rim.size(); ++i) {
        at[rim[i].a].push_back(i);
        at[rim[i].b].push_back(i);
    }

    EdgeSet edge;

    for (size_t f = 0; f < nf; ++f)
        for (int k = 0; k < 3; ++k) {
            edge.insert(edge_key(rep[static_cast<size_t>(m.tris[3 * f + k])], rep[static_cast<size_t>(m.tris[3 * f + (k + 1) % 3])]));
        }

    std::vector<char> used(rim.size(), 0);
    std::vector<std::array<int32_t, 3>> caps;
    std::vector<std::array<int32_t, 2>> cap_label;
    struct Arc {
        std::vector<int32_t> p;     // its nodes (a loop: the first not repeated)
        bool loop, forward;         // forward: as the faces along it have its edges
        double length;
        std::array<int32_t, 2> label;
    };
    auto trace = [&](int32_t start, size_t e0) {
        Arc r;
        r.p.assign(1, start);
        r.length = 0;
        r.label = { { 0, 0 } };
        std::map<std::array<int32_t, 2>, size_t> votes;
        size_t e = e0, along = 0, edges = 0, most = 0;
        int32_t v = start;

        for (;;) {
            used[e] = 1;
            along += rim[e].a == v;
            ++edges;

            if (labelled) {
                ++votes[ { { m.tri_labels[2 * rim[e].face], m.tri_labels[2 * rim[e].face + 1] } }];
            }

            const int32_t u = rim[e].a == v ? rim[e].b : rim[e].a;
            double d2 = 0;

            for (int k = 0; k < 3; ++k) {
                const double d = X[3 * static_cast<size_t>(u) + k] - X[3 * static_cast<size_t>(v) + k];
                d2 += d * d;
            }

            r.length += std::sqrt(d2);
            v = u;
            const std::vector<size_t>& nb = at[v];

            if (v == start || nb.size() != 2) {
                break;
            }

            r.p.push_back(v);
            e = nb[0] == e ? nb[1] : nb[0];
        }

        r.loop = v == start;

        if (!r.loop) {
            r.p.push_back(v);
        }

        r.forward = 2 * along > edges;

        for (const auto& kv : votes)
            if (kv.second > most) {
                most = kv.second;
                r.label = kv.first;
            }

        return r;
    };
    // arc r capped, its ends joined by the nodes of `back` (from its last to its first)
    auto cap = [&](const Arc & r, const std::vector<int32_t>& back) {
        std::vector<int32_t> p(r.p);
        p.insert(p.end(), back.begin(), back.end());

        if (r.forward) {   // against the faces around it
            std::reverse(p.begin(), p.end());
        }

        cap_rim(X, p, edge, caps);
        cap_label.resize(caps.size(), r.label);
    };
    std::map<int32_t, int32_t> root;   // the rims that hang together: one hole
    std::function<int32_t(int32_t)> find = [&](int32_t v) {
        const auto it = root.emplace(v, v).first;
        return it->second == v ? v : it->second = find(it->second);
    };

    for (const Rim& x : rim) {
        root[find(x.a)] = find(x.b);
    }

    std::map<int32_t, std::array<double, 6>> box;   // each hole's rim

    for (const auto& kv : at) {
        std::array<double, 6>& b = box.emplace(find(kv.first), std::array<double, 6> { { 1e300, 1e300, 1e300, -1e300, -1e300, -1e300 } }).first->second;

        for (size_t k = 0; k < 3; ++k) {
            const double x = X[3 * static_cast<size_t>(kv.first) + k];
            b[k] = std::min(b[k], x);
            b[k + 3] = std::max(b[k + 3], x);
            st.hole_size = std::max(st.hole_size, b[k + 3] - b[k]);
        }
    }

    st.holes = box.size();

    st.rim_edges = rim.size();

    std::map<int32_t, std::vector<Arc>> arcs;   // by hole

    for (const auto& kv : at)
        if (kv.second.size() != 2)
            for (size_t e : kv.second)
                if (!used[e]) {
                    const Arc r = trace(kv.first, e);

                    if (r.loop) {
                        cap(r, std::vector<int32_t>());
                    } else {
                        arcs[find(kv.first)].push_back(r);
                    }
                }

    for (size_t e = 0; e < rim.size(); ++e)
        if (!used[e]) {
            cap(trace(rim[e].a, e), std::vector<int32_t>());
        }

    // a hole whose rims meet, as one through the interface of two regions: between two
    // meeting points the shortest arc (the interface's rim) ends the caps of the others;
    // with more meeting points, every cap ends in one new node amid them
    for (const auto& kv : arcs) {
        const std::vector<Arc>& A = kv.second;
        std::map<int32_t, char> ends;
        size_t base = 0;

        for (size_t i = 0; i < A.size(); ++i) {
            ends[A[i].p.front()] = ends[A[i].p.back()] = 1;
            base = A[i].length < A[base].length ? i : base;
        }

        if (ends.size() == 2 && A.size() > 1) {
            for (size_t i = 0; i < A.size(); ++i)
                if (i != base) {
                    std::vector<int32_t> back(A[base].p.begin() + 1, A[base].p.end() - 1);

                    if (A[base].p.front() == A[i].p.front()) {
                        std::reverse(back.begin(), back.end());
                    }

                    cap(A[i], back);
                }

            continue;
        }

        double c[3] = { 0, 0, 0 };

        for (const auto& v : ends)
            for (int k = 0; k < 3; ++k) {
                c[k] += X[3 * static_cast<size_t>(v.first) + k] / static_cast<double>(ends.size());
            }

        const std::vector<int32_t> amid(1, static_cast<int32_t>(X.size() / 3));
        X.insert(X.end(), c, c + 3);

        for (const Arc& r : A) {
            cap(r, amid);
        }
    }

    // the welded faces and the caps; a face alone, capped by itself, encloses nothing
    std::map<std::array<int32_t, 3>, char> alone;

    for (std::array<int32_t, 3> t : caps) {
        std::sort(t.begin(), t.end());
        alone[t] = 0;
    }

    std::vector<int32_t> tris, lab;

    for (size_t f = 0; f < nf; ++f) {
        const int32_t a = rep[static_cast<size_t>(m.tris[3 * f])], b = rep[static_cast<size_t>(m.tris[3 * f + 1])],
                      c = rep[static_cast<size_t>(m.tris[3 * f + 2])];

        if (a == b || b == c || a == c) {
            continue;
        }

        std::array<int32_t, 3> t = { { a, b, c } };
        std::sort(t.begin(), t.end());
        const auto it = alone.find(t);

        if (it != alone.end()) {
            it->second = 1;
            continue;
        }

        tris.insert(tris.end(), { a, b, c });

        if (labelled) {
            lab.insert(lab.end(), { m.tri_labels[2 * f], m.tri_labels[2 * f + 1] });
        }
    }

    for (size_t i = 0; i < caps.size(); ++i) {
        std::array<int32_t, 3> t = caps[i];
        std::sort(t.begin(), t.end());

        if (alone[t]) {
            continue;
        }

        tris.insert(tris.end(), caps[i].begin(), caps[i].end());

        if (labelled) {
            lab.insert(lab.end(), cap_label[i].begin(), cap_label[i].end());
        }
    }

    m.tris.swap(tris);

    if (labelled) {
        m.tri_labels.swap(lab);
    }

    return true;
}

bool normalize_surface_labels(Mesh& m, const SurfLabelOptions& o, SurfLabelStats& st) {
    const size_t nf = m.tris.size() / 3;
    st = SurfLabelStats();
    st.faces = nf;
    const bool labelled = m.tri_labels.size() == 2 * nf && nf > 0;
    bool pairs = false;

    if (labelled)
        for (size_t i = 0; i < nf && !pairs; ++i) {
            pairs = m.tri_labels[2 * i + 1] != 0;
        }

    st.kind = pairs ? "inner/outer labels" : labelled ? "one label per face" : "unlabelled";

    if (pairs || nf == 0) {
        st.note = pairs ? "as given" : "no faces";
        return false;
    }

    // 1. weld; repeated faces merged (their labels kept); degenerate ones dropped
    const double ext = extent_of(m.nodes);
    const std::vector<int32_t> rep = weld_nodes(m.nodes, 1e-7 * std::max(ext, 1e-300), st.welded);
    std::map<std::array<int32_t, 3>, size_t> seen;
    std::vector<std::array<int32_t, 3>> F;
    std::vector<std::vector<int>> L;

    for (size_t i = 0; i < nf; ++i) {
        std::array<int32_t, 3> t = { {
                rep[static_cast<size_t>(m.tris[3 * i])], rep[static_cast<size_t>(m.tris[3 * i + 1])],
                rep[static_cast<size_t>(m.tris[3 * i + 2])]
            }
        };

        if (t[0] == t[1] || t[1] == t[2] || t[0] == t[2]) {
            ++st.degenerate;
            continue;
        }

        std::array<int32_t, 3> k = t;
        std::sort(k.begin(), k.end());
        const int l = labelled ? m.tri_labels[2 * i] : 0;
        auto it = seen.find(k);

        if (it == seen.end()) {
            seen[k] = F.size();
            F.push_back(t);
            L.push_back(l > 0 ? std::vector<int>(1, l) : std::vector<int>());
        } else {
            ++st.duplicates;
            std::vector<int>& ls = L[it->second];

            if (l > 0 && std::find(ls.begin(), ls.end(), l) == ls.end()) {
                ls.push_back(l);
            }
        }
    }

    st.unique_faces = F.size();
    std::vector<int32_t> tris;
    tris.reserve(3 * F.size());

    for (const auto& t : F) {
        tris.insert(tris.end(), t.begin(), t.end());
    }

    // 2. closed, and not crossing itself?
    {
        std::unordered_map<uint64_t, int> ec;

        for (const auto& t : F)
            for (int k = 0; k < 3; ++k) {
                uint64_t a = static_cast<uint32_t>(t[k]), b = static_cast<uint32_t>(t[(k + 1) % 3]);

                if (a > b) {
                    std::swap(a, b);
                }

                ++ec[(a << 32) | b];
            }

        for (const auto& kv : ec) {
            st.open_edges += kv.second == 1;
        }
    }

    if (st.open_edges > 0) {
        st.note = "open surface: the rasterizer's rules";
        return false;
    }

    st.crossings = self_intersections(m.nodes, tris);

    if (st.crossings > 0) {
        st.note = "surfaces cross: the rasterizer's rules";
        return false;
    }

    // 3. the cells, and their labels
    Mesh clean;
    clean.nodes = m.nodes;
    clean.tris = tris;
    SurfCells sc;

    try {
        cdt_cells(clean, sc);
    } catch (const std::exception& e) {
        st.note = std::string("no cells (") + e.what() + "): the rasterizer's rules";
        return false;
    }

    for (size_t f = 0; f < F.size(); ++f)
        if (sc.side[2 * f] < 0 || sc.side[2 * f + 1] < 0) {
            st.note = "a face without its cells: the rasterizer's rules";
            return false;
        }

    st.cells = sc.ncells;
    const std::vector<int> lab = solve_cell_labels(sc.ncells, sc.side, L, sc.vol, o, st);
    // 4. inner / outer: the cells on the face's negative / positive side (the
    // normal inner -> outer); faces inside one region dropped
    m.tris.clear();
    m.tri_labels.clear();

    for (size_t f = 0; f < F.size(); ++f) {
        const int a = lab[static_cast<size_t>(sc.side[2 * f])], b = lab[static_cast<size_t>(sc.side[2 * f + 1])];

        if (a == b) {
            continue;
        }

        m.tris.insert(m.tris.end(), F[f].begin(), F[f].end());
        m.tri_labels.push_back(a);
        m.tri_labels.push_back(b);
    }

    st.exact = true;
    st.note = "inner/outer labels from the cells";
    return true;
}

std::string describe(const SurfLabelStats& st) {
    std::string s = "surfaces: " + st.kind + ", " + std::to_string(st.faces) + " faces";

    if (st.duplicates) {
        s += " (" + std::to_string(st.duplicates) + " repeated)";
    }

    if (st.welded) {
        s += ", " + std::to_string(st.welded) + " nodes welded";
    }

    if (st.holes) {
        char b[64];
        std::snprintf(b, sizeof(b), "%.4g", st.hole_size);
        s += ", " + std::to_string(st.holes) + (st.holes == 1 ? " hole closed (" : " holes closed (") + std::to_string(st.rim_edges) +
             " open edges, the largest hole " + b + " across)";
    }

    if (st.open_edges) {
        s += ", " + std::to_string(st.open_edges) + " open edges";
    }

    if (st.crossings) {
        s += ", " + std::to_string(st.crossings) + " crossing pairs";
    }

    if (st.exact) {
        s += " -> " + std::to_string(st.cells - 1) + " enclosed cells";

        if (st.unresolved) {
            s += " (" + std::to_string(st.unresolved) + " cavities)";
        }

        if (st.kind == "unlabelled") {
            s += st.oriented ? ", by the faces' orientation" : ", each a region";
        }

        if (st.conflicts) {
            s += ", " + std::to_string(st.conflicts) + " with conflicting labels";
        }
    }

    return s + ": " + st.note;
}

}  // namespace tn
