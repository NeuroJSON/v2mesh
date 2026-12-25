// SPDX-License-Identifier: GPL-3.0-or-later
//
// v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
//
// v2m_meshcl.h -- mesh passes on the OpenCL device: the optimiser's smoothing and
// adjacency, the first round's labels and edge checks. Every call returns false when
// the device cannot do it (the caller then runs its own CPU code; nothing changed).
#ifndef V2MESH_MESHCL_H
#define V2MESH_MESHCL_H

#include <cstdint>
#include <utility>
#include <vector>

namespace tn {

struct Grid;
struct Nodes;

enum { MCL_SMOOTH = 1, MCL_ADJ = 2, MCL_CHECK = 4 };
void mcl_set_device(int device);   // -2: off
bool mcl_on(int what);             // V2M_GPU_MESH=<sum of MCL_*> (default: all; 0: none, for comparison)
void mcl_release();                // the device buffers (the programs stay)

// guarded multi-colour smoothing (v2m_opt.cpp smooth_interior): P, qual, failed and
// sig are updated; returns through moved / ncolors
bool mcl_smooth(std::vector<double>& P, const std::vector<int>& tets, const std::vector<char>& fixed, double vcap, int passes,
                std::vector<double>& qual, std::vector<unsigned char>& failed, std::vector<uint64_t>& sig, int& moved);
// the neighbour across each face, -1 = none
bool mcl_adjacency(const std::vector<int>& tets, int64_t nv, std::vector<int>& neigh);
// tet labels of a fresh Delaunay (node: 4 per tet, 0xFFFFFFFF = the infinite vertex)
bool mcl_labels(const Grid& g, const Nodes& nd, bool voxel_mode, const uint32_t* node, int64_t nt, std::vector<int>& out);
// the edges (x < y, ascending) of the tets with kept > 0 that pass through label 0
bool mcl_bad_edges(const Grid& g, const Nodes& nd, bool voxel_mode, const uint32_t* node, const std::vector<int>& kept,
                   std::vector<std::pair<int, int>>& bad);

}  // namespace tn

#endif
