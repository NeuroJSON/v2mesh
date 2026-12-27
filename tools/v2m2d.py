# SPDX-License-Identifier: GPL-3.0-or-later
# v2mesh -- Copyright (C) 2026  Qianqian Fang <q.fang at neu.edu>
"""2-D v2mesh meshes side by side: the triangles of each, coloured by label, over
the histogram of their quality q = 4 sqrt(3) A / (l1^2 + l2^2 + l3^2).

usage: python3 tools/v2m2d.py out.png a.jmsh ["title a" b.jmsh "title b" ..]
       (a file and its title in turn; "" for the file's name)
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v2mcut import jarray  # noqa: E402  (also sets the memory cap)

import json  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402


def load2d(path):
    with open(path) as f:
        d = json.load(f)
    P = jarray(d["MeshNode"]).astype(np.float64)[:, :2]
    F = jarray(d["MeshSurf"])
    return P, F[:, :3].astype(np.int64) - 1, F[:, 3].astype(np.int64)


def quality2d(P, F):
    a, b, c = (P[F[:, k]] for k in range(3))
    area = 0.5 * np.abs((b - a)[:, 0] * (c - a)[:, 1] - (b - a)[:, 1] * (c - a)[:, 0])
    e2 = sum(np.sum((p - q) ** 2, 1) for p, q in ((a, b), (b, c), (c, a)))
    return 4 * np.sqrt(3) * area / e2


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out, rest = sys.argv[1], sys.argv[2:]
    files, titles = rest[::2], rest[1::2] + [""]
    n = len(files)
    fig, axs = plt.subplots(
        2, n, figsize=(5.2 * n, 7.6), squeeze=False, gridspec_kw={"height_ratios": [4, 1]}
    )
    cmap = plt.get_cmap("tab10")
    for k, path in enumerate(files):
        P, F, lab = load2d(path)
        q = quality2d(P, F)
        ax, h = axs[0, k], axs[1, k]
        ax.add_collection(
            PolyCollection(
                P[F], facecolors=cmap(lab % 10), edgecolors=(0, 0, 0, 0.75), linewidths=0.22
            )
        )
        ax.autoscale_view()
        ax.set_aspect("equal")
        ax.set_axis_off()
        ax.set_title(f"{titles[k] or os.path.basename(path)}\n{len(F):,} triangles", fontsize=12)
        h.hist(q, bins=50, range=(0, 1), color="steelblue")
        h.set_yscale("log")
        h.set_xlabel(
            f"quality (median {np.median(q):.2f}, 5th percentile {np.percentile(q, 5):.2f})"
        )
        h.set_ylabel("triangles" if k == 0 else "")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


if __name__ == "__main__":
    main()
