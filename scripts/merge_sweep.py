"""
In-silico merge sweep: test whether StarDist (prob_thresh=0.02) over-segmentation
is explained by single nuclei being split into multiple nearby detections.

Method: simulate a stronger NMS by clustering centroids with connected components
over a distance graph (edges between points closer than r), replacing each cluster
by its centroid, for a sweep of merge radii r. If density and NN-spacing converge
to the Xenium reference at the SAME r, splitting explains the discrepancy. If not,
some detections must be genuinely spurious (scattered in empty tissue).

Uses the same tissue-area convention (occupied 100um bins) as compare_segmentation.py
so numbers are directly comparable.

Run with (no system Python has numpy/pandas/scipy on PATH here; use uv):
  uv run --quiet --with numpy --with pandas --with scipy --with matplotlib python merge_sweep.py
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src"))
from nuclei import paths

UM_PER_PX = 55.0 / 127.8358082731091   # 0.4302 um/px
BIN_UM = 100.0
BIN_AREA_MM2 = (BIN_UM / 1000.0) ** 2

STARDIST_CSV = paths.STARDIST_CSV
RADII_UM = [0, 1, 2, 3, 4, 5, 6, 7, 8]

# Xenium Rep1 reference (from compare_segmentation.py output)
XEN_DENSITY = 4041.0
XEN_NN_MEDIAN = 9.43
XEN_FRAC_LT3 = 0.0


def load_stardist():
    sd = pd.read_csv(STARDIST_CSV)
    assert set(sd.columns) >= {"x", "y"}, f"unexpected columns: {sd.columns}"
    n_nan = sd[["x", "y"]].isna().sum().sum()
    assert n_nan == 0, f"found {n_nan} NaNs"
    print(f"Loaded {len(sd):,} rows. x range [{sd.x.min():.1f},{sd.x.max():.1f}], "
          f"y range [{sd.y.min():.1f},{sd.y.max():.1f}], NaNs={n_nan}")
    xy_um = sd[["x", "y"]].to_numpy() * UM_PER_PX
    return xy_um


def binned_tissue_area_mm2(xy):
    x, y = xy[:, 0], xy[:, 1]
    nx = int(np.ceil((x.max() - x.min()) / BIN_UM)) + 1
    ny = int(np.ceil((y.max() - y.min()) / BIN_UM)) + 1
    ix = ((x - x.min()) / BIN_UM).astype(int)
    iy = ((y - y.min()) / BIN_UM).astype(int)
    grid = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(grid, (iy, ix), 1)
    occupied = grid[grid > 0]
    return occupied.size * BIN_AREA_MM2


def merge_at_radius(xy, r_um):
    """Connected components of the graph with edges between points < r_um apart.
    Returns array of cluster centroids. r=0 -> no merging (identity)."""
    n = len(xy)
    if r_um <= 0:
        return xy
    tree = cKDTree(xy)
    pairs = tree.query_pairs(r=r_um, output_type="ndarray")
    if len(pairs) == 0:
        return xy
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    data = np.ones(len(rows), dtype=np.int8)
    adj = coo_matrix((data, (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(adj, directed=False)
    sums = np.zeros((n_comp, 2))
    counts = np.zeros(n_comp)
    np.add.at(sums, labels, xy)
    np.add.at(counts, labels, 1)
    centroids = sums / counts[:, None]
    return centroids, labels, counts


def main():
    xy = load_stardist()
    results = []
    cluster_size_dist = None
    for r in RADII_UM:
        if r == 0:
            merged = xy
            counts = np.ones(len(xy))
        else:
            merged, labels, counts = merge_at_radius(xy, r)

        n = len(merged)
        tissue_mm2 = binned_tissue_area_mm2(merged)
        density = n / tissue_mm2

        d, _ = cKDTree(merged).query(merged, k=2)
        nn = d[:, 1]
        nn_median = float(np.median(nn))
        frac_lt3 = float(np.mean(nn < 3.0))

        results.append(dict(
            r_um=r, n=n, density_per_mm2=density, tissue_mm2=tissue_mm2,
            nn_median_um=nn_median, frac_nn_lt3um=frac_lt3,
        ))
        print(f"r={r} um: n={n:,}  density={density:,.0f}/mm^2  "
              f"median NN={nn_median:.2f} um  frac<3um={frac_lt3*100:.1f}%")

        if r == 3:  # capture cluster-size distribution at a representative radius
            vals, cnts = np.unique(counts, return_counts=True)
            cluster_size_dist = dict(zip(vals.astype(int).tolist(), cnts.tolist()))

    df = pd.DataFrame(results)
    df.to_csv(paths.table("merge_sweep_results.csv"), index=False)
    print("\nSaved merge_sweep_results.csv")

    # find radius where density crosses Xenium reference
    density_ratio = df["density_per_mm2"] / XEN_DENSITY
    cross_idx = np.where(np.diff(np.sign(density_ratio - 1.0)))[0]
    if len(cross_idx):
        i = cross_idx[0]
        r_lo, r_hi = df["r_um"].iloc[i], df["r_um"].iloc[i + 1]
        print(f"\nDensity crosses Xenium reference ({XEN_DENSITY}/mm^2) "
              f"between r={r_lo} and r={r_hi} um")

    nn_ratio = df["nn_median_um"] / XEN_NN_MEDIAN
    nn_cross_idx = np.where(np.diff(np.sign(nn_ratio - 1.0)))[0]
    if len(nn_cross_idx):
        i = nn_cross_idx[0]
        r_lo, r_hi = df["r_um"].iloc[i], df["r_um"].iloc[i + 1]
        print(f"Median NN crosses Xenium reference ({XEN_NN_MEDIAN} um) "
              f"between r={r_lo} and r={r_hi} um")

    if cluster_size_dist:
        print("\nCluster-size distribution at r=3 um:")
        for size in sorted(cluster_size_dist):
            label = {1: "singletons", 2: "pairs", 3: "triples"}.get(size, f"{size}+ clusters")
            print(f"  size {size} ({label}): {cluster_size_dist[size]:,}")

    # figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axes[0]
    ax.plot(df["r_um"], df["density_per_mm2"], "o-", color="#2b6cb0", label="StarDist (merged)")
    ax.axhline(XEN_DENSITY, color="#c0392b", ls="--", label=f"Xenium ({XEN_DENSITY:.0f}/mm^2)")
    ax.set_xlabel("merge radius (um)")
    ax.set_ylabel("density (nuclei/mm^2)")
    ax.set_title("Density vs merge radius")
    ax.legend()

    ax = axes[1]
    ax.plot(df["r_um"], df["nn_median_um"], "o-", color="#2b6cb0", label="StarDist (merged)")
    ax.axhline(XEN_NN_MEDIAN, color="#c0392b", ls="--", label=f"Xenium ({XEN_NN_MEDIAN} um)")
    ax.set_xlabel("merge radius (um)")
    ax.set_ylabel("median NN distance (um)")
    ax.set_title("Median NN distance vs merge radius")
    ax.legend()

    fig.tight_layout()
    fig.savefig(paths.figure("fig_merge_sweep.png"), dpi=150)
    print("Saved fig_merge_sweep.png")


if __name__ == "__main__":
    main()
