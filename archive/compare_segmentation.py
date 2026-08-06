"""
Compare StarDist nuclei segmentation (Visium CytAssist H&E) against the Xenium
cell segmentation (adjacent breast-cancer section) on a density basis.

The two are different tissue sections, so this is a DISTRIBUTIONAL comparison
(density per mm2, local packing, nearest-neighbour spacing) -- not a 1:1 match.

Scale: StarDist centroids are in Visium full-res H&E pixels. From the Visium
scalefactors (55 um spot = 127.8358 px), 1 px = 0.4302 um. Xenium is natively um.
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

UM_PER_PX = 55.0 / 127.8358082731091   # Visium full-res: 0.4302 um/px
BIN_UM = 100.0                         # tissue/density bin edge length (um)
BIN_AREA_MM2 = (BIN_UM / 1000.0) ** 2  # 0.01 mm^2 per 100um bin

STARDIST_CSV = "all_nuclei_centroids_scale2_prob002_nms04.csv"
XENIUM_CSV = "Xenium_Rep1_cells.csv.gz"


def load_points():
    sd = pd.read_csv(STARDIST_CSV)
    sd_xy = sd[["x", "y"]].to_numpy() * UM_PER_PX  # px -> um

    xen = pd.read_csv(XENIUM_CSV)
    xen_xy = xen[["x_centroid", "y_centroid"]].to_numpy()  # already um
    return sd_xy, xen_xy, xen


def binned_counts(xy):
    """Grid the plane into BIN_UM bins; return the per-bin count array."""
    x, y = xy[:, 0], xy[:, 1]
    nx = int(np.ceil((x.max() - x.min()) / BIN_UM)) + 1
    ny = int(np.ceil((y.max() - y.min()) / BIN_UM)) + 1
    ix = ((x - x.min()) / BIN_UM).astype(int)
    iy = ((y - y.min()) / BIN_UM).astype(int)
    grid = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(grid, (iy, ix), 1)
    return grid


def summarize(name, xy):
    n = len(xy)
    w = (xy[:, 0].max() - xy[:, 0].min()) / 1000.0
    h = (xy[:, 1].max() - xy[:, 1].min()) / 1000.0
    bbox_mm2 = w * h

    grid = binned_counts(xy)
    occupied = grid[grid > 0]                     # bins containing >=1 nucleus
    tissue_mm2 = occupied.size * BIN_AREA_MM2     # occupied-bin tissue area
    local_density = occupied / BIN_AREA_MM2       # nuclei/mm^2 per occupied bin

    # nearest-neighbour distance (um), k=2 -> nearest OTHER point
    d, _ = cKDTree(xy).query(xy, k=2)
    nn = d[:, 1]

    print(f"\n=== {name} ===")
    print(f"  objects                 : {n:,}")
    print(f"  bounding box            : {w:.2f} x {h:.2f} mm  ({bbox_mm2:.2f} mm^2)")
    print(f"  tissue area (occ. bins) : {tissue_mm2:.2f} mm^2")
    print(f"  GLOBAL density          : {n / tissue_mm2:,.0f} /mm^2  (tissue)")
    print(f"                            {n / bbox_mm2:,.0f} /mm^2  (bbox, for ref)")
    print(f"  local density /100um bin: median {np.median(local_density):,.0f}"
          f"  IQR [{np.percentile(local_density,25):,.0f}, "
          f"{np.percentile(local_density,75):,.0f}]  /mm^2")
    print(f"  nearest-neighbour dist  : median {np.median(nn):.2f} um"
          f"  IQR [{np.percentile(nn,25):.2f}, {np.percentile(nn,75):.2f}]")
    return dict(name=name, n=n, tissue_mm2=tissue_mm2,
                global_density=n / tissue_mm2,
                local_median=float(np.median(local_density)),
                nn_median=float(np.median(nn)), grid=grid, nn=nn)


def main():
    sd_xy, xen_xy, _ = load_points()
    print(f"Scale: 1 px = {UM_PER_PX:.4f} um   |   density bin = {BIN_UM:.0f} um")
    sd = summarize("StarDist (Visium H&E)", sd_xy)
    xen = summarize("Xenium Rep1 (reference)", xen_xy)

    print("\n=== VERDICT (density agreement) ===")
    for key, label in [("global_density", "tissue density /mm^2"),
                       ("local_median", "local median /mm^2"),
                       ("nn_median", "median NN dist (um)")]:
        r = sd[key] / xen[key]
        print(f"  {label:24s}: StarDist/Xenium = {r:.2f}  "
              f"({sd[key]:,.1f} vs {xen[key]:,.1f})")

    np.save("sd_grid.npy", sd["grid"])
    np.save("xen_grid.npy", xen["grid"])
    np.save("sd_nn.npy", sd["nn"])
    np.save("xen_nn.npy", xen["nn"])
    print("\nSaved grids/NN arrays for plotting.")


if __name__ == "__main__":
    main()
