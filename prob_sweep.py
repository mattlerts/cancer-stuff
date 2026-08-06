"""
Tile-based StarDist prob_thresh sweep vs Xenium density reference.

Goal: find the prob_thresh that brings StarDist nuclei density on the Visium
CytAssist H&E into agreement with the Xenium reference density
(4041 nuclei/mm^2), without re-running the network once per threshold.

Run with:
    .venv-stardist/Scripts/python.exe prob_sweep.py

Requires the full-res TIFF `CytAssist_FFPE_Human_Breast_Cancer_tissue_image.tif`
(not committed - see .gitignore) to be present in the working directory, and
the `.venv-stardist` StarDist/TensorFlow environment (no pandas available
there, so this script only uses numpy/scipy/csv/matplotlib/tifffile/csbdeep).

Method
------
1. Pick 12 deterministic 1024x1024 (full-res px) tiles sampled across tissue,
   using the density of the original prob_thresh=0.02 CSV to find tissue
   regions, spread out across the slide (greedy farthest-point selection).
2. For each tile: crop from the full-res TIFF, zoom by scale=2.0 (matching
   the original detection run), normalize with csbdeep percentile
   normalization (1, 99.8) - the StarDist default - and call
   model.predict(...) ONCE to get the dense (prob, dist) maps.
3. For each prob_thresh in the sweep, derive instances from that SAME
   (prob, dist) via model._instances_from_prediction(...) with nms_thresh=0.4
   (matching the original run) - no extra network calls.
4. At prob_thresh=0.02, compare tile-local StarDist counts against the
   original CSV's centroid counts falling in the same tile bbox, as a
   pipeline-reconstruction sanity check.
5. Aggregate density (nuclei/mm^2) and nearest-neighbour spacing (um) per
   threshold, using 1 px = 0.4302 um, and compare against Xenium
   (4041 nuclei/mm^2, median NN ~9.43 um).

Outputs: prob_sweep_results.csv, fig_prob_sweep.png
"""
import csv
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import tifffile
from csbdeep.utils import normalize

TIF_PATH = "CytAssist_FFPE_Human_Breast_Cancer_tissue_image.tif"
CSV_PATH = "all_nuclei_centroids_scale2_prob002_nms04.csv"
UM_PER_PX = 0.4302
TILE = 1024  # full-res px, pre-scale
SCALE = 2.0
NMS_THRESH = 0.4
N_TILES = 12
MIN_SEP = 3000  # px, minimum separation between chosen tile centers
BIN = 1024  # px, density-binning grid for tile selection
SEED = 0

PROB_THRESHOLDS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.6925, 0.8]

XENIUM_DENSITY = 4041.0  # nuclei / mm^2
XENIUM_MEDIAN_NN_UM = 9.43


def load_csv_xy(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            xs.append(float(row[0]))
            ys.append(float(row[1]))
    return np.array(xs), np.array(ys)


def pick_tiles(xs, ys, img_h, img_w, n_tiles=N_TILES, tile=TILE, bin_size=BIN,
                min_sep=MIN_SEP, seed=SEED):
    """Greedy farthest-point selection among high-density bins, so tiles
    land on tissue but are spread across the slide rather than clustered."""
    rng = np.random.default_rng(seed)

    nbx = img_w // bin_size
    nby = img_h // bin_size
    hist, xedges, yedges = np.histogram2d(
        xs, ys, bins=[nbx, nby], range=[[0, nbx * bin_size], [0, nby * bin_size]]
    )
    # hist[i, j] = count in bin (x in [i*bin,(i+1)*bin), y in [j*bin,(j+1)*bin))

    # candidate bin origins that leave room for a full TILE within the image
    candidates = []
    for i in range(nbx):
        x0 = i * bin_size
        if x0 + tile > img_w:
            continue
        for j in range(nby):
            y0 = j * bin_size
            if y0 + tile > img_h:
                continue
            candidates.append((hist[i, j], x0, y0))

    # sort by density descending; deterministic tie-break by (x0,y0)
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))

    chosen = []
    for count, x0, y0 in candidates:
        if count <= 0:
            continue
        cx, cy = x0 + tile / 2, y0 + tile / 2
        if all((cx - ccx) ** 2 + (cy - ccy) ** 2 >= min_sep ** 2 for ccx, ccy, _, _ in chosen):
            chosen.append((cx, cy, x0, y0))
        if len(chosen) >= n_tiles:
            break

    # relax min_sep if we didn't find enough tissue-spread tiles
    sep = min_sep
    while len(chosen) < n_tiles and sep > 0:
        sep -= 250
        chosen = []
        for count, x0, y0 in candidates:
            if count <= 0:
                continue
            cx, cy = x0 + tile / 2, y0 + tile / 2
            if all((cx - ccx) ** 2 + (cy - ccy) ** 2 >= sep ** 2 for ccx, ccy, _, _ in chosen):
                chosen.append((cx, cy, x0, y0))
            if len(chosen) >= n_tiles:
                break

    return [(int(x0), int(y0)) for _, _, x0, y0 in chosen[:n_tiles]]


def nn_stats(x, y):
    if len(x) < 2:
        return np.nan, np.nan
    pts = np.column_stack([x, y])
    tree = cKDTree(pts)
    d, _ = tree.query(pts, k=2)
    nn = d[:, 1] * UM_PER_PX
    return np.median(nn), np.mean(nn < 3.0)


def main():
    t0 = time.time()
    print("loading original CSV centroids...")
    xs_csv, ys_csv = load_csv_xy(CSV_PATH)
    print(f"  {len(xs_csv)} centroids loaded")

    print("loading full-res TIFF (single read into memory, ~1.3GB)...")
    tf = tifffile.TiffFile(TIF_PATH)
    page = tf.pages[0]
    img_h, img_w = page.shape[0], page.shape[1]
    print(f"  tif shape: {page.shape}, dtype={page.dtype}")
    full = page.asarray()
    print(f"  loaded in {time.time() - t0:.1f}s")

    tiles = pick_tiles(xs_csv, ys_csv, img_h, img_w)
    print(f"selected {len(tiles)} tiles (x0,y0): {tiles}")

    print("loading StarDist model 2D_versatile_he...")
    from stardist.models import StarDist2D
    model = StarDist2D.from_pretrained("2D_versatile_he")
    print(f"  default thresholds: {model.thresholds}")

    # per-tile: predict once, derive counts at every threshold
    # counts[thresh] -> list of per-tile counts
    counts_by_thresh = {t: [] for t in PROB_THRESHOLDS}
    points_by_thresh = {t: [] for t in PROB_THRESHOLDS}  # (x,y) in tile-local px, full-res
    csv_counts_002 = []
    tile_area_mm2 = (TILE * UM_PER_PX / 1000.0) ** 2

    for ti, (x0, y0) in enumerate(tiles):
        print(f"tile {ti + 1}/{len(tiles)} at (x0={x0}, y0={y0})")
        crop = full[y0:y0 + TILE, x0:x0 + TILE, :]  # (Y,X,3)

        # original-CSV count falling in this tile's bbox (validation check)
        m = (xs_csv >= x0) & (xs_csv < x0 + TILE) & (ys_csv >= y0) & (ys_csv < y0 + TILE)
        csv_counts_002.append(int(m.sum()))

        # replicate original pipeline: scale=2.0 zoom, then percentile normalize
        crop_zoomed = ndi.zoom(crop.astype(np.float32), (SCALE, SCALE, 1), order=1)
        crop_norm = normalize(crop_zoomed, 1, 99.8, axis=(0, 1, 2))

        t1 = time.time()
        prob, dist = model.predict(crop_norm, axes="YXC", normalizer=None, n_tiles=None,
                                    show_tile_progress=False)
        print(f"  predict() done in {time.time() - t1:.1f}s, prob shape={prob.shape}")

        for pt in PROB_THRESHOLDS:
            _, res = model._instances_from_prediction(
                (TILE, TILE), prob, dist,
                prob_thresh=pt, nms_thresh=NMS_THRESH,
                scale=dict(Y=SCALE, X=SCALE),
                return_labels=False,
            )
            pts = res["points"]  # (N,2) in (row=y, col=x), tile-local, rescaled to original px
            counts_by_thresh[pt].append(len(pts))
            if len(pts):
                # points are (y, x) order for StarDist
                points_by_thresh[pt].append(pts[:, [1, 0]] + np.array([x0, y0]))
            else:
                points_by_thresh[pt].append(np.zeros((0, 2)))

    # ---- validation check at 0.02 ----
    sd_002 = np.array(counts_by_thresh[0.02])
    csv_002 = np.array(csv_counts_002)
    print("\n=== VALIDATION CHECK (prob_thresh=0.02) ===")
    print(f"{'tile':>4} {'x0':>6} {'y0':>6} {'sd_count':>9} {'csv_count':>9} {'ratio':>7}")
    for i, (x0, y0) in enumerate(tiles):
        ratio = sd_002[i] / csv_002[i] if csv_002[i] > 0 else np.nan
        print(f"{i:>4} {x0:>6} {y0:>6} {sd_002[i]:>9} {csv_002[i]:>9} {ratio:>7.2f}")
    total_sd = sd_002.sum()
    total_csv = csv_002.sum()
    pct_diff = 100.0 * (total_sd - total_csv) / total_csv
    print(f"TOTAL: stardist={total_sd}, csv={total_csv}, pct_diff={pct_diff:+.1f}%")

    # ---- sweep results ----
    rows = []
    for pt in PROB_THRESHOLDS:
        counts = np.array(counts_by_thresh[pt])
        total = counts.sum()
        density_per_tile = counts / tile_area_mm2  # nuclei/mm^2 per tile
        mean_density = density_per_tile.mean()

        all_pts = np.vstack(points_by_thresh[pt]) if total > 0 else np.zeros((0, 2))
        # NN stats computed per-tile (avoid cross-tile spurious neighbours)
        nn_meds, fracs = [], []
        for pts in points_by_thresh[pt]:
            if len(pts) >= 2:
                med, frac = nn_stats(pts[:, 0], pts[:, 1])
                nn_meds.append(med)
                fracs.append(frac)
        median_nn_um = np.nanmedian(nn_meds) if nn_meds else np.nan
        frac_lt3 = np.nanmean(fracs) if fracs else np.nan

        rows.append(dict(
            prob_thresh=pt,
            total_detections=int(total),
            mean_density_per_mm2=mean_density,
            median_nn_um=median_nn_um,
            frac_nn_lt_3um=frac_lt3,
        ))
        print(f"prob_thresh={pt:.4f}  total={total:7d}  density={mean_density:8.1f}/mm^2  "
              f"median_NN={median_nn_um:6.2f}um  frac<3um={frac_lt3:.3f}")

    with open("prob_sweep_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["prob_thresh", "total_detections",
                                           "mean_density_per_mm2", "median_nn_um",
                                           "frac_nn_lt_3um"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nwrote prob_sweep_results.csv")

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts_ = [r["prob_thresh"] for r in rows]
    dens = [r["mean_density_per_mm2"] for r in rows]
    nnd = [r["median_nn_um"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(pts_, dens, "o-", color="#2563eb")
    axes[0].axhline(XENIUM_DENSITY, color="#dc2626", linestyle="--",
                     label=f"Xenium ref ({XENIUM_DENSITY:.0f}/mm²)")
    axes[0].set_xlabel("prob_thresh")
    axes[0].set_ylabel("mean density (nuclei / mm²)")
    axes[0].set_title("StarDist density vs prob_thresh")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(pts_, nnd, "o-", color="#16a34a")
    axes[1].axhline(XENIUM_MEDIAN_NN_UM, color="#dc2626", linestyle="--",
                     label=f"Xenium ref ({XENIUM_MEDIAN_NN_UM:.2f} um)")
    axes[1].set_xlabel("prob_thresh")
    axes[1].set_ylabel("median NN distance (um)")
    axes[1].set_title("StarDist NN spacing vs prob_thresh")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(f"Tile-based prob_thresh sweep (n={len(tiles)} tiles, {TILE}px, "
                  f"scale={SCALE}, nms={NMS_THRESH})")
    fig.tight_layout()
    fig.savefig("fig_prob_sweep.png", dpi=150)
    print("wrote fig_prob_sweep.png")

    print(f"\ntotal wall time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
