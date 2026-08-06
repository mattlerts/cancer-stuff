"""
Tile-based StarDist prob_thresh sweep vs Xenium density reference -- v2.

v2 fixes two problems found in prob_sweep.py (v1):

  Problem A -- wrong pipeline reconstruction. v1 normalized each 1024x1024
  crop INDEPENDENTLY with csbdeep `normalize(crop_zoomed, 1, 99.8, ...)`.
  The original whole-slide StarDist run would have normalized against
  GLOBAL image percentiles, not per-crop ones. A dense crop's percentiles
  differ from the whole slide's, shifting the effective threshold. At
  prob_thresh=0.02 v1 undershot the original CSV by -29.9% (28,381 vs
  40,488) in all 12 tiles. v2 computes global percentiles ONCE (subsampled
  for speed) and reuses them for every crop.

  Problem B -- unrepresentative tiles. v1's `pick_tiles` sorted candidate
  bins by density DESCENDING and greedily took the top N (with a min
  separation) -- i.e. only the densest tissue was ever sampled (17,386
  nuclei/mm^2 avg vs 10,843/mm^2 slide-wide by the original CSV, 1.6x
  over-dense). v2 stratifies: it bins the original CSV into a 1024px grid,
  keeps tissue bins, splits them into 4 density quartiles, and samples 4
  tiles per quartile (16 total) deterministically. The slide-wide density
  estimate is then a quartile-weighted average (weighted by each
  quartile's share of tissue bins), not a plain mean of the 16 tiles.

Run with:
    .venv-stardist/Scripts/python.exe prob_sweep2.py

Requires the full-res TIFF `CytAssist_FFPE_Human_Breast_Cancer_tissue_image.tif`
(not committed - see .gitignore) to be present in the working directory, and
the `.venv-stardist` StarDist/TensorFlow environment (no pandas available
there, so this script only uses numpy/scipy/csv/matplotlib/tifffile/csbdeep).

Method
------
1. Compute global 1st/99.8th percentiles over the full-res TIFF ONCE,
   subsampling every 8th pixel per axis (Y, X) for speed -- plenty accurate
   for a percentile estimate and orders of magnitude faster than reading
   every pixel.
2. Build the same 1024px density grid from the original CSV as v1, but
   instead of greedy-picking the top-N densest bins, keep all tissue bins
   (count > MIN_TISSUE_COUNT), split them into 4 density quartiles, and
   deterministically sample 4 tiles per quartile (seeded RNG) -> 16 tiles.
3. For each tile: crop from the full-res TIFF, zoom by scale=2.0 (matching
   the original detection run), normalize with the FIXED GLOBAL percentiles
   from step 1 (same csbdeep `normalize` call, same order: zoom then
   normalize -- only the percentile source changes), and call
   model.predict(...) ONCE to get the dense (prob, dist) maps.
4. For each prob_thresh in the sweep, derive instances from that SAME
   (prob, dist) via model._instances_from_prediction(...) with nms_thresh=0.4
   (matching the original run) - no extra network calls.
5. At prob_thresh=0.02, compare tile-local StarDist counts against the
   original CSV's centroid counts falling in the same tile bbox -- reported
   per-tile, per-quartile, and totaled, as the pipeline-reconstruction
   sanity check. Headline success criterion: total pct_diff should move
   substantially toward 0 from v1's -29.9%.
6. Aggregate a QUARTILE-WEIGHTED slide-wide density (nuclei/mm^2) per
   threshold, using 1 px = 0.4302 um, and compare against Xenium
   (4041 nuclei/mm^2, median NN ~9.43 um). Also report the unweighted mean
   tile density, median NN spacing, frac NN < 3um, and the relative
   reduction factor vs the 0.02 baseline (count(pt) / count(0.02)) -- a
   bias-robust quantity since it cancels out any residual density bias.

Outputs: prob_sweep2_results.csv, fig_prob_sweep2.png
"""
import csv
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import tifffile
from csbdeep.utils import normalize

try:
    from . import paths
except ImportError:  # run as a script
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import paths

TIF_PATH = paths.TIF
CSV_PATH = paths.STARDIST_CSV
UM_PER_PX = 0.4302
TILE = 1024  # full-res px, pre-scale
SCALE = 2.0
NMS_THRESH = 0.4
BIN = 1024  # px, density-binning grid for tile selection
SEED = 0

N_QUARTILES = 4
TILES_PER_QUARTILE = 4
N_TILES = N_QUARTILES * TILES_PER_QUARTILE  # 16
MIN_TISSUE_COUNT = 5  # bin must have > this many original-CSV centroids to count as tissue

# subsampling stride (pixels) for the global percentile estimate; every 8th
# pixel along each of Y and X -> ~1.6% of pixels, which is plenty for a
# stable percentile estimate and much faster than reading all ~1.3GB.
PERCENTILE_STRIDE = 8
PMIN, PMAX = 1, 99.8

PROB_THRESHOLDS = [0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.6925, 0.8]

XENIUM_DENSITY = 4041.0  # nuclei / mm^2
XENIUM_MEDIAN_NN_UM = 9.43
RELATIVE_TARGET = XENIUM_DENSITY / 10843.0  # 0.373, using known slide-wide baseline


def load_csv_xy(path):
    xs, ys = [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        for row in r:
            xs.append(float(row[0]))
            ys.append(float(row[1]))
    return np.array(xs), np.array(ys)


def compute_global_percentiles(full, pmin=PMIN, pmax=PMAX, stride=PERCENTILE_STRIDE):
    """Global normalization percentiles over the whole full-res image,
    subsampled every `stride` pixels per axis for speed."""
    sub = full[::stride, ::stride, :].astype(np.float32)
    lo = np.percentile(sub, pmin, axis=(0, 1), keepdims=True)
    hi = np.percentile(sub, pmax, axis=(0, 1), keepdims=True)
    return lo, hi


def normalize_with_fixed_percentiles(crop_zoomed, lo, hi, eps=1e-20):
    """Same normalization csbdeep.utils.normalize would do (linear rescale
    to [0,1], per-channel), but using precomputed FIXED (global) lo/hi
    instead of per-crop percentiles."""
    x = crop_zoomed.astype(np.float32)
    return (x - lo) / (hi - lo + eps)


def pick_tiles_stratified(xs, ys, img_h, img_w, n_quartiles=N_QUARTILES,
                           tiles_per_quartile=TILES_PER_QUARTILE, tile=TILE,
                           bin_size=BIN, min_tissue_count=MIN_TISSUE_COUNT, seed=SEED):
    """Stratified tile sampling: bin the original CSV into a 1024px grid,
    keep tissue bins (count > min_tissue_count), split into density
    quartiles, sample `tiles_per_quartile` tiles per quartile deterministically.

    Returns: list of (x0, y0, quartile_idx, csv_count) and the tissue-bin
    quartile fractions (for slide-wide weighting).
    """
    rng = np.random.default_rng(seed)

    nbx = img_w // bin_size
    nby = img_h // bin_size
    hist, xedges, yedges = np.histogram2d(
        xs, ys, bins=[nbx, nby], range=[[0, nbx * bin_size], [0, nby * bin_size]]
    )

    # candidate bin origins that leave room for a full TILE within the image
    candidates = []  # (count, x0, y0)
    for i in range(nbx):
        x0 = i * bin_size
        if x0 + tile > img_w:
            continue
        for j in range(nby):
            y0 = j * bin_size
            if y0 + tile > img_h:
                continue
            candidates.append((hist[i, j], x0, y0))

    tissue = [c for c in candidates if c[0] > min_tissue_count]
    if len(tissue) < n_quartiles * tiles_per_quartile:
        raise RuntimeError(
            f"only {len(tissue)} tissue bins found, need at least "
            f"{n_quartiles * tiles_per_quartile}"
        )

    counts = np.array([c[0] for c in tissue])
    # quartile edges over tissue-bin counts
    edges = np.percentile(counts, np.linspace(0, 100, n_quartiles + 1))
    # avoid degenerate edges (duplicate percentiles) by nudging the top edge up
    edges[-1] = edges[-1] + 1e-6

    quartile_bins = [[] for _ in range(n_quartiles)]
    for c in tissue:
        cnt = c[0]
        # find quartile index: edges[q] <= cnt < edges[q+1], last quartile inclusive of max
        q = np.searchsorted(edges, cnt, side="right") - 1
        q = min(max(q, 0), n_quartiles - 1)
        quartile_bins[q].append(c)

    quartile_fracs = [len(qb) / len(tissue) for qb in quartile_bins]

    chosen = []  # (x0, y0, quartile_idx, csv_count)
    for q in range(n_quartiles):
        pool = quartile_bins[q]
        n_pick = min(tiles_per_quartile, len(pool))
        if n_pick < tiles_per_quartile:
            print(f"  WARNING: quartile {q} has only {len(pool)} tissue bins, "
                  f"picking all of them (wanted {tiles_per_quartile})", flush=True)
        idx = rng.choice(len(pool), size=n_pick, replace=False)
        idx = sorted(idx.tolist())  # deterministic ordering
        for k in idx:
            count, x0, y0 = pool[k]
            chosen.append((int(x0), int(y0), q, int(count)))

    return chosen, quartile_fracs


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
    print("loading original CSV centroids...", flush=True)
    xs_csv, ys_csv = load_csv_xy(CSV_PATH)
    print(f"  {len(xs_csv)} centroids loaded", flush=True)

    print("loading full-res TIFF (single read into memory, ~1.3GB)...", flush=True)
    tf = tifffile.TiffFile(TIF_PATH)
    page = tf.pages[0]
    img_h, img_w = page.shape[0], page.shape[1]
    print(f"  tif shape: {page.shape}, dtype={page.dtype}", flush=True)
    full = page.asarray()
    print(f"  loaded in {time.time() - t0:.1f}s", flush=True)

    print(f"computing GLOBAL normalization percentiles ({PMIN}, {PMAX}) "
          f"subsampled every {PERCENTILE_STRIDE}px...", flush=True)
    t_pct = time.time()
    global_lo, global_hi = compute_global_percentiles(full)
    print(f"  global lo={global_lo.ravel()}, hi={global_hi.ravel()} "
          f"(computed in {time.time() - t_pct:.1f}s)", flush=True)

    tiles, quartile_fracs = pick_tiles_stratified(xs_csv, ys_csv, img_h, img_w)
    print(f"selected {len(tiles)} stratified tiles (x0,y0,quartile,csv_count):", flush=True)
    for x0, y0, q, cnt in tiles:
        print(f"  q{q}: (x0={x0}, y0={y0}) csv_count={cnt}", flush=True)
    print(f"tissue-bin quartile fractions: {[f'{f:.3f}' for f in quartile_fracs]}", flush=True)

    print("loading StarDist model 2D_versatile_he...", flush=True)
    from stardist.models import StarDist2D
    model = StarDist2D.from_pretrained("2D_versatile_he")
    print(f"  default thresholds: {model.thresholds}", flush=True)

    counts_by_thresh = {t: [] for t in PROB_THRESHOLDS}
    points_by_thresh = {t: [] for t in PROB_THRESHOLDS}  # (x,y) in tile-local px, full-res
    csv_counts_002 = []
    tile_area_mm2 = (TILE * UM_PER_PX / 1000.0) ** 2

    n_tiles_total = len(tiles)
    tile_times = []
    for ti, (x0, y0, q, csv_cnt) in enumerate(tiles):
        t_tile = time.time()
        print(f"tile {ti + 1}/{n_tiles_total} at (x0={x0}, y0={y0}, quartile={q})", flush=True)
        crop = full[y0:y0 + TILE, x0:x0 + TILE, :]  # (Y,X,3)

        # original-CSV count falling in this tile's bbox (validation check)
        m = (xs_csv >= x0) & (xs_csv < x0 + TILE) & (ys_csv >= y0) & (ys_csv < y0 + TILE)
        csv_counts_002.append(int(m.sum()))

        # replicate original pipeline: scale=2.0 zoom, then normalize --
        # but with FIXED GLOBAL percentiles instead of per-crop ones (the fix)
        crop_zoomed = ndi.zoom(crop.astype(np.float32), (SCALE, SCALE, 1), order=1)
        crop_norm = normalize_with_fixed_percentiles(crop_zoomed, global_lo, global_hi)

        t1 = time.time()
        prob, dist = model.predict(crop_norm, axes="YXC", normalizer=None, n_tiles=None,
                                    show_tile_progress=False)
        print(f"  predict() done in {time.time() - t1:.1f}s, prob shape={prob.shape}", flush=True)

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
                points_by_thresh[pt].append(pts[:, [1, 0]] + np.array([x0, y0]))
            else:
                points_by_thresh[pt].append(np.zeros((0, 2)))

        tile_times.append(time.time() - t_tile)
        mean_tile_time = np.mean(tile_times)
        remaining = n_tiles_total - (ti + 1)
        eta_s = mean_tile_time * remaining
        print(f"  tile done in {tile_times[-1]:.1f}s, ETA for remaining {remaining} tiles: "
              f"{eta_s / 60.0:.1f} min", flush=True)

    quartiles_arr = np.array([t[2] for t in tiles])

    # ---- validation check at 0.02 ----
    sd_002 = np.array(counts_by_thresh[0.02])
    csv_002 = np.array(csv_counts_002)
    print("\n=== VALIDATION CHECK (prob_thresh=0.02) ===", flush=True)
    print(f"{'tile':>4} {'q':>2} {'x0':>6} {'y0':>6} {'sd_count':>9} {'csv_count':>9} {'ratio':>7}",
          flush=True)
    for i, (x0, y0, q, _) in enumerate(tiles):
        ratio = sd_002[i] / csv_002[i] if csv_002[i] > 0 else np.nan
        print(f"{i:>4} {q:>2} {x0:>6} {y0:>6} {sd_002[i]:>9} {csv_002[i]:>9} {ratio:>7.2f}",
              flush=True)

    print("\nper-quartile mean ratio (sd_count/csv_count) at prob_thresh=0.02:", flush=True)
    per_quartile_ratio = {}
    for q in range(N_QUARTILES):
        qmask = quartiles_arr == q
        ratios = sd_002[qmask] / np.where(csv_002[qmask] > 0, csv_002[qmask], np.nan)
        mean_ratio = np.nanmean(ratios)
        per_quartile_ratio[q] = mean_ratio
        print(f"  q{q}: mean_ratio={mean_ratio:.3f} (n_tiles={qmask.sum()})", flush=True)

    total_sd = sd_002.sum()
    total_csv = csv_002.sum()
    pct_diff = 100.0 * (total_sd - total_csv) / total_csv
    print(f"\nTOTAL: stardist={total_sd}, csv={total_csv}, pct_diff={pct_diff:+.1f}%", flush=True)
    print("HEADLINE: v1 total pct_diff was -29.9%. If the pct_diff above hasn't moved "
          "substantially toward 0, normalization was NOT the (sole) cause of the "
          "undershoot -- look for another hypothesis.", flush=True)

    # ---- sweep results ----
    baseline_total = None
    rows = []
    for pt in PROB_THRESHOLDS:
        counts = np.array(counts_by_thresh[pt])
        total = counts.sum()
        if pt == 0.02:
            baseline_total = total

        density_per_tile = counts / tile_area_mm2  # nuclei/mm^2 per tile
        mean_density_unweighted = density_per_tile.mean()

        # quartile-weighted slide-wide density estimate: weight each
        # quartile's mean tile density by that quartile's share of tissue bins
        quartile_mean_density = []
        for q in range(N_QUARTILES):
            qmask = quartiles_arr == q
            quartile_mean_density.append(density_per_tile[qmask].mean())
        weighted_density = float(np.sum(np.array(quartile_mean_density) * np.array(quartile_fracs)))

        all_pts = np.vstack(points_by_thresh[pt]) if total > 0 else np.zeros((0, 2))
        nn_meds, fracs = [], []
        for pts in points_by_thresh[pt]:
            if len(pts) >= 2:
                med, frac = nn_stats(pts[:, 0], pts[:, 1])
                nn_meds.append(med)
                fracs.append(frac)
        median_nn_um = np.nanmedian(nn_meds) if nn_meds else np.nan
        frac_lt3 = np.nanmean(fracs) if fracs else np.nan

        relative_factor = total / baseline_total if baseline_total else np.nan

        rows.append(dict(
            prob_thresh=pt,
            total_detections=int(total),
            weighted_density_per_mm2=weighted_density,
            mean_density_per_mm2_unweighted=mean_density_unweighted,
            median_nn_um=median_nn_um,
            frac_nn_lt_3um=frac_lt3,
            relative_factor_vs_002=relative_factor,
        ))
        print(f"prob_thresh={pt:.4f}  total={total:7d}  weighted_density={weighted_density:8.1f}/mm^2  "
              f"mean_density={mean_density_unweighted:8.1f}/mm^2  median_NN={median_nn_um:6.2f}um  "
              f"frac<3um={frac_lt3:.3f}  rel_factor={relative_factor:.3f}", flush=True)

    # sanity anchor: weighted density at 0.02 vs known slide-wide 10843/mm^2
    known_baseline_density = 10843.0
    weighted_002 = rows[0]["weighted_density_per_mm2"]
    anchor_pct_diff = 100.0 * (weighted_002 - known_baseline_density) / known_baseline_density
    print(f"\n=== WEIGHTING SANITY ANCHOR ===", flush=True)
    print(f"weighted slide-wide density at prob_thresh=0.02: {weighted_002:.1f}/mm^2 "
          f"vs known slide-wide (from original CSV): {known_baseline_density:.1f}/mm^2 "
          f"({anchor_pct_diff:+.1f}%)", flush=True)

    # crossing points
    print("\n=== CROSSING POINTS ===", flush=True)
    weighted_densities = [r["weighted_density_per_mm2"] for r in rows]
    rel_factors = [r["relative_factor_vs_002"] for r in rows]

    density_cross = None
    for i in range(len(rows) - 1):
        d0, d1 = weighted_densities[i], weighted_densities[i + 1]
        if (d0 - XENIUM_DENSITY) * (d1 - XENIUM_DENSITY) <= 0 and d0 != d1:
            frac = (d0 - XENIUM_DENSITY) / (d0 - d1)
            density_cross = PROB_THRESHOLDS[i] + frac * (PROB_THRESHOLDS[i + 1] - PROB_THRESHOLDS[i])
            break
    if density_cross is not None:
        print(f"weighted density crosses Xenium ref ({XENIUM_DENSITY}/mm^2) at "
              f"prob_thresh ~= {density_cross:.4f}", flush=True)
    else:
        print(f"weighted density never crosses Xenium ref ({XENIUM_DENSITY}/mm^2) "
              f"within the swept thresholds", flush=True)

    rel_cross = None
    for i in range(len(rows) - 1):
        r0, r1 = rel_factors[i], rel_factors[i + 1]
        if (r0 - RELATIVE_TARGET) * (r1 - RELATIVE_TARGET) <= 0 and r0 != r1:
            frac = (r0 - RELATIVE_TARGET) / (r0 - r1)
            rel_cross = PROB_THRESHOLDS[i] + frac * (PROB_THRESHOLDS[i + 1] - PROB_THRESHOLDS[i])
            break
    if rel_cross is not None:
        print(f"relative factor crosses {RELATIVE_TARGET:.3f} (=4041/10843) at "
              f"prob_thresh ~= {rel_cross:.4f}", flush=True)
    else:
        print(f"relative factor never crosses {RELATIVE_TARGET:.3f} within the "
              f"swept thresholds", flush=True)

    with open(paths.table("prob_sweep2_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "prob_thresh", "total_detections", "weighted_density_per_mm2",
            "mean_density_per_mm2_unweighted", "median_nn_um", "frac_nn_lt_3um",
            "relative_factor_vs_002",
        ])
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("\nwrote prob_sweep2_results.csv", flush=True)

    # ---- figure ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts_ = [r["prob_thresh"] for r in rows]
    dens = [r["weighted_density_per_mm2"] for r in rows]
    nnd = [r["median_nn_um"] for r in rows]
    relf = [r["relative_factor_vs_002"] for r in rows]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(pts_, dens, "o-", color="#2563eb")
    axes[0].axhline(XENIUM_DENSITY, color="#dc2626", linestyle="--",
                     label=f"Xenium ref ({XENIUM_DENSITY:.0f}/mm2)")
    axes[0].set_xlabel("prob_thresh")
    axes[0].set_ylabel("quartile-weighted density (nuclei / mm^2)")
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

    axes[2].plot(pts_, relf, "o-", color="#9333ea")
    axes[2].axhline(RELATIVE_TARGET, color="#dc2626", linestyle="--",
                     label=f"target ({RELATIVE_TARGET:.3f} = 4041/10843)")
    axes[2].set_xlabel("prob_thresh")
    axes[2].set_ylabel("count(pt) / count(0.02)")
    axes[2].set_title("Relative reduction factor vs 0.02 baseline")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.suptitle(f"Stratified tile-based prob_thresh sweep v2 (n={len(tiles)} tiles, "
                  f"{TILES_PER_QUARTILE}/quartile, {TILE}px, scale={SCALE}, nms={NMS_THRESH})")
    fig.tight_layout()
    fig.savefig(paths.figure("fig_prob_sweep2.png"), dpi=150)
    print("wrote fig_prob_sweep2.png", flush=True)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
