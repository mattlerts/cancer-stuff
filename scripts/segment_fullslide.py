"""
Whole-slide StarDist nuclei segmentation of the Visium CytAssist H&E at the
CORRECTED probability threshold, producing a replacement centroid CSV for the
over-segmented prob_thresh=0.02 run.

RUN
---
    .venv-gpu/Scripts/python.exe segment_fullslide.py

(the `.venv-gpu` ONNX/CUDA environment -- see gpu_stardist.py header for setup.
`.venv-stardist` is NOT used and must not be disturbed.)

PARAMETERS (settled by prob_sweep2 / prob_sweep2_gpu -- not re-derived here)
---------------------------------------------------------------------------
  model         2D_versatile_he (StarDist pretrained; forward pass via ONNX
                Runtime CUDA EP, precision="tf32" -- measured 0.00% detection
                drift vs CPU fp32)
  prob_thresh   0.38   (density crosses Xenium's 4041/mm^2 at 0.368; the
                        bias-robust relative factor at 0.390; 0.38 = midpoint)
  nms_thresh    0.4
  scale         2.0    (StarDist-internal resize; output coords are full-res)
  normalization GLOBAL 1st/99.8th percentiles over the whole slide, subsampled
                every 8 px per axis -- computed by
                prob_sweep2.compute_global_percentiles(), applied by
                prob_sweep2.normalize_with_fixed_percentiles(). Per-crop
                normalization is WRONG here (see prob_sweep2.py header,
                Problem A).
  pixel size    1 px = 0.4302 um
  image         CytAssist_FFPE_Human_Breast_Cancer_tissue_image.tif
                21571 x 19505 px (H x W), RGB uint8

TILING / STITCHING
------------------
  TILE = 1024 px, OVERLAP = 128 px  -> stride 896 px. A nucleus is ~16-23 px
  across, so the overlap comfortably exceeds one nucleus diameter and every
  nucleus is seen with full context by at least one tile. Edge tiles are
  clamped to the image bounds.

  Duplicate suppression is done by OWNERSHIP PARTITION, not by trimming:
  each tile owns a claim rectangle, and the claim rectangles exactly tile the
  slide with no gaps and no overlaps (claim_lo_i = x0_i + OVERLAP/2 for i>0,
  0 for i=0; claim_hi_i = claim_lo_{i+1}, W for the last tile). A detection is
  kept only by the tile that owns its centroid. This is exact by construction,
  so no distance heuristic is needed for the bulk of the slide.

  Residual case: a single nucleus sitting exactly on a claim boundary can be
  detected by both neighbours at slightly different centroids that land on
  opposite sides of the boundary. Those are removed by a CROSS-TILE ONLY
  distance merge (<= MERGE_PX, ~4 um), keyed on tile id so that genuinely
  close nuclei found within one tile (where StarDist's own NMS already ran)
  are never touched.

BACKGROUND SKIPPING
-------------------
  A tile is skipped only if BOTH (a) the prob=0.02 reference CSV has zero
  centroids in the tile bbox padded by OVERLAP, and (b) the tile's tissue-pixel
  fraction (grayscale below a global Otsu threshold) is below TISSUE_FRAC_MIN.
  Requiring both keeps the skip decision very conservative.

OUTPUT
------
  all_nuclei_centroids_scale2_prob038_nms04.csv  -- columns `x,y`, float
  full-res pixels, same format as the original CSV.
"""
import csv
import os
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from nuclei import prob_sweep2 as ps  # constants + global-percentile normalization, verbatim

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src"))
from nuclei import paths

TIF_PATH = ps.TIF_PATH
REF_CSV = ps.CSV_PATH
OUT_CSV = paths.STARDIST_CSV_PROB038

PROB_THRESH = 0.38
NMS_THRESH = ps.NMS_THRESH          # 0.4
SCALE = ps.SCALE                    # 2.0
UM_PER_PX = ps.UM_PER_PX            # 0.4302
PRECISION = "tf32"

TILE = 1024
OVERLAP = 128
STRIDE = TILE - OVERLAP             # 896

MERGE_UM = 4.0
MERGE_PX = MERGE_UM / UM_PER_PX     # ~9.3 px

TISSUE_FRAC_MIN = 0.005
BIN_UM = 100.0                      # occupied-bin tissue-area convention
BIN_AREA_MM2 = (BIN_UM / 1000.0) ** 2

XENIUM_DENSITY = ps.XENIUM_DENSITY  # 4041 /mm^2


def tile_origins(extent, tile=TILE, stride=STRIDE):
    """Origins covering [0, extent) with `tile`-wide windows, last one clamped."""
    if extent <= tile:
        return [0]
    o = list(range(0, extent - tile, stride))
    o.append(extent - tile)
    return o


def claim_bounds(origins, extent, tile=TILE, overlap=OVERLAP):
    """Claim interval per tile; these exactly partition [0, extent)."""
    los = [0] + [o + overlap // 2 for o in origins[1:]]
    his = los[1:] + [extent]
    return list(zip(los, his))


def main():
    t0 = time.time()
    import tifffile
    from nuclei.gpu_stardist import GpuStarDist

    # ---- boundary validation of the external inputs ----
    xs_ref, ys_ref = ps.load_csv_xy(REF_CSV)
    print(f"reference CSV: {len(xs_ref)} centroids, "
          f"x[{xs_ref.min():.1f},{xs_ref.max():.1f}] y[{ys_ref.min():.1f},{ys_ref.max():.1f}], "
          f"nan={int(np.isnan(xs_ref).sum() + np.isnan(ys_ref).sum())}", flush=True)

    page = tifffile.TiffFile(TIF_PATH).pages[0]
    img_h, img_w = page.shape[0], page.shape[1]
    print(f"tif: shape={page.shape} dtype={page.dtype}", flush=True)
    full = page.asarray()
    print(f"  loaded in {time.time() - t0:.1f}s", flush=True)

    lo, hi = ps.compute_global_percentiles(full)
    print(f"global percentiles lo={lo.ravel()} hi={hi.ravel()}", flush=True)

    # global tissue/background grayscale threshold from the same subsample
    sub_gray = full[::8, ::8, :].astype(np.float32).mean(axis=2)
    try:
        from skimage.filters import threshold_otsu
        gray_thresh = float(threshold_otsu(sub_gray))
    except Exception:
        gray_thresh = float(np.percentile(sub_gray, 50))
    print(f"tissue grayscale threshold (Otsu on 8x subsample): {gray_thresh:.1f}", flush=True)

    xs0 = tile_origins(img_w)
    ys0 = tile_origins(img_h)
    xclaim = claim_bounds(xs0, img_w)
    yclaim = claim_bounds(ys0, img_h)
    print(f"tiling: {len(xs0)} x {len(ys0)} = {len(xs0) * len(ys0)} tiles "
          f"(TILE={TILE}, OVERLAP={OVERLAP}, STRIDE={STRIDE})", flush=True)

    # reference-CSV tissue lookup, on a STRIDE grid, for cheap skip decisions
    ref_tree = cKDTree(np.column_stack([xs_ref, ys_ref]))

    g = GpuStarDist(precision=PRECISION)
    print(f"ONNX providers: {g.providers} (precision={PRECISION})", flush=True)
    from stardist.models import StarDist2D
    model = StarDist2D.from_pretrained("2D_versatile_he")

    pts_all, tid_all = [], []
    n_proc = n_skip = 0
    fwd_times, tile_times = [], []
    n_total = len(xs0) * len(ys0)

    for jy, y0 in enumerate(ys0):
        for ix, x0 in enumerate(xs0):
            t_tile = time.time()
            # --- skip test (both conditions must hold) ---
            pad = OVERLAP
            box = ref_tree.query_ball_point(
                [x0 + TILE / 2.0, y0 + TILE / 2.0],
                r=np.hypot(TILE / 2.0 + pad, TILE / 2.0 + pad), p=2)
            ref_in = 0
            if box:
                p = ref_tree.data[box]
                ref_in = int(((p[:, 0] >= x0 - pad) & (p[:, 0] < x0 + TILE + pad) &
                              (p[:, 1] >= y0 - pad) & (p[:, 1] < y0 + TILE + pad)).sum())
            crop = full[y0:y0 + TILE, x0:x0 + TILE, :]
            tissue_frac = float((crop[::4, ::4, :].astype(np.float32).mean(axis=2)
                                 < gray_thresh).mean())
            if ref_in == 0 and tissue_frac < TISSUE_FRAC_MIN:
                n_skip += 1
                continue

            z = ndi.zoom(crop.astype(np.float32), (SCALE, SCALE, 1), order=1)
            crop_norm = ps.normalize_with_fixed_percentiles(z, lo, hi)

            t1 = time.time()
            prob, dist = g.predict(crop_norm)
            fwd_times.append(time.time() - t1)

            _, res = model._instances_from_prediction(
                (TILE, TILE), prob, dist, prob_thresh=PROB_THRESH,
                nms_thresh=NMS_THRESH, scale=dict(Y=SCALE, X=SCALE),
                return_labels=False)
            pts = res["points"]  # (N,2) as (row=y, col=x), tile-local full-res px
            n_proc += 1
            tile_times.append(time.time() - t_tile)

            if len(pts):
                gx = pts[:, 1] + x0
                gy = pts[:, 0] + y0
                cxlo, cxhi = xclaim[ix]
                cylo, cyhi = yclaim[jy]
                keep = (gx >= cxlo) & (gx < cxhi) & (gy >= cylo) & (gy < cyhi)
                if keep.any():
                    pts_all.append(np.column_stack([gx[keep], gy[keep]]))
                    tid_all.append(np.full(int(keep.sum()), jy * len(xs0) + ix, dtype=np.int32))

            if n_proc % 25 == 0 or n_proc == 1:
                done = n_proc + n_skip
                mt = float(np.mean(tile_times))
                eta = mt * (n_total - done) * (n_proc / max(done, 1))
                print(f"  [{done}/{n_total}] processed={n_proc} skipped={n_skip} "
                      f"kept={sum(len(a) for a in pts_all)} "
                      f"fwd={np.mean(fwd_times):.3f}s tile={mt:.2f}s ETA~{eta/60:.1f}min",
                      flush=True)

    xy = np.vstack(pts_all) if pts_all else np.zeros((0, 2))
    tid = np.concatenate(tid_all) if tid_all else np.zeros(0, dtype=np.int32)
    n_before = len(xy)
    print(f"\n{n_before} detections after ownership partition "
          f"({n_proc} tiles processed, {n_skip} skipped)", flush=True)

    # ---- cross-tile-only distance merge (boundary-straddling duplicates) ----
    tree = cKDTree(xy)
    pairs = tree.query_pairs(r=MERGE_PX, output_type="ndarray")
    if len(pairs):
        cross = tid[pairs[:, 0]] != tid[pairs[:, 1]]
        pairs = pairs[cross]
    drop = np.zeros(n_before, dtype=bool)
    for a, b in pairs:
        if not drop[a] and not drop[b]:
            drop[b] = True
    n_merged = int(drop.sum())
    xy = xy[~drop]
    print(f"cross-tile duplicate merge (<= {MERGE_PX:.1f} px / {MERGE_UM} um): "
          f"removed {n_merged} ({100.0 * n_merged / max(n_before, 1):.3f}%)", flush=True)

    # ---- write output ----
    with open(OUT_CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["x", "y"])
        for x, y in xy:
            w.writerow([f"{x:.4f}", f"{y:.4f}"])
    print(f"wrote {OUT_CSV} ({len(xy)} rows)", flush=True)

    # ---- validation ----
    n = len(xy)
    xum, yum = xy[:, 0] * UM_PER_PX, xy[:, 1] * UM_PER_PX
    nx = int(np.ceil((xum.max() - xum.min()) / BIN_UM)) + 1
    ny = int(np.ceil((yum.max() - yum.min()) / BIN_UM)) + 1
    grid = np.zeros((ny, nx), dtype=np.int32)
    np.add.at(grid, (((yum - yum.min()) / BIN_UM).astype(int),
                     ((xum - xum.min()) / BIN_UM).astype(int)), 1)
    tissue_mm2 = int((grid > 0).sum()) * BIN_AREA_MM2
    density = n / tissue_mm2

    d, _ = cKDTree(np.column_stack([xum, yum])).query(np.column_stack([xum, yum]), k=2)
    nn = d[:, 1]

    print("\n=== VALIDATION ===", flush=True)
    print(f"  total nuclei          : {n:,}", flush=True)
    print(f"  coord range           : x[{xy[:,0].min():.1f},{xy[:,0].max():.1f}] "
          f"y[{xy[:,1].min():.1f},{xy[:,1].max():.1f}]  (slide {img_w} x {img_h})", flush=True)
    print(f"  tissue area (occ bins): {tissue_mm2:.2f} mm^2", flush=True)
    print(f"  density               : {density:,.0f} /mm^2  vs Xenium {XENIUM_DENSITY:.0f} "
          f"({100.0 * (density - XENIUM_DENSITY) / XENIUM_DENSITY:+.1f}%)", flush=True)
    print(f"  median NN             : {np.median(nn):.2f} um  "
          f"IQR [{np.percentile(nn,25):.2f}, {np.percentile(nn,75):.2f}]", flush=True)
    print(f"  frac NN < 3 um        : {float((nn < 3.0).mean()):.4f}", flush=True)

    wall = time.time() - t0
    print(f"\n  tiles processed/skipped: {n_proc}/{n_skip} of {n_total}", flush=True)
    print(f"  mean GPU forward      : {np.mean(fwd_times):.3f} s/tile", flush=True)
    print(f"  mean total per tile   : {np.mean(tile_times):.3f} s/tile", flush=True)
    print(f"  wall time             : {wall:.1f} s ({wall/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
