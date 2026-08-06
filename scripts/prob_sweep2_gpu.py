"""
GPU (ONNX Runtime CUDA EP) re-run of the prob_sweep2.py stratified sweep.

Identical method to prob_sweep2.py -- same 16 stratified tiles, same global
percentile normalization, scale=2.0, nms_thresh=0.4, same threshold list,
same StarDist `_instances_from_prediction` post-processing. ONLY the network
forward pass is swapped from Keras/CPU to ONNX Runtime on the GPU.

Setup + package versions: see gpu_stardist.py header.
Run:
    .venv-gpu/Scripts/python.exe prob_sweep2_gpu.py [precision]
where precision is fp32 | tf32 (default) | fp16.

Outputs: prob_sweep2_gpu_results.csv, fig_prob_sweep2_gpu.png
(does NOT touch prob_sweep2_results.csv / fig_prob_sweep2.png).
"""
import csv
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from nuclei import prob_sweep2 as ps  # reuse its constants + tile-selection logic verbatim

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src"))
from nuclei import paths

PRECISION = sys.argv[1] if len(sys.argv) > 1 else "tf32"


def main():
    t0 = time.time()
    import tifffile
    from nuclei.gpu_stardist import GpuStarDist

    xs_csv, ys_csv = ps.load_csv_xy(ps.CSV_PATH)
    print(f"{len(xs_csv)} centroids", flush=True)

    tf_ = tifffile.TiffFile(ps.TIF_PATH)
    page = tf_.pages[0]
    img_h, img_w = page.shape[0], page.shape[1]
    full = page.asarray()
    lo, hi = ps.compute_global_percentiles(full)
    print(f"global lo={lo.ravel()} hi={hi.ravel()}", flush=True)

    tiles, quartile_fracs = ps.pick_tiles_stratified(xs_csv, ys_csv, img_h, img_w)

    from stardist.models import StarDist2D
    model = StarDist2D.from_pretrained("2D_versatile_he")
    g = GpuStarDist(precision=PRECISION)
    print(f"ONNX providers: {g.providers} (precision={PRECISION})", flush=True)

    counts_by_thresh = {t: [] for t in ps.PROB_THRESHOLDS}
    points_by_thresh = {t: [] for t in ps.PROB_THRESHOLDS}
    csv_counts_002 = []
    tile_area_mm2 = (ps.TILE * ps.UM_PER_PX / 1000.0) ** 2
    fwd_times = []

    for ti, (x0, y0, q, csv_cnt) in enumerate(tiles):
        crop = full[y0:y0 + ps.TILE, x0:x0 + ps.TILE, :]
        m = (xs_csv >= x0) & (xs_csv < x0 + ps.TILE) & (ys_csv >= y0) & (ys_csv < y0 + ps.TILE)
        csv_counts_002.append(int(m.sum()))

        z = ndi.zoom(crop.astype(np.float32), (ps.SCALE, ps.SCALE, 1), order=1)
        crop_norm = ps.normalize_with_fixed_percentiles(z, lo, hi)

        t1 = time.time()
        prob, dist = g.predict(crop_norm)
        fwd_times.append(time.time() - t1)

        for pt in ps.PROB_THRESHOLDS:
            _, res = model._instances_from_prediction(
                (ps.TILE, ps.TILE), prob, dist, prob_thresh=pt,
                nms_thresh=ps.NMS_THRESH, scale=dict(Y=ps.SCALE, X=ps.SCALE),
                return_labels=False)
            pts = res["points"]
            counts_by_thresh[pt].append(len(pts))
            points_by_thresh[pt].append(
                pts[:, [1, 0]] + np.array([x0, y0]) if len(pts) else np.zeros((0, 2)))
        print(f"tile {ti+1}/{len(tiles)} (x0={x0},y0={y0},q={q}) forward={fwd_times[-1]:.3f}s "
              f"n@0.02={counts_by_thresh[0.02][-1]} csv={csv_counts_002[-1]}", flush=True)

    quartiles_arr = np.array([t[2] for t in tiles])
    sd = np.array(counts_by_thresh[0.02]); cs = np.array(csv_counts_002)
    pct_diff = 100.0 * (sd.sum() - cs.sum()) / cs.sum()
    print(f"\nVALIDATION @0.02: stardist={sd.sum()} csv={cs.sum()} pct_diff={pct_diff:+.1f}%", flush=True)
    print(f"mean GPU forward pass: {np.mean(fwd_times):.3f}s/tile "
          f"(full slide ~400 tiles -> {np.mean(fwd_times)*400/60:.1f} min)", flush=True)

    rows, baseline_total = [], None
    for pt in ps.PROB_THRESHOLDS:
        c = np.array(counts_by_thresh[pt]); total = c.sum()
        if pt == 0.02:
            baseline_total = total
        dpt = c / tile_area_mm2
        weighted = float(np.sum([dpt[quartiles_arr == q].mean() for q in range(ps.N_QUARTILES)]
                                * np.array(quartile_fracs)))
        nn_meds, fr = [], []
        for p in points_by_thresh[pt]:
            if len(p) >= 2:
                a, b = ps.nn_stats(p[:, 0], p[:, 1]); nn_meds.append(a); fr.append(b)
        rows.append(dict(prob_thresh=pt, total_detections=int(total),
                         weighted_density_per_mm2=weighted,
                         mean_density_per_mm2_unweighted=dpt.mean(),
                         median_nn_um=np.nanmedian(nn_meds) if nn_meds else np.nan,
                         frac_nn_lt_3um=np.nanmean(fr) if fr else np.nan,
                         relative_factor_vs_002=total / baseline_total,
                         execution_provider=g.provider_used,
                         precision=PRECISION))
        print(f"prob_thresh={pt:.4f} total={total:7d} weighted_density={weighted:8.1f}/mm^2 "
              f"rel={rows[-1]['relative_factor_vs_002']:.3f}", flush=True)

    with open(paths.table("prob_sweep2_gpu_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts_ = [r["prob_thresh"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(pts_, [r["weighted_density_per_mm2"] for r in rows], "o-", color="#2563eb")
    axes[0].axhline(ps.XENIUM_DENSITY, color="#dc2626", ls="--", label="Xenium ref")
    axes[0].set_ylabel("weighted density (nuclei/mm^2)")
    axes[1].plot(pts_, [r["median_nn_um"] for r in rows], "o-", color="#16a34a")
    axes[1].axhline(ps.XENIUM_MEDIAN_NN_UM, color="#dc2626", ls="--", label="Xenium ref")
    axes[1].set_ylabel("median NN (um)")
    axes[2].plot(pts_, [r["relative_factor_vs_002"] for r in rows], "o-", color="#9333ea")
    axes[2].axhline(ps.RELATIVE_TARGET, color="#dc2626", ls="--", label="target")
    axes[2].set_ylabel("count(pt)/count(0.02)")
    for a in axes:
        a.set_xlabel("prob_thresh"); a.grid(alpha=0.3); a.legend()
    fig.suptitle(f"prob_thresh sweep -- GPU ONNX ({PRECISION}), 16 stratified tiles")
    fig.tight_layout(); fig.savefig(paths.figure("fig_prob_sweep2_gpu.png"), dpi=150)
    print(f"\nwrote prob_sweep2_gpu_results.csv, fig_prob_sweep2_gpu.png; "
          f"total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
