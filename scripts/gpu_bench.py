"""
Precision A/B benchmark: StarDist 2D_versatile_he forward pass on
CPU (Keras) vs ONNX Runtime CUDA EP at fp32 / TF32 / fp16.

Setup + package versions: see the header of gpu_stardist.py.
Run:
    .venv-gpu/Scripts/python.exe gpu_bench.py

Method (mirrors prob_sweep2.py EXACTLY except for the forward pass):
  * tile (x0=5120, y0=4096), 1024x1024 full-res px
  * ndi.zoom by scale=2.0 (order=1) -> 2048x2048x3
  * normalized with the SAME global 1st/99.8th percentiles prob_sweep2.py
    uses (whole-slide, subsampled every 8th px per axis)
  * post-processing is StarDist's own `_instances_from_prediction` with
    nms_thresh=0.4, scale=dict(Y=2,X=2), img_shape (1024,1024) -- unchanged
  * detection counts reported at prob_thresh 0.02 / 0.5 / 0.6925

Caches the normalized crop + global percentiles to gpu_bench_cache.npz so
reruns don't re-read the 1.3 GB TIFF.
"""
import os
import time

import numpy as np
from scipy import ndimage as ndi

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src"))
from nuclei import paths

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

TIF_PATH = paths.TIF
CACHE = paths.cache("gpu_bench_cache.npz")
X0, Y0 = 5120, 4096
TILE = 1024
SCALE = 2.0
NMS_THRESH = 0.4
PMIN, PMAX = 1, 99.8
PERCENTILE_STRIDE = 8
THRESHOLDS = [0.02, 0.5, 0.6925]
N_REPEAT = 3
N_REPEAT_KERAS = 1  # ~300 s/run -- one is enough, and it must not starve other CPU jobs


def build_crop():
    if os.path.exists(CACHE):
        d = np.load(CACHE)
        return d["crop_norm"], d["lo"], d["hi"]
    import tifffile
    print("reading full-res TIFF (once) ...", flush=True)
    full = tifffile.TiffFile(TIF_PATH).pages[0].asarray()
    print(f"  shape {full.shape} dtype {full.dtype}", flush=True)
    sub = full[::PERCENTILE_STRIDE, ::PERCENTILE_STRIDE, :].astype(np.float32)
    lo = np.percentile(sub, PMIN, axis=(0, 1), keepdims=True)
    hi = np.percentile(sub, PMAX, axis=(0, 1), keepdims=True)
    print(f"  global lo={lo.ravel()} hi={hi.ravel()}", flush=True)
    crop = full[Y0:Y0 + TILE, X0:X0 + TILE, :]
    del full
    z = ndi.zoom(crop.astype(np.float32), (SCALE, SCALE, 1), order=1)
    crop_norm = ((z - lo) / (hi - lo + 1e-20)).astype(np.float32)
    np.savez(CACHE, crop_norm=crop_norm, lo=lo, hi=hi)
    return crop_norm, lo, hi


def counts(model, prob, dist):
    out = {}
    for pt in THRESHOLDS:
        _, res = model._instances_from_prediction(
            (TILE, TILE), prob, dist, prob_thresh=pt, nms_thresh=NMS_THRESH,
            scale=dict(Y=SCALE, X=SCALE), return_labels=False)
        out[pt] = len(res["points"])
    return out


def main():
    crop_norm, lo, hi = build_crop()
    print(f"crop_norm {crop_norm.shape} range [{crop_norm.min():.3f},{crop_norm.max():.3f}]", flush=True)

    from stardist.models import StarDist2D
    model = StarDist2D.from_pretrained("2D_versatile_he")

    results = []

    # ---- baseline: CPU Keras ----
    ts = []
    for i in range(N_REPEAT_KERAS):
        t = time.time()
        prob_ref, dist_ref = model.predict(crop_norm, axes="YXC", normalizer=None,
                                           n_tiles=None, show_tile_progress=False)
        ts.append(time.time() - t)
        print(f"  cpu_keras run {i+1}: {ts[-1]:.2f}s", flush=True)
    c = counts(model, prob_ref, dist_ref)
    results.append(("cpu_keras_fp32", min(ts), np.mean(ts), 0.0, 0.0, c))

    from nuclei.gpu_stardist import GpuStarDist
    for name, prec in [("onnx_cpu_ep_fp32", "cpu"),
                       ("onnx_cuda_fp32(TF32 off)", "fp32"),
                       ("onnx_cuda_tf32", "tf32"),
                       ("onnx_cuda_fp16", "fp16")]:
        try:
            g = GpuStarDist(precision=prec)
            if prec != "cpu" and "CUDAExecutionProvider" not in g.providers:
                print(f"!! {name}: CUDA EP NOT available, providers={g.providers}", flush=True)
            g.predict(crop_norm)  # warmup (cudnn algo search + kernel JIT)
            ts = []
            for i in range(N_REPEAT):
                t = time.time()
                prob, dist = g.predict(crop_norm)
                ts.append(time.time() - t)
                print(f"  {name} run {i+1}: {ts[-1]:.3f}s", flush=True)
            dp = float(np.abs(prob - prob_ref).max())
            dd = float(np.abs(dist - dist_ref).max())
            c = counts(model, prob, dist)
            results.append((name, min(ts), np.mean(ts), dp, dd, c))
        except Exception as e:
            print(f"!! {name} FAILED: {type(e).__name__}: {e}", flush=True)

    base = results[0][5]
    print("\n=== RESULTS (tile x0=5120 y0=4096, 1024x1024 full-res, scale=2.0) ===", flush=True)
    hdr = f"{'config':<26}{'best_s':>8}{'mean_s':>8}{'maxd_prob':>11}{'maxd_dist':>11}"
    for pt in THRESHOLDS:
        hdr += f"{'n@'+str(pt):>10}{'%drift':>9}"
    print(hdr, flush=True)
    for name, bs, ms, dp, dd, c in results:
        line = f"{name:<26}{bs:>8.2f}{ms:>8.2f}{dp:>11.2e}{dd:>11.2e}"
        for pt in THRESHOLDS:
            drift = 100.0 * (c[pt] - base[pt]) / base[pt] if base[pt] else float("nan")
            line += f"{c[pt]:>10d}{drift:>9.2f}"
        print(line, flush=True)

    print("\n=== EXTRAPOLATED FULL-SLIDE (400 tiles of 1024x1024) ===", flush=True)
    for name, bs, ms, dp, dd, c in results:
        print(f"{name:<26} forward-pass only: {ms*400/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
