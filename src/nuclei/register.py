"""Register Xenium (ground truth) to the StarDist H&E by locating the Xenium density
field inside the larger H&E density field, searching flip + rotation + translation.
scipy-only (no scikit-image). Produces a verification figure."""
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter, rotate as ndrotate
from scipy.signal import fftconvolve

try:
    from . import paths
except ImportError:  # run as a script
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import paths
# NOTE: no matplotlib backend is set at import, so importing this module from a notebook
# leaves the inline backend intact. The __main__ block below sets Agg for headless PNGs.

UM = 55.0 / 127.8358082731091   # 0.4302 um/px (Visium full-res)
R = 20.0                        # um per raster pixel

def raster(xy):
    x, y = xy[:, 0], xy[:, 1]
    nx = int((x.max() - x.min()) / R) + 1
    ny = int((y.max() - y.min()) / R) + 1
    g = np.zeros((ny, nx))
    np.add.at(g, (((y - y.min()) / R).astype(int), ((x - x.min()) / R).astype(int)), 1)
    return gaussian_filter(g, 1.5)

def _xcorr(A, K):
    """Sliding correlation sum_x A(u+x)K(x), valid region (A must be >= K)."""
    return fftconvolve(A, K[::-1, ::-1], mode="valid")

def masked_ncc(F, Mf, T, Mt, min_overlap_frac=0.35):
    """Masked normalized cross-correlation (Padfield 2010): score only over the
    overlapping valid (tissue) pixels, so zero corners of a rotated template and
    H&E background do not bias the match."""
    overlap = _xcorr(Mf, Mt)
    Sf = _xcorr(F, Mt); Sff = _xcorr(F * F, Mt)
    St = _xcorr(Mf, T); Stt = _xcorr(Mf, T * T)
    Sft = _xcorr(F, T)
    ov = np.clip(overlap, 1e-6, None)
    num = Sft - Sf * St / ov
    dF = Sff - Sf ** 2 / ov
    dT = Stt - St ** 2 / ov
    denom = np.sqrt(np.clip(dF, 0, None) * np.clip(dT, 0, None))
    ncc = np.where(denom > 1e-9, num / np.clip(denom, 1e-9, None), 0.0)
    ncc[overlap < min_overlap_frac * float(Mt.sum())] = 0.0  # need real overlap
    return ncc

def register(F, T0, angles, flips=(False, True), thr=0.05, min_overlap=0.75):
    """Slide the Xenium template T0 over the H&E map F across flip/rotation/shift.
    min_overlap encodes the physical prior that the Xenium ROI lies mostly inside the
    H&E tissue -- this disambiguates false partial-overlap matches on repetitive ducts."""
    pad = int(np.hypot(*T0.shape))
    Fp = np.pad(F, pad)
    Mfp = (Fp > thr * F.max()).astype(float)
    best = None
    for flip in flips:
        base = T0[:, ::-1] if flip else T0
        for a in angles:
            t = ndrotate(base, a, reshape=True, order=1)
            mt = (t > thr * T0.max()).astype(float)
            if t.shape[0] >= Fp.shape[0] or t.shape[1] >= Fp.shape[1] or mt.sum() < 10:
                continue
            res = masked_ncc(Fp, Mfp, t, mt, min_overlap_frac=min_overlap)
            i = np.unravel_index(np.argmax(res), res.shape)
            score = float(res[i])
            if best is None or score > best["score"]:
                best = dict(score=score, angle=float(a), flip=bool(flip),
                            loc=(int(i[0] - pad), int(i[1] - pad)), tshape=t.shape)
    return best

def align_he_to_xenium(gsd, best, xen_shape):
    """Return the H&E density crop rotated into Xenium's native frame, Xenium-sized."""
    r0, c0 = best["loc"]; th, tw = best["tshape"]
    window = np.zeros((th, tw))
    sr, sc = max(r0, 0), max(c0, 0)
    er, ec = min(r0 + th, gsd.shape[0]), min(c0 + tw, gsd.shape[1])
    window[sr - r0:er - r0, sc - c0:ec - c0] = gsd[sr:er, sc:ec]
    aligned = ndrotate(window, -best["angle"], reshape=True, order=1)
    if best["flip"]:
        aligned = aligned[:, ::-1]
    xh, xw = xen_shape
    oy = max((aligned.shape[0] - xh) // 2, 0)
    ox = max((aligned.shape[1] - xw) // 2, 0)
    aligned = aligned[oy:oy + xh, ox:ox + xw]
    ah, aw = aligned.shape
    if (ah, aw) != (xh, xw):
        aligned = np.pad(aligned, ((0, xh - ah), (0, xw - aw)))
    return aligned

def main():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sd = pd.read_csv(paths.STARDIST_CSV)[["x", "y"]].to_numpy() * UM
    xen = pd.read_csv(paths.XENIUM_CSV)[["x_centroid", "y_centroid"]].to_numpy()
    gsd, gxen = raster(sd), raster(xen)
    Fsd, Fxen = np.log1p(gsd), np.log1p(gxen)  # compress StarDist's inflated dynamic range

    coarse = register(Fsd, Fxen, range(0, 360, 6))
    fine = register(Fsd, Fxen, np.arange(coarse["angle"] - 6, coarse["angle"] + 6, 1),
                    flips=(coarse["flip"],))
    b = fine if fine["score"] >= coarse["score"] else coarse
    print("BEST:", b)

    aligned = align_he_to_xenium(gsd, b, gxen.shape)

    vmx = np.percentile(gxen[gxen > 0], 99)
    vms = np.percentile(aligned[aligned > 0], 99) if (aligned > 0).any() else 1
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    ax[0].imshow(gxen, origin="lower", cmap="magma", vmax=vmx)
    ax[0].set_title("Xenium Rep1 (ground truth)")
    ax[1].imshow(aligned, origin="lower", cmap="magma", vmax=vms)
    ax[1].set_title(f"StarDist H&E aligned crop (flip={b['flip']}, rot={b['angle']:.0f} deg)")
    ov = np.zeros((*gxen.shape, 3))
    ov[..., 1] = np.clip(gxen / vmx, 0, 1)
    ov[..., 0] = ov[..., 2] = np.clip(aligned / (vms + 1e-9), 0, 1)
    ax[2].imshow(ov, origin="lower")
    ax[2].set_title("Overlay (green=Xenium, magenta=StarDist)")
    fig.savefig(paths.figure("dev_registered.png"), dpi=110, bbox_inches="tight")
    print("score=%.3f saved dev_registered.png" % b["score"])

if __name__ == "__main__":
    main()
