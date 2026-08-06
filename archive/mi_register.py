"""Robust rigid registration via multi-start Mutual-Information (SimpleITK).
Fixed = Xenium density (ground-truth frame); moving = StarDist H&E density.
MI tolerates the intensity mismatch between over-dense StarDist and Xenium far better
than cross-correlation, and multi-start over rotation avoids wrong local optima."""
import numpy as np, pandas as pd
import SimpleITK as sitk
import register as rg

def prep(a):
    a = np.log1p(a.astype(np.float32))
    a = (a - a.min()) / (a.max() - a.min() + 1e-9)
    return a

def main():
    sd = pd.read_csv("all_nuclei_centroids_scale2_prob002_nms04.csv")[["x","y"]].to_numpy() * rg.UM
    xen = pd.read_csv("Xenium_Rep1_cells.csv.gz")[["x_centroid","y_centroid"]].to_numpy()
    gsd, gxen = rg.raster(sd), rg.raster(xen)
    np.save("cache_gxen.npy", gxen)

    fixed = sitk.GetImageFromArray(prep(gxen)); fixed.SetSpacing((rg.R, rg.R))
    moving = sitk.GetImageFromArray(prep(gsd)); moving.SetSpacing((rg.R, rg.R))

    def run(angle_rad):
        init = sitk.CenteredTransformInitializer(
            fixed, moving, sitk.Euler2DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY)
        e = sitk.Euler2DTransform(init); e.SetAngle(angle_rad)
        R = sitk.ImageRegistrationMethod()
        R.SetMetricAsMattesMutualInformation(50)
        R.SetMetricSamplingStrategy(R.RANDOM); R.SetMetricSamplingPercentage(0.2, seed=1)
        R.SetInterpolator(sitk.sitkLinear)
        R.SetOptimizerAsRegularStepGradientDescent(2.0, 1e-4, 300)
        R.SetOptimizerScalesFromPhysicalShift()
        R.SetShrinkFactorsPerLevel([4, 2, 1])
        R.SetSmoothingSigmasPerLevel([2, 1, 0])
        R.SetInitialTransform(e, inPlace=False)
        t = R.Execute(fixed, moving)
        return t, R.GetMetricValue()

    best = None
    for deg in range(0, 360, 30):
        try:
            t, m = run(np.deg2rad(deg))
            if best is None or m < best[1]:
                best = (t, m, deg)
            print(f"  init {deg:3d} deg -> MI metric {m:.4f}")
        except Exception as ex:
            print(f"  init {deg:3d} deg failed: {ex}")
    t, m, deg0 = best
    print(f"BEST init {deg0} deg  MI {m:.4f}  final angle {np.rad2deg(t.GetParameters()[0]):.1f} deg")

    res = sitk.Resample(moving, fixed, t, sitk.sitkLinear, 0.0)
    aligned = sitk.GetArrayFromImage(res)
    np.save("cache_aligned_mi.npy", aligned)

    # structural agreement vs the old NCC-rigid
    from scipy.stats import spearmanr
    from scipy.ndimage import gaussian_filter
    both = (gxen > 0.05*gxen.max()) & (aligned > 0.05*aligned.max())
    rho = spearmanr(gaussian_filter(gxen,3)[both], gaussian_filter(aligned,3)[both]).statistic
    print(f"MI-rigid Spearman (60um): {rho:.2f}  over {both.sum():,} bins")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    vmx = np.percentile(gxen[gxen>0],99); vms = np.percentile(aligned[aligned>0],99)
    fig, ax = plt.subplots(1,3,figsize=(18,6))
    ax[0].imshow(gxen,origin="lower",cmap="magma",vmax=vmx); ax[0].set_title("Xenium (ground truth)")
    ax[1].imshow(aligned,origin="lower",cmap="magma",vmax=vms); ax[1].set_title("StarDist H&E (MI-registered)")
    ov=np.zeros((*gxen.shape,3)); ov[...,1]=np.clip(gxen/vmx,0,1); ov[...,0]=ov[...,2]=np.clip(aligned/(vms+1e-9),0,1)
    ax[2].imshow(ov,origin="lower"); ax[2].set_title(f"Overlay (Spearman {rho:.2f})")
    fig.savefig("dev_mi.png",dpi=110,bbox_inches="tight"); print("saved dev_mi.png")

if __name__ == "__main__":
    main()
