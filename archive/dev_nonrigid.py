"""Test: non-rigid (optical-flow) refinement on top of the rigid alignment."""
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from skimage.registration import optical_flow_tvl1
from skimage.transform import warp
import register as rg

sd = pd.read_csv("all_nuclei_centroids_scale2_prob002_nms04.csv")[["x","y"]].to_numpy()*rg.UM
xen = pd.read_csv("Xenium_Rep1_cells.csv.gz")[["x_centroid","y_centroid"]].to_numpy()
gsd, gxen = rg.raster(sd), rg.raster(xen)
Fsd, Fxen = np.log1p(gsd), np.log1p(gxen)
c = rg.register(Fsd, Fxen, range(0,360,6))
b = rg.register(Fsd, Fxen, np.arange(c['angle']-6,c['angle']+6,1), flips=(c['flip'],))
b = b if b['score']>=c['score'] else c
aligned = rg.align_he_to_xenium(gsd, b, gxen.shape)

def norm01(a):
    a = a.astype(float); m = a > 0
    hi = np.percentile(a[m], 99) if m.any() else 1
    return np.clip(a/hi, 0, 1)
X, A = norm01(gxen), norm01(aligned)

# optical flow mapping A -> X (higher attachment = smoother/less aggressive warp)
v, u = optical_flow_tvl1(X, A, attachment=20, num_warp=5)
nr, nc = X.shape
rr, cc = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
A_reg = warp(A, np.array([rr+v, cc+u]), order=1, mode="constant")

both0 = (X>0.05)&(A>0.05); both1 = (X>0.05)&(A_reg>0.05)
from scipy.stats import spearmanr
from scipy.ndimage import gaussian_filter
r0 = spearmanr(gaussian_filter(X,2)[both0], gaussian_filter(A,2)[both0]).statistic
r1 = spearmanr(gaussian_filter(X,2)[both1], gaussian_filter(A_reg,2)[both1]).statistic
print(f"Spearman  rigid={r0:.2f}  +nonrigid={r1:.2f}")

def ov(g):
    o=np.zeros((*X.shape,3)); o[...,1]=X; o[...,0]=o[...,2]=g; return o
fig,ax=plt.subplots(1,3,figsize=(18,6))
ax[0].imshow(ov(A),origin="lower"); ax[0].set_title(f"Rigid only  (Spearman {r0:.2f})")
ax[1].imshow(ov(A_reg),origin="lower"); ax[1].set_title(f"Rigid + non-rigid  (Spearman {r1:.2f})")
ax[2].imshow(np.dstack([X,A_reg,X]),origin="lower"); ax[2].set_title("non-rigid overlay (g=Xenium, m=StarDist)")
fig.suptitle("green=Xenium, magenta=StarDist, white=agree")
fig.savefig("dev_nonrigid.png",dpi=110,bbox_inches="tight"); print("saved dev_nonrigid.png")
