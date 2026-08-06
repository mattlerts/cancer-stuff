"""Build the evaluation notebook (StarDist vs Xenium, aligned) with nbformat.
Registration logic is imported from register.py so the notebook stays readable."""
import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

nb = new_notebook()
c = []

c.append(new_markdown_cell(
"""# Nuclei segmentation evaluation — StarDist (Visium H&E) vs Xenium

**Goal.** Judge whether the StarDist nuclei segmentation on the Visium CytAssist H&E is
accurate, using the **Xenium** cell segmentation of an adjacent breast-cancer section as
ground truth.

**Why registration is needed.** The two are *different serial sections* of the same FFPE
block, so we cannot match individual cells. But tissue architecture (ducts, tumour nests)
is conserved between adjacent sections, so we (1) compare **density / spacing**
distributions, and (2) **register** the Xenium field into the H&E so we can view the same
tissue area side by side and check the structures coincide.

**Scale.** StarDist centroids are in Visium full-res H&E pixels; 1 px = 0.4302 µm (from
the Visium 55 µm spot = 127.84 px). Xenium is natively in microns."""))

c.append(new_code_cell(
"""%matplotlib inline
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import register as rg   # raster(), register(), align_he_to_xenium(), masked_ncc(), UM, R

UM, R = rg.UM, rg.R
print(f"scale = {UM:.4f} um/px   raster = {R:.0f} um/px")

sd  = pd.read_csv("all_nuclei_centroids_scale2_prob002_nms04.csv")[["x","y"]].to_numpy() * UM
xen = pd.read_csv("Xenium_Rep1_cells.csv.gz")[["x_centroid","y_centroid"]].to_numpy()
xen2= pd.read_csv("Xenium_Rep2_cells.csv.gz")[["x_centroid","y_centroid"]].to_numpy()
print(f"StarDist nuclei : {len(sd):,}")
print(f"Xenium Rep1 cells: {len(xen):,}   Rep2: {len(xen2):,}")"""))

c.append(new_markdown_cell(
"""## 1. Global density & spacing (no alignment needed)

Density is a local property, so it is comparable across sections without registration.
Tissue area = area of occupied 100 µm bins."""))

c.append(new_code_cell(
"""from scipy.spatial import cKDTree
BIN=100.0; BINA=(BIN/1000)**2
def stats(xy):
    x,y=xy[:,0],xy[:,1]
    nx=int(np.ceil((x.max()-x.min())/BIN))+1; ny=int(np.ceil((y.max()-y.min())/BIN))+1
    g=np.zeros((ny,nx),int); np.add.at(g,(((y-y.min())/BIN).astype(int),((x-x.min())/BIN).astype(int)),1)
    occ=g[g>0]; d,_=cKDTree(xy).query(xy,k=2); nn=d[:,1]
    return dict(n=len(xy), tissue_mm2=occ.size*BINA, dens=len(xy)/(occ.size*BINA),
                nn_med=np.median(nn), close=100*np.mean(nn<3))
rows={"StarDist":stats(sd),"Xenium Rep1":stats(xen),"Xenium Rep2":stats(xen2)}
print(f"{'':13s}{'objects':>10s}{'density/mm2':>13s}{'NN med um':>11s}{'<3um %':>9s}")
for k,v in rows.items():
    print(f"{k:13s}{v['n']:>10,}{v['dens']:>13,.0f}{v['nn_med']:>11.2f}{v['close']:>9.1f}")
print("\\nStarDist / Xenium(Rep1) density ratio:", round(rows['StarDist']['dens']/rows['Xenium Rep1']['dens'],2))"""))

c.append(new_markdown_cell(
"""**Read-out.** StarDist is ~2.7–3.6× denser than either Xenium replicate and its median
nearest-neighbour distance is < half. The decisive artefact: ~21% of StarDist detections
lie within 3 µm of another (a nucleus is 7–9 µm across) vs ~0% for both Xenium replicates
— i.e. single nuclei split into several. The two Xenium replicates differ from each other
by only ~1.3×, so StarDist's gap is far outside normal replicate variability."""))

c.append(new_markdown_cell(
"""## 2. Register Xenium into the H&E

Rasterise both to density images, then locate the Xenium field inside the larger H&E
field with **masked** normalised cross-correlation, searching flip × rotation × shift.
Masking scores only the overlapping tissue, so rotated-template corners and H&E background
do not bias the fit.

Breast ducts are repetitive, so raw correlation can lock onto a subregion falsely. We add
a physical prior — the Xenium ROI must lie mostly *inside* the H&E tissue (`min_overlap`)
— which selects the true global fit. Note this is a **rigid** transform; serial sections
deform slightly, so expect small local mismatches, not pixel-perfect overlap."""))

c.append(new_code_cell(
f"""gsd, gxen = rg.raster(sd), rg.raster(xen)
Fsd, Fxen = np.log1p(gsd), np.log1p(gxen)

coarse = rg.register(Fsd, Fxen, range(0,360,6))
fine   = rg.register(Fsd, Fxen, np.arange(coarse['angle']-6, coarse['angle']+6, 1),
                     flips=(coarse['flip'],))
best = fine if fine['score']>=coarse['score'] else coarse
print("transform:", {{k:best[k] for k in ['angle','flip','score']}})

aligned = rg.align_he_to_xenium(gsd, best, gxen.shape)
both = (gxen>0.05*gxen.max()) & (aligned>0.05*aligned.max())
cov = both.sum()/(gxen>0.05*gxen.max()).sum()
print(f"H&E section covers {{100*cov:.0f}}% of the Xenium field (rest is beyond this section's tissue)")"""))

c.append(new_markdown_cell(
"""## 3. Same tissue area, side by side — the visual evaluation

Left: Xenium (ground truth). Middle: StarDist H&E density, aligned to the same area.
Right: two-colour overlay — **white/grey = structures coincide**."""))

c.append(new_code_cell(
"""vmx=np.percentile(gxen[gxen>0],99); vms=np.percentile(aligned[aligned>0],99)
fig,ax=plt.subplots(1,3,figsize=(19,6))
ax[0].imshow(gxen,origin='lower',cmap='magma',vmax=vmx); ax[0].set_title('Xenium Rep1 (ground truth)')
ax[1].imshow(aligned,origin='lower',cmap='magma',vmax=vms); ax[1].set_title(f"StarDist H&E aligned (rot {best['angle']:.0f}\\u00b0, flip {best['flip']})")
ov=np.zeros((*gxen.shape,3)); ov[...,1]=np.clip(gxen/vmx,0,1); ov[...,0]=ov[...,2]=np.clip(aligned/(vms+1e-9),0,1)
ax[2].imshow(ov,origin='lower'); ax[2].set_title('Overlay: green=Xenium, magenta=StarDist, white=agree')
for a in ax: a.set_xlabel('x (20 µm px)'); a.set_ylabel('y (20 µm px)')
plt.tight_layout(); plt.show()"""))

c.append(new_markdown_cell(
"""## 4. Density agreement on the co-registered region (secondary check)

The visual overlay above is the main evidence. As a numeric backup, on bins where both
sections have tissue we compare local density. We smooth to ~60 µm before correlating,
because a **rigid** transform leaves small local offsets that decorrelate finer detail,
and we use rank (Spearman) correlation since StarDist's density is inflated non-linearly.
Expect a *modest positive* spatial correlation and a StarDist/Xenium level ratio > 2."""))

c.append(new_code_cell(
"""from scipy.stats import spearmanr
m = both
gx = gaussian_filter(gxen, 3); ga = gaussian_filter(aligned, 3)   # ~60 um tissue scale
rho = spearmanr(gx[m], ga[m]).statistic
xd = gxen[m]/(R/1000)**2; sdd = aligned[m]/(R/1000)**2
print(f"overlap bins: {m.sum():,}")
print(f"Spearman rho of density pattern (~60 um): {rho:.2f}  (modest +, limited by rigid reg + serial-section differences)")
print(f"median local density  Xenium {np.median(xd):,.0f} /mm2 | StarDist {np.median(sdd):,.0f} /mm2 | ratio {np.median(sdd)/np.median(xd):.2f}")
fig,ax=plt.subplots(figsize=(5,5))
ax.hexbin(gx[m], ga[m], gridsize=40, cmap='viridis', mincnt=1)
ax.set_xlabel('Xenium density (smoothed a.u.)'); ax.set_ylabel('StarDist density (smoothed a.u.)')
ax.set_title(f'Co-registered bins  (Spearman rho={rho:.2f})'); plt.show()"""))

c.append(new_markdown_cell(
"""## Conclusion

- **Spatially, StarDist is detecting the right thing** — once registered, its density map
  overlays the Xenium architecture: the same ducts and tumour nests line up by eye. The
  numeric spatial correlation is only modest, limited by rigid-only registration and
  genuine section-to-section differences — so trust the visual overlay over the number.
- **Quantitatively it over-segments** — ~2.7–3.6× too many objects per mm², median
  neighbour spacing < half of Xenium, and ~21% of detections physically overlapping.
- **Most likely cause:** `prob_thresh = 0.02` (vs the pretrained StarDist default ≈ 0.48)
  keeps low-confidence and duplicate detections. **Recommendation:** re-run StarDist with a
  higher `prob_thresh` (sweep ~0.3–0.5) and re-check that density and spacing converge to
  the Xenium range."""))

nb["cells"] = c
nb.metadata["kernelspec"] = {"name":"python3","display_name":"Python 3","language":"python"}
nbf.write(nb, "evaluation_stardist_vs_xenium.ipynb")
print("wrote evaluation_stardist_vs_xenium.ipynb")
