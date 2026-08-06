"""Build (and optionally execute) the evaluation notebook with nbformat.

Regenerates `notebooks/evaluation_stardist_vs_xenium.ipynb`. Registration logic is
imported from `nuclei.register` so the notebook stays readable; the sweep result
tables are read from `results/tables/` (produced by merge_sweep.py and
prob_sweep2_gpu.py) and are never recomputed here -- those numbers are settled.

Run (the `jupyter` CLI dispatch is broken in this env, so --execute drives
nbconvert's ExecutePreprocessor API directly):

  uv run --quiet --with numpy --with pandas --with scipy --with matplotlib \
      --with scikit-image --with nbformat --with nbconvert --with ipykernel \
      python scripts/build_notebook.py --execute
"""
import os
import sys

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import nbformat as nbf
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell
from nuclei import paths

nb = new_notebook()
c = []

# ---------------------------------------------------------------- headline
c.append(new_markdown_cell(
"""# Nuclei segmentation on the Visium H&E — evaluation and correction

## Finding

**The original StarDist run over-detected nuclei by 2.68x, the cause was the
probability threshold (not over-splitting), and re-segmenting the whole slide at
`prob_thresh = 0.38` brings the count to within 2.5% of the Xenium reference**
(3,941/mm²; this figure is sensitive to the 100 µm tissue-binning grid origin at the
~0.15% level — 3,935–3,941/mm² depending on grid offset — so read the agreement as
"within ~2.5–2.6%", not to false precision).

| | objects | nuclei / mm² | median NN (µm) | frac < 3 µm |
|---|---|---|---|---|
| StarDist `prob=0.02` (original) | 487,828 | 10,843 | 4.10 | 21.4% |
| **StarDist `prob=0.38` (corrected)** | **173,835** | **3,941** | **6.26** | **1.97%** |
| Xenium Rep1 (reference) | 167,780 | 4,041 | 9.43 | 0.0% |

## Caveat — read this before quoting the result

**No single `prob_thresh` matches both Xenium metrics.** At ~0.37 the *density*
matches but median nearest-neighbour spacing is 6.9 µm vs Xenium's 9.43 µm. At the
model default 0.6925 the *spacing* matches (9.35 µm) but density falls to
2,080/mm² — about half Xenium's.

That gap is not a tuning failure; **the two modalities are not counting the same
objects.** Xenium calls a cell only where transcripts are detected, so
transcript-poor nuclei (stromal, necrotic, poorly permeabilised) are never counted.
StarDist sees every haematoxylin-stained nucleus. **Xenium is therefore a
*conservative* reference, not absolute ground truth** — a real undercount is
expected in the Xenium column.

Combined with the fact that the Xenium sample is a **different, adjacent tissue
section** (so no 1:1 nucleus matching is possible at all), the honest claim for the
corrected segmentation is:

> **density-matched against a conservative reference** — *not* "validated against
> ground truth".

See §6 for the full statement of this caveat.

---

**Scale.** StarDist centroids are in Visium full-res H&E pixels; 1 px = 0.4302 µm
(from the Visium 55 µm spot = 127.84 px). Xenium is natively in microns."""))

c.append(new_code_cell(
"""%matplotlib inline
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), "src"))
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from nuclei import paths
from nuclei import register as rg   # raster(), register(), align_he_to_xenium(), masked_ncc(), UM, R

UM, R = rg.UM, rg.R
print(f"scale = {UM:.4f} um/px   raster = {R:.0f} um/px")

sd02 = pd.read_csv(paths.STARDIST_CSV)[["x","y"]].to_numpy() * UM
sd38 = pd.read_csv(paths.STARDIST_CSV_PROB038)[["x","y"]].to_numpy() * UM
xen  = pd.read_csv(paths.XENIUM_CSV)[["x_centroid","y_centroid"]].to_numpy()
xen2 = pd.read_csv(paths.XENIUM_CSV_REP2)[["x_centroid","y_centroid"]].to_numpy()

# boundary validation (these CSVs are external inputs)
for name, a in [("prob002", sd02), ("prob038", sd38), ("XenRep1", xen), ("XenRep2", xen2)]:
    assert np.isfinite(a).all(), f"{name} has NaN/inf"
    print(f"{name:8s} n={len(a):>8,}  x[{a[:,0].min():8.1f},{a[:,0].max():9.1f}] um"
          f"  y[{a[:,1].min():8.1f},{a[:,1].max():9.1f}] um")"""))

# ---------------------------------------------------------------- 1. global stats
c.append(new_markdown_cell(
"""## 1. Global density & spacing

Density is a *local* property, so it is comparable across serial sections without
any registration. Tissue area = area of occupied 100 µm bins (the same convention
used throughout the project)."""))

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

rows={"StarDist p=0.02":stats(sd02), "StarDist p=0.38":stats(sd38),
      "Xenium Rep1":stats(xen), "Xenium Rep2":stats(xen2)}
print(f"{'':17s}{'objects':>10s}{'tissue mm2':>12s}{'density/mm2':>13s}{'NN med um':>11s}{'<3um %':>9s}")
for k,v in rows.items():
    print(f"{k:17s}{v['n']:>10,}{v['tissue_mm2']:>12,.1f}{v['dens']:>13,.0f}{v['nn_med']:>11.2f}{v['close']:>9.2f}")

xr = rows['Xenium Rep1']['dens']
print(f"\\ndensity vs Xenium Rep1:  p=0.02 -> {rows['StarDist p=0.02']['dens']/xr:.2f}x"
      f"   |   p=0.38 -> {rows['StarDist p=0.38']['dens']/xr:.3f}x"
      f"  ({100*(rows['StarDist p=0.38']['dens']/xr-1):+.1f}%)")"""))

c.append(new_markdown_cell(
"""**Read-out.** The original `prob=0.02` run is **2.68x** denser than Xenium Rep1,
with median nearest-neighbour spacing less than half (4.10 vs 9.43 µm) and a
decisive artefact: **21.4% of detections lie within 3 µm of another** — a nucleus is
7–9 µm across — vs **0.0%** in both Xenium replicates. The two Xenium replicates
differ from each other by only ~1.3x, so the gap is far outside replicate
variability.

The corrected `prob=0.38` run lands at **3,941/mm², 2.5% below Xenium**, and the
sub-3 µm duplicate fraction collapses from 21.4% to 1.97%. Median NN spacing
improves to 6.26 µm but does **not** reach 9.43 µm — see §6."""))

# ---------------------------------------------------------------- 2. merge sweep
c.append(new_markdown_cell(
"""## 2. Is it splitting, or is it the threshold?

Before blaming the threshold, rule out the alternative: that `prob=0.02` finds
roughly the right *nuclei* but splits each one into several detections — i.e. an
NMS problem. `scripts/merge_sweep.py` tests this directly by simulating a stronger
NMS: cluster centroids with connected components over a distance graph (edge if
closer than *r*), replace each cluster by its centroid, and sweep *r*.

If splitting were the whole story, density and spacing would both reach the Xenium
values at the **same**, small *r*."""))

c.append(new_code_cell(
"""ms = pd.read_csv(paths.table("merge_sweep_results.csv"))
XEN_D, XEN_NN = rows['Xenium Rep1']['dens'], rows['Xenium Rep1']['nn_med']
display(ms.round(3))

fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
ax[0].plot(ms.r_um, ms.density_per_mm2, 'o-'); ax[0].axhline(XEN_D, color='crimson', ls='--', label='Xenium Rep1')
ax[0].set_ylabel('density / mm$^2$'); ax[0].legend()
ax[1].plot(ms.r_um, ms.nn_median_um, 'o-'); ax[1].axhline(XEN_NN, color='crimson', ls='--')
ax[1].set_ylabel('median NN (µm)')
ax[2].plot(ms.r_um, 100*ms.frac_nn_lt3um, 'o-'); ax[2].axhline(0, color='crimson', ls='--')
ax[2].set_ylabel('% detections < 3 µm apart')
for a in ax: a.set_xlabel('merge radius r (µm)'); a.grid(alpha=.3)
fig.suptitle('In-silico merge sweep on the prob=0.02 detections', y=1.02)
plt.tight_layout(); plt.show()

r3 = ms.loc[ms.r_um==3].iloc[0]; r0 = ms.loc[ms.r_um==0].iloc[0]
print(f"r=3 um: removes {int(r0.n-r3.n):,} of {int(r0.n):,} points ({100*(r0.n-r3.n)/r0.n:.1f}%);"
      f" frac<3um {100*r0.frac_nn_lt3um:.1f}% -> {100*r3.frac_nn_lt3um:.3f}%;"
      f" density still {r3.density_per_mm2/XEN_D:.2f}x Xenium")"""))

c.append(new_markdown_cell(
"""**Read-out: the over-detection is threshold-driven, not a splitting artefact.**

The duplicate signature is real, and it clears early — by **r ≈ 3 µm** the sub-3 µm
fraction has fallen from 21.4% to ~0.15%, and getting there removes only
**~61k of 488k** points (12.5%). But at that radius density is still
**9,493/mm², 2.35x Xenium**. Density does not reach the Xenium level until
**r ≈ 5–6 µm** — a radius that merges centroids further apart than a nucleus
radius, i.e. it destroys genuinely distinct neighbouring nuclei rather than
un-splitting one.

So the bulk of the excess is *extra low-confidence detections*, not fragments. That
points at `prob_thresh`, and the fix is to re-derive it."""))

# ---------------------------------------------------------------- 3. prob sweep
c.append(new_markdown_cell(
"""## 3. Re-deriving the threshold

`scripts/prob_sweep2_gpu.py` re-runs StarDist (`2D_versatile_he`,
`nms_thresh=0.4`, `scale=2.0`) over **16 stratified tiles** of the
full-resolution H&E across a `prob_thresh` ladder. Two method points matter:

- **Global-percentile normalization.** Intensity normalization uses 1st/99.8th
  percentiles computed over the *whole slide*, not per crop. Per-crop normalization
  rescales sparse tiles and makes the threshold mean different things in different
  places.
- **Validation.** With that fixed, the sweep's held-out validation error is
  **+3.4%**, and the tile-weighted density at `prob=0.02` reproduces the known
  slide-wide 10,843/mm² to within **3.2%**. That agreement is what licenses reading
  a threshold off these tiles and applying it to the whole slide."""))

c.append(new_code_cell(
"""ps = pd.read_csv(paths.table("prob_sweep2_gpu_results.csv"))
display(ps[["prob_thresh","total_detections","weighted_density_per_mm2",
            "median_nn_um","frac_nn_lt_3um","relative_factor_vs_002"]].round(4))

known_002 = rows['StarDist p=0.02']['dens']
rep = ps.loc[ps.prob_thresh==0.02, 'weighted_density_per_mm2'].iloc[0]
print(f"sweep@0.02 = {rep:,.0f}/mm2 vs slide-wide {known_002:,.0f}/mm2 "
      f"({100*(rep/known_002-1):+.1f}%)  <- sanity check on the tile sample")

p, d = ps.prob_thresh.to_numpy(), ps.weighted_density_per_mm2.to_numpy()
cross = np.interp(-XEN_D, -d, p)   # density is monotonically decreasing in p
print(f"density crosses Xenium's {XEN_D:,.0f}/mm2 at prob_thresh = {cross:.3f}")

fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
ax[0].plot(p, d, 'o-', label='sweep (16 tiles, weighted)')
ax[0].axhline(XEN_D, color='crimson', ls='--', label=f'Xenium {XEN_D:,.0f}/mm$^2$')
ax[0].axvline(0.38, color='seagreen', ls=':', lw=2, label='chosen p=0.38')
ax[0].set_yscale('log'); ax[0].set_ylabel('density / mm$^2$'); ax[0].legend(fontsize=8)
ax[1].plot(p, ps.median_nn_um, 'o-', color='darkorange')
ax[1].axhline(XEN_NN, color='crimson', ls='--', label=f'Xenium {XEN_NN:.2f} µm')
ax[1].axvline(0.38, color='seagreen', ls=':', lw=2, label='chosen p=0.38')
ax[1].axvline(0.6925, color='slateblue', ls=':', lw=2, label='model default 0.6925')
ax[1].set_ylabel('median NN (µm)'); ax[1].legend(fontsize=8)
for a in ax: a.set_xlabel('prob_thresh'); a.grid(alpha=.3)
plt.tight_layout(); plt.show()"""))

c.append(new_markdown_cell(
"""**Read-out: the corrected threshold is `prob_thresh ≈ 0.38`.** Density crosses
Xenium's 4,041/mm² at **0.368**; the bias-robust *relative* factor (the sweep's
detection count relative to its own `prob=0.02` count, which cancels tile-sampling
bias) puts it at **0.390**. **0.38** is the midpoint, and that is what the
whole-slide re-run used.

Note in the right-hand panel that median NN spacing does **not** reach Xenium's
9.43 µm anywhere near 0.38 — it only gets there at the model default 0.6925. That
tension is §6."""))

# ---------------------------------------------------------------- 4. registration
c.append(new_markdown_cell(
"""## 4. Registering Xenium into the H&E

Density agreement is a scalar; it says nothing about *where* the nuclei are. To
check the segmentation finds the right tissue architecture, rasterise both point
sets to density images and locate the Xenium field inside the larger H&E field with
**masked** normalised cross-correlation, searching flip × rotation × shift. Masking
scores only the overlapping tissue, so rotated-template corners and H&E background
do not bias the fit.

Breast ducts are repetitive, so raw correlation can lock onto a subregion falsely.
A physical prior — the Xenium ROI must lie mostly *inside* the H&E tissue
(`min_overlap`) — selects the true global fit.

**This is a rigid transform.** Serial sections deform, so expect small local
mismatches, not pixel-perfect overlap. Trust the visual correspondence of
structures over any single correlation number."""))

c.append(new_code_cell(
"""# Rasterise on a COMMON grid so the p=0.02 and p=0.38 maps are pixel-comparable.
def raster_on(xy, x0, y0, ny, nx):
    g = np.zeros((ny, nx))
    ix = ((xy[:,0]-x0)/R).astype(int); iy = ((xy[:,1]-y0)/R).astype(int)
    ok = (ix>=0)&(ix<nx)&(iy>=0)&(iy<ny)
    np.add.at(g, (iy[ok], ix[ok]), 1)
    return gaussian_filter(g, 1.5)

x0, y0 = sd02[:,0].min(), sd02[:,1].min()
nx = int((sd02[:,0].max()-x0)/R)+1; ny = int((sd02[:,1].max()-y0)/R)+1
g02 = raster_on(sd02, x0, y0, ny, nx)
g38 = raster_on(sd38, x0, y0, ny, nx)
gxen = rg.raster(xen)
print("H&E raster", g02.shape, " Xenium raster", gxen.shape)

# Register using the ORIGINAL (denser, higher-SNR) map. The transform is a property
# of the tissue, so the same transform applies to the p=0.38 point set.
Fsd, Fxen = np.log1p(g02), np.log1p(gxen)
coarse = rg.register(Fsd, Fxen, range(0,360,6))
fine   = rg.register(Fsd, Fxen, np.arange(coarse['angle']-6, coarse['angle']+6, 1),
                     flips=(coarse['flip'],))
best = fine if fine['score']>=coarse['score'] else coarse
print("transform:", {k: best[k] for k in ['angle','flip','score']})

a02 = rg.align_he_to_xenium(g02, best, gxen.shape)
a38 = rg.align_he_to_xenium(g38, best, gxen.shape)
mx = gxen > 0.05*gxen.max()
both = mx & (a02 > 0.05*a02.max())
cov = both.sum()/mx.sum()
print(f"H&E section covers {100*cov:.0f}% of the Xenium field "
      f"(the rest lies beyond this section's tissue)")"""))

# ---------------------------------------------------------------- 5. maps
c.append(new_markdown_cell(
"""## 5. Same tissue area, side by side

Xenium (reference) vs the **original** and the **corrected** StarDist density, all
in the Xenium frame. The point of the third panel: the corrected run keeps the
architecture while shedding the excess — the ducts and tumour nests are in the same
places, at a level that now matches."""))

c.append(new_code_cell(
"""vmx = np.percentile(gxen[gxen>0], 99)
v02 = np.percentile(a02[a02>0], 99)
v38 = np.percentile(a38[a38>0], 99)

fig, ax = plt.subplots(1, 3, figsize=(19, 6))
ax[0].imshow(gxen, origin='lower', cmap='magma', vmax=vmx)
ax[0].set_title(f'Xenium Rep1 (reference)\\n{len(xen):,} cells, {rows["Xenium Rep1"]["dens"]:,.0f}/mm$^2$')
ax[1].imshow(a02, origin='lower', cmap='magma', vmax=v02)
ax[1].set_title(f'StarDist p=0.02 aligned (rot {best["angle"]:.0f}\\u00b0, flip {best["flip"]})\\n'
                f'{len(sd02):,} nuclei, {rows["StarDist p=0.02"]["dens"]:,.0f}/mm$^2$ '
                f'({rows["StarDist p=0.02"]["dens"]/XEN_D:.2f}x)')
ax[2].imshow(a38, origin='lower', cmap='magma', vmax=v38)
ax[2].set_title(f'StarDist p=0.38 aligned (corrected)\\n'
                f'{len(sd38):,} nuclei, {rows["StarDist p=0.38"]["dens"]:,.0f}/mm$^2$ '
                f'({rows["StarDist p=0.38"]["dens"]/XEN_D:.2f}x)')
for a in ax: a.set_xlabel('x (20 µm px)'); a.set_ylabel('y (20 µm px)')
plt.tight_layout(); plt.show()"""))

c.append(new_code_cell(
"""# Two-colour overlays: white/grey = structures coincide.
def overlay(gx, ga, vx, va):
    o = np.zeros((*gx.shape, 3))
    o[...,1] = np.clip(gx/vx, 0, 1)
    o[...,0] = o[...,2] = np.clip(ga/(va+1e-9), 0, 1)
    return o

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].imshow(overlay(gxen, a02, vmx, v02), origin='lower')
ax[0].set_title('Xenium (green) vs StarDist p=0.02 (magenta) — white = agree')
ax[1].imshow(overlay(gxen, a38, vmx, v38), origin='lower')
ax[1].set_title('Xenium (green) vs StarDist p=0.38 (magenta) — white = agree')
for a in ax: a.set_xlabel('x (20 µm px)'); a.set_ylabel('y (20 µm px)')
plt.tight_layout(); plt.show()"""))

c.append(new_markdown_cell(
"""**Read-out.** Spatially, StarDist was already detecting the right thing at
`p=0.02` — after registration its density map reproduces the Xenium architecture.
It simply detected too many. At `p=0.38` that architecture survives at a matched
level. Residual local disagreement is expected and not evidence against the
segmentation: the registration is **rigid only**, and these are genuinely
different serial sections."""))

# ---------------------------------------------------------------- 5b. numeric
c.append(new_markdown_cell(
"""### Numeric backup on the co-registered region

On bins where both sections have tissue, compare local density. Smooth to ~60 µm
before correlating (a rigid transform leaves small local offsets that decorrelate
finer detail) and use rank (Spearman) correlation. Expect a **modest positive**
spatial correlation — this is a secondary check, not the main evidence."""))

c.append(new_code_cell(
"""from scipy.stats import spearmanr
m = both
gx = gaussian_filter(gxen, 3)   # ~60 um tissue scale
for label, al in [("p=0.02", a02), ("p=0.38", a38)]:
    ga = gaussian_filter(al, 3)
    rho = spearmanr(gx[m], ga[m]).statistic
    xd = gxen[m]/(R/1000)**2; sdd = al[m]/(R/1000)**2
    print(f"{label}: Spearman rho={rho:.2f}   median local density "
          f"Xenium {np.median(xd):,.0f} vs StarDist {np.median(sdd):,.0f} /mm2 "
          f"(ratio {np.median(sdd)/max(np.median(xd),1e-9):.2f})")
print(f"\\noverlap bins: {m.sum():,}   "
      f"(rho is limited by rigid-only registration + serial-section differences)")

fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharex=True, sharey=True)
for a, (label, al) in zip(ax, [("p=0.02", a02), ("p=0.38", a38)]):
    ga = gaussian_filter(al, 3)
    a.hexbin(gx[m], ga[m], gridsize=40, cmap='viridis', mincnt=1)
    a.set_xlabel('Xenium density (smoothed a.u.)')
    a.set_title(f'{label}  (Spearman rho={spearmanr(gx[m], ga[m]).statistic:.2f})')
ax[0].set_ylabel('StarDist density (smoothed a.u.)')
plt.tight_layout(); plt.show()"""))

# ---------------------------------------------------------------- 6. caveat
c.append(new_markdown_cell(
"""## 6. The unresolved caveat

**No single `prob_thresh` matches both Xenium metrics, and this is not fixable by
further tuning.**

| threshold | density /mm² | vs Xenium | median NN µm | vs Xenium 9.43 µm |
|---|---|---|---|---|
| ~0.37 (density-matched) | ≈ 4,041 | **match** | 6.9 | too close |
| 0.6925 (model default) | 2,080 | **0.51x** | 9.35 | **match** |

Match the density and the nuclei sit too close together; match the spacing and you
count half as many. The threshold cannot satisfy both, because the two modalities
**are not counting the same objects**:

- **Xenium** assigns a cell only where transcripts are detected and can be
  segmented. Transcript-poor nuclei — stroma, low-count lymphocytes, necrotic or
  poorly permeabilised regions — are simply absent from its table. Its median NN of
  9.43 µm therefore partly reflects *missing* neighbours, not real spacing.
- **StarDist on H&E** sees every haematoxylin-stained nucleus regardless of
  transcriptional state, including densely packed lymphocytic and tumour regions
  where true nucleus-to-nucleus spacing genuinely is well under 9 µm.

A StarDist run that truly matched Xenium's spacing would have to be *missing* the
same nuclei Xenium misses — which is not what one wants from an H&E nuclei
segmentation.

**Xenium is a conservative reference, not absolute ground truth.** Layered on top
of that, it is an **adjacent section**, so no per-nucleus matching is possible and
even the density comparison assumes comparable tissue composition across the two
cuts.

**What can honestly be claimed:** the corrected `prob=0.38` segmentation is
**density-matched to within 2.5% of a conservative independent reference**, and
reproduces that reference's spatial architecture after registration. It is **not**
"validated against ground truth", and the residual NN-spacing gap should be
reported, not explained away. Settling it would require a directly annotated H&E —
manual nucleus counts on a handful of fields of *this* section — which no amount of
Xenium comparison can substitute for."""))

# ---------------------------------------------------------------- conclusion
c.append(new_markdown_cell(
"""## Conclusion

1. The original `all_nuclei_centroids_scale2_prob002_nms04.csv` (487,828 nuclei,
   10,843/mm²) **over-detects 2.68x** vs Xenium Rep1 (167,780 cells, 4,041/mm²);
   median NN 4.10 vs 9.43 µm, and 21.4% of detections within 3 µm of a neighbour vs
   0.0% in Xenium.
2. The excess is **threshold-driven, not an NMS/splitting artefact**: the duplicate
   signature clears at merge radius ~3 µm while removing only ~61k of 488k points,
   but density does not reach Xenium's until r ≈ 5–6 µm, which would merge
   genuinely distinct nuclei.
3. The corrected threshold is **`prob_thresh ≈ 0.38`** (density crossing at 0.368,
   bias-robust relative factor at 0.390), from a 16-tile stratified sweep with
   global-percentile normalization — validated at +3.4%, and reproducing the known
   slide-wide density at `p=0.02` to within 3.2%.
4. The whole-slide re-run **`all_nuclei_centroids_scale2_prob038_nms04.csv`** gives
   **173,835 nuclei, 3,941/mm² — within 2.5% of Xenium**; median NN 6.26 µm,
   frac<3 µm 1.97%. Spatially it retains the architecture the original run found.
5. **Caveat (§6):** density and NN spacing cannot both be matched, because Xenium
   only counts transcript-bearing cells. Xenium is a **conservative reference**, on
   an **adjacent section**. Claim "density-matched against a conservative
   reference", not "validated against ground truth"."""))

nb["cells"] = c
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, paths.NOTEBOOK)
print(f"wrote {paths.NOTEBOOK} ({len(c)} cells)")

if "--execute" in sys.argv:
    from nbconvert.preprocessors import ExecutePreprocessor
    nb2 = nbf.read(paths.NOTEBOOK, as_version=4)
    ep = ExecutePreprocessor(timeout=7200, kernel_name="python3")
    ep.preprocess(nb2, {"metadata": {"path": paths.NOTEBOOKS}})
    nbf.write(nb2, paths.NOTEBOOK)
    n_out = sum(len(cc.get("outputs", [])) for cc in nb2.cells)
    n_img = sum(1 for cc in nb2.cells for o in cc.get("outputs", [])
                if "image/png" in (o.get("data") or {}))
    n_err = sum(1 for cc in nb2.cells for o in cc.get("outputs", [])
                if o.get("output_type") == "error")
    print(f"executed: {n_out} outputs, {n_img} embedded PNG images, {n_err} errors")
