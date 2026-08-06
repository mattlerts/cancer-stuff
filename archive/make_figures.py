"""Figures for the StarDist-vs-Xenium density comparison. Run after compare_segmentation.py."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BIN_AREA_MM2 = 0.01  # 100um bin

sd = np.load("sd_grid.npy").astype(float) / BIN_AREA_MM2   # nuclei/mm^2 per bin
xen = np.load("xen_grid.npy").astype(float) / BIN_AREA_MM2
sd_nn = np.load("sd_nn.npy")
xen_nn = np.load("xen_nn.npy")

# --- density heatmaps (shared colour scale) ---
vmax = np.percentile(np.concatenate([sd[sd > 0], xen[xen > 0]]), 99)
fig, axes = plt.subplots(1, 2, figsize=(13, 6))
for ax, grid, title in [(axes[0], sd, "StarDist (Visium H&E)"),
                        (axes[1], xen, "Xenium Rep1 (reference)")]:
    m = np.ma.masked_where(grid == 0, grid)
    im = ax.imshow(m, origin="lower", cmap="magma", vmax=vmax, aspect="equal")
    ax.set_title(title)
    ax.set_xlabel("x (100 µm bins)")
    ax.set_ylabel("y (100 µm bins)")
fig.colorbar(im, ax=axes, shrink=0.8, label="nuclei / mm²")
fig.suptitle("Nuclei density — StarDist ~2.7× denser than Xenium", fontsize=13)
fig.savefig("fig_density_heatmaps.png", dpi=120, bbox_inches="tight")
plt.close(fig)

# --- nearest-neighbour distance distributions ---
fig, ax = plt.subplots(figsize=(8, 5))
bins = np.linspace(0, 25, 100)
ax.hist(sd_nn, bins=bins, density=True, alpha=0.6, label="StarDist", color="#c1272d")
ax.hist(xen_nn, bins=bins, density=True, alpha=0.6, label="Xenium", color="#0072b2")
ax.axvline(8, ls="--", c="k", lw=1)
ax.text(8.2, ax.get_ylim()[1]*0.9, "~typical nucleus\ndiameter (8 µm)", fontsize=8)
ax.set_xlabel("nearest-neighbour distance (µm)")
ax.set_ylabel("density")
ax.set_title("NN spacing: StarDist median 4.1 µm vs Xenium 9.4 µm\n"
             "21% of StarDist detections < 3 µm apart (overlapping → over-split)")
ax.legend()
fig.savefig("fig_nn_distance.png", dpi=120, bbox_inches="tight")
plt.close(fig)

print("Wrote fig_density_heatmaps.png and fig_nn_distance.png")
