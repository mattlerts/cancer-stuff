# cancer-stuff

Cancer research project (human breast). We run **nuclei segmentation on a Visium H&E
whole-slide image** and assess whether it's accurate.

## Goal

Evaluate the accuracy of the current StarDist nuclei segmentation on the Visium H&E.
The primary external reference is the **Xenium nucleus segmentation** from the 10x
Xenium human breast preview dataset
(https://www.10xgenomics.com/products/xenium-in-situ/preview-dataset-human-breast).

Key caveat driving the method: the Xenium sample is a **different, adjacent tissue
slice**, not the same physical section. So we cannot do 1:1 spatial matching of nuclei.
The comparison is **distributional** — nuclei *density* (per mm²) and detection
characteristics should be similar if the StarDist segmentation is accurate.

## Current state

The current deliverable is the corrected whole-slide segmentation
`data/stardist/all_nuclei_centroids_scale2_prob038_nms04.csv` (details below).

`evaluation_stardist_vs_xenium.ipynb` is **current and fully executed** (2026-08-06) against
both the prob002 and prob038 CSVs plus both Xenium replicates. It holds the whole comparison:
the four-way stats table, the merge sweep, the threshold sweep, masked-NCC registration, the
three-panel density maps, green/magenta overlays and the local-density hexbins. Every number
in its markdown is backed by computed cell output. Its five figures are also extracted to
`results/figures/nb_fig01..05.png`.

Execute it with nbclient (the `jupyter` CLI dispatch is broken in this env), setting the
resource path to `notebooks/` — cell 1 does `sys.path.insert(0, dirname(getcwd())/"src")` and
so requires cwd to be `notebooks/`:
`uv run --with numpy --with pandas --with scipy --with matplotlib --with scikit-image --with nbformat --with nbclient --with ipykernel python <runner>.py`

### Layout

```
src/nuclei/   importable modules only: paths.py, register.py, gpu_stardist.py, prob_sweep2.py
scripts/      hand-run entry points (nothing imports these)
archive/      superseded work, kept for provenance -- see archive/README.md
notebooks/    evaluation_stardist_vs_xenium.ipynb
data/         immutable inputs: stardist/ xenium/ visium/ images/
results/      ALL derived output: cache/ figures/ tables/
models/onnx/  ONNX exports (gitignored, regenerable)
```

**`src/nuclei/paths.py` is the single source of truth for every path**, anchored to the repo
root via `__file__`. Scripts can be run from any working directory and their outputs still
land in `results/`. Never reintroduce a bare relative path — add a constant or use
`paths.table()` / `paths.figure()` / `paths.cache()`.

Scripts reach the package with a three-line header that puts `src/` on `sys.path`; modules
inside the package use `from . import paths` with a fallback for direct execution. Run
scripts by path, e.g. `python scripts/merge_sweep.py`.

Code. Only `register.py`, `gpu_stardist.py` and `prob_sweep2.py` are ever imported;
everything else is a standalone entry point.

*Current — segmentation and threshold calibration:*
- `scripts/segment_fullslide.py` — whole-slide GPU segmentation; produced the prob038 deliverable.
- `src/nuclei/gpu_stardist.py` — `GpuStarDist(precision=...).predict()`, the ONNX/CUDA forward pass.
  Imported by `segment_fullslide.py`, `prob_sweep2_gpu.py`, `gpu_bench.py`.
  `--export` regenerates `models/onnx/` (gitignored).
- `src/nuclei/prob_sweep2.py` (CPU/TF) and `scripts/prob_sweep2_gpu.py` (ONNX/GPU) — the 16-tile stratified
  threshold sweep. The GPU one imports the CPU one for constants and tile selection.
- `scripts/merge_sweep.py` — the merge-radius test that ruled out NMS/splitting. CSV-only, no GPU.
- `scripts/gpu_bench.py` — one-off precision A/B; its conclusion (TF32 is safe) is already baked
  into the defaults elsewhere.

*Current — the evaluation notebook:*
- `src/nuclei/register.py` — density rasterisation + masked-NCC registration; the only local module
  the notebook imports.
- `scripts/build_notebook.py` — regenerates the notebook; re-execute with nbconvert's
  ExecutePreprocessor (the `jupyter` CLI dispatch is broken in this env).
- `scripts/to_pdf.py` — notebook → PDF. Needs pypandoc + xelatex; has never been run successfully.

*Superseded — kept for provenance, don't build on these:*
- `archive/prob_sweep.py` — v1 sweep, method documented as wrong (see below). Its outputs
  `prob_sweep_results.csv` / `fig_prob_sweep.png` are the invalid numbers.
- `archive/compare_segmentation.py` + `archive/make_figures.py` — the earlier global density/NN analysis;
  the notebook now re-implements this inline. Their `.npy` and figure outputs are stale.
- `archive/mi_register.py`, `archive/dev_nonrigid.py` — alternative registrations (mutual information,
  TV-L1 optical flow) that were tried and not adopted; the notebook still uses masked-NCC.
- `archive/stardist_smoke_test.py` — install check for the retired `.venv-stardist`. Note it prints
  `SMOKE TEST PASSED` unconditionally, so it proves less than it claims.

There are **no tests and no CI**; verification is by eye. Only `merge_sweep.py` sanity-checks
the input CSV, though the conventions below ask every script to. The µm/px scale constant is
copy-pasted across five files and has already drifted (exact `55.0/127.8358082731091` in
`register.py`/`compare_segmentation.py`/`merge_sweep.py`, rounded `0.4302` in the sweeps) —
worth consolidating before the next round of analysis.

**Finding: the `prob_thresh=0.02` StarDist run over-segments (~2.7–3.6× denser than
Xenium).** See [[stardist-prob002-oversegmentation]]. Spatially it detects the right
architecture (structures align after registration); it just detects too many.

**Over-segmentation question is now RESOLVED — it's threshold-driven, not NMS/splitting.**
An in-silico merge sweep (`merge_sweep.py`, outputs `merge_sweep_results.csv` /
`fig_merge_sweep.png`) tested collapsing near-duplicate detections at increasing radii: the
<3µm duplicate signature clears by merge radius ~3µm (removing only ~61k of 488k points),
but density doesn't reach Xenium's value until r≈5–6µm — a radius that would merge
genuinely distinct nuclei. So tighter NMS cannot fix this; `prob_thresh` is the correct
lever, not merge/NMS radius.

**Corrected threshold: `prob_thresh ≈ 0.38`.** Found via a 16-tile stratified sweep with
global-percentile normalization (`prob_sweep2.py` = CPU/TF, `prob_sweep2_gpu.py` =
ONNX/GPU; outputs `prob_sweep2_gpu_results.csv` / `fig_prob_sweep2_gpu.png`). Weighted
density crosses Xenium's 4041/mm² at `prob_thresh` 0.368; the bias-robust
relative-reduction factor crosses at 0.390. The earlier `prob_sweep.py` (v1) sweep is
superseded/flawed: it sampled only the densest tiles (1.6× over-dense) and normalized each
crop independently, giving a −29.9% validation error. v2 fixed both — validation is now
+3.4%, and the weighted density at `prob_thresh=0.02` reproduces the known slide-wide
10,843/mm² to within 3.2%.

**NEW DELIVERABLE — corrected whole-slide segmentation:**
`all_nuclei_centroids_scale2_prob038_nms04.csv`. 173,835 nuclei (2.81× fewer than the
original 487,828), density 3,935–3,941/mm² vs Xenium's 4,041 (within 2.6%), median NN
6.26µm, frac<3µm 1.97%, coordinate range x[33.0, 19447.0] y[2.0, 21535.0]. Same `x,y`
full-res-pixel format as the original CSV, so existing scripts consume it directly.
Produced by `segment_fullslide.py` in 8.7 min on GPU (459 tiles processed, 69 background
tiles skipped, 1024px tiles with 128px overlap, claim-rectangle partitioning + cross-tile
merge at 4µm). The original prob002 CSV remains immutable.

**IMPORTANT UNRESOLVED CAVEAT: no single `prob_thresh` matches both Xenium metrics at
once.** At ~0.37, density matches (4041/mm²) but median NN is 6.9µm vs Xenium's 9.43µm. At
the model default 0.6925, median NN matches (9.35 vs 9.43µm) but density is only
2080/mm², about half Xenium's. This means the two modalities are not counting the same
objects — Xenium only calls a cell where transcripts are detected, so transcript-poor
nuclei go uncounted, while StarDist sees every haematoxylin-stained nucleus. **Treat
Xenium as a conservative reference, not absolute ground truth. Do not keep hunting for a
magic threshold.**

Env note: `C:\Python314` no longer exists. Both `python` and `python3` on PATH now
resolve to Microsoft Store shims with NO numpy/pandas/scipy. The working approach is
`uv` (at `C:\Users\mlertsmi\.local\bin\uv.exe`). Verified command:
`uv run --quiet --with numpy --with pandas --with scipy --with matplotlib --with scikit-image python <script>.py`
resolves numpy 2.5.1, pandas 3.0.5, scipy 1.18.0.

### Next steps

1. ~~Regenerate the notebook against the prob038 CSV.~~ **Done 2026-08-06** — `build_notebook.py`
   reads both CSVs from `paths.py` and the notebook is executed with figures embedded.
2. Hand-annotate a few H&E patches. It is the only reference that counts the same objects
   StarDist does, and the only way to settle whether the true threshold is nearer 0.38 or the
   0.6925 default (see the density-vs-spacing caveat above).
3. Export nucleus areas alongside centroids from `segment_fullslide.py`, and eyeball a few
   crops of the segmentation drawn on the H&E. **Nobody has yet visually inspected a single
   segmented nucleus** — the whole evaluation is point-pattern statistics on centroids, so it
   validates counts and positions but says nothing about boundary quality. Xenium's
   `nucleus_area` (median 33.2 µm², equiv. diameter 6.51 µm) is waiting as a comparison.
4. Delete or archive the invalid v1 sweep outputs (`prob_sweep_results.csv`,
   `fig_prob_sweep.png`) so they can't be mistaken for current results.
5. Consolidate the duplicated µm/px, bin-size and Xenium-reference constants before adding
   any new analysis — they are already inconsistent across files.

### Data

`all_nuclei_centroids_scale2_prob002_nms04.csv`
- 487,828 rows, two columns: `x,y` — float pixel coordinates of detected nuclei centroids.
- Coordinate extent: x ∈ [33.7, 19466.2], y ∈ [2.2, 21537.0]. So the source image is
  roughly 19.5k × 21.5k px at this scale.
- ~15 MB. Large enough that you should stream/chunk it (e.g. pandas `read_csv` is fine,
  but avoid loading it repeatedly in tight loops).

What the filename encodes (detection parameters, not data columns):
- `scale2` — the image pyramid level / downsample the detector ran at.
- `prob002` — probability threshold 0.02 (keep detections above this confidence).
- `nms04` — non-max-suppression threshold 0.4 (how aggressively overlapping
  detections are merged).

Confirmed provenance: produced by **StarDist** on the Visium CytAssist H&E with
`prob_thresh=0.02`, `nms_thresh=0.4`, `scale=2.0`. The detection pipeline itself is not
in this repo — treat the CSV as an external input.

**Scale is resolved: 1 pixel = 0.4302 µm.** The centroids are in Visium CytAssist
full-resolution H&E pixel space (NOT downsampled — `scale=2.0` was only StarDist's
internal resize; output coords are full-res). Derived from the Visium `scalefactors_json`
(a 55 µm spot = 127.836 px → 0.4302 µm/px) and confirmed because the reconstructed
full-res image size (19511 × 21571 px) matches the centroid bounding box to within 0.2%.
Paired Visium dataset: `CytAssist_FFPE_Human_Breast_Cancer` (spatial-exp/2.0.0).

`Xenium_Rep1_cells.csv.gz` — the comparison reference. Downloaded from
`cf.10xgenomics.com/samples/xenium/1.0.1/Xenium_FFPE_Human_Breast_Cancer_Rep1/`.
167,780 cells; columns include `x_centroid,y_centroid` (microns), `cell_area`,
`nucleus_area` (µm²), transcript counts. Bounding box 7523 × 5476 µm (41.2 mm²). One
centroid per cell ≈ per nucleus, so it's density-comparable to the StarDist nuclei.

**Key finding — the two bounding boxes are NOT the same field of view.** Aspect ratios
differ (StarDist 0.90 vs Xenium 1.37), so we cannot recover the H&E's µm/pixel by simply
matching bounding boxes, nor assume equal tissue areas. Xenium images a selected ROI; the
H&E likely covers a different/larger region. A real µm/pixel for the H&E (or the H&E
image/metadata) is the crux for any absolute nuclei/mm² comparison.

`__MACOSX/` is a macOS archive artifact and can be ignored or deleted.

`visium_spatial.tar.gz` contains: `spatial/tissue_hires_image.png` (1809×2000),
`spatial/aligned_tissue_image.jpg` (5426×6000), `spatial/cytassist_image.tiff`
(3000×3000), `tissue_positions.csv`, `scalefactors_json.json`, plus fiducial/detected
tissue JPGs. Scalefactors: `spot_diameter_fullres` 127.8358, `tissue_hires_scalef`
0.092717074, `regist_target_img_scalef` 0.2781512. 1809/0.092717 = 19511 px confirms the
full-res H&E is 19511 × 21571.

**The full-resolution H&E is present locally but NOT in git:**
`CytAssist_FFPE_Human_Breast_Cancer_tissue_image.tif` (1.27 GB, 19505 × 21571), downloaded
from `cf.10xgenomics.com/samples/spatial-exp/2.0.0/CytAssist_FFPE_Human_Breast_Cancer/` and
gitignored for size. It is what `segment_fullslide.py`, `prob_sweep2*.py` and `gpu_bench.py`
read — **anyone cloning this repo must re-download it before those scripts will run.** (The
next-best local image, `aligned_tissue_image.jpg` inside the archive, is a 3.6× downsample
at ~1.55 µm/px — about 4.5 px per nucleus, too coarse to segment.)

**Correction: the actual `2D_versatile_he` StarDist defaults are
`prob_thresh=0.6924782541382084`, `nms_thresh=0.3`** (verified via `model.thresholds`) —
not the ~0.48 previously assumed.

## Working environment

- Windows 11, PowerShell is the primary shell (a Bash tool is also available for POSIX
  scripts). Prefer forward-slash paths and cross-platform code.
- This is a git repository (branch `main`, initial commit 394f8fb "Initial commit:
  StarDist vs Xenium nuclei segmentation evaluation").
- No established language/toolchain yet. Python (pandas, numpy, scipy, scikit-image,
  matplotlib) is the natural fit for this kind of point-pattern / imaging work; pick it
  unless there's a reason not to, and note the choice when you do.
- **Run StarDist inference via ONNX Runtime, not TensorFlow.** TF/Keras on native Windows
  CPU takes ~300–560 s per 2048×2048 tile; the same network exported to ONNX takes 1.60 s
  on the CPU EP and 0.10 s on CUDA with TF32 — a ~2700× speedup, with detection counts
  IDENTICAL to CPU fp32 (verified 0.00% drift; TF32 is safe). Full-slide inference drops
  from ~40–60 hours to ~1–9 minutes. Code: `gpu_stardist.py` (exposes
  `GpuStarDist(precision=...).predict()`), `gpu_bench.py` (precision A/B). Env
  `.venv-gpu` (separate from `.venv-stardist`).
  - Gotcha: `onnxruntime-gpu` 1.28.0 links CUDA **13** (`cublasLt64_13.dll`); the
    `nvidia-*-cu12` wheels only provide `..._12.dll`, so the CUDA provider fails to load
    and ONNX Runtime SILENTLY falls back to CPU. Fix: install the cu13 wheels and register
    `site-packages/nvidia/cu13/bin/x86_64` via `os.add_dll_directory`. This was NOT a
    Blackwell/sm_120 issue. No WSL2 or admin needed.

## Conventions

- Keep the raw CSV immutable. Write derived data and outputs to separate files/folders
  so a rerun never depends on hand-edited inputs.
- Coordinates are (x, y) in pixels with y increasing downward (image convention). Watch
  for row/column vs x/y swaps when interfacing with array-indexed image code.
- This is research: favor small, inspectable, reproducible scripts over frameworks.
  Do the simplest thing that answers the question; don't build abstractions for analyses
  that don't exist yet.

## Working principles for this project

- Lead with the finding. When you finish an analysis, the first sentence should say what
  the result was, not narrate the steps.
- Validate at boundaries only — the CSV is an external input, so sanity-check it (row
  counts, coordinate ranges, NaNs) when you first load it in a new script. Trust your own
  intermediate code.
- When something non-obvious is learned or corrected (a wrong assumption about units, a
  confirmed pipeline detail, a preferred approach), record it as a memory note — one fact
  per file, with why it mattered — rather than letting it get lost in chat.
