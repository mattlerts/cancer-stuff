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

Evaluation done. Deliverable: `evaluation_stardist_vs_xenium.ipynb` (executed, figures
embedded) — side-by-side density maps of Xenium (ground truth) vs StarDist, registered to
the same tissue area, plus the density/spacing numbers.

Code:
- `register.py` — density rasterisation + masked-NCC registration (imported by the notebook).
- `build_notebook.py` — regenerates the notebook; re-execute with nbconvert's
  ExecutePreprocessor (the `jupyter` CLI dispatch is broken in this env).
- `compare_segmentation.py` + `make_figures.py` — the earlier global density/NN analysis.

**Finding: the `prob_thresh=0.02` StarDist run over-segments (~2.7–3.6× denser than
Xenium).** See [[stardist-prob002-oversegmentation]]. Spatially it detects the right
architecture (structures align after registration); it just detects too many. Likely fix:
raise `prob_thresh` toward the ~0.48 default.

Env note: two Pythons on PATH — use **`python`** (3.14, C:\Python314) which has
numpy/pandas/scipy/skimage/jupyter. `python3` (3.12 store build) does NOT.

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

## Working environment

- Windows 11, PowerShell is the primary shell (a Bash tool is also available for POSIX
  scripts). Prefer forward-slash paths and cross-platform code.
- **Not a git repository.** If version control would help, offer to `git init` first.
- No established language/toolchain yet. Python (pandas, numpy, scipy, scikit-image,
  matplotlib) is the natural fit for this kind of point-pattern / imaging work; pick it
  unless there's a reason not to, and note the choice when you do.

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
