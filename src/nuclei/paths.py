"""Repo-root-anchored paths.

Every path in this project resolves from the location of this file, not from the
current working directory. Scripts can therefore be run from anywhere.

Layout:
  data/     immutable inputs (never written to)
  results/  everything derived: cache/, figures/, tables/
  models/   ONNX exports (gitignored, regenerable via gpu_stardist.py --export)
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA = os.path.join(ROOT, "data")
RESULTS = os.path.join(ROOT, "results")
MODELS = os.path.join(ROOT, "models")
NOTEBOOKS = os.path.join(ROOT, "notebooks")

CACHE = os.path.join(RESULTS, "cache")
FIGURES = os.path.join(RESULTS, "figures")
TABLES = os.path.join(RESULTS, "tables")

# --- inputs -----------------------------------------------------------------
# The two centroid CSVs are segmentation *outputs*, but every downstream script
# consumes them as inputs and neither is ever rewritten, so they live in data/.
# prob002 has no producer in this repo at all -- treat it as external.
STARDIST_CSV = os.path.join(DATA, "stardist", "all_nuclei_centroids_scale2_prob002_nms04.csv")
STARDIST_CSV_PROB038 = os.path.join(DATA, "stardist", "all_nuclei_centroids_scale2_prob038_nms04.csv")

XENIUM_CSV = os.path.join(DATA, "xenium", "Xenium_Rep1_cells.csv.gz")
XENIUM_CSV_REP2 = os.path.join(DATA, "xenium", "Xenium_Rep2_cells.csv.gz")

# 1.27 GB, gitignored. Must be re-downloaded after a fresh clone:
# cf.10xgenomics.com/samples/spatial-exp/2.0.0/CytAssist_FFPE_Human_Breast_Cancer/
TIF = os.path.join(DATA, "images", "CytAssist_FFPE_Human_Breast_Cancer_tissue_image.tif")

VISIUM = os.path.join(DATA, "visium")
SCALEFACTORS = os.path.join(VISIUM, "spatial", "scalefactors_json.json")
HIRES_IMAGE = os.path.join(VISIUM, "spatial", "tissue_hires_image.png")

NOTEBOOK = os.path.join(NOTEBOOKS, "evaluation_stardist_vs_xenium.ipynb")


def table(name):
    """Path for a derived results table, e.g. table('merge_sweep_results.csv')."""
    return os.path.join(TABLES, name)


def figure(name):
    """Path for a derived figure, e.g. figure('fig_merge_sweep.png')."""
    return os.path.join(FIGURES, name)


def cache(name):
    """Path for a derived cache artifact, e.g. cache('sd_grid.npy')."""
    return os.path.join(CACHE, name)
