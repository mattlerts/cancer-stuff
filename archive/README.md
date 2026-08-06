# Archived scripts

Superseded work, kept because it records what was tried and why the current approach
looks the way it does. Nothing here is on the live path.

**These scripts still use bare CWD-relative paths and were NOT updated during the
restructure.** They will not run from their current location. To run one, either move it
back to the repo root alongside the data, or update its paths the way `scripts/` does
(insert `src/` on `sys.path`, then `from nuclei import paths`).

| Script | Why it was retired |
|---|---|
| `prob_sweep.py` | v1 threshold sweep. Sampled only the densest tiles (1.6x over-dense) and normalized each crop independently, giving a -29.9% validation error. Replaced by `src/nuclei/prob_sweep2.py`. Its outputs `results/tables/prob_sweep_results.csv` and `results/figures/fig_prob_sweep.png` are the **invalid** numbers -- don't cite them. |
| `compare_segmentation.py` | The earlier global density/NN analysis. The notebook now re-implements this inline. Its `.npy` outputs in `results/cache/` are stale. |
| `make_figures.py` | Plots `compare_segmentation.py`'s outputs. Note it hardcodes `BIN_AREA_MM2 = 0.01` rather than deriving it, so it silently goes wrong if the bin size changes. |
| `mi_register.py` | Mutual-information rigid registration (SimpleITK). Tried, not adopted; the notebook still uses masked-NCC from `src/nuclei/register.py`. |
| `dev_nonrigid.py` | TV-L1 optical-flow non-rigid refinement. Same -- explored, not adopted. |
| `stardist_smoke_test.py` | Install check for the retired `.venv-stardist`. Prints `SMOKE TEST PASSED` unconditionally, so it proves less than it appears to. |

`results/cache/cache_aligned.npy` and `results/figures/dev_landmark.png` have **no producer
anywhere in the tree** -- they are residue from a script that no longer exists.
