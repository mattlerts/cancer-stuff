"""Importable modules for the StarDist-vs-Xenium nuclei work.

Only three things belong here: `register` (masked-NCC registration), `gpu_stardist`
(the ONNX/CUDA forward pass), and `prob_sweep2` (threshold sweep, imported by the GPU
sweep and by segment_fullslide for its constants and normalization). Everything else
is a standalone entry point under scripts/.
"""
