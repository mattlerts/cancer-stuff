"""
GPU forward pass for the pretrained StarDist `2D_versatile_he` network via
ONNX Runtime, on native Windows (no WSL2, no system CUDA toolkit, no admin).

Only the *network forward pass* moves to the GPU. StarDist's own
`_instances_from_prediction` (star-convex polygon NMS) is untouched, so
results stay numerically comparable to the CPU/Keras runs.

--------------------------------------------------------------------------
SETUP (reproducible from scratch)
--------------------------------------------------------------------------
A SEPARATE venv from `.venv-stardist` (which must not be disturbed):

    uv venv --python 3.11 .venv-gpu

    VIRTUAL_ENV=.venv-gpu uv pip install \
        tensorflow==2.21.0 stardist==0.9.2 csbdeep tifffile scipy "numpy<2.2" \
        tf2onnx==1.17.0 onnx==1.22.0 onnxruntime-gpu==1.28.0 \
        onnxconverter-common==1.16.0

    VIRTUAL_ENV=.venv-gpu uv pip install \
        nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cublas-cu12 \
        nvidia-cufft-cu12 nvidia-curand-cu12 nvidia-cuda-nvrtc-cu12

Resolved versions actually used here: numpy 2.1.3, scipy 1.17.1,
scikit-image 0.26.0, onnxruntime-gpu 1.28.0, onnx 1.22.0, tf2onnx 1.17.0,
onnxconverter-common 1.16.0, nvidia-cublas-cu12 12.9.2.10,
nvidia-cuda-runtime-cu12 12.9.79, nvidia-cuda-nvrtc-cu12 12.9.86,
nvidia-cudnn-cu12 9.24.0.43, nvidia-cufft-cu12 11.4.1.4,
nvidia-curand-cu12 10.3.10.19, nvidia-nvjitlink-cu12 12.9.86.
TensorFlow here is CPU-only (TF >= 2.11 has no native-Windows GPU support);
it is used ONLY to load the StarDist model object for post-processing and
for the one-off ONNX export.

--------------------------------------------------------------------------
EXPORT (one-off; already done, artefacts live in ./onnx/)
--------------------------------------------------------------------------
    .venv-gpu/Scripts/python.exe gpu_stardist.py --export

which does, internally:
    StarDist2D.from_pretrained("2D_versatile_he").keras_model.export(
        "onnx/saved_model_he")            # Keras 3 -> TF SavedModel
    python -m tf2onnx.convert --saved-model onnx/saved_model_he \
        --output onnx/stardist_he.onnx --opset 17
    # fp16 variant via onnxconverter_common.float16.convert_float_to_float16

(`tf2onnx` cannot consume a Keras 3 model object directly; the SavedModel
hop is required.)

--------------------------------------------------------------------------
USE
--------------------------------------------------------------------------
    from gpu_stardist import GpuStarDist
    g = GpuStarDist(precision="tf32")          # "fp32" | "tf32" | "fp16"
    prob, dist = g.predict(crop_norm)          # crop_norm: (Y,X,3) float32,
                                               # ALREADY zoomed & normalized
Then post-process exactly as on CPU:
    model._instances_from_prediction((1024,1024), prob, dist,
        prob_thresh=..., nms_thresh=0.4, scale=dict(Y=2.0,X=2.0),
        return_labels=False)

Benchmarks: `.venv-gpu/Scripts/python.exe gpu_bench.py`
"""
import os
import sys
import glob

import numpy as np

try:
    from . import paths
except ImportError:  # run as a script
    import os as _os, sys as _sys
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    import paths

ONNX_DIR = os.path.join(paths.MODELS, "onnx")
SAVED_MODEL = os.path.join(ONNX_DIR, "saved_model_he")
ONNX_FP32 = os.path.join(ONNX_DIR, "stardist_he.onnx")
ONNX_FP16 = os.path.join(ONNX_DIR, "stardist_he_fp16.onnx")


def _add_nvidia_dll_dirs():
    """Make the pip-installed CUDA/cuDNN DLLs findable by onnxruntime-gpu.

    The pip `nvidia-*-cu12` wheels drop their DLLs under
    site-packages/nvidia/<lib>/bin on Windows; ORT will not find them
    unless those directories are registered.
    """
    if os.name != "nt":
        return []
    import site
    roots = set(site.getsitepackages())
    roots.add(os.path.dirname(os.path.dirname(np.__file__)))
    added = []
    cands = []
    for root in roots:
        # CUDA 13 wheels nest DLLs one level deeper (nvidia/cu13/bin/x86_64);
        # they must come FIRST so the cu13 cublas/cudart win over any cu12 ones.
        cands += sorted(glob.glob(os.path.join(root, "nvidia", "*", "bin", "x86_64")))
        cands += sorted(glob.glob(os.path.join(root, "nvidia", "*", "bin")))
    for _root in [None]:
        for d in cands:
            if os.path.isdir(d):
                try:
                    os.add_dll_directory(d)
                except OSError:
                    pass
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
                added.append(d)
    return added


class GpuStarDist:
    """ONNX Runtime session wrapping the 2D_versatile_he forward pass.

    precision:
      "fp32" -- CUDA EP, TF32 disabled (strict fp32 math)
      "tf32" -- CUDA EP, TF32 tensor cores allowed (default, fastest fp32-ish)
      "fp16" -- CUDA EP on an fp16-converted graph (io kept fp32)
      "cpu"  -- CPU EP (baseline / fallback)
      "dml"  -- DirectML EP (requires onnxruntime-directml instead of -gpu)
    """

    def __init__(self, precision="tf32", onnx_fp32=ONNX_FP32, onnx_fp16=ONNX_FP16):
        _add_nvidia_dll_dirs()
        import onnxruntime as ort
        self.ort = ort
        self.precision = precision

        path = onnx_fp16 if precision == "fp16" else onnx_fp32
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} missing -- run `python gpu_stardist.py --export`")

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if precision == "cpu":
            providers = ["CPUExecutionProvider"]
        elif precision == "dml":
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            cuda_opts = {
                "device_id": 0,
                "cudnn_conv_algo_search": "EXHAUSTIVE",
                "use_tf32": 0 if precision == "fp32" else 1,
            }
            providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]

        self.sess = ort.InferenceSession(path, sess_options=so, providers=providers)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_names = [o.name for o in self.sess.get_outputs()]
        self.providers = self.sess.get_providers()
        # authoritative: which EP each node actually landed on
        self.provider_used = self.providers[0]

    def predict(self, img_norm):
        """img_norm: (Y,X,3) float32, already zoomed & normalized.
        Returns (prob, dist) with the same shapes/dtypes as StarDist's
        model.predict(...) on CPU: prob (Yg,Xg) float32, dist (Yg,Xg,32).
        """
        x = np.ascontiguousarray(img_norm[np.newaxis].astype(np.float32))
        out = self.sess.run(self.output_names, {self.input_name: x})
        a, b = out[0], out[1]
        # tf2onnx preserves output order (prob, dist); disambiguate by channels
        prob, dist = (a, b) if a.shape[-1] == 1 else (b, a)
        prob = np.asarray(prob[0, ..., 0], dtype=np.float32)
        dist = np.asarray(dist[0], dtype=np.float32)
        return prob, dist


def export():
    os.makedirs(ONNX_DIR, exist_ok=True)
    if not os.path.exists(os.path.join(SAVED_MODEL, "saved_model.pb")):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from stardist.models import StarDist2D
        StarDist2D.from_pretrained("2D_versatile_he").keras_model.export(SAVED_MODEL)
        print(f"wrote {SAVED_MODEL}")
    if not os.path.exists(ONNX_FP32):
        import subprocess
        subprocess.check_call([sys.executable, "-m", "tf2onnx.convert",
                               "--saved-model", SAVED_MODEL,
                               "--output", ONNX_FP32, "--opset", "17"])
    if not os.path.exists(ONNX_FP16):
        import onnx
        from onnxconverter_common import float16
        m = onnx.load(ONNX_FP32)
        m16 = float16.convert_float_to_float16(m, keep_io_types=True)
        onnx.save(m16, ONNX_FP16)
        print(f"wrote {ONNX_FP16}")


if __name__ == "__main__":
    if "--export" in sys.argv:
        export()
    else:
        g = GpuStarDist(precision=sys.argv[1] if len(sys.argv) > 1 else "tf32")
        print("providers:", g.providers)
        x = np.random.rand(2048, 2048, 3).astype(np.float32)
        p, d = g.predict(x)
        print("prob", p.shape, p.dtype, "dist", d.shape)
