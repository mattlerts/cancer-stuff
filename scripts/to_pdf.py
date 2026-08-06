"""Convert the executed notebook (with outputs) to PDF via xelatex."""
import os, nbformat, pypandoc
# ensure nbconvert can find the bundled pandoc
os.environ["PATH"] = os.path.dirname(pypandoc.get_pandoc_path()) + os.pathsep + os.environ["PATH"]
from nbconvert import PDFExporter

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "src"))
from nuclei import paths

nb = nbformat.read(paths.NOTEBOOK, as_version=4)
exp = PDFExporter()
exp.exclude_input_prompt = True
exp.exclude_output_prompt = True
body, _ = exp.from_notebook_node(nb)
with open(paths.NOTEBOOK.replace(".ipynb", ".pdf"), "wb") as f:
    f.write(body)
print("wrote evaluation_stardist_vs_xenium.pdf", len(body), "bytes")
