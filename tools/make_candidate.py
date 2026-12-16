"""Turn a submission notebook into an importable module that defines its SubmissionPolicy.

    python make_candidate.py NOTEBOOK.ipynb OUT.py

All code cells are kept as they are. Two things change so the module runs locally:
  - /kaggle/input paths point at the local copy of the competition data
  - SmartBuildingsInferenceServer becomes a stub, so the last cell defines the class
    without starting a server (the real constructor binds a port)
"""
import json
import pathlib
import re
import sys

DATA = pathlib.Path(r"D:\ml-work\sbsim\data").as_posix()
nb_path, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
nb = json.load(open(nb_path, encoding="utf-8"))

prelude = f'''# built from {nb_path.name} by make_candidate.py
from __future__ import annotations
import os, sys
os.environ.setdefault("SB_COMPETITION_DATA_FOLDER", "{DATA}/")
os.environ.setdefault("SB_MODULE_DIR", r"{out.parent / (out.stem + '_modules')}")
for _p in ("{DATA}/kaggle_evaluation", "{DATA}"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from kaggle_evaluation import smart_buildings_inference_server as _sbis
class _NoServer:  # constructing the real server already binds port 50051
    def __init__(self, *args, **kwargs):
        pass

    def run(self, *args, **kwargs):
        pass


_sbis.SmartBuildingsInferenceServer = _NoServer
'''
cells = []
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    # notebook cells may each start with a __future__ import; in one module it must come first
    # Only real magics / shell lines (at column 0, followed by a name) are dropped. A bare
    # lstrip().startswith("%") also deleted continuation lines such as "    % (2 * math.pi))".
    src = "\n".join(line for line in src.splitlines()
                    if not re.match(r"^(%{1,2}|!)[A-Za-z]", line) and not line.startswith("from __future__ import"))
    for prefix in ("/kaggle/input/competitions/neurips-2026-smart-buildings", "/kaggle/input/neurips-2026-smart-buildings"):
        src = src.replace(prefix, DATA)
    cells.append(src)
body = "\n\n# ---- next cell ----\n".join(cells)
assert "SubmissionPolicy" in body, "no SubmissionPolicy class in this notebook"
out.write_text(prelude + "\n" + body + "\n", encoding="utf-8")
print("wrote", out, f"({len(cells)} code cells)")
