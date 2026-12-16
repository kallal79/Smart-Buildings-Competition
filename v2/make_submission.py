"""Build a private Kaggle submission notebook from a policy source file.

    python make_submission.py POLICY.py CLASS SLUG "TITLE" NOTE.md [--params JSON] [--out DIR]

POLICY.py must define CLASS (a plain policy class: __init__(meta, action_spec), get_action(obs)).
The notebook has four cells:
  1. markdown: the note (credits, what changed, local results)
  2. code: competition data paths on sys.path
  3. code: the policy source, verbatim
  4. code: optional parameter overrides as class attributes, the SubmissionPolicy class, server.run()
Nothing else is executed, so what runs on Kaggle is exactly what was evaluated locally with
ev.py --params (ev.py applies the same overrides with setattr on the class).
"""
import argparse
import hashlib
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
USER = "kallalmukherjer"
IMAGE = "gcr.io/kaggle-images/python@sha256:0717e81990be591f8c5f98f033d29ab23e9ffde057e5b3a6bd4371f93969e962"

PATHS = '''import sys
from pathlib import Path
candidates = [Path('/kaggle/input/competitions/neurips-2026-smart-buildings'), Path('/kaggle/input/neurips-2026-smart-buildings')]
DATA_ROOT = next((path for path in candidates if (path / 'smart_buildings').exists()), None)
if DATA_ROOT is None:
    raise FileNotFoundError('Attach the Smart Buildings competition data')
sys.path.insert(0, str(DATA_ROOT))
sys.path.insert(0, str(DATA_ROOT / 'kaggle_evaluation'))'''


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def build(policy, cls, slug, title, note, params, out):
    src = pathlib.Path(policy).read_text(encoding="utf-8")
    sha = hashlib.sha256(src.encode("utf-8")).hexdigest()
    lines = []
    if params:
        lines.append("import numpy as np")
        for k, v in params.items():
            val = f"np.array({v!r})" if isinstance(v, list) else repr(v)
            lines.append(f"{cls}.{k} = {val}")
        lines.append("")
    lines += ["from kaggle_evaluation import smart_buildings_inference_server",
              "",
              f"class SubmissionPolicy({cls}, smart_buildings_inference_server.Policy):",
              "    pass",
              "",
              "smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run("
              "competition_data_folder=str(DATA_ROOT))"]
    note_text = pathlib.Path(note).read_text(encoding="utf-8").strip()
    note_text += f"\n\nPolicy source SHA256: `{sha}`."
    nb = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": note_text.splitlines(keepends=True)},
                    code_cell(PATHS), code_cell(src), code_cell("\n".join(lines))],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 4}
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
    meta = {"id": f"{USER}/{slug}", "title": title, "code_file": f"{slug}.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [], "competition_sources": ["neurips-2026-smart-buildings"],
            "kernel_sources": [], "model_sources": [], "docker_image": IMAGE}
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("wrote", out / f"{slug}.ipynb", "sha", sha[:12])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("cls")
    ap.add_argument("slug")
    ap.add_argument("title")
    ap.add_argument("note")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    build(a.policy, a.cls, a.slug, a.title, a.note, json.loads(a.params), a.out or HERE / "subs" / a.slug)
