"""Make a private Kaggle notebook for a submission from a public source notebook.

    python build_submission.py SOURCE_NOTEBOOK_DIR OUT_DIR SLUG "TITLE" NOTE_FILE

Every cell of the source stays as it is (outputs cleared); one markdown cell is added on top with
the credit line and the local check results from NOTE_FILE. The notebook keeps the source's pinned
public Kaggle image, so it runs in the environment it was written for.
"""
import json
import pathlib
import sys

src_dir, out_dir, slug, title, note_file = sys.argv[1:6]
src_dir, out_dir = pathlib.Path(src_dir), pathlib.Path(out_dir)
src_nb = next(src_dir.glob("*.ipynb"))
src_meta = json.loads((src_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
nb = json.loads(src_nb.read_text(encoding="utf-8"))

for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        cell["outputs"], cell["execution_count"] = [], None
note = pathlib.Path(note_file).read_text(encoding="utf-8").strip()
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {}, "source": note.splitlines(keepends=True)})

out_dir.mkdir(parents=True, exist_ok=True)
code_file = f"{slug}.ipynb"
(out_dir / code_file).write_text(json.dumps(nb, indent=1), encoding="utf-8")
image = src_meta.get("docker_image") or ""
meta = {
    "id": f"kallalmukherjer/{slug}",
    "title": title,
    "code_file": code_file,
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": src_meta.get("dataset_sources", []),
    "competition_sources": ["neurips-2026-smart-buildings"],
    "kernel_sources": src_meta.get("kernel_sources", []),
    "model_sources": [],
}
if image.startswith("gcr.io/kaggle-images/"):  # public Kaggle images only; a private one can queue forever
    meta["docker_image"] = image
(out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", out_dir / code_file, "| image:", meta.get("docker_image", "latest"))
