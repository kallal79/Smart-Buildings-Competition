"""Build a private Kaggle script that scores one candidate on training scenarios.

    python build_eval_kernel.py CANDIDATE OUT_DIR WORKERS SCENARIO [SCENARIO ...]

The script carries sb_eval.py and the candidate module (zlib + base64), writes them to
/kaggle/working with the data paths pointed at the attached competition data, and runs the
evaluator in a subprocess (spawned workers need a real file to import). It uses the same
pinned Kaggle image as the candidate's source notebook, i.e. the image a submission runs in.
"""
import base64
import json
import pathlib
import sys
import zlib

ROOT = pathlib.Path(r"D:\ml-work\sbsim")
SOURCE_DIRS = {"ctrly": "sbx-ctrl-y", "apexcrown": "smart-buildings-competition-beginner-friendly",
               "hotloop": "smart-buildings-hot-loop-full-nov14", "coldstandby282": "smart-buildings-cold-standby-282",
               "sizeaware": "smart-buildings-size-aware-supervision", "storage340": "smart-buildings-hot-storage340-nov14"}
cand, out_dir, workers, scenarios = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]


def pack(path):
    # local paths become placeholders the Kaggle script fills in (no backslash escaping games)
    text = path.read_text(encoding="utf-8")
    text = text.replace("D:/ml-work/sbsim/data", "@@DATA@@").replace("D:\\ml-work\\sbsim\\cand\\", "@@WORK@@/")
    assert "D:/ml-work" not in text and "D:\\ml-work\\sbsim\\cand" not in text, path
    return base64.b64encode(zlib.compress(text.encode("utf-8"), 9)).decode()


script = f'''# score the {cand} controller on {len(scenarios)} training scenarios with the competition simulator
import base64, os, pathlib, subprocess, sys, zlib

DATA = next(p for p in [pathlib.Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                        pathlib.Path("/kaggle/input/neurips-2026-smart-buildings")] if (p / "smart_buildings").exists())
WORK = pathlib.Path("/kaggle/working")
FILES = {{"sb_eval.py": "{pack(ROOT / 'tools' / 'sb_eval.py')}",
         "{cand}.py": "{pack(ROOT / 'cand' / (cand + '.py'))}"}}
for name, blob in FILES.items():
    text = zlib.decompress(base64.b64decode(blob)).decode("utf-8")
    text = text.replace("@@DATA@@", DATA.as_posix()).replace("@@WORK@@", str(WORK))
    (WORK / name).write_text(text, encoding="utf-8")

env = dict(os.environ, SB_DATA=str(DATA), SB_OUT=str(WORK))
cmd = [sys.executable, str(WORK / "sb_eval.py"), str(WORK / "{cand}.py"), "--workers", "{workers}",
       "--scenarios", *{scenarios!r}]
print(" ".join(cmd), flush=True)
subprocess.run(cmd, env=env, check=True)
'''
out_dir.mkdir(parents=True, exist_ok=True)
slug = f"sb-eval-{cand}"
(out_dir / f"{slug}.py").write_text(script, encoding="utf-8")
src_meta = json.loads((ROOT / "public_nb" / SOURCE_DIRS[cand] / "kernel-metadata.json").read_text(encoding="utf-8"))
meta = {"id": f"kallalmukherjer/{slug}", "title": f"sb eval {cand}", "code_file": f"{slug}.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": [], "competition_sources": ["neurips-2026-smart-buildings"], "kernel_sources": [], "model_sources": []}
if (src_meta.get("docker_image") or "").startswith("gcr.io/kaggle-images/"):
    meta["docker_image"] = src_meta["docker_image"]
(out_dir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
print("wrote", out_dir / f"{slug}.py", f"{len(script) // 1024} KB")
