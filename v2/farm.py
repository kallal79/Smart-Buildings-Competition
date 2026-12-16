"""Run evaluation jobs on Kaggle CPU sessions (extra parallel capacity next to the local runs).

    python farm.py push NAME MODULE.py JOBS.json [--workers 4]
    python farm.py status NAME [NAME ...]
    python farm.py collect NAME [NAME ...]

JOBS.json: list of {"tag": str, "params": {...}, "scenario": "building_train_x/city_n", "steps": 8640}.
The kernel (private script, kallalmukherjer/sb-farm-NAME) carries ev.py and the policy module
(zlib + base64), runs every job through ev.run_scenario with a process pool, and writes
farm_results.json. `collect` downloads it and appends the rows to results/log.csv, the same log
the local runs write, so local and Kaggle results are compared in one place.
"""
import base64
import json
import pathlib
import subprocess
import sys
import time
import zlib

HERE = pathlib.Path(__file__).resolve().parent
KAGGLE = r"c:\Users\USER\OneDrive\Desktop\3RAM\casmi26\.venv\Scripts\kaggle.exe"
USER = "kallalmukherjer"
IMAGE = "gcr.io/kaggle-images/python@sha256:0717e81990be591f8c5f98f033d29ab23e9ffde057e5b3a6bd4371f93969e962"


def pack(text):
    return base64.b64encode(zlib.compress(text.encode("utf-8"), 9)).decode()


# Held-out scenarios that are not in the shipped data: (building stem or extra yaml, weather preset).
# Generated locally into data/smart_buildings/extra_scenarios and, on Kaggle, at run time.
EXTRA = {
    "building_train_1/minneapolis_2": ("building_train_1", "minneapolis_2"),
    "building_train_2/fairbanks_3": ("building_train_2", "fairbanks_3"),
    "building_train_4/minneapolis_8": ("building_train_4", "minneapolis_8"),
    "building_train_5/fairbanks_6": ("building_train_5", "fairbanks_6"),
    "building_train_7/minneapolis_1": ("building_train_7", "minneapolis_1"),
    "building_train_8/phoenix_7": ("building_train_8", "phoenix_7"),
    "building_x1/minneapolis_1": ("building_x1", "minneapolis_1"),
    "building_x1/singapore_5": ("building_x1", "singapore_5"),
    "building_x2/minneapolis_1": ("building_x2", "minneapolis_1"),
    "building_x2/denver_1": ("building_x2", "denver_1"),
    "building_x2/atlanta_7": ("building_x2", "atlanta_7"),
}


def push(name, module, jobs_file, workers=4):
    module = pathlib.Path(module)
    jobs = json.loads(pathlib.Path(jobs_file).read_text())
    extra_needed = sorted({j["scenario"] for j in jobs if j["scenario"] in EXTRA})
    extra_yamls = {p.stem: p.read_text() for p in (HERE / "extra_buildings").glob("*.yaml")}
    mod_text = module.read_text(encoding="utf-8")
    # make_candidate.py modules point at the local data copy; the kernel substitutes the mount.
    mod_text = mod_text.replace("D:/ml-work/sbsim/data", "@@DATA@@")
    mod_text = mod_text.replace(r"D:\ml-work\sbsim\cand", "@@WORK@@")
    assert "D:/ml-work" not in mod_text and "D:\\ml-work" not in mod_text, "local path left in module"
    ev_text = (HERE / "ev.py").read_text(encoding="utf-8")
    script = f'''# sb-farm-{name}: {len(jobs)} evaluation jobs for {module.name}
import base64, json, os, pathlib, shutil, subprocess, sys, zlib
MOUNT = next(p for p in [pathlib.Path("/kaggle/input/competitions/neurips-2026-smart-buildings"),
                         pathlib.Path("/kaggle/input/neurips-2026-smart-buildings")] if (p / "smart_buildings").exists())
WORK = pathlib.Path("/kaggle/working")
# Writable copy of the simulator root: scenario configs use paths relative to it, and the
# held-out scenarios below are generated into it.
DATA = WORK / "sbroot"
if not DATA.exists():
    shutil.copytree(MOUNT / "smart_buildings", DATA / "smart_buildings")
    shutil.copytree(MOUNT / "kaggle_evaluation", DATA / "kaggle_evaluation")
EXTRA_NEEDED = json.loads({json.dumps(json.dumps({s: EXTRA[s] for s in extra_needed}))})
EXTRA_YAMLS = json.loads({json.dumps(json.dumps(extra_yamls))})
ydir = WORK / "extra_buildings"; ydir.mkdir(exist_ok=True)
for stem, text in EXTRA_YAMLS.items():
    (ydir / (stem + ".yaml")).write_text(text)
genv = dict(os.environ, WRAPT_DISABLE_EXTENSIONS="true")
for scen, (bld, wx) in EXTRA_NEEDED.items():
    bpath = str(ydir / (bld + ".yaml")) if bld in EXTRA_YAMLS else bld
    subprocess.run([sys.executable, "-m", "smart_buildings.run_scenario_generator", "--buildings", bpath,
                    "--weathers", wx, "--output-dir", "smart_buildings/extra_scenarios"], cwd=DATA, env=genv, check=True)
    cfg = DATA / "smart_buildings" / "extra_scenarios" / scen / "config.gin"
    assert cfg.exists(), scen
    # the generator writes os-native separators; gin reads a backslash as an escape
    lines = [l.replace(chr(92), "/") if ("_filepath" in l or "_csv_path" in l) else l for l in cfg.read_text().splitlines()]
    cfg.write_text(chr(10).join(lines) + chr(10))
FILES = {{"ev.py": "{pack(ev_text)}", "policy_mod.py": "{pack(mod_text)}"}}
for fname, blob in FILES.items():
    text = zlib.decompress(base64.b64decode(blob)).decode("utf-8")
    (WORK / fname).write_text(text.replace("@@DATA@@", DATA.as_posix()).replace("@@WORK@@", str(WORK)), encoding="utf-8")
# embedded as a JSON string: a bare JSON literal is not Python (true/false/null)
JOBS = json.loads({json.dumps(json.dumps(jobs))})
(WORK / "jobs.json").write_text(json.dumps(JOBS))
driver = """
import json, os, sys, time, multiprocessing as mp
sys.path.insert(0, '/kaggle/working')
import ev


def main():
    # spawn workers re-import this file as __mp_main__: everything that starts work stays in here
    jobs = json.load(open('/kaggle/working/jobs.json'))
    args = [('/kaggle/working/policy_mod.py', j.get('cls', 'SubmissionPolicy'), j['scenario'], j.get('steps', 8640), j.get('params', {{}})) for j in jobs]
    out = []
    t0 = time.time()
    with mp.get_context('spawn').Pool({workers}, maxtasksperchild=1) as pool:
        for j, r in zip(jobs, pool.imap(ev.run_scenario, args)):
            r['tag'] = j['tag']; r['params'] = j.get('params', {{}}); r['steps_req'] = j.get('steps', 8640)
            out.append(r)
            print(j['tag'], r.get('scenario'), r.get('score', r.get('error')), round(time.time() - t0), flush=True)
            json.dump(out, open('/kaggle/working/farm_results.json', 'w'), indent=1)
    print('done', round(time.time() - t0))


if __name__ == '__main__':
    main()
"""
(WORK / "driver.py").write_text(driver)
env = dict(os.environ, SB_DATA=str(DATA))
subprocess.run([sys.executable, str(WORK / "driver.py")], env=env, check=True)
'''
    kdir = HERE / "farm" / name
    kdir.mkdir(parents=True, exist_ok=True)
    slug = f"sb-farm-{name}"
    (kdir / f"{slug}.py").write_text(script, encoding="utf-8")
    meta = {"id": f"{USER}/{slug}", "title": f"sb farm {name}", "code_file": f"{slug}.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_tpu": False,
            "enable_internet": False, "dataset_sources": [], "competition_sources": ["neurips-2026-smart-buildings"],
            "kernel_sources": [], "model_sources": [], "docker_image": IMAGE}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (kdir / "jobs.json").write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    out = subprocess.run([KAGGLE, "kernels", "push", "-p", str(kdir)], capture_output=True, text=True)
    print(out.stdout.strip(), out.stderr.strip()[-500:])


def status(name):
    out = subprocess.run([KAGGLE, "kernels", "status", f"{USER}/sb-farm-{name}"], capture_output=True, text=True).stdout
    return out.strip().splitlines()[-1] if out.strip() else "?"


def collect(name):
    kdir = HERE / "farm" / name / "out"
    kdir.mkdir(parents=True, exist_ok=True)
    subprocess.run([KAGGLE, "kernels", "output", f"{USER}/sb-farm-{name}", "-p", str(kdir), "--file-pattern",
                    r"farm_results\.json$|\.log$"], capture_output=True)
    f = next(kdir.rglob("farm_results.json"), None)
    if f is None:
        print(name, "no results yet")
        return []
    rows = json.loads(f.read_text())
    done = HERE / "farm" / name / "collected.flag"
    if not done.exists() and "COMPLETE" in status(name):
        with open(HERE / "results" / "log.csv", "a", encoding="utf-8") as fh:
            for r in rows:
                if "score" in r:
                    fh.write(f"{r['tag']},{r['steps']},{r['scenario']},{r['score']:.7f},{r['comfort']:.7f},"
                             f"{r['energy']:.7f},{r['carbon']:.7f},{json.dumps(r['params'])!r}\n")
        done.write_text("1")
    for r in rows:
        print(f"  {r['tag']:24s} {r.get('scenario', '?'):30s} {r.get('score', r.get('error'))}")
    return rows


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "push":
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
        push(sys.argv[2], sys.argv[3], sys.argv[4], w)
    elif cmd == "status":
        for n in sys.argv[2:]:
            print(n, status(n))
    elif cmd == "collect":
        for n in sys.argv[2:]:
            collect(n)
