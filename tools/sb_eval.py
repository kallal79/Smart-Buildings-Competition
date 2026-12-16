"""Score a policy on the shipped training scenarios the way the competition gateway does.

    python sb_eval.py CANDIDATE.py [--class SubmissionPolicy] [--scenarios b1/atl ...] [--steps 8640] [--workers 6]

CANDIDATE.py is a module defining the policy class (see make_candidate.py). For each scenario:
load the environment with the starter kit's loader, from the simulator root, with metrics off
and the gateway's occupancy constant; build the policy once from the metadata and the action
space; step until the episode ends; score = |mean per-step reward|. Lower is better.
Results go to results/<candidate>.json, one entry per scenario.
"""
import argparse
import contextlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
import tempfile
import time
import traceback

DATA = pathlib.Path(os.environ.get("SB_DATA", r"D:\ml-work\sbsim\data"))
HERE = pathlib.Path(os.environ.get("SB_OUT", pathlib.Path(__file__).resolve().parent.parent))
TRAIN = DATA / "smart_buildings" / "training_scenarios"


def _setup():
    scratch = pathlib.Path(tempfile.gettempdir()) / "smart_buildings_cache"
    for var, sub in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
        (scratch / sub).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(var, str(scratch / sub))
    for p in (str(DATA / "kaggle_evaluation"), str(DATA)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import matplotlib
    matplotlib.use("Agg")


def _load_class(path, name):
    spec = importlib.util.spec_from_file_location(pathlib.Path(path).stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return getattr(module, name)


def run_scenario(job):
    path, cls_name, scenario, steps = job
    try:
        _setup()
        from smart_buildings import evaluate
        scenario_dir = TRAIN / scenario
        with contextlib.chdir(DATA):
            env = evaluate.load_hybrid_environment(scenario_dir / "config.gin")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = evaluate.create_building_meta_data(env, scenario_dir)
        obs, _ = env.reset()
        Policy = _load_class(path, cls_name)
        t0 = time.time()
        policy = Policy(meta, env.action_space)
        total, n = 0.0, 0
        while True:
            obs, reward, terminated, truncated, _ = env.step(policy.get_action(obs))
            reward = float(reward)
            if not math.isfinite(reward):
                raise RuntimeError(f"step {n}: reward {reward} (action refused)")
            total += reward
            n += 1
            if terminated or truncated or n >= steps:
                break
        return {"scenario": scenario, "score": abs(total / n), "steps": n, "seconds": round(time.time() - t0, 1)}
    except Exception as err:  # keep going with the other scenarios
        return {"scenario": scenario, "error": f"{type(err).__name__}: {err}", "trace": traceback.format_exc()[-1500:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidates", nargs="+")
    ap.add_argument("--class", dest="cls", default="SubmissionPolicy")
    ap.add_argument("--scenarios", nargs="*", default=None, help="building/weather names; default: all 30")
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default=None, help="result file name (single candidate only)")
    args = ap.parse_args()
    scenarios = args.scenarios or sorted(f"{c.parent.parent.name}/{c.parent.name}" for c in TRAIN.glob("*/*/config.gin"))
    paths = [str(pathlib.Path(c).resolve()) for c in args.candidates]
    # scenario-major order, so every candidate gets its first results early
    jobs = [(p, args.cls, s, args.steps) for s in scenarios for p in paths]
    t0 = time.time()
    results = {p: [] for p in paths}
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
        for job, r in zip(jobs, pool.imap(run_scenario, jobs)):
            results[job[0]].append(r)
            msg = f"{r['score']:.6f} ({r['steps']} steps, {r['seconds']}s)" if "score" in r else "ERROR " + r["error"]
            print(f"  {pathlib.Path(job[0]).stem:16s} {r['scenario']:32s} {msg}", flush=True)
    for p, rs in results.items():
        ok = [r["score"] for r in rs if "score" in r]
        tag = args.tag if args.tag and len(paths) == 1 else pathlib.Path(p).stem
        out = HERE / "results" / f"{tag}__{args.steps}__{len(scenarios)}sc.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps(sorted(rs, key=lambda r: r["scenario"]), indent=1))
        print(f"{tag}: mean score {sum(ok) / max(len(ok), 1):.6f} over {len(ok)}/{len(rs)} scenarios -> {out.name}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
