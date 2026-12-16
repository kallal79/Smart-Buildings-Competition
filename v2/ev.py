"""Score a policy on training scenarios exactly as the competition gateway does, with diagnostics.

    python ev.py MODULE.py [--cls SubmissionPolicy] [--scen all|fast|SPEC ...] [--steps 8640]
                 [--workers 4] [--params '{"ATTR": value}'] [--tag NAME]

Same loading path as gateway.py (evaluate.load_hybrid_environment from the simulator root,
metrics off, occupancy constant 125, metadata from create_building_meta_data). Score per
scenario = |mean per-step reward|; overall = mean over scenarios; lower is better.

Extras over tools/sb_eval.py:
  * one BLAS/OpenMP thread per worker (several workers otherwise oversubscribe the CPU)
  * --params overrides class attributes of the policy (tuning without editing files)
  * per-scenario breakdown of the cost into comfort / energy / carbon contributions
  * simulator vs policy wall time
Results: v2/results/<tag>.json and one line per scenario appended to v2/results/log.csv.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import contextlib
import importlib.util
import json
import math
import multiprocessing as mp
import pathlib
import sys
import tempfile
import time
import traceback

DATA = pathlib.Path(os.environ.get("SB_DATA", r"D:\ml-work\sbsim\data"))
HERE = pathlib.Path(__file__).resolve().parent
TRAIN = DATA / "smart_buildings" / "training_scenarios"
EVAL = DATA / "smart_buildings" / "evaluation_scenarios"

# A cheap but representative subset: every building once, every climate at least once,
# both Fairbanks heavyweights (the cold scenarios dominate the score).
FAST = ["building_train_1/fairbanks_1", "building_train_2/singapore_1", "building_train_4/atlanta_5",
        "building_train_5/denver_3", "building_train_7/phoenix_3", "building_train_8/fairbanks_8"]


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


def scenario_dir(scenario):
    for root in (TRAIN, EVAL, DATA / "smart_buildings" / "extra_scenarios"):
        if (root / scenario / "config.gin").exists():
            return root / scenario
    raise FileNotFoundError(scenario)


def run_scenario(job):
    path, cls_name, scenario, steps, params = job
    try:
        _setup()
        import numpy as np
        from smart_buildings import evaluate
        sdir = scenario_dir(scenario)
        with contextlib.chdir(DATA):
            env = evaluate.load_hybrid_environment(sdir / "config.gin")
            env.metrics_path = None
            env._occupancy_normalization_constant = 125.0
            meta = evaluate.create_building_meta_data(env, sdir)
        # record each step's reward response, to split the cost into its three terms
        rf = env.reward_function
        responses = []
        orig = rf.compute_reward

        def capture(info, _orig=orig):
            resp = _orig(info)
            responses.append(resp)
            return resp

        rf.compute_reward = capture
        w = rf.weights
        wp, we, wc = w["productivity_weight"], w["energy_cost_weight"], w["carbon_emission_weight"]
        wsum = wp + we + wc
        obs, _ = env.reset()
        Policy = _load_class(path, cls_name)
        for k, v in (params or {}).items():
            if not hasattr(Policy, k):
                raise AttributeError(f"policy has no attribute {k}")
            setattr(Policy, k, np.array(v) if isinstance(v, list) else v)
        t0 = time.time()
        policy = Policy(meta, env.action_space)
        t_pol = 0.0
        total, n = 0.0, 0
        comfort = energy = carbon = 0.0
        responses.clear()
        while True:
            ta = time.time()
            action = policy.get_action(obs)
            t_pol += time.time() - ta
            obs, reward, terminated, truncated, _ = env.step(action)
            reward = float(reward)
            if not math.isfinite(reward):
                raise RuntimeError(f"step {n}: reward {reward} (action refused)")
            if responses:
                r = responses[-1]
                comfort += r.normalized_productivity_regret * wp / wsum
                energy += r.normalized_energy_cost * we / wsum
                carbon += r.normalized_carbon_emission * wc / wsum
                responses.clear()
            total += reward
            n += 1
            if terminated or truncated or n >= steps:
                break
        import psutil
        stats = getattr(policy, "stats", None)
        guarded = int(stats.get("guarded_steps", 0)) if isinstance(stats, dict) else -1
        return {"scenario": scenario, "score": abs(total / n), "steps": n,
                "comfort": abs(comfort / n), "energy": energy / n, "carbon": carbon / n,
                "sim_s": round(time.time() - t0 - t_pol, 1), "policy_s": round(t_pol, 1),
                "rss_mb": round(psutil.Process().memory_info().rss / 2**20), "guarded": guarded}
    except Exception as err:
        return {"scenario": scenario, "error": f"{type(err).__name__}: {err}", "trace": traceback.format_exc()[-2000:]}


def all_scenarios():
    return sorted(f"{c.parent.parent.name}/{c.parent.name}" for c in TRAIN.glob("*/*/config.gin"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("--cls", default="SubmissionPolicy")
    ap.add_argument("--scen", nargs="*", default=["fast"])
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    scen = []
    for s in args.scen:
        scen += all_scenarios() if s == "all" else FAST if s == "fast" else [s]
    params = json.loads(args.params)
    path = str(pathlib.Path(args.module).resolve())
    tag = args.tag or pathlib.Path(path).stem
    # Longest jobs first (Fairbanks, big buildings) so the pool's tail is short.
    scen.sort(key=lambda s: (("fairbanks" not in s), s))
    jobs = [(path, args.cls, s, args.steps, params) for s in scen]
    t0 = time.time()
    out = []
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run_scenario, jobs):
            out.append(r)
            if "score" in r:
                msg = (f"{r['score']:.6f}  comfort {r['comfort']:.6f} energy {r['energy']:.6f} carbon {r['carbon']:.6f}"
                       f"  ({r['steps']} st, sim {r['sim_s']}s pol {r['policy_s']}s, {r['rss_mb']} MB, guarded {r.get('guarded')})")
            else:
                msg = "ERROR " + r["error"] + "\n" + r["trace"]
            print(f"  {tag:24s} {r['scenario']:30s} {msg}", flush=True)
    ok = [r for r in out if "score" in r]
    mean = sum(r["score"] for r in ok) / max(len(ok), 1)
    res = HERE / "results"
    res.mkdir(exist_ok=True)
    (res / f"{tag}__{args.steps}.json").write_text(json.dumps(
        {"tag": tag, "module": path, "params": params, "steps": args.steps, "mean": mean, "n_ok": len(ok),
         "n": len(out), "results": sorted(out, key=lambda r: r["scenario"])}, indent=1))
    with open(res / "log.csv", "a", encoding="utf-8") as f:
        for r in ok:
            f.write(f"{tag},{args.steps},{r['scenario']},{r['score']:.7f},{r['comfort']:.7f},{r['energy']:.7f},{r['carbon']:.7f},{json.dumps(params)!r}\n")
    print(f"{tag}: mean {mean:.6f} over {len(ok)}/{len(out)} scenarios, {args.steps} steps, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
