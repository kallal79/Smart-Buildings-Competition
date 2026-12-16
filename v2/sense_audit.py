"""How well does the policy's thermal occupancy sensing find empty zones? (analysis only)

    python sense_audit.py SCENARIO [--steps 2880] [--params JSON]

For every weekday step from 13:00, compares the policy's released zones with the simulator's
per-zone occupancy: truly empty zones, released ones, wrong releases (zone still occupied)
and misses (empty but still heated). Also prints the sensing counters.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import collections
import contextlib
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--params", default="{}")
    a = ap.parse_args()
    ev._setup()
    import numpy as np
    from smart_buildings import evaluate
    sdir = ev.scenario_dir(a.scenario)
    with contextlib.chdir(ev.DATA):
        env = evaluate.load_hybrid_environment(sdir / "config.gin")
        env.metrics_path = None
        env._occupancy_normalization_constant = 125.0
        meta = evaluate.create_building_meta_data(env, sdir)
    rf = env.reward_function
    cap = {}
    orig = rf.compute_reward

    def capture(info, _o=orig):
        r = _o(info)
        cap["info"] = info
        return r

    rf.compute_reward = capture
    obs, _ = env.reset()
    Policy = ev._load_class(str((ev.HERE / "policies" / "hbd_v2.py").resolve()), "HeatBalanceDispatchPolicy")
    for k, v in json.loads(a.params).items():
        setattr(Policy, k, np.array(v) if isinstance(v, list) else v)
    policy = Policy(meta, env.action_space)
    index = {z: i for i, z in enumerate(policy.zones)}
    by_hour = collections.defaultdict(lambda: np.zeros(5))
    for n in range(a.steps):
        action = policy.get_action(obs)
        obs, reward, term, trunc, _ = env.step(action)
        info = cap["info"]
        ts = env.current_simulation_timestamp
        occ = np.ones(policy.nz)
        for zid, z in info.zone_reward_infos.items():
            key = str(zid).replace("room_", "VAV_")
            if key in index:
                occ[index[key]] = z.average_occupancy
        if ts.weekday() < 5 and 13 <= ts.hour < 19 and occ.sum() > 0:
            empty = occ <= 0
            active = policy.leaving and not policy.day_off and not policy.sense_dead
            rel = policy.released.copy() if active else np.zeros(policy.nz, bool)
            if active and getattr(policy, "OCC_BAYES", False) and policy.ob is not None and policy.ob_valid:
                rel |= policy.ob[:, 0] >= policy.OB_P
            by_hour[ts.hour] += [1, empty.sum(), rel.sum(), (rel & ~empty).sum(), (empty & ~rel).sum()]
        if term or trunc:
            break
    print(f"{a.scenario}: zones {policy.nz}, capacity {policy._capacity()}, peak {policy.peak:.0f}, stats {policy.stats}")
    print("hour  steps  empty  released  wrong  missed   (zone counts averaged per step)")
    for h in sorted(by_hour):
        s = by_hour[h]
        print(f"{h:4d} {s[0]:6.0f} {s[1] / s[0]:6.1f} {s[2] / s[0]:9.1f} {s[3] / s[0]:6.2f} {s[4] / s[0]:7.1f}")


if __name__ == "__main__":
    main()
