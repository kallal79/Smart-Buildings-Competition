"""Calibrate the occupancy evidence: per-zone signature values at count changes vs the truth.

    python evidence_audit.py SCENARIO [--steps 2880] [--out results/evidence_X.npz]

Runs the base policy. At every count change the policy's sensing sees, records its per-zone
evidence `people` (surprise / signature, the quantity both nmindui's crediting and the
probabilistic tracker use) together with the simulator's true per-zone occupancy for the
surrounding steps, so the evidence distribution of zones that really changed and of zones that
did not can be measured offline (and the alignment lag checked).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import contextlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--steps", type=int, default=2880)
    ap.add_argument("--out", default=None)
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
    Base = ev._load_class(str((ev.HERE / "policies" / "hbd_v2.py").resolve()), "HeatBalanceDispatchPolicy")
    events = []

    class Probe(Base):
        def _bayes_update(self, change, surprise):
            if len(self.samples) >= self.OCC_MIN_SAMPLES:
                events.append((self.k, float(change), surprise / float(np.median(self.samples))))

    Probe.OCC_BAYES = True          # only to get the hook called; ob stays None so nothing is released
    policy = Probe(meta, env.action_space)
    policy._bayes_reset = lambda: None
    index = {z: i for i, z in enumerate(policy.zones)}
    occ_hist = []
    for n in range(a.steps):
        action = policy.get_action(obs)
        obs, reward, term, trunc, _ = env.step(action)
        occ = np.zeros(policy.nz)
        for zid, z in cap["info"].zone_reward_infos.items():
            key = str(zid).replace("room_", "VAV_")
            if key in index:
                occ[index[key]] = z.average_occupancy
        occ_hist.append(occ)
        if term or trunc:
            break
    occ_hist = np.array(occ_hist)
    ks = np.array([e[0] for e in events])
    ch = np.array([e[1] for e in events])
    pe = np.array([e[2] for e in events])
    out = a.out or str(ev.HERE / "results" / f"evidence_{a.scenario.replace('/', '__')}.npz")
    np.savez_compressed(out, k=ks, change=ch, people=pe, occ=occ_hist)
    print(f"{len(events)} events, occupancy history {occ_hist.shape} -> {out}")


if __name__ == "__main__":
    main()
