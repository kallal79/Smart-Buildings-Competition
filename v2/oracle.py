"""Upper bound for afternoon zone release: the policy is told the true per-zone occupancy.

    python oracle.py SCENARIO [--steps 8640] [--release 3.0] [--from-hour 13] [--tag NAME]

Analysis only (the real policy cannot see per-zone occupancy). From --from-hour on, every
zone the simulator reports empty is released exactly like nmindui's sensed release
(lower bound comfort_low - release K). Departures are final for the day, so after 13:00 an
empty zone stays empty: this bounds what better occupancy sensing could save.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import contextlib
import math
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenario")
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--release", type=float, default=3.0)
    ap.add_argument("--from-hour", type=float, default=13.0)
    ap.add_argument("--tag", default="oracle")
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
    w = rf.weights
    wp, we, wc = w["productivity_weight"], w["energy_cost_weight"], w["carbon_emission_weight"]
    ws = wp + we + wc
    cap = {}
    orig = rf.compute_reward

    def capture(info, _o=orig):
        r = _o(info)
        cap["info"], cap["resp"] = info, r
        return r

    rf.compute_reward = capture
    obs, _ = env.reset()
    Base = ev._load_class(str((ev.HERE / "policies" / "hbd_v2.py").resolve()), "HeatBalanceDispatchPolicy")

    class Oracle(Base):
        occ = None

        def _targets(self, obs, estimate, hour, day):
            low, high, now, engaged = super()._targets(obs, estimate, hour, day)
            if now and engaged and self.occ is not None and hour >= a.from_hour:
                empty = self.occ <= 0.0
                low = np.where(empty, np.minimum(low, self.comfort[0] - a.release), low)
                high = np.where(empty, np.maximum(high, self.comfort[1] + 10.0), high)
            return low, high, now, engaged

    policy = Oracle(meta, env.action_space)
    index = {z: i for i, z in enumerate(policy.zones)}
    total = comfort = energy = carbon = 0.0
    released = 0
    n = 0
    t0 = time.time()
    while n < a.steps:
        action = policy.get_action(obs)
        obs, reward, term, trunc, _ = env.step(action)
        info, resp = cap["info"], cap["resp"]
        occ = np.ones(policy.nz)
        for zid, z in info.zone_reward_infos.items():
            key = str(zid).replace("room_", "VAV_")
            if key in index:
                occ[index[key]] = z.average_occupancy
        policy.occ = occ
        released += int((occ <= 0).sum())
        total += float(reward)
        comfort += resp.normalized_productivity_regret * wp / ws
        energy += resp.normalized_energy_cost * we / ws
        carbon += resp.normalized_carbon_emission * wc / ws
        n += 1
        if term or trunc:
            break
    assert len(index) == policy.nz and math.isfinite(total)
    matched = sum(1 for zid in info.zone_reward_infos if str(zid).replace("room_", "VAV_") in index)
    print(f"{a.tag} {a.scenario}: score {abs(total / n):.6f} comfort {abs(comfort / n):.6f} energy {energy / n:.6f} "
          f"carbon {carbon / n:.6f}  zones matched {matched}/{policy.nz}  ({n} steps, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
