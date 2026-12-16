"""Per-step diagnostics of one policy on one scenario -> results/diag_<tag>_<scenario>.npz

    python diag.py MODULE.py SCENARIO [--steps 8640] [--params JSON] [--tag NAME]

Logs, every step: timestamp (hour, weekday), occupancy, the three weighted cost terms, gas W,
electricity W split by device (fans, chiller, pump), number of AHUs running, zone temperature
stats (min/mean/max over zones, and over occupied zones), comfort band, outside temperature.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import contextlib
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("scenario")
    ap.add_argument("--steps", type=int, default=8640)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--cls", default="SubmissionPolicy")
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
    Policy = ev._load_class(str(pathlib.Path(a.module).resolve()), a.cls)
    for k, v in json.loads(a.params).items():
        setattr(Policy, k, np.array(v) if isinstance(v, list) else v)
    policy = Policy(meta, env.action_space)
    rows = []
    t0 = time.time()
    for n in range(a.steps):
        action = policy.get_action(obs)
        obs, reward, term, trunc, _ = env.step(action)
        info, resp = cap["info"], cap["resp"]
        ts = env.current_simulation_timestamp
        fan = sum(x.blower_electrical_energy_rate for x in info.air_handler_reward_infos.values())
        chill = sum(abs(x.air_conditioning_electrical_energy_rate) for x in info.air_handler_reward_infos.values())
        pump = sum(x.pump_electrical_energy_rate for x in info.boiler_reward_infos.values())
        gas = sum(x.natural_gas_heating_energy_rate for x in info.boiler_reward_infos.values())
        zt, occ, lo, hi = [], [], [], []
        for z in info.zone_reward_infos.values():
            zt.append(z.zone_air_temperature)
            occ.append(z.average_occupancy)
            lo.append(z.heating_setpoint_temperature)
            hi.append(z.cooling_setpoint_temperature)
        zt, occ, lo, hi = map(np.array, (zt, occ, lo, hi))
        dev = np.maximum(lo - zt, 0) + np.maximum(zt - hi, 0)
        oz = occ > 0
        disc = np.asarray(action["discrete_action"])
        rows.append((ts.hour + ts.minute / 60.0, ts.weekday(), float(reward),
                     resp.normalized_productivity_regret * wp / ws, resp.normalized_energy_cost * we / ws,
                     resp.normalized_carbon_emission * wc / ws, gas, fan, chill, pump, float(occ.sum()),
                     float(zt.min()), float(zt.mean()), float(zt.max()),
                     float(dev[oz].max()) if oz.any() else 0.0, float((dev * occ).sum()),
                     float(lo.mean()), float(hi.mean()), float(disc[:-1].sum()), float(disc[-1]),
                     float(np.mean([x.zone_air_temperature for x in []] or [0]))))
        if term or trunc:
            break
    cols = ["hour", "dow", "reward", "comfort", "energy", "carbon", "gas_w", "fan_w", "chill_w", "pump_w",
            "occ", "zt_min", "zt_mean", "zt_max", "dev_max_occ", "dev_occ_weighted", "lo", "hi", "ahu_on", "hws_on", "_"]
    arr = np.array(rows)
    tag = a.tag or pathlib.Path(a.module).stem
    out = ev.HERE / "results" / f"diag_{tag}_{a.scenario.replace('/', '__')}.npz"
    np.savez_compressed(out, data=arr, cols=np.array(cols), max_elec=rf._max_electricity_rate, max_gas=rf._max_natural_gas_rate)
    sc = abs(arr[:, 2].mean())
    print(f"{a.scenario}: score {sc:.6f} comfort {abs(arr[:, 3].mean()):.6f} energy {arr[:, 4].mean():.6f} "
          f"carbon {arr[:, 5].mean():.6f} ({len(arr)} steps, {time.time() - t0:.0f}s) -> {out.name}")


if __name__ == "__main__":
    main()
