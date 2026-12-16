# per-zone view at a chosen step: temperature, occupancy, band; nmindui base policy
import os, sys, contextlib, pathlib
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import ev; ev._setup()
import numpy as np
from smart_buildings import evaluate
scen, until = sys.argv[1], int(sys.argv[2])
sdir = ev.scenario_dir(scen)
with contextlib.chdir(ev.DATA):
    env = evaluate.load_hybrid_environment(sdir / "config.gin"); env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = evaluate.create_building_meta_data(env, sdir)
obs, _ = env.reset()
P = ev._load_class(str(pathlib.Path("policies/hbd_base.py").resolve()), "HeatBalanceDispatchPolicy")
pol = P(meta, env.action_space)
for n in range(until):
    obs, r, *_ = env.step(pol.get_action(obs))
info = env.building.reward_info
print("step", until, env.current_simulation_timestamp, "reward", r, "n reward zones", len(info.zone_reward_infos), "n policy zones", pol.nz)
print("released", int(pol.released.sum()), "sense_dead", pol.sense_dead, "peak", pol.peak)
est, low, high, reading = pol.debug
rows = sorted(info.zone_reward_infos.items())
for zid, z in rows[:60]:
    print(f"{zid:28s} T {z.zone_air_temperature - 273.15:6.2f} occ {z.average_occupancy:4.1f} band {z.heating_setpoint_temperature - 273.15:5.2f}-{z.cooling_setpoint_temperature - 273.15:5.2f}")
print("policy low targets (C):", np.round(low - 273.15, 2)[:40])
