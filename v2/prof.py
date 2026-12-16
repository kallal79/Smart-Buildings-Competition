import os, sys, contextlib, pathlib, cProfile, pstats
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ.setdefault(v, "1")
sys.path.insert(0, str(pathlib.Path(__file__).parent)); import ev; ev._setup()
from smart_buildings import evaluate
sdir = ev.scenario_dir("building_train_1/fairbanks_1")
with contextlib.chdir(ev.DATA):
    env = evaluate.load_hybrid_environment(sdir / "config.gin"); env.metrics_path = None
    env._occupancy_normalization_constant = 125.0
    meta = evaluate.create_building_meta_data(env, sdir)
obs, _ = env.reset()
P = ev._load_class(str(pathlib.Path("policies/hbd_base.py").resolve()), "HeatBalanceDispatchPolicy")
pol = P(meta, env.action_space)
for n in range(20):
    obs, *_ = env.step(pol.get_action(obs))
pr = cProfile.Profile(); pr.enable()
for n in range(150):
    obs, *_ = env.step(pol.get_action(obs))
pr.disable()
st = pstats.Stats(pr); st.sort_stats("tottime").print_stats(18)
