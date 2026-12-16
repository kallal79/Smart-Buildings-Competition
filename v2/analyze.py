"""Summarize a diag npz: where the cost goes.   python analyze.py results/diag_*.npz"""
import sys

import numpy as np

for path in sys.argv[1:]:
    z = np.load(path)
    d, cols = z["data"], [str(c) for c in z["cols"]]
    c = {name: d[:, i] for i, name in enumerate(cols)}
    n = len(d)
    score = abs(c["reward"].mean())
    print(f"\n=== {path}  steps {n}  score {score:.6f}  max_elec {float(z['max_elec']):.0f} W  max_gas {float(z['max_gas']):.0f} W")
    tot = {k: abs(c[k].sum()) / n for k in ("comfort", "energy", "carbon")}
    print("  share: " + "  ".join(f"{k} {v:.6f} ({100 * v / score:.1f}%)" for k, v in tot.items()))
    hour, dow = c["hour"], c["dow"]
    # the reward of step t covers the interval ending at the logged timestamp
    weekday = dow < 5
    occ_hours = (hour > 6) & (hour <= 19)
    groups = {"weekday 06-19": weekday & occ_hours, "weekday night": weekday & ~occ_hours, "weekend": ~weekday}
    for g, m in groups.items():
        share = abs(c["reward"][m].sum()) / n
        print(f"  {g:14s} steps {m.sum():5d}  cost {share:.6f} ({100 * share / score:4.1f}%)  "
              f"comfort {abs(c['comfort'][m].sum()) / n:.6f}  energy {c['energy'][m].sum() / n:.6f}  carbon {c['carbon'][m].sum() / n:.6f}  "
              f"gas {c['gas_w'][m].mean() / 1000:6.1f} kW  fan {c['fan_w'][m].mean() / 1000:5.2f} kW  chill {c['chill_w'][m].mean() / 1000:5.2f} kW  "
              f"pump {c['pump_w'][m].mean():5.0f} W  ahu_on {c['ahu_on'][m].mean():4.2f}")
    print("  hour | cost      comfort   | gas kW  fan kW chill kW | ahu_on  zt_mean  zt_min  lo    hi   | occ   devmax_occ")
    hb = np.floor(hour).astype(int)
    for h in range(24):
        m = (hb == h) & weekday
        if not m.any():
            continue
        print(f"  {h:4d} | {abs(c['reward'][m].sum()) / n:.6f} {abs(c['comfort'][m].sum()) / n:.6f} | "
              f"{c['gas_w'][m].mean() / 1000:6.1f} {c['fan_w'][m].mean() / 1000:6.2f} {c['chill_w'][m].mean() / 1000:6.2f} | "
              f"{c['ahu_on'][m].mean():5.2f} {c['zt_mean'][m].mean() - 273.15:7.2f} {c['zt_min'][m].mean() - 273.15:7.2f} "
              f"{c['lo'][m].mean() - 273.15:5.1f} {c['hi'][m].mean() - 273.15:5.1f} | {c['occ'][m].mean():5.1f} {c['dev_max_occ'][m].mean():6.3f}")
    # worst comfort steps
    worst = np.argsort(c["comfort"])[:8]
    print("  worst comfort steps (step, dow, hour, comfort, occ, devmax_occ, zt_min):")
    for i in worst:
        print(f"    {i:5d} {int(dow[i])} {hour[i]:5.2f} {c['comfort'][i]:.4f} occ {c['occ'][i]:5.1f} dev {c['dev_max_occ'][i]:.2f} zt_min {c['zt_min'][i] - 273.15:.2f}")
