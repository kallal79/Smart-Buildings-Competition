"""Offline replay of a departures-only occupancy tracker on recorded evidence (evidence_audit.py output).

    python evidence_fit2.py results/evidence_*.npz

Every occupant arrives once before 13:00 and leaves once after, so when the first departure of a
workday is seen the building is full: each zone holds `cap` occupants except for the
nz*cap - peak missing seats, which are spread evenly as a prior. Only departure events update
the per-zone head-count distribution (the morning arrival evidence is the noisy part). Counts, per
weekday afternoon step, correct and wrong releases (P(empty) >= p_rel) and, for reference, the
oracle number of empty zones.
"""
import sys

import numpy as np

LAG = 3


def replay(ks, ch, pe, occ, s_min, tail, p_rel, start_hour=13.0):
    n_steps, nz = occ.shape
    total = occ.sum(axis=1)
    cap = int(np.ceil(total.max() / nz - 1e-9))
    steps = np.arange(n_steps)
    hour = (6 + steps * 5 / 60.0) % 24
    day = (steps * 5 / 60.0 + 6) // 24
    p0 = np.full((n_steps, nz), np.nan)
    by_k = {}
    for k, c, x in zip(ks, ch, pe):
        by_k.setdefault(int(k), []).append((c, x))
    ob = None
    cur_day = -1
    day_peak = 0.0
    for t in range(n_steps):
        if day[t] != cur_day:
            cur_day, ob, day_peak = day[t], None, 0.0
        # the policy sees counts with a lag; use its own view: peak of the count so far today
        tv = t - LAG
        if tv >= 0:
            day_peak = max(day_peak, total[tv])
        for c, x in by_k.get(t, []):
            if c > 0:
                if ob is not None:      # an arrival after departures started: day not usable
                    ob = np.zeros((nz, cap + 1))
                    ob[:, cap] = 1.0    # forces P(empty)=0 for the rest of the day
                continue
            if ob is None:
                if hour[t] < start_hour:
                    continue
                missing = max(0.0, nz * cap - day_peak)
                q = min(1.0, missing / nz)
                ob = np.zeros((nz, cap + 1))
                ob[:, cap] = 1.0 - q
                ob[:, cap - 1] += q
            spread = 1.4826 * float(np.median(np.abs(x)))
            s = max(spread, s_min)
            l1 = np.exp(-0.5 * ((x - 1.0) / s) ** 2)
            l0 = np.exp(-0.5 * (x / s) ** 2)
            lr = (tail + l1) / (tail + l0) if tail > 0 else np.exp(np.clip((x - 0.5) / (s * s), -30, 30))
            k = np.arange(cap + 1, dtype=float)
            score = (ob @ k) * lr
            tot = score.sum()
            if tot <= 0:
                continue
            moved = int(round(abs(c)))
            p = np.clip(moved * score / tot, 0, 1)
            took = ob * k[None, :]
            norm = took.sum(axis=1, keepdims=True)
            took = np.divide(took, norm, out=np.zeros_like(took), where=norm > 0)
            sh = np.zeros_like(ob)
            sh[:, :-1] = took[:, 1:]
            ob = p[:, None] * sh + (1 - p[:, None]) * ob
            ob /= ob.sum(axis=1, keepdims=True)
        if ob is not None:
            p0[t] = ob[:, 0]
    return p0


def main():
    for path in sys.argv[1:]:
        z = np.load(path)
        ks, ch, pe, occ = z["k"], z["change"], z["people"], z["occ"]
        n_steps = occ.shape[0]
        steps = np.arange(n_steps)
        hour = (6 + steps * 5 / 60.0) % 24
        dow = ((steps * 5 / 60.0 + 6) // 24).astype(int) % 7
        afternoon = (hour >= 13) & (hour < 19) & (dow >= 1) & (dow <= 5) & (occ.sum(axis=1) > 0)
        afternoon &= steps >= 2 * 288
        # truth the policy could act on at step t is the occupancy at t (release applies to t onwards)
        empty = occ <= 0
        n_a = afternoon.sum()
        print(f"\n=== {path}: oracle empty/step {empty[afternoon].sum(axis=1).mean():.1f}")
        print("  s_min  tail    p_rel    correct/step  wrong/step")
        for s_min in (0.1, 0.2, 0.3):
            for tail in (0.0, 0.001, 0.003, 0.01):
                p0 = replay(ks, ch, pe, occ, s_min, tail, 0.99)
                for p_rel in (0.99, 0.999, 0.9999):
                    rel = np.nan_to_num(p0 >= p_rel).astype(bool) & afternoon[:, None]
                    print(f"  {s_min:<5}  {tail:<6}  {p_rel:<7}  {(rel & empty).sum() / n_a:10.2f}  {(rel & ~empty).sum() / n_a:10.3f}")


if __name__ == "__main__":
    main()
