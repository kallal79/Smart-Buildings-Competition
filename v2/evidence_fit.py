"""Offline study of the occupancy evidence recorded by evidence_audit.py.

    python evidence_fit.py results/evidence_*.npz

1. Finds the lag between a count change seen by the policy at step k and the simulator's
   per-zone occupancy change (the lag at which the per-zone changes sum to the count change).
2. Prints the distribution of the evidence `people` for zones that moved vs zones that did not.
3. Replays the probabilistic tracker offline on the recorded events with a few likelihood
   settings and counts, for weekday afternoon steps, correct and wrong releases.
"""
import sys

import numpy as np


def tracker(ks, ch, pe, occ, mu, sigma_min, tail, p_rel, cap, sigma_scale=1.0):
    """Replays the assumed-density filter; returns per step P(empty) (nan when invalid)."""
    nz = occ.shape[1]
    n_steps = occ.shape[0]
    p0 = np.full((n_steps, nz), np.nan)
    ob = None
    ev_i = 0
    order = np.argsort(ks)
    ks, ch, pe = ks[order], ch[order], pe[order]
    total_occ = occ.sum(axis=1)
    for t in range(n_steps):
        # night reset: building empty for two steps
        if t >= 1 and total_occ[t] == 0 and total_occ[t - 1] == 0:
            ob = np.zeros((nz, cap + 1))
            ob[:, 0] = 1.0
        while ev_i < len(ks) and ks[ev_i] <= t:
            if ob is not None:
                x = pe[ev_i]
                spread = 1.4826 * float(np.median(np.abs(x)))
                s = max(spread * sigma_scale, sigma_min)
                l1 = np.exp(-0.5 * ((x - mu) / s) ** 2)
                l0 = np.exp(-0.5 * (x / s) ** 2)
                lr = (tail + l1) / (tail + l0)
                k = np.arange(cap + 1, dtype=float)
                slots = (cap - k) if ch[ev_i] > 0 else k
                score = (ob @ slots) * lr
                tot = score.sum()
                if tot > 0:
                    moved = int(round(abs(ch[ev_i])))
                    p = np.clip(moved * score / tot, 0, 1)
                    took = ob * slots[None, :]
                    norm = took.sum(axis=1, keepdims=True)
                    took = np.divide(took, norm, out=np.zeros_like(took), where=norm > 0)
                    sh = np.zeros_like(ob)
                    if ch[ev_i] > 0:
                        sh[:, 1:] = took[:, :-1]
                    else:
                        sh[:, :-1] = took[:, 1:]
                    ob = p[:, None] * sh + (1 - p[:, None]) * ob
                    ob /= ob.sum(axis=1, keepdims=True)
            ev_i += 1
        if ob is not None:
            p0[t] = ob[:, 0]
    return p0


def main():
    for path in sys.argv[1:]:
        z = np.load(path)
        ks, ch, pe, occ = z["k"], z["change"], z["people"], z["occ"]
        print(f"\n=== {path}: {len(ks)} events, {occ.shape[0]} steps, {occ.shape[1]} zones")
        # 1. lag
        best = None
        for d in range(0, 4):
            ok = 0
            for k, c in zip(ks, ch):
                t1, t0 = k - d, k - d - 1
                if t0 < 0 or t1 >= len(occ):
                    continue
                ok += int(round((occ[t1] - occ[t0]).sum())) == int(round(c))
            print(f"  lag {d}: per-zone changes sum to the count change in {ok}/{len(ks)} events")
            if best is None or ok > best[1]:
                best = (d, ok)
        d = best[0]
        mv, st = [], []
        for k, c, x in zip(ks, ch, pe):
            t1, t0 = k - d, k - d - 1
            if t0 < 0 or t1 >= len(occ):
                continue
            dz = (occ[t1] - occ[t0]) * np.sign(c)
            mv += list(x[dz > 0])
            st += list(x[dz == 0])
        mv, st = np.array(mv), np.array(st)
        q = [5, 25, 50, 75, 95]
        print(f"  lag {d}: movers n={len(mv)} quantiles {np.round(np.percentile(mv, q), 2)}")
        print(f"          others n={len(st)} quantiles {np.round(np.percentile(st, q), 2)}  "
              f"P(x>0.5)={np.mean(st > 0.5):.4f} P(x>1)={np.mean(st > 1.0):.4f} P(x>2)={np.mean(st > 2.0):.5f}")
        # 3. offline replay of the tracker on afternoon steps
        nz = occ.shape[1]
        cap = int(np.ceil(occ.sum(axis=1).max() / nz - 1e-9))
        steps = np.arange(occ.shape[0])
        hour = (6 + steps * 5 / 60.0) % 24
        dow = ((steps * 5 / 60.0 + 6) // 24).astype(int) % 7   # day 0 = the scenario's first (Sunday)
        afternoon = (hour >= 13) & (hour < 19) & (dow >= 1) & (dow <= 5) & (occ.sum(axis=1) > 0)
        # the policy has no signature (so the tracker is off) until its first workday is over
        afternoon &= steps >= 2 * 288
        empty = occ <= 0
        print("  mu   s_min  tail    p_rel   correct/step  wrong/step   (oracle empty/step %.1f)" % empty[afternoon].sum(axis=1).mean())
        for mu in (1.0,):
            for smin in (0.1, 0.15, 0.3):
                for tail in (0.0, 0.001, 0.01, 0.05):
                    p0 = tracker(ks - d + 1, ch, pe, occ, mu, smin, tail, 0.97, cap)
                    for p_rel in (0.99, 0.999, 0.9999):
                        rel = (p0 >= p_rel) & afternoon[:, None]
                        rel = np.nan_to_num(rel).astype(bool)
                        n_a = afternoon.sum()
                        print(f"  {mu:.1f}  {smin:.1f}   {tail:<5}  {p_rel:<6}  {(rel & empty).sum() / n_a:10.2f}  {(rel & ~empty).sum() / n_a:10.3f}")


if __name__ == "__main__":
    main()
