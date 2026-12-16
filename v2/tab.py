"""Paired comparison of tags in results/log.csv (8640-step rows only).

    python tab.py BASE_TAG [TAG ...]        # per-scenario deltas of each TAG against BASE_TAG
    python tab.py BASE_TAG --cities         # also print the per-city mean of BASE_TAG

A scenario counts for a TAG only when both tags have it. The weighted mean uses the
LB proxy: every city weighs the same, each city's scenarios share its weight equally.
"""
import collections
import csv
import sys

rows = collections.defaultdict(dict)        # tag -> scenario -> (score, comfort, energy, carbon)
with open("results/log.csv", encoding="utf-8") as fh:
    for r in csv.reader(fh):
        if len(r) < 7 or r[1] != "8640":
            continue
        rows[r[0]][r[2]] = tuple(float(x) for x in r[3:7])


def city(scen):
    return scen.split("/")[1].rsplit("_", 1)[0]


def proxy(scores):
    by = collections.defaultdict(list)
    for s, v in scores.items():
        by[city(s)].append(v)
    return sum(sum(v) / len(v) for v in by.values()) / max(len(by), 1)


base = sys.argv[1]
tags = [t for t in sys.argv[2:] if not t.startswith("--")]
B = rows[base]
if "--cities" in sys.argv or not tags:
    by = collections.defaultdict(list)
    for s, v in sorted(B.items()):
        by[city(s)].append((s, v[0]))
    for c, lst in sorted(by.items()):
        print(f"{c:12s} n={len(lst)} mean {sum(v for _, v in lst) / len(lst):.6f}  " +
              "  ".join(f"{s.split('/')[0].replace('building_', '')}:{v:.5f}" for s, v in lst))
    print(f"{base}: {len(B)} scenarios, plain mean {sum(v[0] for v in B.values()) / max(len(B), 1):.6f}, "
          f"city-weighted {proxy({s: v[0] for s, v in B.items()}):.6f}")
for t in tags:
    T = rows.get(t, {})
    common = sorted(set(T) & set(B))
    if not common:
        print(t, "no common scenarios")
        continue
    print(f"\n{t} vs {base} ({len(common)} scenarios)")
    for s in common:
        b, v = B[s][0], T[s][0]
        print(f"  {s:32s} {b:.6f} -> {v:.6f}  {100 * (v - b) / b:+6.2f}%   comfort {B[s][1]:.6f}->{T[s][1]:.6f}")
    sb = {s: B[s][0] for s in common}
    st = {s: T[s][0] for s in common}
    pb, pt = proxy(sb), proxy(st)
    print(f"  plain mean {sum(sb.values()) / len(common):.6f} -> {sum(st.values()) / len(common):.6f}   "
          f"city-weighted {pb:.6f} -> {pt:.6f} ({100 * (pt - pb) / pb:+.2f}%)")
