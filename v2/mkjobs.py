"""Write farm job files for variants over a scenario set, skipping (tag, scenario) pairs already logged.

    python mkjobs.py PREFIX N_FILES VARIANTS.json SCENARIO_SET

VARIANTS.json: {"tag": {params}, ...}. SCENARIO_SET: "cold" (fairbanks + minneapolis),
"all" (every scenario with a full-length nmindui_base row) or a comma-separated list.
Jobs are dealt round-robin into PREFIXa.json, PREFIXb.json, ... (longest-first is not needed:
all jobs are 8640 steps).
"""
import csv
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def logged():
    done, base = set(), []
    with open(HERE / "results" / "log.csv", newline="") as f:
        for row in csv.reader(f):
            if len(row) > 3 and row[1] == "8640":
                done.add((row[0], row[2]))
                if row[0] == "nmindui_base":
                    base.append(row[2])
    return done, sorted(set(base))


def main():
    prefix, n_files, var_file, sset = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    variants = json.loads(pathlib.Path(var_file).read_text())
    done, base = logged()
    if sset == "all":
        scen = base
    elif sset == "cold":
        scen = [s for s in base if "fairbanks" in s or "minneapolis" in s]
    else:
        scen = sset.split(",")
    jobs = [{"tag": t, "params": p, "scenario": s, "steps": 8640, "cls": "HeatBalanceDispatchPolicy"}
            for s in scen for t, p in variants.items() if (t, s) not in done]
    files = [[] for _ in range(n_files)]
    for i, j in enumerate(jobs):
        files[i % n_files].append(j)
    for i, js in enumerate(files):
        path = HERE / f"{prefix}{chr(ord('a') + i)}.json"
        path.write_text(json.dumps(js, indent=1))
        print(f"{path.name}: {len(js)} jobs")


if __name__ == "__main__":
    main()
