"""Write job files for one farm wave: variants x scenarios, spread over K kernels.

    python mkwave.py WAVE K VARIANTS.json SCEN_SET [--steps 8640]

VARIANTS.json: {"tag": {params...}, ...}. SCEN_SET: a name in SETS below or a comma list.
Jobs are ordered scenario-major and dealt round-robin, so every kernel gets a mix and each
variant's scenarios finish at about the same time. Writes jobs_<WAVE><k>.json.
"""
import json
import pathlib
import sys

SETS = {
    # cold-weighted tuning set: the cold scenarios carry most of the score
    "tune10": ["building_train_1/fairbanks_1", "building_train_2/fairbanks_2", "building_train_8/fairbanks_8",
               "building_train_7/minneapolis_1", "building_x1/minneapolis_1", "building_x2/denver_1",
               "building_train_5/denver_3", "building_train_4/atlanta_5", "building_train_7/phoenix_3",
               "building_train_2/singapore_1"],
    "cold6": ["building_train_1/fairbanks_1", "building_train_2/fairbanks_2", "building_train_8/fairbanks_8",
              "building_train_7/minneapolis_1", "building_x1/minneapolis_1", "building_x2/denver_1"],
    "warm6": ["building_train_4/atlanta_5", "building_train_7/phoenix_3", "building_train_2/singapore_1",
              "building_train_1/phoenix_5", "building_train_8/atlanta_1", "building_x1/singapore_5"],
}


def main():
    wave, k, vfile, sset = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 8640
    variants = json.loads(pathlib.Path(vfile).read_text())
    scen = SETS[sset] if sset in SETS else sset.split(",")
    jobs = [{"tag": tag, "params": params, "scenario": s, "steps": steps, "cls": "HeatBalanceDispatchPolicy"}
            for s in scen for tag, params in variants.items()]
    for i in range(k):
        part = jobs[i::k]
        name = f"jobs_{wave}{'abcdefgh'[i]}.json"
        pathlib.Path(name).write_text(json.dumps(part, indent=1))
        print(name, len(part))


if __name__ == "__main__":
    main()
