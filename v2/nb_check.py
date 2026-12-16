"""Run a built submission notebook's policy locally and compare with ev.py.

    python nb_check.py NOTEBOOK.ipynb SCENARIO [--steps 600]

Executes the notebook's code cells as they are (data path cell pointed at the local copy,
the final server.run() call skipped), takes the SubmissionPolicy class it defines and plays
SCENARIO with it through ev.run_scenario's loop. The score must equal ev.py's for the same
policy file and --params, which proves the notebook runs exactly what was evaluated.
"""
import json
import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import ev  # noqa: E402


def main():
    nb_path, scenario = sys.argv[1], sys.argv[2]
    steps = int(sys.argv[sys.argv.index("--steps") + 1]) if "--steps" in sys.argv else 600
    nb = json.loads(pathlib.Path(nb_path).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    src = "\n\n".join(cells)
    local = ev.DATA.as_posix()
    src = src.replace("Path('/kaggle/input/competitions/neurips-2026-smart-buildings')", f"Path('{local}')")
    run_line = "smart_buildings_inference_server.SmartBuildingsInferenceServer(SubmissionPolicy).run(competition_data_folder=str(DATA_ROOT))"
    assert src.count(run_line) == 1, "server.run line not found"
    src = src.replace(run_line, "pass  # server.run skipped for the local check")
    mod_path = ev.HERE / "results" / "nb_check_module.py"
    mod_path.write_text(src, encoding="utf-8")
    r = ev.run_scenario((str(mod_path), "SubmissionPolicy", scenario, steps, {}))
    print(json.dumps({k: v for k, v in r.items() if k != "trace"}), r.get("trace", ""))


if __name__ == "__main__":
    main()
