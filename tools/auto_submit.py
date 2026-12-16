"""Wait for the Kaggle evaluation runs, then build and submit the best candidate's notebook.

    python auto_submit.py CANDIDATE [CANDIDATE ...]

Each candidate's scores = its Kaggle eval kernel (sb-eval-<cand>) + the local fairbanks_1 run.
Best = lowest mean score, counting only candidates that have every scenario.
"""
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(r"D:\ml-work\sbsim")
KAGGLE = r"c:\Users\USER\OneDrive\Desktop\3RAM\casmi26\.venv\Scripts\kaggle.exe"
SOURCES = {  # candidate -> (public notebook folder, author, notebook url, title)
    "ctrly": ("sbx-ctrl-y", "Apih Pih", "https://www.kaggle.com/code/apihpih/sbx-ctrl-y", "sbx-ctrl-y"),
    "apexcrown": ("smart-buildings-competition-beginner-friendly", "Rishabh Bafna",
                  "https://www.kaggle.com/code/rishabhbafnaiiitd/smart-buildings-competition-beginner-friendly",
                  "Smart Buildings Competition | Beginner Friendly"),
    "hotloop": ("smart-buildings-hot-loop-full-nov14", "Penguin (on Daniel Wu's controller)",
                "https://www.kaggle.com/code/penguin069/smart-buildings-hot-loop-full-nov14", "Smart Buildings: Hot Loop Full Nov14"),
    "coldstandby282": ("smart-buildings-cold-standby-282", "kriptmwan (on Daniel Wu's controller)",
                       "https://www.kaggle.com/code/kriptmwan/smart-buildings-cold-standby-282", "Smart Buildings Cold Standby 282"),
    "sizeaware": ("smart-buildings-size-aware-supervision", "kriptmwan (on Daniel Wu's controller)",
                  "https://www.kaggle.com/code/kriptmwan/smart-buildings-size-aware-supervision", "Smart Buildings Size-Aware Supervision"),
    "storage340": ("smart-buildings-hot-storage340-nov14", "Penguin (on Daniel Wu's controller)",
                   "https://www.kaggle.com/code/penguin069/smart-buildings-hot-storage340-nov14", "Smart Buildings: Hot Storage340 Nov14"),
}

cands = sys.argv[1:]
local = json.loads((ROOT / "results" / "local_fairbanks_1.json").read_text())


def status(cand):
    out = subprocess.run([KAGGLE, "kernels", "status", f"kallalmukherjer/sb-eval-{cand}"], capture_output=True, text=True).stdout
    return out.strip().splitlines()[-1] if out.strip() else "?"


deadline = time.time() + 11 * 3600
while True:
    states = {c: status(c) for c in cands}
    print(time.strftime("%H:%M"), {c: s.split(".")[-1].strip('"') for c, s in states.items()}, flush=True)
    if all(("COMPLETE" in s or "ERROR" in s or "CANCEL" in s) for s in states.values()) or time.time() > deadline:
        break
    time.sleep(300)

table = []
for cand in cands:
    out_dir = ROOT / "kaggle_eval" / cand / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([KAGGLE, "kernels", "output", f"kallalmukherjer/sb-eval-{cand}", "-p", str(out_dir),
                    "--file-pattern", r"\.json$|\.log$"], capture_output=True)
    ok = {"building_train_1/fairbanks_1": local[cand]}
    for f in out_dir.rglob(f"{cand}__8640__*sc.json"):  # kaggle keeps the results/ subfolder
        ok.update({r["scenario"]: r["score"] for r in json.loads(f.read_text()) if "score" in r})
    table.append((sum(ok.values()) / len(ok), cand, ok, len(ok) == 6))
n_sc = 6
table.sort()
complete = [t for t in table if t[3]]
if not complete:
    sys.exit("no candidate finished every scenario; nothing submitted")
best_mean, best, best_scores, _ = complete[0]
print("ranking:", [(c, round(m, 6), full) for m, c, _, full in table], flush=True)

folder, author, url, title = SOURCES[best]
scenarios = sorted(best_scores)
rows = "\n".join(
    f"| {'**' if c == best else ''}{SOURCES[c][3].replace(' | ', ' - ')}{'**' if c == best else ''} | {m:.5f} | "
    + " | ".join(f"{ok.get(s, float('nan')):.4f}" for s in scenarios) + " |"
    for m, c, ok, _ in table)
note = f"""# Smart Buildings: checked public controller

The policy in this notebook is {author}'s, from [{title}]({url}); all credit for it goes there and to the
authors that notebook credits. I have not changed the controller.

I picked it by running the strongest public controllers through the round 2 simulator on {n_sc} of the
training scenarios (every training building, all five climates, full 30-day episodes), scored the way the
gateway does: mean of |mean per-step reward| over scenarios, lower is better.

| controller | mean | {' | '.join(s.replace('building_train_', 'b') for s in scenarios)} |
|---|---:|{'---:|' * len(scenarios)}
{rows}
"""
note_file = ROOT / "submission" / "note.md"
note_file.parent.mkdir(exist_ok=True)
note_file.write_text(note, encoding="utf-8")
kdir = ROOT / "submission" / "kernel"
py = str(ROOT / ".venv" / "Scripts" / "python.exe")
subprocess.run([py, str(ROOT / "tools" / "build_submission.py"), str(ROOT / "public_nb" / folder), str(kdir),
                "smart-buildings-checked-controller", "Smart Buildings checked controller", str(note_file)], check=True)
msg = f"{title} ({author}), unchanged; local mean {best_mean:.5f} on {n_sc} training scenarios"
# Git Bash explicitly: plain "bash" on Windows can resolve to WSL's, which cannot read D:\ paths
git_bash = r"C:\Users\USER\scoop\apps\git\current\usr\bin\bash.exe"  # git is installed with scoop here
r = subprocess.run([git_bash, (ROOT / "tools" / "push_and_submit.sh").as_posix(), kdir.as_posix(), msg[:240]])
sys.exit(r.returncode)
