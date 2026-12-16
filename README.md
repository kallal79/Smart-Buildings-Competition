# Smart-Buildings-Competition

Workspace for the **NeurIPS 2026 Smart Buildings Competition** (`neurips-2026-smart-buildings`), containing candidate controllers, local & Kaggle evaluation harnesses, experiment logs, and Kaggle submissions (`kallalmukherjer`).

See [TARA_SUMMARY.md](TARA_SUMMARY.md) for the full folder inventory, policy changes (`v2/policies/hbd_base.py` -> `v2/policies/hbd_v2.py`), and submission summaries.

## Contents

- `v2/` — Heat-Balance Dispatch (`hbd_base.py`, `hbd_v2.py`), evaluation & farm tooling (`ev.py`, `farm.py`, `make_submission.py`), results (`results/log.csv`), and Kaggle submissions (`subs/sb-hbd-base`, `subs/sb-hbd-v2-c1` with `submission.parquet`)
- `submission/` — Initial Kaggle submission (`smart-buildings-checked-controller` + `submission.parquet`)
- `cand/` — Candidate controllers (`nmindui.py`, `apexcrown.py`, `ctrly.py`, `hotloop.py`, `coldstandby282.py`, etc.)
- `kaggle_eval/` — Kaggle multi-scenario evaluation kernels and outputs
- `tools/` — Evaluation and Kaggle push/submit automation scripts
- `logs/` & `results/` — Round 1 run logs and local smoke/benchmark outputs
- `public_nb/` & `public_nb2/` — Reference public Kaggle notebooks
