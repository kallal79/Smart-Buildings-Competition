# TARA Workspace Summary

## Challenge & Assignment Details

- **Full Challenge Name**: **NeurIPS 2026 Smart Buildings Competition** ("Smart Buildings challenge")
- **Kaggle Competition Slug**: `neurips-2026-smart-buildings`
- **Kaggle Competition URL**: https://www.kaggle.com/competitions/neurips-2026-smart-buildings
- **Assigned Kaggle Account / Submission Owner**: `kallalmukherjer` (configured in `v2/make_submission.py` and `kernel-metadata.json`: `kallalmukherjer/sb-hbd-base`, `kallalmukherjer/sb-hbd-v2-c1`)
- **Base Policy Attribution**: nmindui's `HeatBalanceDispatchPolicy` (https://www.kaggle.com/code/nmindui/smartbuildingbynmindui)

All data, scripts, policies, experiment logs, farm artifacts, candidate controllers, tools, evaluation kernels, and submissions from `D:\ml-work\sbsim` are stored in `c:\Users\USER\OneDrive\Desktop\TARA` alongside `.claude\settings.json`.

## Top-Level Project & Participation Folders

- **`cand/`** (`67` files, `9.79 MB`): Candidate policies (`apexcrown.py`, `coldstandby282.py`, `ctrly.py`, `default.py`, `hotloop.py`, `nmindui.py`, `reservepid.py`, `sizeaware.py`, `sovereign8.py`, `storage340.py`) and unpacked module directories.
- **`submission/`** (`5` files, `0.78 MB`): Initial Kaggle submission (`smart-buildings-checked-controller.ipynb`, `kernel-metadata.json`, `note.md`, `out/smart-buildings-checked-controller.log`, `out/submission.parquet` — Submission ref `59170436`, `building_train_1/atlanta_2` mean reward `-0.0027` over `8641` steps).
- **`kaggle_eval/`** (`19` files, `1.61 MB`): Kaggle 5-scenario evaluation kernels (`apexcrown`, `coldstandby282`, `ctrly`, `dry_run.py`) and their `.json` / `.log` outputs.
- **`tools/`** (`7` files, `0.02 MB`): Evaluation & Kaggle submission scripts (`sb_eval.py`, `build_eval_kernel.py`, `build_submission.py`, `auto_submit.py`, `push_and_submit.sh`, `make_candidate.py`, `nb_cells.py`).
- **`logs/`** (`3` files): `auto_submit.log`, `push_submit.log`, `round_a.log`.
- **`results/`** (`9` files): Round 1 local benchmark outputs (`default__288.json`, `local_fairbanks_1.json`, `smoke_*__288.json`).
- **`public_nb/`** (`47` files, `5.37 MB`) & **`public_nb2/`** (`28` files, `0.74 MB`): Reference public Kaggle notebooks evaluated during candidate selection.
- **`v2/`** (`682` files, `151.34 MB`): Phase 2 development & submissions (`policies/`, `subs/`, `results/`, `farm/`, `extra_buildings/`).

## Folder Structure

- **`.claude/settings.json`**: Claude permissions configuration and original reference to `D:\ml-work\sbsim\v2`.
- **`v2/`** (`682` files, `151.34 MB`): Full copy of the Smart Buildings Heat-Balance Dispatch (`v2`) workspace:
  - **`v2/policies/`** (`4` files):
    - `hbd_base.py` — Baseline `HeatBalanceDispatchPolicy` (nmindui's controller).
    - `hbd_v2.py` — Extended `HeatBalanceDispatchPolicy` with optional feature switches (all defaulting to baseline behavior).
    - `__pycache__/` — Compiled `.pyc` files for `hbd_base` and `hbd_v2`.
  - **`v2/subs/`** (`13` files):
    - `note_base.md`, `note_v2.md` — Notes describing the baseline calibration run and the `v2` (`w3_c1`) submission changes.
    - `sb-hbd-base/` — Baseline Kaggle submission notebook (`sb-hbd-base.ipynb`), `kernel-metadata.json`, `push.log`, `out/sb-hbd-base.log`, `out/submission.parquet`, plus `subs/sb-hbd-base.log`.
    - `sb-hbd-v2-c1/` — `v2` (`w3_c1`) Kaggle submission notebook (`sb-hbd-v2-c1.ipynb`), `kernel-metadata.json`, `push.log`, `out/sb-hbd-v2-c1.log`, `out/submission.parquet`.
  - **`v2/results/`** (`44` files):
    - `log.csv` (`171` runs) and `log.csv.bak` — Experiment metric logs across `smoke_*`, `reg_*`, `nmindui_base`, `hotloop`, `w2_*`, `w3_*`, `w4_*`, `w5_c1_dep`, etc.
    - Diagnostic/evaluation outputs (`.json`, `.npz`, `.txt`) including `diag_nmindui_*.npz`, `evidence_*.npz`, `evaud_*.txt`, `sa_*.txt`, `oracle_*.txt`, `ms_*.txt/.json`, `sb*.txt/.json`, and `nb_check_module.py`.
  - **`v2/farm/`** (`573` files):
    - `dry/` (`474` files), `hl1/` (`6`), `w1a`–`w1e` (`6` each), `w2a`–`w2d` (`6` each), `w3a`–`w3c` (`6` each), `w4a`–`w4b` (`6` each), `w4c` (`3`), `w4d` (`6`).
  - **`v2/extra_buildings/`** (`2` files):
    - `building_x1.yaml`, `building_x2.yaml`.
  - **Top-level scripts, configs, and logs in `v2/`**:
    - Evaluation & diagnostics: `ev.py`, `analyze.py`, `diag.py`, `oracle.py`, `prof.py`, `tab.py`, `zone_peek.py`, `sense_audit.py`, `evidence_audit.py`, `evidence_fit.py`, `evidence_fit2.py`
    - Farm & job generation: `farm.py`, `farm_dry.py`, `farm_dry_jobs.json`, `mkjobs.py`, `mkwave.py`, `jobs_hl1.json`, `jobs_w1a.json`–`jobs_w1e.json`, `jobs_w2a.json`–`jobs_w2d.json`, `jobs_w3a.json`–`jobs_w3c.json`, `jobs_w4a.json`–`jobs_w4d.json`, `variants_w2.json`, `variants_w4.json`
    - Submissions & validation: `make_submission.py`, `nb_check.py`
    - Logs: `diag_fb1.log`, `diag_ph3.log`, `farm_dry.log`, `nc_ph3.log`, `reg_base.log`, `reg_v2.log`, `logs_nmindui_fast6.txt`

## Summary of Policy Changes (`hbd_base.py` -> `hbd_v2.py`)

`hbd_v2.py` preserves `hbd_base.py` when all new toggles are left at their defaults (verified in `reg_base.log` and `reg_v2.log` on `building_train_1/fairbanks_1` over 600 steps: both `0.010639`).

New optional switches and mechanisms in `hbd_v2.py`:
1. **`EMPTY_ADAPTIVE`** (`EA_P = 0.002`, `EA_MIN_H = 0.25`): Releases a weekday early when no occupants arrive after 06:00 once the probability of an empty workday drops below `EA_P`.
2. **`SOAK_LEAD` / `MONDAY_LEAD`** (`SOAK_IDLE_H = 16.0`, `LEAD_MAX_MON = 5.0`, `LEAD_SCALE_MON0 = 1.0`, `LATE_K = 0.25`, `LATE_UP = 1.3`, `LATE_DOWN = 0.96`, `RAMP_SPARE_STEPS = 3.0`): Separate self-tuned pre-heat lead and 5-hour cap after >16 idle hours (weekends or post-holiday mornings).
3. **`NIGHT_COOL`** (`NC_OFFSET = 1.0`, `NC_W_PER_K = 3000.0`, `NC_WINDOW_H = 9.0`, `NC_MIN_DT = 2.0`, `NC_DAY_CHILL_W = 500.0`, `NC_HEAT_RATIO = inf`): Fan-only night pre-cooling with outside air before cooling-dominated days.
4. **`TOU_PRICE`** (`TOU_WEEKDAY`, `TOU_WEEKEND`): Time-of-use hourly electricity-to-gas cost ratio.
5. **`HOLIDAY_SKIP`**: Skips pre-heat when `comfort_mode_soon` is off.
6. **`OCC_BAYES`** (`OB_P = 0.97`, `OB_SIGMA_MIN = 0.30`, `OB_CAP_MAX = 4`, `OB_TAIL = 0.0`, `OB_DEPART_ONLY = False`, `OB_START_HOUR = 13.0`): Probabilistic per-zone head-count tracking (`_bayes_reset`, `_bayes_update`) for departure-based zone release.

## Submitted Configurations & Logs

- **`sb-hbd-base`** (`policies/hbd_base.py`, default params):
  - `building_train_1/atlanta_2` (`8641` steps): total reward `-23.3035542901016`, mean reward `-0.0027` (`subs/sb-hbd-base/out/sb-hbd-base.log`).
- **`sb-hbd-v2-c1`** (`policies/hbd_v2.py` with `EMPTY_ADAPTIVE: true`, `SOAK_LEAD: true`, `BASE_MARGIN: 0.03`, `NIGHT_COOL: true`, `NC_HEAT_RATIO: 1.0`):
  - `building_train_1/atlanta_2` (`8641` steps): total reward `-22.570855507885426`, mean reward `-0.0026` (`subs/sb-hbd-v2-c1/out/sb-hbd-v2-c1.log`).
- **Wave 2 & Wave 4 variant configs**:
  - `variants_w2.json`: single-feature ablations (`w2_ea`, `w2_ml`, `w2_nc`, `w2_tou`, `w2_lpk08`, `w2_lpk15`, `w2_bm03`, `w2_cw15`, `w2_ms20`, `w2_orc6`).
  - `variants_w4.json`: combined candidates (`w3_c1`, `w3_c2_margin`, `w4_c1_bayes`), plus `w5_c1_dep` (`OB_DEPART_ONLY: true`) in `results/log.csv`.

