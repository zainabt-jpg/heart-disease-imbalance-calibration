# Extension: general-population replication, local adaptation and threshold transport

These analyses were added to the manuscript after its first submission. They use public US survey data and the UCI files in `data/`.

## Data (not included; download from the CDC)

Put the files in `external_data/` at the repository root:

| File | Source |
|---|---|
| `LLCP2023.XPT ` | BRFSS 2023, https://www.cdc.gov/brfss/annual_data/2023/files/LLCP2023XPT.zip |
| `LLCP2021.XPT ` | BRFSS 2021, https://www.cdc.gov/brfss/annual_data/2021/files/LLCP2021XPT.zip |
| `nhanes/P_*.xpt` | NHANES 2017-March 2020 pre-pandemic: P_DEMO, P_MCQ, P_BPQ, P_DIQ, P_SMQ, P_BMX, P_HUQ, P_KIQ_U, from https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/ |

The BRFSS archives unpack to file names that end in a space (`LLCP2023.XPT `); the scripts use those names.

## Scripts (`code/`, run from the repository root)

| Script | What it does | Plan |
|---|---|---|
| `01_brfss_extract.py` | Reads the BRFSS 2023 variables used and saves `external_data/sub.pkl` | |
| `02_brfss_imbalance_and_prior_shift.py` | Leave-state-group-out comparison of imbalance strategies; prevalence (prior-shift) adjustment | `plans/prespecified_plan.md` |
| `03_brfss_summary.py` | Summary of script 02 | |
| `04_local_updating.py` (`uci`, or `brfss <group 0-4>`) | Small-sample local updating (intercept, intercept+slope, refit, local prevalence); uses `brfss_prep.py` | `plans/prespecified_plan_local_updating.md` |
| `05_local_updating_summary.py <csv>` | Summary of script 04 | |
| `06_check_then_update.py` | "Check, then update" rule on BRFSS 2021 and NHANES | `plans/prespecified_plan_check_then_update.md` |
| `07_threshold_transport.py` | Transport and local re-setting of a 90%-sensitivity threshold | `plans/prespecified_plan_threshold_transport.md` |

Outputs go to `out/`. The results reported in the manuscript are in `results/`. Each plan was written before its analysis was run, and its results section was added afterwards. Seed 2026 throughout.

Additional requirements: `pyreadstat`, `statsmodels`.
