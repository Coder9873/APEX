# APEX Data-Quality & Cleaning Policy

> **Status:** Initial policy draft for the 2024 Bahrain Grand Prix race lap dataset (`session_key = 9472`). Empirical facts reported below were observed directly via read-only profiling of `data/raw/2024_bahrain_race_laps.parquet` and targeted OpenF1 context checks. Driver 77 lap 31's pit-out context (`is_pit_out_lap = True`) has been confirmed, while the cause of Driver 27 lap 40's missing `duration_sector_1` remains unresolved; proposed rules govern upcoming `apex.cleaning` implementation, and broader anomaly classifications remain under active review.

---

## 1. Purpose and Scope

This document defines the data-quality baseline and cleaning policy for historical Formula 1 lap records ingested into APEX, starting with the 2024 Bahrain Grand Prix Race dataset (`data/raw/2024_bahrain_race_laps.parquet`).

Its goal is to ensure that:
- Upstream timing observations are preserved faithfully without silent mutation.
- Analytical exclusions (such as pit-affected laps or track-incident laps) are represented explicitly through deterministic boolean/categorical flags rather than destructive deletion.
- Every transformation between `data/raw/` and `data/processed/` is reproducible, auditable, and aligned with downstream modelling requirements in `apex.features`, `apex.models`, and `apex.simulation`.

To keep provenance unambiguous, each section separates **Established Findings** (verified in profiling), **Proposed Policy Rules**, and **Open / Unresolved Questions** where applicable.

---

## 2. Raw-Data Preservation Principles

### Proposed Policy Rules
1. **Immutable raw store:** Files under `data/raw/` must never be overwritten, filtered, imputed, or edited in place by cleaning, feature-engineering, or analysis scripts.
2. **Traceable outputs:** All cleaned datasets must be generated deterministically into `data/processed/` from immutable raw inputs via version-controlled code in `src/apex/cleaning/`.
3. **Non-destructive flagging:** Genuine race events (pit stops, slow laps, lap-1 standing starts) must remain in the curated lap table and be annotated with explicit indicator columns so downstream consumers can opt in or out transparently.
4. **Reproducibility:** Every cleaning rule, threshold, and external reference (e.g., `pit` or `stints` endpoint joins) must be documented in this policy and configurable or pinned in code.

---

## 3. Duplicate Record Handling

### Established Findings
- The raw dataset contains **1,129 lap records** across **16 columns** covering **20 unique drivers** (laps 1–57).
- **0 exact duplicate rows** exist across all 16 columns (checked with sequence-valued `segments_sector_*` columns converted to hashable tuples during inspection).
- The natural composite key `(session_key, driver_number, lap_number)` is **100% unique** (0 duplicate key combinations).

### Proposed Policy Rules
1. Assert uniqueness of `(session_key, driver_number, lap_number)` as a mandatory ingestion/cleaning validation gate.
2. Fail loudly or quarantine conflicting records if a future session contains duplicate `(session_key, driver_number, lap_number)` entries rather than silently dropping rows.

---

## 4. Missing-Value Handling

### Established Findings
- **13 of 16 columns** have zero missing values, including `lap_duration` (**0 missing**), `duration_sector_2` (**0 missing**), `duration_sector_3` (**0 missing**), and `i2_speed` (**0 missing**).
- Missing values occur in exactly **3 columns**:
  - `duration_sector_1`: **2 missing** (`0.18%`)
  - `i1_speed`: **300 missing** (`26.57%`)
  - `st_speed`: **170 missing** (`15.06%`)

### Proposed Policy Rules
1. **No automatic imputation:** Missing measurements must remain `NULL`/`NaN` in cleaned datasets unless a specific downstream model explicitly requires and justifies an imputation strategy.
2. **Separate missingness from validity:** Missing ancillary telemetry (e.g., speed traps) must not cause an otherwise valid lap record to be discarded.
3. **Explicit completeness flags:** Downstream pipelines may add diagnostic boolean indicators (e.g., `has_complete_sectors`) without mutating the underlying measured fields.

---

## 5. Pit-Stop and Pit-Out Lap Treatment

### Established Findings
- Pit-out laps are explicitly flagged by `is_pit_out_lap` (`bool`, 0 missing values).
- Pit-stop event metadata (e.g., pit duration and lap context) is available from the OpenF1 `pit` endpoint for `session_key=9472`.
- Tyre compound labels and stint lap boundaries (`stint_number`, `compound`, `lap_start`, `lap_end`) are available from the OpenF1 `stints` endpoint for `session_key=9472`.
- Context inspection confirms that pit-in laps (the lap preceding `is_pit_out_lap == True`, such as Driver 77 lap 30 and Driver 10 lap 12) exhibit elevated `duration_sector_3` times due to pit-lane entry deceleration, even though `is_pit_out_lap` is `False` on the in-lap.

### Proposed Policy Rules
1. **Retain all pit-affected laps:** Both pit-in and pit-out laps are genuine race observations required for total race-time accounting, pit-loss estimation, and stint continuity; they must **not** be deleted from `data/processed/` base tables.
2. **Flag both boundaries:** Preserve `is_pit_out_lap` and derive an explicit pit-in-lap indicator (`is_pit_in_lap`, cross-validated against the OpenF1 `pit` endpoint and stint end boundaries from `stints`).
3. **Analytical separation:** Tyre degradation and baseline green-flag pace models should exclude pit-in and pit-out laps via explicit flag filters during feature/model assembly, while pit-loss models consume them directly.

---

## 6. Lap-Duration Anomaly Investigation

### Established Findings
- **0 non-positive (`<= 0`) values** exist in `lap_duration` or any sector-duration column.
- Statistical IQR screening (`1.5 * IQR` on raw `lap_duration`) flags 71 extreme laps (70 high, 1 low).
- Context-window inspection of extreme cases shows distinct physical causes rather than corrupt data:
  - **Pit out-laps:** e.g., Driver 77 lap 31 (`170.266s`, `is_pit_out_lap=True`), Driver 2 lap 11 (`132.438s`, `is_pit_out_lap=True`), Driver 27 lap 2 (`130.911s`, `is_pit_out_lap=True`), Driver 10 lap 13 (`124.565s`, `is_pit_out_lap=True`).
  - **Non-pit slow laps / on-track incidents:** e.g., Driver 2 lap 10 (`161.860s`, `is_pit_out_lap=False`), where all three sectors are heavily elevated immediately prior to pitting on lap 11.
  - **Standing-start Lap 1 & fast green-flag push laps:** e.g., Driver 1 lap 39 (`92.608s`, `is_pit_out_lap=False`), which falls below the lower IQR bound due to low fuel and fresh tyres rather than a timing error.

### Proposed Policy Rules
1. **Never auto-delete statistical outliers:** IQR or z-score thresholds may be used only to surface candidate rows for inspection, never as automated deletion rules.
2. **Context-first classification:** Extreme lap durations must be investigated in race context (preceding/following laps, pit flags, race-control/track-status events, and standing-start Lap 1 effects) before assigning an exclusion flag.
3. **Preserve valid fast laps:** Unusually fast laps (such as late-stint low-fuel laps) must be retained unless proven invalid by timing-loop error or track-limits deletion.

---

## 7. Sector-Duration Validation

### Established Findings
- Among the **1,127 rows** where `lap_duration`, `duration_sector_1`, `duration_sector_2`, and `duration_sector_3` are all present, **0 rows** exhibit `|lap_duration - (S1 + S2 + S3)| > 0.01s`.
- Only **2 rows** have missing `duration_sector_1`, and both carry valid `lap_duration`, `duration_sector_2`, and `duration_sector_3`:
  - **Driver 77, lap 31:** `duration_sector_1` is missing, `lap_duration` is `170.266` seconds, and `is_pit_out_lap` is `True`.
  - **Driver 27, lap 40:** `duration_sector_1` is missing, `lap_duration` is `97.088` seconds, and `is_pit_out_lap` is `False`. Cross-checking OpenF1 metadata shows the `pit` endpoint records a pit event for Driver 27 on lap 41, and the `stints` endpoint shows HARD stint 3 ending on lap 41 with SOFT stint 4 beginning on lap 42; however, the relationship between lap 40's missing Sector 1 measurement and the subsequent lap 41 pit event is **not proven**.

### Proposed Policy Rules
1. **Non-positivity check:** Reject or quarantine any row with `lap_duration <= 0` or `duration_sector_k <= 0` (none observed in the current dataset).
2. **Sector-sum reconciliation check:** Enforce `|lap_duration - (duration_sector_1 + duration_sector_2 + duration_sector_3)| <= 0.01s` whenever all four values are non-null, logging or flagging any violations for review.
3. **Partial sector handling:** Retain affected laps (including Driver 77 lap 31 and Driver 27 lap 40) and preserve missing `duration_sector_1` values as `NaN` rather than dropping the rows or blindly back-calculating missing sector times in raw/base cleaned tables.

---

## 8. Speed-Trap Missing-Value Treatment

### Established Findings
- `i1_speed` is missing in **300 of 1,129 rows (`26.57%`)** across all 20 drivers.
- `st_speed` is missing in **170 of 1,129 rows (`15.06%`)** across all 20 drivers.
- **52 rows** are missing both `i1_speed` and `st_speed` simultaneously.
- **0** of the missing `i1_speed` or `st_speed` rows occur on `is_pit_out_lap == True`, indicating the missingness is not solely caused by pit-lane exits.
- `i2_speed` has **0 missing values**.

### Proposed Policy Rules
1. **Keep missing as `NaN`:** Do not interpolate or impute `i1_speed` or `st_speed` in the cleaned base dataset; speed-trap dropouts are not required for lap-time or stint-level degradation modelling.
2. **Exclude from core lap-validity gates:** Missing `i1_speed` or `st_speed` must not invalidate a lap for pace, stint, or strategy analysis.
3. **Conditional handling for aero/drag studies:** If a future feature or model explicitly depends on speed-trap readings, missingness mechanisms (e.g., transponder/loop dropout vs. DRS/tow state) must be evaluated before choosing complete-case filtering or model-based treatment.

---

## 9. Processed Dataset Requirements

Any curated dataset emitted to `data/processed/` by `apex.cleaning` must satisfy the following baseline contract:

1. **Key integrity:** Unique, non-null `(session_key, driver_number, lap_number)` sorted deterministically by `driver_number`, `lap_number`.
2. **Schema & types:** Explicit, consistent column types (`int64`, `float64`, `bool`, UTC timestamps for `date_start`), with nested array columns (`segments_sector_1..3`) either cleanly typed or excluded into a dedicated telemetry-segments table if downstream tabular stores require flat schemas.
3. **Enriched strategy metadata:** Left-joined stint metadata (`stint_number`, `compound`, `tyre_age_at_start` / `stint_lap_number`) from OpenF1 `stints` and pit-event linkage from OpenF1 `pit`, validated against `lap_number` boundaries without dropping unmatched rows silently.
4. **Explicit quality & context flags:** Non-destructive boolean flags (e.g., `is_pit_out_lap`, `is_pit_in_lap`, `is_lap_one`, `has_complete_sectors`, and race-status/anomaly flags once finalised) so modelling scripts select clean-air subsets reproducibly.
5. **Automated validation & metadata:** Cleaning runs must verify row counts, key uniqueness, and sector-sum invariants via automated checks (`tests/`) and record the exact rule version/config used.

---

## 10. Known Limitations and Unresolved Questions

The anomaly classifications and cleaning rules in this document are **not yet finalised**. The following gaps remain open before implementing `src/apex/cleaning/`:

1. **Track-status & neutralisation data:** The current `laps` Parquet table does not include FIA/OpenF1 race-control or track-status streams (Yellow Flag, VSC, Safety Car, DRS enabled). Slow non-pit laps cannot yet be definitively separated into driver/car incidents vs. neutralisation periods.
2. **Pit-in lap identification rule:** Should `is_pit_in_lap` be derived strictly from OpenF1 `pit` timestamps/lap numbers, from `stints` (`lap_number == lap_end` excluding the final race lap), or by reconciling both? Edge cases (e.g., DNFs or drive-through penalties) need verification.
3. **Unresolved cause of Driver 27 lap 40 missing `duration_sector_1`:** Inspection has confirmed that Driver 77 lap 31 (`170.266s`) has `is_pit_out_lap=True`, whereas Driver 27 lap 40 (`97.088s`) has `is_pit_out_lap=False` and precedes a lap 41 pit event (HARD stint 3 ending on lap 41; SOFT stint 4 starting on lap 42). The root cause of lap 40's missing Sector 1 value remains unresolved, and lap 40 must not be classified as a pit-in lap without further verification.
4. **Speed-trap missingness mechanism:** The high missingness in `i1_speed` (`26.57%`) and `st_speed` (`15.06%`) across all drivers appears structural in the OpenF1 timing feed; its root cause (upstream timing feed vs. ingestion pagination/field behaviour) has not yet been confirmed.
5. **Lap 1 and standing-start treatment:** Lap 1 systematically includes standing-start acceleration and first-lap congestion; downstream clean-pace policies must decide whether Lap 1 receives a dedicated `is_lap_one` flag only or additional fuel/traffic handling.
6. **Multi-race generalisation:** All empirical counts above come from a single dry race (`2024 Bahrain GP`, `session_key=9472`). Wet sessions, Sprint weekends, red flags, and DNF-truncated stints will introduce additional edge cases requiring policy updates before multi-season ingestion.
