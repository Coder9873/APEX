# APEX Race & Session Configuration

> **Scope:** Day 9 configuration foundation. This defines a validated YAML format and reusable loader (`apex.config.race_config`) for identifying a single race/session and scoping its data directories. It does **not** migrate existing Bahrain scripts or enable multi-race model pooling yet.

---

## 1. Configuration Format

Each race/session configuration is a YAML mapping stored under `configs/` (for example, `configs/2024_bahrain_race.yaml`).

### Field Reference

| Field | Required | Type | Validation Rules | Default (if omitted) |
| :--- | :---: | :--- | :--- | :--- |
| `season` | Yes | `int` | Strict positive integer (no booleans/floats/strings), `1950 <= season <= 2100`. | — |
| `event_name` | Yes | `str` | Non-empty string after stripping whitespace. | — |
| `session_type` | Yes | `str` | Non-empty string after stripping whitespace (e.g., `"Race"`, `"Sprint"`). | — |
| `session_key` | Yes | `int` | Strict positive integer (`> 0`, no booleans/floats/strings). | — |
| `meeting_key` | No | `int \| null` | If provided and non-null, strict positive integer (`> 0`). | `None` |
| `raw_data_dir` | No | `str \| Path` | Non-empty path string without null bytes. | `data/raw/{season}/{session_key}` |
| `processed_data_dir` | No | `str \| Path` | Non-empty path string without null bytes. | `data/processed/{season}/{session_key}` |

Unknown top-level keys are rejected to catch typos early. Loaded `RaceConfig` instances are immutable (`@dataclass(frozen=True)`).

---

## 2. Example Configuration (`configs/2024_bahrain_race.yaml`)

```yaml
season: 2024
event_name: "Bahrain Grand Prix"
session_type: "Race"
session_key: 9472
meeting_key: 1229
raw_data_dir: "data/raw/2024/9472"
processed_data_dir: "data/processed/2024/9472"
```

Identifiers above are verified against the existing 2024 Bahrain GP enriched dataset (`session_key = 9472`, `meeting_key = 1229`).

---

## 3. Usage in Python

```python
from pathlib import Path
from apex.config import load_race_config

cfg = load_race_config("configs/2024_bahrain_race.yaml")

print(cfg.season, cfg.event_name, cfg.session_key, cfg.meeting_key)
print(cfg.raw_data_dir)        # data/raw/2024/9472
print(cfg.processed_data_dir)  # data/processed/2024/9472

# Resolve relative paths explicitly against a project root if needed:
project_root = Path(".").resolve()
raw_dir = cfg.resolve_raw_data_dir(project_root)
processed_dir = cfg.resolve_processed_data_dir(project_root)
```

---

## 4. Error Handling

- **Missing file:** `load_race_config()` raises `FileNotFoundError` with the missing path.
- **Directory path or unreadable file:** raises `ValueError`.
- **Empty or malformed YAML / non-mapping root:** raises `ValueError` referencing the source file.
- **Missing required fields / unknown keys / invalid types or ranges:** raises `ValueError` naming the offending field(s).

---

## 5. How This Supports Future Multi-Race Processing

1. **Collision-free storage:** Partitioning data under `data/raw/{season}/{session_key}/` and `data/processed/{season}/{session_key}/` ensures two races never overwrite each other's files.
2. **Elimination of hardcoded scripts:** Future CLI pipelines can accept `--config configs/<event>.yaml` instead of embedding `SESSION_KEY = 9472` or fixed Bahrain filenames inside Python code.
3. **Explicit provenance:** `season`, `session_key`, and optional `meeting_key` travel together in one validated, immutable object, ready to feed future ingestion, validation, database, and model-registry layers.

Existing flat Bahrain datasets (`data/raw/2024_bahrain_race_laps.parquet`, `data/processed/2024_bahrain_race_laps_stint_enriched.parquet`) and existing scripts remain unchanged until explicit migration work is scheduled.
