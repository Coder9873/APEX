# APEX Research Experiment Log

> **Usage:** Record each modelling, simulation, or optimisation experiment chronologically. Report observed metrics, sample sizes, and failure modes strictly as measured—never extrapolate or omit negative results.

---

## Experiment Template

Copy the template below for each new experiment (`EXP-001`, `EXP-002`, etc.).

```markdown
## EXP-XXX: <Short Descriptive Title>

- **Date:** YYYY-MM-DD
- **Author:** <Name>
- **Status:** Planned | Running | Completed | Abandoned
- **Code / Config Ref:** `<git commit or branch>`, `<configs/file.yaml>`

### 1. Hypothesis
State the specific, falsifiable hypothesis being tested and which assumption ID(s) from `docs/assumptions.md` it addresses.

### 2. Dataset
- **Seasons / Events:** e.g., `<seasons, circuits, session types>`
- **Row / Stint Count:** `<exact counts after filtering>`
- **Inclusion / Exclusion Criteria:** `<clean-air rules, dry/wet filter, SC/VSC exclusions>`
- **Data Snapshot / Cache Version:** `<path or hash>`

### 3. Methodology
- **Baseline:** `<simple baseline model or strategy>`
- **Candidate Approach:** `<model family, features, solver, or simulation setup>`
- **Validation Protocol:** `<temporal split / leave-one-event-out CV / backtest window>`
- **Metrics:** `<MAE, RMSE, CRPS, log-loss, expected race time delta, etc.>`

### 4. Results
- Summarize quantitative results vs. baseline (include uncertainty intervals / fold variance).
- Link relevant plots or notebooks if applicable.

### 5. Limitations
- Note confounders, data leakage risks, edge cases, or unmodelled effects observed.

### 6. Next Steps
- Concrete follow-up action: adopt, refine, falsify assumption, or archive.
```

---

## Log Entries

*No experiments have been executed yet (Milestone 1: Project Foundation).*
