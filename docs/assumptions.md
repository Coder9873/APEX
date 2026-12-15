# APEX Assumptions Register

> **Purpose:** Record domain facts, modelling assumptions, confounding factors, and data-quality risks explicitly so every assumption is testable and auditable as the system evolves.

---

## 1. Known Facts vs. Assumptions Requiring Validation

### 1.1 Known Facts (Domain & Data Constraints)

| ID | Statement | Basis / Source | Implications for APEX |
| :--- | :--- | :--- | :--- |
| **F-01** | Car fuel mass decreases monotonically over green-flag race laps because refuelling during the race is prohibited in modern Formula 1. | FIA Formula 1 Sporting/Technical Regulations. | Lighter fuel loads produce an underlying lap-time improvement trend ("fuel effect") that opposes tyre wear. |
| **F-02** | Exact team fuel loads, engine modes, energy deployment maps, and internal tyre-temperature telemetry are private and absent from public timing feeds. | Public timing / FastF1 data availability. | Fuel mass and driver/car energy management must be treated as latent or approximated via proxies rather than observed directly. |
| **F-03** | Public compound labels (`SOFT`, `MEDIUM`, `HARD`, `INTERMEDIATE`, `WET`) map to different underlying Pirelli compound specifications (e.g., C1–C5/C6) depending on circuit and season. | Pirelli / FIA event tyre allocations. | A "Medium" at one Grand Prix is not physically identical to a "Medium" at another; models must condition on event/compound allocation rather than label alone. |
| **F-04** | Pit stops incur non-constant time loss due to pit-lane speed limits, circuit geometry, pit-box execution variance, and neutralisation state (green flag vs. VSC/SC). | Sporting regulations and circuit layouts. | Pit-loss must be modelled conditional on track and neutralisation status, not as a universal constant. |

### 1.2 Assumptions Requiring Validation

| ID | Assumption | Risk if Violated | Planned Validation Approach |
| :--- | :--- | :--- | :--- |
| **A-01** | **Additivity / separability of fuel burn and tyre degradation:** Baseline pace improvement from fuel burn can be separated from stint-age tyre degradation over dry stints. | Systematic bias in estimated degradation slopes (under- or over-estimating late-stint drop-off). | Compare joint hierarchical/mixed-effects specifications against non-linear interaction terms on multi-stint dry races; inspect residuals by stint number and race distance. |
| **A-02** | **Exchangeability across stints within a compound/circuit regime:** Degradation parameters estimated on earlier stints or prior sessions transfer to later race stints after adjusting for track/fuel state. | Poor out-of-sample lap-time predictions when track grip or thermal conditions shift mid-race. | Perform rolling/leave-one-race-out cross-validation and compare practice/qualifying-informed priors against race-only fits. |
| **A-03** | **Conditional independence of Safety Car / VSC arrivals:** Neutralisation events can be modelled as circuit- and race-progress-conditioned stochastic processes (e.g., hazard rate) rather than adversarial agent behaviour. | Mispricing the expected value of delaying pit stops or gambling on cheap pit stops. | Test empirical hazard rates against lap number, circuit street/permanent classification, and field spread across historical seasons. |
| **A-04** | **Representative clean-air pace filtering:** Filtering out traffic, yellow flags, and pit laps yields an unbiased estimate of underlying tyre/car pace. | Selection bias if slow cars spend more time in traffic or if drivers manage tyres differently in clean air vs. DRS trains. | Sensitivity analysis comparing strict vs. relaxed clean-air filters and explicit gap-to-car-ahead covariates. |
| **A-05** | **Regulation-era comparability:** Historical data from recent regulation cycles can be pooled or hierarchically shrunk without distorting current-era parameters. | Structural breaks (aerodynamic rules, tyre construction changes) corrupt parameter estimates. | Test era/season fixed effects and evaluate predictive degradation error across season boundaries. |

---

## 2. Confounding Factors in Tyre Degradation Analysis

Estimating true tyre degradation from observational race lap times is confounded by multiple concurrent effects:

1. **Fuel Mass Burn:** Decreasing fuel weight makes the car inherently faster lap-over-lap, partially or fully masking early-stint thermal/mechanical tyre wear.
2. **Track Evolution & Environmental Drift:** Rubber deposition ("rubbering-in"), track temperature shifts, cloud cover, wind gusts, and rain onset alter baseline grip throughout a session.
3. **Traffic, Dirty Air & DRS Trains:** Running within ~1–2 seconds of a preceding car causes aerodynamic downforce loss, higher tyre sliding/overheating, and artificially slow lap times unrelated to nominal stint age.
4. **Driver Pace Management & Energy Deployment:** Drivers frequently execute lift-and-coast, target delta times, or tyre preservation phases—especially in early stints or when protecting a gap—violating any assumption of constant "push" effort.
5. **Pit In-Laps, Out-Laps & Track Limits:** Pit-entry/exit deltas, cold-tyre warm-up on out-laps, blue-flag yielding, and deleted lap times distort raw lap sequences if not isolated.
6. **In-Race Car State Changes:** Front-wing damage, brake/PU cooling adjustments, and mid-season aerodynamic upgrades change a car's baseline pace independently of tyre age.
7. **Stint Censoring (Survivorship Bias):** Faster or lower-degrading stints may run longer before pitting, while high-degradation stints pit earlier ("informative censoring"), biasing naive lap-by-age averages downward at high tyre ages.

---

## 3. Data Quality & Missing-Data Considerations

1. **Timing & Telemetry Dropouts:** FastF1 aggregates FIA timing and F1 live-timing feeds, which occasionally contain missing sector times, `NaT` timestamps, duplicate rows, or misaligned lap boundaries after red flags.
2. **Incomplete Compound / Tyre-Age Metadata:** Historical seasons or interrupted sessions can have missing compound labels, unknown scrubbed-set vs. new-set history, or reset lap counters.
3. **Weather Sampling Granularity:** Trackside weather sensors provide point measurements at coarse intervals and do not capture localized track dampness or corner-by-corner wind effects.
4. **Neutralisation Boundary Effects:** Yellow-flag sectors, VSC deployment/ending transitions, and Safety Car queue-up laps affect different cars unevenly depending on track position when the flag triggers.
5. **Sprint Weekends & Wet Races:** Sprint formats alter practice running (less long-run data) and wet/drying tracks introduce discontinuous crossover points between slick, intermediate, and wet tyres.
6. **Right-Censored Stints:** DNFs, red-flag endings, and end-of-race chequered flags truncate stints prematurely; cleaning and modelling pipelines must record censoring flags rather than dropping incomplete stints silently.

---

## 4. Governance

- New assumptions discovered during EDA or model development must be added to this register before relying on them in simulation or optimisation.
- When an assumption is empirically falsified or confirmed, update its status and link the corresponding experiment ID in [experiment_log.md](experiment_log.md).
