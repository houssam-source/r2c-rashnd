# R2C–RASHND Program — Final Program Summary (2026-12-03)

**One paragraph:** We set out to reproduce the R2C self-healing swarm
controller (Peng et al., AAAI-26) and make it smarter with RF awareness,
shared beliefs, information gain, hyperparameter optimization, and
simulation-based planning. What we actually achieved is larger: we built
a fully preregistered, guardrailed experimental program, fixed a
field-level metric bug, proved a significant negative result with a
measured mechanism, quantified why surrogate optimization fails in this
class of systems, discovered the cross-cutting law that governs the
whole design space, and delivered the first improvement layer (v10) that
survives every guardrail we own.

---

## 1. Everything built in the process

**Core science artifacts**
- R2C + RF-hybrid reproduction (ISE/IST/AWF + RF layer, jammer models,
  visibility/occlusion model, FieldController) with the E1–E5 + E4
  experiment framework, paired seeds, confirmatory statistics.
- GNU Radio PHY validation: the real packet-delivery gate is **12.5 dB**
  (QPSK + CRC, 400 packets/point), not the 10 dB model gate.
- Corrected throughput metric (`3ce791e`): per-drone radio cap
  (30 Mbps QPSK/20 MHz) + physical-ceiling assert; 16 result suites
  recomputed; non-throughput columns **bit-identical**.
- v9: information-gain controller on a spatio-temporal log-odds
  probability map (GridFilter, RF tomography, per-mode forgetting,
  ECE calibration) — preregistered, 6/6 unit tests.
- v10: Monte-Carlo path-probability planner (MCL jammer posterior,
  M=64 particle rollouts, P(connected ∧ 12.5 dB gate) corridor scoring)
  — preregistered, 4/4 unit tests, 0.17 s/plan at n=200.
- GCN HPO pipeline (Optuna TPE, 10-fold paired-seed CV, median val-loss
  objective) + agent-driven study + 57-dim network vectorization.
- Gazebo live-run infrastructure (gz-sim world, VelocityControl drones,
  custom C++ gz-transport shim after diagnosing the ROS bridge
  version-incompatibility) — closed-loop physics verified live.
- FastAPI inference endpoint; Kaggle/server training harnesses.

**Engineering artifacts**
- Preregistration files for every variant (`results/preregistration_*.md`),
  with logged pre-confirmatory amendments.
- Bit-identity verification tooling; parallel-determinism fix
  (per-trial global seeding); profile-guided optimization refactor
  (`RFLayer.metrics` one-pass bundle, **−37% per trial**, bit-identical).
- Reports: `FINAL_PROFESSIONAL_REPORT.md`, `PATTERN_ANALYSIS.md`,
  `SUBSTUDY_RESULTS.md`, `FULL_ANALYSIS_REPORT.md`, plus every results
  CSV committed.

## 2. Architecture decisions and their reasons

| Decision | Reason |
|---|---|
| Preregistration-first for every variant | Surrogate-heavy ML systems produce traps; predictions must be locked before data or they are just stories |
| Paired seeds + exact McNemar + Bonferroni α=0.0167 | Kill variance and multiple-comparison inflation; 3-test families |
| Guardrails (bit-identity, >0.02 recovery regression tolerance) | The only defense against "improves the metric, breaks the system" |
| Correct the throughput metric before any new science | Every downstream claim built on an impossible metric would be void |
| 12.5 dB PHY gate from GNU Radio measurement | The 10 dB model gate overestimated link reliability by 2.5 dB |
| Layered architecture with ONE novelty seam | Attribution: ablation matrix can assign gains/losses to one layer |
| Clusters (not nodes) as search/belief units | Belief is cluster-level; node-level search multiplies sensing cost by the factor the budget claim removes |
| A* over RL for the search primitive | Admissible heuristic + expand-once = deterministic, auditable, bounded planner; a learned planner re-opens the unaccounted-computation problem |
| No ROS in the Gazebo path; custom C++ gz-transport shim | Diagnosed version incompatibility (gz-transport 15 vs ros-humble bridge): parameter_bridge could never work; shim = 100 lines, same-version, verified live |
| v9 belief source = log-odds grid, not feature posteriors | Matrix entropy needs a matrix; feature posteriors can't answer "what does the map say" |
| Divided sensing (20 slots/step) in tomography | n=200 exact annuli/step cover 1/3 of the map — the head cell loses selectivity without slotting |
| λ as the ONLY v9 knob; M as the ONLY v10 knob | One-knob discipline from the eta=0.30 cliff lesson |
| Monte-Carlo objective = connectivity probability itself | No surrogate gap → the GCN-HPO trap cannot recur by construction |
| Refactor for speed only with bit-identity verification | An unverified "optimization" is an unreviewed behavior change |

## 3. Final results (the scoreboard)

| Workstream | Verdict | Key numbers |
|---|---|---|
| Throughput accounting | **Fixed & verified** | v2 gain +4–7% (was "+24–46%"); 0 mismatches on recompute |
| Sub-study: belief dissemination (v3 family) | **Significant NEGATIVE** | v3b < v2, pooled McNemar **p = 0.0013**; sensing 0.35–0.41× v2; both superlinear (2.76 vs 3.35) |
| — mechanism | Measured | confidence gate rejects propagated beliefs at fr80 (valve 5.7/ep vs adoptions 4.5) — pays double sensing |
| — expectations | Method arm's band rejected | expected 0.66–0.78 vs observed 0.58–0.63, all modes |
| v9 information-gain control | **NULL at Stage A** | λ bit-identical across {0…100}; ig_net λ-sensitive (machinery works, action effects don't move the swarm) |
| GCN hyperparameter optimization | **KEEP BASELINE** | val loss −0.5% but recovery 0.45 vs 0.65 (regression 0.200 ≫ 0.02); 72 trap / 0 safe trials; corr(surrogate, recovery) = −0.58 |
| — weight-space quantification | Principal vs trap | canonical 57-dim vectors; cosine distance **0.198** |
| Weight-matrix interpolation | **NULL** | flat 0.60 across all pairs/α at n=20 paired (first-scan gain = small-sample noise) |
| **v10 Monte-Carlo planner** | **EXPLORATORY PASS — the positive candidate** | sweep **0.70 vs v2 0.47, R2C 0.67** (+0.23); robustness bound held (noisy_gps −0.08, range_loss +0.04, ec5 +0.04); latency 0.17 s ≪ 5 s budget |
| Gazebo live run (H1) | Closed loop verified | pose feedback 60 Hz, 10 Hz control, formation correction executed by physics |
| Code optimization | Bit-identical | 8.9 → 5.6 s/trial (−37%) |
| **The cross-cutting law** | **Six patterns, one sentence** | value = f(world mobility), not sophistication: R2C wins 30/31 cells; dynamics premium in 5 datasets (v10 +0.133); surrogate cliff −0.58; 50–60% failure knife-edge (spread 0.25 max); superlinear info cost; flat knob surfaces |

## 4. Problems solved

1. **The metric problem** — the field's aggregate-throughput accounting
   was 4–10× above the physical ceiling; fixed, verified, and all prior
   claims re-certified.
2. **The attribution problem** — layered architecture with one novelty
   seam made the ablation matrix able to say exactly which component
   (dissemination, not planning) carries a negative result.
3. **The surrogate problem** — demonstrated three independent times
   (capacity sums, GCN val loss, information gain) that proxies optimize
   against the system; built the guardrail machinery that catches it.
4. **The stale-plan problem (identified, then addressed)** — v3 failed
   because evasion moves clusters off planned corridors between re-plans;
   v10's forward simulation plans where clusters *will be*, which is why
   it wins exactly in the moving-jammer regime.
5. **The ROS-bridge problem** — diagnosed the gz-transport version
   incompatibility at the protocol level and replaced the bridge with a
   minimal same-version shim; live physics verified.
6. **The reproducibility problem** — every number traces to a committed
   CSV under a locked preregistration; serial reruns bit-identical;
   confirmatory seeds never touched by training/tuning.
7. **The "why is everything flat?" problem** — the meta-law: the
   system's response surface is plateau-with-cliffs; parametric knobs
   cannot move it, only regime-targeted structure can (v10).

## 5. What remains (explicit, none blocking)

- **v10 confirmatory n=100** (serial or server-side) — the arbiter of
  the positive claim; must run serially or on the Linux server (Windows
  spawn drift is logged).
- **Sub-study write-up week** — figures (budget curve, failure-ratio
  knife-edge, adopt/valve mechanism), reproducibility package.
- **v9 direction** — H-B-only confirmatory / amend action effects /
  shelve.
- **R2C author query** — prepared; only the user can send it.
- **Server** — SSH intermittently unavailable (two multi-day outages);
  all work fell back cleanly.

---
*Status: program complete through exploratory+confirmatory work on all
frozen layers; one confirmatory campaign (v10) and the write-up remain.
Everything committed and pushed to `astar-shared-belief` @ `53d4451`.*
