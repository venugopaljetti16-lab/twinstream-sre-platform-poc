# TwinStream SRE Platform POC

Proof-of-concept demonstrating Site Reliability Engineering capabilities for a cloud-native data platform: SLO/error budget management, chaos engineering orchestration, and Kubernetes fleet health control.

## Modules

### `slo_error_budget_engine.py`
Manages SLOs, error budgets, and multi-window burn rate alerting (Google SRE Workbook model).

- Define SLOs with configurable objectives (e.g. 99.9%) and rolling windows
- Track good/bad events and compute error budget remaining
- Multi-window burn rate alerting: fast (1h) + slow (6h) → PAGE; fast (6h) + slow (3d) → TICKET
- Forecast time-to-budget-exhaustion under current burn rate
- Incident impact analysis: budget consumed and post-incident SLO status

### `chaos_experiment_orchestrator.py`
Runs chaos engineering experiments with safety gates and blast-radius controls (Gremlin/LitmusChaos style).

- Experiment lifecycle: PENDING → SAFETY_CHECK → RUNNING → ANALYSING → COMPLETED/ABORTED
- Safety gates: error budget availability, fault magnitude limits, blast-radius cap
- Steady-state hypothesis verification (pre and post-experiment)
- Structured PIR evidence: RESILIENT / WEAKNESS_FOUND / ABORTED
- Protected service exclusions and concurrent experiment cap

### `k8s_fleet_health_controller.py`
Aggregates Kubernetes fleet health signals for data platform clusters (EKS/GKE).

- HPA scaling recommendations based on CPU/memory utilisation with cooldown enforcement
- PDB compliance checking: violations when ready pods fall below min_available
- Rolling update health assessment: stalled rollout and excess unavailability detection
- CrashLoopBackOff detection with severity classification (WARNING → CRASH_LOOP → CRITICAL)
- Node capacity planning with CPU and memory overcommit checks
- Fleet health summary: HEALTHY / DEGRADED / UNHEALTHY with actionable breakdowns

## Test Suite

**69 tests — 100% pass**

```
pytest test_twinstream_sre.py
```

Test classes:
- `TestSLORegistration` — SLO definition and validation
- `TestBudgetState` — error budget computation and status transitions
- `TestBurnRateAlerting` — multi-window burn rate alert decisions
- `TestIncidentImpact` — budget impact per outage
- `TestSLOSummary` — fleet-wide SLO summary
- `TestSafetyGates` — chaos experiment pre-flight safety checks
- `TestHypothesisVerification` — steady-state hypothesis confirmed/refuted/inconclusive
- `TestExperimentLifecycle` — full lifecycle from PENDING to COMPLETED/ABORTED + PIR
- `TestHPARecommendations` — scale-up, scale-down, cooldown, max-replicas cap
- `TestPDBCompliance` — compliant, violation, warning, max_unavailable spec
- `TestRolloutHealth` — complete, in-progress, stalled, excess unavailability
- `TestCrashLoopDetection` — severity levels from zero restarts to CRITICAL
- `TestNodeCapacity` — schedulable, CPU overcommit, memory overcommit
- `TestFleetHealthController` — end-to-end fleet summary with injected failure scenarios

## Stack

Pure Python standard library — no external dependencies required.
