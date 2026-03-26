"""
Chaos Experiment Orchestrator
==============================
Runs chaos engineering experiments against cloud-native data platform
services — modelling Gremlin / LitmusChaos style fault injection with
safety gates, blast-radius controls, and a full audit trail.

Key capabilities:
- Define experiments with hypotheses, fault types, and target selectors
- Safety gate evaluation before execution (budget, dependency health)
- Blast radius limiter (max concurrent experiments, service exclusions)
- Steady-state hypothesis verification (pre and post)
- Experiment lifecycle: PENDING → RUNNING → ANALYSING → COMPLETED/ABORTED
- Structured PIR (post-incident review) evidence generation
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Set


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Safety thresholds
MIN_ERROR_BUDGET_PCT_TO_RUN = 0.20   # Need ≥ 20 % budget before experimenting
MAX_CONCURRENT_EXPERIMENTS = 3        # Global blast-radius cap
MAX_AFFECTED_SERVICES = 2             # Per-experiment service limit

# Fault injection parameters
CPU_SPIKE_MAX_PCT = 80               # Won't exceed 80 % CPU injection
LATENCY_MAX_MS = 5_000               # Won't inject > 5 s latency
PACKET_LOSS_MAX_PCT = 50             # Won't drop more than 50 % packets

# Hypothesis tolerance
SSH_TOLERANCE_PCT = 0.05             # 5 % allowed deviation from baseline


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class FaultType(Enum):
    CPU_SPIKE = "cpu_spike"
    MEMORY_PRESSURE = "memory_pressure"
    NETWORK_LATENCY = "network_latency"
    PACKET_LOSS = "packet_loss"
    POD_KILL = "pod_kill"
    DISK_FILL = "disk_fill"
    DNS_FAILURE = "dns_failure"
    DEPENDENCY_BLACKHOLE = "dependency_blackhole"


class ExperimentState(Enum):
    PENDING = "pending"
    SAFETY_CHECK = "safety_check"
    RUNNING = "running"
    ANALYSING = "analysing"
    COMPLETED = "completed"
    ABORTED = "aborted"
    BLOCKED = "blocked"


class HypothesisVerdict(Enum):
    CONFIRMED = "confirmed"     # System behaved as expected
    REFUTED = "refuted"         # System did NOT behave as expected
    INCONCLUSIVE = "inconclusive"


class SafetyGateResult(Enum):
    PASS = "pass"
    WARN = "warn"
    BLOCK = "block"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TargetSelector:
    service: str
    namespace: str = "default"
    label_selector: str = ""
    percentage: int = 100           # Percentage of matching pods affected


@dataclass
class FaultConfig:
    fault_type: FaultType
    duration_seconds: int
    magnitude: float                # 0–100 for percentage-based faults; ms for latency
    target: TargetSelector


@dataclass
class SteadyStateHypothesis:
    """Defines the expected normal behaviour metrics to verify before/after."""
    hypothesis_id: str
    description: str
    # Metric name → (baseline_value, tolerance_pct)
    metrics: Dict[str, tuple]       # e.g. {"error_rate": (0.01, 0.05)}


@dataclass
class HypothesisResult:
    hypothesis_id: str
    verdict: HypothesisVerdict
    phase: str                      # "pre" or "post"
    metric_results: Dict[str, dict] # metric → {baseline, observed, within_tolerance}
    notes: str = ""


@dataclass
class SafetyGate:
    gate_id: str
    description: str
    result: SafetyGateResult
    reason: str


@dataclass
class ExperimentDefinition:
    title: str
    description: str
    hypothesis: SteadyStateHypothesis
    faults: List[FaultConfig]
    rollback_on_failure: bool = True
    tags: List[str] = field(default_factory=list)


@dataclass
class ExperimentRun:
    run_id: str
    definition: ExperimentDefinition
    state: ExperimentState
    safety_gates: List[SafetyGate] = field(default_factory=list)
    pre_hypothesis: Optional[HypothesisResult] = None
    post_hypothesis: Optional[HypothesisResult] = None
    fault_events: List[dict] = field(default_factory=list)
    abort_reason: str = ""
    pir_evidence: dict = field(default_factory=dict)


@dataclass
class BlastRadiusReport:
    total_active: int
    affected_services: Set[str]
    can_add_experiment: bool
    blocking_reason: str


# ---------------------------------------------------------------------------
# Safety Gate Evaluators
# ---------------------------------------------------------------------------

def evaluate_budget_gate(error_budget_pct: float) -> SafetyGate:
    if error_budget_pct >= MIN_ERROR_BUDGET_PCT_TO_RUN:
        return SafetyGate(
            gate_id="budget_gate",
            description="Error budget availability",
            result=SafetyGateResult.PASS,
            reason=f"Budget {error_budget_pct*100:.1f}% ≥ {MIN_ERROR_BUDGET_PCT_TO_RUN*100:.0f}% threshold",
        )
    return SafetyGate(
        gate_id="budget_gate",
        description="Error budget availability",
        result=SafetyGateResult.BLOCK,
        reason=f"Budget {error_budget_pct*100:.1f}% < {MIN_ERROR_BUDGET_PCT_TO_RUN*100:.0f}% — experiment blocked to protect SLO",
    )


def evaluate_fault_magnitude_gate(fault: FaultConfig) -> SafetyGate:
    violations = []
    if fault.fault_type == FaultType.CPU_SPIKE and fault.magnitude > CPU_SPIKE_MAX_PCT:
        violations.append(f"CPU {fault.magnitude}% > max {CPU_SPIKE_MAX_PCT}%")
    if fault.fault_type == FaultType.NETWORK_LATENCY and fault.magnitude > LATENCY_MAX_MS:
        violations.append(f"Latency {fault.magnitude}ms > max {LATENCY_MAX_MS}ms")
    if fault.fault_type == FaultType.PACKET_LOSS and fault.magnitude > PACKET_LOSS_MAX_PCT:
        violations.append(f"Packet loss {fault.magnitude}% > max {PACKET_LOSS_MAX_PCT}%")
    if violations:
        return SafetyGate(
            gate_id="magnitude_gate",
            description="Fault magnitude limits",
            result=SafetyGateResult.BLOCK,
            reason="; ".join(violations),
        )
    return SafetyGate(
        gate_id="magnitude_gate",
        description="Fault magnitude limits",
        result=SafetyGateResult.PASS,
        reason="All fault magnitudes within safe limits",
    )


def evaluate_blast_radius_gate(
    experiment: ExperimentDefinition,
    active_runs: int,
    protected_services: Set[str],
) -> SafetyGate:
    affected = {f.target.service for f in experiment.faults}
    blocked_services = affected & protected_services
    if blocked_services:
        return SafetyGate(
            gate_id="blast_radius_gate",
            description="Protected service exclusion",
            result=SafetyGateResult.BLOCK,
            reason=f"Experiment targets protected service(s): {blocked_services}",
        )
    if active_runs >= MAX_CONCURRENT_EXPERIMENTS:
        return SafetyGate(
            gate_id="blast_radius_gate",
            description="Concurrent experiment cap",
            result=SafetyGateResult.BLOCK,
            reason=f"Max concurrent experiments ({MAX_CONCURRENT_EXPERIMENTS}) already running",
        )
    if len(affected) > MAX_AFFECTED_SERVICES:
        return SafetyGate(
            gate_id="blast_radius_gate",
            description="Per-experiment service limit",
            result=SafetyGateResult.BLOCK,
            reason=f"Experiment affects {len(affected)} services > max {MAX_AFFECTED_SERVICES}",
        )
    return SafetyGate(
        gate_id="blast_radius_gate",
        description="Blast radius check",
        result=SafetyGateResult.PASS,
        reason=f"Affects {len(affected)} service(s), {active_runs} concurrent runs",
    )


# ---------------------------------------------------------------------------
# Hypothesis Verifier
# ---------------------------------------------------------------------------

def verify_hypothesis(
    hypothesis: SteadyStateHypothesis,
    observed_metrics: Dict[str, float],
    phase: str,
) -> HypothesisResult:
    """
    Verify steady-state hypothesis against observed metrics.

    For each metric: check |observed - baseline| / baseline ≤ tolerance.
    """
    metric_results: Dict[str, dict] = {}
    all_within = True

    for metric, (baseline, tolerance) in hypothesis.metrics.items():
        observed = observed_metrics.get(metric)
        if observed is None:
            metric_results[metric] = {
                "baseline": baseline,
                "observed": None,
                "within_tolerance": False,
                "note": "metric missing",
            }
            all_within = False
            continue

        if baseline == 0:
            within = observed == 0
        else:
            deviation = abs(observed - baseline) / abs(baseline)
            within = deviation <= tolerance

        metric_results[metric] = {
            "baseline": baseline,
            "observed": observed,
            "within_tolerance": within,
        }
        if not within:
            all_within = False

    if not observed_metrics:
        verdict = HypothesisVerdict.INCONCLUSIVE
    elif all_within:
        verdict = HypothesisVerdict.CONFIRMED
    else:
        verdict = HypothesisVerdict.REFUTED

    return HypothesisResult(
        hypothesis_id=hypothesis.hypothesis_id,
        verdict=verdict,
        phase=phase,
        metric_results=metric_results,
    )


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class ChaosExperimentOrchestrator:
    """
    Manages the lifecycle of chaos experiments with safety enforcement,
    blast-radius control, and audit trail generation.
    """

    def __init__(self, protected_services: Optional[Set[str]] = None) -> None:
        self._runs: Dict[str, ExperimentRun] = {}
        self._protected_services: Set[str] = protected_services or set()

    # ------------------------------------------------------------------
    # Active run helpers
    # ------------------------------------------------------------------

    def _active_count(self) -> int:
        return sum(
            1 for r in self._runs.values()
            if r.state == ExperimentState.RUNNING
        )

    def get_run(self, run_id: str) -> ExperimentRun:
        if run_id not in self._runs:
            raise KeyError(f"Run '{run_id}' not found")
        return self._runs[run_id]

    # ------------------------------------------------------------------
    # Experiment creation
    # ------------------------------------------------------------------

    def create_run(self, definition: ExperimentDefinition) -> ExperimentRun:
        run_id = str(uuid.uuid4())[:8]
        run = ExperimentRun(
            run_id=run_id,
            definition=definition,
            state=ExperimentState.PENDING,
        )
        self._runs[run_id] = run
        return run

    # ------------------------------------------------------------------
    # Safety gate evaluation
    # ------------------------------------------------------------------

    def evaluate_safety(
        self, run_id: str, error_budget_pct: float
    ) -> List[SafetyGate]:
        run = self.get_run(run_id)
        run.state = ExperimentState.SAFETY_CHECK
        gates: List[SafetyGate] = []

        gates.append(evaluate_budget_gate(error_budget_pct))
        for fault in run.definition.faults:
            gates.append(evaluate_fault_magnitude_gate(fault))
        gates.append(
            evaluate_blast_radius_gate(
                run.definition, self._active_count(), self._protected_services
            )
        )

        run.safety_gates = gates
        blocked = any(g.result == SafetyGateResult.BLOCK for g in gates)
        if blocked:
            run.state = ExperimentState.BLOCKED
            run.abort_reason = next(
                g.reason for g in gates if g.result == SafetyGateResult.BLOCK
            )
        return gates

    # ------------------------------------------------------------------
    # Hypothesis verification steps
    # ------------------------------------------------------------------

    def verify_pre_hypothesis(
        self, run_id: str, observed_metrics: Dict[str, float]
    ) -> HypothesisResult:
        run = self.get_run(run_id)
        result = verify_hypothesis(run.definition.hypothesis, observed_metrics, "pre")
        run.pre_hypothesis = result
        if result.verdict == HypothesisVerdict.REFUTED:
            run.state = ExperimentState.ABORTED
            run.abort_reason = "Pre-experiment steady state not confirmed — system not healthy"
        return result

    def verify_post_hypothesis(
        self, run_id: str, observed_metrics: Dict[str, float]
    ) -> HypothesisResult:
        run = self.get_run(run_id)
        result = verify_hypothesis(run.definition.hypothesis, observed_metrics, "post")
        run.post_hypothesis = result
        return result

    # ------------------------------------------------------------------
    # Fault injection lifecycle
    # ------------------------------------------------------------------

    def start_experiment(self, run_id: str) -> None:
        run = self.get_run(run_id)
        if run.state not in (ExperimentState.SAFETY_CHECK, ExperimentState.PENDING):
            raise RuntimeError(
                f"Cannot start run in state {run.state.value} — must pass safety gates first"
            )
        if run.state == ExperimentState.BLOCKED:
            raise RuntimeError(f"Run is BLOCKED: {run.abort_reason}")
        run.state = ExperimentState.RUNNING
        run.fault_events.append({
            "event": "experiment_started",
            "faults": [
                {"type": f.fault_type.value, "magnitude": f.magnitude,
                 "service": f.target.service, "duration": f.duration_seconds}
                for f in run.definition.faults
            ],
        })

    def inject_fault(self, run_id: str, fault_index: int, result: str) -> None:
        """Record the outcome of an individual fault injection step."""
        run = self.get_run(run_id)
        fault = run.definition.faults[fault_index]
        run.fault_events.append({
            "event": "fault_injected",
            "fault_type": fault.fault_type.value,
            "target": fault.target.service,
            "magnitude": fault.magnitude,
            "result": result,
        })

    def abort_experiment(self, run_id: str, reason: str) -> None:
        run = self.get_run(run_id)
        run.state = ExperimentState.ABORTED
        run.abort_reason = reason
        run.fault_events.append({"event": "experiment_aborted", "reason": reason})

    def complete_experiment(self, run_id: str) -> None:
        run = self.get_run(run_id)
        run.state = ExperimentState.ANALYSING
        run.fault_events.append({"event": "experiment_completed"})
        run.state = ExperimentState.COMPLETED

    # ------------------------------------------------------------------
    # PIR evidence
    # ------------------------------------------------------------------

    def generate_pir_evidence(self, run_id: str) -> dict:
        run = self.get_run(run_id)
        pre_verdict = run.pre_hypothesis.verdict.value if run.pre_hypothesis else None
        post_verdict = run.post_hypothesis.verdict.value if run.post_hypothesis else None

        learning = "RESILIENT"
        if run.post_hypothesis and run.post_hypothesis.verdict == HypothesisVerdict.REFUTED:
            learning = "WEAKNESS_FOUND"
        elif run.state == ExperimentState.ABORTED:
            learning = "ABORTED"

        evidence = {
            "run_id": run_id,
            "title": run.definition.title,
            "state": run.state.value,
            "pre_hypothesis_verdict": pre_verdict,
            "post_hypothesis_verdict": post_verdict,
            "learning": learning,
            "faults_injected": [
                {"type": f.fault_type.value, "service": f.target.service}
                for f in run.definition.faults
            ],
            "safety_gates": [
                {"id": g.gate_id, "result": g.result.value, "reason": g.reason}
                for g in run.safety_gates
            ],
            "fault_timeline": run.fault_events,
            "abort_reason": run.abort_reason or None,
            "recommended_action": (
                "File reliability improvement ticket"
                if learning == "WEAKNESS_FOUND"
                else "No action required"
            ),
        }
        run.pir_evidence = evidence
        return evidence

    # ------------------------------------------------------------------
    # Blast radius report
    # ------------------------------------------------------------------

    def blast_radius_report(self) -> BlastRadiusReport:
        active = self._active_count()
        affected: Set[str] = set()
        for run in self._runs.values():
            if run.state == ExperimentState.RUNNING:
                for f in run.definition.faults:
                    affected.add(f.target.service)
        can_add = active < MAX_CONCURRENT_EXPERIMENTS
        reason = (
            f"Max {MAX_CONCURRENT_EXPERIMENTS} concurrent experiments reached"
            if not can_add
            else ""
        )
        return BlastRadiusReport(
            total_active=active,
            affected_services=affected,
            can_add_experiment=can_add,
            blocking_reason=reason,
        )

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list_runs(
        self, state: Optional[ExperimentState] = None
    ) -> List[ExperimentRun]:
        runs = list(self._runs.values())
        if state:
            runs = [r for r in runs if r.state == state]
        return runs
