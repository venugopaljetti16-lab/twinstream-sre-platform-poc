"""
Kubernetes Fleet Health Controller
====================================
Models Kubernetes cluster fleet health decisions for a data platform:
- HPA (Horizontal Pod Autoscaler) scaling recommendations
- PDB (Pod Disruption Budget) compliance checking
- Rolling update health assessment (readiness gates)
- CrashLoopBackOff detection and remediation recommendation
- Node capacity planning and pod scheduling feasibility

Designed for EKS/GKE multi-cluster data platform fleets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# HPA thresholds
HPA_CPU_TARGET_PCT = 70           # Target CPU utilisation
HPA_MEMORY_TARGET_PCT = 75        # Target memory utilisation
HPA_SCALE_UP_COOLDOWN_S = 60      # Minimum seconds between scale-up events
HPA_SCALE_DOWN_COOLDOWN_S = 300   # Minimum seconds between scale-down events
HPA_MAX_SURGE_FACTOR = 2.0        # Max replicas = current * surge factor

# Rolling update health
ROLLING_UPDATE_PROGRESS_TIMEOUT_S = 600   # 10 min stall → unhealthy
ROLLING_UPDATE_MAX_UNAVAILABLE_PCT = 0.25 # Max 25 % pods unavailable during rollout
ROLLING_UPDATE_MIN_READY_S = 30           # Pods must be Ready for ≥ 30 s

# CrashLoopBackOff detection
CRASH_LOOP_THRESHOLD = 5          # ≥ 5 restarts → CrashLoopBackOff
CRASH_LOOP_CRITICAL_THRESHOLD = 15 # ≥ 15 restarts → critical (likely misconfig)

# PDB compliance
PDB_MIN_AVAILABLE_FLOOR = 1       # PDB must allow at least 1 pod unavailable

# Node capacity
NODE_CPU_OVERCOMMIT_LIMIT = 1.10  # 110 % requested/allocatable ratio allowed
NODE_MEM_OVERCOMMIT_LIMIT = 1.05  # 105 % memory overcommit allowed


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class HealthStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"


class ScaleDecision(Enum):
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    NO_CHANGE = "no_change"
    BLOCKED = "blocked"


class RolloutPhase(Enum):
    IN_PROGRESS = "in_progress"
    STALLED = "stalled"
    COMPLETE = "complete"
    FAILED = "failed"


class PDBVerdict(Enum):
    COMPLIANT = "compliant"
    VIOLATION = "violation"
    WARNING = "warning"


class CrashSeverity(Enum):
    NONE = "none"
    WARNING = "warning"
    CRASH_LOOP = "crash_loop"
    CRITICAL = "critical"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class PodSpec:
    pod_name: str
    namespace: str
    cpu_requested_m: int        # millicores
    memory_requested_mb: int
    cpu_limit_m: int
    memory_limit_mb: int
    ready: bool
    restart_count: int
    seconds_since_ready: int    # 0 if not ready


@dataclass
class DeploymentSpec:
    name: str
    namespace: str
    desired_replicas: int
    ready_replicas: int
    available_replicas: int
    updated_replicas: int
    pods: List[PodSpec] = field(default_factory=list)
    rollout_started_seconds_ago: int = 0
    rollout_complete: bool = True


@dataclass
class HPAState:
    deployment: str
    current_replicas: int
    min_replicas: int
    max_replicas: int
    current_cpu_pct: float
    current_memory_pct: float
    seconds_since_last_scale: int


@dataclass
class HPARecommendation:
    deployment: str
    decision: ScaleDecision
    current_replicas: int
    recommended_replicas: int
    reason: str
    cpu_driven: bool
    memory_driven: bool


@dataclass
class PDBSpec:
    deployment: str
    namespace: str
    min_available: Optional[int]        # None if specified via max_unavailable
    max_unavailable: Optional[int]
    desired_replicas: int
    ready_replicas: int


@dataclass
class PDBComplianceResult:
    deployment: str
    verdict: PDBVerdict
    min_available: int              # effective minimum
    currently_available: int
    shortfall: int
    reason: str


@dataclass
class RolloutHealthReport:
    deployment: str
    phase: RolloutPhase
    progress_pct: float
    unavailable_pct: float
    stall_seconds: int
    reason: str
    healthy: bool


@dataclass
class CrashLoopReport:
    pod_name: str
    namespace: str
    restart_count: int
    severity: CrashSeverity
    recommended_action: str


@dataclass
class NodeSpec:
    node_name: str
    cpu_allocatable_m: int       # total millicores
    memory_allocatable_mb: int
    cpu_requested_m: int         # sum of pod requests
    memory_requested_mb: int


@dataclass
class NodeCapacityReport:
    node_name: str
    cpu_utilisation_pct: float
    memory_utilisation_pct: float
    cpu_overcommitted: bool
    memory_overcommitted: bool
    schedulable: bool
    reason: str


@dataclass
class FleetHealthSummary:
    cluster: str
    overall_status: HealthStatus
    deployment_count: int
    unhealthy_deployments: List[str]
    crash_loop_pods: List[str]
    pdb_violations: List[str]
    stalled_rollouts: List[str]
    nodes_overcommitted: List[str]


# ---------------------------------------------------------------------------
# HPA Controller
# ---------------------------------------------------------------------------

def evaluate_hpa(state: HPAState) -> HPARecommendation:
    """Compute HPA scaling decision based on CPU and memory utilisation."""
    cpu_driven = state.current_cpu_pct > HPA_CPU_TARGET_PCT
    memory_driven = state.current_memory_pct > HPA_MEMORY_TARGET_PCT
    cooldown_block = state.seconds_since_last_scale < HPA_SCALE_UP_COOLDOWN_S
    scale_down_ready = state.seconds_since_last_scale >= HPA_SCALE_DOWN_COOLDOWN_S

    if cpu_driven or memory_driven:
        if cooldown_block:
            return HPARecommendation(
                deployment=state.deployment,
                decision=ScaleDecision.BLOCKED,
                current_replicas=state.current_replicas,
                recommended_replicas=state.current_replicas,
                reason=f"Scale-up blocked: cooldown {state.seconds_since_last_scale}s < {HPA_SCALE_UP_COOLDOWN_S}s",
                cpu_driven=cpu_driven,
                memory_driven=memory_driven,
            )
        # Compute required replicas from CPU utilisation
        if cpu_driven:
            required = int(
                state.current_replicas * (state.current_cpu_pct / HPA_CPU_TARGET_PCT)
            )
        else:
            required = int(
                state.current_replicas * (state.current_memory_pct / HPA_MEMORY_TARGET_PCT)
            )
        max_allowed = min(
            state.max_replicas,
            int(state.current_replicas * HPA_MAX_SURGE_FACTOR),
        )
        recommended = max(state.current_replicas + 1, min(required, max_allowed))
        return HPARecommendation(
            deployment=state.deployment,
            decision=ScaleDecision.SCALE_UP,
            current_replicas=state.current_replicas,
            recommended_replicas=recommended,
            reason=(
                f"CPU {state.current_cpu_pct:.0f}% > target {HPA_CPU_TARGET_PCT}%"
                if cpu_driven
                else f"Memory {state.current_memory_pct:.0f}% > target {HPA_MEMORY_TARGET_PCT}%"
            ),
            cpu_driven=cpu_driven,
            memory_driven=memory_driven,
        )

    # Scale down if both metrics well below target and cooldown elapsed
    low_cpu = state.current_cpu_pct < HPA_CPU_TARGET_PCT * 0.5
    low_mem = state.current_memory_pct < HPA_MEMORY_TARGET_PCT * 0.5
    if low_cpu and low_mem and scale_down_ready and state.current_replicas > state.min_replicas:
        recommended = max(state.min_replicas, state.current_replicas - 1)
        return HPARecommendation(
            deployment=state.deployment,
            decision=ScaleDecision.SCALE_DOWN,
            current_replicas=state.current_replicas,
            recommended_replicas=recommended,
            reason=(
                f"CPU {state.current_cpu_pct:.0f}% and Memory {state.current_memory_pct:.0f}% "
                f"both below 50% target — scale down eligible"
            ),
            cpu_driven=False,
            memory_driven=False,
        )

    return HPARecommendation(
        deployment=state.deployment,
        decision=ScaleDecision.NO_CHANGE,
        current_replicas=state.current_replicas,
        recommended_replicas=state.current_replicas,
        reason=f"CPU {state.current_cpu_pct:.0f}%, Memory {state.current_memory_pct:.0f}% — within target range",
        cpu_driven=False,
        memory_driven=False,
    )


# ---------------------------------------------------------------------------
# PDB Compliance Checker
# ---------------------------------------------------------------------------

def check_pdb_compliance(spec: PDBSpec) -> PDBComplianceResult:
    """Verify that the PDB allows disruption without violating availability."""
    if spec.min_available is not None:
        effective_min = spec.min_available
    elif spec.max_unavailable is not None:
        effective_min = spec.desired_replicas - spec.max_unavailable
    else:
        # No PDB defined — default protection
        effective_min = max(1, spec.desired_replicas - 1)

    shortfall = max(0, effective_min - spec.ready_replicas)

    if spec.desired_replicas <= effective_min:
        # PDB doesn't allow any disruption — misconfigured
        return PDBComplianceResult(
            deployment=spec.deployment,
            verdict=PDBVerdict.WARNING,
            min_available=effective_min,
            currently_available=spec.ready_replicas,
            shortfall=0,
            reason=(
                f"PDB min_available={effective_min} equals desired={spec.desired_replicas}"
                " — no disruption allowed, may block rolling updates"
            ),
        )

    if shortfall > 0:
        return PDBComplianceResult(
            deployment=spec.deployment,
            verdict=PDBVerdict.VIOLATION,
            min_available=effective_min,
            currently_available=spec.ready_replicas,
            shortfall=shortfall,
            reason=(
                f"Only {spec.ready_replicas} ready < PDB min {effective_min}"
                f" — {shortfall} pod(s) short"
            ),
        )

    return PDBComplianceResult(
        deployment=spec.deployment,
        verdict=PDBVerdict.COMPLIANT,
        min_available=effective_min,
        currently_available=spec.ready_replicas,
        shortfall=0,
        reason=(
            f"{spec.ready_replicas} ready ≥ PDB min {effective_min}"
            f" — {spec.ready_replicas - effective_min} disruption budget available"
        ),
    )


# ---------------------------------------------------------------------------
# Rolling Update Health Assessor
# ---------------------------------------------------------------------------

def assess_rollout_health(deployment: DeploymentSpec) -> RolloutHealthReport:
    """Evaluate the health of an active rolling update."""
    if deployment.rollout_complete:
        return RolloutHealthReport(
            deployment=deployment.name,
            phase=RolloutPhase.COMPLETE,
            progress_pct=100.0,
            unavailable_pct=0.0,
            stall_seconds=0,
            reason="Rollout complete",
            healthy=True,
        )

    desired = deployment.desired_replicas
    updated = deployment.updated_replicas
    progress_pct = (updated / desired * 100.0) if desired > 0 else 0.0
    unavailable = desired - deployment.available_replicas
    unavailable_pct = (unavailable / desired) if desired > 0 else 0.0
    stall_s = deployment.rollout_started_seconds_ago

    if stall_s > ROLLING_UPDATE_PROGRESS_TIMEOUT_S and updated < desired:
        return RolloutHealthReport(
            deployment=deployment.name,
            phase=RolloutPhase.STALLED,
            progress_pct=progress_pct,
            unavailable_pct=unavailable_pct,
            stall_seconds=stall_s,
            reason=(
                f"Rollout stalled: {stall_s}s elapsed, only {updated}/{desired} pods updated"
            ),
            healthy=False,
        )

    if unavailable_pct > ROLLING_UPDATE_MAX_UNAVAILABLE_PCT:
        return RolloutHealthReport(
            deployment=deployment.name,
            phase=RolloutPhase.IN_PROGRESS,
            progress_pct=progress_pct,
            unavailable_pct=unavailable_pct,
            stall_seconds=0,
            reason=(
                f"Too many pods unavailable: {unavailable}/{desired} "
                f"({unavailable_pct*100:.0f}%) > max {ROLLING_UPDATE_MAX_UNAVAILABLE_PCT*100:.0f}%"
            ),
            healthy=False,
        )

    return RolloutHealthReport(
        deployment=deployment.name,
        phase=RolloutPhase.IN_PROGRESS,
        progress_pct=progress_pct,
        unavailable_pct=unavailable_pct,
        stall_seconds=0,
        reason=f"Rollout progressing: {updated}/{desired} pods updated",
        healthy=True,
    )


# ---------------------------------------------------------------------------
# CrashLoopBackOff Detector
# ---------------------------------------------------------------------------

def detect_crash_loops(pods: List[PodSpec]) -> List[CrashLoopReport]:
    reports: List[CrashLoopReport] = []
    for pod in pods:
        if pod.restart_count >= CRASH_LOOP_CRITICAL_THRESHOLD:
            severity = CrashSeverity.CRITICAL
            action = "Immediate investigation required — check OOMKilled, misconfig, or dependency failure"
        elif pod.restart_count >= CRASH_LOOP_THRESHOLD:
            severity = CrashSeverity.CRASH_LOOP
            action = "Review logs, check liveness probe config, verify resource limits"
        elif pod.restart_count >= 2:
            severity = CrashSeverity.WARNING
            action = "Monitor for further restarts — check startup probe"
        else:
            severity = CrashSeverity.NONE
            action = "No action required"

        if severity != CrashSeverity.NONE:
            reports.append(
                CrashLoopReport(
                    pod_name=pod.pod_name,
                    namespace=pod.namespace,
                    restart_count=pod.restart_count,
                    severity=severity,
                    recommended_action=action,
                )
            )
    return reports


# ---------------------------------------------------------------------------
# Node Capacity Planner
# ---------------------------------------------------------------------------

def assess_node_capacity(node: NodeSpec) -> NodeCapacityReport:
    cpu_util = (
        node.cpu_requested_m / node.cpu_allocatable_m
        if node.cpu_allocatable_m > 0 else 0.0
    )
    mem_util = (
        node.memory_requested_mb / node.memory_allocatable_mb
        if node.memory_allocatable_mb > 0 else 0.0
    )
    cpu_over = cpu_util > NODE_CPU_OVERCOMMIT_LIMIT
    mem_over = mem_util > NODE_MEM_OVERCOMMIT_LIMIT
    schedulable = not cpu_over and not mem_over

    reasons = []
    if cpu_over:
        reasons.append(f"CPU overcommit {cpu_util*100:.0f}% > {NODE_CPU_OVERCOMMIT_LIMIT*100:.0f}%")
    if mem_over:
        reasons.append(f"Memory overcommit {mem_util*100:.0f}% > {NODE_MEM_OVERCOMMIT_LIMIT*100:.0f}%")
    if schedulable:
        reasons.append(f"CPU {cpu_util*100:.0f}%, Mem {mem_util*100:.0f}% — schedulable")

    return NodeCapacityReport(
        node_name=node.node_name,
        cpu_utilisation_pct=cpu_util * 100.0,
        memory_utilisation_pct=mem_util * 100.0,
        cpu_overcommitted=cpu_over,
        memory_overcommitted=mem_over,
        schedulable=schedulable,
        reason="; ".join(reasons),
    )


# ---------------------------------------------------------------------------
# Fleet Health Controller
# ---------------------------------------------------------------------------

class K8sFleetHealthController:
    """
    Aggregates pod, deployment, PDB, and node health signals into a
    per-cluster fleet health summary with remediation recommendations.
    """

    def __init__(self, cluster: str) -> None:
        self.cluster = cluster
        self._deployments: Dict[str, DeploymentSpec] = {}
        self._hpa_states: Dict[str, HPAState] = {}
        self._pdbs: Dict[str, PDBSpec] = {}
        self._nodes: Dict[str, NodeSpec] = {}

    def register_deployment(self, deployment: DeploymentSpec) -> None:
        self._deployments[deployment.name] = deployment

    def register_hpa(self, state: HPAState) -> None:
        self._hpa_states[state.deployment] = state

    def register_pdb(self, spec: PDBSpec) -> None:
        self._pdbs[spec.deployment] = spec

    def register_node(self, node: NodeSpec) -> None:
        self._nodes[node.node_name] = node

    # ------------------------------------------------------------------
    # Per-deployment analysis
    # ------------------------------------------------------------------

    def hpa_recommendations(self) -> List[HPARecommendation]:
        return [evaluate_hpa(s) for s in self._hpa_states.values()]

    def pdb_compliance(self) -> List[PDBComplianceResult]:
        return [check_pdb_compliance(s) for s in self._pdbs.values()]

    def rollout_health(self) -> List[RolloutHealthReport]:
        return [
            assess_rollout_health(d)
            for d in self._deployments.values()
        ]

    def crash_loop_pods(self) -> List[CrashLoopReport]:
        all_pods: List[PodSpec] = []
        for d in self._deployments.values():
            all_pods.extend(d.pods)
        return detect_crash_loops(all_pods)

    def node_capacity(self) -> List[NodeCapacityReport]:
        return [assess_node_capacity(n) for n in self._nodes.values()]

    # ------------------------------------------------------------------
    # Fleet summary
    # ------------------------------------------------------------------

    def fleet_summary(self) -> FleetHealthSummary:
        unhealthy: List[str] = []
        stalled: List[str] = []
        pdb_violations: List[str] = []
        crash_pods: List[str] = []
        overcommitted_nodes: List[str] = []

        for r in self.rollout_health():
            if not r.healthy:
                unhealthy.append(r.deployment)
                if r.phase == RolloutPhase.STALLED:
                    stalled.append(r.deployment)

        for r in self.pdb_compliance():
            if r.verdict == PDBVerdict.VIOLATION:
                pdb_violations.append(r.deployment)
                if r.deployment not in unhealthy:
                    unhealthy.append(r.deployment)

        for r in self.crash_loop_pods():
            if r.severity in (CrashSeverity.CRASH_LOOP, CrashSeverity.CRITICAL):
                crash_pods.append(r.pod_name)

        for r in self.node_capacity():
            if not r.schedulable:
                overcommitted_nodes.append(r.node_name)

        if stalled or pdb_violations or overcommitted_nodes:
            status = HealthStatus.UNHEALTHY
        elif unhealthy or crash_pods:
            status = HealthStatus.DEGRADED
        else:
            status = HealthStatus.HEALTHY

        return FleetHealthSummary(
            cluster=self.cluster,
            overall_status=status,
            deployment_count=len(self._deployments),
            unhealthy_deployments=unhealthy,
            crash_loop_pods=crash_pods,
            pdb_violations=pdb_violations,
            stalled_rollouts=stalled,
            nodes_overcommitted=overcommitted_nodes,
        )
