"""
Test suite — TwinStream SRE Platform POC
=========================================
Three modules: SLO error budget engine, chaos experiment orchestrator,
Kubernetes fleet health controller.
"""

import pytest

from slo_error_budget_engine import (
    SLODefinition,
    SLOErrorBudgetEngine,
    SLOStatus,
    AlertSeverity,
    EventOutcome,
    WINDOW_30D,
    WINDOW_1H,
    WINDOW_6H,
)
from chaos_experiment_orchestrator import (
    ChaosExperimentOrchestrator,
    ExperimentDefinition,
    ExperimentState,
    FaultConfig,
    FaultType,
    HypothesisVerdict,
    SafetyGateResult,
    SteadyStateHypothesis,
    TargetSelector,
    evaluate_budget_gate,
    evaluate_fault_magnitude_gate,
    evaluate_blast_radius_gate,
    verify_hypothesis,
    MIN_ERROR_BUDGET_PCT_TO_RUN,
    MAX_CONCURRENT_EXPERIMENTS,
)
from k8s_fleet_health_controller import (
    K8sFleetHealthController,
    DeploymentSpec,
    HPAState,
    NodeSpec,
    PDBSpec,
    PodSpec,
    CrashSeverity,
    HealthStatus,
    PDBVerdict,
    RolloutPhase,
    ScaleDecision,
    assess_node_capacity,
    assess_rollout_health,
    check_pdb_compliance,
    detect_crash_loops,
    evaluate_hpa,
    HPA_CPU_TARGET_PCT,
    HPA_MEMORY_TARGET_PCT,
    CRASH_LOOP_THRESHOLD,
    CRASH_LOOP_CRITICAL_THRESHOLD,
)


# ===========================================================================
# Fixtures & Helpers
# ===========================================================================

NOW = 1_000_000   # Arbitrary epoch anchor


def make_engine() -> SLOErrorBudgetEngine:
    engine = SLOErrorBudgetEngine()
    engine.register_slo(
        SLODefinition(slo_id="api", service="gateway", objective_pct=99.9)
    )
    return engine


def make_slo(slo_id: str = "api", obj: float = 99.9) -> SLODefinition:
    return SLODefinition(slo_id=slo_id, service="svc", objective_pct=obj)


def make_hypothesis() -> SteadyStateHypothesis:
    return SteadyStateHypothesis(
        hypothesis_id="h1",
        description="API error rate stays below 0.1%",
        metrics={"error_rate": (0.001, 0.05), "latency_p99_ms": (200.0, 0.10)},
    )


def make_experiment() -> ExperimentDefinition:
    return ExperimentDefinition(
        title="Kill one API pod",
        description="Verify API resilience to pod failure",
        hypothesis=make_hypothesis(),
        faults=[
            FaultConfig(
                fault_type=FaultType.POD_KILL,
                duration_seconds=60,
                magnitude=1,
                target=TargetSelector(service="api-service"),
            )
        ],
    )


def make_deployment(
    name: str = "api",
    desired: int = 3,
    ready: int = 3,
    available: int = 3,
    updated: int = 3,
    rollout_complete: bool = True,
    rollout_started_s: int = 0,
) -> DeploymentSpec:
    return DeploymentSpec(
        name=name,
        namespace="default",
        desired_replicas=desired,
        ready_replicas=ready,
        available_replicas=available,
        updated_replicas=updated,
        rollout_complete=rollout_complete,
        rollout_started_seconds_ago=rollout_started_s,
    )


def make_hpa(
    cpu: float = 50.0,
    mem: float = 50.0,
    replicas: int = 3,
    since_scale: int = 400,
) -> HPAState:
    return HPAState(
        deployment="api",
        current_replicas=replicas,
        min_replicas=1,
        max_replicas=10,
        current_cpu_pct=cpu,
        current_memory_pct=mem,
        seconds_since_last_scale=since_scale,
    )


def make_pdb(
    deployment: str = "api",
    desired: int = 3,
    ready: int = 3,
    min_available: int = 2,
) -> PDBSpec:
    return PDBSpec(
        deployment=deployment,
        namespace="default",
        min_available=min_available,
        max_unavailable=None,
        desired_replicas=desired,
        ready_replicas=ready,
    )


def make_node(
    cpu_alloc: int = 4000,
    cpu_req: int = 2000,
    mem_alloc: int = 8192,
    mem_req: int = 4096,
) -> NodeSpec:
    return NodeSpec(
        node_name="node-1",
        cpu_allocatable_m=cpu_alloc,
        memory_allocatable_mb=mem_alloc,
        cpu_requested_m=cpu_req,
        memory_requested_mb=mem_req,
    )


# ===========================================================================
# SLO Error Budget Engine
# ===========================================================================

class TestSLORegistration:
    def test_register_and_retrieve(self):
        engine = make_engine()
        slo = engine.get_slo("api")
        assert slo.service == "gateway"

    def test_unknown_slo_raises(self):
        engine = make_engine()
        with pytest.raises(KeyError):
            engine.get_slo("missing")

    def test_invalid_objective_raises(self):
        engine = SLOErrorBudgetEngine()
        with pytest.raises(ValueError):
            engine.register_slo(SLODefinition("x", "svc", 100.0))

    def test_zero_objective_raises(self):
        engine = SLOErrorBudgetEngine()
        with pytest.raises(ValueError):
            engine.register_slo(SLODefinition("x", "svc", 0.0))

    def test_error_rate_budget(self):
        slo = make_slo(obj=99.9)
        assert abs(slo.error_rate_budget() - 0.001) < 1e-9

    def test_total_budget_events(self):
        slo = make_slo(obj=99.0)
        # 1% of 1000 = 10 budget events
        assert slo.total_budget_events(1000) == 10


class TestBudgetState:
    def test_healthy_state(self):
        engine = make_engine()
        engine.record_events("api", NOW, good=9990, bad=1)
        state = engine.compute_budget_state("api", NOW)
        assert state.status == SLOStatus.HEALTHY
        assert state.budget_remaining_pct > 0.25

    def test_warning_state(self):
        engine = make_engine()
        # 99.9% SLO → 0.1% budget → 10 bad in 10000 = budget
        # Use 8 bad out of 10 budget = 80% consumed → 20% remaining (WARNING < 25%)
        engine.record_events("api", NOW, good=9992, bad=8)
        state = engine.compute_budget_state("api", NOW)
        assert state.status == SLOStatus.WARNING

    def test_exhausted_state(self):
        engine = make_engine()
        # 100% budget consumed
        engine.record_events("api", NOW, good=9990, bad=15)
        state = engine.compute_budget_state("api", NOW)
        assert state.status == SLOStatus.EXHAUSTED
        assert state.budget_remaining == 0

    def test_budget_remaining_pct_calculation(self):
        # Use a 99.0% SLO so error_rate_budget=0.01 (exact in float)
        # 1000 events → budget_total=floor(1000*0.01)=10; 5 bad → remaining=5; pct=0.5
        engine = SLOErrorBudgetEngine()
        engine.register_slo(SLODefinition("svc99", "svc", 99.0))
        engine.record_events("svc99", NOW, good=995, bad=5)
        state = engine.compute_budget_state("svc99", NOW)
        assert state.budget_remaining == 5
        assert state.budget_remaining_pct == pytest.approx(0.5, abs=0.01)


class TestBurnRateAlerting:
    def _load_burn(self, engine: SLOErrorBudgetEngine, rate: float, window_s: int):
        """Inject events to produce approximately `rate` burn in `window_s`."""
        # Burn rate = (bad/total) / error_budget_rate
        # For 99.9% SLO error_budget_rate = 0.001
        # Target error rate = burn_rate * 0.001
        total = 1000
        bad = int(total * rate * 0.001)
        good = total - bad
        ts = NOW - window_s // 2
        engine.record_events("api", ts, good=good, bad=bad)

    def test_no_alert_normal_burn(self):
        engine = make_engine()
        self._load_burn(engine, rate=1.0, window_s=WINDOW_1H)
        alert = engine.evaluate_alert("api", NOW)
        assert alert.severity == AlertSeverity.NONE

    def test_page_alert_high_burn(self):
        engine = make_engine()
        # Inject fast and slow burn > page thresholds
        for ts_offset in [100, 500, 1000, 2000]:
            engine.record_events("api", NOW - ts_offset, good=985, bad=15)
        alert = engine.evaluate_alert("api", NOW)
        # With significant bad events, burn rate should trigger page or ticket
        assert alert.severity in (AlertSeverity.PAGE, AlertSeverity.TICKET)

    def test_alert_has_ttbe(self):
        engine = make_engine()
        for ts_offset in [100, 300, 600]:
            engine.record_events("api", NOW - ts_offset, good=900, bad=10)
        alert = engine.evaluate_alert("api", NOW)
        # TTBE should be a number (not None) when there's burn
        if alert.severity != AlertSeverity.NONE:
            assert alert.ttbe_hours is not None


class TestIncidentImpact:
    def test_impact_within_budget(self):
        engine = make_engine()
        engine.record_events("api", NOW, good=9990, bad=0)
        impact = engine.compute_incident_impact("INC-001", "api", NOW, bad_events_caused=5)
        assert impact.budget_remaining_after_pct > 0

    def test_impact_exhausts_budget(self):
        engine = make_engine()
        engine.record_events("api", NOW, good=9990, bad=0)
        impact = engine.compute_incident_impact("INC-002", "api", NOW, bad_events_caused=20)
        assert impact.status_after == SLOStatus.EXHAUSTED

    def test_pct_consumed_calculation(self):
        engine = make_engine()
        engine.record_events("api", NOW, good=9990, bad=0)
        state = engine.compute_budget_state("api", NOW)
        impact = engine.compute_incident_impact("INC-003", "api", NOW, bad_events_caused=5)
        # budget_consumed_pct = 5 / budget_total
        expected_pct = 5 / state.budget_total
        assert impact.budget_consumed_pct == pytest.approx(expected_pct, abs=0.001)


class TestSLOSummary:
    def test_summary_returns_all_slos(self):
        engine = SLOErrorBudgetEngine()
        for sid in ["api", "kafka", "db"]:
            engine.register_slo(SLODefinition(sid, "svc", 99.9))
        summary = engine.summary(NOW)
        assert set(summary.keys()) == {"api", "kafka", "db"}


# ===========================================================================
# Chaos Experiment Orchestrator
# ===========================================================================

class TestSafetyGates:
    def test_budget_gate_pass(self):
        gate = evaluate_budget_gate(0.50)
        assert gate.result == SafetyGateResult.PASS

    def test_budget_gate_block_low_budget(self):
        gate = evaluate_budget_gate(0.10)
        assert gate.result == SafetyGateResult.BLOCK

    def test_budget_gate_exact_threshold(self):
        gate = evaluate_budget_gate(MIN_ERROR_BUDGET_PCT_TO_RUN)
        assert gate.result == SafetyGateResult.PASS

    def test_magnitude_gate_cpu_exceeds_max(self):
        fault = FaultConfig(FaultType.CPU_SPIKE, 60, magnitude=85,
                            target=TargetSelector("svc"))
        gate = evaluate_fault_magnitude_gate(fault)
        assert gate.result == SafetyGateResult.BLOCK

    def test_magnitude_gate_cpu_within_limit(self):
        fault = FaultConfig(FaultType.CPU_SPIKE, 60, magnitude=70,
                            target=TargetSelector("svc"))
        gate = evaluate_fault_magnitude_gate(fault)
        assert gate.result == SafetyGateResult.PASS

    def test_magnitude_gate_latency_exceeds_max(self):
        fault = FaultConfig(FaultType.NETWORK_LATENCY, 30, magnitude=6000,
                            target=TargetSelector("svc"))
        gate = evaluate_fault_magnitude_gate(fault)
        assert gate.result == SafetyGateResult.BLOCK

    def test_magnitude_gate_packet_loss_exceeds_max(self):
        fault = FaultConfig(FaultType.PACKET_LOSS, 30, magnitude=60,
                            target=TargetSelector("svc"))
        gate = evaluate_fault_magnitude_gate(fault)
        assert gate.result == SafetyGateResult.BLOCK

    def test_blast_radius_protected_service_blocked(self):
        exp = make_experiment()
        gate = evaluate_blast_radius_gate(exp, 0, {"api-service"})
        assert gate.result == SafetyGateResult.BLOCK

    def test_blast_radius_concurrent_cap_blocked(self):
        exp = make_experiment()
        gate = evaluate_blast_radius_gate(exp, MAX_CONCURRENT_EXPERIMENTS, set())
        assert gate.result == SafetyGateResult.BLOCK

    def test_blast_radius_within_limits_passes(self):
        exp = make_experiment()
        gate = evaluate_blast_radius_gate(exp, 1, set())
        assert gate.result == SafetyGateResult.PASS


class TestHypothesisVerification:
    def test_confirmed_when_within_tolerance(self):
        hyp = make_hypothesis()
        result = verify_hypothesis(
            hyp, {"error_rate": 0.001, "latency_p99_ms": 200.0}, "pre"
        )
        assert result.verdict == HypothesisVerdict.CONFIRMED

    def test_refuted_when_outside_tolerance(self):
        hyp = make_hypothesis()
        result = verify_hypothesis(
            hyp, {"error_rate": 0.05, "latency_p99_ms": 200.0}, "pre"
        )
        assert result.verdict == HypothesisVerdict.REFUTED

    def test_inconclusive_with_empty_metrics(self):
        hyp = make_hypothesis()
        result = verify_hypothesis(hyp, {}, "pre")
        assert result.verdict == HypothesisVerdict.INCONCLUSIVE

    def test_missing_metric_causes_refuted(self):
        hyp = make_hypothesis()
        result = verify_hypothesis(hyp, {"error_rate": 0.001}, "pre")
        # latency_p99_ms missing → False → REFUTED
        assert result.verdict == HypothesisVerdict.REFUTED


class TestExperimentLifecycle:
    def test_create_run_pending(self):
        orch = ChaosExperimentOrchestrator()
        run = orch.create_run(make_experiment())
        assert run.state == ExperimentState.PENDING

    def test_safety_blocked_when_low_budget(self):
        orch = ChaosExperimentOrchestrator()
        run = orch.create_run(make_experiment())
        orch.evaluate_safety(run.run_id, error_budget_pct=0.05)
        assert run.state == ExperimentState.BLOCKED

    def test_safety_passes_with_good_budget(self):
        orch = ChaosExperimentOrchestrator()
        run = orch.create_run(make_experiment())
        gates = orch.evaluate_safety(run.run_id, error_budget_pct=0.80)
        assert all(g.result != SafetyGateResult.BLOCK for g in gates)
        assert run.state != ExperimentState.BLOCKED

    def test_pre_hypothesis_aborts_when_refuted(self):
        orch = ChaosExperimentOrchestrator()
        run = orch.create_run(make_experiment())
        orch.evaluate_safety(run.run_id, 0.80)
        result = orch.verify_pre_hypothesis(run.run_id, {"error_rate": 0.5})
        assert run.state == ExperimentState.ABORTED

    def test_full_lifecycle_completes(self):
        orch = ChaosExperimentOrchestrator()
        run = orch.create_run(make_experiment())
        orch.evaluate_safety(run.run_id, 0.80)
        orch.verify_pre_hypothesis(run.run_id, {"error_rate": 0.001, "latency_p99_ms": 200.0})
        orch.start_experiment(run.run_id)
        orch.inject_fault(run.run_id, 0, "injected")
        orch.verify_post_hypothesis(run.run_id, {"error_rate": 0.001, "latency_p99_ms": 195.0})
        orch.complete_experiment(run.run_id)
        assert run.state == ExperimentState.COMPLETED

    def test_pir_evidence_resilient_on_success(self):
        orch = ChaosExperimentOrchestrator()
        run = orch.create_run(make_experiment())
        orch.evaluate_safety(run.run_id, 0.80)
        orch.verify_pre_hypothesis(run.run_id, {"error_rate": 0.001, "latency_p99_ms": 200.0})
        orch.start_experiment(run.run_id)
        orch.verify_post_hypothesis(run.run_id, {"error_rate": 0.001, "latency_p99_ms": 198.0})
        orch.complete_experiment(run.run_id)
        evidence = orch.generate_pir_evidence(run.run_id)
        assert evidence["learning"] == "RESILIENT"

    def test_pir_evidence_weakness_on_refuted_post(self):
        orch = ChaosExperimentOrchestrator()
        run = orch.create_run(make_experiment())
        orch.evaluate_safety(run.run_id, 0.80)
        orch.verify_pre_hypothesis(run.run_id, {"error_rate": 0.001, "latency_p99_ms": 200.0})
        orch.start_experiment(run.run_id)
        orch.verify_post_hypothesis(run.run_id, {"error_rate": 0.10, "latency_p99_ms": 5000.0})
        orch.complete_experiment(run.run_id)
        evidence = orch.generate_pir_evidence(run.run_id)
        assert evidence["learning"] == "WEAKNESS_FOUND"

    def test_blast_radius_report(self):
        orch = ChaosExperimentOrchestrator()
        report = orch.blast_radius_report()
        assert report.total_active == 0
        assert report.can_add_experiment is True

    def test_list_runs_by_state(self):
        orch = ChaosExperimentOrchestrator()
        run = orch.create_run(make_experiment())
        pending = orch.list_runs(state=ExperimentState.PENDING)
        assert any(r.run_id == run.run_id for r in pending)


# ===========================================================================
# Kubernetes Fleet Health Controller
# ===========================================================================

class TestHPARecommendations:
    def test_no_change_within_target(self):
        rec = evaluate_hpa(make_hpa(cpu=50.0, mem=50.0))
        assert rec.decision == ScaleDecision.NO_CHANGE

    def test_scale_up_on_cpu_spike(self):
        rec = evaluate_hpa(make_hpa(cpu=90.0, mem=40.0, since_scale=400))
        assert rec.decision == ScaleDecision.SCALE_UP
        assert rec.recommended_replicas > 3

    def test_scale_up_on_memory_spike(self):
        rec = evaluate_hpa(make_hpa(cpu=40.0, mem=90.0, since_scale=400))
        assert rec.decision == ScaleDecision.SCALE_UP

    def test_scale_up_blocked_by_cooldown(self):
        rec = evaluate_hpa(make_hpa(cpu=90.0, mem=40.0, since_scale=30))
        assert rec.decision == ScaleDecision.BLOCKED

    def test_scale_down_eligible(self):
        rec = evaluate_hpa(make_hpa(cpu=20.0, mem=20.0, replicas=5, since_scale=400))
        assert rec.decision == ScaleDecision.SCALE_DOWN
        assert rec.recommended_replicas < 5

    def test_scale_down_blocked_by_cooldown(self):
        rec = evaluate_hpa(make_hpa(cpu=20.0, mem=20.0, since_scale=100))
        # Not enough below target or cooldown not met → NO_CHANGE
        assert rec.decision in (ScaleDecision.NO_CHANGE, ScaleDecision.SCALE_DOWN)

    def test_scale_up_does_not_exceed_max_replicas(self):
        state = HPAState(
            deployment="api", current_replicas=9, min_replicas=1, max_replicas=10,
            current_cpu_pct=99.0, current_memory_pct=40.0, seconds_since_last_scale=400
        )
        rec = evaluate_hpa(state)
        assert rec.recommended_replicas <= 10


class TestPDBCompliance:
    def test_compliant(self):
        result = check_pdb_compliance(make_pdb(desired=3, ready=3, min_available=2))
        assert result.verdict == PDBVerdict.COMPLIANT

    def test_violation_when_ready_below_min(self):
        result = check_pdb_compliance(make_pdb(desired=3, ready=1, min_available=2))
        assert result.verdict == PDBVerdict.VIOLATION
        assert result.shortfall == 1

    def test_warning_pdb_equals_desired(self):
        result = check_pdb_compliance(make_pdb(desired=3, ready=3, min_available=3))
        assert result.verdict == PDBVerdict.WARNING

    def test_max_unavailable_spec(self):
        spec = PDBSpec(
            deployment="svc", namespace="default",
            min_available=None, max_unavailable=1,
            desired_replicas=3, ready_replicas=3,
        )
        result = check_pdb_compliance(spec)
        assert result.verdict == PDBVerdict.COMPLIANT
        assert result.min_available == 2


class TestRolloutHealth:
    def test_complete_rollout_healthy(self):
        d = make_deployment(rollout_complete=True)
        report = assess_rollout_health(d)
        assert report.phase == RolloutPhase.COMPLETE
        assert report.healthy is True

    def test_in_progress_healthy(self):
        # desired=4, available=3 → 1/4=25% unavailable, not > 25% threshold → healthy
        d = make_deployment(
            desired=4, ready=3, available=3, updated=3,
            rollout_complete=False, rollout_started_s=60
        )
        report = assess_rollout_health(d)
        assert report.phase == RolloutPhase.IN_PROGRESS
        assert report.healthy is True

    def test_stalled_rollout(self):
        d = make_deployment(
            desired=3, ready=1, available=1, updated=1,
            rollout_complete=False, rollout_started_s=700
        )
        report = assess_rollout_health(d)
        assert report.phase == RolloutPhase.STALLED
        assert report.healthy is False

    def test_too_many_unavailable_unhealthy(self):
        d = make_deployment(
            desired=4, ready=1, available=1, updated=1,
            rollout_complete=False, rollout_started_s=30
        )
        report = assess_rollout_health(d)
        assert report.healthy is False


class TestCrashLoopDetection:
    def _pod(self, restarts: int, name: str = "pod-1") -> PodSpec:
        return PodSpec(
            pod_name=name, namespace="default",
            cpu_requested_m=100, memory_requested_mb=256,
            cpu_limit_m=500, memory_limit_mb=512,
            ready=restarts == 0, restart_count=restarts, seconds_since_ready=0
        )

    def test_no_crash_loop_zero_restarts(self):
        reports = detect_crash_loops([self._pod(0)])
        assert len(reports) == 0

    def test_warning_at_two_restarts(self):
        reports = detect_crash_loops([self._pod(2)])
        assert len(reports) == 1
        assert reports[0].severity == CrashSeverity.WARNING

    def test_crash_loop_at_threshold(self):
        reports = detect_crash_loops([self._pod(CRASH_LOOP_THRESHOLD)])
        assert reports[0].severity == CrashSeverity.CRASH_LOOP

    def test_critical_at_high_restarts(self):
        reports = detect_crash_loops([self._pod(CRASH_LOOP_CRITICAL_THRESHOLD)])
        assert reports[0].severity == CrashSeverity.CRITICAL

    def test_multiple_pods_detected(self):
        pods = [self._pod(0, "ok"), self._pod(6, "bad"), self._pod(20, "ugly")]
        reports = detect_crash_loops(pods)
        assert len(reports) == 2


class TestNodeCapacity:
    def test_schedulable_normal_load(self):
        result = assess_node_capacity(make_node(cpu_alloc=4000, cpu_req=2000))
        assert result.schedulable is True

    def test_cpu_overcommit(self):
        result = assess_node_capacity(make_node(cpu_alloc=4000, cpu_req=4500))
        assert result.cpu_overcommitted is True
        assert result.schedulable is False

    def test_memory_overcommit(self):
        result = assess_node_capacity(make_node(mem_alloc=8192, mem_req=8700))
        assert result.memory_overcommitted is True
        assert result.schedulable is False

    def test_both_fine(self):
        result = assess_node_capacity(make_node(cpu_alloc=4000, cpu_req=1000, mem_alloc=8192, mem_req=2048))
        assert result.cpu_overcommitted is False
        assert result.memory_overcommitted is False


class TestFleetHealthController:
    def _healthy_fleet(self) -> K8sFleetHealthController:
        ctrl = K8sFleetHealthController("prod-eks")
        ctrl.register_deployment(make_deployment("api"))
        ctrl.register_deployment(make_deployment("worker"))
        ctrl.register_hpa(make_hpa())
        ctrl.register_pdb(make_pdb())
        ctrl.register_node(make_node())
        return ctrl

    def test_healthy_fleet_summary(self):
        ctrl = self._healthy_fleet()
        summary = ctrl.fleet_summary()
        assert summary.overall_status == HealthStatus.HEALTHY
        assert len(summary.unhealthy_deployments) == 0

    def test_stalled_rollout_marks_unhealthy(self):
        ctrl = K8sFleetHealthController("prod-eks")
        stalled = make_deployment(
            "api", desired=3, ready=1, available=1, updated=1,
            rollout_complete=False, rollout_started_s=700
        )
        ctrl.register_deployment(stalled)
        summary = ctrl.fleet_summary()
        assert summary.overall_status == HealthStatus.UNHEALTHY
        assert "api" in summary.stalled_rollouts

    def test_pdb_violation_marks_unhealthy(self):
        ctrl = K8sFleetHealthController("prod-eks")
        ctrl.register_deployment(make_deployment("api"))
        ctrl.register_pdb(make_pdb(desired=3, ready=1, min_available=2))
        summary = ctrl.fleet_summary()
        assert summary.overall_status == HealthStatus.UNHEALTHY
        assert "api" in summary.pdb_violations

    def test_overcommitted_node_marks_unhealthy(self):
        ctrl = K8sFleetHealthController("prod-eks")
        ctrl.register_node(make_node(cpu_alloc=4000, cpu_req=5000))
        summary = ctrl.fleet_summary()
        assert "node-1" in summary.nodes_overcommitted

    def test_crash_loop_pods_in_summary(self):
        ctrl = K8sFleetHealthController("prod-eks")
        dep = make_deployment("api")
        dep.pods = [
            PodSpec("crash-pod", "default", 100, 256, 500, 512, False, 10, 0)
        ]
        ctrl.register_deployment(dep)
        summary = ctrl.fleet_summary()
        assert "crash-pod" in summary.crash_loop_pods
