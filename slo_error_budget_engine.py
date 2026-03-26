"""
SLO Error Budget Engine
=======================
Manages SLOs, error budgets, and multi-window burn rate alerting for a
cloud-native data platform (streaming pipelines, Kafka topics, APIs).

Key capabilities:
- Define SLOs with configurable objectives and rolling windows
- Track good/bad events and compute error budget remaining
- Multi-window burn rate alerting (1h + 6h page; 6h + 3d ticket)
- Forecast time-to-budget-exhaustion under current burn
- Incident integration: budget impact per outage, PIR evidence
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Standard multi-window burn rate thresholds (Google SRE Workbook)
PAGE_BURN_RATE_FAST = 14.4      # 1-hour window  → pages on-call
PAGE_BURN_RATE_SLOW = 6.0       # 6-hour window  → confirms fast window
TICKET_BURN_RATE_FAST = 3.0     # 6-hour window  → creates ticket
TICKET_BURN_RATE_SLOW = 1.0     # 3-day window   → confirms ticket

# Budget exhaustion thresholds
BUDGET_CRITICAL_PCT = 0.10      # < 10 % remaining → critical
BUDGET_WARNING_PCT = 0.25       # < 25 % remaining → warning

# Minimum event counts to compute meaningful SLI
MIN_EVENTS_FOR_SLI = 10

# Rolling window lengths in seconds
WINDOW_1H = 3_600
WINDOW_6H = 21_600
WINDOW_3D = 259_200
WINDOW_30D = 2_592_000


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SLOStatus(Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    EXHAUSTED = "exhausted"


class AlertSeverity(Enum):
    PAGE = "page"
    TICKET = "ticket"
    NONE = "none"


class EventOutcome(Enum):
    GOOD = "good"
    BAD = "bad"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class SLODefinition:
    slo_id: str
    service: str
    objective_pct: float          # e.g. 99.9
    window_seconds: int = WINDOW_30D
    description: str = ""

    def error_rate_budget(self) -> float:
        """Maximum allowed error rate (fraction)."""
        return 1.0 - (self.objective_pct / 100.0)

    def total_budget_events(self, total_events: int) -> int:
        """How many bad events are allowed given total event count."""
        return math.floor(total_events * self.error_rate_budget())


@dataclass
class EventWindow:
    """Aggregated event counts for a time window."""
    window_seconds: int
    good_events: int = 0
    bad_events: int = 0

    def total(self) -> int:
        return self.good_events + self.bad_events

    def error_rate(self) -> float:
        if self.total() < MIN_EVENTS_FOR_SLI:
            return 0.0
        return self.bad_events / self.total()

    def sli(self) -> float:
        """SLI as fraction of good events (0–1)."""
        if self.total() < MIN_EVENTS_FOR_SLI:
            return 1.0
        return self.good_events / self.total()


@dataclass
class BudgetState:
    slo_id: str
    total_events: int
    bad_events: int
    budget_total: int
    budget_consumed: int
    budget_remaining: int
    budget_remaining_pct: float
    sli_pct: float
    status: SLOStatus


@dataclass
class BurnRateWindow:
    window_seconds: int
    burn_rate: float
    error_rate: float
    threshold: float
    exceeded: bool


@dataclass
class AlertDecision:
    severity: AlertSeverity
    slo_id: str
    fast_window: BurnRateWindow
    slow_window: BurnRateWindow
    ttbe_hours: Optional[float]      # time-to-budget-exhaustion
    reason: str


@dataclass
class IncidentImpact:
    incident_id: str
    slo_id: str
    duration_seconds: int
    bad_events_caused: int
    budget_consumed_pct: float
    budget_remaining_after_pct: float
    status_after: SLOStatus


# ---------------------------------------------------------------------------
# Core Engine
# ---------------------------------------------------------------------------

class SLOErrorBudgetEngine:
    """
    Tracks SLOs and computes error budgets for data platform services.

    Each SLO stores a 30-day rolling window of event data subdivided into
    hourly buckets for burn-rate computation.
    """

    def __init__(self) -> None:
        self._slos: Dict[str, SLODefinition] = {}
        # event_log: slo_id → list of (timestamp_seconds, EventOutcome)
        self._event_log: Dict[str, List[Tuple[int, EventOutcome]]] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_slo(self, slo: SLODefinition) -> None:
        if slo.objective_pct <= 0 or slo.objective_pct >= 100:
            raise ValueError(
                f"objective_pct must be in (0, 100), got {slo.objective_pct}"
            )
        self._slos[slo.slo_id] = slo
        self._event_log.setdefault(slo.slo_id, [])

    def get_slo(self, slo_id: str) -> SLODefinition:
        if slo_id not in self._slos:
            raise KeyError(f"SLO '{slo_id}' not registered")
        return self._slos[slo_id]

    # ------------------------------------------------------------------
    # Event ingestion
    # ------------------------------------------------------------------

    def record_events(
        self,
        slo_id: str,
        timestamp: int,
        good: int,
        bad: int,
    ) -> None:
        """Record aggregated event counts at a given timestamp."""
        self.get_slo(slo_id)
        log = self._event_log[slo_id]
        for _ in range(good):
            log.append((timestamp, EventOutcome.GOOD))
        for _ in range(bad):
            log.append((timestamp, EventOutcome.BAD))

    # ------------------------------------------------------------------
    # Window aggregation
    # ------------------------------------------------------------------

    def _aggregate_window(
        self, slo_id: str, now: int, window_seconds: int
    ) -> EventWindow:
        cutoff = now - window_seconds
        win = EventWindow(window_seconds=window_seconds)
        for ts, outcome in self._event_log.get(slo_id, []):
            if ts >= cutoff:
                if outcome == EventOutcome.GOOD:
                    win.good_events += 1
                else:
                    win.bad_events += 1
        return win

    # ------------------------------------------------------------------
    # Budget computation
    # ------------------------------------------------------------------

    def compute_budget_state(self, slo_id: str, now: int) -> BudgetState:
        slo = self.get_slo(slo_id)
        win = self._aggregate_window(slo_id, now, slo.window_seconds)
        total = win.total()
        budget_total = slo.total_budget_events(total) if total > 0 else 0
        budget_consumed = win.bad_events
        budget_remaining = max(0, budget_total - budget_consumed)
        budget_remaining_pct = (
            budget_remaining / budget_total if budget_total > 0 else 1.0
        )
        sli_pct = win.sli() * 100.0

        if budget_total == 0 or total < MIN_EVENTS_FOR_SLI:
            status = SLOStatus.HEALTHY
        elif budget_remaining == 0:
            status = SLOStatus.EXHAUSTED
        elif budget_remaining_pct < BUDGET_CRITICAL_PCT:
            status = SLOStatus.CRITICAL
        elif budget_remaining_pct < BUDGET_WARNING_PCT:
            status = SLOStatus.WARNING
        else:
            status = SLOStatus.HEALTHY

        return BudgetState(
            slo_id=slo_id,
            total_events=total,
            bad_events=win.bad_events,
            budget_total=budget_total,
            budget_consumed=budget_consumed,
            budget_remaining=budget_remaining,
            budget_remaining_pct=budget_remaining_pct,
            sli_pct=sli_pct,
            status=status,
        )

    # ------------------------------------------------------------------
    # Burn rate
    # ------------------------------------------------------------------

    def _compute_burn_rate(
        self,
        slo_id: str,
        now: int,
        window_seconds: int,
        threshold: float,
    ) -> BurnRateWindow:
        slo = self.get_slo(slo_id)
        win = self._aggregate_window(slo_id, now, window_seconds)
        error_budget_rate = slo.error_rate_budget()
        # Burn rate = actual error rate / allowed error rate
        actual_error_rate = win.error_rate()
        burn_rate = (
            actual_error_rate / error_budget_rate
            if error_budget_rate > 0
            else 0.0
        )
        return BurnRateWindow(
            window_seconds=window_seconds,
            burn_rate=burn_rate,
            error_rate=actual_error_rate,
            threshold=threshold,
            exceeded=burn_rate > threshold,
        )

    # ------------------------------------------------------------------
    # Multi-window alerting
    # ------------------------------------------------------------------

    def evaluate_alert(self, slo_id: str, now: int) -> AlertDecision:
        """
        Implement Google's multi-window, multi-burn-rate algorithm.

        Page:   fast (1h) > 14.4  AND  slow (6h) > 6.0
        Ticket: fast (6h) > 3.0   AND  slow (3d) > 1.0
        """
        # Page windows
        page_fast = self._compute_burn_rate(
            slo_id, now, WINDOW_1H, PAGE_BURN_RATE_FAST
        )
        page_slow = self._compute_burn_rate(
            slo_id, now, WINDOW_6H, PAGE_BURN_RATE_SLOW
        )
        # Ticket windows
        ticket_fast = self._compute_burn_rate(
            slo_id, now, WINDOW_6H, TICKET_BURN_RATE_FAST
        )
        ticket_slow = self._compute_burn_rate(
            slo_id, now, WINDOW_3D, TICKET_BURN_RATE_SLOW
        )

        budget = self.compute_budget_state(slo_id, now)
        ttbe = self._forecast_ttbe(slo_id, now, page_fast.burn_rate)

        if page_fast.exceeded and page_slow.exceeded:
            return AlertDecision(
                severity=AlertSeverity.PAGE,
                slo_id=slo_id,
                fast_window=page_fast,
                slow_window=page_slow,
                ttbe_hours=ttbe,
                reason=(
                    f"Burn rate {page_fast.burn_rate:.1f}x (1h) and "
                    f"{page_slow.burn_rate:.1f}x (6h) — budget "
                    f"{budget.budget_remaining_pct*100:.1f}% remaining"
                ),
            )
        if ticket_fast.exceeded and ticket_slow.exceeded:
            return AlertDecision(
                severity=AlertSeverity.TICKET,
                slo_id=slo_id,
                fast_window=ticket_fast,
                slow_window=ticket_slow,
                ttbe_hours=ttbe,
                reason=(
                    f"Burn rate {ticket_fast.burn_rate:.1f}x (6h) and "
                    f"{ticket_slow.burn_rate:.1f}x (3d) — budget "
                    f"{budget.budget_remaining_pct*100:.1f}% remaining"
                ),
            )
        return AlertDecision(
            severity=AlertSeverity.NONE,
            slo_id=slo_id,
            fast_window=page_fast,
            slow_window=page_slow,
            ttbe_hours=ttbe,
            reason="All burn rates within thresholds",
        )

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def _forecast_ttbe(
        self, slo_id: str, now: int, burn_rate: float
    ) -> Optional[float]:
        """Forecast hours until budget exhaustion at current burn rate."""
        if burn_rate <= 0:
            return None
        slo = self.get_slo(slo_id)
        budget = self.compute_budget_state(slo_id, now)
        if budget.budget_remaining == 0:
            return 0.0
        # Time remaining = (remaining_budget_pct / burn_rate) * window_hours
        window_hours = slo.window_seconds / 3600.0
        ttbe_hours = (budget.budget_remaining_pct / burn_rate) * window_hours
        return round(ttbe_hours, 2)

    # ------------------------------------------------------------------
    # Incident impact
    # ------------------------------------------------------------------

    def compute_incident_impact(
        self,
        incident_id: str,
        slo_id: str,
        now: int,
        bad_events_caused: int,
    ) -> IncidentImpact:
        slo = self.get_slo(slo_id)
        pre_state = self.compute_budget_state(slo_id, now)
        total = pre_state.total_events
        budget_total = pre_state.budget_total
        budget_consumed_pct = (
            bad_events_caused / budget_total if budget_total > 0 else 0.0
        )
        remaining_after = max(
            0, pre_state.budget_remaining - bad_events_caused
        )
        remaining_after_pct = (
            remaining_after / budget_total if budget_total > 0 else 0.0
        )

        if remaining_after == 0:
            status_after = SLOStatus.EXHAUSTED
        elif remaining_after_pct < BUDGET_CRITICAL_PCT:
            status_after = SLOStatus.CRITICAL
        elif remaining_after_pct < BUDGET_WARNING_PCT:
            status_after = SLOStatus.WARNING
        else:
            status_after = SLOStatus.HEALTHY

        return IncidentImpact(
            incident_id=incident_id,
            slo_id=slo_id,
            duration_seconds=0,
            bad_events_caused=bad_events_caused,
            budget_consumed_pct=budget_consumed_pct,
            budget_remaining_after_pct=remaining_after_pct,
            status_after=status_after,
        )

    # ------------------------------------------------------------------
    # Batch summary
    # ------------------------------------------------------------------

    def summary(self, now: int) -> Dict[str, BudgetState]:
        return {sid: self.compute_budget_state(sid, now) for sid in self._slos}
