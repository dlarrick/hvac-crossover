"""Dispatch plan and diagnostic outputs produced by the coordinator evaluation."""

from dataclasses import dataclass, field
from typing import Any

from .enums import CondensingState, HvacAction, HvacMode, RecoveryMode, SystemPhase
from .serialization import serialize_dataclass


@dataclass
class SpaceDirective:
    """Actionable directive for a single space (room)."""

    space_id: str
    action: HvacAction
    hvac_mode: HvacMode
    target_temp: float | None
    active_delivery_unit_ids: list[str] = field(default_factory=list)
    active_producer_id: str | None = None
    explanation: str = ""
    supplemental_active: bool = False
    recovery_mode: RecoveryMode = RecoveryMode.AUTO
    in_recovery: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize directive to a JSON-safe dictionary."""
        return serialize_dataclass(self)


@dataclass
class ProducerDirective:
    """Actionable directive for an energy producer (ODU, Boiler, Furnace)."""

    producer_id: str
    operational_mode: HvacMode
    is_active: bool
    active_zones: list[str] = field(default_factory=list)
    estimated_load_btu: float = 0.0
    estimated_supply_temp_f: float | None = None
    estimated_return_temp_f: float | None = None
    estimated_efficiency: float | None = None
    condensing_state: CondensingState | None = None
    boiler_call_minutes: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize directive to a JSON-safe dictionary."""
        return serialize_dataclass(self)

    def to_live_boiler_dict(self) -> dict[str, Any]:
        """Serialize live hydronic telemetry fields for diagnostics/snapshots."""
        return serialize_dataclass(
            self,
            include=(
                "is_active",
                "boiler_call_minutes",
                "estimated_supply_temp_f",
                "estimated_return_temp_f",
                "estimated_efficiency",
                "condensing_state",
            ),
        )


@dataclass
class Diagnostics:
    """Rich telemetry and explanations for user dashboards and energy reporting."""

    economic_crossover_temp: float
    system_phase: SystemPhase
    odu_modes: dict[str, HvacMode] = field(default_factory=dict)
    space_costs_per_mmbtu: dict[str, float] = field(default_factory=dict)
    space_optimal_costs_per_mmbtu: dict[str, float] = field(default_factory=dict)
    space_fossil_baseline_costs_per_mmbtu: dict[str, float] = field(default_factory=dict)
    space_hp_baseline_costs_per_mmbtu: dict[str, float] = field(default_factory=dict)
    space_cops: dict[str, float] = field(default_factory=dict)
    space_crossover_temps: dict[str, float] = field(default_factory=dict)
    space_hp_load_fractions: dict[str, float] = field(default_factory=dict)
    odu_load_fractions: dict[str, float] = field(default_factory=dict)
    boiler_supply_temps: dict[str, float] = field(default_factory=dict)
    boiler_return_temps: dict[str, float] = field(default_factory=dict)
    boiler_efficiencies: dict[str, float] = field(default_factory=dict)
    boiler_condensing_states: dict[str, CondensingState] = field(default_factory=dict)
    outdoor_temp_unavailable: bool = False
    explanations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize full diagnostics to a JSON-safe dictionary."""
        return serialize_dataclass(self)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize the concise runtime diagnostic summary used by integrations."""
        return serialize_dataclass(
            self,
            include=(
                "economic_crossover_temp",
                "system_phase",
                "outdoor_temp_unavailable",
                "odu_modes",
                "odu_load_fractions",
                "space_crossover_temps",
                "explanations",
            ),
        )


@dataclass
class DispatchPlan:
    """
    Complete output returned by DualFuelCoordinator.evaluate().
    Contains both the hardware actuation commands and diagnostic explanations.
    """

    space_directives: dict[str, SpaceDirective]
    producer_directives: dict[str, ProducerDirective]
    diagnostics: Diagnostics

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full dispatch plan to a JSON-safe dictionary."""
        return serialize_dataclass(self)
