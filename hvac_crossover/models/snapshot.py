"""System snapshot model representing the live state passed into the evaluator."""

from dataclasses import dataclass, field
from typing import Any, TypedDict

from .spaces import SpaceCondition
from .tariffs import TariffSchedule


class Telemetry(TypedDict, total=False):
    """Runtime telemetry overrides forwarded to producers and economics helpers."""

    solar_export_watts: float
    elec_rate_override: float
    current_hour: int
    boiler_call_minutes: dict[str, float] | float
    odu_load_fractions: dict[str, float]
    room_temps_by_zone: dict[str, float]
    active_emitters: Any


@dataclass(frozen=True)
class SystemSnapshot:
    """
    Complete ground-truth state of the environment and spaces at a single point in time.
    """

    outdoor_temp: float | None
    tariffs: TariffSchedule
    spaces: dict[str, SpaceCondition]

    # Optional Telemetry Overrides & Renewable Inputs
    solar_export_watts: float = 0.0
    outdoor_humidity: float | None = None
    elec_rate_override: float | None = None
    current_hour: int | None = None
    boiler_call_minutes: dict[str, float] = field(default_factory=dict)

    @property
    def telemetry(self) -> dict[str, Any]:
        """Return runtime telemetry overrides relevant to tariff and producer calculations."""
        data: dict[str, Any] = {"solar_export_watts": float(self.solar_export_watts)}
        if self.elec_rate_override is not None:
            data["elec_rate_override"] = float(self.elec_rate_override)
        if self.current_hour is not None:
            data["current_hour"] = int(self.current_hour)
        if self.boiler_call_minutes:
            data["boiler_call_minutes"] = dict(self.boiler_call_minutes)
        return data
