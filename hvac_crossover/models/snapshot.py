"""System snapshot model representing the live state passed into the evaluator."""

from dataclasses import dataclass, field
from typing import Any

from .spaces import SpaceCondition
from .tariffs import TariffSchedule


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
        data: dict[str, Any] = {k: v for k, v in self.__dict__.items() if isinstance(v, int) or isinstance(v, float)}
        if self.boiler_call_minutes:
            data["boiler_call_minutes"] = dict(self.boiler_call_minutes)
        return data
