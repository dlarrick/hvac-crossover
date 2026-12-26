"""Utility rate schedules and marginal fuel-input cost math."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .enums import FuelType, NetMeteringMode
from .serialization import serialize_dataclass

# Standard energy content (MMBtu per billed unit)
MMBTU_PER_KWH: float = 0.0034121416  # 3,412.1416 BTU/kWh
MMBTU_PER_THERM: float = 0.100  # 100,000 BTU/therm
MMBTU_PER_GAL_PROPANE: float = 0.0915  # 91,500 BTU/gal HD-5 propane
MMBTU_PER_GAL_OIL: float = 0.1385  # 138,500 BTU/gal #2 fuel oil


def _hour_in_tou_window(hour: int, start: int, end: int) -> bool:
    """Return True if `hour` (0–23) falls inside [start, end), supporting overnight wrap-around."""
    h = hour % 24
    s = start % 24
    e = end % 24
    if s == e:
        return False
    if s < e:
        return s <= h < e
    return h >= s or h < e


@dataclass(frozen=True)
class TariffSchedule:
    """
    Utility rate schedule for electricity and fossil fuels.

    Note on bulk delivered fuels (oil and propane):
    Fuel rates should reflect marginal replacement cost (anticipated next refill price)
    rather than sunk delivery ticket costs, unless a fixed pre-buy contract applies.
    """

    elec_cost_per_kwh: float
    gas_cost_per_therm: float
    solar_export_credit: float = 0.05
    net_metering_mode: NetMeteringMode = NetMeteringMode.ONE_TO_ONE
    oil_cost_per_gal: float = 0.0
    propane_cost_per_gal: float = 0.0

    # Optional Time-of-Use (TOU) tier specifications
    tou_peak_rate: float | None = None
    tou_peak_start_hour: int | None = None  # e.g., 16 (4:00 PM)
    tou_peak_end_hour: int | None = None  # e.g., 21 (9:00 PM)

    def marginal_electric_cost(
        self,
        instantaneous_solar_surplus_watts: float = 0.0,
        current_hour: int | None = None,
        rate_override: float | None = None,
    ) -> float:
        """
        Calculates the true marginal opportunity cost for the next consumed kWh.
        - If a dynamic rate_override (e.g. from a live utility sensor) is provided, it takes precedence.
        - Under net billing (avoided cost), if panels are actively exporting surplus power,
          the opportunity cost drops to the forgone export credit ($0.05/kWh).
        - If TOU hours match, the peak rate applies.
        """
        if rate_override is not None:
            base_rate = rate_override
        elif (
            self.tou_peak_rate is not None
            and self.tou_peak_start_hour is not None
            and self.tou_peak_end_hour is not None
            and current_hour is not None
            and _hour_in_tou_window(current_hour, self.tou_peak_start_hour, self.tou_peak_end_hour)
        ):
            base_rate = self.tou_peak_rate
        else:
            base_rate = self.elec_cost_per_kwh

        if self.net_metering_mode == NetMeteringMode.NET_BILLING and instantaneous_solar_surplus_watts > 500.0:
            return self.solar_export_credit

        return base_rate

    def marginal_electric_cost_from_telemetry(self, telemetry: Mapping[str, Any] | None = None) -> float:
        """Resolve marginal electric cost using optional snapshot telemetry overrides."""
        if not telemetry:
            return self.marginal_electric_cost()
        raw_hour = telemetry.get("current_hour")
        current_hour = int(raw_hour) if isinstance(raw_hour, int) and not isinstance(raw_hour, bool) else None
        return self.marginal_electric_cost(
            instantaneous_solar_surplus_watts=float(telemetry.get("solar_export_watts", 0.0) or 0.0),
            current_hour=current_hour,
            rate_override=telemetry.get("elec_rate_override"),
        )

    def fuel_cost_per_mmbtu_input(self, fuel_type: FuelType) -> float:
        """Cost per 1,000,000 BTU of raw fuel input for the given fuel type."""
        if fuel_type == FuelType.PROPANE:
            return self.propane_cost_per_mmbtu_input
        if fuel_type == FuelType.OIL:
            return self.oil_cost_per_mmbtu_input
        if fuel_type == FuelType.ELECTRICITY:
            return self.electric_cost_per_mmbtu_input
        return self.gas_cost_per_mmbtu_input

    @property
    def gas_cost_per_mmbtu_input(self) -> float:
        """Cost per 1,000,000 BTU of raw fuel input (before burner efficiency)."""
        return self.gas_cost_per_therm / MMBTU_PER_THERM

    @property
    def propane_cost_per_mmbtu_input(self) -> float:
        """Cost per 1,000,000 BTU of raw propane input (before burner efficiency)."""
        return self.propane_cost_per_gal / MMBTU_PER_GAL_PROPANE if self.propane_cost_per_gal > 0 else 0.0

    @property
    def oil_cost_per_mmbtu_input(self) -> float:
        """Cost per 1,000,000 BTU of raw heating oil (#2 fuel oil) input (before burner efficiency)."""
        return self.oil_cost_per_gal / MMBTU_PER_GAL_OIL if self.oil_cost_per_gal > 0 else 0.0

    @property
    def electric_cost_per_mmbtu_input(self) -> float:
        """Cost per 1,000,000 BTU of raw electric resistance heat (COP = 1.0)."""
        return self.elec_cost_per_kwh / MMBTU_PER_KWH

    def to_dict(self) -> dict[str, Any]:
        """Serialize tariff rates to a JSON-safe dictionary."""
        return serialize_dataclass(self, omit_none=True)
