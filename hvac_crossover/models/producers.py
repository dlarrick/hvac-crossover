"""Equipment producer models (Heat pumps, Mod-Con boilers, Steam boilers, Furnaces)."""

from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .delivery import HYDRONIC_EMITTER_CHARACTERISTICS, DeliveryUnit, solve_elements_output_and_delta_t
from .enums import BoilerResetMode, CondensingState, FuelType, ProducerType
from .serialization import serialize_dataclass
from .tariffs import MMBTU_PER_KWH, TariffSchedule

NATURAL_GAS_CONDENSING_CURVE: dict[float, float] = {
    80.0: 0.965,
    100.0: 0.965,
    105.0: 0.935,
    120.0: 0.890,
    135.0: 0.865,
    180.0: 0.865,
}

PROPANE_CONDENSING_CURVE: dict[float, float] = {
    80.0: 0.940,
    95.0: 0.940,
    105.0: 0.915,
    120.0: 0.880,
    125.0: 0.860,
    180.0: 0.860,
}

_FUEL_TYPE_ALIASES: dict[str, FuelType] = {
    FuelType.NATURAL_GAS.value: FuelType.NATURAL_GAS,
    FuelType.PROPANE.value: FuelType.PROPANE,
    "lp": FuelType.PROPANE,
    FuelType.OIL.value: FuelType.OIL,
    "fuel_oil": FuelType.OIL,
    "oil_no2": FuelType.OIL,
    FuelType.ELECTRICITY.value: FuelType.ELECTRICITY,
}


def interpolate_points(
    points: Mapping[float, float] | Sequence[tuple[float, float]],
    x: float,
) -> float:
    """Linearly interpolate or flat-extrapolate between given (x, y) points."""
    if not points:
        return 0.0
    items = points.items() if isinstance(points, Mapping) else points
    sorted_pts = sorted(items, key=lambda item: item[0])

    if x <= sorted_pts[0][0]:
        return sorted_pts[0][1]
    if x >= sorted_pts[-1][0]:
        return sorted_pts[-1][1]

    for (x1, y1), (x2, y2) in zip(sorted_pts, sorted_pts[1:]):
        if x1 <= x <= x2:
            if x2 == x1:
                return 0.5 * (y1 + y2)
            return y1 + (y2 - y1) * (x - x1) / (x2 - x1)

    return sorted_pts[-1][1]


def _interpolate_cop_curve(
    points: Mapping[float, float] | Sequence[tuple[float, float]],
    outdoor_temp_f: float,
    *,
    condenser_temp_f: float = 100.0,
    carnot_damping: float = 0.35,
    max_extrap_temp_f: float = 65.0,
    max_extrap_multiplier: float = 1.35,
) -> float:
    """Interpolate a heat-pump COP curve, with gentle damped Carnot extension above max rated temp.

    AHRI/NEEP datasheets stop at 47°F because that is the highest standardized heating test bin,
    not because COP stops improving in milder weather. Extending gently with shrinking Carnot lift
    above `max_t` prevents modeled COP from artificially dropping above 47°F under low-load cycling,
    while leaving all points at or below `max_t` untouched.
    """
    if not points:
        return 0.0
    items = points.items() if isinstance(points, Mapping) else points
    sorted_pts = sorted(items, key=lambda item: item[0])
    max_t, max_cop = sorted_pts[-1]
    if outdoor_temp_f <= max_t or max_cop <= 0.0:
        return interpolate_points(sorted_pts, outdoor_temp_f)

    t_eff = min(outdoor_temp_f, max_extrap_temp_f)
    if t_eff <= max_t:
        return max_cop
    lift_ref = max(15.0, condenser_temp_f - max_t)
    lift_cur = max(15.0, condenser_temp_f - t_eff)
    carnot_ratio = lift_ref / lift_cur
    mult = min(max_extrap_multiplier, max(1.0, 1.0 + carnot_damping * (carnot_ratio - 1.0)))
    return max_cop * mult


def extract_boiler_call_minutes(telemetry: Mapping[str, Any] | None, producer_id: str) -> float:
    """Extract elapsed continuous call minutes for a boiler from runtime telemetry."""
    if not telemetry:
        return 0.0
    raw_calls = telemetry.get("boiler_call_minutes")
    if isinstance(raw_calls, Mapping):
        return float(raw_calls.get(producer_id, 0.0))
    if isinstance(raw_calls, int | float) and not isinstance(raw_calls, bool):
        return float(raw_calls)
    return 0.0


def extract_odu_load_fraction(telemetry: Mapping[str, Any] | None, producer_id: str) -> float | None:
    """Extract whole-ODU compressor load fraction for a heat pump from runtime telemetry."""
    if not telemetry:
        return None
    raw_odu_lfs = telemetry.get("odu_load_fractions")
    if isinstance(raw_odu_lfs, Mapping) and producer_id in raw_odu_lfs:
        return float(raw_odu_lfs[producer_id])
    return None


def _fuel_cost_per_mmbtu(fuel_type: FuelType, tariffs: TariffSchedule, efficiency: float) -> float:
    """Computes delivered $/MMBtu for a fossil fuel at a given in-situ efficiency."""
    if efficiency <= 0:
        return 0.0
    return tariffs.fuel_cost_per_mmbtu_input(fuel_type) / efficiency


def _apply_low_duty_cycle_penalty(
    eff: float,
    load_btu: float | None,
    ref_output: float,
    min_duty_cycle_threshold: float,
    duty_cycling_degradation_factor: float,
    min_eff_floor: float,
) -> tuple[float, bool]:
    """Applies cyclic standby/purge/cooldown degradation for low hourly duty cycles."""
    if (
        load_btu is None
        or min_duty_cycle_threshold <= 0.0
        or duty_cycling_degradation_factor <= 0.0
        or ref_output <= 0.0
        or eff <= 0.0
    ):
        return eff, False
    duty_cycle = max(0.0, load_btu) / ref_output
    if duty_cycle >= min_duty_cycle_threshold:
        return eff, False
    duty_plr = max(0.1, min(1.0, duty_cycle / min_duty_cycle_threshold))
    duty_deg = 1.0 - (duty_cycling_degradation_factor * (1.0 - duty_plr))
    floor = min(eff, min_eff_floor)
    return max(floor, eff * duty_deg), True


def _parse_fuel_type(data: Mapping[str, Any], override: FuelType | None) -> FuelType:
    """Resolve producer FuelType from explicit override or profile JSON metadata."""
    if override is not None:
        return override
    fuel_str = str(data.get("fuel_type", FuelType.NATURAL_GAS.value)).strip().lower()
    return _FUEL_TYPE_ALIASES.get(fuel_str, FuelType.NATURAL_GAS)


class _MinFireDescriptor:
    """Computed min_fire_btu with optional explicit override (dataclass-friendly)."""

    def __get__(self, instance: ModulatingBoilerProducer | None, owner: type) -> Any:
        if instance is None:
            return None
        if instance._min_fire_btu is not None:
            return instance._min_fire_btu
        if instance.turndown_ratio > 0 and instance.nominal_btu > 0:
            return instance.nominal_btu / instance.turndown_ratio
        return 0.0

    def __set__(self, instance: ModulatingBoilerProducer, value: float | None) -> None:
        instance._min_fire_btu = value


@dataclass
class Producer(ABC):
    """Abstract base class for all energy conversion producers."""

    id: str
    name: str
    producer_type: ProducerType
    nominal_btu: float
    fuel_type: FuelType
    offline: bool = field(default=False, kw_only=True)

    @abstractmethod
    def delivered_cost_per_mmbtu(
        self,
        outdoor_temp_f: float,
        tariffs: TariffSchedule,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        """Returns the cost per 1,000,000 BTU of delivered heat under given conditions."""


@dataclass
class InverterHeatPumpProducer(Producer):
    """
    Multi-split inverter heat pump outdoor unit (ODU).
    Enforces single-refrigerant mode lock and multi-point COP/capacity interpolation.
    """

    producer_type: ProducerType = field(default=ProducerType.INVERTER_HEAT_PUMP, init=False)
    nominal_btu: float = 24000.0
    fuel_type: FuelType = field(default=FuelType.ELECTRICITY, init=False)

    cop_curve_full_load: dict[float, float] = field(default_factory=dict)
    cop_curve_part_load: dict[float, float] | None = None
    capacity_derate_curve: dict[float, float] = field(default_factory=dict)

    refrigerant: str = "R410A"
    max_ports: int = 3
    supports_simultaneous_heat_cool: bool = False  # True for VRF Heat Recovery (e.g. City Multi with BC controller)
    min_operational_temp_f: float = -4.0  # Rated minimum outdoor operational envelope temperature (°F)
    min_modulation_ratio: float = 0.20  # Minimum continuous compressor turndown ratio before on/off short-cycling
    cycling_degradation_factor: float = 0.30  # ASHRAE cyclic COP degradation + standby draw below min modulation

    @property
    def capacity_curve_btu(self) -> dict[float, float]:
        """Compute absolute BTU capacity curve from nominal_btu and derate curve."""
        return {temp: self.nominal_btu * ratio for temp, ratio in self.capacity_derate_curve.items()}

    def is_within_envelope(self, outdoor_temp_f: float, safety_band_f: float = 0.0) -> bool:
        """Returns True if outdoor temp is at or above minimum operational envelope plus safety margin."""
        return outdoor_temp_f >= (self.min_operational_temp_f + safety_band_f)

    def effective_min_temp_f(self, safety_band_f: float = 0.0) -> float:
        """Returns the effective low ambient cutoff threshold including the safety margin."""
        return self.min_operational_temp_f + safety_band_f

    def cop_at(self, outdoor_temp_f: float, part_load: bool = False) -> float:
        """Interpolates COP at given outdoor ambient temperature."""
        if part_load and self.cop_curve_part_load:
            return _interpolate_cop_curve(self.cop_curve_part_load, outdoor_temp_f)
        return _interpolate_cop_curve(self.cop_curve_full_load, outdoor_temp_f)

    def cop_at_load(
        self,
        outdoor_temp_f: float,
        load_fraction: float | None = None,
        part_load: bool = False,
        odu_load_fraction: float | None = None,
    ) -> float:
        """
        Interpolates COP as a continuous function of inverter load fraction (0.0 to 1.0):
        - Below `min_modulation_ratio` (using whole-ODU `odu_load_fraction` when supplied,
          otherwise `load_fraction`): applies ASHRAE low-load on/off short-cycling COP derate
          (`1 - Cd * (1 - PLR)`), symmetric with boiler min-fire / low-duty-cycle losses.
        - `min_modulation_ratio <= load_fraction <= 0.35`: part-load COP curve (sweet spot).
        - `load_fraction >= 0.85`: full-load COP curve (high-output recovery).
        - Linearly blends between `0.35` and `0.85`.
        Falls back to `cop_at(outdoor_temp_f, part_load=part_load)` when both `load_fraction`
        and `odu_load_fraction` are None.
        """
        if load_fraction is None and odu_load_fraction is None:
            return self.cop_at(outdoor_temp_f, part_load=part_load)

        cop_full = _interpolate_cop_curve(self.cop_curve_full_load, outdoor_temp_f)
        cop_part = (
            _interpolate_cop_curve(self.cop_curve_part_load, outdoor_temp_f) if self.cop_curve_part_load else cop_full
        )

        # Whole-ODU load fraction governs minimum-modulation short-cycling;
        # space load fraction governs high-load compressor ramp.
        high_lf = max(0.0, load_fraction if load_fraction is not None else (odu_load_fraction or 0.0))
        cycling_lf = max(0.0, odu_load_fraction if odu_load_fraction is not None else high_lf)

        if high_lf >= 0.85:
            base_cop = cop_full
        elif high_lf > 0.35:
            blend = (high_lf - 0.35) / (0.85 - 0.35)
            base_cop = cop_part + (cop_full - cop_part) * blend
        else:
            base_cop = cop_part

        if base_cop <= 0.0:
            return 0.0

        if (
            self.min_modulation_ratio > 0.0
            and self.cycling_degradation_factor > 0.0
            and cycling_lf < self.min_modulation_ratio
        ):
            plr = max(0.1, min(1.0, cycling_lf / self.min_modulation_ratio))
            degradation = 1.0 - (self.cycling_degradation_factor * (1.0 - plr))
            derated = base_cop * degradation
            return min(base_cop, max(1.0, derated)) if base_cop >= 1.0 else max(0.0, derated)

        return base_cop

    def max_capacity_at(self, outdoor_temp_f: float) -> float:
        """Interpolates maximum heating capacity in BTU/h at outdoor ambient temperature."""
        if outdoor_temp_f < self.min_operational_temp_f:
            return 0.0
        if self.capacity_derate_curve:
            return self.nominal_btu * interpolate_points(self.capacity_derate_curve, outdoor_temp_f)
        return self.nominal_btu

    def delivered_cost_per_mmbtu(
        self,
        outdoor_temp_f: float,
        tariffs: TariffSchedule,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        odu_lf = extract_odu_load_fraction(telemetry, self.id)

        lf: float | None = None
        if load_btu is not None:
            # Flat-extrapolate capacity below min_operational_temp_f to match COP flat-extrapolation
            max_cap = self.max_capacity_at(max(outdoor_temp_f, self.min_operational_temp_f))
            if max_cap > 0:
                lf = min(1.0, max(0.0, load_btu / max_cap))

        cop = self.cop_at_load(
            outdoor_temp_f,
            load_fraction=lf,
            part_load=part_load,
            odu_load_fraction=odu_lf,
        )
        if cop <= 0:
            return float("inf")
        elec_cost = tariffs.marginal_electric_cost_from_telemetry(telemetry)
        return elec_cost / (cop * MMBTU_PER_KWH)


@dataclass(frozen=True)
class BoilerHydronicState:
    """Evaluated hydronic operating point for a modulating condensing boiler."""

    supply_temp_f: float
    return_temp_f: float
    total_output_btu: float
    bypass_ratio: float
    efficiency: float
    condensing_state: CondensingState
    short_cycling: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize hydronic operating point to a JSON-safe dictionary."""
        return serialize_dataclass(self)


@dataclass
class ModulatingBoilerProducer(Producer):
    """
    Modulating-condensing (Mod-Con) hydronic boiler (e.g. Burnham Alta 150).
    Supports Natural Gas and Propane (LP) with physics-based condensing dew-point curves,
    primary-secondary decoupler bypass mixing, continuous demand-ramp / ODR / fixed reset modes,
    turndown limits, and short-cycling penalty modeling.
    """

    producer_type: ProducerType = field(default=ProducerType.MODULATING_BOILER, init=False)
    nominal_btu: float = 100000.0
    fuel_type: FuelType = FuelType.NATURAL_GAS

    rated_afue: float = 0.95
    turndown_ratio: float = 7.5
    min_fire_btu: float | None = _MinFireDescriptor()  # type: ignore[assignment]
    _min_fire_btu: float | None = field(default=None, init=False, repr=False)
    cycling_degradation_factor: float = 0.14  # ASHRAE/DOE Cd burner modulation cycling coefficient
    min_duty_cycle_threshold: float = 0.35  # Duty cycle (<21 min/hr) below which purge/cooldown losses bite
    duty_cycling_degradation_factor: float = 0.30  # Standby/purge/pipe-cooldown Cd (matches inverter HP cycling)
    primary_flow_gpm: float = 12.0  # Decoupler primary loop circulator flow rate
    has_outdoor_reset: bool = False  # Legacy flag; True implies BoilerResetMode.OUTDOOR_RESET
    reset_mode: BoilerResetMode | None = None  # Resolved in __post_init__ to BoilerResetMode
    demand_ramp_base_temp_f: float = 135.0
    demand_ramp_rate_f_per_min: float = 0.5  # Continuous rate (e.g. 10°F per 20 minutes)
    demand_ramp_max_temp_f: float = 180.0

    def __post_init__(self) -> None:
        if self.reset_mode is not None:
            self.has_outdoor_reset = self.reset_mode == BoilerResetMode.OUTDOOR_RESET
        else:
            self.reset_mode = BoilerResetMode.OUTDOOR_RESET if self.has_outdoor_reset else BoilerResetMode.FIXED

    @property
    def effective_reset_mode(self) -> BoilerResetMode:
        """Resolves active reset mode, honoring runtime mutation of legacy `has_outdoor_reset`."""
        if self.reset_mode == BoilerResetMode.FIXED and self.has_outdoor_reset:
            return BoilerResetMode.OUTDOOR_RESET
        return self.reset_mode or BoilerResetMode.FIXED

    def to_boiler_dict(self) -> dict[str, Any]:
        """Serialize resolved modulating-boiler calibration parameters to a JSON-safe dict."""
        return serialize_dataclass(
            self,
            include=(
                "reset_mode",
                "demand_ramp_base_temp_f",
                "demand_ramp_rate_f_per_min",
                "demand_ramp_max_temp_f",
                "primary_flow_gpm",
                "rated_afue",
            ),
        )

    def estimate_supply_temperature(
        self,
        active_emitters: Sequence[DeliveryUnit] | None = None,
        outdoor_temp_f: float | None = None,
        call_minutes: float = 0.0,
    ) -> float:
        """
        Determines boiler target supply water temperature (°F) based on configured reset mode:
        - DEMAND_RAMP: continuous linear ramp from base temp at `demand_ramp_rate_f_per_min`
          up to `demand_ramp_max_temp_f` over elapsed continuous call duration.
        - OUTDOOR_RESET: linear interpolation between 0°F and 65°F outdoor across active emitters.
        - FIXED: highest design supply water temperature among active emitters (default 160°F).
        """
        mode = self.effective_reset_mode
        if mode == BoilerResetMode.DEMAND_RAMP:
            elapsed = max(0.0, float(call_minutes))
            ramped = self.demand_ramp_base_temp_f + (self.demand_ramp_rate_f_per_min * elapsed)
            return min(self.demand_ramp_max_temp_f, max(self.demand_ramp_base_temp_f, ramped))

        if not active_emitters:
            return 160.0

        supply_temps: list[float] = []
        for e in active_emitters:
            if mode == BoilerResetMode.OUTDOOR_RESET and outdoor_temp_f is not None:
                t_od = max(0.0, min(65.0, outdoor_temp_f))
                odr_range = getattr(e, "odr_temp_range", None)
                if odr_range is None:
                    specs = HYDRONIC_EMITTER_CHARACTERISTICS.get(e.emitter_type)
                    odr_range = specs["odr_temp_range"] if specs else (180.0, 120.0)
                t_0, t_65 = odr_range
                t_sup = t_65 + (t_0 - t_65) * ((65.0 - t_od) / 65.0)
            else:
                t_sup = getattr(e, "design_water_temp_f", 160.0)
            supply_temps.append(t_sup)

        return max(supply_temps) if supply_temps else 160.0

    def estimate_hydronic_state(
        self,
        active_emitters: Sequence[DeliveryUnit] | None = None,
        outdoor_temp_f: float | None = None,
        room_temps_by_zone: dict[str, float] | None = None,
        call_minutes: float = 0.0,
        load_btu: float | None = None,
        zone_loads_btu: dict[str, float] | None = None,
    ) -> BoilerHydronicState:
        """
        Computes coupled supply temperature, blended primary-loop return temperature,
        total emitter heat output, bypass ratio, efficiency, condensing state, and
        short-cycling status.
        """
        t_supply = self.estimate_supply_temperature(
            active_emitters=active_emitters,
            outdoor_temp_f=outdoor_temp_f,
            call_minutes=call_minutes,
        )
        if not active_emitters:
            return self._estimate_idle_hydronic_state(t_supply, load_btu)

        zones: dict[str, list[DeliveryUnit]] = {}
        for em in active_emitters:
            zid = getattr(em, "zone_id", "z1")
            zones.setdefault(zid, []).append(em)

        q_prim = max(1.0, self.primary_flow_gpm)
        if any(bool(getattr(em, "elements", ())) for em in active_emitters):
            return self._estimate_physical_hydronic_state(
                t_supply, q_prim, zones, room_temps_by_zone, load_btu, zone_loads_btu
            )
        return self._estimate_legacy_hydronic_state(t_supply, q_prim, zones, load_btu)

    def _estimate_idle_hydronic_state(self, t_supply: float, load_btu: float | None) -> BoilerHydronicState:
        """Baseline hydronic state when idle or when no emitters are active."""
        if self.effective_reset_mode == BoilerResetMode.DEMAND_RAMP:
            ret_idle = max(68.0, t_supply - (3.5 / max(1.0, self.primary_flow_gpm)) * 10.0)
        else:
            ret_idle = 154.2
        eff_idle = self.efficiency_at(load_btu=load_btu, return_water_temp_f=ret_idle)
        burner_sc = load_btu is not None and self.min_fire_btu > 0 and load_btu < self.min_fire_btu
        return BoilerHydronicState(
            supply_temp_f=t_supply,
            return_temp_f=ret_idle,
            total_output_btu=0.0,
            bypass_ratio=1.0,
            efficiency=eff_idle,
            condensing_state=self.condensing_state(ret_idle),
            short_cycling=burner_sc,
        )

    def _estimate_physical_hydronic_state(
        self,
        t_supply: float,
        q_prim: float,
        zones: dict[str, list[DeliveryUnit]],
        room_temps_by_zone: dict[str, float] | None,
        load_btu: float | None,
        zone_loads_btu: dict[str, float] | None = None,
    ) -> BoilerHydronicState:
        """Coupled water-to-air heat transfer and primary/secondary bypass solver for physical elements."""
        zone_flows = {
            zid: max(0.1, max((getattr(e, "design_gpm", 3.5) for e in ems), default=3.5)) for zid, ems in zones.items()
        }
        total_zone_flow = sum(zone_flows.values())
        bypass_ratio = max(0.0, 1.0 - (total_zone_flow / q_prim))
        max_out = self.nominal_btu * self.rated_afue if self.nominal_btu > 0 else 0.0

        def eval_zones_at_sec_supply(t_sec_sup: float) -> tuple[float, float, dict[str, float]]:
            tot_q = 0.0
            weighted_ret = 0.0
            q_by_zone: dict[str, float] = {}
            for zid, ems in zones.items():
                q_z = zone_flows[zid]
                t_room = room_temps_by_zone.get(zid, 68.0) if room_temps_by_zone else 68.0
                zone_elements = [el for e in ems for el in getattr(e, "elements", ())]
                if zone_elements:
                    q_zone, dt_zone = solve_elements_output_and_delta_t(
                        elements=zone_elements,
                        supply_temp_f=t_sec_sup,
                        room_temp_f=t_room,
                        flow_gpm=q_z,
                    )
                else:
                    avg_dt = sum(getattr(e, "design_delta_t_f", 20.0) for e in ems) / len(ems)
                    dt_zone = min(avg_dt, max(0.0, t_sec_sup - t_room))
                    q_zone = 500.0 * q_z * dt_zone
                q_by_zone[zid] = q_zone
                tot_q += q_zone
                weighted_ret += q_z * (t_sec_sup - dt_zone)
            t_ret_sec = weighted_ret / total_zone_flow if total_zone_flow > 0 else t_sec_sup
            return tot_q, t_ret_sec, q_by_zone

        if total_zone_flow <= q_prim:
            total_q, _, zone_outputs = eval_zones_at_sec_supply(t_supply)
            if max_out > 0:
                total_q = min(total_q, max_out)
            t_return = t_supply - (total_q / (500.0 * q_prim))
        else:
            # Reverse bypass dilution when secondary flow exceeds primary flow
            t_sec_sup = t_supply
            total_q = 0.0
            t_ret_sec = t_supply
            zone_outputs = {}
            for _ in range(30):
                total_q, t_ret_sec, zone_outputs = eval_zones_at_sec_supply(t_sec_sup)
                t_sec_new = (q_prim * t_supply + (total_zone_flow - q_prim) * t_ret_sec) / total_zone_flow
                if abs(t_sec_new - t_sec_sup) < 0.02:
                    t_sec_sup = t_sec_new
                    break
                t_sec_sup = 0.5 * t_sec_sup + 0.5 * t_sec_new
            total_q, t_ret_sec, zone_outputs = eval_zones_at_sec_supply(t_sec_sup)
            if max_out > 0 and total_q > max_out:
                total_q = max_out
                t_return = t_supply - (total_q / (500.0 * q_prim))
            else:
                t_return = t_ret_sec

        base_eff = self.efficiency_at(load_btu=None, return_water_temp_f=t_return)
        min_fire_output = self.min_fire_btu * base_eff
        if zone_loads_btu is not None and zone_outputs:
            # Independent zone thermostats combine via staggered union on-time d = 1 - prod(1 - d_z)
            # and expected open radiation while firing E[Q_open | firing] = sum(d_z * Q_z) / d,
            # keeping hourly duty and burner min-fire checks consistent under occasional calls.
            prob_off = 1.0
            expected_open_q_num = 0.0
            for zid, q_z in zone_outputs.items():
                z_load = max(0.0, float(zone_loads_btu.get(zid, 0.0)))
                ref_z = max(q_z, min_fire_output)
                d_z = min(1.0, z_load / ref_z) if ref_z > 0.0 else 0.0
                prob_off *= 1.0 - d_z
                expected_open_q_num += d_z * q_z
            union_duty = 1.0 - prob_off
            expected_open_q = expected_open_q_num / union_duty if union_duty > 0.0 else total_q
            burner_short_cycling = self.min_fire_btu > 0 and expected_open_q < min_fire_output
            equiv_input_load = expected_open_q / base_eff if base_eff > 0 else expected_open_q
            eff = self.efficiency_at(load_btu=equiv_input_load, return_water_temp_f=t_return)
            eff, duty_short_cycling = self._apply_duty_cycle_penalty(eff, union_duty, 1.0)
        else:
            burner_short_cycling = self.min_fire_btu > 0 and total_q < min_fire_output
            equiv_input_load = total_q / base_eff if base_eff > 0 else total_q
            eff = self.efficiency_at(load_btu=equiv_input_load, return_water_temp_f=t_return)
            avg_zone_q = total_q / max(1, len(zone_outputs))
            eff, duty_short_cycling = self._apply_duty_cycle_penalty(eff, load_btu, max(avg_zone_q, min_fire_output))

        return BoilerHydronicState(
            supply_temp_f=t_supply,
            return_temp_f=t_return,
            total_output_btu=total_q,
            bypass_ratio=bypass_ratio,
            efficiency=eff,
            condensing_state=self.condensing_state(t_return),
            short_cycling=burner_short_cycling or duty_short_cycling,
        )

    def _estimate_legacy_hydronic_state(
        self,
        t_supply: float,
        q_prim: float,
        zones: dict[str, list[DeliveryUnit]],
        load_btu: float | None,
    ) -> BoilerHydronicState:
        """Design-Delta-T decoupler fallback when no physical hydronic elements are configured."""
        zone_flows_list = [max((getattr(e, "design_gpm", 3.5) for e in ems), default=3.5) for ems in zones.values()]
        zone_delta_ts = [sum(getattr(e, "design_delta_t_f", 20.0) for e in ems) / len(ems) for ems in zones.values()]

        total_zone_flow = sum(zone_flows_list)
        alpha = min(1.0, total_zone_flow / q_prim)
        avg_delta_t = sum(zone_delta_ts) / len(zone_delta_ts) if zone_delta_ts else 20.0
        t_return = t_supply - (alpha * avg_delta_t)
        total_q = 500.0 * q_prim * max(0.0, t_supply - t_return)
        max_out = self.nominal_btu * self.rated_afue if self.nominal_btu > 0 else 0.0
        if max_out > 0 and total_q > max_out:
            total_q = max_out
            t_return = t_supply - (total_q / (500.0 * q_prim))
        base_eff = self.efficiency_at(load_btu=None, return_water_temp_f=t_return)
        min_fire_output = self.min_fire_btu * base_eff
        eff_burner = self.efficiency_at(load_btu=load_btu, return_water_temp_f=t_return)
        duty_ref = min_fire_output if min_fire_output > 0 else total_q
        eff_duty, duty_short_cycling = self._apply_duty_cycle_penalty(base_eff, load_btu, duty_ref)
        eff = min(eff_burner, eff_duty)
        burner_short_cycling = load_btu is not None and self.min_fire_btu > 0 and load_btu < self.min_fire_btu
        return BoilerHydronicState(
            supply_temp_f=t_supply,
            return_temp_f=t_return,
            total_output_btu=total_q,
            bypass_ratio=max(0.0, 1.0 - alpha),
            efficiency=eff,
            condensing_state=self.condensing_state(t_return),
            short_cycling=burner_short_cycling or duty_short_cycling,
        )

    def _apply_duty_cycle_penalty(
        self,
        eff: float,
        load_btu: float | None,
        ref_output: float,
    ) -> tuple[float, bool]:
        """Applies cyclic standby/purge/pipe-cooldown loss for low hourly boiler duty cycles."""
        return _apply_low_duty_cycle_penalty(
            eff=eff,
            load_btu=load_btu,
            ref_output=ref_output,
            min_duty_cycle_threshold=self.min_duty_cycle_threshold,
            duty_cycling_degradation_factor=self.duty_cycling_degradation_factor,
            min_eff_floor=0.55,
        )

    def estimate_return_temperature(
        self,
        active_emitters: Sequence[DeliveryUnit] | None = None,
        outdoor_temp_f: float | None = None,
        room_temps_by_zone: dict[str, float] | None = None,
        call_minutes: float = 0.0,
    ) -> float:
        """Calculates physically grounded return water temperature."""
        return self.estimate_hydronic_state(
            active_emitters=active_emitters,
            outdoor_temp_f=outdoor_temp_f,
            room_temps_by_zone=room_temps_by_zone,
            call_minutes=call_minutes,
        ).return_temp_f

    def condensing_state(self, return_water_temp_f: float) -> CondensingState:
        """Categorizes condensing operation into CondensingState enum values."""
        if self.fuel_type == FuelType.PROPANE:
            if return_water_temp_f <= 100.0:
                return CondensingState.CONDENSING
            if return_water_temp_f <= 120.0:
                return CondensingState.MARGINAL
            return CondensingState.DRY

        if return_water_temp_f <= 110.0:
            return CondensingState.CONDENSING
        if return_water_temp_f <= 130.0:
            return CondensingState.MARGINAL
        return CondensingState.DRY

    def efficiency_at(
        self,
        load_btu: float | None = None,
        return_water_temp_f: float | None = None,
    ) -> float:
        """Determines in-situ thermal efficiency with dew-point condensation and short-cycling curves."""
        base_eff = self.rated_afue

        if return_water_temp_f is not None:
            curve = PROPANE_CONDENSING_CURVE if self.fuel_type == FuelType.PROPANE else NATURAL_GAS_CONDENSING_CURVE
            base_eff = interpolate_points(curve, return_water_temp_f)

        if load_btu is not None and load_btu < self.min_fire_btu and self.min_fire_btu > 0:
            part_load_ratio = max(0.1, min(1.0, load_btu / self.min_fire_btu))
            degradation = 1.0 - (self.cycling_degradation_factor * (1.0 - part_load_ratio))
            return max(min(base_eff, 0.70), base_eff * degradation)

        return base_eff

    def cost_per_mmbtu_at_efficiency(self, tariffs: TariffSchedule, efficiency: float) -> float:
        """Computes delivered $/MMBtu for this boiler's fuel at a given in-situ efficiency."""
        return _fuel_cost_per_mmbtu(self.fuel_type, tariffs, efficiency)

    def delivered_cost_per_mmbtu(
        self,
        outdoor_temp_f: float,
        tariffs: TariffSchedule,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        eff: float | None = None
        if telemetry and "active_emitters" in telemetry:
            call_mins = extract_boiler_call_minutes(telemetry, self.id)
            room_temps = telemetry.get("room_temps_by_zone")
            state = self.estimate_hydronic_state(
                active_emitters=telemetry["active_emitters"],
                outdoor_temp_f=outdoor_temp_f,
                room_temps_by_zone=room_temps if isinstance(room_temps, dict) else None,
                call_minutes=call_mins,
                load_btu=load_btu,
            )
            eff = state.efficiency

        if eff is None:
            eff = self.efficiency_at(load_btu=load_btu)

        return self.cost_per_mmbtu_at_efficiency(tariffs, eff)


@dataclass
class _FixedFireFossilProducer(Producer):
    """Shared base for fixed-fire fossil producers with low-duty-cycle standby losses."""

    fuel_type: FuelType = FuelType.NATURAL_GAS
    rated_afue: float = 0.80
    min_duty_cycle_threshold: float = 0.25
    duty_cycling_degradation_factor: float = 0.30

    def efficiency_at(self, load_btu: float | None = None) -> float:
        """Returns steady AFUE or cyclic-derated efficiency when hourly duty cycle is low."""
        ref_output = self.nominal_btu * self.rated_afue
        eff, _ = _apply_low_duty_cycle_penalty(
            eff=self.rated_afue,
            load_btu=load_btu,
            ref_output=ref_output,
            min_duty_cycle_threshold=self.min_duty_cycle_threshold,
            duty_cycling_degradation_factor=self.duty_cycling_degradation_factor,
            min_eff_floor=0.50,
        )
        return eff

    def delivered_cost_per_mmbtu(
        self,
        outdoor_temp_f: float,
        tariffs: TariffSchedule,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        eff = self.efficiency_at(load_btu=load_btu)
        return _fuel_cost_per_mmbtu(self.fuel_type, tariffs, eff)


@dataclass
class AtmosphericBoilerProducer(_FixedFireFossilProducer):
    """Standard atmospheric cast-iron non-condensing hot water boiler."""

    producer_type: ProducerType = field(default=ProducerType.ATMOSPHERIC_BOILER, init=False)
    rated_afue: float = 0.83
    duty_cycling_degradation_factor: float = 0.32  # Cast-iron jacket/flue standby & cooldown cyclic loss


@dataclass
class SteamBoilerProducer(_FixedFireFossilProducer):
    """Atmospheric steam boiler with an enforced minimum run time lock."""

    producer_type: ProducerType = field(default=ProducerType.STEAM_BOILER, init=False)
    rated_afue: float = 0.81
    min_run_time_minutes: int = 25  # Steam must run long enough to clear mains and vents
    duty_cycling_degradation_factor: float = 0.32  # Steam main warm-up & standby cyclic loss


@dataclass
class FurnaceProducer(_FixedFireFossilProducer):
    """Central ducted warm-air furnace delivering hot air at fixed rated AFUE."""

    producer_type: ProducerType = field(default=ProducerType.FURNACE, init=False)
    rated_afue: float = 0.80
    duty_cycling_degradation_factor: float = 0.30  # Heat-exchanger purge & duct warm-up cyclic loss


_FIXED_FIRE_SPEC: dict[ProducerType, tuple[type[_FixedFireFossilProducer], float, float]] = {
    ProducerType.ATMOSPHERIC_BOILER: (AtmosphericBoilerProducer, 100000.0, 0.83),
    ProducerType.STEAM_BOILER: (SteamBoilerProducer, 100000.0, 0.81),
    ProducerType.FURNACE: (FurnaceProducer, 80000.0, 0.80),
}


class ProducerProfileFactory:
    """Loads pre-seeded equipment models from the profiles/ library."""

    @staticmethod
    def resolve_profile_path(profile_str: str) -> str:
        """Finds profile JSON in installed hvac_crossover library or user path."""
        if os.path.isabs(profile_str) and os.path.exists(profile_str):
            return profile_str

        pkg_dir = os.path.dirname(os.path.dirname(__file__))
        for base in (os.path.join(pkg_dir, "profiles", "producers"), pkg_dir):
            candidate = os.path.join(base, profile_str)
            if not candidate.endswith(".json"):
                candidate += ".json"
            if os.path.exists(candidate):
                return candidate

        for candidate in (profile_str, f"{profile_str}.json"):
            if os.path.exists(candidate):
                return candidate

        return profile_str

    @classmethod
    def _build_heat_pump(
        cls,
        data: Mapping[str, Any],
        producer_id: str,
        disp_name: str,
        raw_nominal: float | None,
    ) -> InverterHeatPumpProducer:
        perf = data.get("heating_performance", {})
        full_cop = {float(k): float(v) for k, v in perf.get("full_load_cop", {}).items()}
        part_cop = (
            {float(k): float(v) for k, v in perf.get("part_load_cop", {}).items()} if "part_load_cop" in perf else None
        )
        pct_derate = perf.get("capacity_percentage") or perf.get("max_capacity_percentage")
        btu_derate = perf.get("max_capacity_btu")
        derate_curve: dict[float, float] = {}
        if pct_derate:
            sample_max = max(float(v) for v in pct_derate.values())
            if sample_max > 1.5:
                derate_curve = {float(k): float(v) / 100.0 for k, v in pct_derate.items()}
            else:
                derate_curve = {float(k): float(v) for k, v in pct_derate.items()}
        elif btu_derate:
            sample_max = max(float(v) for v in btu_derate.values())
            ref_val = float(btu_derate.get("47", btu_derate.get(47.0, sample_max)))
            if ref_val > 0.0:
                derate_curve = {float(k): float(v) / ref_val for k, v in btu_derate.items()}

        raw_min_temp = data.get("min_operational_temp_f", data.get("min_operating_temp_f"))
        min_temp_f = float(raw_min_temp) if raw_min_temp is not None else -4.0

        return InverterHeatPumpProducer(
            id=producer_id,
            name=disp_name,
            nominal_btu=raw_nominal if raw_nominal is not None else 24000.0,
            cop_curve_full_load=full_cop,
            cop_curve_part_load=part_cop,
            capacity_derate_curve=derate_curve,
            min_operational_temp_f=min_temp_f,
        )

    @classmethod
    def load_from_json(
        cls,
        file_path: str,
        producer_id: str,
        name: str | None = None,
        fuel_type: FuelType | None = None,
        nominal_btu: float | None = None,
    ) -> Producer:
        resolved_path = cls.resolve_profile_path(file_path)
        with open(resolved_path, encoding="utf-8") as f:
            data = json.load(f)

        raw_type = data.get("producer_type", ProducerType.INVERTER_HEAT_PUMP.value)
        try:
            p_type = ProducerType(raw_type)
        except ValueError as err:
            raise ValueError(f"Unknown producer_type: {raw_type}") from err

        raw_nominal = nominal_btu
        if raw_nominal is None:
            raw_val = data.get("nominal_heating_btu", data.get("nominal_btu"))
            if raw_val is not None:
                raw_nominal = float(raw_val)

        disp_name = name or data.get("model", producer_id)

        if p_type == ProducerType.INVERTER_HEAT_PUMP:
            return cls._build_heat_pump(data, producer_id, disp_name, raw_nominal)

        resolved_fuel = _parse_fuel_type(data, fuel_type)

        if p_type == ProducerType.MODULATING_BOILER:
            min_fire = float(data["min_fire_btu"]) if "min_fire_btu" in data else None
            return ModulatingBoilerProducer(
                id=producer_id,
                name=disp_name,
                nominal_btu=raw_nominal if raw_nominal is not None else 100000.0,
                fuel_type=resolved_fuel,
                rated_afue=float(data.get("rated_afue", 0.95)),
                min_fire_btu=min_fire,
                turndown_ratio=float(data.get("turndown_ratio", 4.0)),
            )

        if p_type in _FIXED_FIRE_SPEC:
            cls_type, default_btu, default_afue = _FIXED_FIRE_SPEC[p_type]
            return cls_type(
                id=producer_id,
                name=disp_name,
                nominal_btu=raw_nominal if raw_nominal is not None else default_btu,
                fuel_type=resolved_fuel,
                rated_afue=float(data.get("rated_afue", default_afue)),
            )

        raise ValueError(f"Unknown producer_type: {raw_type}")
