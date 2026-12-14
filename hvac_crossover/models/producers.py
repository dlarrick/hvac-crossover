"""Equipment producer models (Heat pumps, Mod-Con boilers, Steam boilers)."""

import json
import os
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .delivery import HYDRONIC_EMITTER_CHARACTERISTICS, solve_elements_output_and_delta_t
from .enums import BoilerResetMode, CondensingState, FuelType, ProducerType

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


def interpolate_points(points: dict[float, float], x: float) -> float:
    """Linearly interpolate or flat-extrapolate between given x->y points."""
    if not points:
        return 0.0
    sorted_pts = sorted(points.items(), key=lambda item: item[0])
    xs = [p[0] for p in sorted_pts]
    ys = [p[1] for p in sorted_pts]

    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]

    for i in range(len(xs) - 1):
        x1, x2 = xs[i], xs[i + 1]
        if x1 <= x <= x2:
            y1, y2 = ys[i], ys[i + 1]
            return y1 + (y2 - y1) * (x - x1) / (x2 - x1)

    return ys[-1]


def _fuel_cost_per_mmbtu(fuel_type: FuelType, tariffs: Any, efficiency: float) -> float:
    """Computes delivered $/MMBtu for a fossil fuel at a given in-situ efficiency."""
    if efficiency <= 0:
        return 0.0
    if fuel_type == FuelType.PROPANE:
        fuel_cost = tariffs.propane_cost_per_gal / 0.0915 if tariffs.propane_cost_per_gal > 0 else 0.0
        return fuel_cost / efficiency
    if fuel_type == FuelType.OIL:
        fuel_cost = tariffs.oil_cost_per_gal / 0.1385 if tariffs.oil_cost_per_gal > 0 else 0.0
        return fuel_cost / efficiency
    return tariffs.gas_cost_per_therm / (efficiency * 0.100)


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


@dataclass
class Producer(ABC):
    """Abstract base class for all energy conversion producers."""

    id: str
    name: str
    producer_type: ProducerType
    nominal_btu: float
    fuel_type: FuelType

    @abstractmethod
    def delivered_cost_per_mmbtu(
        self,
        outdoor_temp_f: float,
        tariffs: Any,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        """Returns the cost per 1,000,000 BTU of delivered heat under given conditions."""
        pass


@dataclass
class InverterHeatPumpProducer(Producer):
    """
    Multi-split inverter heat pump outdoor unit (ODU).
    Enforces single-refrigerant mode lock and multi-point COP/capacity interpolation.
    """

    producer_type: ProducerType = field(default=ProducerType.INVERTER_HEAT_PUMP, init=False)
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

    def __init__(
        self,
        id: str,
        name: str,
        nominal_btu: float = 24000.0,
        cop_curve_full_load: dict[float, float] | None = None,
        cop_curve_part_load: dict[float, float] | None = None,
        capacity_derate_curve: dict[float, float] | None = None,
        capacity_curve_btu: dict[float, float] | None = None,
        refrigerant: str = "R410A",
        max_ports: int = 3,
        supports_simultaneous_heat_cool: bool = False,
        min_operational_temp_f: float = -4.0,
        min_modulation_ratio: float = 0.20,
        cycling_degradation_factor: float = 0.30,
    ) -> None:
        super().__init__(
            id=id,
            name=name,
            producer_type=ProducerType.INVERTER_HEAT_PUMP,
            nominal_btu=nominal_btu,
            fuel_type=FuelType.ELECTRICITY,
        )
        self.cop_curve_full_load = cop_curve_full_load or {}
        self.cop_curve_part_load = cop_curve_part_load
        if capacity_derate_curve is not None:
            self.capacity_derate_curve = capacity_derate_curve
        elif capacity_curve_btu:
            ref = capacity_curve_btu.get(47.0, max(capacity_curve_btu.values(), default=nominal_btu or 24000.0))
            self.capacity_derate_curve = {temp: btu / ref for temp, btu in capacity_curve_btu.items()}
        else:
            self.capacity_derate_curve = {}
        self.refrigerant = refrigerant
        self.max_ports = max_ports
        self.supports_simultaneous_heat_cool = supports_simultaneous_heat_cool
        self.min_operational_temp_f = min_operational_temp_f
        self.min_modulation_ratio = min_modulation_ratio
        self.cycling_degradation_factor = cycling_degradation_factor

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
            return interpolate_points(self.cop_curve_part_load, outdoor_temp_f)
        return interpolate_points(self.cop_curve_full_load, outdoor_temp_f)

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

        cop_full = interpolate_points(self.cop_curve_full_load, outdoor_temp_f)
        cop_part = (
            interpolate_points(self.cop_curve_part_load, outdoor_temp_f) if self.cop_curve_part_load else cop_full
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
        tariffs: Any,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        odu_lf: float | None = None
        if telemetry:
            raw_odu_lfs = telemetry.get("odu_load_fractions")
            if isinstance(raw_odu_lfs, dict) and self.id in raw_odu_lfs:
                odu_lf = float(raw_odu_lfs[self.id])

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
        elec_cost = tariffs.marginal_electric_cost(
            telemetry.get("solar_export_watts", 0.0) if telemetry else 0.0,
            rate_override=telemetry.get("elec_rate_override") if telemetry else None,
        )
        return elec_cost / (cop * 0.0034121416)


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


@dataclass
class ModulatingBoilerProducer(Producer):
    """
    Modulating-condensing (Mod-Con) hydronic boiler (e.g. Burnham Alta 150).
    Supports Natural Gas and Propane (LP) with physics-based condensing dew-point curves,
    primary-secondary decoupler bypass mixing, continuous demand-ramp / ODR / fixed reset modes,
    turndown limits, and short-cycling penalty modeling.
    """

    producer_type: ProducerType = field(default=ProducerType.MODULATING_BOILER, init=False)
    fuel_type: FuelType = FuelType.NATURAL_GAS

    rated_afue: float = 0.95
    turndown_ratio: float = 7.5
    _min_fire_btu: float | None = field(default=None, repr=False)
    cycling_degradation_factor: float = 0.14  # ASHRAE/DOE Cd burner modulation cycling coefficient
    min_duty_cycle_threshold: float = 0.35  # Duty cycle (<21 min/hr) below which purge/cooldown losses bite
    duty_cycling_degradation_factor: float = 0.30  # Standby/purge/pipe-cooldown Cd (matches inverter HP cycling)
    primary_flow_gpm: float = 12.0  # Decoupler primary loop circulator flow rate
    has_outdoor_reset: bool = False  # Legacy flag; True implies BoilerResetMode.OUTDOOR_RESET
    reset_mode: BoilerResetMode = BoilerResetMode.FIXED
    demand_ramp_base_temp_f: float = 135.0
    demand_ramp_rate_f_per_min: float = 0.5  # Continuous rate (e.g. 10°F per 20 minutes)
    demand_ramp_max_temp_f: float = 180.0

    def __init__(
        self,
        id: str,
        name: str,
        nominal_btu: float = 100000.0,
        fuel_type: FuelType = FuelType.NATURAL_GAS,
        rated_afue: float = 0.95,
        turndown_ratio: float = 7.5,
        min_fire_btu: float | None = None,
        cycling_degradation_factor: float = 0.14,
        min_duty_cycle_threshold: float = 0.35,
        duty_cycling_degradation_factor: float = 0.30,
        primary_flow_gpm: float = 12.0,
        has_outdoor_reset: bool = False,
        reset_mode: BoilerResetMode | None = None,
        demand_ramp_base_temp_f: float = 135.0,
        demand_ramp_rate_f_per_min: float = 0.5,
        demand_ramp_max_temp_f: float = 180.0,
    ) -> None:
        super().__init__(
            id=id,
            name=name,
            producer_type=ProducerType.MODULATING_BOILER,
            nominal_btu=nominal_btu,
            fuel_type=fuel_type,
        )
        self.rated_afue = rated_afue
        self.turndown_ratio = turndown_ratio
        self._min_fire_btu = min_fire_btu
        self.cycling_degradation_factor = cycling_degradation_factor
        self.min_duty_cycle_threshold = min_duty_cycle_threshold
        self.duty_cycling_degradation_factor = duty_cycling_degradation_factor
        self.primary_flow_gpm = primary_flow_gpm
        self.has_outdoor_reset = has_outdoor_reset
        if reset_mode is not None:
            self.reset_mode = reset_mode
            self.has_outdoor_reset = reset_mode == BoilerResetMode.OUTDOOR_RESET
        else:
            self.reset_mode = BoilerResetMode.OUTDOOR_RESET if has_outdoor_reset else BoilerResetMode.FIXED
        self.demand_ramp_base_temp_f = demand_ramp_base_temp_f
        self.demand_ramp_rate_f_per_min = demand_ramp_rate_f_per_min
        self.demand_ramp_max_temp_f = demand_ramp_max_temp_f

    @property
    def effective_reset_mode(self) -> BoilerResetMode:
        """Resolves active reset mode, honoring runtime mutation of legacy `has_outdoor_reset`."""
        if self.reset_mode == BoilerResetMode.FIXED and self.has_outdoor_reset:
            return BoilerResetMode.OUTDOOR_RESET
        return self.reset_mode

    @property
    def min_fire_btu(self) -> float:
        """Minimum firing rate in BTU/h, computed via turndown_ratio or explicitly overridden."""
        if self._min_fire_btu is not None:
            return self._min_fire_btu
        if self.turndown_ratio > 0 and self.nominal_btu > 0:
            return self.nominal_btu / self.turndown_ratio
        return 0.0

    @min_fire_btu.setter
    def min_fire_btu(self, value: float | None) -> None:
        self._min_fire_btu = value

    def estimate_supply_temperature(
        self,
        active_emitters: Sequence[Any] | None = None,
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
                    etype = getattr(e, "emitter_type", None)
                    specs = HYDRONIC_EMITTER_CHARACTERISTICS.get(etype)
                    odr_range = specs.get("odr_temp_range") if specs else (180.0, 120.0)
                t_0, t_65 = odr_range
                t_sup = t_65 + (t_0 - t_65) * ((65.0 - t_od) / 65.0)
            else:
                t_sup = getattr(e, "design_water_temp_f", 160.0)
            supply_temps.append(t_sup)

        return max(supply_temps) if supply_temps else 160.0

    def estimate_hydronic_state(
        self,
        active_emitters: Sequence[Any] | None = None,
        outdoor_temp_f: float | None = None,
        room_temps_by_zone: dict[str, float] | None = None,
        call_minutes: float = 0.0,
        load_btu: float | None = None,
    ) -> BoilerHydronicState:
        """
        Computes coupled supply temperature, blended primary-loop return temperature,
        total emitter heat output, bypass ratio, efficiency, condensing state, and
        short-cycling status.

        When any active zone emitter defines passive `elements`, sums physical element
        heat transfer at `(T_supply, T_room)` and applies primary-loop energy balance
        (with reverse-bypass dilution if secondary flow exceeds primary flow).
        When no emitters define `elements`, preserves the legacy design-Delta-T decoupler
        formulation.
        """
        t_supply = self.estimate_supply_temperature(
            active_emitters=active_emitters,
            outdoor_temp_f=outdoor_temp_f,
            call_minutes=call_minutes,
        )
        if not active_emitters:
            # Baseline when idle or no emitters specified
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

        # Group emitters by zone_id
        zones: dict[str, list[Any]] = {}
        for em in active_emitters:
            zid = getattr(em, "zone_id", "z1")
            zones.setdefault(zid, []).append(em)

        q_prim = max(1.0, self.primary_flow_gpm)
        has_physical_elements = any(bool(getattr(em, "elements", ())) for em in active_emitters)

        if has_physical_elements:
            zone_flows: dict[str, float] = {}
            for zid, ems in zones.items():
                zone_flows[zid] = max(0.1, max((getattr(e, "design_gpm", 3.5) for e in ems), default=3.5))

            total_zone_flow = sum(zone_flows.values())
            bypass_ratio = max(0.0, 1.0 - (total_zone_flow / q_prim))
            max_out = self.nominal_btu * self.rated_afue if self.nominal_btu > 0 else 0.0

            def eval_zones_at_sec_supply(t_sec_sup: float) -> tuple[float, float]:
                tot_q = 0.0
                weighted_ret = 0.0
                for zid, ems in zones.items():
                    q_z = zone_flows[zid]
                    t_room = room_temps_by_zone.get(zid, 68.0) if room_temps_by_zone else 68.0
                    # Combine physical elements across emitters sharing this zone_id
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
                    tot_q += q_zone
                    weighted_ret += q_z * (t_sec_sup - dt_zone)
                t_ret_sec = weighted_ret / total_zone_flow if total_zone_flow > 0 else t_sec_sup
                return tot_q, t_ret_sec

            if total_zone_flow <= q_prim:
                total_q, _ = eval_zones_at_sec_supply(t_supply)
                if max_out > 0:
                    total_q = min(total_q, max_out)
                t_return = t_supply - (total_q / (500.0 * q_prim))
            else:
                # Reverse bypass dilution when secondary flow exceeds primary flow
                t_sec_sup = t_supply
                total_q = 0.0
                t_ret_sec = t_supply
                for _ in range(30):
                    total_q, t_ret_sec = eval_zones_at_sec_supply(t_sec_sup)
                    t_sec_new = (q_prim * t_supply + (total_zone_flow - q_prim) * t_ret_sec) / total_zone_flow
                    if abs(t_sec_new - t_sec_sup) < 0.02:
                        t_sec_sup = t_sec_new
                        break
                    t_sec_sup = 0.5 * t_sec_sup + 0.5 * t_sec_new
                total_q, t_ret_sec = eval_zones_at_sec_supply(t_sec_sup)
                if max_out > 0 and total_q > max_out:
                    total_q = max_out
                    t_return = t_supply - (total_q / (500.0 * q_prim))
                else:
                    t_return = t_ret_sec

            # Effective firing load for burner short-cycling check:
            # 1. High-limit burner cycling: active emitter dissipation (total_q) < min_fire_output.
            # 2. Low hourly duty-cycle cyclic loss (symmetric with inverter HP low-load cycling):
            #    when total hourly space load (load_btu >= 0) is a small fraction of steady output /
            #    min fire (duty_cycle < min_duty_cycle_threshold), short thermostat bursts incur
            #    pre/post-purge, jacket, and pipe cool-down losses. When both in-call high-limit
            #    cycling and between-call standby/purge losses occur together, the two physically
            #    distinct penalties intentionally compound down to the 0.55 cyclic efficiency floor.
            base_eff = self.efficiency_at(load_btu=None, return_water_temp_f=t_return)
            min_fire_output = self.min_fire_btu * base_eff
            burner_short_cycling = self.min_fire_btu > 0 and total_q < min_fire_output
            equiv_input_load = total_q / base_eff if base_eff > 0 else total_q
            eff = self.efficiency_at(load_btu=equiv_input_load, return_water_temp_f=t_return)
            eff, duty_short_cycling = self._apply_duty_cycle_penalty(eff, load_btu, max(total_q, min_fire_output))

            return BoilerHydronicState(
                supply_temp_f=t_supply,
                return_temp_f=t_return,
                total_output_btu=total_q,
                bypass_ratio=bypass_ratio,
                efficiency=eff,
                condensing_state=self.condensing_state(t_return),
                short_cycling=burner_short_cycling or duty_short_cycling,
            )

        # Legacy design-Delta-T decoupler path (no physical elements configured)
        zone_flows_list: list[float] = []
        zone_delta_ts: list[float] = []
        for ems in zones.values():
            zone_flows_list.append(max((getattr(e, "design_gpm", 3.5) for e in ems), default=3.5))
            zone_delta_ts.append(sum(getattr(e, "design_delta_t_f", 20.0) for e in ems) / len(ems))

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
        active_emitters: Sequence[Any] | None = None,
        outdoor_temp_f: float | None = None,
        room_temps_by_zone: dict[str, float] | None = None,
        call_minutes: float = 0.0,
    ) -> float:
        """
        Calculates physically grounded return water temperature accounting for:
        1. Boiler reset mode (fixed, outdoor reset, or continuous demand-ramp).
        2. Physical emitter heat transfer vs. supply & room temperature (when elements configured).
        3. Hydraulic decoupler bypass mixing across active zones.
        """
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
        """
        Determines the in-situ thermal efficiency accounting for:
        1. Continuous return water temperature dew-point condensation curve (fuel-specific).
           - Natural Gas flue gas dew point is ~130-135°F.
           - Propane flue gas dew point is ~120-122°F (~8-10°F colder return required to condense).
        2. Burner short-cycling degradation when load < min_fire_btu.
        """
        base_eff = self.rated_afue

        # 1. Continuous physical condensing dew-point curve lookup if return temp exists
        if return_water_temp_f is not None:
            curve = PROPANE_CONDENSING_CURVE if self.fuel_type == FuelType.PROPANE else NATURAL_GAS_CONDENSING_CURVE
            base_eff = interpolate_points(curve, return_water_temp_f)

        # 2. Burner modulation & short-cycling penalty
        if load_btu is not None and load_btu < self.min_fire_btu and self.min_fire_btu > 0:
            part_load_ratio = max(0.1, min(1.0, load_btu / self.min_fire_btu))
            # Standard ASHRAE cycling derate: eta = eta_steady * (1 - Cd * (1 - PLR))
            degradation = 1.0 - (self.cycling_degradation_factor * (1.0 - part_load_ratio))
            return max(min(base_eff, 0.70), base_eff * degradation)

        return base_eff

    def cost_per_mmbtu_at_efficiency(self, tariffs: Any, efficiency: float) -> float:
        """Computes delivered $/MMBtu for this boiler's fuel at a given in-situ efficiency."""
        return _fuel_cost_per_mmbtu(self.fuel_type, tariffs, efficiency)

    def delivered_cost_per_mmbtu(
        self,
        outdoor_temp_f: float,
        tariffs: Any,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        eff: float | None = None
        if telemetry and "active_emitters" in telemetry:
            call_mins = 0.0
            raw_calls = telemetry.get("boiler_call_minutes")
            if isinstance(raw_calls, dict):
                call_mins = float(raw_calls.get(self.id, 0.0))
            elif isinstance(raw_calls, int | float):
                call_mins = float(raw_calls)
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
class AtmosphericBoilerProducer(Producer):
    """
    Standard atmospheric cast-iron non-condensing hot water boiler
    (e.g. Burnham Series 2, Weil-McLain CGi / WTGO).
    High-temperature non-condensing (180/160°F) operation with fixed rated AFUE.
    """

    producer_type: ProducerType = field(default=ProducerType.ATMOSPHERIC_BOILER, init=False)
    fuel_type: FuelType = FuelType.NATURAL_GAS

    rated_afue: float = 0.83
    min_duty_cycle_threshold: float = 0.25
    duty_cycling_degradation_factor: float = 0.32  # Cast-iron jacket/flue standby & cooldown cyclic loss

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
        tariffs: Any,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        eff = self.efficiency_at(load_btu=load_btu)
        return _fuel_cost_per_mmbtu(self.fuel_type, tariffs, eff)


@dataclass
class SteamBoilerProducer(Producer):
    """
    Atmospheric steam boiler common in historic New England homes.
    Fixed non-condensing efficiency with an enforced minimum run time lock to prevent short-cycling.
    """

    producer_type: ProducerType = field(default=ProducerType.STEAM_BOILER, init=False)
    fuel_type: FuelType = FuelType.NATURAL_GAS

    rated_afue: float = 0.81
    min_run_time_minutes: int = 25  # Steam must run long enough to clear mains and vents
    min_duty_cycle_threshold: float = 0.25
    duty_cycling_degradation_factor: float = 0.32  # Steam main warm-up & standby cyclic loss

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
        tariffs: Any,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        eff = self.efficiency_at(load_btu=load_btu)
        return _fuel_cost_per_mmbtu(self.fuel_type, tariffs, eff)


@dataclass
class FurnaceProducer(Producer):
    """
    Central ducted warm-air furnace paired with central heat pump A-coil or standalone.
    Delivers hot air via central ductwork at fixed rated AFUE.
    """

    producer_type: ProducerType = field(default=ProducerType.FURNACE, init=False)
    fuel_type: FuelType = FuelType.NATURAL_GAS

    rated_afue: float = 0.80
    min_duty_cycle_threshold: float = 0.25
    duty_cycling_degradation_factor: float = 0.30  # Heat-exchanger purge & duct warm-up cyclic loss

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
        tariffs: Any,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = False,
    ) -> float:
        eff = self.efficiency_at(load_btu=load_btu)
        return _fuel_cost_per_mmbtu(self.fuel_type, tariffs, eff)


class ProducerProfileFactory:
    """Loads pre-seeded equipment models from the profiles/ library."""

    @staticmethod
    def resolve_profile_path(profile_str: str) -> str:
        """Finds profile JSON in installed hvac_crossover library or user path."""
        if os.path.isabs(profile_str) and os.path.exists(profile_str):
            return profile_str

        pkg_dir = os.path.dirname(os.path.dirname(__file__))
        pkg_profiles_dir = os.path.join(pkg_dir, "profiles", "producers")
        candidate = os.path.join(pkg_profiles_dir, profile_str)
        if not candidate.endswith(".json"):
            candidate += ".json"
        if os.path.exists(candidate):
            return candidate

        candidate_rel = os.path.join(pkg_dir, profile_str)
        if not candidate_rel.endswith(".json"):
            candidate_rel += ".json"
        if os.path.exists(candidate_rel):
            return candidate_rel

        if os.path.exists(profile_str):
            return profile_str
        if os.path.exists(profile_str + ".json"):
            return profile_str + ".json"

        return profile_str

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

        p_type = data.get("producer_type", "inverter_heat_pump")
        raw_nominal = nominal_btu
        if raw_nominal is None:
            raw_val = data.get("nominal_heating_btu", data.get("nominal_btu"))
            if raw_val is not None:
                raw_nominal = float(raw_val)

        disp_name = name or data.get("model", producer_id)

        if p_type == "inverter_heat_pump":
            perf = data.get("heating_performance", {})
            full_cop = {float(k): float(v) for k, v in perf.get("full_load_cop", {}).items()}
            part_cop = (
                {float(k): float(v) for k, v in perf.get("part_load_cop", {}).items()}
                if "part_load_cop" in perf
                else None
            )
            raw_derate = (
                perf.get("capacity_percentage")
                or perf.get("max_capacity_percentage")
                or perf.get("max_capacity_btu", {})
            )
            derate_curve: dict[float, float] = {}
            if raw_derate:
                sample_max = max(float(v) for v in raw_derate.values())
                if sample_max > 100.0:
                    ref_val = float(raw_derate.get("47", raw_derate.get(47.0, sample_max)))
                    derate_curve = {float(k): float(v) / ref_val for k, v in raw_derate.items()}
                elif sample_max > 1.5:
                    derate_curve = {float(k): float(v) / 100.0 for k, v in raw_derate.items()}
                else:
                    derate_curve = {float(k): float(v) for k, v in raw_derate.items()}

            raw_min_temp = data.get("min_operational_temp_f", data.get("min_operating_temp_f"))
            min_temp_f = float(raw_min_temp) if raw_min_temp is not None else -4.0

            nominal = raw_nominal if raw_nominal is not None else 24000.0

            return InverterHeatPumpProducer(
                id=producer_id,
                name=disp_name,
                nominal_btu=nominal,
                cop_curve_full_load=full_cop,
                cop_curve_part_load=part_cop,
                capacity_derate_curve=derate_curve,
                min_operational_temp_f=min_temp_f,
            )

        if p_type == "modulating_boiler":
            resolved_fuel = fuel_type
            if resolved_fuel is None:
                fuel_str = str(data.get("fuel_type", "natural_gas")).lower()
                if fuel_str in ("propane", "lp"):
                    resolved_fuel = FuelType.PROPANE
                elif fuel_str in ("oil", "fuel_oil", "oil_no2"):
                    resolved_fuel = FuelType.OIL
                else:
                    resolved_fuel = FuelType.NATURAL_GAS

            min_fire = float(data["min_fire_btu"]) if "min_fire_btu" in data else None
            turndown = float(data.get("turndown_ratio", 4.0))

            return ModulatingBoilerProducer(
                id=producer_id,
                name=disp_name,
                nominal_btu=raw_nominal if raw_nominal is not None else 100000.0,
                fuel_type=resolved_fuel,
                rated_afue=float(data.get("rated_afue", 0.95)),
                min_fire_btu=min_fire,
                turndown_ratio=turndown,
            )

        if p_type == "atmospheric_boiler":
            resolved_fuel = fuel_type
            if resolved_fuel is None:
                fuel_str = str(data.get("fuel_type", "natural_gas")).lower()
                if fuel_str in ("propane", "lp"):
                    resolved_fuel = FuelType.PROPANE
                elif fuel_str in ("oil", "fuel_oil", "oil_no2"):
                    resolved_fuel = FuelType.OIL
                else:
                    resolved_fuel = FuelType.NATURAL_GAS

            return AtmosphericBoilerProducer(
                id=producer_id,
                name=disp_name,
                nominal_btu=raw_nominal if raw_nominal is not None else 100000.0,
                fuel_type=resolved_fuel,
                rated_afue=float(data.get("rated_afue", 0.83)),
            )

        if p_type == "steam_boiler":
            resolved_fuel = fuel_type
            if resolved_fuel is None:
                fuel_str = str(data.get("fuel_type", "natural_gas")).lower()
                if fuel_str in ("propane", "lp"):
                    resolved_fuel = FuelType.PROPANE
                elif fuel_str in ("oil", "fuel_oil", "oil_no2"):
                    resolved_fuel = FuelType.OIL
                else:
                    resolved_fuel = FuelType.NATURAL_GAS

            return SteamBoilerProducer(
                id=producer_id,
                name=disp_name,
                nominal_btu=raw_nominal if raw_nominal is not None else 100000.0,
                fuel_type=resolved_fuel,
                rated_afue=float(data.get("rated_afue", 0.81)),
            )

        if p_type == "furnace":
            resolved_fuel = fuel_type
            if resolved_fuel is None:
                fuel_str = str(data.get("fuel_type", "natural_gas")).lower()
                if fuel_str in ("propane", "lp"):
                    resolved_fuel = FuelType.PROPANE
                elif fuel_str in ("oil", "fuel_oil", "oil_no2"):
                    resolved_fuel = FuelType.OIL
                else:
                    resolved_fuel = FuelType.NATURAL_GAS

            return FurnaceProducer(
                id=producer_id,
                name=disp_name,
                nominal_btu=raw_nominal if raw_nominal is not None else 80000.0,
                fuel_type=resolved_fuel,
                rated_afue=float(data.get("rated_afue", 0.80)),
            )

        raise ValueError(f"Unknown producer_type: {p_type}")
