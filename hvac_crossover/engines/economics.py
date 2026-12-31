"""Economics and thermodynamic crossover calculation engine."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..models.delivery import DeliveryUnit, HydronicEmitter, MiniSplitHead
from ..models.enums import FuelType
from ..models.producers import (
    InverterHeatPumpProducer,
    ModulatingBoilerProducer,
    Producer,
    extract_boiler_call_minutes,
    extract_odu_load_fraction,
)
from ..models.spaces import Space
from ..models.tariffs import MMBTU_PER_KWH, TariffSchedule
from ..models.topology import SystemTopology


def compute_space_hp_capacity_btu(
    space: Space,
    outdoor_temp_f: float,
    topology: SystemTopology,
    peer_spaces: Sequence[Space],
    *,
    safety_band_f: float | None = 0.0,
    flat_extrapolate_below_min: bool = False,
) -> float:
    """Estimate available heating capacity (BTU/hr) for mini-split heads in `space`.

    Accounts for outdoor-temperature derating and multi-head ODU capacity sharing
    across `peer_spaces` (which should include `space` itself).
    """
    odu_nom_totals: dict[str, float] = {}
    for peer in peer_spaces:
        for peer_em in peer.emitters:
            if isinstance(peer_em, MiniSplitHead):
                odu_nom_totals[peer_em.producer_id] = odu_nom_totals.get(peer_em.producer_id, 0.0) + max(
                    0.0, peer_em.nominal_btu
                )

    total_cap = 0.0
    for emitter in space.emitters:
        if not isinstance(emitter, MiniSplitHead):
            continue
        odu = topology.get_producer(emitter.producer_id)
        if not isinstance(odu, InverterHeatPumpProducer) or odu.offline:
            continue
        if safety_band_f is not None and not odu.is_within_envelope(outdoor_temp_f, safety_band_f):
            continue
        eval_temp = max(outdoor_temp_f, odu.min_operational_temp_f) if flat_extrapolate_below_min else outdoor_temp_f
        odu_cap = odu.max_capacity_at(eval_temp)
        if odu_cap <= 0.0:
            continue

        head_nom = max(0.0, emitter.nominal_btu)
        total_calling_nominal = odu_nom_totals.get(odu.id, head_nom)
        if total_calling_nominal > odu_cap and total_calling_nominal > 0.0:
            head_cap = head_nom * (odu_cap / total_calling_nominal)
        else:
            head_cap = min(head_nom, odu_cap)
        total_cap += max(0.0, head_cap)
    return total_cap


def compute_odu_load_fractions(
    topology: SystemTopology,
    heating_spaces: Sequence[Space],
    space_required_rates: Mapping[str, float],
    outdoor_temp_f: float,
    *,
    calling_space_ids: set[str] | None = None,
    peer_space_ids_by_odu: Mapping[str, set[str]] | None = None,
    target_odu_ids: set[str] | None = None,
    safety_band_f: float | None = None,
    flat_extrapolate_below_min: bool = False,
    active_emitter_ids_by_space: Mapping[str, set[str]] | None = None,
    round_digits: int | None = 3,
) -> dict[str, float]:
    """Compute per-ODU compressor load fractions (0.0 to 1.0) across heating spaces."""
    odu_load_fractions: dict[str, float] = {}

    for prod in topology.producers:
        if not isinstance(prod, InverterHeatPumpProducer) or prod.offline:
            continue
        if target_odu_ids is not None and prod.id not in target_odu_ids:
            continue
        if safety_band_f is not None and not prod.is_within_envelope(outdoor_temp_f, safety_band_f=safety_band_f):
            continue
        eval_temp = max(outdoor_temp_f, prod.min_operational_temp_f) if flat_extrapolate_below_min else outdoor_temp_f
        max_cap = prod.max_capacity_at(eval_temp)
        if max_cap <= 0.0:
            continue

        peer_filter = peer_space_ids_by_odu.get(prod.id) if peer_space_ids_by_odu is not None else None
        odu_spaces: list[Space] = []
        for space in heating_spaces:
            if peer_filter is not None and space.id not in peer_filter:
                continue
            allowed_ids = active_emitter_ids_by_space.get(space.id) if active_emitter_ids_by_space else None
            if any(
                isinstance(e, MiniSplitHead)
                and e.producer_id == prod.id
                and (allowed_ids is None or e.id in allowed_ids)
                for e in space.emitters
            ):
                odu_spaces.append(space)

        if not odu_spaces:
            continue

        if calling_space_ids is not None:
            calling_on_odu = [s for s in odu_spaces if s.id in calling_space_ids]
            peers = calling_on_odu if calling_on_odu else odu_spaces
        else:
            peers = odu_spaces

        odu_demand = 0.0
        for space in peers:
            allowed_ids = active_emitter_ids_by_space.get(space.id) if active_emitter_ids_by_space else None
            viable_heads: list[MiniSplitHead] = []
            for e in space.emitters:
                if not isinstance(e, MiniSplitHead):
                    continue
                if allowed_ids is not None and e.id not in allowed_ids:
                    continue
                head_odu = topology.get_producer(e.producer_id)
                if not isinstance(head_odu, InverterHeatPumpProducer) or head_odu.offline:
                    continue
                if safety_band_f is not None and not head_odu.is_within_envelope(
                    outdoor_temp_f, safety_band_f=safety_band_f
                ):
                    continue
                viable_heads.append(e)

            total_head_nom = sum(max(1.0, h.nominal_btu) for h in viable_heads)
            if total_head_nom <= 0.0:
                continue
            req_btu = space_required_rates.get(space.id, 0.0)
            for head in viable_heads:
                if head.producer_id == prod.id:
                    share = max(1.0, head.nominal_btu) / total_head_nom
                    odu_demand += min(req_btu * share, max(0.0, head.nominal_btu))

        lf = min(1.0, max(0.0, odu_demand / max_cap))
        odu_load_fractions[prod.id] = round(lf, round_digits) if round_digits is not None else lf

    return odu_load_fractions


@dataclass(frozen=True)
class _SpaceCrossoverContext:
    space: Space
    tariffs: TariffSchedule
    topology: SystemTopology
    hp_emitters: list[DeliveryUnit]
    fuel_emitters: list[DeliveryUnit]
    eval_spaces: list[Space]
    target_odu_ids: set[str]
    indoor_temp_f: float
    telemetry: dict[str, Any] | None
    part_load: bool
    pullup_btu: float
    space_pullups: dict[str, float] | None
    space_indoor_temps: dict[str, float] | None
    hp_peer_space_ids: set[str] | None
    odu_peer_space_ids_by_odu: dict[str, set[str]] | None
    boiler_coalition_spaces: dict[str, list[Space]] | None
    boiler_coalition_emitters: dict[str, list[HydronicEmitter]] | None
    boiler_room_temps_by_zone: dict[str, dict[str, float]] | None
    boiler_call_minutes: dict[str, float] | None
    use_dynamic_hp_load_fraction: bool

    def space_req_btu(self, sp: Space, temp_f: float) -> float:
        sp_indoor = (
            self.space_indoor_temps.get(sp.id, self.indoor_temp_f) if self.space_indoor_temps else self.indoor_temp_f
        )
        sp_pull = (
            self.space_pullups.get(sp.id, 0.0)
            if self.space_pullups is not None
            else (self.pullup_btu if sp.id == self.space.id else 0.0)
        )
        return sp.estimated_heat_loss_btu_per_hr(sp_indoor, temp_f) + max(0.0, sp_pull)


def _bisect_decreasing_root(
    fn: Callable[[float], float | None],
    low: float,
    high: float,
    *,
    tol: float,
) -> float | None:
    """Bisect a root of a decreasing function `fn` on `[low, high]` where `fn(low) > 0 >= fn(high)`."""
    lo, hi = low, high
    for _ in range(50):
        mid = (lo + hi) / 2.0
        val = fn(mid)
        if val is None:
            return None
        if abs(val) < tol:
            return round(mid, 1)
        if val > 0.0:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2.0, 1)


def _bracket_and_bisect_cost_diff(
    cost_diff: Callable[[float], float | None],
    low: float,
    high: float,
    scan_low: float,
) -> float | None:
    """Coarse-scan `[scan_low, high]` for the cold-to-mild sign flip and bisect to 0.1°F."""
    diff_scan_low = cost_diff(scan_low)
    if diff_scan_low is None:
        return None

    if diff_scan_low <= 0.0:
        if scan_low <= low:
            return low
        diff_low = cost_diff(low)
        if diff_low is None:
            return None
        if diff_low <= 0.0:
            return low
        return _bisect_decreasing_root(cost_diff, low, scan_low, tol=0.01)

    span = high - scan_low
    steps = max(16, int(span / 2.5)) if span > 0 else 1
    sample_temps = [scan_low + (span * i / steps) for i in range(1, steps)]
    if scan_low < 47.0 < high:
        sample_temps.append(47.0)
    sample_temps = sorted(set(sample_temps))
    sample_temps.append(high)

    bracket_low = scan_low
    bracket_high: float | None = None
    for sample_t in sample_temps:
        d = cost_diff(sample_t)
        if d is None:
            return None
        if d <= 0.0:
            bracket_high = sample_t
            break
        bracket_low = sample_t

    if bracket_high is None:
        return high
    return _bisect_decreasing_root(cost_diff, bracket_low, bracket_high, tol=0.01)


class EconomicsEngine:
    """
    Evaluates marginal energy costs, thermodynamic efficiency, and break-even crossover points.
    """

    def compute_crossover_cop(
        self,
        tariffs: TariffSchedule,
        boiler: Producer,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
    ) -> float:
        """
        Derives critical break-even COP where Cost_HP ($/MMBtu) == Cost_Boiler ($/MMBtu).
        COP* = (P_elec / MMBTU_PER_KWH) / (P_fuel_mmbtu_input / eta_boiler)
        """
        elec_cost = tariffs.marginal_electric_cost_from_telemetry(telemetry)
        if hasattr(boiler, "efficiency_at"):
            boiler_eff = boiler.efficiency_at(load_btu=load_btu)
        else:
            boiler_eff = getattr(boiler, "rated_afue", 0.81)

        fuel_type = getattr(boiler, "fuel_type", FuelType.NATURAL_GAS)
        fuel_input_cost = tariffs.fuel_cost_per_mmbtu_input(fuel_type)
        if fuel_input_cost <= 0.0:
            return float("inf") if elec_cost > 0.0 else 0.0
        return (elec_cost / MMBTU_PER_KWH) * boiler_eff / fuel_input_cost

    def compute_crossover_temperature(
        self,
        tariffs: TariffSchedule,
        odu: InverterHeatPumpProducer,
        boiler: Producer,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = True,
        temp_bounds: tuple[float, float] = (-15.0, 65.0),
    ) -> float | None:
        """
        Finds the outdoor ambient temperature where the ODU's COP equals the break-even COP*.
        """
        target_cop = self.compute_crossover_cop(tariffs, boiler, load_btu=load_btu, telemetry=telemetry)
        low, high = temp_bounds

        if odu.cop_at(low, part_load=part_load) >= target_cop:
            return low
        if odu.cop_at(high, part_load=part_load) <= target_cop:
            return high

        return _bisect_decreasing_root(
            lambda t: target_cop - odu.cop_at(t, part_load=part_load),
            low,
            high,
            tol=0.005,
        )

    def _space_cost_diff_at_temp(self, ctx: _SpaceCrossoverContext, temp_f: float) -> float | None:
        """Return `best_hp_cost - best_fuel_cost` ($/MMBtu) for `ctx.space` at `temp_f`."""
        load_btu = ctx.space_req_btu(ctx.space, temp_f)

        hp_tel = dict(ctx.telemetry) if ctx.telemetry else {}
        hp_tel.pop("odu_load_fractions", None)
        if ctx.part_load:
            space_reqs = {sp.id: ctx.space_req_btu(sp, temp_f) for sp in ctx.eval_spaces}
            hp_odu_lfs = compute_odu_load_fractions(
                topology=ctx.topology,
                heating_spaces=ctx.eval_spaces,
                space_required_rates=space_reqs,
                outdoor_temp_f=temp_f,
                peer_space_ids_by_odu=ctx.odu_peer_space_ids_by_odu,
                target_odu_ids=ctx.target_odu_ids,
                safety_band_f=None,
                flat_extrapolate_below_min=True,
                round_digits=None,
            )
            if hp_odu_lfs:
                hp_tel["odu_load_fractions"] = hp_odu_lfs

        if ctx.use_dynamic_hp_load_fraction and ctx.part_load:
            peer_ids = (
                (ctx.hp_peer_space_ids | {ctx.space.id})
                if ctx.hp_peer_space_ids is not None
                else {s.id for s in ctx.eval_spaces}
            )
            peer_spaces = [sp for sp in ctx.eval_spaces if sp.id in peer_ids]
            sp_hp_cap = compute_space_hp_capacity_btu(
                space=ctx.space,
                outdoor_temp_f=temp_f,
                topology=ctx.topology,
                peer_spaces=peer_spaces,
                safety_band_f=None,
                flat_extrapolate_below_min=True,
            )
            hp_lf = min(1.0, load_btu / sp_hp_cap) if sp_hp_cap > 0.0 else 1.0
        else:
            hp_lf = 0.35 if ctx.part_load else 1.0
        eval_load_btu = load_btu if ctx.part_load else None

        hp_unit_costs: list[tuple[float, float]] = []
        for e in ctx.hp_emitters:
            c_unit = self.evaluate_delivery_unit_cost(
                delivery_unit=e,
                outdoor_temp_f=temp_f,
                tariffs=ctx.tariffs,
                topology=ctx.topology,
                load_btu=eval_load_btu,
                telemetry=hp_tel,
                part_load=ctx.part_load,
                safety_band_f=-1000.0,
                load_fraction=hp_lf,
            )[0]
            if c_unit != float("inf"):
                hp_unit_costs.append((c_unit, max(1.0, getattr(e, "nominal_btu", 12000.0))))
        if not hp_unit_costs:
            hp_cost = float("inf")
        else:
            tot_w = sum(w for _, w in hp_unit_costs)
            hp_cost = sum(c * w for c, w in hp_unit_costs) / tot_w

        fuel_costs: list[float] = []
        for e in ctx.fuel_emitters:
            prod = ctx.topology.get_producer(e.producer_id)
            if (
                ctx.part_load
                and isinstance(e, HydronicEmitter)
                and isinstance(prod, ModulatingBoilerProducer)
                and ctx.boiler_coalition_spaces
                and e.producer_id in ctx.boiler_coalition_spaces
                and ctx.boiler_coalition_emitters
                and e.producer_id in ctx.boiler_coalition_emitters
            ):
                coal_spaces = ctx.boiler_coalition_spaces[e.producer_id]
                coal_emitters = ctx.boiler_coalition_emitters[e.producer_id]
                coal_rt = ctx.boiler_room_temps_by_zone.get(e.producer_id, {}) if ctx.boiler_room_temps_by_zone else {}
                call_mins = float(ctx.boiler_call_minutes.get(e.producer_id, 0.0)) if ctx.boiler_call_minutes else 0.0
                zone_loads: dict[str, float] = {}
                for sp in coal_spaces:
                    sp_req = ctx.space_req_btu(sp, temp_f)
                    for sp_em in sp.emitters:
                        if isinstance(sp_em, HydronicEmitter) and sp_em.producer_id == e.producer_id:
                            zone_loads[sp_em.zone_id] = zone_loads.get(sp_em.zone_id, 0.0) + sp_req
                            break
                coal_load = sum(zone_loads.values())
                b_state = prod.estimate_hydronic_state(
                    active_emitters=coal_emitters,
                    outdoor_temp_f=temp_f,
                    room_temps_by_zone=coal_rt,
                    call_minutes=call_mins,
                    load_btu=coal_load,
                    zone_loads_btu=zone_loads,
                )
                fuel_costs.append(prod.cost_per_mmbtu_at_efficiency(ctx.tariffs, b_state.efficiency))
                continue

            f_tel = dict(ctx.telemetry) if ctx.telemetry else {}
            if isinstance(e, HydronicEmitter):
                existing_rt = f_tel.get("room_temps_by_zone")
                rt_map = dict(existing_rt) if isinstance(existing_rt, dict) else {}
                rt_map.setdefault(e.zone_id, ctx.indoor_temp_f)
                f_tel["room_temps_by_zone"] = rt_map
                if ctx.boiler_call_minutes and e.producer_id in ctx.boiler_call_minutes:
                    f_tel["boiler_call_minutes"] = float(ctx.boiler_call_minutes[e.producer_id])
            fossil_load_btu = eval_load_btu
            if ctx.part_load and ctx.boiler_coalition_spaces and e.producer_id in ctx.boiler_coalition_spaces:
                coal_spaces = ctx.boiler_coalition_spaces[e.producer_id]
                fossil_load_btu = sum(ctx.space_req_btu(sp, temp_f) for sp in coal_spaces)
            fuel_costs.append(
                self.evaluate_delivery_unit_cost(
                    delivery_unit=e,
                    outdoor_temp_f=temp_f,
                    tariffs=ctx.tariffs,
                    topology=ctx.topology,
                    load_btu=fossil_load_btu,
                    telemetry=f_tel,
                    part_load=ctx.part_load,
                )[0]
            )
        fuel_cost = min(fuel_costs)
        if hp_cost == float("inf") or fuel_cost == float("inf"):
            return None
        return hp_cost - fuel_cost

    def compute_space_crossover_temperature(
        self,
        space: Space,
        tariffs: TariffSchedule,
        topology: SystemTopology,
        indoor_temp_f: float = 68.0,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = True,
        temp_bounds: tuple[float, float] = (-15.0, 65.0),
        *,
        pullup_btu: float = 0.0,
        space_pullups: dict[str, float] | None = None,
        space_indoor_temps: dict[str, float] | None = None,
        hp_peer_space_ids: set[str] | None = None,
        odu_peer_space_ids_by_odu: dict[str, set[str]] | None = None,
        boiler_coalition_spaces: dict[str, list[Space]] | None = None,
        boiler_coalition_emitters: dict[str, list[HydronicEmitter]] | None = None,
        boiler_room_temps_by_zone: dict[str, dict[str, float]] | None = None,
        boiler_call_minutes: dict[str, float] | None = None,
        use_dynamic_hp_load_fraction: bool = False,
    ) -> float | None:
        """
        Finds the outdoor ambient temperature where a specific space's best heat pump
        emitter and best fuel-burning emitter have equal delivered $/MMBtu.
        """
        hp_emitters: list[DeliveryUnit] = []
        fuel_emitters: list[DeliveryUnit] = []
        for emitter in space.emitters:
            producer = topology.get_producer(emitter.producer_id)
            if isinstance(producer, InverterHeatPumpProducer):
                hp_emitters.append(emitter)
            else:
                fuel_emitters.append(emitter)

        if not hp_emitters or not fuel_emitters:
            return None

        eval_spaces = list(topology.spaces)
        if all(s.id != space.id for s in eval_spaces):
            eval_spaces.append(space)

        ctx = _SpaceCrossoverContext(
            space=space,
            tariffs=tariffs,
            topology=topology,
            hp_emitters=hp_emitters,
            fuel_emitters=fuel_emitters,
            eval_spaces=eval_spaces,
            target_odu_ids={e.producer_id for e in hp_emitters},
            indoor_temp_f=indoor_temp_f,
            telemetry=telemetry,
            part_load=part_load,
            pullup_btu=pullup_btu,
            space_pullups=space_pullups,
            space_indoor_temps=space_indoor_temps,
            hp_peer_space_ids=hp_peer_space_ids,
            odu_peer_space_ids_by_odu=odu_peer_space_ids_by_odu,
            boiler_coalition_spaces=boiler_coalition_spaces,
            boiler_coalition_emitters=boiler_coalition_emitters,
            boiler_room_temps_by_zone=boiler_room_temps_by_zone,
            boiler_call_minutes=boiler_call_minutes,
            use_dynamic_hp_load_fraction=use_dynamic_hp_load_fraction,
        )

        low, high = temp_bounds
        hp_min_ops = [
            prod.min_operational_temp_f
            for e in hp_emitters
            if isinstance((prod := topology.get_producer(e.producer_id)), InverterHeatPumpProducer)
        ]
        scan_low = max(low, min(hp_min_ops)) if hp_min_ops else low
        if scan_low > high:
            scan_low = low

        return _bracket_and_bisect_cost_diff(
            lambda t: self._space_cost_diff_at_temp(ctx, t),
            low,
            high,
            scan_low,
        )

    def evaluate_delivery_unit_cost(
        self,
        delivery_unit: DeliveryUnit,
        outdoor_temp_f: float,
        tariffs: TariffSchedule,
        topology: SystemTopology,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = True,
        safety_band_f: float = 5.0,
        load_fraction: float | None = None,
    ) -> tuple[float, float]:
        """Returns (delivered_cost_per_mmbtu, effective_cop_or_efficiency) for a delivery unit."""
        producer = topology.get_producer(delivery_unit.producer_id)
        if producer is None or producer.offline:
            return float("inf"), 0.0

        if isinstance(producer, InverterHeatPumpProducer):
            if not producer.is_within_envelope(outdoor_temp_f, safety_band_f=safety_band_f):
                return float("inf"), 0.0

            odu_lf = extract_odu_load_fraction(telemetry, producer.id)
            base_cop = producer.cop_at_load(
                outdoor_temp_f,
                load_fraction=load_fraction,
                part_load=part_load,
                odu_load_fraction=odu_lf,
            )
            eff_cop = (
                delivery_unit.effective_cop(base_cop, outdoor_temp_f)
                if isinstance(delivery_unit, MiniSplitHead)
                else base_cop
            )
            elec_rate = tariffs.marginal_electric_cost_from_telemetry(telemetry)
            cost_mmbtu = elec_rate / (eff_cop * MMBTU_PER_KWH) if eff_cop > 0 else float("inf")
            return cost_mmbtu, eff_cop

        if isinstance(producer, ModulatingBoilerProducer):
            active_ems = telemetry.get("active_emitters") if telemetry else None
            if active_ems is None and isinstance(delivery_unit, HydronicEmitter):
                active_ems = [delivery_unit]
            if active_ems:
                call_mins = extract_boiler_call_minutes(telemetry, producer.id)
                room_temps = telemetry.get("room_temps_by_zone") if telemetry else None
                zone_loads = telemetry.get("zone_loads_btu") if telemetry else None
                state = producer.estimate_hydronic_state(
                    active_emitters=active_ems,
                    outdoor_temp_f=outdoor_temp_f,
                    room_temps_by_zone=room_temps if isinstance(room_temps, dict) else None,
                    call_minutes=call_mins,
                    load_btu=load_btu,
                    zone_loads_btu=zone_loads if isinstance(zone_loads, dict) else None,
                )
                eff = state.efficiency
            else:
                eff = producer.efficiency_at(load_btu=load_btu)
            return producer.cost_per_mmbtu_at_efficiency(tariffs, eff), eff

        eff = (
            producer.efficiency_at(load_btu=load_btu)
            if hasattr(producer, "efficiency_at")
            else getattr(producer, "rated_afue", 0.81)
        )
        cost_mmbtu = producer.delivered_cost_per_mmbtu(
            outdoor_temp_f=outdoor_temp_f,
            tariffs=tariffs,
            load_btu=load_btu,
            telemetry=telemetry,
            part_load=part_load,
        )
        return cost_mmbtu, eff

    def rank_space_emitters_by_cost(
        self,
        space: Space,
        outdoor_temp_f: float,
        tariffs: TariffSchedule,
        topology: SystemTopology,
        load_btu: float | None = None,
        telemetry: dict[str, Any] | None = None,
        part_load: bool = True,
        safety_band_f: float = 5.0,
        load_fraction: float | None = None,
    ) -> list[tuple[DeliveryUnit, float, float]]:
        """Ranks all delivery units in a space from lowest to highest cost per delivered MMBtu."""
        ranked = [
            (
                d,
                *self.evaluate_delivery_unit_cost(
                    delivery_unit=d,
                    outdoor_temp_f=outdoor_temp_f,
                    tariffs=tariffs,
                    topology=topology,
                    load_btu=load_btu,
                    telemetry=telemetry,
                    part_load=part_load,
                    safety_band_f=safety_band_f,
                    load_fraction=load_fraction,
                ),
            )
            for d in space.emitters
        ]
        ranked.sort(key=lambda x: x[1])
        return ranked
