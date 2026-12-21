"""Economics and thermodynamic crossover calculation engine."""

from typing import Any

from ..models.delivery import DeliveryUnit, HydronicEmitter, MiniSplitHead
from ..models.enums import FuelType
from ..models.producers import InverterHeatPumpProducer, ModulatingBoilerProducer, Producer
from ..models.spaces import Space
from ..models.tariffs import TariffSchedule
from ..models.topology import SystemTopology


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
        COP* = (100,000 / 3,412.14) * eta_boiler * (P_elec / P_gas)
        For propane: COP* = (91,500 / 3,412.14) * eta_boiler * (P_elec / P_propane_gal)
        """
        elec_cost = tariffs.marginal_electric_cost(
            telemetry.get("solar_export_watts", 0.0) if telemetry else 0.0,
            rate_override=telemetry.get("elec_rate_override") if telemetry else None,
        )
        if hasattr(boiler, "efficiency_at"):
            boiler_eff = boiler.efficiency_at(load_btu=load_btu)
        else:
            boiler_eff = getattr(boiler, "rated_afue", 0.81)

        fuel_type = getattr(boiler, "fuel_type", FuelType.NATURAL_GAS)
        if fuel_type == FuelType.PROPANE and tariffs.propane_cost_per_gal > 0:
            # 1 gal propane = 91,500 BTU
            return (91500.0 / 3412.1416) * boiler_eff * (elec_cost / tariffs.propane_cost_per_gal)

        if fuel_type == FuelType.OIL and tariffs.oil_cost_per_gal > 0:
            # 1 gal #2 fuel oil = 138,500 BTU
            return (138500.0 / 3412.1416) * boiler_eff * (elec_cost / tariffs.oil_cost_per_gal)

        # Natural gas (1 therm = 100,000 BTU)
        return (100000.0 / 3412.1416) * boiler_eff * (elec_cost / tariffs.gas_cost_per_therm)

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
        Uses bisection search over temp_bounds.
        """
        target_cop = self.compute_crossover_cop(tariffs, boiler, load_btu=load_btu, telemetry=telemetry)
        low, high = temp_bounds

        if odu.cop_at(low, part_load=part_load) >= target_cop:
            return low  # Heat pump is cheaper across the entire range
        if odu.cop_at(high, part_load=part_load) <= target_cop:
            return high  # Boiler is cheaper across the entire range

        for _ in range(50):
            mid = (low + high) / 2.0
            cop_mid = odu.cop_at(mid, part_load=part_load)
            if abs(cop_mid - target_cop) < 0.005:
                return round(mid, 1)
            if cop_mid < target_cop:
                low = mid
            else:
                high = mid

        return round((low + high) / 2.0, 1)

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
        emitter and best fuel-burning emitter have equal delivered $/MMBtu, accounting
        for space heat loss (load_btu), boiler short-cycling derates, emitter return
        water temperature estimates, and mini-split line-loss derates.

        When live-context parameters (`pullup_btu`, `boiler_coalition_spaces`,
        `odu_peer_space_ids_by_odu`, `use_dynamic_hp_load_fraction`) are supplied by
        the coordinator, computes the *actual instantaneous* crossover temperature
        under current pull-up load, boiler coalition, and ODU load-sharing conditions.
        """
        hp_emitters: list[DeliveryUnit] = []
        fuel_emitters: list[DeliveryUnit] = []
        for emitter in space.emitters:
            producer = topology.get_producer(emitter.producer_id)
            if producer is None:
                continue
            if isinstance(producer, InverterHeatPumpProducer):
                hp_emitters.append(emitter)
            else:
                fuel_emitters.append(emitter)

        if not hp_emitters or not fuel_emitters:
            return None

        target_odu_ids = {e.producer_id for e in hp_emitters}
        eval_spaces = list(topology.spaces)
        if all(s.id != space.id for s in eval_spaces):
            eval_spaces.append(space)

        def _space_req_btu(sp: Space, temp_f: float) -> float:
            sp_indoor = space_indoor_temps.get(sp.id, indoor_temp_f) if space_indoor_temps else indoor_temp_f
            sp_pull = (
                space_pullups.get(sp.id, 0.0)
                if space_pullups is not None
                else (pullup_btu if sp.id == space.id else 0.0)
            )
            return sp.estimated_heat_loss_btu_per_hr(sp_indoor, temp_f) + max(0.0, sp_pull)

        def _space_hp_cap_btu(temp_f: float) -> float:
            peer_ids = (
                (hp_peer_space_ids | {space.id}) if hp_peer_space_ids is not None else {s.id for s in eval_spaces}
            )
            odu_nom_totals: dict[str, float] = {}
            for sp in eval_spaces:
                if sp.id not in peer_ids:
                    continue
                for em in sp.emitters:
                    if isinstance(em, MiniSplitHead) and em.producer_id in target_odu_ids:
                        odu_nom_totals[em.producer_id] = odu_nom_totals.get(em.producer_id, 0.0) + max(
                            0.0, em.nominal_btu
                        )
            total_cap = 0.0
            for em in hp_emitters:
                prod = topology.get_producer(em.producer_id)
                if not isinstance(prod, InverterHeatPumpProducer):
                    continue
                odu_cap = prod.max_capacity_at(max(temp_f, prod.min_operational_temp_f))
                head_nom = max(0.0, getattr(em, "nominal_btu", 12000.0))
                odu_tot = odu_nom_totals.get(em.producer_id, head_nom)
                if odu_tot > 0.0:
                    total_cap += min(head_nom, odu_cap * (head_nom / odu_tot))
            return total_cap

        def cost_diff(temp_f: float) -> float | None:
            load_btu = _space_req_btu(space, temp_f)

            hp_tel = dict(telemetry) if telemetry else {}
            hp_tel.pop("odu_load_fractions", None)
            if part_load:
                # Build per-ODU load fractions across peer spaces sharing each multi-head ODU.
                odu_loads_btu: dict[str, float] = {oid: 0.0 for oid in target_odu_ids}
                for oid in target_odu_ids:
                    peer_set = odu_peer_space_ids_by_odu.get(oid) if odu_peer_space_ids_by_odu is not None else None
                    for sp in eval_spaces:
                        if peer_set is not None and sp.id not in peer_set:
                            continue
                        sp_hps = [
                            em
                            for em in sp.emitters
                            if isinstance(topology.get_producer(em.producer_id), InverterHeatPumpProducer)
                        ]
                        if not sp_hps or not any(em.producer_id == oid for em in sp_hps):
                            continue
                        sp_load = _space_req_btu(sp, temp_f)
                        tot_nom = sum(max(1.0, getattr(em, "nominal_btu", 12000.0)) for em in sp_hps)
                        for em in sp_hps:
                            if em.producer_id != oid:
                                continue
                            head_nom = max(1.0, getattr(em, "nominal_btu", 12000.0))
                            head_load = min(sp_load * (head_nom / tot_nom), head_nom)
                            odu_loads_btu[oid] += head_load

                hp_odu_lfs: dict[str, float] = {}
                for oid, total_odu_load in odu_loads_btu.items():
                    prod = topology.get_producer(oid)
                    if isinstance(prod, InverterHeatPumpProducer):
                        # Flat-extrapolate capacity below min_operational_temp_f to match COP flat-extrapolation
                        odu_cap = prod.max_capacity_at(max(temp_f, prod.min_operational_temp_f))
                        if odu_cap > 0:
                            hp_odu_lfs[oid] = min(1.0, total_odu_load / odu_cap)
                if hp_odu_lfs:
                    hp_tel["odu_load_fractions"] = hp_odu_lfs

            if use_dynamic_hp_load_fraction and part_load:
                sp_hp_cap = _space_hp_cap_btu(temp_f)
                hp_lf = min(1.0, load_btu / sp_hp_cap) if sp_hp_cap > 0.0 else 1.0
            else:
                hp_lf = 0.35 if part_load else 1.0
            eval_load_btu = load_btu if part_load else None

            hp_cost = min(
                self.evaluate_delivery_unit_cost(
                    delivery_unit=e,
                    outdoor_temp_f=temp_f,
                    tariffs=tariffs,
                    topology=topology,
                    load_btu=eval_load_btu,
                    telemetry=hp_tel,
                    part_load=part_load,
                    safety_band_f=-1000.0,
                    load_fraction=hp_lf,
                )[0]
                for e in hp_emitters
            )

            fuel_costs: list[float] = []
            for e in fuel_emitters:
                prod = topology.get_producer(e.producer_id)
                if (
                    part_load
                    and isinstance(e, HydronicEmitter)
                    and isinstance(prod, ModulatingBoilerProducer)
                    and boiler_coalition_spaces
                    and e.producer_id in boiler_coalition_spaces
                    and boiler_coalition_emitters
                    and e.producer_id in boiler_coalition_emitters
                ):
                    coal_spaces = boiler_coalition_spaces[e.producer_id]
                    coal_emitters = boiler_coalition_emitters[e.producer_id]
                    coal_rt = boiler_room_temps_by_zone.get(e.producer_id, {}) if boiler_room_temps_by_zone else {}
                    call_mins = float(boiler_call_minutes.get(e.producer_id, 0.0)) if boiler_call_minutes else 0.0
                    coal_load = sum(_space_req_btu(sp, temp_f) for sp in coal_spaces)
                    b_state = prod.estimate_hydronic_state(
                        active_emitters=coal_emitters,
                        outdoor_temp_f=temp_f,
                        room_temps_by_zone=coal_rt,
                        call_minutes=call_mins,
                        load_btu=coal_load,
                    )
                    fuel_costs.append(prod.cost_per_mmbtu_at_efficiency(tariffs, b_state.efficiency))
                    continue

                f_tel = dict(telemetry) if telemetry else {}
                if isinstance(e, HydronicEmitter):
                    existing_rt = f_tel.get("room_temps_by_zone")
                    rt_map = dict(existing_rt) if isinstance(existing_rt, dict) else {}
                    rt_map.setdefault(e.zone_id, indoor_temp_f)
                    f_tel["room_temps_by_zone"] = rt_map
                    if boiler_call_minutes and e.producer_id in boiler_call_minutes:
                        f_tel["boiler_call_minutes"] = float(boiler_call_minutes[e.producer_id])
                fuel_costs.append(
                    self.evaluate_delivery_unit_cost(
                        delivery_unit=e,
                        outdoor_temp_f=temp_f,
                        tariffs=tariffs,
                        topology=topology,
                        load_btu=eval_load_btu,
                        telemetry=f_tel,
                        part_load=part_load,
                    )[0]
                )
            fuel_cost = min(fuel_costs)
            if hp_cost == float("inf") or fuel_cost == float("inf"):
                return None
            return hp_cost - fuel_cost

        low, high = temp_bounds
        hp_min_ops = [
            prod.min_operational_temp_f
            for e in hp_emitters
            if isinstance((prod := topology.get_producer(e.producer_id)), InverterHeatPumpProducer)
        ]
        scan_low = max(low, min(hp_min_ops)) if hp_min_ops else low
        if scan_low > high:
            scan_low = low

        diff_scan_low = cost_diff(scan_low)
        if diff_scan_low is None:
            return None

        if diff_scan_low <= 0.0:
            # Heat pump already wins at its coldest operational temp; check below scan_low if applicable.
            if scan_low <= low:
                return low
            diff_low = cost_diff(low)
            if diff_low is None:
                return None
            if diff_low <= 0.0:
                return low  # Heat pump is cheaper across the entire range
            bracket_low, bracket_high = low, scan_low
        else:
            # Coarse bracket scan across [scan_low, high] for the cold-to-mild sign transition
            # (cost_diff > 0 -> <= 0) so non-monotonic low-load curves cannot falsely abort to `high`.
            span = high - scan_low
            steps = max(16, int(span / 2.5)) if span > 0 else 1
            sample_temps: list[float] = [scan_low + (span * i / steps) for i in range(1, steps)]
            if scan_low < 47.0 < high:
                sample_temps.append(47.0)
            sample_temps = sorted(set(sample_temps))
            sample_temps.append(high)

            bracket_low = scan_low
            bracket_high_opt: float | None = None
            for sample_t in sample_temps:
                d = cost_diff(sample_t)
                if d is None:
                    return None
                if d <= 0.0:
                    bracket_high_opt = sample_t
                    break
                bracket_low = sample_t

            if bracket_high_opt is None:
                return high  # Fuel emitter is cheaper across the entire operational range
            bracket_high = bracket_high_opt

        lo, hi = bracket_low, bracket_high
        for _ in range(50):
            mid = (lo + hi) / 2.0
            diff_mid = cost_diff(mid)
            if diff_mid is None:
                return None
            if abs(diff_mid) < 0.01:
                return round(mid, 1)
            if diff_mid > 0.0:
                lo = mid
            else:
                hi = mid

        return round((lo + hi) / 2.0, 1)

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
        """
        Returns (delivered_cost_per_mmbtu, effective_cop_or_efficiency) for a delivery unit.
        """
        producer = topology.get_producer(delivery_unit.producer_id)

        if isinstance(producer, InverterHeatPumpProducer):
            if not producer.is_within_envelope(outdoor_temp_f, safety_band_f=safety_band_f):
                return float("inf"), 0.0

            odu_lf: float | None = None
            if telemetry:
                raw_odu_lfs = telemetry.get("odu_load_fractions")
                if isinstance(raw_odu_lfs, dict) and producer.id in raw_odu_lfs:
                    odu_lf = float(raw_odu_lfs[producer.id])

            base_cop = producer.cop_at_load(
                outdoor_temp_f,
                load_fraction=load_fraction,
                part_load=part_load,
                odu_load_fraction=odu_lf,
            )
            if isinstance(delivery_unit, MiniSplitHead):
                eff_cop = delivery_unit.effective_cop(base_cop, outdoor_temp_f)
            else:
                eff_cop = base_cop

            elec_rate = tariffs.marginal_electric_cost(
                telemetry.get("solar_export_watts", 0.0) if telemetry else 0.0,
                rate_override=telemetry.get("elec_rate_override") if telemetry else None,
            )
            cost_mmbtu = elec_rate / (eff_cop * 0.0034121416) if eff_cop > 0 else float("inf")
            return cost_mmbtu, eff_cop

        elif isinstance(producer, ModulatingBoilerProducer):
            calc_telemetry = dict(telemetry) if telemetry else {}
            active_ems = calc_telemetry.get("active_emitters")
            if active_ems is None and isinstance(delivery_unit, HydronicEmitter):
                active_ems = [delivery_unit]
            if active_ems:
                call_mins = 0.0
                raw_calls = calc_telemetry.get("boiler_call_minutes")
                if isinstance(raw_calls, dict):
                    call_mins = float(raw_calls.get(producer.id, 0.0))
                elif isinstance(raw_calls, int | float):
                    call_mins = float(raw_calls)
                room_temps = calc_telemetry.get("room_temps_by_zone")
                state = producer.estimate_hydronic_state(
                    active_emitters=active_ems,
                    outdoor_temp_f=outdoor_temp_f,
                    room_temps_by_zone=room_temps if isinstance(room_temps, dict) else None,
                    call_minutes=call_mins,
                    load_btu=load_btu,
                )
                eff = state.efficiency
            else:
                eff = producer.efficiency_at(load_btu=load_btu)

            cost_mmbtu = producer.cost_per_mmbtu_at_efficiency(tariffs, eff)
            return cost_mmbtu, eff

        else:
            if hasattr(producer, "efficiency_at"):
                eff = producer.efficiency_at(load_btu=load_btu)
            else:
                eff = getattr(producer, "rated_afue", 0.81)
            if hasattr(producer, "delivered_cost_per_mmbtu"):
                cost_mmbtu = producer.delivered_cost_per_mmbtu(
                    outdoor_temp_f=outdoor_temp_f,
                    tariffs=tariffs,
                    load_btu=load_btu,
                    telemetry=telemetry,
                    part_load=part_load,
                )
            else:
                cost_mmbtu = tariffs.gas_cost_per_therm / (eff * 0.100)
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
        """
        Ranks all delivery units in a space from lowest cost to highest cost per delivered MMBtu.
        Returns list of (delivery_unit, cost_per_mmbtu, efficiency_or_cop).
        """
        ranked = []
        for d in space.emitters:
            cost, eff = self.evaluate_delivery_unit_cost(
                delivery_unit=d,
                outdoor_temp_f=outdoor_temp_f,
                tariffs=tariffs,
                topology=topology,
                load_btu=load_btu,
                telemetry=telemetry,
                part_load=part_load,
                safety_band_f=safety_band_f,
                load_fraction=load_fraction,
            )
            ranked.append((d, cost, eff))

        ranked.sort(key=lambda x: x[1])
        return ranked
