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
        if isinstance(boiler, ModulatingBoilerProducer):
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
    ) -> float | None:
        """
        Finds the outdoor ambient temperature where a specific space's best heat pump
        emitter and best fuel-burning emitter have equal delivered $/MMBtu, accounting
        for space heat loss (load_btu), boiler short-cycling derates, emitter return
        water temperature estimates, and mini-split line-loss derates.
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

        def cost_diff(temp_f: float) -> float | None:
            load_btu = space.estimated_heat_loss_btu_per_hr(indoor_temp_f, temp_f)
            hp_cost = min(
                self.evaluate_delivery_unit_cost(
                    delivery_unit=e,
                    outdoor_temp_f=temp_f,
                    tariffs=tariffs,
                    topology=topology,
                    load_btu=load_btu,
                    telemetry=telemetry,
                    part_load=part_load,
                    safety_band_f=-1000.0,
                )[0]
                for e in hp_emitters
            )
            fuel_cost = min(
                self.evaluate_delivery_unit_cost(
                    delivery_unit=e,
                    outdoor_temp_f=temp_f,
                    tariffs=tariffs,
                    topology=topology,
                    load_btu=load_btu,
                    telemetry=telemetry,
                    part_load=part_load,
                )[0]
                for e in fuel_emitters
            )
            if hp_cost == float("inf") or fuel_cost == float("inf"):
                return None
            return hp_cost - fuel_cost

        low, high = temp_bounds
        diff_low = cost_diff(low)
        diff_high = cost_diff(high)
        if diff_low is None or diff_high is None:
            return None

        if diff_low <= 0.0:
            return low  # Heat pump is cheaper across the entire range
        if diff_high >= 0.0:
            return high  # Fuel emitter is cheaper across the entire range

        for _ in range(50):
            mid = (low + high) / 2.0
            diff_mid = cost_diff(mid)
            if diff_mid is None:
                return None
            if abs(diff_mid) < 0.01:
                return round(mid, 1)
            if diff_mid > 0.0:
                low = mid
            else:
                high = mid

        return round((low + high) / 2.0, 1)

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

            base_cop = producer.cop_at_load(
                outdoor_temp_f,
                load_fraction=load_fraction,
                part_load=part_load,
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
