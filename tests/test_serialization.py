"""Unit tests for dataclass serialization, project_mapping, and model .to_dict() helpers."""

import unittest

from hvac_crossover.coordinator import DualFuelCoordinator
from hvac_crossover.models.delivery import HydronicEmitter, MiniSplitHead
from hvac_crossover.models.enums import BoilerResetMode, CondensingState, HvacMode, NetMeteringMode
from hvac_crossover.models.serialization import project_mapping, serialize_dataclass
from hvac_crossover.models.spaces import Space
from hvac_crossover.models.topology import SystemTopology
from tests.fixtures import make_cold_climate_hp, make_default_tariffs, make_mod_con_boiler


class TestSerializationAndModelDicts(unittest.TestCase):
    def test_serialize_dataclass_and_project_mapping(self):
        tariffs = make_default_tariffs(tou_peak_rate=0.45, tou_peak_start_hour=16, tou_peak_end_hour=21)
        d = tariffs.to_dict()
        self.assertEqual(d["elec_cost_per_kwh"], 0.25)
        self.assertEqual(d["net_metering_mode"], NetMeteringMode.ONE_TO_ONE.value)
        self.assertEqual(d["tou_peak_rate"], 0.45)

        projected = project_mapping(
            tariffs,
            {
                "electric_cost_per_kwh": "elec_cost_per_kwh",
                "gas_cents": ("gas_cost_per_therm", lambda v: round(v * 100)),
                "missing_with_default": ("nonexistent", 42),
            },
        )
        self.assertEqual(
            projected,
            {"electric_cost_per_kwh": 0.25, "gas_cents": 188, "missing_with_default": 42},
        )

        with self.assertRaises(TypeError):
            serialize_dataclass({"not": "a dataclass"})

    def test_plan_and_boiler_to_dict_helpers(self):
        odu = make_cold_climate_hp()
        boiler = make_mod_con_boiler(reset_mode=BoilerResetMode.DEMAND_RAMP, primary_flow_gpm=14.0)
        space = Space(
            id="living",
            name="Living",
            emitters=[
                MiniSplitHead(id="living_hp", producer_id=odu.id),
                HydronicEmitter(id="living_bb", producer_id=boiler.id, zone_id="z1"),
            ],
        )
        coord = DualFuelCoordinator(SystemTopology(producers=[odu, boiler], spaces=[space]))
        plan = coord.evaluate_conditions(
            outdoor_temp=20.0,
            tariffs=make_default_tariffs(),
            spaces={"living": {"current": 64.0, "heat_to": 68.0}},
        )

        # Diagnostics.odu_modes holds HvacMode enum members and serializes to strings
        self.assertIsInstance(plan.diagnostics.odu_modes[odu.id], HvacMode)
        summary = plan.diagnostics.to_summary_dict()
        self.assertEqual(
            set(summary.keys()),
            {
                "economic_crossover_temp",
                "system_phase",
                "outdoor_temp_unavailable",
                "odu_modes",
                "odu_load_fractions",
                "space_crossover_temps",
                "explanations",
            },
        )
        self.assertIsInstance(summary["system_phase"], str)

        boiler_dict = boiler.to_boiler_dict()
        self.assertEqual(boiler_dict["reset_mode"], BoilerResetMode.DEMAND_RAMP.value)
        self.assertEqual(boiler_dict["primary_flow_gpm"], 14.0)

        live_boiler = plan.producer_directives[boiler.id].to_live_boiler_dict()
        self.assertIn(live_boiler["condensing_state"], {c.value for c in CondensingState})
        self.assertTrue(live_boiler["is_active"])

        full_plan = plan.to_dict()
        self.assertIn("space_directives", full_plan)
        self.assertIn("producer_directives", full_plan)
        self.assertIn("diagnostics", full_plan)

    def test_tou_current_hour_propagates_through_coordinator_and_wraps_overnight(self):
        odu = make_cold_climate_hp()
        boiler = make_mod_con_boiler()
        space = Space(
            id="living",
            name="Living",
            emitters=[
                MiniSplitHead(id="living_hp", producer_id=odu.id),
                HydronicEmitter(id="living_bb", producer_id=boiler.id, zone_id="z1"),
            ],
        )
        coord = DualFuelCoordinator(SystemTopology(producers=[odu, boiler], spaces=[space]))

        # Cheap off-peak ($0.12/kWh) vs expensive peak ($0.65/kWh) from 16:00-21:00
        tou_tariffs = make_default_tariffs(
            elec_cost_per_kwh=0.12,
            gas_cost_per_therm=1.88,
            tou_peak_rate=0.65,
            tou_peak_start_hour=16,
            tou_peak_end_hour=21,
        )
        offpeak_plan = coord.evaluate_conditions(
            outdoor_temp=35.0,
            tariffs=tou_tariffs,
            spaces={"living": {"current": 66.0, "heat_to": 68.0}},
            current_hour=12,
        )
        peak_plan = coord.evaluate_conditions(
            outdoor_temp=35.0,
            tariffs=tou_tariffs,
            spaces={"living": {"current": 66.0, "heat_to": 68.0}},
            current_hour=18,
        )
        self.assertEqual(offpeak_plan.space_directives["living"].active_producer_id, odu.id)
        self.assertEqual(peak_plan.space_directives["living"].active_producer_id, boiler.id)

        # Overnight wrap-around TOU window: 22:00-06:00
        overnight_tariffs = make_default_tariffs(
            elec_cost_per_kwh=0.15,
            tou_peak_rate=0.45,
            tou_peak_start_hour=22,
            tou_peak_end_hour=6,
        )
        self.assertEqual(overnight_tariffs.marginal_electric_cost(current_hour=23), 0.45)
        self.assertEqual(overnight_tariffs.marginal_electric_cost(current_hour=2), 0.45)
        self.assertEqual(overnight_tariffs.marginal_electric_cost(current_hour=6), 0.15)
        self.assertEqual(overnight_tariffs.marginal_electric_cost(current_hour=14), 0.15)


if __name__ == "__main__":
    unittest.main()
