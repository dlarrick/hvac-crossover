"""Unit tests for ArbitratorEngine constraint solving and safety locks."""

import unittest

from hvac_crossover.config import CoordinatorConfig
from hvac_crossover.engines.arbitrator import ArbitratorEngine
from hvac_crossover.models.delivery import HydronicEmitter, MiniSplitHead
from hvac_crossover.models.enums import HvacMode, SharedBoilerRole
from hvac_crossover.models.producers import InverterHeatPumpProducer, ModulatingBoilerProducer
from hvac_crossover.models.spaces import ComfortRange, Space, SpaceCondition
from hvac_crossover.models.topology import SystemTopology


class TestArbitratorEngine(unittest.TestCase):
    def setUp(self):
        self.config = CoordinatorConfig()
        self.arbitrator = ArbitratorEngine(self.config)

        self.odu1 = InverterHeatPumpProducer(id="odu1", name="ODU 1", nominal_btu=30000)
        self.boiler = ModulatingBoilerProducer(id="boiler", name="Boiler", nominal_btu=150000)

        # Space 1: Loft on ODU1
        self.loft = Space(
            id="loft",
            name="Loft",
            emitters=[MiniSplitHead(id="loft_head", producer_id="odu1")],
            priority=5,
        )

        # Space 2: First Floor has head on ODU1 AND baseboard on boiler
        self.first_floor = Space(
            id="first_floor",
            name="First Floor",
            emitters=[
                MiniSplitHead(id="f1_head", producer_id="odu1"),
                HydronicEmitter(id="f1_baseboard", producer_id="boiler", zone_id="z1"),
            ],
            priority=8,
        )

        self.topology = SystemTopology(
            producers=[self.odu1, self.boiler],
            spaces=[self.loft, self.first_floor],
        )

    def test_odu_mode_conflict_diverts_heating_to_boiler(self):
        # Loft requests COOL, First Floor requests HEAT on same ODU
        requested_modes = {"loft": HvacMode.COOL, "first_floor": HvacMode.HEAT}
        conditions = {
            "loft": SpaceCondition(current_temp=74.0, comfort=ComfortRange(cool_to=70.0)),
            "first_floor": SpaceCondition(current_temp=65.0, comfort=ComfortRange(heat_to=68.0)),
        }

        resolved_modes, explanations = self.arbitrator.arbitrate_odu_modes(
            requested_space_modes=requested_modes,
            topology=self.topology,
            space_conditions=conditions,
        )

        # Both remain active: Loft gets COOL on ODU1, First Floor gets diverted to boiler
        self.assertEqual(resolved_modes["loft"], HvacMode.COOL)
        self.assertEqual(resolved_modes["first_floor"], HvacMode.HEAT)
        self.assertTrue(any("diverted heating to hydronic boiler" in exp for exp in explanations))

    def test_odu_mode_conflict_with_emitters_mild_deficit_avoids_boiler(self):
        # First Floor at 67°F vs 68°F (deficit 1.0°F < 3.0°F)
        requested_modes = {"loft": HvacMode.COOL, "first_floor": HvacMode.HEAT}
        conditions = {
            "loft": SpaceCondition(current_temp=74.0, comfort=ComfortRange(cool_to=70.0)),
            "first_floor": SpaceCondition(current_temp=67.0, comfort=ComfortRange(heat_to=68.0)),
        }
        candidate_emitters = {"loft": ["loft_head"], "first_floor": ["f1_head"]}
        requested_boiler = set()

        modes, emitters, boiler_zones, exp = self.arbitrator.arbitrate_odu_modes(
            requested_space_modes=requested_modes,
            topology=self.topology,
            space_conditions=conditions,
            candidate_emitters=candidate_emitters,
            requested_boiler_zones=requested_boiler,
        )

        # Loft gets COOL; First Floor paused without boiler fallback
        self.assertEqual(modes["loft"], HvacMode.COOL)
        self.assertEqual(emitters["loft"], ["loft_head"])
        self.assertEqual(modes["first_floor"], HvacMode.OFF)
        self.assertEqual(emitters["first_floor"], [])
        self.assertEqual(len(boiler_zones), 0)

    def test_odu_mode_conflict_with_emitters_deep_recovery_diverts(self):
        # First Floor at 64°F vs 68°F (deficit 4.0°F >= 3.0°F)
        requested_modes = {"loft": HvacMode.COOL, "first_floor": HvacMode.HEAT}
        conditions = {
            "loft": SpaceCondition(current_temp=74.0, comfort=ComfortRange(cool_to=70.0)),
            "first_floor": SpaceCondition(current_temp=64.0, comfort=ComfortRange(heat_to=68.0)),
        }
        candidate_emitters = {"loft": ["loft_head"], "first_floor": ["f1_head"]}
        requested_boiler = set()

        modes, emitters, boiler_zones, exp = self.arbitrator.arbitrate_odu_modes(
            requested_space_modes=requested_modes,
            topology=self.topology,
            space_conditions=conditions,
            candidate_emitters=candidate_emitters,
            requested_boiler_zones=requested_boiler,
        )

        # Loft gets COOL; First Floor diverted to boiler
        self.assertEqual(modes["loft"], HvacMode.COOL)
        self.assertEqual(emitters["first_floor"], ["f1_baseboard"])
        self.assertIn(("boiler", "z1"), boiler_zones)

    def test_vrf_heat_recovery_relaxes_mode_lock(self):
        vrf_odu = InverterHeatPumpProducer(
            id="odu1", name="VRF ODU", nominal_btu=30000, supports_simultaneous_heat_cool=True
        )
        vrf_topology = SystemTopology(producers=[vrf_odu, self.boiler], spaces=[self.loft, self.first_floor])

        requested_modes = {"loft": HvacMode.COOL, "first_floor": HvacMode.HEAT}
        conditions = {
            "loft": SpaceCondition(current_temp=74.0, comfort=ComfortRange(cool_to=70.0)),
            "first_floor": SpaceCondition(current_temp=65.0, comfort=ComfortRange(heat_to=68.0)),
        }

        resolved_modes, explanations = self.arbitrator.arbitrate_odu_modes(
            requested_space_modes=requested_modes,
            topology=vrf_topology,
            space_conditions=conditions,
        )
        self.assertEqual(resolved_modes["loft"], HvacMode.COOL)
        self.assertEqual(resolved_modes["first_floor"], HvacMode.HEAT)
        # Zero conflict explanations generated
        self.assertEqual(len(explanations), 0)

    def test_shared_boiler_zone_primary_secondary_arbitration(self):
        # Primary BR (Primary) and Guest Room (Secondary) share Z2
        primary = Space(
            id="p_br",
            name="Primary BR",
            emitters=[HydronicEmitter(id="p_base", producer_id="boiler", zone_id="z2")],
            shared_boiler_role=SharedBoilerRole.PRIMARY,
        )
        guest = Space(
            id="g_rm",
            name="Guest Room",
            emitters=[
                MiniSplitHead(id="g_head", producer_id="odu1"),
                HydronicEmitter(id="g_base", producer_id="boiler", zone_id="z2"),
            ],
            shared_boiler_role=SharedBoilerRole.SECONDARY,
        )
        shared_topology = SystemTopology(producers=[self.boiler, self.odu1], spaces=[primary, guest])

        # Case 1: Guest calls for heat, Primary is satisfied -> Zone call cancelled
        requested_zones = {("boiler", "z2")}
        conditions = {
            "p_br": SpaceCondition(current_temp=68.0, comfort=ComfortRange(heat_to=68.0)),
            "g_rm": SpaceCondition(current_temp=60.0, comfort=ComfortRange(heat_to=65.0)),
        }
        approved, vetoed = self.arbitrator.arbitrate_shared_boiler_zones(
            requested_boiler_zones=requested_zones,
            topology=shared_topology,
            space_conditions=conditions,
        )
        self.assertNotIn(("boiler", "z2"), approved)
        self.assertEqual(len(vetoed), 1)
        self.assertEqual(vetoed[0][0].id, "g_rm")
        self.assertEqual(vetoed[0][1], ("boiler", "z2"))

        # Case 2: Primary calls for heat -> Approved
        conditions_primary_calls = {
            "p_br": SpaceCondition(current_temp=64.0, comfort=ComfortRange(heat_to=68.0)),
            "g_rm": SpaceCondition(current_temp=60.0, comfort=ComfortRange(heat_to=65.0)),
        }
        approved2, vetoed2 = self.arbitrator.arbitrate_shared_boiler_zones(
            requested_boiler_zones={("boiler", "z2")},
            topology=shared_topology,
            space_conditions=conditions_primary_calls,
        )
        self.assertIn(("boiler", "z2"), approved2)
        self.assertEqual(len(vetoed2), 0)

    def test_odu_conflict_secondary_does_not_divert_on_unverified_primary_cold_soak(self):
        # PRIMARY reports 64°F from cold-soaked off thermistor with confidence range (64, 70) -> NOT verified calling
        primary = Space(
            id="p_br",
            name="Primary BR",
            emitters=[HydronicEmitter(id="p_base", producer_id="boiler", zone_id="z2")],
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            priority=5,
        )
        guest = Space(
            id="g_rm",
            name="Guest Room",
            emitters=[
                MiniSplitHead(id="g_head", producer_id="odu1"),
                HydronicEmitter(id="g_base", producer_id="boiler", zone_id="z2"),
            ],
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            priority=4,
        )
        loft = Space(
            id="loft",
            name="Loft",
            emitters=[MiniSplitHead(id="loft_head", producer_id="odu1")],
            priority=6,
        )
        topo = SystemTopology(producers=[self.odu1, self.boiler], spaces=[primary, guest, loft])
        modes, emitters, boiler_zones, _ = self.arbitrator.arbitrate_odu_modes(
            requested_space_modes={"loft": HvacMode.COOL, "g_rm": HvacMode.HEAT, "p_br": HvacMode.OFF},
            topology=topo,
            space_conditions={
                "loft": SpaceCondition(current_temp=75.0, comfort=ComfortRange(cool_to=70.0)),
                "g_rm": SpaceCondition(current_temp=63.0, comfort=ComfortRange(heat_to=68.0)),
                "p_br": SpaceCondition(
                    current_temp=64.0,
                    comfort=ComfortRange(heat_to=68.0),
                    temp_confidence_range=(64.0, 70.0),
                ),
            },
            candidate_emitters={"loft": ["loft_head"], "g_rm": ["g_head"], "p_br": []},
            requested_boiler_zones=set(),
        )
        # Guest Room cannot divert to shared zone z2 because PRIMARY is not verified calling
        self.assertNotIn(("boiler", "z2"), boiler_zones)
        self.assertEqual(modes["loft"], HvacMode.COOL)
        self.assertEqual(modes["g_rm"], HvacMode.OFF)
        self.assertEqual(emitters["g_rm"], [])


if __name__ == "__main__":
    unittest.main()
