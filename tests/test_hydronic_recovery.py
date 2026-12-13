"""Unit tests for demand-ramp boiler physics, hybrid zones, load-dependent COP,
multi-zone boiler coalition interdependence, capacity shortfall, and rapid recovery.
"""

import unittest

from hvac_crossover import (
    BoilerResetMode,
    CondensingState,
    DualFuelCoordinator,
    EmitterType,
    FuelType,
    HydronicElement,
    HydronicEmitter,
    InverterHeatPumpProducer,
    MiniSplitHead,
    ModulatingBoilerProducer,
    RecoveryMode,
    SharedBoilerRole,
    Space,
    SystemTopology,
    TariffSchedule,
)


def _victorian_boiler() -> ModulatingBoilerProducer:
    return ModulatingBoilerProducer(
        id="alta150",
        name="Burnham Alta 150",
        nominal_btu=150000.0,
        fuel_type=FuelType.NATURAL_GAS,
        rated_afue=0.95,
        turndown_ratio=7.5,
        primary_flow_gpm=14.0,
        reset_mode=BoilerResetMode.DEMAND_RAMP,
        demand_ramp_base_temp_f=135.0,
        demand_ramp_rate_f_per_min=0.5,  # 10°F per 20 min continuous rate
        demand_ramp_max_temp_f=180.0,
    )


def _first_floor_emitter() -> HydronicEmitter:
    return HydronicEmitter(
        id="f1_hydronic",
        producer_id="alta150",
        zone_id="z1",
        emitter_type=EmitterType.FIN_TUBE_BASEBOARD,
        design_gpm=4.2,
        elements=(
            HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=31.0),
            HydronicElement(
                emitter_type=EmitterType.KICKSPACE,
                rated_btu_at_180f=12045.0,
                fan_speed_factor=0.85,
                aquastat_cutin_f=110.0,
            ),
            HydronicElement(
                emitter_type=EmitterType.KICKSPACE,
                rated_btu_at_180f=8840.0,
                fan_speed_factor=0.85,
                aquastat_cutin_f=110.0,
            ),
        ),
    )


def _fintube_zone_emitter(em_id: str, zone_id: str, gpm: float = 3.5) -> HydronicEmitter:
    return HydronicEmitter(
        id=em_id,
        producer_id="alta150",
        zone_id=zone_id,
        emitter_type=EmitterType.FIN_TUBE_BASEBOARD,
        design_gpm=gpm,
        elements=(HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=46.0),),
    )


class TestHydronicPhysicsAndDemandRamp(unittest.TestCase):
    def test_continuous_demand_ramp_rate(self):
        boiler = _victorian_boiler()
        z1 = _first_floor_emitter()

        self.assertAlmostEqual(boiler.estimate_supply_temperature([z1], call_minutes=0.0), 135.0, places=2)
        self.assertAlmostEqual(boiler.estimate_supply_temperature([z1], call_minutes=10.0), 140.0, places=2)
        self.assertAlmostEqual(boiler.estimate_supply_temperature([z1], call_minutes=20.0), 145.0, places=2)
        self.assertAlmostEqual(boiler.estimate_supply_temperature([z1], call_minutes=35.0), 152.5, places=2)
        self.assertAlmostEqual(boiler.estimate_supply_temperature([z1], call_minutes=90.0), 180.0, places=2)
        self.assertAlmostEqual(boiler.estimate_supply_temperature([z1], call_minutes=150.0), 180.0, places=2)

    def test_fintube_room_temp_sensitivity_and_kickspace_aquastat(self):
        z2 = _fintube_zone_emitter("z2_bb", "z2", gpm=3.3)
        q_68, dt_68 = z2.estimate_output_and_delta_t(135.0, room_temp_f=68.0)
        q_60, dt_60 = z2.estimate_output_and_delta_t(135.0, room_temp_f=60.0)
        # 8°F colder room increases fin-tube output by ~17-19% at 135°F supply
        ratio = q_60 / q_68
        self.assertGreater(ratio, 1.15)
        self.assertLess(ratio, 1.22)
        self.assertGreater(dt_60, dt_68)

        # Kickspace aquastat cuts blower off below 110°F
        ks = HydronicElement(
            emitter_type=EmitterType.KICKSPACE,
            rated_btu_at_180f=12045.0,
            fan_speed_factor=0.85,
            aquastat_cutin_f=110.0,
        )
        self.assertEqual(ks.output_btu_per_hr(105.0, room_temp_f=68.0), 0.0)
        self.assertGreater(ks.output_btu_per_hr(135.0, room_temp_f=68.0), 5000.0)

    def test_hybrid_first_floor_vs_pure_fintube_short_cycling(self):
        boiler = _victorian_boiler()
        z1 = _first_floor_emitter()
        z2 = _fintube_zone_emitter("z2_bb", "z2", gpm=3.3)
        z3 = _fintube_zone_emitter("z3_bb", "z3", gpm=4.0)

        # 1st floor alone at 145°F / 68°F (or 135°F / 60°F setback) clears Alta 150 min-fire -> modulating
        s1_rec = boiler.estimate_hydronic_state([z1], room_temps_by_zone={"z1": 60.0}, call_minutes=0.0)
        self.assertFalse(s1_rec.short_cycling)
        self.assertGreater(s1_rec.total_output_btu, 18500.0)
        self.assertGreater(s1_rec.return_temp_f, 130.0)
        self.assertEqual(s1_rec.condensing_state, CondensingState.DRY)

        s1_145 = boiler.estimate_hydronic_state([z1], room_temps_by_zone={"z1": 68.0}, call_minutes=20.0)
        self.assertFalse(s1_145.short_cycling)
        self.assertGreater(s1_145.total_output_btu, 19500.0)

        # 2nd floor alone (46 ft fin-tube) at 135°F / 68°F is below min-fire -> short-cycling
        s2 = boiler.estimate_hydronic_state([z2], room_temps_by_zone={"z2": 68.0}, call_minutes=0.0)
        self.assertTrue(s2.short_cycling)
        self.assertLess(s2.efficiency, s1_rec.efficiency)

        # All 3 zones calling simultaneously at 60°F setback: lower bypass, lower return temp, no short-cycling
        s_all = boiler.estimate_hydronic_state(
            [z1, z2, z3],
            room_temps_by_zone={"z1": 60.0, "z2": 60.0, "z3": 60.0},
            call_minutes=0.0,
        )
        self.assertFalse(s_all.short_cycling)
        self.assertLess(s_all.bypass_ratio, s1_rec.bypass_ratio)
        self.assertLess(s_all.return_temp_f, s1_rec.return_temp_f)
        self.assertEqual(s_all.condensing_state, CondensingState.MARGINAL)

        # After 30 minutes of continuous call (150°F supply), return rises cleanly into DRY
        s_ramped = boiler.estimate_hydronic_state(
            [z1, z2, z3],
            room_temps_by_zone={"z1": 60.0, "z2": 60.0, "z3": 60.0},
            call_minutes=30.0,
        )
        self.assertAlmostEqual(s_ramped.supply_temp_f, 150.0, places=1)
        self.assertEqual(s_ramped.condensing_state, CondensingState.DRY)

    def test_reverse_bypass_when_secondary_flow_exceeds_primary(self):
        boiler = ModulatingBoilerProducer(
            id="b_low_prim",
            name="Small Primary Boiler",
            nominal_btu=120000.0,
            primary_flow_gpm=6.0,
            reset_mode=BoilerResetMode.DEMAND_RAMP,
            demand_ramp_base_temp_f=140.0,
        )
        z1 = _fintube_zone_emitter("z1", "z1", gpm=4.0)
        z2 = _fintube_zone_emitter("z2", "z2", gpm=4.0)
        st = boiler.estimate_hydronic_state([z1, z2], room_temps_by_zone={"z1": 65.0, "z2": 65.0})
        self.assertEqual(st.bypass_ratio, 0.0)
        self.assertLess(st.return_temp_f, st.supply_temp_f)
        self.assertGreater(st.return_temp_f, 65.0)

    def test_reverse_bypass_caps_boiler_max_output_and_zero_gpm_safe(self):
        # Small 30k boiler with high-flow zones exceeding primary flow must cap output at boiler max
        small_boiler = ModulatingBoilerProducer(
            id="b_small",
            name="Small Boiler",
            nominal_btu=30000.0,
            rated_afue=0.95,
            primary_flow_gpm=6.0,
            reset_mode=BoilerResetMode.DEMAND_RAMP,
            demand_ramp_base_temp_f=180.0,
        )
        z1 = _fintube_zone_emitter("z1", "z1", gpm=4.0)
        z2 = _fintube_zone_emitter("z2", "z2", gpm=4.0)
        z3 = _fintube_zone_emitter("z3", "z3", gpm=4.0)
        st = small_boiler.estimate_hydronic_state([z1, z2, z3], room_temps_by_zone={"z1": 60.0, "z2": 60.0, "z3": 60.0})
        self.assertLessEqual(st.total_output_btu, 30000.0 * 0.95 + 0.1)
        self.assertAlmostEqual(
            st.return_temp_f,
            180.0 - st.total_output_btu / (500.0 * 6.0),
            places=2,
        )

        # Zero design_gpm must not raise ZeroDivisionError
        zero_flow = HydronicEmitter(
            id="z_zero",
            producer_id="b_small",
            zone_id="z0",
            design_gpm=0.0,
            elements=(HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=20.0),),
        )
        st_zero = small_boiler.estimate_hydronic_state([zero_flow], room_temps_by_zone={"z0": 65.0})
        self.assertGreater(st_zero.total_output_btu, 0.0)


class TestLoadDependentRecoveryCoalitionAndSupplementation(unittest.TestCase):
    def setUp(self):
        self.odu1 = InverterHeatPumpProducer(
            id="odu1",
            name="Mitsubishi 30k",
            nominal_btu=30000.0,
            cop_curve_full_load={47.0: 3.30, 17.0: 2.00, 5.0: 1.95, -13.0: 1.75},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.748},
            min_operational_temp_f=-13.0,
        )
        self.odu2 = InverterHeatPumpProducer(
            id="odu2",
            name="Mitsubishi 20k",
            nominal_btu=20000.0,
            cop_curve_full_load={47.0: 3.11, 17.0: 1.94, 5.0: 2.00, -13.0: 2.15},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.76, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.873},
            min_operational_temp_f=-13.0,
        )
        self.boiler = _victorian_boiler()
        self.first_floor = Space(
            id="first_floor",
            name="First Floor",
            floor_area_sqft=900.0,
            ceiling_height_ft=9.5,
            envelope_score=4.0,
            thermal_mass=3,
            load_factor=1.35,
            priority=8,
            emitters=[
                MiniSplitHead(id="f1_primary", producer_id="odu1", nominal_btu=15000.0),
                MiniSplitHead(id="f1_cassette", producer_id="odu2", nominal_btu=12000.0),
                _first_floor_emitter(),
            ],
        )
        self.primary_br = Space(
            id="primary_br",
            name="Primary BR",
            floor_area_sqft=250.0,
            envelope_score=4.0,
            thermal_mass=3,
            priority=10,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                MiniSplitHead(id="master_head", producer_id="odu1", nominal_btu=6000.0),
                _fintube_zone_emitter("master_bb", "z2", gpm=3.3),
            ],
        )
        self.guest_room = Space(
            id="guest_room",
            name="Guest Room",
            floor_area_sqft=200.0,
            envelope_score=4.0,
            thermal_mass=3,
            priority=5,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                MiniSplitHead(id="guest_head", producer_id="odu2", nominal_btu=6000.0),
                _fintube_zone_emitter("guest_bb", "z2", gpm=3.3),
            ],
        )
        self.loft = Space(
            id="loft",
            name="Loft",
            floor_area_sqft=400.0,
            envelope_score=4.0,
            thermal_mass=3,
            priority=6,
            emitters=[
                MiniSplitHead(id="loft_head", producer_id="odu1", nominal_btu=12000.0),
                _fintube_zone_emitter("loft_bb", "z3", gpm=4.0),
            ],
        )
        self.topology = SystemTopology(
            producers=[self.odu1, self.odu2, self.boiler],
            spaces=[self.first_floor, self.primary_br, self.guest_room, self.loft],
        )
        self.coordinator = DualFuelCoordinator(self.topology)
        self.tariffs = TariffSchedule(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88)

    def test_load_dependent_cop_shifts_recovery_without_hardcoded_temp_rule(self):
        # At 40°F: plateau (small deficit) -> low HP load fraction -> part_load COP -> HP wins
        plateau = self.coordinator.evaluate_conditions(
            outdoor_temp=40.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 67.5, "heat_to": 68.0}},
        )
        self.assertEqual(
            plateau.space_directives["first_floor"].active_delivery_unit_ids,
            ["f1_primary", "f1_cassette"],
        )
        self.assertLess(plateau.diagnostics.space_hp_load_fractions["first_floor"], 0.45)

        # At 40°F: 6°F setback recovery -> high HP load fraction -> full_load COP -> boiler wins economically
        recovery = self.coordinator.evaluate_conditions(
            outdoor_temp=40.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 62.0, "heat_to": 68.0}},
        )
        self.assertEqual(recovery.space_directives["first_floor"].active_delivery_unit_ids, ["f1_hydronic"])
        self.assertGreater(recovery.diagnostics.space_hp_load_fractions["first_floor"], 0.70)

        # Same 40°F + 6°F deficit, but cheap electricity ($0.14/kWh): HP wins even at full load!
        # Proves the old hardcoded (deficit >= 3.0°F and outdoor_temp < 45°F) heuristic is gone.
        cheap_elec = TariffSchedule(elec_cost_per_kwh=0.14, gas_cost_per_therm=1.88)
        recovery_cheap = self.coordinator.evaluate_conditions(
            outdoor_temp=40.0,
            tariffs=cheap_elec,
            spaces={"first_floor": {"current": 62.0, "heat_to": 68.0}},
        )
        self.assertEqual(
            recovery_cheap.space_directives["first_floor"].active_delivery_unit_ids,
            ["f1_primary", "f1_cassette"],
        )

    def test_multizone_boiler_coalition_tips_balance(self):
        # Construct two pure fin-tube zones (z2, z3) at 31°F where solo short-cycling (~82-84%)
        # loses to part-load HP (~3.3 COP), but calling together clears Alta min-fire (~87%)
        # and tips both zones onto the boiler!
        z2_space = Space(
            id="s2",
            name="Zone 2",
            floor_area_sqft=400.0,
            envelope_score=4.0,
            thermal_mass=3,
            emitters=[
                MiniSplitHead(id="h2", producer_id="odu1", nominal_btu=15000.0),
                _fintube_zone_emitter("b2", "z2", gpm=3.5),
            ],
        )
        z3_space = Space(
            id="s3",
            name="Zone 3",
            floor_area_sqft=400.0,
            envelope_score=4.0,
            thermal_mass=3,
            emitters=[
                MiniSplitHead(id="h3", producer_id="odu2", nominal_btu=15000.0),
                _fintube_zone_emitter("b3", "z3", gpm=4.0),
            ],
        )
        topo = SystemTopology(producers=[self.odu1, self.odu2, self.boiler], spaces=[z2_space, z3_space])
        coord = DualFuelCoordinator(topo)

        # Solo call on s2 at 31°F (mild 1.5°F deficit): boiler short-cycles -> HP wins
        solo_plan = coord.evaluate_conditions(
            outdoor_temp=31.0,
            tariffs=self.tariffs,
            spaces={
                "s2": {"current": 66.5, "heat_to": 68.0},
                "s3": {"current": 70.0, "heat_to": 68.0},
            },
        )
        self.assertEqual(solo_plan.space_directives["s2"].active_delivery_unit_ids, ["h2"])

        # Both s2 and s3 calling simultaneously at 31°F: coalition clears min-fire -> BOTH tip to boiler!
        joint_plan = coord.evaluate_conditions(
            outdoor_temp=31.0,
            tariffs=self.tariffs,
            spaces={
                "s2": {"current": 66.5, "heat_to": 68.0},
                "s3": {"current": 66.5, "heat_to": 68.0},
            },
        )
        self.assertEqual(joint_plan.space_directives["s2"].active_delivery_unit_ids, ["b2"])
        self.assertEqual(joint_plan.space_directives["s3"].active_delivery_unit_ids, ["b3"])
        self.assertEqual(sorted(joint_plan.producer_directives["alta150"].active_zones), ["z2", "z3"])

    def test_true_capacity_shortfall_engages_supplementation_only_when_stalled(self):
        # At 0°F when all spaces are calling (sharing ODU1 -> First Floor HP cap ~24.2k < 24.4k load),
        # and boiler starts at 135°F (~19.5k output < 24.4k load): neither source alone can sustain
        # First Floor -> automatic multi-source supplementation!
        cold_plan = self.coordinator.evaluate_conditions(
            outdoor_temp=0.0,
            tariffs=self.tariffs,
            spaces={
                "first_floor": {"current": 62.0, "heat_to": 68.0},
                "primary_br": {"current": 62.0, "heat_to": 68.0},
                "loft": {"current": 62.0, "heat_to": 68.0},
            },
            boiler_call_minutes={"alta150": 0.0},
        )
        ff_dir = cold_plan.space_directives["first_floor"]
        self.assertTrue(ff_dir.supplemental_active)
        self.assertIn("f1_hydronic", ff_dir.active_delivery_unit_ids)
        self.assertIn("f1_primary", ff_dir.active_delivery_unit_ids)
        self.assertIn("f1_cassette", ff_dir.active_delivery_unit_ids)

        # Once boiler has ramped for 60 minutes (165°F -> ~28.5k output > 24.4k load, rise ~1.9°F/hr),
        # boiler alone makes solid progress -> no automatic supplementation needed!
        ramped_plan = self.coordinator.evaluate_conditions(
            outdoor_temp=0.0,
            tariffs=self.tariffs,
            spaces={
                "first_floor": {"current": 62.0, "heat_to": 68.0},
                "primary_br": {"current": 62.0, "heat_to": 68.0},
                "loft": {"current": 62.0, "heat_to": 68.0},
            },
            boiler_call_minutes={"alta150": 60.0},
        )
        ff_ramped = ramped_plan.space_directives["first_floor"]
        self.assertFalse(ff_ramped.supplemental_active)
        self.assertEqual(ff_ramped.active_delivery_unit_ids, ["f1_hydronic"])

    def test_rapid_all_sources_comfort_lever_and_safety_blast_shields(self):
        # At 40°F with a 2°F deficit, HP alone is cheaper and plenty capable,
        # but explicit RAPID_ALL_SOURCES engages BOTH HP heads and boiler!
        rapid_plan = self.coordinator.evaluate_conditions(
            outdoor_temp=40.0,
            tariffs=self.tariffs,
            spaces={
                "first_floor": {
                    "current": 66.0,
                    "heat_to": 68.0,
                    "recovery_mode": RecoveryMode.RAPID_ALL_SOURCES,
                }
            },
        )
        ff_dir = rapid_plan.space_directives["first_floor"]
        self.assertTrue(ff_dir.supplemental_active)
        self.assertEqual(ff_dir.recovery_mode, RecoveryMode.RAPID_ALL_SOURCES)
        self.assertIn("f1_hydronic", ff_dir.active_delivery_unit_ids)
        self.assertIn("f1_primary", ff_dir.active_delivery_unit_ids)
        self.assertIn("f1_cassette", ff_dir.active_delivery_unit_ids)

        # When space is already satisfied (68.0 vs 68.0), RAPID_ALL_SOURCES does not fire supplemental heat
        satisfied_plan = self.coordinator.evaluate_conditions(
            outdoor_temp=40.0,
            tariffs=self.tariffs,
            spaces={
                "first_floor": {
                    "current": 68.0,
                    "heat_to": 68.0,
                    "recovery_mode": RecoveryMode.RAPID_ALL_SOURCES,
                }
            },
        )
        self.assertFalse(satisfied_plan.space_directives["first_floor"].supplemental_active)

        # Blast shield 1: Low-ambient HP lockout still blocks HP heads even under RAPID_ALL_SOURCES
        lockout_plan = self.coordinator.evaluate_conditions(
            outdoor_temp=-10.0,  # below -13 + 5 = -8°F cutoff
            tariffs=self.tariffs,
            spaces={
                "first_floor": {
                    "current": 62.0,
                    "heat_to": 68.0,
                    "recovery_mode": RecoveryMode.RAPID_ALL_SOURCES,
                }
            },
        )
        self.assertEqual(lockout_plan.space_directives["first_floor"].active_delivery_unit_ids, ["f1_hydronic"])
        self.assertFalse(lockout_plan.space_directives["first_floor"].supplemental_active)

        # Blast shield 2: Shared boiler zone secondary cannot open z2 when Primary BR is satisfied
        shared_plan = self.coordinator.evaluate_conditions(
            outdoor_temp=40.0,
            tariffs=self.tariffs,
            spaces={
                "primary_br": {"current": 68.0, "heat_to": 68.0},
                "guest_room": {
                    "current": 63.0,
                    "heat_to": 68.0,
                    "recovery_mode": RecoveryMode.RAPID_ALL_SOURCES,
                },
            },
        )
        self.assertNotIn("z2", shared_plan.producer_directives["alta150"].active_zones)
        self.assertEqual(shared_plan.space_directives["guest_room"].active_delivery_unit_ids, ["guest_head"])
        self.assertFalse(shared_plan.space_directives["guest_room"].supplemental_active)

    def test_shared_zone_elements_not_double_counted_and_enum_diagnostics(self):
        # Even when BOTH primary_br and guest_room call z2 simultaneously (both having 46 ft
        # attached in this test fixture), z2's output must NOT double to 92 ft!
        solo_primary = self.coordinator.evaluate_conditions(
            outdoor_temp=20.0,
            tariffs=self.tariffs,
            spaces={
                "primary_br": {"current": 62.0, "heat_to": 68.0},
                "guest_room": {"current": 62.0, "heat_to": 60.0},
            },
        )
        both_calling = self.coordinator.evaluate_conditions(
            outdoor_temp=20.0,
            tariffs=self.tariffs,
            spaces={
                "primary_br": {"current": 62.0, "heat_to": 68.0},
                "guest_room": {"current": 62.0, "heat_to": 68.0},
            },
        )
        # Same physical 46 ft z2 loop at identical room temps -> identical boiler output (~12.4k, not ~25k!)
        self.assertAlmostEqual(
            solo_primary.producer_directives["alta150"].estimated_load_btu,
            both_calling.producer_directives["alta150"].estimated_load_btu,
            places=1,
        )
        self.assertLess(both_calling.producer_directives["alta150"].estimated_load_btu, 15000.0)
        # Verify CondensingState enum is preserved in Diagnostics
        self.assertIsInstance(both_calling.diagnostics.boiler_condensing_states["alta150"], CondensingState)

    def test_coalition_pruning_cascades_from_primary_to_secondary(self):
        # At 31°F:
        # - p_z2 (PRIMARY on z2) has a high-COP HP (4.5) -> beats even 2-zone coalition -> pruned pass 1.
        # - s_z2 (SECONDARY on z2) has heavy deficit -> full-load HP loses to boiler -> wants z2.
        # - loft_z3 (z3) has part-load COP ~3.34 -> loses to 2-zone coalition (COP* ~3.40),
        #   but beats solo z3 short-cycling (COP* ~3.22)!
        # Without cascade pruning, s_z2 would keep phantom z2 flow in the coalition and falsely
        # drag loft_z3 onto the boiler; with cascade pruning, s_z2 drops with p_z2 so loft_z3 stays on HP.
        high_cop_odu = InverterHeatPumpProducer(
            id="odu_high",
            name="Ultra High COP HP",
            nominal_btu=18000.0,
            cop_curve_full_load={47.0: 4.5, 17.0: 4.0},
            cop_curve_part_load={47.0: 5.0, 17.0: 4.2},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0},
            min_operational_temp_f=-13.0,
        )
        primary = Space(
            id="p_z2",
            name="Primary Z2",
            floor_area_sqft=250.0,
            envelope_score=5.0,
            thermal_mass=3,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                MiniSplitHead(id="p_hp", producer_id="odu_high", nominal_btu=15000.0),
                _fintube_zone_emitter("p_bb", "z2", gpm=3.3),
            ],
        )
        secondary = Space(
            id="s_z2",
            name="Secondary Z2",
            floor_area_sqft=300.0,
            envelope_score=4.0,
            thermal_mass=3,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                MiniSplitHead(id="s_hp", producer_id="odu1", nominal_btu=6000.0),
                HydronicEmitter(id="s_bb", producer_id="alta150", zone_id="z2", design_gpm=3.3),
            ],
        )
        loft = Space(
            id="loft_z3",
            name="Loft Z3",
            floor_area_sqft=400.0,
            envelope_score=4.0,
            thermal_mass=3,
            emitters=[
                MiniSplitHead(id="l_hp", producer_id="odu2", nominal_btu=15000.0),
                _fintube_zone_emitter("l_bb", "z3", gpm=4.0),
            ],
        )
        topo = SystemTopology(
            producers=[high_cop_odu, self.odu1, self.odu2, self.boiler],
            spaces=[primary, secondary, loft],
        )
        coord = DualFuelCoordinator(topo)

        plan = coord.evaluate_conditions(
            outdoor_temp=31.0,
            tariffs=self.tariffs,
            spaces={
                "p_z2": {"current": 67.5, "heat_to": 68.0},  # high COP HP -> pruned from coalition
                "s_z2": {"current": 62.0, "heat_to": 68.0},  # wants z2, must cascade-prune!
                "loft_z3": {"current": 66.5, "heat_to": 68.0},  # solo short-cycles -> must stay on HP
            },
        )
        self.assertEqual(plan.space_directives["p_z2"].active_delivery_unit_ids, ["p_hp"])
        self.assertEqual(plan.space_directives["s_z2"].active_delivery_unit_ids, ["s_hp"])
        self.assertEqual(plan.space_directives["loft_z3"].active_delivery_unit_ids, ["l_hp"])
        self.assertEqual(plan.producer_directives["alta150"].active_zones, [])

    def test_secondary_hp_shortfall_forces_calling_primary_boiler_only(self):
        # Secondary space has tiny 2k HP head that cannot hold setpoint at 38°F (Q_loss > 2k),
        # while Primary space prefers HP economically at 38°F.
        # Because Primary is calling, Primary must switch to z2 BOILER-ONLY (no dual-producer HP!)
        # so z2 stays open to serve Secondary without premature thermostat shutoff.
        primary = Space(
            id="p_z2",
            name="Primary Z2",
            floor_area_sqft=250.0,
            envelope_score=5.0,
            thermal_mass=3,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                MiniSplitHead(id="p_hp", producer_id="odu1", nominal_btu=12000.0),
                _fintube_zone_emitter("p_bb", "z2", gpm=3.3),
            ],
        )
        secondary = Space(
            id="s_z2",
            name="Secondary Z2",
            floor_area_sqft=500.0,
            envelope_score=3.0,
            thermal_mass=3,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                MiniSplitHead(id="s_hp", producer_id="odu2", nominal_btu=2000.0),
                HydronicEmitter(id="s_bb", producer_id="alta150", zone_id="z2", design_gpm=3.3),
            ],
        )
        topo = SystemTopology(producers=[self.odu1, self.odu2, self.boiler], spaces=[primary, secondary])
        coord = DualFuelCoordinator(topo)

        # Case 1: Primary is actively calling -> forced boiler-only on z2 (not HP, not supplemental)
        plan_calling = coord.evaluate_conditions(
            outdoor_temp=38.0,
            tariffs=self.tariffs,
            spaces={
                "p_z2": {"current": 67.5, "heat_to": 68.0},
                "s_z2": {"current": 65.0, "heat_to": 68.0},
            },
        )
        self.assertEqual(plan_calling.space_directives["p_z2"].active_delivery_unit_ids, ["p_bb"])
        self.assertFalse(plan_calling.space_directives["p_z2"].supplemental_active)
        self.assertIn("z2", plan_calling.producer_directives["alta150"].active_zones)

        # Case 2: Primary is already satisfied -> z2 stays off, Secondary stays on HP
        # without emitting a bogus boiler-switch message
        plan_satisfied = coord.evaluate_conditions(
            outdoor_temp=38.0,
            tariffs=self.tariffs,
            spaces={
                "p_z2": {"current": 70.0, "heat_to": 68.0},
                "s_z2": {"current": 65.0, "heat_to": 68.0},
            },
        )
        self.assertEqual(plan_satisfied.producer_directives["alta150"].active_zones, [])
        self.assertEqual(plan_satisfied.space_directives["s_z2"].active_delivery_unit_ids, ["s_hp"])
        self.assertFalse(
            any("switched to higher-capacity alternative" in e for e in plan_satisfied.diagnostics.explanations)
        )


if __name__ == "__main__":
    unittest.main()
