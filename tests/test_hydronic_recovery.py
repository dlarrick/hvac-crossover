"""Unit tests for demand-ramp boiler physics, hybrid zones, load-dependent COP,
multi-zone boiler coalition interdependence, capacity shortfall, and rapid recovery.
"""

import unittest

from hvac_crossover import (
    BoilerResetMode,
    CondensingState,
    CoordinatorConfig,
    DualFuelCoordinator,
    EmitterType,
    FuelType,
    HvacAction,
    HvacMode,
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

        # Solo call on s2 at 31.0°F (mild 1.5°F deficit): boiler short-cycles -> HP wins
        solo_plan = coord.evaluate_conditions(
            outdoor_temp=31.0,
            tariffs=self.tariffs,
            spaces={
                "s2": {"current": 66.5, "heat_to": 68.0},
                "s3": {"current": 70.0, "heat_to": 68.0},
            },
        )
        self.assertEqual(solo_plan.space_directives["s2"].active_delivery_unit_ids, ["h2"])

        # Both s2 and s3 calling at 31.0°F: staggered overlap lifts E[Q_open|fire] & union duty -> BOTH tip to boiler!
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
            outdoor_temp=34.0,
            tariffs=self.tariffs,
            spaces={
                "p_z2": {"current": 64.0, "heat_to": 68.0},  # high-COP HP saves more than s_z2 boiler gain -> H
                "s_z2": {"current": 67.5, "heat_to": 68.0},  # wants z2, must cascade off z2 when p_z2 picks HP!
                "loft_z3": {"current": 66.5, "heat_to": 68.0},  # solo short-cycles -> must stay on HP
            },
        )
        self.assertEqual(plan.space_directives["p_z2"].active_delivery_unit_ids, ["p_hp"])
        self.assertEqual(plan.space_directives["s_z2"].active_delivery_unit_ids, ["s_hp"])
        self.assertEqual(plan.space_directives["loft_z3"].active_delivery_unit_ids, ["l_hp"])
        self.assertEqual(plan.producer_directives["alta150"].active_zones, [])

        # Conversely, when s_z2 carries a heavy recovery load whose boiler savings exceed p_z2's
        # small HP advantage, joint whole-house optimization dispatches z2+z3 on boiler (cheaper total $/hr).
        plan_joint = coord.evaluate_conditions(
            outdoor_temp=31.0,
            tariffs=self.tariffs,
            spaces={
                "p_z2": {"current": 67.5, "heat_to": 68.0},
                "s_z2": {"current": 62.0, "heat_to": 68.0},
                "loft_z3": {"current": 66.5, "heat_to": 68.0},
            },
        )
        self.assertEqual(plan_joint.space_directives["p_z2"].active_delivery_unit_ids, ["p_bb"])
        self.assertEqual(plan_joint.space_directives["s_z2"].active_delivery_unit_ids, ["s_bb"])
        self.assertEqual(plan_joint.space_directives["loft_z3"].active_delivery_unit_ids, ["l_bb"])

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

    def test_symmetric_low_load_short_cycling_and_mild_weather_guardrail(self):
        # 1. Inverter HP mild-weather Carnot extension above 47°F + low-load short-cycling derate
        self.assertAlmostEqual(self.odu1.cop_at(47.0, part_load=True), 4.00, places=2)
        cop_sweet = self.odu1.cop_at_load(52.0, load_fraction=0.25, odu_load_fraction=0.25)
        cop_cycling = self.odu1.cop_at_load(52.0, load_fraction=0.08, odu_load_fraction=0.06)
        self.assertGreater(cop_sweet, 4.00)
        self.assertAlmostEqual(cop_sweet, self.odu1.cop_at(52.0, part_load=True), places=3)
        self.assertLess(cop_cycling, cop_sweet)
        self.assertGreater(cop_cycling, 2.75)

        # Whole-ODU load above min_modulation prevents false cycling penalty on a small head
        cop_shared_odu = self.odu1.cop_at_load(52.0, load_fraction=0.10, odu_load_fraction=0.28)
        self.assertAlmostEqual(cop_shared_odu, cop_sweet, places=2)

        # 2. Boiler symmetric low hourly duty-cycle cyclic loss when hourly load << output
        z1 = _first_floor_emitter()
        st_steady = self.boiler.estimate_hydronic_state([z1], room_temps_by_zone={"z1": 68.0}, load_btu=18000.0)
        st_mild = self.boiler.estimate_hydronic_state([z1], room_temps_by_zone={"z1": 68.0}, load_btu=2000.0)
        self.assertTrue(st_mild.short_cycling)
        self.assertLess(st_mild.efficiency, st_steady.efficiency)

        # 3. Mild-weather guardrail: at 46°F, 52°F, and 60°F, heat pumps MUST beat boiler
        #    (symmetric boiler duty-cycle loss prevents mild afternoons from flipping to gas)
        for mild_temp in (46.0, 52.0, 60.0):
            plan = self.coordinator.evaluate_conditions(
                outdoor_temp=mild_temp,
                tariffs=self.tariffs,
                spaces={"first_floor": {"current": 67.6, "heat_to": 68.0}},
            )
            self.assertEqual(
                plan.space_directives["first_floor"].active_delivery_unit_ids,
                ["f1_primary", "f1_cassette"],
                f"Expected heat pump dispatch at mild outdoor temp {mild_temp}°F",
            )
            self.assertIn("odu1", plan.diagnostics.odu_load_fractions)
            self.assertLess(plan.diagnostics.odu_load_fractions["odu1"], 0.25)

    def test_h1_zero_load_duty_cycle_penalty_and_deadband_mild_weather(self):
        # load_btu == 0.0 must still apply boiler duty-cycle penalty (not silently skip it)
        z1 = _first_floor_emitter()
        st_steady = self.boiler.estimate_hydronic_state([z1], room_temps_by_zone={"z1": 68.0}, load_btu=18000.0)
        st_zero = self.boiler.estimate_hydronic_state([z1], room_temps_by_zone={"z1": 68.0}, load_btu=0.0)
        self.assertTrue(st_zero.short_cycling)
        self.assertLess(st_zero.efficiency, st_steady.efficiency)

        # At 66°F outdoor deadband (q_loss == 0 for every room), ALL 4 rooms must stay on HP
        plan = self.coordinator.evaluate_conditions(
            outdoor_temp=66.0,
            tariffs=self.tariffs,
            spaces={
                "first_floor": {"current": 68.0, "heat_to": 68.0},
                "primary_br": {"current": 68.0, "heat_to": 68.0},
                "guest_room": {"current": 68.0, "heat_to": 68.0},
                "loft": {"current": 68.0, "heat_to": 68.0},
            },
        )
        self.assertEqual(plan.producer_directives["alta150"].active_zones, [])
        for sid in ("first_floor", "primary_br", "guest_room", "loft"):
            self.assertFalse(
                any("bb" in eid or "hydronic" in eid for eid in plan.space_directives[sid].active_delivery_unit_ids),
                f"Space {sid} unexpectedly flipped to boiler at 66°F deadband",
            )

    def test_h2_cop_at_load_continuity_and_edge_cases(self):
        # Continuous across high_lf = 0.350 -> 0.351 when odu_load_fraction = 0.10 (no upward cliff)
        cop_350 = self.odu1.cop_at_load(47.0, load_fraction=0.350, odu_load_fraction=0.10)
        cop_351 = self.odu1.cop_at_load(47.0, load_fraction=0.351, odu_load_fraction=0.10)
        self.assertLessEqual(cop_351, cop_350)
        self.assertAlmostEqual(cop_350, cop_351, places=2)

        # Custom min_modulation_ratio > 0.35 still applies cycling penalty inside (0.35, min_mod)
        high_min_odu = InverterHeatPumpProducer(
            id="high_min",
            name="High Min Mod",
            nominal_btu=30000.0,
            cop_curve_full_load={47.0: 3.0},
            cop_curve_part_load={47.0: 4.0},
            min_modulation_ratio=0.50,
            cycling_degradation_factor=0.30,
        )
        cop_50 = high_min_odu.cop_at_load(47.0, load_fraction=0.50, odu_load_fraction=0.50)
        cop_40 = high_min_odu.cop_at_load(47.0, load_fraction=0.40, odu_load_fraction=0.40)
        # Without cycling penalty, cop_40 (closer to part-load) would be higher than cop_50;
        # with cycling penalty at 0.40/0.50 = 0.80 PLR, cycling derate reduces it below pure blended COP.
        blended_40 = 4.0 - ((0.40 - 0.35) / 0.50) * (4.0 - 3.0)
        self.assertLess(cop_40, blended_40)
        self.assertGreater(cop_50, 0.0)

        # Empty COP curve returns 0.0 (never 1.0)
        empty_odu = InverterHeatPumpProducer(id="empty", name="Empty", nominal_btu=24000.0)
        self.assertEqual(empty_odu.cop_at_load(47.0, load_fraction=0.05, odu_load_fraction=0.05), 0.0)

        # Sub-1.0 base_cop is preserved (never inflated to 1.0), and negative load_fraction is clamped to 0.0
        sub1_odu = InverterHeatPumpProducer(
            id="sub1",
            name="Sub1",
            nominal_btu=24000.0,
            cop_curve_full_load={-20.0: 0.85},
            cop_curve_part_load={-20.0: 0.85},
        )
        cop_sub1 = sub1_odu.cop_at_load(-20.0, load_fraction=-0.5, odu_load_fraction=-0.5)
        self.assertLessEqual(cop_sub1, 0.85)
        self.assertGreater(cop_sub1, 0.0)
        self.assertAlmostEqual(
            cop_sub1,
            sub1_odu.cop_at_load(-20.0, load_fraction=0.0, odu_load_fraction=0.0),
            places=6,
        )

    def test_h3_high_mass_demand_ramp_boiler_no_false_shortfall_deadlock(self):
        # First Floor at m=5, load_factor=1.35 (~9,973 BTU/°F capacitance):
        # At 15°F and 20°F with call_minutes=0 (135°F cold-start), boiler's max-ramped 180°F
        # capacity easily clears min_progress_rate, so coordinator MUST NOT falsely switch to HP!
        heavy_f1 = Space(
            id="first_floor",
            name="First Floor",
            floor_area_sqft=900.0,
            ceiling_height_ft=9.5,
            envelope_score=4.0,
            thermal_mass=5,
            load_factor=1.35,
            priority=8,
            emitters=[
                MiniSplitHead(id="f1_primary", producer_id="odu1", nominal_btu=15000.0),
                MiniSplitHead(id="f1_cassette", producer_id="odu2", nominal_btu=12000.0),
                _first_floor_emitter(),
            ],
        )
        topo = SystemTopology(producers=[self.odu1, self.odu2, self.boiler], spaces=[heavy_f1])
        coord = DualFuelCoordinator(topo)

        # At 20°F and 25°F cold-start (rise@135 is +0.10/+0.30°F/hr < 0.5, net@135 > 0,
        # rise@180 >= 1.6°F/hr): coordinator runs boiler solo (NO false shortfall switch to HP!).
        for cold_temp in (20.0, 25.0):
            plan = coord.evaluate_conditions(
                outdoor_temp=cold_temp,
                tariffs=self.tariffs,
                spaces={"first_floor": {"current": 64.0, "heat_to": 68.0}},
                boiler_call_minutes={"alta150": 0.0},
            )
            f1_dir = plan.space_directives["first_floor"]
            self.assertEqual(
                f1_dir.active_delivery_unit_ids,
                ["f1_hydronic"],
                f"High-mass First Floor at {cold_temp}°F cold-start should stay on boiler solo",
            )
            self.assertFalse(f1_dir.supplemental_active)

        # At 15°F and 0°F cold-start (135°F output < q_loss -> transient negative net):
        # coordinator supplements with HP while KEEPING boiler active so it can ramp!
        for deep_cold in (15.0, 0.0):
            plan_cold = coord.evaluate_conditions(
                outdoor_temp=deep_cold,
                tariffs=self.tariffs,
                spaces={"first_floor": {"current": 64.0, "heat_to": 68.0}},
                boiler_call_minutes={"alta150": 0.0},
            )
            f1_cold = plan_cold.space_directives["first_floor"]
            self.assertIn("f1_hydronic", f1_cold.active_delivery_unit_ids)
            self.assertTrue(f1_cold.supplemental_active)

        # Once boiler has ramped 10 minutes at 15°F (140°F supply -> net > 0),
        # supplementation disengages and boiler runs solo!
        plan_ramped = coord.evaluate_conditions(
            outdoor_temp=15.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 64.0, "heat_to": 68.0}},
            boiler_call_minutes={"alta150": 10.0},
        )
        self.assertEqual(plan_ramped.space_directives["first_floor"].active_delivery_unit_ids, ["f1_hydronic"])
        self.assertFalse(plan_ramped.space_directives["first_floor"].supplemental_active)

    def test_h4_legacy_hydronic_emitter_mild_weather_and_compound_floor(self):
        # Legacy HydronicEmitter (no physical elements) must also apply duty-cycle penalty
        # and stay on HP during mild weather (60°F, 65°F) at $0.25/$1.88.
        legacy_em = HydronicEmitter(
            id="leg_bb",
            producer_id="alta150",
            zone_id="z_leg",
            emitter_type=EmitterType.FIN_TUBE_BASEBOARD,
            design_gpm=3.5,
        )
        st_zero = self.boiler.estimate_hydronic_state([legacy_em], outdoor_temp_f=65.0, load_btu=0.0)
        st_high = self.boiler.estimate_hydronic_state([legacy_em], outdoor_temp_f=30.0, load_btu=20000.0)
        self.assertTrue(st_zero.short_cycling)
        self.assertLess(st_zero.efficiency, st_high.efficiency)
        self.assertGreaterEqual(st_zero.efficiency, 0.55)

        legacy_space = Space(
            id="leg_room",
            name="Legacy Room",
            floor_area_sqft=400.0,
            envelope_score=4.0,
            thermal_mass=3,
            emitters=[
                MiniSplitHead(id="leg_hp", producer_id="odu1", nominal_btu=12000.0),
                legacy_em,
            ],
        )
        coord = DualFuelCoordinator(SystemTopology(producers=[self.odu1, self.boiler], spaces=[legacy_space]))
        for mild_temp in (60.0, 65.0):
            plan = coord.evaluate_conditions(
                outdoor_temp=mild_temp,
                tariffs=self.tariffs,
                spaces={"leg_room": {"current": 67.6, "heat_to": 68.0}},
            )
            self.assertEqual(plan.space_directives["leg_room"].active_delivery_unit_ids, ["leg_hp"])

        # Compound in-call burner cycling + duty-cycle standby loss on pure fin-tube floors cleanly at 0.55
        z2 = _fintube_zone_emitter("z2_bb", "z2", gpm=3.3)
        st_compound = self.boiler.estimate_hydronic_state([z2], room_temps_by_zone={"z2": 68.0}, load_btu=0.0)
        self.assertTrue(st_compound.short_cycling)
        self.assertGreaterEqual(st_compound.efficiency, 0.55)

    def test_m1_m2_m3_odu_load_fractions_isolation_fallback_and_lockout(self):
        # M2: Active call on ODU1 (primary_br) must NOT exclude ODU2 (guest_room in deadband)
        plan_m2 = self.coordinator.evaluate_conditions(
            outdoor_temp=52.0,
            tariffs=self.tariffs,
            spaces={
                "primary_br": {"current": 67.0, "heat_to": 68.0},  # active on ODU1
                "guest_room": {"current": 68.0, "heat_to": 68.0},  # deadband on ODU2
            },
        )
        self.assertIn("odu1", plan_m2.diagnostics.odu_load_fractions)
        self.assertIn("odu2", plan_m2.diagnostics.odu_load_fractions)
        self.assertGreater(plan_m2.diagnostics.odu_load_fractions["odu2"], 0.0)

        # M1: Shared-zone secondary fallback applies odu_load_fractions to Guest Room's fallback COP
        # Setup: Primary BR is satisfied (70 vs 68), Guest Room calls at 30°F with tiny load on huge ODU2
        # so boiler is preferred initially on z2, then vetoed because Primary BR is satisfied -> fallback to HP.
        big_odu2 = InverterHeatPumpProducer(
            id="odu2",
            name="Big ODU2",
            nominal_btu=48000.0,
            cop_curve_full_load={47.0: 3.11, 17.0: 1.94, 5.0: 2.00},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.76, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0},
            min_operational_temp_f=-13.0,
        )
        topo_m1 = SystemTopology(
            producers=[self.odu1, big_odu2, self.boiler],
            spaces=[self.primary_br, self.guest_room],
        )
        coord_m1 = DualFuelCoordinator(topo_m1)
        plan_m1 = coord_m1.evaluate_conditions(
            outdoor_temp=22.0,
            tariffs=self.tariffs,
            spaces={
                "primary_br": {"current": 70.0, "heat_to": 68.0},  # satisfied -> vetoes z2
                "guest_room": {"current": 67.5, "heat_to": 68.0},  # calls -> falls back to guest_head on big_odu2
            },
        )
        self.assertEqual(plan_m1.space_directives["guest_room"].active_delivery_unit_ids, ["guest_head"])
        raw_part_cop = big_odu2.cop_at(22.0, part_load=True)
        # Because guest_room's load on 48k ODU2 is well below 20%, fallback effective COP must be cycling-derated
        self.assertLess(plan_m1.diagnostics.space_cops["guest_room"], raw_part_cop)

        # M3a: Locked-out ODU is excluded from odu_load_fractions and multi-ODU share
        locked_odu = InverterHeatPumpProducer(
            id="odu_locked",
            name="Locked ODU",
            nominal_btu=24000.0,
            cop_curve_full_load={47.0: 3.0, 17.0: 2.0},
            cop_curve_part_load={47.0: 3.8, 17.0: 2.5},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0},
            min_operational_temp_f=15.0,  # + 5°F safety band = locked out at 10°F
        )
        m3_space = Space(
            id="m3_room",
            name="M3 Room",
            floor_area_sqft=600.0,
            envelope_score=4.0,
            thermal_mass=3,
            emitters=[
                MiniSplitHead(id="h_ok", producer_id="odu1", nominal_btu=6000.0),
                MiniSplitHead(id="h_locked", producer_id="odu_locked", nominal_btu=18000.0),
            ],
        )
        coord_m3 = DualFuelCoordinator(SystemTopology(producers=[self.odu1, locked_odu], spaces=[m3_space]))
        plan_m3 = coord_m3.evaluate_conditions(
            outdoor_temp=10.0,
            tariffs=self.tariffs,
            spaces={"m3_room": {"current": 64.0, "heat_to": 68.0}},
        )
        self.assertNotIn("odu_locked", plan_m3.diagnostics.odu_load_fractions)
        # LOW-4: Locked-out head is excluded from SpaceDirective.active_delivery_unit_ids
        self.assertEqual(plan_m3.space_directives["m3_room"].active_delivery_unit_ids, ["h_ok"])
        # M3b: h_ok is capped at its 6,000 BTU nominal_btu (6000 / 30000 = 0.20), never exceeding head capacity
        self.assertLessEqual(plan_m3.diagnostics.odu_load_fractions["odu1"], 0.201)

        # M3c: Post-dispatch Diagnostics.odu_load_fractions excludes boiler-dispatched spaces
        plan_cold = self.coordinator.evaluate_conditions(
            outdoor_temp=10.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 62.0, "heat_to": 68.0}},
            boiler_call_minutes={"alta150": 40.0},
        )
        self.assertEqual(plan_cold.space_directives["first_floor"].active_delivery_unit_ids, ["f1_hydronic"])
        self.assertEqual(plan_cold.diagnostics.odu_load_fractions, {})

    def test_high1_medium1_medium2_and_low4_regressions(self):
        from hvac_crossover.models.delivery import FurnaceRegister
        from hvac_crossover.models.producers import ProducerProfileFactory

        profiles = "hvac_crossover/profiles/producers/generic"
        cc_hp = ProducerProfileFactory.load_from_json(
            f"{profiles}/cold_climate_heat_pump.json", "cc_hp", nominal_btu=30000.0
        )
        # HIGH-1: Built-in fixed-fire fuel profiles stay on HP across mild 45-65°F weather
        for fname, fuel_em in (
            ("atmospheric_cast_iron_boiler_gas.json", HydronicEmitter(id="f_em", producer_id="f1")),
            ("steam_boiler_gas.json", HydronicEmitter(id="f_em", producer_id="f1")),
            ("furnace_gas_standard.json", FurnaceRegister(id="f_em", producer_id="f1")),
        ):
            fuel_prod = ProducerProfileFactory.load_from_json(f"{profiles}/{fname}", "f1")
            sp = Space(
                id="main",
                name="Main",
                floor_area_sqft=900.0,
                envelope_score=5.0,
                thermal_mass=3,
                emitters=[MiniSplitHead(id="h1", producer_id="cc_hp", nominal_btu=24000.0), fuel_em],
            )
            coord = DualFuelCoordinator(SystemTopology(producers=[cc_hp, fuel_prod], spaces=[sp]))
            for mild_temp in (45.0, 55.0, 60.0, 65.0):
                plan = coord.evaluate_conditions(
                    outdoor_temp=mild_temp,
                    tariffs=TariffSchedule(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88),
                    spaces={"main": {"current": 67.6, "heat_to": 68.0}},
                )
                self.assertEqual(
                    plan.space_directives["main"].active_delivery_unit_ids,
                    ["h1"],
                    f"{fname} unexpectedly flipped to fuel at {mild_temp}°F",
                )

        # HIGH-1: Hybrid Mod-Con + CC HP across realistic higher electric/gas ratios never flips back at 50-65°F
        f1_cc = Space(
            id="f1",
            name="First Floor",
            floor_area_sqft=900.0,
            ceiling_height_ft=9.5,
            envelope_score=4.0,
            thermal_mass=5,
            load_factor=1.35,
            emitters=[
                MiniSplitHead(id="h1", producer_id="cc_hp", nominal_btu=30000.0),
                _first_floor_emitter(),
            ],
        )
        coord_cc = DualFuelCoordinator(SystemTopology(producers=[cc_hp, self.boiler], spaces=[f1_cc]))
        for elec, gas in ((0.265, 1.85), (0.28, 1.95), (0.30, 2.10), (0.27, 1.80)):
            tariffs = TariffSchedule(elec_cost_per_kwh=elec, gas_cost_per_therm=gas)
            for mild_temp in (50.0, 55.0, 60.0, 65.0):
                plan = coord_cc.evaluate_conditions(
                    outdoor_temp=mild_temp,
                    tariffs=tariffs,
                    spaces={"f1": {"current": 67.6, "heat_to": 68.0}},
                )
                self.assertEqual(
                    plan.space_directives["f1"].active_delivery_unit_ids,
                    ["h1"],
                    f"Mod-Con hybrid flipped to gas at {mild_temp}°F for ${elec}/${gas}",
                )
                self.assertLess(plan.diagnostics.space_crossover_temps["f1"], 50.0)

        # MEDIUM-1: Legacy path caps total_q at nominal_btu * rated_afue (no false short-cycling on 50k boiler)
        small_boiler = ModulatingBoilerProducer(
            id="b50",
            name="50k Mod-Con",
            nominal_btu=50000.0,
            rated_afue=0.95,
            turndown_ratio=5.0,
            primary_flow_gpm=12.0,
        )
        three_zones = [
            HydronicEmitter(id=f"leg_{i}", producer_id="b50", zone_id=f"z{i}", design_gpm=3.5) for i in (1, 2, 3)
        ]
        st_50k = small_boiler.estimate_hydronic_state(three_zones, outdoor_temp_f=25.0, load_btu=25000.0)
        self.assertLessEqual(st_50k.total_output_btu, 50000.0 * 0.95 + 1e-6)
        self.assertFalse(st_50k.short_cycling)

        # MEDIUM-2: Legacy path avoids double-penalizing normal winter loads (3,500-5,000 BTU/hr)
        leg_em = HydronicEmitter(id="leg1", producer_id="alta150", zone_id="z1", design_gpm=3.5)
        st_3500 = self.boiler.estimate_hydronic_state([leg_em], outdoor_temp_f=25.0, load_btu=3500.0)
        st_5000 = self.boiler.estimate_hydronic_state([leg_em], outdoor_temp_f=25.0, load_btu=5000.0)
        st_0 = self.boiler.estimate_hydronic_state([leg_em], outdoor_temp_f=65.0, load_btu=0.0)
        self.assertGreater(st_3500.efficiency, 0.72)
        self.assertGreater(st_5000.efficiency, st_3500.efficiency)
        self.assertLess(st_0.efficiency, 0.66)

        # LOW-4: Idle empty-emitters state sets short_cycling accurately when load_btu < min_fire_btu
        self.assertTrue(self.boiler.estimate_hydronic_state([], load_btu=0.0).short_cycling)
        self.assertFalse(self.boiler.estimate_hydronic_state([], load_btu=None).short_cycling)

        # LOW-2: Active non-modulating fossil producer directive efficiency agrees with space_cops at low load
        atm = ProducerProfileFactory.load_from_json(f"{profiles}/atmospheric_cast_iron_boiler_gas.json", "atm_lo")
        furn = ProducerProfileFactory.load_from_json(f"{profiles}/furnace_gas_standard.json", "furn_lo")
        for prod, em in (
            (atm, HydronicEmitter(id="atm_em", producer_id="atm_lo", zone_id="z1")),
            (furn, FurnaceRegister(id="furn_em", producer_id="furn_lo")),
        ):
            sp_lo = Space(
                id="s_lo",
                name="Small Cold",
                floor_area_sqft=600.0,
                envelope_score=4.0,
                emitters=[MiniSplitHead(id="h_lo", producer_id="cc_hp", nominal_btu=18000.0), em],
            )
            coord_lo = DualFuelCoordinator(SystemTopology(producers=[cc_hp, prod], spaces=[sp_lo]))
            plan_lo = coord_lo.evaluate_conditions(
                outdoor_temp=10.0,
                tariffs=TariffSchedule(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88),
                spaces={"s_lo": {"current": 67.5, "heat_to": 68.0}},
            )
            self.assertTrue(plan_lo.producer_directives[prod.id].is_active)
            self.assertAlmostEqual(
                plan_lo.producer_directives[prod.id].estimated_efficiency,
                plan_lo.diagnostics.space_cops["s_lo"],
                places=2,
            )

    def test_plateau_buffer_space_joins_active_boiler_coalition_and_avoids_stranded_odu(self):
        """A space maintaining plateau inside deadband_maintenance_buffer_f (e.g. 66.19 vs 66.0)
        participates in the active boiler coalition and sees its true post-coalition solo ODU
        short-cycling penalty rather than flip-flopping onto an otherwise-empty ODU."""
        odu1 = InverterHeatPumpProducer(
            id="odu1",
            name="ODU1",
            nominal_btu=28600.0,
            cop_curve_full_load={47.0: 3.10, 17.0: 2.15, 5.0: 1.90, -13.0: 1.75},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.78},
            min_operational_temp_f=-13.0,
        )
        odu2 = InverterHeatPumpProducer(
            id="odu2",
            name="ODU2",
            nominal_btu=22000.0,
            cop_curve_full_load={47.0: 3.11, 17.0: 1.94, 5.0: 2.00, -13.0: 2.15},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.76, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.87},
            min_operational_temp_f=-13.0,
        )
        f1 = Space(
            id="first_floor",
            name="First Floor",
            floor_area_sqft=800.0,
            ceiling_height_ft=9.0,
            envelope_score=6.25,
            thermal_mass=4.5,
            load_factor=1.35,
            emitters=[
                _first_floor_emitter(),
                MiniSplitHead(id="f1_o1", producer_id="odu1", nominal_btu=15000.0),
                MiniSplitHead(id="f1_o2", producer_id="odu2", nominal_btu=12000.0),
            ],
        )
        pb = Space(
            id="primary_bedroom",
            name="Primary Bedroom",
            floor_area_sqft=300.0,
            ceiling_height_ft=8.0,
            envelope_score=5.0,
            thermal_mass=4.4,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                _fintube_zone_emitter("pb_b", "z2", gpm=3.3),
                MiniSplitHead(id="pb_o1", producer_id="odu1", nominal_btu=6000.0),
            ],
        )
        gb = Space(
            id="guest_bedroom",
            name="Guest Bedroom",
            floor_area_sqft=300.0,
            ceiling_height_ft=8.0,
            envelope_score=5.25,
            thermal_mass=4.5,
            load_factor=0.9,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                HydronicEmitter(id="gb_b", producer_id="alta150", zone_id="z2"),
                MiniSplitHead(id="gb_o2", producer_id="odu2", nominal_btu=6000.0),
            ],
        )
        loft = Space(
            id="loft",
            name="Loft",
            floor_area_sqft=600.0,
            ceiling_height_ft=6.0,
            envelope_score=6.25,
            thermal_mass=4.05,
            load_factor=0.8,
            emitters=[
                _fintube_zone_emitter("l_b", "z3", gpm=4.0),
                MiniSplitHead(id="l_o1", producer_id="odu1", nominal_btu=12000.0),
            ],
        )
        coord = DualFuelCoordinator(SystemTopology(producers=[self.boiler, odu1, odu2], spaces=[f1, pb, gb, loft]))
        tariffs = TariffSchedule(elec_cost_per_kwh=0.31, gas_cost_per_therm=2.00)

        for pb_temp in (65.5, 66.19):
            plan = coord.evaluate_conditions(
                outdoor_temp=36.0,
                tariffs=tariffs,
                spaces={
                    "first_floor": {"current": 67.63, "heat_to": 69.0, "cool_to": 74.0},
                    "primary_bedroom": {"current": pb_temp, "heat_to": 66.0, "cool_to": 76.0},
                    "guest_bedroom": {"current": 63.8, "heat_to": 59.0, "cool_to": 80.0},
                    "loft": {"current": 64.53, "heat_to": 60.0, "cool_to": 75.0},
                },
            )
            self.assertEqual(plan.space_directives["first_floor"].active_producer_id, "alta150")
            self.assertEqual(
                plan.space_directives["primary_bedroom"].active_producer_id,
                "alta150",
                f"Primary Bedroom flipped to ODU1 at pb_temp={pb_temp}",
            )
            self.assertEqual(plan.space_directives["primary_bedroom"].active_delivery_unit_ids, ["pb_b"])

    def test_secondary_space_in_plateau_buffer_falls_back_to_heat_pump_not_off(self):
        """When PRIMARY is not calling a shared boiler zone, a SECONDARY space maintaining
        plateau inside deadband_maintenance_buffer_f falls back to its mini-split rather than
        shutting off with empty active_delivery_unit_ids."""
        odu2 = InverterHeatPumpProducer(
            id="odu2",
            name="ODU2",
            nominal_btu=22000.0,
            cop_curve_full_load={47.0: 3.11, 17.0: 1.94, 5.0: 2.00, -13.0: 2.15},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.76, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.87},
            min_operational_temp_f=-13.0,
        )
        pb = Space(
            id="primary_bedroom",
            name="Primary Bedroom",
            floor_area_sqft=300.0,
            envelope_score=5.0,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[_fintube_zone_emitter("pb_b", "z2", gpm=3.3)],
        )
        gb = Space(
            id="guest_bedroom",
            name="Guest Bedroom",
            floor_area_sqft=300.0,
            envelope_score=5.25,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                HydronicEmitter(id="gb_b", producer_id="alta150", zone_id="z2"),
                MiniSplitHead(id="gb_o2", producer_id="odu2", nominal_btu=6000.0),
            ],
        )
        coord = DualFuelCoordinator(SystemTopology(producers=[self.boiler, odu2], spaces=[pb, gb]))
        plan = coord.evaluate_conditions(
            outdoor_temp=15.0,
            tariffs=TariffSchedule(elec_cost_per_kwh=0.31, gas_cost_per_therm=2.00),
            spaces={
                "primary_bedroom": {"current": 69.0, "heat_to": 66.0, "cool_to": 76.0},
                "guest_bedroom": {"current": 64.1, "heat_to": 64.0, "cool_to": 77.0},
            },
        )
        gb_dir = plan.space_directives["guest_bedroom"]
        self.assertEqual(gb_dir.active_producer_id, "odu2")
        self.assertEqual(gb_dir.active_delivery_unit_ids, ["gb_o2"])
        self.assertNotIn("z2", plan.producer_directives["alta150"].active_zones)

    def test_degraded_confidence_range_does_not_falsely_activate_plateau_maintenance(self):
        """A cold-soaked off mini-split whose upper confidence bound clears heat_to + buffer
        must not report verified_maintains_heat()."""
        from hvac_crossover import ComfortRange, SpaceCondition

        degraded = SpaceCondition(
            current_temp=63.0,
            comfort=ComfortRange(heat_to=66.0, cool_to=75.0),
            temp_confidence_range=(63.0, 67.5),
        )
        self.assertFalse(degraded.verified_maintains_heat(0.5))

        healthy_plateau = SpaceCondition(
            current_temp=66.2,
            comfort=ComfortRange(heat_to=66.0, cool_to=75.0),
        )
        self.assertTrue(healthy_plateau.verified_maintains_heat(0.5))

        healthy_satisfied = SpaceCondition(
            current_temp=66.5,
            comfort=ComfortRange(heat_to=66.0, cool_to=75.0),
        )
        self.assertFalse(healthy_satisfied.verified_maintains_heat(0.5))

    def test_multizone_boiler_duty_cycle_is_monotonic_when_adding_zone(self):
        """Adding a second heating zone (z3) to an already-firing boiler (z1) must never reduce
        hourly duty cycle or modeled boiler efficiency."""
        z1 = _first_floor_emitter()
        z3 = _fintube_zone_emitter("l_b", "z3", gpm=4.0)
        st_z1 = self.boiler.estimate_hydronic_state(
            active_emitters=[z1],
            outdoor_temp_f=32.0,
            room_temps_by_zone={"z1": 68.1},
            call_minutes=25.0,
            load_btu=8230.0,
            zone_loads_btu={"z1": 8230.0},
        )
        st_z1_z3 = self.boiler.estimate_hydronic_state(
            active_emitters=[z1, z3],
            outdoor_temp_f=32.0,
            room_temps_by_zone={"z1": 68.1, "z3": 64.97},
            call_minutes=25.0,
            load_btu=8230.0 + 2526.0,
            zone_loads_btu={"z1": 8230.0, "z3": 2526.0},
        )
        self.assertGreaterEqual(st_z1_z3.efficiency, st_z1.efficiency)
        self.assertFalse(st_z1_z3.short_cycling)

    def test_diagnostics_emits_counterfactual_optimal_fossil_and_hp_rates(self):
        """Diagnostics emits consistent space_optimal, fossil_baseline, and hp_baseline $/MMBtu rates."""
        plan = self.coordinator.evaluate_conditions(
            outdoor_temp=35.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 67.5, "heat_to": 68.0}},
        )
        diag = plan.diagnostics
        self.assertIn("first_floor", diag.space_costs_per_mmbtu)
        self.assertEqual(
            diag.space_costs_per_mmbtu["first_floor"],
            diag.space_optimal_costs_per_mmbtu["first_floor"],
        )
        self.assertIn("first_floor", diag.space_fossil_baseline_costs_per_mmbtu)
        self.assertIn("first_floor", diag.space_hp_baseline_costs_per_mmbtu)

        # Rapid recovery -> chosen cost strictly exceeds unconstrained optimal cost
        plan_rr = self.coordinator.evaluate_conditions(
            outdoor_temp=35.0,
            tariffs=self.tariffs,
            spaces={
                "first_floor": {
                    "current": 64.0,
                    "heat_to": 68.0,
                    "recovery_mode": RecoveryMode.RAPID_ALL_SOURCES,
                }
            },
        )
        self.assertGreater(
            plan_rr.diagnostics.space_costs_per_mmbtu["first_floor"],
            plan_rr.diagnostics.space_optimal_costs_per_mmbtu["first_floor"],
        )

        # Low-ambient HP lockout -> hp_baseline falls back to COP=1.0 electric resistance
        plan_lock = self.coordinator.evaluate_conditions(
            outdoor_temp=-15.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 67.5, "heat_to": 68.0}},
        )
        expected_res = round(self.tariffs.elec_cost_per_kwh / 0.0034121416, 4)
        self.assertAlmostEqual(
            plan_lock.diagnostics.space_hp_baseline_costs_per_mmbtu["first_floor"],
            expected_res,
            places=2,
        )

    def test_shared_zone_primary_firing_boiler_pulls_calling_secondary_into_zone(self):
        """Physical shared-valve equivalence: when PRIMARY fires shared zone z2 on boiler,
        a calling SECONDARY on z2 participates in z2 instead of running its mini-split
        against open hot baseboards (both economically and under PRIMARY shortfall override)."""
        odu1 = InverterHeatPumpProducer(
            id="odu1",
            name="ODU1",
            nominal_btu=28600.0,
            cop_curve_full_load={47.0: 3.10, 17.0: 2.15, 5.0: 1.90, -13.0: 1.75},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.78},
            min_operational_temp_f=-13.0,
        )
        odu2 = InverterHeatPumpProducer(
            id="odu2",
            name="ODU2",
            nominal_btu=22000.0,
            cop_curve_full_load={47.0: 3.11, 17.0: 1.94, 5.0: 2.00, -13.0: 2.15},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.76, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.87},
            min_operational_temp_f=-13.0,
        )
        # 1. Economic dispatch: at 0F hp_favored, pb prefers boiler; gb must join z2 (BB, never BH)
        pb = Space(
            id="primary_bedroom",
            name="Primary Bedroom",
            floor_area_sqft=300.0,
            envelope_score=5.0,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                _fintube_zone_emitter("pb_b", "z2", gpm=3.3),
                MiniSplitHead(id="pb_o1", producer_id="odu1", nominal_btu=6000.0),
            ],
        )
        gb = Space(
            id="guest_bedroom",
            name="Guest Bedroom",
            floor_area_sqft=300.0,
            envelope_score=5.25,
            load_factor=0.9,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                HydronicEmitter(id="gb_b", producer_id="alta150", zone_id="z2"),
                MiniSplitHead(id="gb_o2", producer_id="odu2", nominal_btu=6000.0),
            ],
        )
        coord = DualFuelCoordinator(SystemTopology(producers=[self.boiler, odu1, odu2], spaces=[pb, gb]))
        plan = coord.evaluate_conditions(
            outdoor_temp=0.0,
            tariffs=TariffSchedule(elec_cost_per_kwh=0.18, gas_cost_per_therm=2.20),
            spaces={
                "primary_bedroom": {"current": 67.8, "heat_to": 68.0, "cool_to": 78.0},
                "guest_bedroom": {"current": 67.8, "heat_to": 68.0, "cool_to": 78.0},
            },
            boiler_call_minutes={"alta150": 15.0},
        )
        self.assertEqual(plan.space_directives["primary_bedroom"].active_producer_id, "alta150")
        self.assertEqual(plan.space_directives["guest_bedroom"].active_producer_id, "alta150")
        self.assertEqual(plan.space_directives["guest_bedroom"].active_delivery_unit_ids, ["gb_b"])

        # 2. PRIMARY shortfall override: drafty pb cannot hold temp on 6k head at 20F -> pb opens z2
        #    and calling gb (whose own HP would have been fine) aligns to participate in z2!
        pb_drafty = Space(
            id="primary_bedroom",
            name="Primary Bedroom",
            floor_area_sqft=300.0,
            envelope_score=1.0,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                _fintube_zone_emitter("pb_b", "z2", gpm=3.3),
                MiniSplitHead(id="pb_o1", producer_id="odu1", nominal_btu=6000.0),
            ],
        )
        coord_sf = DualFuelCoordinator(SystemTopology(producers=[self.boiler, odu1, odu2], spaces=[pb_drafty, gb]))
        plan_sf = coord_sf.evaluate_conditions(
            outdoor_temp=20.0,
            tariffs=TariffSchedule(elec_cost_per_kwh=0.18, gas_cost_per_therm=2.20),
            spaces={
                "primary_bedroom": {"current": 67.0, "heat_to": 68.0, "cool_to": 78.0},
                "guest_bedroom": {"current": 67.8, "heat_to": 68.0, "cool_to": 78.0},
            },
            boiler_call_minutes={"alta150": 15.0},
        )
        self.assertEqual(plan_sf.space_directives["primary_bedroom"].active_producer_id, "alta150")
        self.assertEqual(plan_sf.space_directives["guest_bedroom"].active_producer_id, "alta150")
        self.assertEqual(plan_sf.space_directives["guest_bedroom"].active_delivery_unit_ids, ["gb_b"])

    def test_staggered_mild_boiler_zones_trigger_min_fire_cycling(self):
        """Under staggered mild-weather calls (low individual zone duties), expected open
        radiation E[Q_open | firing] stays near single-zone output and triggers burner
        min-fire short-cycling on a 7.5:1 Alta 150 instead of falsely summing total_q."""
        z2 = _fintube_zone_emitter("pb_b", "z2", gpm=3.3)
        z3 = _fintube_zone_emitter("l_b", "z3", gpm=4.0)
        st_mild = self.boiler.estimate_hydronic_state(
            active_emitters=[z2, z3],
            outdoor_temp_f=55.0,
            room_temps_by_zone={"z2": 67.8, "z3": 67.8},
            call_minutes=15.0,
            load_btu=2882.0,
            zone_loads_btu={"z2": 1893.0, "z3": 989.0},
        )
        st_heavy = self.boiler.estimate_hydronic_state(
            active_emitters=[z2, z3],
            outdoor_temp_f=10.0,
            room_temps_by_zone={"z2": 64.0, "z3": 64.0},
            call_minutes=30.0,
            load_btu=25000.0,
            zone_loads_btu={"z2": 12500.0, "z3": 12500.0},
        )
        self.assertTrue(st_mild.short_cycling)
        self.assertFalse(st_heavy.short_cycling)
        self.assertLess(st_mild.efficiency, st_heavy.efficiency)

    def test_adversarial_peer_cost_sync_zero_rate_lockout_and_shared_primary_shortfall(self):
        """Regression tests for combined crossover+fusion adversarial review findings:
        1. Unchanged peer space's space_costs_per_mmbtu updates when another space's
           RAPID_ALL_SOURCES alters live boiler efficiency.
        2. Zero/negative electric tariff during cold HP lockout emits 0.0 (not omitted).
        3. PRIMARY supporting a SECONDARY HP shortfall keeps shared zone open AND still
           supplements with its own viable HP if the shared zone alone cannot sustain PRIMARY.
        """
        # 1. Peer space cost sync when Loft RAPID_ALL_SOURCES opens z3 alongside First Floor z1
        plan_rr = self.coordinator.evaluate_conditions(
            outdoor_temp=42.0,
            tariffs=TariffSchedule(elec_cost_per_kwh=0.26, gas_cost_per_therm=1.88),
            spaces={
                "first_floor": {"current": 64.0, "heat_to": 68.0},
                "loft": {
                    "current": 67.8,
                    "heat_to": 68.0,
                    "recovery_mode": RecoveryMode.RAPID_ALL_SOURCES,
                },
            },
            boiler_call_minutes={"alta150": 15.0},
        )
        b_eff = plan_rr.producer_directives["alta150"].estimated_efficiency
        self.assertIsNotNone(b_eff)
        expected_b_cost = round(1.88 / (b_eff * 0.100), 4)
        self.assertAlmostEqual(plan_rr.diagnostics.space_costs_per_mmbtu["first_floor"], expected_b_cost, places=3)

        # 2. $0.00/kWh during low-ambient HP lockout emits 0.0 hp_baseline (never omitted)
        plan_zero = self.coordinator.evaluate_conditions(
            outdoor_temp=-15.0,
            tariffs=TariffSchedule(elec_cost_per_kwh=0.0, gas_cost_per_therm=1.88),
            spaces={"first_floor": {"current": 67.5, "heat_to": 68.0}},
        )
        self.assertIn("first_floor", plan_zero.diagnostics.space_hp_baseline_costs_per_mmbtu)
        self.assertEqual(plan_zero.diagnostics.space_hp_baseline_costs_per_mmbtu["first_floor"], 0.0)

        # 3. PRIMARY supporting SECONDARY HP shortfall AND stalling on its own baseboard gets [pb_b, pb_o1]
        pb_cold = Space(
            id="primary_bedroom",
            name="Primary Bedroom",
            floor_area_sqft=600.0,
            envelope_score=1.0,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                _fintube_zone_emitter("pb_b", "z2", gpm=3.3),
                MiniSplitHead(id="pb_o1", producer_id="odu1", nominal_btu=15000.0),
            ],
        )
        gb_cold = Space(
            id="guest_bedroom",
            name="Guest Bedroom",
            floor_area_sqft=300.0,
            envelope_score=1.5,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                HydronicEmitter(id="gb_b", producer_id="alta150", zone_id="z2"),
                MiniSplitHead(id="gb_o2", producer_id="odu2", nominal_btu=6000.0),
            ],
        )
        coord_sf = DualFuelCoordinator(
            SystemTopology(producers=[self.boiler, self.odu1, self.odu2], spaces=[pb_cold, gb_cold])
        )
        plan_sf = coord_sf.evaluate_conditions(
            outdoor_temp=0.0,
            tariffs=TariffSchedule(elec_cost_per_kwh=0.18, gas_cost_per_therm=2.20),
            spaces={
                "primary_bedroom": {"current": 65.0, "heat_to": 68.0},
                "guest_bedroom": {"current": 65.0, "heat_to": 68.0},
            },
            boiler_call_minutes={"alta150": 0.0},
        )
        pb_units = set(plan_sf.space_directives["primary_bedroom"].active_delivery_unit_ids)
        self.assertIn("pb_b", pb_units)
        self.assertIn("pb_o1", pb_units)
        self.assertIn("z2", plan_sf.producer_directives["alta150"].active_zones)

    def test_producer_offline_excludes_from_heating_cooling_and_baselines(self):
        """Marking a producer offline excludes all its emitters from heating, cooling,
        shortfall/rapid-recovery overrides, and counterfactual baselines."""
        # 1. Boiler offline at 10F (where boiler would normally win) -> falls back to HP
        self.boiler.offline = True
        try:
            plan_b_off = self.coordinator.evaluate_conditions(
                outdoor_temp=10.0,
                tariffs=TariffSchedule(elec_cost_per_kwh=0.26, gas_cost_per_therm=1.88),
                spaces={"first_floor": {"current": 64.0, "heat_to": 68.0}},
            )
            f1_dir = plan_b_off.space_directives["first_floor"]
            self.assertEqual(f1_dir.hvac_mode, HvacMode.HEAT)
            self.assertEqual(set(f1_dir.active_delivery_unit_ids), {"f1_primary", "f1_cassette"})
            self.assertFalse(plan_b_off.producer_directives["alta150"].is_active)
            self.assertNotIn("first_floor", plan_b_off.diagnostics.space_fossil_baseline_costs_per_mmbtu)
            self.assertTrue(any("offline" in e.lower() for e in plan_b_off.diagnostics.explanations))
        finally:
            self.boiler.offline = False

        # 2. Both ODUs offline during cooling -> cooling space cleanly turns OFF
        self.odu1.offline = True
        self.odu2.offline = True
        try:
            plan_cool = self.coordinator.evaluate_conditions(
                outdoor_temp=85.0,
                tariffs=self.tariffs,
                spaces={"first_floor": {"current": 78.0, "heat_to": 68.0, "cool_to": 74.0}},
            )
            self.assertEqual(plan_cool.space_directives["first_floor"].hvac_mode, HvacMode.OFF)
            self.assertEqual(plan_cool.space_directives["first_floor"].active_delivery_unit_ids, [])
            self.assertFalse(plan_cool.producer_directives["odu1"].is_active)
            self.assertFalse(plan_cool.producer_directives["odu2"].is_active)
        finally:
            self.odu1.offline = False
            self.odu2.offline = False

    def test_freeze_protection_overrides_off_schedule_window_open_and_shared_secondary(self):
        """Below freeze_protection_temp_f (default 45F), any space calls for heat on all
        available safe online emitters regardless of OFF schedule, window_open, or shared-zone
        SECONDARY lockout; disabled cleanly when freeze_protection_temp_f is None."""
        # 1. OFF schedule (heat_to=None, cool_to=None) + window_open=True at 43F -> emergency HEAT
        plan_fp = self.coordinator.evaluate_conditions(
            outdoor_temp=20.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 43.0, "heat_to": None, "cool_to": None, "window_open": True}},
        )
        f1_dir = plan_fp.space_directives["first_floor"]
        self.assertEqual(f1_dir.hvac_mode, HvacMode.HEAT)
        self.assertEqual(f1_dir.action, HvacAction.HEATING)
        self.assertEqual(f1_dir.target_temp, 47.0)
        self.assertEqual(set(f1_dir.active_delivery_unit_ids), {"f1_hydronic", "f1_primary", "f1_cassette"})
        self.assertEqual(f1_dir.explanation, "Freeze protection")

        # 2. Cold HP lockout (-10F) during freeze protection -> uses boiler only (safe online emitter)
        plan_fp_cold = self.coordinator.evaluate_conditions(
            outdoor_temp=-10.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 42.0, "heat_to": None, "cool_to": None}},
        )
        self.assertEqual(plan_fp_cold.space_directives["first_floor"].active_delivery_unit_ids, ["f1_hydronic"])

        # 3. Freezing SECONDARY space with OFF PRIMARY opens shared boiler zone z2 (even at -10F)
        pb = Space(
            id="pb",
            name="Primary BR",
            floor_area_sqft=300.0,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[_fintube_zone_emitter("pb_b", "z2", gpm=3.3)],
        )
        gb = Space(
            id="gb",
            name="Guest BR",
            floor_area_sqft=300.0,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                HydronicEmitter(id="gb_b", producer_id="alta150", zone_id="z2"),
                MiniSplitHead(id="gb_o2", producer_id="odu2", nominal_btu=6000.0),
            ],
        )
        coord_sh = DualFuelCoordinator(SystemTopology(producers=[self.boiler, self.odu2], spaces=[pb, gb]))
        plan_sh = coord_sh.evaluate_conditions(
            outdoor_temp=-10.0,
            tariffs=self.tariffs,
            spaces={
                "pb": {"current": 68.0, "heat_to": None, "cool_to": None},
                "gb": {"current": 43.0, "heat_to": None, "cool_to": None},
            },
        )
        self.assertEqual(plan_sh.space_directives["gb"].action, HvacAction.HEATING)
        self.assertEqual(plan_sh.space_directives["gb"].active_delivery_unit_ids, ["gb_b"])
        self.assertIn("z2", plan_sh.producer_directives["alta150"].active_zones)

        # 4. Disabled (freeze_protection_temp_f=None) leaves OFF schedule off at 43F
        coord_off = DualFuelCoordinator(self.topology, CoordinatorConfig(freeze_protection_temp_f=None))
        plan_disabled = coord_off.evaluate_conditions(
            outdoor_temp=20.0,
            tariffs=self.tariffs,
            spaces={"first_floor": {"current": 43.0, "heat_to": None, "cool_to": None}},
        )
        self.assertEqual(plan_disabled.space_directives["first_floor"].hvac_mode, HvacMode.OFF)


if __name__ == "__main__":
    unittest.main()
