"""Unit tests for EconomicsEngine, tariffs, and boiler efficiency curves."""

import unittest

from hvac_crossover.engines.economics import EconomicsEngine
from hvac_crossover.models.enums import FuelType, NetMeteringMode
from hvac_crossover.models.producers import (
    InverterHeatPumpProducer,
    ModulatingBoilerProducer,
)
from hvac_crossover.models.tariffs import TariffSchedule


class TestEconomicsEngine(unittest.TestCase):
    def setUp(self):
        self.economics = EconomicsEngine()
        self.tariffs = TariffSchedule(
            elec_cost_per_kwh=0.25,
            gas_cost_per_therm=1.88,
            solar_export_credit=0.05,
            net_metering_mode=NetMeteringMode.ONE_TO_ONE,
        )
        self.odu1 = InverterHeatPumpProducer(
            id="odu1",
            name="Test Cold-Climate HP",
            nominal_btu=24000.0,
            cop_curve_full_load={47.0: 3.30, 17.0: 2.00, 5.0: 1.95, -13.0: 1.75},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.748},
            min_operational_temp_f=-13.0,
        )
        self.boiler = ModulatingBoilerProducer(
            id="alta150",
            name="Test Mod-Con Boiler",
            nominal_btu=100000.0,
            fuel_type=FuelType.NATURAL_GAS,
            rated_afue=0.95,
            turndown_ratio=7.5,
        )

    def test_crossover_cop_derivation(self):
        # Rated AFUE 95% at $0.25/kWh and $1.88/therm -> COP* = 3.70
        cop_star = self.economics.compute_crossover_cop(self.tariffs, self.boiler)
        self.assertAlmostEqual(cop_star, 3.70, places=2)

    def test_crossover_temperature_odu1(self):
        # Crossover temp for MXZ-3C30 should be ~40.3°F (at part-load rated COP 4.00@47F, 2.65@17F)
        t_cross = self.economics.compute_crossover_temperature(self.tariffs, self.odu1, self.boiler)
        self.assertIsNotNone(t_cross)
        self.assertAlmostEqual(t_cross, 40.3, delta=0.5)

    def test_net_metering_marginal_costs(self):
        # 1:1 NEM: full retail $0.25 even with solar surplus
        cost_1to1 = self.tariffs.marginal_electric_cost(instantaneous_solar_surplus_watts=3000)
        self.assertEqual(cost_1to1, 0.25)

        # Net Billing: drops to $0.05 export credit during surplus
        net_billing_tariffs = TariffSchedule(
            elec_cost_per_kwh=0.25,
            gas_cost_per_therm=1.88,
            solar_export_credit=0.05,
            net_metering_mode=NetMeteringMode.NET_BILLING,
        )
        cost_nb_surplus = net_billing_tariffs.marginal_electric_cost(instantaneous_solar_surplus_watts=3000)
        self.assertEqual(cost_nb_surplus, 0.05)

    def test_boiler_short_cycling_penalty(self):
        # Load >= 20k -> full 95% AFUE
        eff_full = self.boiler.efficiency_at(load_btu=30000)
        self.assertEqual(eff_full, 0.95)

        # Load = 6k (single zone call) -> derated to ~85%
        eff_cycled = self.boiler.efficiency_at(load_btu=6000)
        self.assertLess(eff_cycled, 0.90)
        self.assertGreater(eff_cycled, 0.80)

    def test_boiler_dew_point_curve(self):
        # Cold return water (100°F) during recovery pull-up -> 96.5% deep condensing
        eff_cold = self.boiler.efficiency_at(load_btu=40000, return_water_temp_f=100.0)
        self.assertEqual(eff_cold, 0.965)

        # Hot return water (145°F) from fin-tube baseboard -> 86.5% non-condensing
        eff_hot = self.boiler.efficiency_at(load_btu=40000, return_water_temp_f=145.0)
        self.assertEqual(eff_hot, 0.865)

    def test_propane_boiler_dew_point_shift(self):
        propane_boiler = ModulatingBoilerProducer(
            id="alta_lp",
            name="Alta 150 Propane",
            nominal_btu=150000,
            fuel_type=FuelType.PROPANE,
            rated_afue=0.94,
        )
        # Cold return (95°F) -> 94.0% deep condensation
        eff_deep = propane_boiler.efficiency_at(load_btu=40000, return_water_temp_f=95.0)
        self.assertEqual(eff_deep, 0.940)

        # Return at 105°F -> active condensation (91.5%)
        eff_mid = propane_boiler.efficiency_at(load_btu=40000, return_water_temp_f=105.0)
        self.assertEqual(eff_mid, 0.915)

        # Return at 130°F (well above propane dew point) -> strictly non-condensing (86.0%)
        eff_dry = propane_boiler.efficiency_at(load_btu=40000, return_water_temp_f=130.0)
        self.assertEqual(eff_dry, 0.860)

        # Return at 120°F (near propane dew point) -> weak onset (88.0%)
        # Note: on natural gas at 120°F, condensing is 89.0%
        self.assertEqual(propane_boiler.efficiency_at(load_btu=40000, return_water_temp_f=120.0), 0.880)

    def test_propane_delivered_cost_and_crossover(self):
        # Propane at $3.20/gal, electricity at $0.25/kWh
        tariffs = TariffSchedule(
            elec_cost_per_kwh=0.25,
            gas_cost_per_therm=1.88,
            propane_cost_per_gal=3.20,
        )
        propane_boiler = ModulatingBoilerProducer(
            id="alta_lp",
            name="Alta 150 Propane",
            nominal_btu=150000,
            fuel_type=FuelType.PROPANE,
            rated_afue=0.94,
        )

        # Raw fuel input cost: $3.20 / 0.0915 = $34.9727/MMBtu
        self.assertAlmostEqual(tariffs.propane_cost_per_mmbtu_input, 34.97, places=1)

        # Delivered cost at 94% AFUE: 34.9727 / 0.94 = $37.20/MMBtu
        cost_mmbtu = propane_boiler.delivered_cost_per_mmbtu(outdoor_temp_f=35.0, tariffs=tariffs, load_btu=40000)
        self.assertAlmostEqual(cost_mmbtu, 37.20, places=1)

        # With expensive propane, the crossover COP* drops significantly:
        # COP* = (elec_cost / 0.003412) / boiler_delivered_cost
        cop_star = self.economics.compute_crossover_cop(tariffs, propane_boiler)
        # Heat pump wins at much lower COP (and therefore lower outdoor temps)
        self.assertLess(cop_star, 2.1)

    def test_delivery_unit_cost_propane(self):
        tariffs = TariffSchedule(
            elec_cost_per_kwh=0.226,
            gas_cost_per_therm=1.88,
            propane_cost_per_gal=3.691,
        )
        propane_boiler = ModulatingBoilerProducer(
            id="bw_lp",
            name="Bradford White Propane",
            nominal_btu=140000,
            fuel_type=FuelType.PROPANE,
            rated_afue=0.95,
        )
        from hvac_crossover.models.delivery import HydronicEmitter
        from hvac_crossover.models.topology import SystemTopology

        emitter = HydronicEmitter(id="bb", producer_id="bw_lp", zone_id="z1")
        topo = SystemTopology(producers=[propane_boiler], spaces=[])

        # Without live return telemetry, single-zone baseboard estimates 154.2°F return
        # (above propane dew point ~120°F -> dry non-condensing 86.0% AFUE)
        cost, eff = self.economics.evaluate_delivery_unit_cost(
            delivery_unit=emitter,
            outdoor_temp_f=40.0,
            tariffs=tariffs,
            topology=topo,
        )
        # Fuel cost: 3.691 / 0.0915 = 40.3388 / 0.860 = 46.91/MMBtu
        self.assertAlmostEqual(cost, 46.91, places=1)
        self.assertEqual(eff, 0.860)

    def test_decoupler_mixing_and_condensing_prediction(self):
        from hvac_crossover.models.delivery import HydronicEmitter
        from hvac_crossover.models.enums import EmitterType

        boiler = ModulatingBoilerProducer(
            id="alta150",
            name="Burnham Alta 150",
            nominal_btu=150000,
            fuel_type=FuelType.NATURAL_GAS,
            rated_afue=0.95,
            primary_flow_gpm=12.0,
        )

        # 1. Single-zone baseboard call:
        # Supply = 160°F, Q_z = 3.5 GPM, Delta T = 20°F, Q_primary = 12 GPM
        # alpha = 3.5 / 12 = 0.2917 -> T_return = 160 - 0.2917 * 20 = 154.2°F (86.5% AFUE)
        z1_bb = HydronicEmitter(
            id="bb1", producer_id="alta150", zone_id="z1", emitter_type=EmitterType.FIN_TUBE_BASEBOARD
        )
        t_ret_single = boiler.estimate_return_temperature([z1_bb])
        self.assertAlmostEqual(t_ret_single, 154.2, places=1)
        self.assertEqual(boiler.condensing_state(t_ret_single), "dry")
        self.assertAlmostEqual(boiler.efficiency_at(return_water_temp_f=t_ret_single), 0.865, places=3)

        # 2. Multi-zone baseboard call (3 zones active):
        # Q_zones = 10.5 GPM, alpha = 10.5 / 12 = 0.875 -> T_return = 160 - 0.875 * 20 = 142.5°F
        z2_bb = HydronicEmitter(
            id="bb2", producer_id="alta150", zone_id="z2", emitter_type=EmitterType.FIN_TUBE_BASEBOARD
        )
        z3_bb = HydronicEmitter(
            id="bb3", producer_id="alta150", zone_id="z3", emitter_type=EmitterType.FIN_TUBE_BASEBOARD
        )
        t_ret_multi = boiler.estimate_return_temperature([z1_bb, z2_bb, z3_bb])
        self.assertAlmostEqual(t_ret_multi, 142.5, places=1)

        # 3. In-floor radiant (low temperature):
        # Supply = 110°F, Delta T = 10°F, Q_z = 4.5 GPM -> alpha = 4.5 / 12 = 0.375
        # T_return = 110 - 0.375 * 10 = 106.25°F (~93.1% AFUE)
        rad = HydronicEmitter(
            id="rad1", producer_id="alta150", zone_id="z_rad", emitter_type=EmitterType.IN_FLOOR_RADIANT
        )
        t_ret_rad = boiler.estimate_return_temperature([rad])
        self.assertAlmostEqual(t_ret_rad, 106.25, places=1)
        self.assertEqual(boiler.condensing_state(t_ret_rad), "condensing")
        eff_rad = boiler.efficiency_at(return_water_temp_f=t_ret_rad)
        self.assertGreater(eff_rad, 0.925)
        self.assertLess(eff_rad, 0.940)

        # 4. Outdoor reset enabled:
        boiler_odr = ModulatingBoilerProducer(
            id="alta_odr",
            name="Alta ODR",
            nominal_btu=150000,
            has_outdoor_reset=True,
            primary_flow_gpm=12.0,
        )
        # At 32.5°F outdoor (midpoint of 0°F->65°F):
        # Baseboard supply range is 180°F -> 120°F -> midpoint is 150°F
        # T_return = 150 - (3.5/12)*20 = 144.17°F
        t_ret_odr = boiler_odr.estimate_return_temperature([z1_bb], outdoor_temp_f=32.5)
        self.assertAlmostEqual(t_ret_odr, 144.2, places=1)

    def test_heating_oil_tariffs_and_economics(self):
        from hvac_crossover.models.producers import AtmosphericBoilerProducer

        tariffs = TariffSchedule(
            elec_cost_per_kwh=0.25,
            gas_cost_per_therm=1.88,
            oil_cost_per_gal=3.80,
        )
        # Raw fuel input cost: $3.80 / 0.1385 = $27.4368/MMBtu
        self.assertAlmostEqual(tariffs.oil_cost_per_mmbtu_input, 27.44, places=1)

        oil_boiler = AtmosphericBoilerProducer(
            id="wtgo3",
            name="Weil-McLain WTGO",
            nominal_btu=115000,
            fuel_type=FuelType.OIL,
            rated_afue=0.85,
        )
        cost_mmbtu = oil_boiler.delivered_cost_per_mmbtu(outdoor_temp_f=30.0, tariffs=tariffs)
        # Delivered cost: $27.4368 / 0.85 = $32.28/MMBtu
        self.assertAlmostEqual(cost_mmbtu, 32.28, places=1)

        # Crossover COP*:
        # COP* = (138,500 / 3,412.14) * 0.85 * (0.25 / 3.80) = ~2.27
        cop_star = self.economics.compute_crossover_cop(tariffs, oil_boiler)
        self.assertAlmostEqual(cop_star, 2.27, places=1)

    def test_compute_space_crossover_temperature(self):
        from hvac_crossover.models.delivery import HydronicEmitter, MiniSplitHead
        from hvac_crossover.models.enums import EmitterType
        from hvac_crossover.models.spaces import Space
        from hvac_crossover.models.topology import SystemTopology

        tariffs = TariffSchedule(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88)
        hp = InverterHeatPumpProducer(
            id="hp1",
            name="HP",
            nominal_btu=30000.0,
            cop_curve_full_load={47.0: 3.30, 17.0: 2.00, 5.0: 1.95, -13.0: 1.75},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.748},
            min_operational_temp_f=-13.0,
        )
        boiler = ModulatingBoilerProducer(
            id="b1",
            name="Boiler",
            nominal_btu=150000.0,
            fuel_type=FuelType.NATURAL_GAS,
            rated_afue=0.95,
            turndown_ratio=7.5,
        )

        # Single-source space -> None
        hp_only = Space(
            id="hp_only",
            name="HP Only",
            emitters=[MiniSplitHead(id="h_only", producer_id="hp1")],
        )
        # Small baseboard space -> lower crossover than system-wide due to return temp & cycling
        small_bb = Space(
            id="small_bb",
            name="Small Baseboard",
            floor_area_sqft=800.0,
            envelope_score=3.0,
            thermal_mass=4,
            emitters=[
                MiniSplitHead(id="h1", producer_id="hp1"),
                HydronicEmitter(id="e1", producer_id="b1", emitter_type=EmitterType.FIN_TUBE_BASEBOARD),
            ],
        )
        # Radiant space -> higher crossover than baseboard (condenses better)
        radiant = Space(
            id="radiant",
            name="Radiant",
            floor_area_sqft=800.0,
            envelope_score=3.0,
            thermal_mass=4,
            emitters=[
                MiniSplitHead(id="h2", producer_id="hp1"),
                HydronicEmitter(id="e2", producer_id="b1", emitter_type=EmitterType.IN_FLOOR_RADIANT),
            ],
        )
        topo = SystemTopology(producers=[hp, boiler], spaces=[hp_only, small_bb, radiant])

        sys_xover = self.economics.compute_crossover_temperature(tariffs, hp, boiler)
        self.assertIsNone(self.economics.compute_space_crossover_temperature(hp_only, tariffs, topo))

        bb_xover = self.economics.compute_space_crossover_temperature(small_bb, tariffs, topo, indoor_temp_f=68.0)
        rad_xover = self.economics.compute_space_crossover_temperature(radiant, tariffs, topo, indoor_temp_f=68.0)
        self.assertIsNotNone(bb_xover)
        self.assertIsNotNone(rad_xover)
        self.assertLess(bb_xover, sys_xover)
        self.assertLess(bb_xover, rad_xover)
        self.assertAlmostEqual(bb_xover, 29.0, delta=0.3)

    def test_space_crossover_tight_envelope_zero_load_at_65f(self):
        from hvac_crossover.models.delivery import HydronicElement, HydronicEmitter, MiniSplitHead
        from hvac_crossover.models.enums import BoilerResetMode, EmitterType
        from hvac_crossover.models.spaces import Space
        from hvac_crossover.models.topology import SystemTopology

        tariffs = TariffSchedule(elec_cost_per_kwh=0.25077, gas_cost_per_therm=1.8843)
        hp = InverterHeatPumpProducer(
            id="hp1",
            name="HP",
            nominal_btu=30000.0,
            cop_curve_full_load={47.0: 3.30, 17.0: 2.00, 5.0: 1.95, -13.0: 1.75},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65, 5.0: 2.30},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.748},
            min_operational_temp_f=-13.0,
        )
        boiler = ModulatingBoilerProducer(
            id="b1",
            name="Boiler",
            nominal_btu=150000.0,
            fuel_type=FuelType.NATURAL_GAS,
            rated_afue=0.95,
            turndown_ratio=7.5,
            reset_mode=BoilerResetMode.DEMAND_RAMP,
            demand_ramp_base_temp_f=135.0,
        )
        # Tight space has load_btu == 0.0 at 65°F; must NOT falsely return 65.0°F
        tight_space = Space(
            id="tight",
            name="Tight Room",
            floor_area_sqft=400.0,
            envelope_score=6.0,
            thermal_mass=3,
            emitters=[
                MiniSplitHead(id="h1", producer_id="hp1", nominal_btu=12000.0),
                HydronicEmitter(
                    id="e1",
                    producer_id="b1",
                    zone_id="z1",
                    design_gpm=3.5,
                    elements=(HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=46.0),),
                ),
            ],
        )
        self.assertEqual(tight_space.estimated_heat_loss_btu_per_hr(68.0, 65.0), 0.0)
        topo = SystemTopology(producers=[hp, boiler], spaces=[tight_space])
        xover_68 = self.economics.compute_space_crossover_temperature(tight_space, tariffs, topo, indoor_temp_f=68.0)
        xover_60 = self.economics.compute_space_crossover_temperature(tight_space, tariffs, topo, indoor_temp_f=60.0)
        self.assertIsNotNone(xover_68)
        self.assertIsNotNone(xover_60)
        self.assertLess(xover_68, 45.0)
        # Lower indoor setpoint shifts physical fin-tube ΔT and load -> different crossover temp
        self.assertNotEqual(xover_68, xover_60)

    def test_inverter_hp_delivered_cost_respects_odu_load_and_overrides(self):
        tariffs = TariffSchedule(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88)
        hp = InverterHeatPumpProducer(
            id="hp1",
            name="HP",
            nominal_btu=30000.0,
            cop_curve_full_load={47.0: 3.30, 17.0: 2.00},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0},
            min_operational_temp_f=-13.0,
        )
        # Baseline part-load cost at 47°F (COP=4.0)
        cost_part = hp.delivered_cost_per_mmbtu(47.0, tariffs, part_load=True)
        # Low ODU load fraction (0.05 < 0.20) triggers cycling penalty -> higher $/MMBtu
        cost_cycling = hp.delivered_cost_per_mmbtu(
            47.0,
            tariffs,
            part_load=True,
            telemetry={"odu_load_fractions": {"hp1": 0.05}},
        )
        self.assertGreater(cost_cycling, cost_part)

        # High load_btu (full 30,000 BTU) shifts COP toward full-load -> higher $/MMBtu than part-load
        cost_full_load = hp.delivered_cost_per_mmbtu(47.0, tariffs, load_btu=30000.0, part_load=True)
        self.assertGreater(cost_full_load, cost_part)

        # elec_rate_override halves electric tariff -> halves delivered $/MMBtu
        cost_half_rate = hp.delivered_cost_per_mmbtu(
            47.0,
            tariffs,
            part_load=True,
            telemetry={"elec_rate_override": 0.125},
        )
        self.assertAlmostEqual(cost_half_rate, cost_part / 2.0, places=3)

    def test_high1_symmetric_fixed_fire_fossil_and_non_monotonic_crossover(self):
        from hvac_crossover.models.delivery import FurnaceRegister, HydronicEmitter, MiniSplitHead
        from hvac_crossover.models.producers import ProducerProfileFactory
        from hvac_crossover.models.spaces import Space
        from hvac_crossover.models.topology import SystemTopology

        profiles = "hvac_crossover/profiles/producers/generic"
        tariffs = TariffSchedule(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88)
        hp = ProducerProfileFactory.load_from_json(
            f"{profiles}/cold_climate_heat_pump.json", "hp1", nominal_btu=30000.0
        )

        cases = [
            ("atmospheric_cast_iron_boiler_gas.json", HydronicEmitter(id="f_em", producer_id="fuel1")),
            ("steam_boiler_gas.json", HydronicEmitter(id="f_em", producer_id="fuel1")),
            ("furnace_gas_standard.json", FurnaceRegister(id="f_em", producer_id="fuel1")),
        ]
        for fname, fuel_em in cases:
            fuel_prod = ProducerProfileFactory.load_from_json(f"{profiles}/{fname}", "fuel1")
            sp = Space(
                id="room",
                name="Room",
                floor_area_sqft=900.0,
                envelope_score=5.0,
                thermal_mass=3,
                emitters=[MiniSplitHead(id="h1", producer_id="hp1", nominal_btu=24000.0), fuel_em],
            )
            topo = SystemTopology(producers=[hp, fuel_prod], spaces=[sp])
            # Low load degrades effective efficiency below rated_afue; load_btu=None uses steady rated_afue
            _, eff_low = self.economics.evaluate_delivery_unit_cost(fuel_em, 55.0, tariffs, topo, load_btu=1000.0)
            _, eff_steady = self.economics.evaluate_delivery_unit_cost(fuel_em, 55.0, tariffs, topo, load_btu=None)
            self.assertLess(eff_low, fuel_prod.rated_afue)
            self.assertAlmostEqual(eff_steady, fuel_prod.rated_afue, places=4)

            # Space crossover finds cold-side transition (must NOT falsely return 65.0°F)
            xover = self.economics.compute_space_crossover_temperature(sp, tariffs, topo, indoor_temp_f=68.0)
            self.assertIsNotNone(xover)
            self.assertLess(xover, 35.0, f"{fname} returned bogus crossover {xover}")

        # Even with an artificially non-monotonic custom Cd_hp >> Cd_boiler, bracket scan still finds cold crossing
        skewed_hp = InverterHeatPumpProducer(
            id="hp_skew",
            name="Skewed HP",
            nominal_btu=30000.0,
            cop_curve_full_load={47.0: 3.30, 17.0: 2.00},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0},
            cycling_degradation_factor=0.60,
        )
        no_duty_boiler = ModulatingBoilerProducer(
            id="b_noduty",
            name="No Duty Boiler",
            nominal_btu=100000.0,
            fuel_type=FuelType.NATURAL_GAS,
            rated_afue=0.95,
            turndown_ratio=7.5,
            duty_cycling_degradation_factor=0.0,
        )
        sp_skew = Space(
            id="skew",
            name="Skew",
            floor_area_sqft=900.0,
            envelope_score=4.0,
            emitters=[
                MiniSplitHead(id="h_skew", producer_id="hp_skew", nominal_btu=24000.0),
                HydronicEmitter(id="b_skew", producer_id="b_noduty"),
            ],
        )
        topo_skew = SystemTopology(producers=[skewed_hp, no_duty_boiler], spaces=[sp_skew])
        xover_skew = self.economics.compute_space_crossover_temperature(sp_skew, tariffs, topo_skew)
        self.assertIsNotNone(xover_skew)
        self.assertLess(xover_skew, 45.0)

    def test_high2_and_low1_part_load_false_and_stale_telemetry(self):
        from hvac_crossover.models.delivery import HydronicEmitter, MiniSplitHead
        from hvac_crossover.models.producers import ProducerProfileFactory
        from hvac_crossover.models.spaces import Space
        from hvac_crossover.models.topology import SystemTopology

        profiles = "hvac_crossover/profiles/producers/generic"
        hp = ProducerProfileFactory.load_from_json(
            f"{profiles}/cold_climate_heat_pump.json", "hp1", nominal_btu=30000.0
        )
        boiler = ProducerProfileFactory.load_from_json(f"{profiles}/modulating_condensing_boiler.json", "b1")
        oil_boiler = ProducerProfileFactory.load_from_json(f"{profiles}/atmospheric_cast_iron_boiler_oil.json", "b2")

        # Full-load crossover must not inject zero-load ODU cycling penalty (was falsely 65.0°F for both):
        # - mod-con at $0.22/$1.88 (COP*=2.97 < full-load COP 3.30) -> ~35.9°F
        # - oil boiler at $0.25/$3.50 (COP*=2.09 < full-load COP 3.30) -> ~19.1°F
        cases = (
            (boiler, TariffSchedule(elec_cost_per_kwh=0.22, gas_cost_per_therm=1.88)),
            (oil_boiler, TariffSchedule(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88, oil_cost_per_gal=3.50)),
        )
        for prod, tariffs in cases:
            sp = Space(
                id="r1",
                name="R1",
                floor_area_sqft=800.0,
                envelope_score=4.0,
                emitters=[
                    MiniSplitHead(id="h1", producer_id="hp1", nominal_btu=18000.0),
                    HydronicEmitter(id="e1", producer_id=prod.id),
                ],
            )
            topo = SystemTopology(producers=[hp, prod], spaces=[sp])
            x_part = self.economics.compute_space_crossover_temperature(sp, tariffs, topo, part_load=True)
            x_full = self.economics.compute_space_crossover_temperature(sp, tariffs, topo, part_load=False)
            self.assertIsNotNone(x_part)
            self.assertIsNotNone(x_full)
            self.assertLess(x_full, 50.0, f"part_load=False falsely returned {x_full} for {prod.id}")
            self.assertGreater(x_full, x_part)

        # LOW-1: Stale telemetry["odu_load_fractions"] must not leak below min_operational_temp_f
        cheap_elec = TariffSchedule(elec_cost_per_kwh=0.14, gas_cost_per_therm=1.88)
        hp_cold = InverterHeatPumpProducer(
            id="hp1",
            name="HP",
            nominal_btu=30000.0,
            cop_curve_full_load={47.0: 3.30, 17.0: 2.00, 5.0: 1.95, -13.0: 1.75},
            cop_curve_part_load={47.0: 4.00, 17.0: 2.65, 5.0: 2.30, -13.0: 2.00},
            capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.748},
            min_operational_temp_f=-13.0,
        )
        sp_cold = Space(
            id="rc",
            name="Cold",
            floor_area_sqft=800.0,
            envelope_score=4.0,
            emitters=[
                MiniSplitHead(id="h1", producer_id="hp1", nominal_btu=18000.0),
                HydronicEmitter(id="e1", producer_id="b1"),
            ],
        )
        topo_cold = SystemTopology(producers=[hp_cold, boiler], spaces=[sp_cold])
        x_clean = self.economics.compute_space_crossover_temperature(sp_cold, cheap_elec, topo_cold, telemetry={})
        x_stale = self.economics.compute_space_crossover_temperature(
            sp_cold, cheap_elec, topo_cold, telemetry={"odu_load_fractions": {"hp1": 0.05}}
        )
        self.assertEqual(x_clean, x_stale)

    def test_medium1_low1_low3_below_min_temp_continuity_and_crossover_cop(self):
        from hvac_crossover.models.delivery import HydronicEmitter, MiniSplitHead
        from hvac_crossover.models.producers import ProducerProfileFactory
        from hvac_crossover.models.spaces import Space
        from hvac_crossover.models.topology import SystemTopology

        profiles = "hvac_crossover/profiles/producers/generic"
        std_hp = ProducerProfileFactory.load_from_json(
            f"{profiles}/standard_heat_pump.json", "hp_std", nominal_btu=30000.0
        )
        cc_hp = ProducerProfileFactory.load_from_json(
            f"{profiles}/cold_climate_heat_pump.json", "hp_cc", nominal_btu=30000.0
        )
        atm_boiler = ProducerProfileFactory.load_from_json(f"{profiles}/atmospheric_cast_iron_boiler_gas.json", "atm1")
        mod_boiler = ProducerProfileFactory.load_from_json(f"{profiles}/modulating_condensing_boiler.json", "mod1")

        # MEDIUM-1a: No downward HP cost cliff below min_operational_temp_f in delivered_cost_per_mmbtu
        t25 = TariffSchedule(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88)
        cost_at_min = std_hp.delivered_cost_per_mmbtu(5.0, t25, load_btu=20000.0, part_load=True)
        cost_below_min = std_hp.delivered_cost_per_mmbtu(4.9, t25, load_btu=20000.0, part_load=True)
        self.assertAlmostEqual(cost_below_min, cost_at_min, places=4)

        # MEDIUM-1b: compute_space_crossover_temperature does not falsely drop to -15°F below min_operational_temp_f
        sp_std = Space(
            id="s_tight",
            name="Tight Room",
            floor_area_sqft=250.0,
            envelope_score=7.0,
            emitters=[
                MiniSplitHead(id="h1", producer_id="hp_std", nominal_btu=9000.0),
                HydronicEmitter(id="e1", producer_id="atm1"),
            ],
        )
        topo_std = SystemTopology(producers=[std_hp, atm_boiler], spaces=[sp_std])
        for elec, expected_min in ((0.180, 4.0), (0.182, 5.0)):
            t_low = TariffSchedule(elec_cost_per_kwh=elec, gas_cost_per_therm=1.88)
            xover = self.economics.compute_space_crossover_temperature(sp_std, t_low, topo_std)
            self.assertIsNotNone(xover)
            self.assertGreater(xover, expected_min)

        sp_cc = Space(
            id="s_cc",
            name="Tight CC",
            floor_area_sqft=200.0,
            envelope_score=7.0,
            emitters=[
                MiniSplitHead(id="h2", producer_id="hp_cc", nominal_btu=9000.0),
                HydronicEmitter(id="e2", producer_id="mod1"),
            ],
        )
        topo_cc = SystemTopology(producers=[cc_hp, mod_boiler], spaces=[sp_cc])
        xover_cc = self.economics.compute_space_crossover_temperature(
            sp_cc, TariffSchedule(elec_cost_per_kwh=0.18, gas_cost_per_therm=1.88), topo_cc
        )
        self.assertIsNotNone(xover_cc)
        self.assertGreater(xover_cc, 0.0)

        # LOW-1: compute_crossover_cop honors efficiency_at(load_btu) for non-modulating fossil producers
        cop_steady = self.economics.compute_crossover_cop(t25, atm_boiler, load_btu=None)
        cop_low = self.economics.compute_crossover_cop(t25, atm_boiler, load_btu=2000.0)
        self.assertLess(cop_low, cop_steady)

        # LOW-3: ModulatingBoilerProducer.efficiency_at never inflates rated_afue < 0.70 up to 0.70
        low_afue_boiler = ModulatingBoilerProducer(id="b_low", name="Low AFUE", rated_afue=0.50)
        self.assertLessEqual(low_afue_boiler.efficiency_at(load_btu=1000.0), 0.50)


if __name__ == "__main__":
    unittest.main()
