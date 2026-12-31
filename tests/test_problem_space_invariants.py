"""Problem-space validation, universal DispatchPlan invariants, and trajectory tests.

Covers:
  1. Universal DispatchPlan Invariant Oracle (directive conservation, safety, JSON safety)
  2. Safety & arbitration cross-products (freeze protection vs ODU conflict, window_open,
     temp_confidence_range across independent/PRIMARY/cooling/RAPID_ALL_SOURCES)
  3. Adversarial tariffs (zero/negative rates, TOU edges) & profile loading (>100% capacity,
     duplicate x-coordinates)
  4. Furnace & non-modulating fossil first-class parity (crossover temp, load_btu, lockout,
     ODU-conflict diversion, multi-zone crossover sign parity)
  5. Post-override / ODU-shutoff diagnostics consistency & placeholder SECONDARY capacity
  6. Structural armor: coordinate-descent vs exact solver differential oracle, curve/hydronic
     continuity & conservation sweeps, and multi-step closed-loop thermal trajectories
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import hvac_crossover.coordinator as coordinator_mod
from hvac_crossover.config import CoordinatorConfig
from hvac_crossover.coordinator import DualFuelCoordinator
from hvac_crossover.engines.economics import EconomicsEngine
from hvac_crossover.models.delivery import (
    FurnaceRegister,
    HydronicElement,
    HydronicEmitter,
    MiniSplitHead,
    solve_elements_output_and_delta_t,
)
from hvac_crossover.models.enums import (
    BoilerResetMode,
    EmitterType,
    FuelType,
    HvacAction,
    HvacMode,
    ProducerType,
    RecoveryMode,
    SharedBoilerRole,
)
from hvac_crossover.models.plan import DispatchPlan
from hvac_crossover.models.producers import (
    AtmosphericBoilerProducer,
    FurnaceProducer,
    InverterHeatPumpProducer,
    ProducerProfileFactory,
    SteamBoilerProducer,
    interpolate_points,
)
from hvac_crossover.models.snapshot import SystemSnapshot
from hvac_crossover.models.spaces import ComfortRange, Space, SpaceCondition
from hvac_crossover.models.topology import SystemTopology
from tests.fixtures import make_cold_climate_hp, make_default_tariffs, make_mod_con_boiler


def assert_dispatch_plan_invariants(
    test_case: unittest.TestCase,
    plan: DispatchPlan,
    topology: SystemTopology,
    snapshot: SystemSnapshot,
    config: CoordinatorConfig,
    *,
    label: str = "",
) -> None:
    """Universal first-principles invariant oracle asserted over any DispatchPlan."""
    prefix = f"[{label}] " if label else ""

    # 1. Strict JSON serializability (no NaN / Inf leakage)
    payload = plan.to_dict()
    try:
        json.dumps(payload, allow_nan=False)
    except ValueError as err:
        test_case.fail(f"{prefix}DispatchPlan.to_dict() contains non-finite float: {err}")

    # 2. Coverage of all topology spaces and producers
    test_case.assertEqual(
        set(plan.space_directives.keys()),
        {s.id for s in topology.spaces},
        f"{prefix}SpaceDirective keys mismatch",
    )
    test_case.assertEqual(
        set(plan.producer_directives.keys()),
        {p.id for p in topology.producers},
        f"{prefix}ProducerDirective keys mismatch",
    )

    safety_band = config.heat_pump_min_temp_safety_band_f

    # 3. Offline and envelope-locked producers never own active space emitters
    for prod in topology.producers:
        p_dir = plan.producer_directives[prod.id]
        if prod.offline:
            test_case.assertFalse(p_dir.is_active, f"{prefix}Offline producer {prod.id} reported active")
            test_case.assertEqual(p_dir.operational_mode, HvacMode.OFF, f"{prefix}Offline producer {prod.id} not OFF")
        if (
            isinstance(prod, InverterHeatPumpProducer)
            and not prod.offline
            and snapshot.outdoor_temp is not None
            and not prod.is_within_envelope(snapshot.outdoor_temp, safety_band)
        ):
            test_case.assertFalse(p_dir.is_active, f"{prefix}Locked-out HP {prod.id} reported active")
            test_case.assertEqual(p_dir.operational_mode, HvacMode.OFF)

    # 4. Directive conservation: SpaceDirective <-> ProducerDirective agreement
    odu_active_modes: dict[str, set[HvacMode]] = {}
    for space in topology.spaces:
        s_dir = plan.space_directives[space.id]
        em_by_id = {e.id: e for e in space.emitters}
        if s_dir.action in (HvacAction.OFF, HvacAction.PASSIVE_VENTILATION):
            test_case.assertEqual(
                s_dir.active_delivery_unit_ids,
                [],
                f"{prefix}{space.id} is {s_dir.action} but still has active_delivery_unit_ids",
            )
            test_case.assertNotIn(
                space.id,
                plan.diagnostics.space_costs_per_mmbtu,
                f"{prefix}OFF/vent space {space.id} leaked stale space_costs_per_mmbtu",
            )
            test_case.assertNotIn(
                space.id,
                plan.diagnostics.space_cops,
                f"{prefix}OFF/vent space {space.id} leaked stale space_cops",
            )
            continue

        if s_dir.action not in (HvacAction.HEATING, HvacAction.COOLING):
            continue

        for e_id in s_dir.active_delivery_unit_ids:
            em = em_by_id[e_id]
            prod = topology.get_producer(em.producer_id)
            test_case.assertIsNotNone(prod, f"{prefix}Unknown producer for {e_id}")
            assert prod is not None
            test_case.assertFalse(prod.offline, f"{prefix}{space.id} dispatched offline emitter {e_id}")
            p_dir = plan.producer_directives[prod.id]
            test_case.assertTrue(
                p_dir.is_active,
                f"{prefix}{space.id} ({s_dir.action}/{s_dir.hvac_mode}) lists {e_id} "
                f"but producer {prod.id} has is_active=False",
            )
            if s_dir.hvac_mode == HvacMode.HEAT:
                test_case.assertEqual(
                    p_dir.operational_mode,
                    HvacMode.HEAT,
                    f"{prefix}{space.id} heating on {e_id} but producer {prod.id} mode={p_dir.operational_mode}",
                )
            elif s_dir.hvac_mode in (HvacMode.COOL, HvacMode.DRY):
                test_case.assertIn(
                    p_dir.operational_mode,
                    (HvacMode.COOL, HvacMode.DRY),
                    f"{prefix}{space.id} cooling on {e_id} but producer {prod.id} mode={p_dir.operational_mode}",
                )
            if isinstance(em, HydronicEmitter):
                test_case.assertIn(
                    em.zone_id,
                    p_dir.active_zones,
                    f"{prefix}{space.id} lists hydronic {e_id} (zone {em.zone_id}) "
                    f"missing from {prod.id}.active_zones={p_dir.active_zones}",
                )
            if isinstance(em, MiniSplitHead) and isinstance(prod, InverterHeatPumpProducer):
                if not prod.supports_simultaneous_heat_cool and s_dir.hvac_mode != HvacMode.OFF:
                    odu_active_modes.setdefault(prod.id, set()).add(s_dir.hvac_mode)

        # 5. Fossil-only heating spaces must not retain stale HP COP (> 1.5)
        if s_dir.action == HvacAction.HEATING and s_dir.active_delivery_unit_ids:
            active_ems = [em_by_id[eid] for eid in s_dir.active_delivery_unit_ids]
            if all(not isinstance(em, MiniSplitHead) for em in active_ems):
                cop_val = plan.diagnostics.space_cops.get(space.id)
                if cop_val is not None:
                    test_case.assertLessEqual(
                        cop_val,
                        1.05,
                        f"{prefix}Fossil-only space {space.id} has stale HP COP={cop_val}",
                    )

    # 6. ODU single-refrigerant mode lock invariant
    for odu_id, modes in odu_active_modes.items():
        has_heat = HvacMode.HEAT in modes
        has_cool = bool(modes & {HvacMode.COOL, HvacMode.DRY})
        test_case.assertFalse(
            has_heat and has_cool,
            f"{prefix}ODU {odu_id} violated single-refrigerant lock: modes={modes}",
        )

    # 7. Active fossil producers report positive estimated_load_btu when outdoor_temp is known
    if snapshot.outdoor_temp is not None:
        for prod in topology.producers:
            p_dir = plan.producer_directives[prod.id]
            if p_dir.is_active and not isinstance(prod, InverterHeatPumpProducer):
                # Only require > 0 when at least one space on this producer has positive load
                has_calling_load = any(
                    (sd := plan.space_directives[s.id]).hvac_mode == HvacMode.HEAT
                    and any(e.producer_id == prod.id and e.id in sd.active_delivery_unit_ids for e in s.emitters)
                    and (cond := snapshot.spaces.get(s.id)) is not None
                    and s.estimated_heat_loss_btu_per_hr(cond.current_temp, snapshot.outdoor_temp) > 0.0
                    for s in topology.get_spaces_for_producer(prod.id)
                )
                if has_calling_load:
                    test_case.assertGreater(
                        p_dir.estimated_load_btu,
                        0.0,
                        f"{prefix}Active fossil producer {prod.id} reported estimated_load_btu=0.0",
                    )


class TestProblemSpaceSafetyAndArbitration(unittest.TestCase):
    """High-priority safety, confidence-interval, and arbitration interaction tests."""

    def test_freeze_protection_beats_odu_cooling_conflict(self) -> None:
        """A freezing space on an OFF schedule must beat cooling on the same ODU (even at lower priority)."""
        odu = make_cold_climate_hp(producer_id="odu1")
        for freeze_prio, cool_prio in [(10, 5), (2, 9)]:
            s_freeze = Space(
                id="basement",
                name="Basement",
                floor_area_sqft=500.0,
                priority=freeze_prio,
                emitters=[MiniSplitHead(id="b_hp", producer_id="odu1", name="B HP", nominal_btu=12000.0)],
            )
            s_cool = Space(
                id="sunroom",
                name="Sunroom",
                floor_area_sqft=300.0,
                priority=cool_prio,
                emitters=[MiniSplitHead(id="s_hp", producer_id="odu1", name="S HP", nominal_btu=12000.0)],
            )
            topo = SystemTopology(producers=[odu], spaces=[s_freeze, s_cool])
            cfg = CoordinatorConfig(freeze_protection_temp_f=45.0)
            coord = DualFuelCoordinator(topo, cfg)
            snap = SystemSnapshot(
                outdoor_temp=35.0,
                tariffs=make_default_tariffs(),
                spaces={
                    # OFF schedule (heat_to=None, cool_to=None), freezing at 42°F!
                    "basement": SpaceCondition(current_temp=42.0, comfort=ComfortRange(heat_to=None, cool_to=None)),
                    "sunroom": SpaceCondition(current_temp=79.0, comfort=ComfortRange(heat_to=65.0, cool_to=74.0)),
                },
            )
            plan = coord.evaluate(snap)
            assert_dispatch_plan_invariants(self, plan, topo, snap, cfg, label=f"freeze_prio={freeze_prio}")
            self.assertEqual(plan.space_directives["basement"].action, HvacAction.HEATING)
            self.assertEqual(plan.space_directives["basement"].active_delivery_unit_ids, ["b_hp"])
            self.assertEqual(plan.space_directives["sunroom"].action, HvacAction.OFF)

    def test_temp_confidence_range_blocks_unverified_demands_across_all_paths(self) -> None:
        """Unverified degraded temperature intervals must not dispatch heating, cooling, or rapid recovery."""
        odu = make_cold_climate_hp(producer_id="odu1")
        boiler = make_mod_con_boiler(producer_id="b1")
        space = Space(
            id="lr",
            name="Living Room",
            floor_area_sqft=600.0,
            emitters=[
                MiniSplitHead(id="lr_hp", producer_id="odu1", name="LR HP", nominal_btu=12000.0),
                HydronicEmitter(id="lr_b", producer_id="b1", name="LR BB", zone_id="z1"),
            ],
        )
        topo = SystemTopology(producers=[odu, boiler], spaces=[space])
        cfg = CoordinatorConfig()
        coord = DualFuelCoordinator(topo, cfg)
        tariffs = make_default_tariffs()

        # 1. Cold-soak degraded reading (62°F, interval 61..69 spans heat_to=68°F) at outdoor=45°F
        snap_heat = SystemSnapshot(
            outdoor_temp=45.0,
            tariffs=tariffs,
            spaces={
                "lr": SpaceCondition(
                    current_temp=62.0,
                    comfort=ComfortRange(heat_to=68.0, cool_to=74.0),
                    temp_confidence_range=(61.0, 69.0),
                )
            },
        )
        plan_heat = coord.evaluate(snap_heat)
        assert_dispatch_plan_invariants(self, plan_heat, topo, snap_heat, cfg, label="cold_soak_independent")
        self.assertNotEqual(plan_heat.space_directives["lr"].action, HvacAction.HEATING)

        # 2. Warm-soak degraded reading (78°F, interval 71..79 spans cool_to=74°F) at outdoor=82°F
        snap_cool = SystemSnapshot(
            outdoor_temp=82.0,
            tariffs=tariffs,
            spaces={
                "lr": SpaceCondition(
                    current_temp=78.0,
                    comfort=ComfortRange(heat_to=68.0, cool_to=74.0),
                    temp_confidence_range=(71.0, 79.0),
                )
            },
        )
        plan_cool = coord.evaluate(snap_cool)
        assert_dispatch_plan_invariants(self, plan_cool, topo, snap_cool, cfg, label="warm_soak_cooling")
        self.assertNotEqual(plan_cool.space_directives["lr"].action, HvacAction.COOLING)

        # 3. Cold-soak degraded reading with RAPID_ALL_SOURCES must NOT fire supplemental all sources
        snap_rapid = SystemSnapshot(
            outdoor_temp=30.0,
            tariffs=tariffs,
            spaces={
                "lr": SpaceCondition(
                    current_temp=62.0,
                    comfort=ComfortRange(heat_to=68.0, cool_to=74.0),
                    temp_confidence_range=(61.0, 69.0),
                    recovery_mode=RecoveryMode.RAPID_ALL_SOURCES,
                )
            },
        )
        plan_rapid = coord.evaluate(snap_rapid)
        assert_dispatch_plan_invariants(self, plan_rapid, topo, snap_rapid, cfg, label="cold_soak_rapid")
        self.assertFalse(plan_rapid.space_directives["lr"].supplemental_active)
        self.assertNotEqual(plan_rapid.space_directives["lr"].action, HvacAction.HEATING)

    def test_directive_conservation_plateau_shared_zone_and_sub_envelope_cooling(self) -> None:
        """SpaceDirective and ProducerDirective must agree in shared-zone plateau and sub-envelope cooling."""
        odu = make_cold_climate_hp(producer_id="odu1", min_operational_temp_f=0.0)
        boiler = make_mod_con_boiler(producer_id="b1")
        pb = Space(
            id="pb",
            name="Primary BR",
            floor_area_sqft=400.0,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                HydronicEmitter(id="pb_b", producer_id="b1", name="PB BB", zone_id="z2"),
                MiniSplitHead(id="pb_hp", producer_id="odu1", name="PB HP", nominal_btu=9000.0),
            ],
        )
        gb = Space(
            id="gb",
            name="Guest BR",
            floor_area_sqft=300.0,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                HydronicEmitter(id="gb_b", producer_id="b1", name="GB BB", zone_id="z2"),
                MiniSplitHead(id="gb_hp", producer_id="odu1", name="GB HP", nominal_btu=9000.0),
            ],
        )
        topo = SystemTopology(producers=[odu, boiler], spaces=[pb, gb])
        cfg = CoordinatorConfig()
        coord = DualFuelCoordinator(topo, cfg)
        tariffs = make_default_tariffs(elec_cost_per_kwh=0.35, gas_cost_per_therm=1.20)

        # 1. PRIMARY in plateau buffer (68.2°F vs 68.0°F) on shared z2 when boiler is cheaper
        snap_plateau = SystemSnapshot(
            outdoor_temp=20.0,
            tariffs=tariffs,
            spaces={
                "pb": SpaceCondition(current_temp=68.2, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
                "gb": SpaceCondition(current_temp=62.2, comfort=ComfortRange(heat_to=62.0, cool_to=76.0)),
            },
        )
        plan_plateau = coord.evaluate(snap_plateau)
        assert_dispatch_plan_invariants(self, plan_plateau, topo, snap_plateau, cfg, label="shared_plateau_buffer")

        # 2. Sub-envelope cooling (-10°F outdoor < 0°F min_operational_temp_f + safety band)
        snap_subcool = SystemSnapshot(
            outdoor_temp=-10.0,
            tariffs=tariffs,
            spaces={
                "pb": SpaceCondition(current_temp=78.0, comfort=ComfortRange(heat_to=68.0, cool_to=74.0)),
                "gb": SpaceCondition(current_temp=70.0, comfort=ComfortRange(heat_to=65.0, cool_to=76.0)),
            },
        )
        plan_subcool = coord.evaluate(snap_subcool)
        assert_dispatch_plan_invariants(self, plan_subcool, topo, snap_subcool, cfg, label="sub_envelope_cooling")
        self.assertEqual(plan_subcool.space_directives["pb"].action, HvacAction.OFF)
        self.assertFalse(plan_subcool.producer_directives["odu1"].is_active)

    def test_odu_conflict_never_opens_shared_boiler_when_primary_window_open(self) -> None:
        """ODU conflict must not divert SECONDARY onto a shared boiler zone if PRIMARY has window_open=True."""
        odu = make_cold_climate_hp(producer_id="odu1")
        boiler = make_mod_con_boiler(producer_id="b1")
        pb = Space(
            id="pb",
            name="Primary BR",
            floor_area_sqft=400.0,
            priority=5,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[HydronicEmitter(id="pb_b", producer_id="b1", name="PB BB", zone_id="z2")],
        )
        gb = Space(
            id="gb",
            name="Guest BR",
            floor_area_sqft=300.0,
            priority=5,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[
                HydronicEmitter(id="gb_b", producer_id="b1", name="GB BB", zone_id="z2"),
                MiniSplitHead(id="gb_hp", producer_id="odu1", name="GB HP", nominal_btu=9000.0),
            ],
        )
        loft = Space(
            id="loft",
            name="Loft",
            floor_area_sqft=300.0,
            priority=8,
            emitters=[MiniSplitHead(id="l_hp", producer_id="odu1", name="Loft HP", nominal_btu=12000.0)],
        )
        topo = SystemTopology(producers=[odu, boiler], spaces=[pb, gb, loft])
        cfg = CoordinatorConfig()
        coord = DualFuelCoordinator(topo, cfg)
        snap = SystemSnapshot(
            outdoor_temp=48.0,
            tariffs=make_default_tariffs(),
            spaces={
                # PRIMARY is cold (60°F vs 68°F) BUT window_open=True -> passive ventilation!
                "pb": SpaceCondition(
                    current_temp=60.0,
                    comfort=ComfortRange(heat_to=68.0, cool_to=76.0),
                    window_open=True,
                ),
                # SECONDARY is in deep recovery (60°F vs 68°F) on same ODU as Loft cooling
                "gb": SpaceCondition(current_temp=60.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
                "loft": SpaceCondition(current_temp=79.0, comfort=ComfortRange(heat_to=65.0, cool_to=74.0)),
            },
        )
        plan = coord.evaluate(snap)
        assert_dispatch_plan_invariants(self, plan, topo, snap, cfg, label="odu_conflict_primary_window_open")
        self.assertEqual(plan.space_directives["pb"].action, HvacAction.PASSIVE_VENTILATION)
        self.assertNotIn("z2", plan.producer_directives["b1"].active_zones)
        self.assertNotIn("gb_b", plan.space_directives["gb"].active_delivery_unit_ids)

    def test_boiler_only_secondary_veto_explanation_not_hp_lockout(self) -> None:
        """A boiler-only SECONDARY vetoed by satisfied PRIMARY must not report 'HP cold lockout'."""
        boiler = make_mod_con_boiler(producer_id="b1")
        pb = Space(
            id="pb",
            name="Primary BR",
            floor_area_sqft=400.0,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[HydronicEmitter(id="pb_b", producer_id="b1", name="PB BB", zone_id="z2")],
        )
        gb = Space(
            id="gb",
            name="Guest BR",
            floor_area_sqft=300.0,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[HydronicEmitter(id="gb_b", producer_id="b1", name="GB BB", zone_id="z2")],
        )
        topo = SystemTopology(producers=[boiler], spaces=[pb, gb])
        cfg = CoordinatorConfig()
        coord = DualFuelCoordinator(topo, cfg)
        snap = SystemSnapshot(
            outdoor_temp=55.0,
            tariffs=make_default_tariffs(),
            spaces={
                "pb": SpaceCondition(current_temp=70.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
                "gb": SpaceCondition(current_temp=60.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
            },
        )
        plan = coord.evaluate(snap)
        assert_dispatch_plan_invariants(self, plan, topo, snap, cfg, label="boiler_only_secondary_veto")
        self.assertNotIn("HP cold lockout", plan.space_directives["gb"].explanation)
        self.assertIn("Shared boiler", plan.space_directives["gb"].explanation)


class TestProblemSpaceTariffsProfilesAndFossilParity(unittest.TestCase):
    """Adversarial tariffs, profile loading, furnace first-class parity, and diagnostics."""

    def test_zero_and_negative_tariffs_never_crash_or_drop_baselines(self) -> None:
        """Zero gas/propane rates must not ZeroDivisionError; negative electric rates must keep HP baselines."""
        odu = make_cold_climate_hp(producer_id="odu1")
        gas_boiler = make_mod_con_boiler(producer_id="b_gas", fuel_type=FuelType.NATURAL_GAS)
        lp_boiler = make_mod_con_boiler(producer_id="b_lp", fuel_type=FuelType.PROPANE)
        s = Space(
            id="s1",
            name="Main",
            floor_area_sqft=800.0,
            emitters=[
                MiniSplitHead(id="hp1", producer_id="odu1", name="HP1", nominal_btu=18000.0),
                HydronicEmitter(id="bb1", producer_id="b_gas", name="BB1", zone_id="z1"),
            ],
        )
        topo_gas = SystemTopology(producers=[odu, gas_boiler], spaces=[s])
        cfg = CoordinatorConfig()
        coord_gas = DualFuelCoordinator(topo_gas, cfg)

        # Zero gas tariff must not crash
        snap_zero_gas = SystemSnapshot(
            outdoor_temp=35.0,
            tariffs=make_default_tariffs(elec_cost_per_kwh=0.25, gas_cost_per_therm=0.0),
            spaces={"s1": SpaceCondition(current_temp=66.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0))},
        )
        plan_zero_gas = coord_gas.evaluate(snap_zero_gas)
        assert_dispatch_plan_invariants(self, plan_zero_gas, topo_gas, snap_zero_gas, cfg, label="zero_gas")

        # Negative electric tariff (wholesale surplus) must NOT drop space_hp_baseline_costs_per_mmbtu
        snap_neg_elec = SystemSnapshot(
            outdoor_temp=35.0,
            tariffs=make_default_tariffs(elec_cost_per_kwh=-0.05, gas_cost_per_therm=1.88),
            spaces={"s1": SpaceCondition(current_temp=66.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0))},
        )
        plan_neg_elec = coord_gas.evaluate(snap_neg_elec)
        assert_dispatch_plan_invariants(self, plan_neg_elec, topo_gas, snap_neg_elec, cfg, label="neg_elec")
        self.assertIn("s1", plan_neg_elec.diagnostics.space_hp_baseline_costs_per_mmbtu)
        self.assertEqual(plan_neg_elec.space_directives["s1"].active_delivery_unit_ids, ["hp1"])

        # Propane boiler with propane=0.0 and gas=1.88 must NOT fall back to gas price in compute_crossover_cop
        econ = EconomicsEngine()
        cop_star = econ.compute_crossover_cop(
            make_default_tariffs(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.88, propane_cost_per_gal=0.0),
            lp_boiler,
        )
        self.assertEqual(cop_star, float("inf"))

    def test_furnace_and_non_modulating_fossil_first_class_and_crossover_parity(self) -> None:
        """Furnace/Atmospheric/Steam producers must get first-class crossover, load_btu, lockout & ODU diversion."""
        odu = make_cold_climate_hp(producer_id="odu1", min_operational_temp_f=10.0)
        furnace = FurnaceProducer(
            id="f1",
            name="Gas Furnace",
            nominal_btu=80000.0,
            fuel_type=FuelType.NATURAL_GAS,
            rated_afue=0.92,
        )
        s1 = Space(
            id="s1",
            name="Downstairs",
            floor_area_sqft=1000.0,
            priority=5,
            emitters=[
                MiniSplitHead(id="hp1", producer_id="odu1", name="HP1", nominal_btu=18000.0),
                FurnaceRegister(id="reg1", producer_id="f1", name="Reg1"),
            ],
        )
        s2 = Space(
            id="s2",
            name="Sunroom",
            floor_area_sqft=400.0,
            priority=5,
            emitters=[MiniSplitHead(id="hp2", producer_id="odu1", name="HP2", nominal_btu=12000.0)],
        )
        topo = SystemTopology(producers=[odu, furnace], spaces=[s1, s2])
        cfg = CoordinatorConfig(heat_pump_min_temp_safety_band_f=2.0)
        coord = DualFuelCoordinator(topo, cfg)

        # 1. Baseline crossover responds to tariff (not hardcoded 41.4°F)
        t_cheap_gas = coord._compute_baseline_crossover_temp(
            SystemSnapshot(
                outdoor_temp=35.0,
                tariffs=make_default_tariffs(elec_cost_per_kwh=0.35, gas_cost_per_therm=1.00),
                spaces={},
            )
        )
        t_expensive_gas = coord._compute_baseline_crossover_temp(
            SystemSnapshot(
                outdoor_temp=35.0,
                tariffs=make_default_tariffs(elec_cost_per_kwh=0.12, gas_cost_per_therm=2.80),
                spaces={},
            )
        )
        self.assertGreater(t_cheap_gas, t_expensive_gas + 10.0)

        # 2. HP cold lockout on HP+Furnace records explanation AND positive estimated_load_btu
        snap_lock = SystemSnapshot(
            outdoor_temp=5.0,
            tariffs=make_default_tariffs(),
            spaces={
                "s1": SpaceCondition(current_temp=65.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
                "s2": SpaceCondition(current_temp=70.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
            },
        )
        plan_lock = coord.evaluate(snap_lock)
        assert_dispatch_plan_invariants(self, plan_lock, topo, snap_lock, cfg, label="furnace_hp_lockout")
        self.assertEqual(plan_lock.space_directives["s1"].active_delivery_unit_ids, ["reg1"])
        self.assertIn("lockout", plan_lock.space_directives["s1"].explanation.lower())
        self.assertGreater(plan_lock.producer_directives["f1"].estimated_load_btu, 0.0)

        # 3. ODU mode conflict diverts deep-recovery HP+Furnace space to Furnace so Sunroom can cool
        snap_conflict = SystemSnapshot(
            outdoor_temp=52.0,
            tariffs=make_default_tariffs(),
            spaces={
                "s1": SpaceCondition(current_temp=62.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
                "s2": SpaceCondition(current_temp=79.0, comfort=ComfortRange(heat_to=65.0, cool_to=74.0)),
            },
        )
        plan_conflict = coord.evaluate(snap_conflict)
        assert_dispatch_plan_invariants(self, plan_conflict, topo, snap_conflict, cfg, label="furnace_odu_diversion")
        self.assertEqual(plan_conflict.space_directives["s1"].active_delivery_unit_ids, ["reg1"])
        self.assertEqual(plan_conflict.space_directives["s2"].action, HvacAction.COOLING)

        # 4. Atmospheric and Steam boilers also report positive estimated_load_btu when active
        for prod in (
            AtmosphericBoilerProducer(id="atm", name="Atm", nominal_btu=100000.0, rated_afue=0.82),
            SteamBoilerProducer(id="stm", name="Steam", nominal_btu=100000.0, rated_afue=0.80),
        ):
            sp = Space(
                id="z",
                name="Zone",
                floor_area_sqft=1000.0,
                emitters=[HydronicEmitter(id="e1", producer_id=prod.id, name="Rad", zone_id="z1")],
            )
            t_p = SystemTopology(producers=[prod], spaces=[sp])
            sn = SystemSnapshot(
                outdoor_temp=25.0,
                tariffs=make_default_tariffs(),
                spaces={"z": SpaceCondition(current_temp=65.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0))},
            )
            pl = DualFuelCoordinator(t_p, cfg).evaluate(sn)
            assert_dispatch_plan_invariants(self, pl, t_p, sn, cfg, label=f"non_mod_{prod.id}")
            self.assertGreater(pl.producer_directives[prod.id].estimated_load_btu, 0.0)

        # 5. Multi-zone furnace crossover sign parity: when evaluate() dispatches furnace,
        #    space_crossover_temps[sid] must be >= outdoor_temp (within small tolerance)
        f4 = FurnaceProducer(id="f4", name="F4", nominal_btu=100000.0, rated_afue=0.92)
        odu4 = make_cold_climate_hp(producer_id="odu4")
        f_spaces = [
            Space(
                id=f"z{i}",
                name=f"Zone {i}",
                floor_area_sqft=500.0,
                emitters=[
                    MiniSplitHead(id=f"hp{i}", producer_id="odu4", name=f"HP{i}", nominal_btu=9000.0),
                    FurnaceRegister(id=f"reg{i}", producer_id="f4", name=f"Reg{i}"),
                ],
            )
            for i in range(4)
        ]
        topo4 = SystemTopology(producers=[odu4, f4], spaces=f_spaces)
        coord4 = DualFuelCoordinator(topo4, cfg)
        t_parity = make_default_tariffs(elec_cost_per_kwh=0.25, gas_cost_per_therm=1.60)
        for ot in (28.0, 32.0, 36.0, 40.0):
            sn4 = SystemSnapshot(
                outdoor_temp=ot,
                tariffs=t_parity,
                spaces={
                    sp.id: SpaceCondition(current_temp=67.5, comfort=ComfortRange(heat_to=68.0, cool_to=76.0))
                    for sp in f_spaces
                },
            )
            pl4 = coord4.evaluate(sn4)
            assert_dispatch_plan_invariants(self, pl4, topo4, sn4, cfg, label=f"furnace_parity_{ot}")
            for sp in f_spaces:
                xover = pl4.diagnostics.space_crossover_temps[sp.id]
                dispatched_furnace = pl4.space_directives[sp.id].active_delivery_unit_ids == [f"reg{sp.id[1:]}"]
                if dispatched_furnace:
                    self.assertGreaterEqual(
                        xover,
                        ot - 0.5,
                        f"At {ot}°F, {sp.id} dispatched furnace yet space_crossover_temps={xover}°F",
                    )

    def test_post_override_and_odu_shutoff_diagnostics_consistency(self) -> None:
        """Shortfall override must update space_cops to boiler eff; ODU shutoff must clear OFF space & refresh peer."""
        # 1. HP capacity shortfall switches drafty room to boiler -> space_cops must reflect boiler eff (<= 1.0)
        odu = make_cold_climate_hp(producer_id="odu1", nominal_btu=9000.0)
        boiler = make_mod_con_boiler(producer_id="b1", nominal_btu=100000.0, reset_mode=BoilerResetMode.FIXED)
        drafty = Space(
            id="drafty",
            name="Drafty Hall",
            floor_area_sqft=2500.0,
            envelope_score=2.0,
            emitters=[
                MiniSplitHead(id="d_hp", producer_id="odu1", name="D HP", nominal_btu=9000.0),
                HydronicEmitter(id="d_bb", producer_id="b1", name="D BB", zone_id="z1", design_gpm=6.0),
            ],
        )
        topo_sf = SystemTopology(producers=[odu, boiler], spaces=[drafty])
        cfg = CoordinatorConfig()
        snap_sf = SystemSnapshot(
            outdoor_temp=20.0,
            tariffs=make_default_tariffs(elec_cost_per_kwh=0.10, gas_cost_per_therm=2.50),
            spaces={"drafty": SpaceCondition(current_temp=62.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0))},
        )
        plan_sf = DualFuelCoordinator(topo_sf, cfg).evaluate(snap_sf)
        assert_dispatch_plan_invariants(self, plan_sf, topo_sf, snap_sf, cfg, label="shortfall_diag")
        if plan_sf.space_directives["drafty"].active_delivery_unit_ids == ["d_bb"]:
            self.assertLessEqual(plan_sf.diagnostics.space_cops["drafty"], 1.05)

        # 2. ODU conflict turns Space A OFF -> Space A has no stale cost/COP and peer Space B's cost refreshes
        odu2 = make_cold_climate_hp(producer_id="odu2", nominal_btu=24000.0)
        sa = Space(
            id="a",
            name="Room A",
            floor_area_sqft=400.0,
            priority=3,
            emitters=[MiniSplitHead(id="ha", producer_id="odu2", name="HA", nominal_btu=12000.0)],
        )
        sb = Space(
            id="b",
            name="Room B",
            floor_area_sqft=400.0,
            priority=9,
            emitters=[MiniSplitHead(id="hb", producer_id="odu2", name="HB", nominal_btu=12000.0)],
        )
        topo_odu = SystemTopology(producers=[odu2], spaces=[sa, sb])
        snap_odu = SystemSnapshot(
            outdoor_temp=50.0,
            tariffs=make_default_tariffs(),
            spaces={
                "a": SpaceCondition(current_temp=67.5, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
                "b": SpaceCondition(current_temp=79.0, comfort=ComfortRange(heat_to=65.0, cool_to=74.0)),
            },
        )
        plan_odu = DualFuelCoordinator(topo_odu, cfg).evaluate(snap_odu)
        assert_dispatch_plan_invariants(self, plan_odu, topo_odu, snap_odu, cfg, label="odu_shutoff_diag")
        self.assertEqual(plan_odu.space_directives["a"].action, HvacAction.OFF)
        self.assertNotIn("a", plan_odu.diagnostics.space_costs_per_mmbtu)
        self.assertNotIn("a", plan_odu.diagnostics.space_cops)

    def test_capacity_percentage_over_100_preserved_and_duplicate_x_safe(self) -> None:
        """Profile capacity_percentage > 100% must stay a percentage (1.05), not normalize to 1.0."""
        profile_data = {
            "producer_type": ProducerType.INVERTER_HEAT_PUMP.value,
            "model": "BoostHP",
            "nominal_heating_btu": 24000.0,
            "min_operational_temp_f": -13.0,
            "heating_performance": {
                "full_load_cop": {"47": 3.5, "17": 2.2},
                "part_load_cop": {"47": 4.2, "17": 2.8},
                "capacity_percentage": {"47": 105.0, "17": 84.0},
            },
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
            json.dump(profile_data, tf)
            path = tf.name
        try:
            prod = ProducerProfileFactory.load_from_json(path, producer_id="hp_boost")
            assert isinstance(prod, InverterHeatPumpProducer)
            self.assertAlmostEqual(prod.capacity_derate_curve[47.0], 1.05, places=4)
            self.assertAlmostEqual(prod.capacity_derate_curve[17.0], 0.84, places=4)
            self.assertAlmostEqual(prod.max_capacity_at(47.0), 25200.0, places=1)
        finally:
            os.unlink(path)

        # Duplicate x-coordinates in sequence must not ZeroDivisionError
        val = interpolate_points([(10.0, 2.0), (20.0, 3.0), (20.0, 3.5), (30.0, 4.0)], 20.0)
        self.assertGreaterEqual(val, 3.0)
        self.assertLessEqual(val, 3.5)

    def test_outdoor_unavailable_freeze_protection_and_offline_boiler(self) -> None:
        """outdoor_temp=None freeze protection engages all safe online emitters; offline boiler falls back to HP."""
        odu = make_cold_climate_hp(producer_id="odu1")
        boiler = make_mod_con_boiler(producer_id="b1")
        s = Space(
            id="s1",
            name="Main",
            floor_area_sqft=800.0,
            emitters=[
                MiniSplitHead(id="hp1", producer_id="odu1", name="HP1", nominal_btu=18000.0),
                HydronicEmitter(id="bb1", producer_id="b1", name="BB1", zone_id="z1"),
            ],
        )
        topo = SystemTopology(producers=[odu, boiler], spaces=[s])
        cfg = CoordinatorConfig(freeze_protection_temp_f=45.0)
        coord = DualFuelCoordinator(topo, cfg)

        # Freeze protection + outdoor_temp=None -> engage ALL online emitters (both boiler & HP)
        snap_frz = SystemSnapshot(
            outdoor_temp=None,
            tariffs=make_default_tariffs(),
            spaces={"s1": SpaceCondition(current_temp=41.0, comfort=ComfortRange(heat_to=None, cool_to=None))},
        )
        plan_frz = coord.evaluate(snap_frz)
        assert_dispatch_plan_invariants(self, plan_frz, topo, snap_frz, cfg, label="outdoor_none_freeze")
        self.assertEqual(set(plan_frz.space_directives["s1"].active_delivery_unit_ids), {"hp1", "bb1"})

        # Offline boiler + outdoor_temp=None -> falls back cleanly to online HP
        boiler_off = make_mod_con_boiler(producer_id="b1")
        boiler_off.offline = True
        topo_off = SystemTopology(producers=[odu, boiler_off], spaces=[s])
        snap_off = SystemSnapshot(
            outdoor_temp=None,
            tariffs=make_default_tariffs(),
            spaces={"s1": SpaceCondition(current_temp=65.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0))},
        )
        plan_off = DualFuelCoordinator(topo_off, cfg).evaluate(snap_off)
        assert_dispatch_plan_invariants(self, plan_off, topo_off, snap_off, cfg, label="outdoor_none_boiler_off")
        self.assertEqual(plan_off.space_directives["s1"].active_delivery_unit_ids, ["hp1"])

    def test_placeholder_secondary_hydronic_capacity_apportions_primary_elements(self) -> None:
        """A placeholder SECONDARY hydronic emitter (elements=()) must apportion PRIMARY's elements, not 35k BTU."""
        boiler = make_mod_con_boiler(producer_id="b1", reset_mode=BoilerResetMode.FIXED)
        pb = Space(
            id="pb",
            name="Primary",
            floor_area_sqft=400.0,
            shared_boiler_role=SharedBoilerRole.PRIMARY,
            emitters=[
                HydronicEmitter(
                    id="pb_b",
                    producer_id="b1",
                    name="PB BB",
                    zone_id="z2",
                    design_gpm=3.5,
                    elements=(HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=20.0),),
                )
            ],
        )
        gb = Space(
            id="gb",
            name="Secondary",
            floor_area_sqft=400.0,
            shared_boiler_role=SharedBoilerRole.SECONDARY,
            emitters=[HydronicEmitter(id="gb_b", producer_id="b1", name="GB BB", zone_id="z2", elements=())],
        )
        topo = SystemTopology(producers=[boiler], spaces=[pb, gb])
        coord = DualFuelCoordinator(topo, CoordinatorConfig())
        snap = SystemSnapshot(
            outdoor_temp=10.0,
            tariffs=make_default_tariffs(),
            spaces={
                "pb": SpaceCondition(current_temp=66.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
                "gb": SpaceCondition(current_temp=66.0, comfort=ComfortRange(heat_to=68.0, cool_to=76.0)),
            },
        )
        gb_cap = coord._emitters_capacity_btu(gb, list(gb.emitters), snap, hp_cap_btu=0.0)
        pb_cap = coord._emitters_capacity_btu(pb, list(pb.emitters), snap, hp_cap_btu=0.0)
        # Placeholder SECONDARY must NOT default to the uncalibrated 35,000 BTU/hr fallback
        self.assertLess(gb_cap, pb_cap)
        self.assertLess(gb_cap, 10000.0)


class TestProblemSpaceStructuralArmor(unittest.TestCase):
    """Proactive structural armor: coordinate descent oracle, continuity sweeps, thermal trajectories."""

    def test_coordinate_descent_matches_exact_solver_on_coalition_and_shared_zone(self) -> None:
        """Coordinate descent fallback must match exact optimum on multi-zone coalition + shared-zone topologies."""
        odu1 = make_cold_climate_hp(producer_id="odu1", nominal_btu=24000.0)
        odu2 = make_cold_climate_hp(producer_id="odu2", nominal_btu=18000.0)
        boiler = make_mod_con_boiler(producer_id="b1", nominal_btu=100000.0, reset_mode=BoilerResetMode.DEMAND_RAMP)
        spaces = [
            Space(
                id="ff",
                name="First Floor",
                floor_area_sqft=1000.0,
                emitters=[
                    MiniSplitHead(id="ff_hp", producer_id="odu1", name="FF HP", nominal_btu=12000.0),
                    HydronicEmitter(id="ff_b", producer_id="b1", name="FF BB", zone_id="z1"),
                ],
            ),
            Space(
                id="pb",
                name="Primary BR",
                floor_area_sqft=450.0,
                shared_boiler_role=SharedBoilerRole.PRIMARY,
                emitters=[
                    MiniSplitHead(id="pb_hp", producer_id="odu1", name="PB HP", nominal_btu=9000.0),
                    HydronicEmitter(id="pb_b", producer_id="b1", name="PB BB", zone_id="z2"),
                ],
            ),
            Space(
                id="gb",
                name="Guest BR",
                floor_area_sqft=350.0,
                shared_boiler_role=SharedBoilerRole.SECONDARY,
                emitters=[
                    MiniSplitHead(id="gb_hp", producer_id="odu2", name="GB HP", nominal_btu=9000.0),
                    HydronicEmitter(id="gb_b", producer_id="b1", name="GB BB", zone_id="z2"),
                ],
            ),
            Space(
                id="loft",
                name="Loft",
                floor_area_sqft=400.0,
                emitters=[
                    MiniSplitHead(id="l_hp", producer_id="odu2", name="L HP", nominal_btu=9000.0),
                    HydronicEmitter(id="l_b", producer_id="b1", name="L BB", zone_id="z3"),
                ],
            ),
        ]
        topo = SystemTopology(producers=[odu1, odu2, boiler], spaces=spaces)
        cfg = CoordinatorConfig()
        coord = DualFuelCoordinator(topo, cfg)
        tariffs = make_default_tariffs()

        for ot in (22.0, 32.0, 42.0):
            snap = SystemSnapshot(
                outdoor_temp=ot,
                tariffs=tariffs,
                spaces={
                    sp.id: SpaceCondition(current_temp=66.5, comfort=ComfortRange(heat_to=68.0, cool_to=76.0))
                    for sp in spaces
                },
            )
            exact_plan = coord.evaluate(snap)
            with patch.object(coordinator_mod, "_EXACT_SOLVER_MAX_COMBINATIONS", 2):
                cd_plan = coord.evaluate(snap)
            assert_dispatch_plan_invariants(self, cd_plan, topo, snap, cfg, label=f"cd_ot={ot}")
            for sp in spaces:
                self.assertEqual(
                    cd_plan.space_directives[sp.id].active_delivery_unit_ids,
                    exact_plan.space_directives[sp.id].active_delivery_unit_ids,
                    f"Coordinate descent diverged from exact solver on {sp.id} at {ot}°F",
                )

    def test_curve_and_hydronic_continuity_and_energy_conservation_sweeps(self) -> None:
        """Fine-step sweeps verify COP monotonicity/continuity and hydronic mass-flow energy conservation."""
        hp = make_cold_climate_hp(producer_id="odu1")
        # Outdoor temperature sweep (-10°F to 60°F): COP monotonically non-decreasing
        prev_cop = 0.0
        for t in range(-10, 61):
            c = hp.cop_at_load(float(t), load_fraction=0.5, odu_load_fraction=0.5)
            self.assertGreaterEqual(c, prev_cop - 1e-6, f"HP COP dropped at outdoor={t}°F ({c} < {prev_cop})")
            prev_cop = c

        # Load-fraction sweep (0.05 to 1.0 at 35°F): no abrupt upward jump across min_modulation_ratio
        lfs = [i / 20.0 for i in range(1, 21)]
        cops = [hp.cop_at_load(35.0, load_fraction=lf, odu_load_fraction=lf) for lf in lfs]
        for idx in range(1, len(cops)):
            jump = abs(cops[idx] - cops[idx - 1])
            self.assertLess(jump, 0.5, f"Abrupt COP cliff between lf={lfs[idx - 1]} and {lfs[idx]}: {jump}")

        # Hydronic element solver conservation: Q == 500 * gpm * dt (within tolerance) across supply sweep
        elements = (
            HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=31.0),
            HydronicElement(
                emitter_type=EmitterType.KICKSPACE,
                rated_btu_at_180f=12045.0,
                fan_speed_factor=0.85,
                aquastat_cutin_f=110.0,
            ),
        )
        prev_q = 0.0
        for t_sup in [90.0 + 0.5 * i for i in range(181)]:  # 90°F -> 180°F
            q, dt = solve_elements_output_and_delta_t(elements, supply_temp_f=t_sup, room_temp_f=68.0, flow_gpm=4.2)
            self.assertGreaterEqual(q, prev_q - 1.0, f"Non-monotonic hydronic output at T_sup={t_sup}")
            if dt < (t_sup - 68.0) - 0.01:
                self.assertAlmostEqual(q, 500.0 * 4.2 * dt, delta=25.0)
            prev_q = q

    def test_multi_step_closed_loop_thermal_trajectory_stability(self) -> None:
        """5-min closed-loop Euler simulation across setback recovery -> demand-ramp -> plateau -> TOU peak."""
        odu = make_cold_climate_hp(producer_id="odu1", nominal_btu=24000.0)
        boiler = make_mod_con_boiler(producer_id="b1", nominal_btu=100000.0, reset_mode=BoilerResetMode.DEMAND_RAMP)
        space = Space(
            id="ff",
            name="First Floor",
            floor_area_sqft=1000.0,
            envelope_score=4.0,
            thermal_mass=3.0,
            emitters=[
                MiniSplitHead(id="hp1", producer_id="odu1", name="HP1", nominal_btu=18000.0),
                HydronicEmitter(
                    id="bb1",
                    producer_id="b1",
                    name="BB1",
                    zone_id="z1",
                    design_gpm=4.2,
                    elements=(HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=40.0),),
                ),
            ],
        )
        topo = SystemTopology(producers=[odu, boiler], spaces=[space])
        cfg = CoordinatorConfig()
        coord = DualFuelCoordinator(topo, cfg)
        tariffs = make_default_tariffs(
            elec_cost_per_kwh=0.22,
            gas_cost_per_therm=1.88,
            tou_peak_rate=0.45,
            tou_peak_start_hour=16,
            tou_peak_end_hour=20,
        )

        room_temp = 62.0  # Starting from morning setback
        boiler_call_mins = 0.0
        dt_hr = 5.0 / 60.0
        source_history: list[str] = []

        for step in range(36):  # 3 hours (14:00 -> 17:00, crossing 16:00 TOU peak)
            hour = 14 + (step * 5) // 60
            snap = SystemSnapshot(
                outdoor_temp=34.0,
                tariffs=tariffs,
                spaces={"ff": SpaceCondition(current_temp=room_temp, comfort=ComfortRange(heat_to=68.0, cool_to=76.0))},
                boiler_call_minutes={"b1": boiler_call_mins},
                current_hour=hour,
            )
            plan = coord.evaluate(snap)
            assert_dispatch_plan_invariants(self, plan, topo, snap, cfg, label=f"traj_step={step}_h={hour}")
            s_dir = plan.space_directives["ff"]

            # Simple Euler heat balance
            q_loss = space.estimated_heat_loss_btu_per_hr(room_temp, 34.0)
            q_in = 0.0
            if s_dir.action == HvacAction.HEATING:
                if "bb1" in s_dir.active_delivery_unit_ids:
                    q_in += plan.producer_directives["b1"].estimated_load_btu
                    boiler_call_mins += 5.0
                else:
                    boiler_call_mins = 0.0
                if "hp1" in s_dir.active_delivery_unit_ids:
                    q_in += min(18000.0, odu.max_capacity_at(34.0))
            else:
                boiler_call_mins = 0.0
            room_temp += (q_in - q_loss) * dt_hr / space.thermal_capacitance_btu_per_f
            room_temp = min(room_temp, 68.4)  # Thermostat cuts off once satisfied

            src = "+".join(sorted(s_dir.active_delivery_unit_ids)) if s_dir.action == HvacAction.HEATING else "idle"
            source_history.append(src)

        # Room must reach comfort target without rapid source chattering
        self.assertGreaterEqual(room_temp, 67.5)
        # Count back-and-forth source flips (excluding idle); expect smooth transitions (<= 4 flips over 3h + TOU)
        active_sources = [s for s in source_history if s != "idle"]
        flips = sum(1 for a, b in zip(active_sources, active_sources[1:]) if a != b)
        self.assertLessEqual(flips, 4, f"Excessive source chattering over 3h trajectory: {source_history}")


if __name__ == "__main__":
    unittest.main()
