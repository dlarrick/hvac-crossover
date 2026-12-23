"""Main DualFuelCoordinator facade and central evaluation pipeline."""

from typing import Any

from .config import CoordinatorConfig
from .engines.arbitrator import ArbitratorEngine
from .engines.economics import EconomicsEngine
from .engines.recovery import RecoveryEngine
from .models.delivery import DeliveryUnit, HydronicEmitter, MiniSplitHead
from .models.enums import (
    BoilerResetMode,
    HvacAction,
    HvacMode,
    ProducerType,
    RecoveryMode,
    SharedBoilerRole,
    SystemPhase,
)
from .models.plan import Diagnostics, DispatchPlan, ProducerDirective, SpaceDirective
from .models.producers import InverterHeatPumpProducer, ModulatingBoilerProducer
from .models.snapshot import SystemSnapshot
from .models.spaces import ComfortRange, Space, SpaceCondition
from .models.tariffs import TariffSchedule
from .models.topology import SystemTopology


class DualFuelCoordinator:
    """
    Central coordination service and facade for dual-fuel HVAC systems.
    Evaluates ground-truth environmental and space conditions to produce
    actionable hardware directives and explainable telemetry.
    """

    def __init__(
        self,
        topology: SystemTopology,
        config: CoordinatorConfig | None = None,
    ):
        self.topology = topology
        self.config = config or CoordinatorConfig()
        self.economics = EconomicsEngine()
        self.recovery = RecoveryEngine(self.config)
        self.arbitrator = ArbitratorEngine(self.config)

    def evaluate(self, snapshot: SystemSnapshot) -> DispatchPlan:
        """
        Evaluates the ground-truth snapshot and generates a DispatchPlan.
        """
        space_directives: dict[str, SpaceDirective] = {}
        producer_directives: dict[str, ProducerDirective] = {}
        explanations: list[str] = []

        # 1. Determine Macro System Phase
        system_phase = self.recovery.determine_system_phase(snapshot.spaces, self.topology)

        # 2. Find primary boiler for crossover calculations
        boiler_producers = [
            p
            for p in self.topology.producers
            if p.producer_type
            in (
                ProducerType.MODULATING_BOILER,
                ProducerType.ATMOSPHERIC_BOILER,
                ProducerType.STEAM_BOILER,
            )
        ]
        primary_boiler = boiler_producers[0] if boiler_producers else None

        # Calculate general economic crossover temp for telemetry
        crossover_temp = 41.4  # Default fallback
        hp_producers = [p for p in self.topology.producers if p.producer_type == ProducerType.INVERTER_HEAT_PUMP]
        if primary_boiler and hp_producers:
            t_cross = self.economics.compute_crossover_temperature(
                tariffs=snapshot.tariffs,
                odu=hp_producers[0],
                boiler=primary_boiler,
                telemetry=snapshot.telemetry,
            )
            if t_cross is not None:
                crossover_temp = t_cross

        # 3. Initial Space Demand Assessment
        candidate_space_modes: dict[str, HvacMode] = {}
        candidate_emitters: dict[str, list[str]] = {}
        target_temps: dict[str, float | None] = {}
        requested_boiler_zones: set[tuple[str, str]] = set()

        space_costs: dict[str, float] = {}
        space_cops: dict[str, float] = {}
        space_crossover_temps: dict[str, float] = {}
        space_hp_load_fractions: dict[str, float] = {}

        # Pre-pass: classify demand per space (OFF / COOL / HEAT) and identify active callers
        outdoor_unavailable = snapshot.outdoor_temp is None
        heating_spaces: list[Space] = []
        actively_calling_heat_ids: set[str] = set()
        plateau_heating_ids: set[str] = set()
        space_losses: dict[str, float] = {}
        space_required_rates: dict[str, float] = {}
        space_pullups: dict[str, float] = {}
        space_indoor_temps: dict[str, float] = {}
        space_override_reasons: dict[str, str] = {}

        for space in self.topology.spaces:
            cond = snapshot.spaces.get(space.id)
            indoor_ref = cond.current_temp if cond is not None else 68.0
            space_indoor_temps[space.id] = indoor_ref
            if not cond:
                candidate_space_modes[space.id] = HvacMode.OFF
                candidate_emitters[space.id] = []
                target_temps[space.id] = None
                continue

            # Check window interlocks for passive ventilation
            if cond.window_open and self.config.passive_ventilation_override:
                candidate_space_modes[space.id] = HvacMode.OFF
                candidate_emitters[space.id] = []
                target_temps[space.id] = None
                space_override_reasons[space.id] = "Paused (window open)"
                explanations.append(f"Space '{space.name}' delivery units turned OFF due to open window/skylight.")
                continue

            demands_heat_active = cond.verified_demands_heat()
            demands_cool_active = cond.verified_demands_cool()
            demands_heat = demands_heat_active
            demands_cool = demands_cool_active
            if not demands_heat and not demands_cool:
                if snapshot.outdoor_temp is not None:
                    # Let emitters' own thermostats control cycling. Use a
                    # reasonable mode depending on outdoor temperature.
                    demands_cool = cond.comfort.demands_cool(snapshot.outdoor_temp)
                    demands_heat = cond.comfort.demands_heat(snapshot.outdoor_temp)
                else:
                    # Without outdoor temperature, preserve standby only when comfort bounds
                    # explicitly specify single-mode heating or cooling; keep HEAT_COOL idle.
                    demands_heat = cond.comfort.heat_to is not None and cond.comfort.cool_to is None
                    demands_cool = cond.comfort.cool_to is not None and cond.comfort.heat_to is None

            # Cooling Demand
            if demands_cool:
                candidate_space_modes[space.id] = HvacMode.COOL
                target_temps[space.id] = cond.comfort.cool_to
                cooling_heads = [e for e in space.emitters if isinstance(e, MiniSplitHead)]
                candidate_emitters[space.id] = [e.id for e in cooling_heads]
                continue

            # Heating Demand
            if demands_heat:
                candidate_space_modes[space.id] = HvacMode.HEAT
                target_temps[space.id] = cond.comfort.heat_to
                heating_spaces.append(space)
                if demands_heat_active:
                    actively_calling_heat_ids.add(space.id)
                if demands_heat_active or cond.verified_maintains_heat(self.config.deadband_maintenance_buffer_f):
                    plateau_heating_ids.add(space.id)
                if snapshot.outdoor_temp is not None:
                    q_loss = space.estimated_heat_loss_btu_per_hr(cond.current_temp, snapshot.outdoor_temp)
                    deficit = cond.verified_heat_deficit()
                    horizon = max(0.25, self.config.recovery_horizon_hours)
                    pullup_btu = space.thermal_capacitance_btu_per_f * deficit / horizon
                    q_req = q_loss + pullup_btu
                    space_losses[space.id] = q_loss
                    space_pullups[space.id] = pullup_btu
                    space_required_rates[space.id] = q_req
                else:
                    space_losses[space.id] = 0.0
                    space_pullups[space.id] = 0.0
                    space_required_rates[space.id] = 0.0

        odu_load_fractions: dict[str, float] = {}
        capacity_peer_ids: set[str] = set()
        coalition_spaces_by_boiler: dict[str, list[Space]] = {}
        if outdoor_unavailable:
            explanations.append(
                "Outdoor temperature unavailable; failing safe to non-ambient-limited heating where available."
            )
            for space in heating_spaces:
                space_override_reasons[space.id] = "Outdoor temp unavailable"
                non_hp_emitters = [
                    e
                    for e in space.emitters
                    if (prod := self.topology.get_producer(e.producer_id)) is not None
                    and not isinstance(prod, InverterHeatPumpProducer)
                ]
                if non_hp_emitters:
                    winning_type = type(non_hp_emitters[0])
                    selected_emitters = [e for e in non_hp_emitters if isinstance(e, winning_type)]
                else:
                    selected_emitters = [e for e in space.emitters if isinstance(e, MiniSplitHead)]
                    if selected_emitters:
                        explanations.append(
                            f"Space '{space.name}' has no non-ambient-limited heating source; "
                            "allowing heat pump fallback without outdoor temperature verification."
                        )
                candidate_emitters[space.id] = [e.id for e in selected_emitters]
                for e in selected_emitters:
                    if isinstance(e, HydronicEmitter):
                        requested_boiler_zones.add((e.producer_id, e.zone_id))
        else:
            assert snapshot.outdoor_temp is not None
            # Precompute available HP capacity (ODU-shared), space load fractions, and per-ODU load fractions
            hp_caps_btu: dict[str, float] = {}
            capacity_peer_ids = (
                actively_calling_heat_ids if actively_calling_heat_ids else {s.id for s in heating_spaces}
            )
            for space in heating_spaces:
                hp_cap = self._space_available_hp_capacity_btu(
                    space=space,
                    outdoor_temp_f=snapshot.outdoor_temp,
                    calling_space_ids=capacity_peer_ids | {space.id},
                )
                hp_caps_btu[space.id] = hp_cap
                if hp_cap > 0:
                    lf = min(1.0, space_required_rates[space.id] / hp_cap)
                else:
                    lf = 1.0
                space_hp_load_fractions[space.id] = round(lf, 3)

            odu_load_fractions = self._compute_odu_load_fractions(
                heating_spaces=heating_spaces,
                actively_calling_heat_ids=plateau_heating_ids,
                space_required_rates=space_required_rates,
                outdoor_temp_f=snapshot.outdoor_temp,
            )

            # 3A. Multi-Zone Modulating Boiler Coalition Evaluation (Top-Down Fixed-Point Pruning)
            coalition_boiler_eval = self._evaluate_boiler_coalitions(
                heating_spaces=heating_spaces,
                actively_calling_heat_ids=actively_calling_heat_ids,
                plateau_heating_ids=plateau_heating_ids,
                snapshot=snapshot,
                space_required_rates=space_required_rates,
                space_hp_load_fractions=space_hp_load_fractions,
                odu_load_fractions=odu_load_fractions,
                out_coalition_spaces=coalition_spaces_by_boiler,
            )

            # Identify shared boiler zones where an actively calling SECONDARY space
            # suffers a true HP capacity shortfall or lockout and needs the shared boiler zone.
            secondary_needs_shared_zone: set[tuple[str, str]] = set()
            for space in heating_spaces:
                if space.id not in actively_calling_heat_ids or space.shared_boiler_role != SharedBoilerRole.SECONDARY:
                    continue
                hp_cap = hp_caps_btu.get(space.id, 0.0)
                q_loss = space_losses[space.id]
                net_hp = hp_cap - q_loss
                hp_rise = (
                    net_hp / space.thermal_capacitance_btu_per_f
                    if space.thermal_capacitance_btu_per_f > 0
                    else float("inf")
                )
                if hp_cap <= 0.0 or net_hp <= 0.0 or hp_rise < self.config.min_progress_rate_f_per_hr:
                    for e in space.emitters:
                        if isinstance(e, HydronicEmitter):
                            secondary_needs_shared_zone.add((e.producer_id, e.zone_id))

            # 3B. Per-Space Emitter Selection, Capacity Shortfall & Comfort Lever
            for space in heating_spaces:
                cond = snapshot.spaces[space.id]
                q_loss = space_losses[space.id]
                q_req = space_required_rates[space.id]
                lf = space_hp_load_fractions[space.id]
                actively_calling = space.id in actively_calling_heat_ids

                # Build per-emitter cost ranking using load-interpolated HP COP & coalition boiler economics
                ranked = self._rank_space_emitters_with_coalition(
                    space=space,
                    snapshot=snapshot,
                    load_btu=q_req,
                    load_fraction=lf,
                    coalition_eval=coalition_boiler_eval.get(space.id),
                    odu_load_fractions=odu_load_fractions,
                )
                if not ranked:
                    continue

                best_emitter, best_cost, best_eff = ranked[0]
                if best_cost == float("inf"):
                    candidate_space_modes[space.id] = HvacMode.OFF
                    candidate_emitters[space.id] = []
                    space_override_reasons[space.id] = "HP cold lockout"
                    explanations.append(
                        f"Space '{space.name}' heating unavailable: all delivery units locked out "
                        f"due to low outdoor temperature ({snapshot.outdoor_temp:.1f}°F)."
                    )
                    continue

                space_costs[space.id] = round(best_cost, 2)
                space_cops[space.id] = round(best_eff, 2)
                ranked_by_id = {em.id: (c, ef) for em, c, ef in ranked}

                # Start with all viable (non-locked-out) emitters of the winning type
                winning_type = type(best_emitter)
                all_of_type = [
                    e
                    for e in space.emitters
                    if isinstance(e, winning_type) and ranked_by_id.get(e.id, (float("inf"), 0.0))[0] != float("inf")
                ]
                selected_emitters = list(all_of_type)

                # Comfort lever (RAPID_ALL_SOURCES) and true capacity-shortfall override.
                if cond.recovery_mode == RecoveryMode.RAPID_ALL_SOURCES and cond.comfort.demands_heat(
                    cond.current_temp
                ):
                    all_viable = self._viable_heating_emitters_for_space(space, snapshot, actively_calling_heat_ids)
                    if all_viable:
                        selected_emitters = all_viable
                        space_override_reasons[space.id] = "Rapid recovery"
                        explanations.append(
                            f"Space '{space.name}' rapid recovery active: engaging all viable heating sources."
                        )
                elif actively_calling:
                    # If a SECONDARY space on our shared zone has an HP shortfall/lockout,
                    # force this calling PRIMARY space onto boiler-only so dual-producer or HP
                    # does not prematurely satisfy the shared thermostat and starve SECONDARY.
                    forced_shared_hydronics = [
                        e
                        for e in space.emitters
                        if space.shared_boiler_role == SharedBoilerRole.PRIMARY
                        and isinstance(e, HydronicEmitter)
                        and (e.producer_id, e.zone_id) in secondary_needs_shared_zone
                    ]
                    if forced_shared_hydronics:
                        selected_emitters = forced_shared_hydronics
                        first_cost, first_eff = ranked_by_id.get(forced_shared_hydronics[0].id, (best_cost, best_eff))
                        space_costs[space.id] = round(first_cost, 2)
                        space_cops[space.id] = round(first_eff, 2)
                        space_override_reasons[space.id] = "Supporting shared zone"
                        explanations.append(
                            f"Space '{space.name}' dispatched boiler-only on shared zone "
                            f"'{forced_shared_hydronics[0].zone_id}' to support secondary space with HP shortfall."
                        )
                    else:
                        # Check true physical capacity shortfall: unable to sustain setpoint
                        # or make nontrivial progress. For DEMAND_RAMP boilers, distinguish
                        # instantaneous cold-start output (`primary_cap`) from sustainable
                        # ramped output (`sustained_cap` at `demand_ramp_max_temp_f`) so a
                        # 150k boiler starting at 135°F is never switched off and deadlocked at t=0.
                        primary_cap = self._emitters_capacity_btu(
                            space=space,
                            emitters=selected_emitters,
                            snapshot=snapshot,
                            hp_cap_btu=hp_caps_btu.get(space.id, 0.0),
                            use_max_ramp=False,
                        )
                        sustained_cap = self._emitters_capacity_btu(
                            space=space,
                            emitters=selected_emitters,
                            snapshot=snapshot,
                            hp_cap_btu=hp_caps_btu.get(space.id, 0.0),
                            use_max_ramp=True,
                        )
                        net_btu = primary_cap - q_loss
                        sustained_net = sustained_cap - q_loss
                        sustained_rise = (
                            sustained_net / space.thermal_capacitance_btu_per_f
                            if space.thermal_capacitance_btu_per_f > 0
                            else float("inf")
                        )
                        permanent_shortfall = (
                            sustained_net <= 0.0 or sustained_rise < self.config.min_progress_rate_f_per_hr
                        )
                        transient_ramp_deficit = (not permanent_shortfall) and net_btu <= 0.0
                        if permanent_shortfall or transient_ramp_deficit:
                            alt_emitters = [
                                e
                                for e in self._viable_heating_emitters_for_space(
                                    space, snapshot, actively_calling_heat_ids
                                )
                                if not isinstance(e, winning_type)
                            ]
                            if alt_emitters:
                                alt_cap = self._emitters_capacity_btu(
                                    space=space,
                                    emitters=alt_emitters,
                                    snapshot=snapshot,
                                    hp_cap_btu=hp_caps_btu.get(space.id, 0.0),
                                    use_max_ramp=True,
                                )
                                alt_net = alt_cap - q_loss
                                alt_rise = (
                                    alt_net / space.thermal_capacitance_btu_per_f
                                    if space.thermal_capacitance_btu_per_f > 0
                                    else float("inf")
                                )
                                if (
                                    permanent_shortfall
                                    and alt_net > 0.0
                                    and alt_rise >= self.config.min_progress_rate_f_per_hr
                                ):
                                    selected_emitters = alt_emitters
                                    alt_cost, alt_eff = ranked_by_id.get(alt_emitters[0].id, (best_cost, best_eff))
                                    space_costs[space.id] = round(alt_cost, 2)
                                    space_cops[space.id] = round(alt_eff, 2)
                                    space_override_reasons[space.id] = (
                                        "HP capacity shortfall"
                                        if winning_type is MiniSplitHead
                                        else "Boiler capacity shortfall"
                                    )
                                    explanations.append(
                                        f"Space '{space.name}' capacity shortfall on primary source "
                                        f"({sustained_cap:.0f} BTU/hr vs {q_loss:.0f} BTU/hr load, "
                                        f"{sustained_rise:.2f}°F/hr): switched to higher-capacity alternative."
                                    )
                                else:
                                    # Keep primary source active (allowing demand-ramp boilers to ramp!)
                                    # while supplementing with alternative heating sources.
                                    selected_emitters = list(selected_emitters) + alt_emitters
                                    space_override_reasons[space.id] = (
                                        "HP capacity shortfall"
                                        if winning_type is MiniSplitHead
                                        else "Boiler capacity shortfall"
                                    )
                                    explanations.append(
                                        f"Space '{space.name}' capacity shortfall ({primary_cap:.0f} BTU/hr vs "
                                        f"{q_loss:.0f} BTU/hr load): engaging supplemental heating sources."
                                    )

                candidate_emitters[space.id] = [e.id for e in selected_emitters]
                for e in selected_emitters:
                    if isinstance(e, HydronicEmitter):
                        requested_boiler_zones.add((e.producer_id, e.zone_id))

                # If any heat pump head in space was locked out by low temperature, explain:
                if any(isinstance(e, HydronicEmitter) for e in selected_emitters):
                    for e in space.emitters:
                        if isinstance(e, MiniSplitHead):
                            prod = self.topology.get_producer(e.producer_id)
                            if isinstance(prod, InverterHeatPumpProducer) and not prod.is_within_envelope(
                                snapshot.outdoor_temp, self.config.heat_pump_min_temp_safety_band_f
                            ):
                                space_override_reasons.setdefault(space.id, "HP cold lockout")
                                effective_cutoff = prod.effective_min_temp_f(
                                    self.config.heat_pump_min_temp_safety_band_f
                                )
                                explanations.append(
                                    f"Heat pump '{prod.name}' locked out: outdoor temperature "
                                    f"{snapshot.outdoor_temp:.1f}°F "
                                    f"is below safe operational threshold {effective_cutoff:.1f}°F "
                                    f"({prod.min_operational_temp_f:.1f}°F envelope + "
                                    f"{self.config.heat_pump_min_temp_safety_band_f:.1f}°F safety band). "
                                    f"Dispatched hydronic heat."
                                )
                                break

        # 4. Shared Hydronic Zone Valve Arbitration
        approved_boiler_zones, vetoed_secondaries, boiler_explanations = self.arbitrator.arbitrate_shared_boiler_zones(
            requested_boiler_zones=requested_boiler_zones,
            topology=self.topology,
            space_conditions=snapshot.spaces,
            candidate_emitters=candidate_emitters,
        )
        explanations.extend(boiler_explanations)

        for secondary, zone_key, primary_name in vetoed_secondaries:
            self._decide_secondary_space_fallback(
                secondary=secondary,
                zone_key=zone_key,
                primary_name=primary_name,
                snapshot=snapshot,
                candidate_emitters=candidate_emitters,
                candidate_space_modes=candidate_space_modes,
                space_costs=space_costs,
                space_cops=space_cops,
                explanations=explanations,
                load_fraction=space_hp_load_fractions.get(secondary.id),
                odu_load_fractions=odu_load_fractions,
                space_override_reasons=space_override_reasons,
            )

        # 5. Multi-Split ODU Mode Conflict Arbitration
        if self.config.enforce_odu_mode_locks:
            pre_odu_modes = dict(candidate_space_modes)
            pre_odu_emitters = {k: list(v) for k, v in candidate_emitters.items()}
            (
                resolved_modes,
                candidate_emitters,
                approved_boiler_zones,
                odu_explanations,
            ) = self.arbitrator.arbitrate_odu_modes(
                requested_space_modes=candidate_space_modes,
                topology=self.topology,
                space_conditions=snapshot.spaces,
                candidate_emitters=candidate_emitters,
                requested_boiler_zones=approved_boiler_zones,
            )
            explanations.extend(odu_explanations)
            for sid in self.topology.spaces:
                if resolved_modes.get(sid.id) != pre_odu_modes.get(sid.id) or candidate_emitters.get(
                    sid.id
                ) != pre_odu_emitters.get(sid.id):
                    space_override_reasons.setdefault(sid.id, "ODU mode conflict")
        else:
            resolved_modes = candidate_space_modes

        # 5B. Option 1A Instantaneous Per-Space Economic Crossover Temperatures
        heating_space_ids = {s.id for s in heating_spaces}
        odu_peer_space_ids_by_odu: dict[str, set[str]] = {}
        if not outdoor_unavailable and heating_spaces:
            for prod in self.topology.producers:
                if not isinstance(prod, InverterHeatPumpProducer):
                    continue
                odu_spaces = [
                    sp
                    for sp in heating_spaces
                    if any(isinstance(em, MiniSplitHead) and em.producer_id == prod.id for em in sp.emitters)
                ]
                if not odu_spaces:
                    continue
                calling_on_odu = [sp for sp in odu_spaces if sp.id in plateau_heating_ids]
                peers = calling_on_odu if calling_on_odu else odu_spaces
                odu_peer_space_ids_by_odu[prod.id] = {sp.id for sp in peers}

        for space in self.topology.spaces:
            in_heating = (not outdoor_unavailable) and (space.id in heating_space_ids)
            sp_boiler_spaces: dict[str, list[Space]] = {}
            sp_boiler_emitters: dict[str, list[HydronicEmitter]] = {}
            sp_boiler_rts: dict[str, dict[str, float]] = {}

            if in_heating and space.id in plateau_heating_ids:
                space_mod_boiler_ids = {
                    e.producer_id
                    for e in space.emitters
                    if isinstance(e, HydronicEmitter)
                    and isinstance(self.topology.get_producer(e.producer_id), ModulatingBoilerProducer)
                }
                for b_id in space_mod_boiler_ids:
                    coal = coalition_spaces_by_boiler.get(b_id) or []
                    peers_for_boiler = list(coal) if any(sp.id == space.id for sp in coal) else list(coal) + [space]
                    open_zones = {
                        e.zone_id
                        for sp in peers_for_boiler
                        for e in sp.emitters
                        if isinstance(e, HydronicEmitter) and e.producer_id == b_id
                    }
                    b_emitters, b_rts = self._collect_open_zone_emitters_and_temps(
                        boiler_id=b_id,
                        open_zone_ids=open_zones,
                        snapshot=snapshot,
                    )
                    if b_emitters:
                        sp_boiler_spaces[b_id] = peers_for_boiler
                        sp_boiler_emitters[b_id] = b_emitters
                        sp_boiler_rts[b_id] = b_rts

            space_xover = self.economics.compute_space_crossover_temperature(
                space=space,
                tariffs=snapshot.tariffs,
                topology=self.topology,
                indoor_temp_f=space_indoor_temps.get(space.id, 68.0),
                telemetry=snapshot.telemetry,
                part_load=True,
                pullup_btu=space_pullups.get(space.id, 0.0) if in_heating else 0.0,
                space_pullups=space_pullups if in_heating else None,
                space_indoor_temps=space_indoor_temps if in_heating else None,
                hp_peer_space_ids=capacity_peer_ids if in_heating else None,
                odu_peer_space_ids_by_odu=odu_peer_space_ids_by_odu if in_heating else None,
                boiler_coalition_spaces=sp_boiler_spaces or None,
                boiler_coalition_emitters=sp_boiler_emitters or None,
                boiler_room_temps_by_zone=sp_boiler_rts or None,
                boiler_call_minutes=snapshot.boiler_call_minutes if in_heating else None,
                use_dynamic_hp_load_fraction=in_heating,
            )
            if space_xover is not None:
                space_crossover_temps[space.id] = space_xover

        # 6. Build Space Directives
        for space in self.topology.spaces:
            cond = snapshot.spaces.get(space.id)
            final_mode = resolved_modes.get(space.id, HvacMode.OFF)
            emitter_ids = candidate_emitters.get(space.id, [])
            target = target_temps.get(space.id)

            if cond and cond.window_open and self.config.passive_ventilation_override:
                action = HvacAction.PASSIVE_VENTILATION
                final_mode = HvacMode.OFF
                emitter_ids = []
            elif final_mode == HvacMode.HEAT:
                if cond and cond.comfort.is_satisfied_heating(
                    cond.current_temp, self.config.deadband_maintenance_buffer_f
                ):
                    action = HvacAction.IDLE
                else:
                    action = HvacAction.HEATING
            elif final_mode in (HvacMode.COOL, HvacMode.DRY):
                if cond and cond.comfort.is_satisfied_cooling(
                    cond.current_temp, self.config.deadband_maintenance_buffer_f
                ):
                    action = HvacAction.IDLE
                else:
                    action = HvacAction.COOLING
            else:
                action = HvacAction.OFF

            # Resolve primary producer from first active emitter and check multi-source status
            active_producer_id = None
            active_emitter_types: set[type] = set()
            for e in space.emitters:
                if e.id in emitter_ids:
                    if active_producer_id is None:
                        active_producer_id = e.producer_id
                    active_emitter_types.add(type(e))

            is_supplemental = len(active_emitter_types) > 1
            recovery_mode = cond.recovery_mode if cond else RecoveryMode.AUTO
            deficit = cond.verified_heat_deficit() if cond else 0.0
            q_loss = space_losses.get(space.id, 0.0)
            q_req = space_required_rates.get(space.id, 0.0)
            in_recovery = (action == HvacAction.HEATING) and (
                recovery_mode == RecoveryMode.RAPID_ALL_SOURCES
                or deficit >= self.config.recovery_delta_threshold_f
                or (deficit >= 1.5 and q_req >= 1.5 * max(q_loss, 1.0))
            )

            # Pithy explanation: unusual circumstances & non-active states only
            if action == HvacAction.PASSIVE_VENTILATION:
                space_expl = "Paused (window open)"
            elif action == HvacAction.IDLE:
                space_expl = "Idle (satisfied)"
            else:
                space_expl = space_override_reasons.get(space.id, "")

            space_directives[space.id] = SpaceDirective(
                space_id=space.id,
                action=action,
                hvac_mode=final_mode,
                target_temp=target,
                active_delivery_unit_ids=emitter_ids,
                active_producer_id=active_producer_id,
                explanation=space_expl,
                supplemental_active=is_supplemental,
                recovery_mode=recovery_mode,
                in_recovery=in_recovery,
            )

        if system_phase == SystemPhase.PLATEAU_MAINTENANCE and any(d.in_recovery for d in space_directives.values()):
            system_phase = SystemPhase.SETBACK_RECOVERY

        # 7. Build Producer Directives
        odu_operational_modes: dict[str, str] = {}
        for producer in self.topology.producers:
            if producer.producer_type == ProducerType.INVERTER_HEAT_PUMP:
                # Check low ambient operational envelope lockout when outdoor temp is known
                if (
                    snapshot.outdoor_temp is not None
                    and isinstance(producer, InverterHeatPumpProducer)
                    and not producer.is_within_envelope(
                        snapshot.outdoor_temp, self.config.heat_pump_min_temp_safety_band_f
                    )
                ):
                    odu_operational_modes[producer.id] = HvacMode.OFF.value
                    producer_directives[producer.id] = ProducerDirective(
                        producer_id=producer.id,
                        operational_mode=HvacMode.OFF,
                        is_active=False,
                    )
                    continue

                # Find mode of active heads on this ODU
                active_modes = []
                for s in self.topology.get_spaces_for_producer(producer.id):
                    s_dir = space_directives.get(s.id)
                    if not s_dir or s_dir.hvac_mode == HvacMode.OFF:
                        continue
                    has_active_head = any(
                        e.id in s_dir.active_delivery_unit_ids
                        for e in s.emitters
                        if isinstance(e, MiniSplitHead) and e.producer_id == producer.id
                    )
                    if has_active_head:
                        active_modes.append(s_dir.hvac_mode)

                active_modes = [m for m in active_modes if m != HvacMode.OFF]
                odu_mode = active_modes[0] if active_modes else HvacMode.OFF
                is_active = odu_mode != HvacMode.OFF
                odu_operational_modes[producer.id] = odu_mode.value

                producer_directives[producer.id] = ProducerDirective(
                    producer_id=producer.id,
                    operational_mode=odu_mode,
                    is_active=is_active,
                )
            elif isinstance(producer, ModulatingBoilerProducer):
                active_zones = [zone_id for b_id, zone_id in approved_boiler_zones if b_id == producer.id]
                is_active = len(active_zones) > 0

                active_load_btu = 0.0
                for s in self.topology.get_spaces_for_producer(producer.id):
                    s_dir = space_directives.get(s.id)
                    if not s_dir or s_dir.hvac_mode == HvacMode.OFF:
                        continue
                    if any(
                        isinstance(e, HydronicEmitter)
                        and e.producer_id == producer.id
                        and e.id in s_dir.active_delivery_unit_ids
                        for e in s.emitters
                    ):
                        active_load_btu += space_required_rates.get(s.id, 0.0)

                active_ems, room_temps_by_zone = self._collect_open_zone_emitters_and_temps(
                    boiler_id=producer.id,
                    open_zone_ids=set(active_zones),
                    snapshot=snapshot,
                )
                call_mins = float(snapshot.boiler_call_minutes.get(producer.id, 0.0))
                hydronic_state = producer.estimate_hydronic_state(
                    active_emitters=active_ems if is_active else None,
                    outdoor_temp_f=snapshot.outdoor_temp,
                    room_temps_by_zone=room_temps_by_zone or None,
                    call_minutes=call_mins,
                    load_btu=active_load_btu if (is_active and not outdoor_unavailable) else None,
                )

                producer_directives[producer.id] = ProducerDirective(
                    producer_id=producer.id,
                    operational_mode=HvacMode.HEAT if is_active else HvacMode.OFF,
                    is_active=is_active,
                    active_zones=active_zones,
                    estimated_load_btu=round(hydronic_state.total_output_btu, 1),
                    estimated_supply_temp_f=round(hydronic_state.supply_temp_f, 1),
                    estimated_return_temp_f=round(hydronic_state.return_temp_f, 1),
                    estimated_efficiency=round(hydronic_state.efficiency, 3),
                    condensing_state=hydronic_state.condensing_state,
                    boiler_call_minutes=round(call_mins, 1),
                )
            else:
                # Atmospheric Boiler / Steam Boiler / Furnace producer
                active_zones = [zone_id for b_id, zone_id in approved_boiler_zones if b_id == producer.id]
                active_load_btu = 0.0
                has_active_emitter = False
                for s in self.topology.get_spaces_for_producer(producer.id):
                    s_dir = space_directives.get(s.id)
                    if not s_dir or s_dir.hvac_mode == HvacMode.OFF:
                        continue
                    if any(e.producer_id == producer.id and e.id in s_dir.active_delivery_unit_ids for e in s.emitters):
                        has_active_emitter = True
                        active_load_btu += space_required_rates.get(s.id, 0.0)
                is_active = len(active_zones) > 0 or has_active_emitter
                if hasattr(producer, "efficiency_at"):
                    eff = producer.efficiency_at(
                        load_btu=active_load_btu if (is_active and not outdoor_unavailable) else None
                    )
                else:
                    eff = getattr(producer, "rated_afue", 0.80)
                producer_directives[producer.id] = ProducerDirective(
                    producer_id=producer.id,
                    operational_mode=HvacMode.HEAT if is_active else HvacMode.OFF,
                    is_active=is_active,
                    active_zones=active_zones,
                    estimated_efficiency=round(eff, 3),
                )

        # 8. Assemble Diagnostics
        boiler_supply_temps = {
            p_id: p_dir.estimated_supply_temp_f
            for p_id, p_dir in producer_directives.items()
            if p_dir.estimated_supply_temp_f is not None
        }
        boiler_return_temps = {
            p_id: p_dir.estimated_return_temp_f
            for p_id, p_dir in producer_directives.items()
            if p_dir.estimated_return_temp_f is not None
        }
        boiler_efficiencies = {
            p_id: p_dir.estimated_efficiency
            for p_id, p_dir in producer_directives.items()
            if p_dir.estimated_efficiency is not None
        }
        boiler_condensing_states = {
            p_id: p_dir.condensing_state
            for p_id, p_dir in producer_directives.items()
            if p_dir.condensing_state is not None
        }

        if space_crossover_temps:
            active_weights: list[tuple[float, float]] = []
            all_weights: list[tuple[float, float]] = []
            for space in self.topology.spaces:
                if space.id not in space_crossover_temps:
                    continue
                xover = space_crossover_temps[space.id]
                weight = space.ua_factor
                all_weights.append((xover, weight))
                cond = snapshot.spaces.get(space.id)
                window_blocked = bool(cond and cond.window_open and self.config.passive_ventilation_override)
                if cond is not None and cond.comfort.heat_to is not None and not window_blocked:
                    active_weights.append((xover, weight))

            chosen = active_weights or all_weights
            total_weight = sum(w for _, w in chosen)
            if total_weight > 0:
                crossover_temp = sum(x * w for x, w in chosen) / total_weight

        # Recompute diagnostic ODU load fractions strictly from spaces actually dispatched to HPs
        dispatched_hp_spaces = [
            s
            for s in heating_spaces
            if s.id in space_directives
            and space_directives[s.id].hvac_mode == HvacMode.HEAT
            and any(
                isinstance(e, MiniSplitHead) and e.id in space_directives[s.id].active_delivery_unit_ids
                for e in s.emitters
            )
        ]
        diagnostic_odu_load_fractions = (
            self._compute_odu_load_fractions(
                heating_spaces=dispatched_hp_spaces,
                actively_calling_heat_ids=plateau_heating_ids,
                space_required_rates=space_required_rates,
                outdoor_temp_f=snapshot.outdoor_temp,
                active_emitter_ids_by_space={
                    s_id: set(s_dir.active_delivery_unit_ids) for s_id, s_dir in space_directives.items()
                },
            )
            if snapshot.outdoor_temp is not None
            else {}
        )

        diagnostics = Diagnostics(
            economic_crossover_temp=round(crossover_temp, 1),
            system_phase=system_phase,
            odu_modes=odu_operational_modes,
            space_costs_per_mmbtu=space_costs,
            space_cops=space_cops,
            space_crossover_temps=space_crossover_temps,
            space_hp_load_fractions=space_hp_load_fractions,
            odu_load_fractions=diagnostic_odu_load_fractions,
            boiler_supply_temps=boiler_supply_temps,
            boiler_return_temps=boiler_return_temps,
            boiler_efficiencies=boiler_efficiencies,
            boiler_condensing_states=boiler_condensing_states,
            outdoor_temp_unavailable=outdoor_unavailable,
            explanations=explanations,
        )

        return DispatchPlan(
            space_directives=space_directives,
            producer_directives=producer_directives,
            diagnostics=diagnostics,
        )

    def _space_available_hp_capacity_btu(
        self,
        space: Space,
        outdoor_temp_f: float,
        calling_space_ids: set[str],
    ) -> float:
        """
        Estimates total available heating capacity (BTU/hr) from all within-envelope
        mini-split heads in `space`, accounting for ODU outdoor-temperature derating
        and multi-head capacity sharing across currently calling spaces on the same ODU.
        """
        total_cap = 0.0
        for emitter in space.emitters:
            if not isinstance(emitter, MiniSplitHead):
                continue
            odu = self.topology.get_producer(emitter.producer_id)
            if not isinstance(odu, InverterHeatPumpProducer):
                continue
            if not odu.is_within_envelope(outdoor_temp_f, self.config.heat_pump_min_temp_safety_band_f):
                continue
            odu_cap = odu.max_capacity_at(outdoor_temp_f)
            if odu_cap <= 0:
                continue

            # Sum nominal BTU of all heads on this ODU in calling spaces
            total_calling_nominal = 0.0
            for peer in self.topology.spaces:
                if peer.id not in calling_space_ids:
                    continue
                for peer_em in peer.emitters:
                    if isinstance(peer_em, MiniSplitHead) and peer_em.producer_id == odu.id:
                        total_calling_nominal += max(0.0, peer_em.nominal_btu)

            if total_calling_nominal > odu_cap and total_calling_nominal > 0:
                head_cap = emitter.nominal_btu * (odu_cap / total_calling_nominal)
            else:
                head_cap = min(emitter.nominal_btu, odu_cap)
            total_cap += max(0.0, head_cap)
        return total_cap

    def _viable_heating_emitters_for_space(
        self,
        space: Space,
        snapshot: SystemSnapshot,
        actively_calling_heat_ids: set[str],
    ) -> list[DeliveryUnit]:
        """
        Returns all heating delivery units in `space` currently within safe operating
        envelopes and physically usable (excluding shared boiler zones whose PRIMARY
        space is not calling for heat).
        """
        viable: list[DeliveryUnit] = []
        for emitter in space.emitters:
            producer = self.topology.get_producer(emitter.producer_id)
            if isinstance(producer, InverterHeatPumpProducer):
                if producer.is_within_envelope(snapshot.outdoor_temp, self.config.heat_pump_min_temp_safety_band_f):
                    viable.append(emitter)
            elif isinstance(emitter, HydronicEmitter) and producer is not None:
                if self._is_hydronic_zone_available_for_coalition(space, emitter, actively_calling_heat_ids):
                    viable.append(emitter)
            elif producer is not None:
                viable.append(emitter)
        return viable

    def _collect_open_zone_emitters_and_temps(
        self,
        boiler_id: str,
        open_zone_ids: set[str],
        snapshot: SystemSnapshot,
    ) -> tuple[list[HydronicEmitter], dict[str, float]]:
        """
        Collects canonical physical emitters and blended room temperatures for each open
        `(boiler_id, zone_id)`.

        For a shared zone (multiple spaces on one physical zone valve), water circulates
        through the entire zone regardless of which rooms are calling:
        - Room temperature averages all known spaces on that shared zone.
        - Physical `elements` are attributed once per physical zone (preferring PRIMARY
          space emitters so shared zones are never double-counted when PRIMARY and
          SECONDARY call simultaneously).
        """
        canonical_emitters: list[HydronicEmitter] = []
        room_temps_by_zone: dict[str, float] = {}

        for zid in sorted(open_zone_ids):
            zone_spaces = self.topology.get_shared_hydronic_spaces(boiler_id, zid)
            temps = [snapshot.spaces[s.id].current_temp for s in zone_spaces if s.id in snapshot.spaces]
            if temps:
                room_temps_by_zone[zid] = sum(temps) / len(temps)

            if len(zone_spaces) > 1:
                primary_ems = [
                    e
                    for s in zone_spaces
                    if s.shared_boiler_role == SharedBoilerRole.PRIMARY
                    for e in s.emitters
                    if isinstance(e, HydronicEmitter) and e.producer_id == boiler_id and e.zone_id == zid
                ]
                if primary_ems:
                    canonical_emitters.extend(primary_ems)
                else:
                    # Fallback if no PRIMARY role assigned: take first emitter on zone
                    for s in zone_spaces:
                        found = [
                            e
                            for e in s.emitters
                            if isinstance(e, HydronicEmitter) and e.producer_id == boiler_id and e.zone_id == zid
                        ]
                        if found:
                            canonical_emitters.extend(found)
                            break
            else:
                for s in zone_spaces:
                    for e in s.emitters:
                        if isinstance(e, HydronicEmitter) and e.producer_id == boiler_id and e.zone_id == zid:
                            canonical_emitters.append(e)

        return canonical_emitters, room_temps_by_zone

    def _compute_odu_load_fractions(
        self,
        heating_spaces: list[Space],
        actively_calling_heat_ids: set[str],
        space_required_rates: dict[str, float],
        outdoor_temp_f: float,
        active_emitter_ids_by_space: dict[str, set[str]] | None = None,
    ) -> dict[str, float]:
        """
        Computes per-ODU compressor load fraction (0.0 to 1.0) independently for each
        within-envelope inverter heat pump ODU:
        - Uses actively calling spaces on THAT ODU when any exist, otherwise all heating
          (plateau/deadband) spaces on THAT ODU so an active call on ODU1 never drops ODU2.
        - Excludes locked-out ODUs and caps each indoor head's contribution at `head.nominal_btu`.
        """
        odu_load_fractions: dict[str, float] = {}
        safety_band = self.config.heat_pump_min_temp_safety_band_f

        for prod in self.topology.producers:
            if not isinstance(prod, InverterHeatPumpProducer):
                continue
            if not prod.is_within_envelope(outdoor_temp_f, safety_band_f=safety_band):
                continue
            max_cap = prod.max_capacity_at(outdoor_temp_f)
            if max_cap <= 0:
                continue

            odu_spaces: list[Space] = []
            for space in heating_spaces:
                allowed_ids = active_emitter_ids_by_space.get(space.id) if active_emitter_ids_by_space else None
                has_head_on_odu = any(
                    isinstance(e, MiniSplitHead)
                    and e.producer_id == prod.id
                    and (allowed_ids is None or e.id in allowed_ids)
                    for e in space.emitters
                )
                if has_head_on_odu:
                    odu_spaces.append(space)

            if not odu_spaces:
                continue

            calling_on_odu = [s for s in odu_spaces if s.id in actively_calling_heat_ids]
            peers = calling_on_odu if calling_on_odu else odu_spaces

            odu_demand = 0.0
            for space in peers:
                allowed_ids = active_emitter_ids_by_space.get(space.id) if active_emitter_ids_by_space else None
                viable_heads: list[MiniSplitHead] = []
                for e in space.emitters:
                    if not isinstance(e, MiniSplitHead):
                        continue
                    if allowed_ids is not None and e.id not in allowed_ids:
                        continue
                    head_odu = self.topology.get_producer(e.producer_id)
                    if isinstance(head_odu, InverterHeatPumpProducer) and head_odu.is_within_envelope(
                        outdoor_temp_f, safety_band_f=safety_band
                    ):
                        viable_heads.append(e)

                total_head_nom = sum(max(1.0, h.nominal_btu) for h in viable_heads)
                if total_head_nom <= 0:
                    continue
                req_btu = space_required_rates.get(space.id, 0.0)
                for head in viable_heads:
                    if head.producer_id == prod.id:
                        share = max(1.0, head.nominal_btu) / total_head_nom
                        head_demand = min(req_btu * share, max(0.0, head.nominal_btu))
                        odu_demand += head_demand

            odu_load_fractions[prod.id] = round(min(1.0, max(0.0, odu_demand / max_cap)), 3)

        return odu_load_fractions

    def _emitters_capacity_btu(
        self,
        space: Space,
        emitters: list[DeliveryUnit],
        snapshot: SystemSnapshot,
        hp_cap_btu: float,
        use_max_ramp: bool = False,
    ) -> float:
        """Estimates heating capacity (BTU/hr) for a selected list of emitters in `space`.

        When `use_max_ramp=True`, evaluates DEMAND_RAMP modulating boilers at their sustainable
        `demand_ramp_max_temp_f` rather than cold-start `call_minutes` supply temp.
        """
        cond = snapshot.spaces.get(space.id)
        room_temp = cond.current_temp if cond else 68.0
        total_cap = 0.0
        has_hp = False
        for emitter in emitters:
            if isinstance(emitter, MiniSplitHead):
                has_hp = True
            elif isinstance(emitter, HydronicEmitter):
                prod = self.topology.get_producer(emitter.producer_id)
                if isinstance(prod, ModulatingBoilerProducer):
                    if use_max_ramp and prod.effective_reset_mode == BoilerResetMode.DEMAND_RAMP:
                        t_sup = prod.demand_ramp_max_temp_f
                    else:
                        call_mins = float(snapshot.boiler_call_minutes.get(prod.id, 0.0))
                        t_sup = prod.estimate_supply_temperature(
                            active_emitters=[emitter],
                            outdoor_temp_f=snapshot.outdoor_temp,
                            call_minutes=call_mins,
                        )
                    q_out, _ = emitter.estimate_output_and_delta_t(t_sup, room_temp_f=room_temp)
                    if prod.nominal_btu > 0:
                        q_out = min(q_out, prod.nominal_btu * prod.rated_afue)
                    total_cap += q_out
                elif prod is not None:
                    total_cap += prod.nominal_btu * getattr(prod, "rated_afue", 0.82)
            else:
                prod = self.topology.get_producer(emitter.producer_id)
                if prod is not None:
                    total_cap += prod.nominal_btu * getattr(prod, "rated_afue", 0.80)
        if has_hp:
            total_cap += hp_cap_btu
        return total_cap

    def _is_hydronic_zone_available_for_coalition(
        self,
        space: Space,
        emitter: HydronicEmitter,
        actively_calling_heat_ids: set[str],
    ) -> bool:
        """True if `space` can legitimately open its hydronic zone valve in a boiler coalition."""
        if space.shared_boiler_role != SharedBoilerRole.SECONDARY:
            return True
        shared = self.topology.get_shared_hydronic_spaces(emitter.producer_id, emitter.zone_id)
        if len(shared) <= 1:
            return True
        primaries = [p for p in shared if p.shared_boiler_role == SharedBoilerRole.PRIMARY]
        return any(p.id in actively_calling_heat_ids for p in primaries)

    def _evaluate_boiler_coalitions(
        self,
        heating_spaces: list[Space],
        actively_calling_heat_ids: set[str],
        snapshot: SystemSnapshot,
        space_required_rates: dict[str, float],
        space_hp_load_fractions: dict[str, float],
        odu_load_fractions: dict[str, float] | None = None,
        out_coalition_spaces: dict[str, list[Space]] | None = None,
        plateau_heating_ids: set[str] | None = None,
    ) -> dict[str, dict[str, tuple[float, float]]]:
        """
        Solves multi-zone modulating boiler interdependence via top-down fixed-point pruning.
        Returns mapping: space_id -> {boiler_id: (cost_per_mmbtu, efficiency)} for spaces
        that survive in a multi-zone (or single-zone) boiler coalition.
        """
        result: dict[str, dict[str, tuple[float, float]]] = {}

        # Actively calling and plateau-maintaining spaces participate in boiler coalitions;
        # SECONDARY shared-zone spaces still require their PRIMARY to be actively calling.
        coalition_candidate_ids = plateau_heating_ids if plateau_heating_ids is not None else actively_calling_heat_ids
        active_spaces = [s for s in heating_spaces if s.id in coalition_candidate_ids]
        if not active_spaces:
            return result

        mod_boilers = [p for p in self.topology.producers if isinstance(p, ModulatingBoilerProducer)]
        for boiler in mod_boilers:
            eligible: list[Space] = []
            for s in active_spaces:
                hydronics = [
                    e
                    for e in s.emitters
                    if isinstance(e, HydronicEmitter)
                    and e.producer_id == boiler.id
                    and self._is_hydronic_zone_available_for_coalition(s, e, actively_calling_heat_ids)
                ]
                if hydronics:
                    eligible.append(s)

            if not eligible:
                continue

            coalition = list(eligible)
            call_mins = float(snapshot.boiler_call_minutes.get(boiler.id, 0.0))

            final_cost = float("inf")
            final_eff = boiler.rated_afue
            while coalition:
                open_zone_ids = {
                    e.zone_id
                    for s in coalition
                    for e in s.emitters
                    if isinstance(e, HydronicEmitter) and e.producer_id == boiler.id
                }
                coalition_emitters, room_temps_by_zone = self._collect_open_zone_emitters_and_temps(
                    boiler_id=boiler.id,
                    open_zone_ids=open_zone_ids,
                    snapshot=snapshot,
                )
                total_load = sum(space_required_rates[s.id] for s in coalition)

                b_state = boiler.estimate_hydronic_state(
                    active_emitters=coalition_emitters,
                    outdoor_temp_f=snapshot.outdoor_temp,
                    room_temps_by_zone=room_temps_by_zone,
                    call_minutes=call_mins,
                    load_btu=total_load,
                )
                b_eff = b_state.efficiency
                b_cost = boiler.cost_per_mmbtu_at_efficiency(snapshot.tariffs, b_eff)

                # Evaluate each member's alternative (e.g. HP) cost using the ODU load fraction
                # it would actually experience if it left the boiler coalition while remaining
                # coalition members stayed on the boiler (monotone as coalition shrinks).
                coalition_ids = {s.id for s in coalition}
                non_coalition_active_ids = coalition_candidate_ids - coalition_ids

                next_coalition: list[Space] = []
                for s in coalition:
                    leave_peer_ids = non_coalition_active_ids | {s.id}
                    leave_spaces = [sp for sp in heating_spaces if sp.id in leave_peer_ids]
                    leave_odu_lfs = (
                        self._compute_odu_load_fractions(
                            heating_spaces=leave_spaces,
                            actively_calling_heat_ids=leave_peer_ids,
                            space_required_rates=space_required_rates,
                            outdoor_temp_f=snapshot.outdoor_temp,
                        )
                        if snapshot.outdoor_temp is not None
                        else odu_load_fractions
                    )
                    alt_tel = dict(snapshot.telemetry)
                    if leave_odu_lfs:
                        alt_tel["odu_load_fractions"] = leave_odu_lfs
                    best_alt = float("inf")
                    for e in s.emitters:
                        if e.producer_id == boiler.id:
                            continue
                        c, _ = self.economics.evaluate_delivery_unit_cost(
                            delivery_unit=e,
                            outdoor_temp_f=snapshot.outdoor_temp,
                            tariffs=snapshot.tariffs,
                            topology=self.topology,
                            load_btu=space_required_rates[s.id],
                            telemetry=alt_tel,
                            part_load=True,
                            safety_band_f=self.config.heat_pump_min_temp_safety_band_f,
                            load_fraction=space_hp_load_fractions[s.id],
                        )
                        if c < best_alt:
                            best_alt = c
                    if b_cost <= best_alt:
                        next_coalition.append(s)

                # Cascade shared-zone pruning so any SECONDARY whose PRIMARY dropped out
                # also leaves the coalition.
                next_ids = {s.id for s in next_coalition}
                next_calling_ids = next_ids & actively_calling_heat_ids
                next_coalition = [
                    s
                    for s in next_coalition
                    if any(
                        isinstance(e, HydronicEmitter)
                        and e.producer_id == boiler.id
                        and self._is_hydronic_zone_available_for_coalition(s, e, next_calling_ids)
                        for e in s.emitters
                    )
                ]
                if len(next_coalition) == len(coalition):
                    final_cost = b_cost
                    final_eff = b_eff
                    break
                coalition = next_coalition

            if out_coalition_spaces is not None:
                out_coalition_spaces[boiler.id] = list(coalition)
            for s in coalition:
                result.setdefault(s.id, {})[boiler.id] = (final_cost, final_eff)

        return result

    def _rank_space_emitters_with_coalition(
        self,
        space: Space,
        snapshot: SystemSnapshot,
        load_btu: float,
        load_fraction: float,
        coalition_eval: dict[str, tuple[float, float]] | None,
        odu_load_fractions: dict[str, float] | None = None,
    ) -> list[tuple[DeliveryUnit, float, float]]:
        """Ranks space emitters using load-interpolated HP COP and joint coalition boiler economics."""
        cond = snapshot.spaces.get(space.id)
        ranked: list[tuple[DeliveryUnit, float, float]] = []
        for emitter in space.emitters:
            if (
                coalition_eval is not None
                and isinstance(emitter, HydronicEmitter)
                and emitter.producer_id in coalition_eval
            ):
                cost, eff = coalition_eval[emitter.producer_id]
            else:
                tel = dict(snapshot.telemetry)
                if odu_load_fractions:
                    tel["odu_load_fractions"] = odu_load_fractions
                if isinstance(emitter, HydronicEmitter) and cond is not None:
                    tel["room_temps_by_zone"] = {emitter.zone_id: cond.current_temp}
                cost, eff = self.economics.evaluate_delivery_unit_cost(
                    delivery_unit=emitter,
                    outdoor_temp_f=snapshot.outdoor_temp,
                    tariffs=snapshot.tariffs,
                    topology=self.topology,
                    load_btu=load_btu,
                    telemetry=tel,
                    part_load=True,
                    safety_band_f=self.config.heat_pump_min_temp_safety_band_f,
                    load_fraction=load_fraction,
                )
            ranked.append((emitter, cost, eff))

        ranked.sort(key=lambda x: x[1])
        return ranked

    def _decide_secondary_space_fallback(
        self,
        secondary: Space,
        zone_key: tuple[str, str],
        primary_name: str,
        snapshot: SystemSnapshot,
        candidate_emitters: dict[str, list[str]],
        candidate_space_modes: dict[str, HvacMode],
        space_costs: dict[str, float],
        space_cops: dict[str, float],
        explanations: list[str],
        load_fraction: float | None = None,
        odu_load_fractions: dict[str, float] | None = None,
        space_override_reasons: dict[str, str] | None = None,
    ) -> None:
        """
        Decide and apply alternative heating emitter fallback for a secondary space
        whose shared boiler zone call was vetoed because the primary space was not calling.
        """
        boiler_id, zone_id = zone_key
        cond = snapshot.spaces.get(secondary.id)
        if not cond or not cond.verified_maintains_heat(self.config.deadband_maintenance_buffer_f):
            if not candidate_emitters.get(secondary.id):
                candidate_space_modes[secondary.id] = HvacMode.OFF
            explanations.append(
                f"Shared hydronic zone '{zone_id}' call cancelled: Secondary space '{secondary.name}' "
                f"is satisfied and primary space '{primary_name}' is not calling."
            )
            return

        # If secondary space already retained viable non-boiler emitters (e.g. from supplementation),
        # preserve them rather than overwriting.
        if candidate_emitters.get(secondary.id):
            explanations.append(
                f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                f"is satisfied / not calling. Secondary space '{secondary.name}' continues on remaining emitter(s)."
            )
            return

        if snapshot.outdoor_temp is None:
            non_vetoed = [
                e
                for e in secondary.emitters
                if not (isinstance(e, HydronicEmitter) and (e.producer_id, e.zone_id) == zone_key)
                and self.topology.get_producer(e.producer_id) is not None
            ]
            non_hp_alts = [
                e
                for e in non_vetoed
                if not isinstance(self.topology.get_producer(e.producer_id), InverterHeatPumpProducer)
            ]
            chosen_alts = non_hp_alts if non_hp_alts else [e for e in non_vetoed if isinstance(e, MiniSplitHead)]
            if chosen_alts:
                winning_type = type(chosen_alts[0])
                all_of_type = [e for e in chosen_alts if isinstance(e, winning_type)]
                candidate_emitters[secondary.id] = [e.id for e in all_of_type]
                candidate_space_modes[secondary.id] = HvacMode.HEAT
                explanations.append(
                    f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                    f"is satisfied / not calling. Secondary space '{secondary.name}' falling back to "
                    f"alternative emitter '{all_of_type[0].id}' (outdoor temperature unavailable)."
                )
            else:
                candidate_space_modes[secondary.id] = HvacMode.OFF
                explanations.append(
                    f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                    f"is satisfied / not calling. Secondary space '{secondary.name}' heating unavailable "
                    f"(no alternative emitters available)."
                )
            return

        load_btu = secondary.estimated_heat_loss_btu_per_hr(cond.current_temp, snapshot.outdoor_temp)
        fallback_tel = dict(snapshot.telemetry)
        if odu_load_fractions:
            fallback_tel["odu_load_fractions"] = odu_load_fractions
        ranked = self.economics.rank_space_emitters_by_cost(
            space=secondary,
            outdoor_temp_f=snapshot.outdoor_temp,
            tariffs=snapshot.tariffs,
            topology=self.topology,
            load_btu=load_btu,
            telemetry=fallback_tel,
            part_load=True,
            safety_band_f=self.config.heat_pump_min_temp_safety_band_f,
            load_fraction=load_fraction,
        )
        viable_alts = [
            (unit, cost, eff)
            for unit, cost, eff in ranked
            if not (isinstance(unit, HydronicEmitter) and (unit.producer_id, unit.zone_id) == zone_key)
            and cost != float("inf")
        ]

        if viable_alts:
            best_unit, best_cost, best_eff = viable_alts[0]
            winning_type = type(best_unit)
            viable_ids = {u.id for u, _, _ in viable_alts}
            all_of_type = [e for e in secondary.emitters if isinstance(e, winning_type) and e.id in viable_ids]
            candidate_emitters[secondary.id] = [e.id for e in all_of_type]
            candidate_space_modes[secondary.id] = HvacMode.HEAT
            space_costs[secondary.id] = round(best_cost, 2)
            space_cops[secondary.id] = round(best_eff, 2)
            if space_override_reasons is not None:
                space_override_reasons[secondary.id] = "Shared boiler unavailable"
            explanations.append(
                f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                f"is satisfied / not calling. Secondary space '{secondary.name}' falling back to "
                f"alternative emitter '{best_unit.id}' (delivered cost ${best_cost:.2f}/MMBtu)."
            )
        else:
            if not candidate_emitters.get(secondary.id):
                candidate_space_modes[secondary.id] = HvacMode.OFF
            if space_override_reasons is not None:
                space_override_reasons[secondary.id] = "Shared boiler unavailable"
            explanations.append(
                f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                f"is satisfied / not calling. Secondary space '{secondary.name}' heating unavailable "
                f"(no viable alternative emitters within operational limits)."
            )

    def evaluate_conditions(
        self,
        outdoor_temp: float | None,
        tariffs: TariffSchedule,
        spaces: dict[str, dict[str, Any]],
        solar_export_watts: float = 0.0,
        elec_rate_override: float | None = None,
        current_hour: int | None = None,
        boiler_call_minutes: dict[str, float] | None = None,
    ) -> DispatchPlan:
        """
        Convenience keyword-argument evaluation method that constructs a SystemSnapshot internally.
        """
        space_conditions: dict[str, SpaceCondition] = {}
        for s_id, s_data in spaces.items():
            current_temp = float(s_data["current"])
            comfort = ComfortRange(
                heat_to=s_data.get("heat_to"),
                cool_to=s_data.get("cool_to"),
            )
            window_open = bool(s_data.get("window_open", False))
            occupied = bool(s_data.get("occupied", True))
            raw_rec = s_data.get("recovery_mode", RecoveryMode.AUTO)
            rec_mode = raw_rec if isinstance(raw_rec, RecoveryMode) else RecoveryMode(str(raw_rec))
            raw_conf_range = s_data.get("temp_confidence_range")
            conf_range: tuple[float, float] | None = (
                (float(raw_conf_range[0]), float(raw_conf_range[1]))
                if isinstance(raw_conf_range, tuple | list) and len(raw_conf_range) == 2
                else None
            )
            space_conditions[s_id] = SpaceCondition(
                current_temp=current_temp,
                comfort=comfort,
                window_open=window_open,
                occupied=occupied,
                recovery_mode=rec_mode,
                temp_confidence_range=conf_range,
            )

        snapshot = SystemSnapshot(
            outdoor_temp=outdoor_temp,
            tariffs=tariffs,
            spaces=space_conditions,
            solar_export_watts=solar_export_watts,
            elec_rate_override=elec_rate_override,
            current_hour=current_hour,
            boiler_call_minutes=dict(boiler_call_minutes) if boiler_call_minutes else {},
        )
        return self.evaluate(snapshot)
