"""Main DualFuelCoordinator facade and central evaluation pipeline."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .config import CoordinatorConfig
from .engines.arbitrator import ArbitratorEngine
from .engines.economics import (
    EconomicsEngine,
    compute_odu_load_fractions,
    compute_space_hp_capacity_btu,
)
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
from .models.tariffs import MMBTU_PER_KWH, TariffSchedule
from .models.topology import SystemTopology

_EXACT_SOLVER_MAX_COMBINATIONS = 1024

_REASON_WINDOW_OPEN = "Paused (window open)"
_REASON_OUTDOOR_UNAVAILABLE = "Outdoor temp unavailable"
_REASON_HP_LOCKOUT = "HP cold lockout"
_REASON_RAPID_RECOVERY = "Rapid recovery"
_REASON_SUPPORTING_SHARED_ZONE = "Supporting shared zone"
_REASON_HP_SHORTFALL = "HP capacity shortfall"
_REASON_BOILER_SHORTFALL = "Boiler capacity shortfall"
_REASON_FREEZE_PROTECTION = "Freeze protection"
_REASON_PRODUCER_OFFLINE = "Producer offline"
_REASON_SHARED_BOILER_UNAVAILABLE = "Shared boiler unavailable"
_REASON_ODU_CONFLICT = "ODU mode conflict"
_REASON_IDLE_SATISFIED = "Idle (satisfied)"


def _select_all_of_winning_type(
    space_emitters: Sequence[DeliveryUnit],
    winning_emitter: DeliveryUnit,
    viable_ids: set[str] | None = None,
) -> list[DeliveryUnit]:
    """Return all viable emitters in `space_emitters` matching `type(winning_emitter)`."""
    winning_type = type(winning_emitter)
    return [e for e in space_emitters if isinstance(e, winning_type) and (viable_ids is None or e.id in viable_ids)]


@dataclass
class _EvalContext:
    """Mutable working state threaded across DualFuelCoordinator.evaluate() stages."""

    outdoor_unavailable: bool
    explanations: list[str] = field(default_factory=list)
    candidate_space_modes: dict[str, HvacMode] = field(default_factory=dict)
    candidate_emitters: dict[str, list[str]] = field(default_factory=dict)
    target_temps: dict[str, float | None] = field(default_factory=dict)
    requested_boiler_zones: set[tuple[str, str]] = field(default_factory=set)
    space_costs: dict[str, float] = field(default_factory=dict)
    space_optimal_costs: dict[str, float] = field(default_factory=dict)
    space_fossil_baseline_costs: dict[str, float] = field(default_factory=dict)
    space_hp_baseline_costs: dict[str, float] = field(default_factory=dict)
    space_cops: dict[str, float] = field(default_factory=dict)
    optimal_emitters: dict[str, list[str]] = field(default_factory=dict)
    space_crossover_temps: dict[str, float] = field(default_factory=dict)
    space_hp_load_fractions: dict[str, float] = field(default_factory=dict)
    heating_spaces: list[Space] = field(default_factory=list)
    actively_calling_heat_ids: set[str] = field(default_factory=set)
    plateau_heating_ids: set[str] = field(default_factory=set)
    freeze_protection_ids: set[str] = field(default_factory=set)
    freeze_protected_boiler_zones: set[tuple[str, str]] = field(default_factory=set)
    space_losses: dict[str, float] = field(default_factory=dict)
    space_required_rates: dict[str, float] = field(default_factory=dict)
    space_pullups: dict[str, float] = field(default_factory=dict)
    space_indoor_temps: dict[str, float] = field(default_factory=dict)
    space_override_reasons: dict[str, str] = field(default_factory=dict)
    odu_load_fractions: dict[str, float] = field(default_factory=dict)
    capacity_peer_ids: set[str] = field(default_factory=set)
    coalition_spaces_by_boiler: dict[str, list[Space]] = field(default_factory=dict)
    approved_boiler_zones: set[tuple[str, str]] = field(default_factory=set)
    resolved_modes: dict[str, HvacMode] = field(default_factory=dict)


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
    ) -> None:
        self.topology = topology
        self.config = config or CoordinatorConfig()
        self.economics = EconomicsEngine()
        self.recovery = RecoveryEngine(self.config)
        self.arbitrator = ArbitratorEngine(self.config)

    def evaluate(self, snapshot: SystemSnapshot) -> DispatchPlan:
        """Evaluates the ground-truth snapshot and generates a DispatchPlan."""
        system_phase = self.recovery.determine_system_phase(snapshot.spaces)
        baseline_crossover = self._compute_baseline_crossover_temp(snapshot)
        ctx = _EvalContext(outdoor_unavailable=snapshot.outdoor_temp is None)

        self._assess_initial_demands(snapshot, ctx)

        if ctx.outdoor_unavailable:
            self._dispatch_outdoor_unavailable(ctx)
        else:
            assert snapshot.outdoor_temp is not None
            self._select_heating_emitters(snapshot, snapshot.outdoor_temp, ctx)

        # Shared hydronic zone valve arbitration
        ctx.approved_boiler_zones, vetoed_secondaries = self.arbitrator.arbitrate_shared_boiler_zones(
            requested_boiler_zones=ctx.requested_boiler_zones,
            topology=self.topology,
            space_conditions=snapshot.spaces,
            candidate_emitters=ctx.candidate_emitters,
            force_approved_zones=ctx.freeze_protected_boiler_zones,
        )
        for secondary, zone_key, primary_name in vetoed_secondaries:
            self._decide_secondary_space_fallback(
                secondary=secondary,
                zone_key=zone_key,
                primary_name=primary_name,
                snapshot=snapshot,
                ctx=ctx,
            )

        # Multi-split ODU mode conflict arbitration
        if self.config.enforce_odu_mode_locks:
            pre_odu_modes = dict(ctx.candidate_space_modes)
            pre_odu_emitters = {k: list(v) for k, v in ctx.candidate_emitters.items()}
            (
                ctx.resolved_modes,
                ctx.candidate_emitters,
                ctx.approved_boiler_zones,
                odu_explanations,
            ) = self.arbitrator.arbitrate_odu_modes(
                requested_space_modes=ctx.candidate_space_modes,
                topology=self.topology,
                space_conditions=snapshot.spaces,
                candidate_emitters=ctx.candidate_emitters,
                requested_boiler_zones=ctx.approved_boiler_zones,
                freeze_protection_ids=ctx.freeze_protection_ids,
            )
            ctx.explanations.extend(odu_explanations)
            for space in self.topology.spaces:
                if ctx.resolved_modes.get(space.id) != pre_odu_modes.get(space.id) or ctx.candidate_emitters.get(
                    space.id
                ) != pre_odu_emitters.get(space.id):
                    ctx.space_override_reasons.setdefault(space.id, _REASON_ODU_CONFLICT)
        else:
            ctx.resolved_modes = ctx.candidate_space_modes

        self._compute_space_crossover_temps(snapshot, ctx)

        space_directives = self._build_space_directives(snapshot, ctx)
        if system_phase == SystemPhase.PLATEAU_MAINTENANCE and any(d.in_recovery for d in space_directives.values()):
            system_phase = SystemPhase.SETBACK_RECOVERY

        producer_directives, odu_modes = self._build_producer_directives(snapshot, space_directives, ctx)
        diagnostics = self._build_diagnostics(
            snapshot=snapshot,
            baseline_crossover=baseline_crossover,
            system_phase=system_phase,
            space_directives=space_directives,
            producer_directives=producer_directives,
            odu_modes=odu_modes,
            ctx=ctx,
        )
        return DispatchPlan(
            space_directives=space_directives,
            producer_directives=producer_directives,
            diagnostics=diagnostics,
        )

    def _compute_baseline_crossover_temp(self, snapshot: SystemSnapshot) -> float:
        """Compute the system-level fallback crossover temperature."""
        boiler_types = (
            ProducerType.MODULATING_BOILER,
            ProducerType.ATMOSPHERIC_BOILER,
            ProducerType.STEAM_BOILER,
            ProducerType.FURNACE,
        )
        boilers = [p for p in self.topology.producers if p.producer_type in boiler_types and not p.offline]
        hps = [p for p in self.topology.producers if isinstance(p, InverterHeatPumpProducer) and not p.offline]
        if boilers and hps:
            t_cross = self.economics.compute_crossover_temperature(
                tariffs=snapshot.tariffs,
                odu=hps[0],
                boiler=boilers[0],
                telemetry=snapshot.telemetry,
            )
            if t_cross is not None:
                return t_cross
        return 41.4

    def _assess_initial_demands(self, snapshot: SystemSnapshot, ctx: _EvalContext) -> None:
        """Classify per-space OFF / COOL / HEAT demand and compute heat loss & recovery pull-up."""
        freeze_thresh = self.config.freeze_protection_temp_f
        freeze_enabled = freeze_thresh is not None and freeze_thresh > 0.0
        freeze_hyst = max(0.0, float(self.config.freeze_protection_hysteresis_f))

        for space in self.topology.spaces:
            cond = snapshot.spaces.get(space.id)
            ctx.space_indoor_temps[space.id] = cond.current_temp if cond is not None else 68.0
            if not cond:
                ctx.candidate_space_modes[space.id] = HvacMode.OFF
                ctx.candidate_emitters[space.id] = []
                ctx.target_temps[space.id] = None
                continue

            if freeze_enabled and freeze_thresh is not None and cond.current_temp < freeze_thresh:
                freeze_target = max(
                    freeze_thresh + freeze_hyst,
                    float(cond.comfort.heat_to) if cond.comfort.heat_to is not None else 0.0,
                )
                ctx.freeze_protection_ids.add(space.id)
                ctx.candidate_space_modes[space.id] = HvacMode.HEAT
                ctx.target_temps[space.id] = freeze_target
                ctx.heating_spaces.append(space)
                ctx.actively_calling_heat_ids.add(space.id)
                ctx.plateau_heating_ids.add(space.id)
                ctx.space_override_reasons[space.id] = _REASON_FREEZE_PROTECTION
                ctx.explanations.append(
                    f"Space '{space.name}' freeze protection active "
                    f"({cond.current_temp:.1f}°F < {freeze_thresh:.1f}°F): "
                    "engaging all available safe heating emitters regardless of schedule."
                )
                if snapshot.outdoor_temp is not None:
                    q_loss = space.estimated_heat_loss_btu_per_hr(cond.current_temp, snapshot.outdoor_temp)
                    deficit = max(0.0, freeze_target - cond.current_temp)
                    horizon = max(0.25, self.config.recovery_horizon_hours)
                    pullup_btu = space.thermal_capacitance_btu_per_f * deficit / horizon
                    ctx.space_losses[space.id] = q_loss
                    ctx.space_pullups[space.id] = pullup_btu
                    ctx.space_required_rates[space.id] = q_loss + pullup_btu
                else:
                    ctx.space_losses[space.id] = 0.0
                    ctx.space_pullups[space.id] = 0.0
                    ctx.space_required_rates[space.id] = 0.0
                continue

            if cond.window_open and self.config.passive_ventilation_override:
                ctx.candidate_space_modes[space.id] = HvacMode.OFF
                ctx.candidate_emitters[space.id] = []
                ctx.target_temps[space.id] = None
                ctx.space_override_reasons[space.id] = _REASON_WINDOW_OPEN
                ctx.explanations.append(f"Space '{space.name}' delivery units turned OFF due to open window/skylight.")
                continue

            demands_heat_active = cond.verified_demands_heat()
            demands_cool_active = cond.verified_demands_cool()
            demands_heat = demands_heat_active
            demands_cool = demands_cool_active
            if not demands_heat and not demands_cool:
                if snapshot.outdoor_temp is not None:
                    demands_cool = cond.comfort.demands_cool(snapshot.outdoor_temp)
                    demands_heat = cond.comfort.demands_heat(snapshot.outdoor_temp)
                else:
                    demands_heat = cond.comfort.heat_to is not None and cond.comfort.cool_to is None
                    demands_cool = cond.comfort.cool_to is not None and cond.comfort.heat_to is None

            if demands_cool:
                safety_band = self.config.heat_pump_min_temp_safety_band_f
                online_cool_heads = [
                    e.id
                    for e in space.emitters
                    if isinstance(e, MiniSplitHead)
                    and isinstance((prod := self.topology.get_producer(e.producer_id)), InverterHeatPumpProducer)
                    and not prod.offline
                    and (snapshot.outdoor_temp is None or prod.is_within_envelope(snapshot.outdoor_temp, safety_band))
                ]
                if online_cool_heads:
                    ctx.candidate_space_modes[space.id] = HvacMode.COOL
                    ctx.target_temps[space.id] = cond.comfort.cool_to
                    ctx.candidate_emitters[space.id] = online_cool_heads
                else:
                    ctx.candidate_space_modes[space.id] = HvacMode.OFF
                    ctx.target_temps[space.id] = None
                    ctx.candidate_emitters[space.id] = []
                    if any(isinstance(e, MiniSplitHead) for e in space.emitters):
                        any_online_hp = any(
                            isinstance(e, MiniSplitHead)
                            and (p := self.topology.get_producer(e.producer_id)) is not None
                            and not p.offline
                            for e in space.emitters
                        )
                        if any_online_hp and snapshot.outdoor_temp is not None:
                            ctx.space_override_reasons[space.id] = _REASON_HP_LOCKOUT
                            ctx.explanations.append(
                                f"Space '{space.name}' cooling unavailable: heat pump producer(s) "
                                f"locked out at {snapshot.outdoor_temp:.1f}°F."
                            )
                        else:
                            ctx.space_override_reasons[space.id] = _REASON_PRODUCER_OFFLINE
                            ctx.explanations.append(
                                f"Space '{space.name}' cooling unavailable: heat pump producer(s) marked offline."
                            )
                continue

            if demands_heat:
                ctx.candidate_space_modes[space.id] = HvacMode.HEAT
                ctx.target_temps[space.id] = cond.comfort.heat_to
                ctx.heating_spaces.append(space)
                if demands_heat_active:
                    ctx.actively_calling_heat_ids.add(space.id)
                if demands_heat_active or cond.verified_maintains_heat(self.config.deadband_maintenance_buffer_f):
                    ctx.plateau_heating_ids.add(space.id)
                if snapshot.outdoor_temp is not None:
                    q_loss = space.estimated_heat_loss_btu_per_hr(cond.current_temp, snapshot.outdoor_temp)
                    deficit = cond.verified_heat_deficit()
                    horizon = max(0.25, self.config.recovery_horizon_hours)
                    pullup_btu = space.thermal_capacitance_btu_per_f * deficit / horizon
                    ctx.space_losses[space.id] = q_loss
                    ctx.space_pullups[space.id] = pullup_btu
                    ctx.space_required_rates[space.id] = q_loss + pullup_btu
                else:
                    ctx.space_losses[space.id] = 0.0
                    ctx.space_pullups[space.id] = 0.0
                    ctx.space_required_rates[space.id] = 0.0

    def _select_outdoor_unavailable_emitters(
        self,
        emitters: Sequence[DeliveryUnit],
    ) -> tuple[list[DeliveryUnit], bool]:
        """Choose non-ambient-limited online emitters when outdoor temperature is unavailable.

        Returns `(selected_emitters, fell_back_to_hp)`.
        """
        online = [
            e for e in emitters if (prod := self.topology.get_producer(e.producer_id)) is not None and not prod.offline
        ]
        non_hp = [
            e for e in online if not isinstance(self.topology.get_producer(e.producer_id), InverterHeatPumpProducer)
        ]
        if non_hp:
            return _select_all_of_winning_type(non_hp, non_hp[0]), False
        hp_heads = [e for e in online if isinstance(e, MiniSplitHead)]
        return hp_heads, bool(hp_heads)

    def _dispatch_outdoor_unavailable(self, ctx: _EvalContext) -> None:
        """Fail-safe heating dispatch when outdoor temperature is unavailable."""
        ctx.explanations.append(
            "Outdoor temperature unavailable; failing safe to non-ambient-limited heating where available."
        )
        for space in ctx.heating_spaces:
            if space.id in ctx.freeze_protection_ids:
                all_online = [
                    e
                    for e in space.emitters
                    if (prod := self.topology.get_producer(e.producer_id)) is not None and not prod.offline
                ]
                ctx.candidate_emitters[space.id] = [e.id for e in all_online]
                if not all_online:
                    ctx.candidate_space_modes[space.id] = HvacMode.OFF
                for e in all_online:
                    if isinstance(e, HydronicEmitter):
                        zk = (e.producer_id, e.zone_id)
                        ctx.requested_boiler_zones.add(zk)
                        ctx.freeze_protected_boiler_zones.add(zk)
                continue
            ctx.space_override_reasons[space.id] = _REASON_OUTDOOR_UNAVAILABLE
            selected, fell_back_to_hp = self._select_outdoor_unavailable_emitters(space.emitters)
            if not selected:
                ctx.candidate_space_modes[space.id] = HvacMode.OFF
                ctx.candidate_emitters[space.id] = []
                continue
            if fell_back_to_hp:
                ctx.explanations.append(
                    f"Space '{space.name}' has no non-ambient-limited heating source; "
                    "allowing heat pump fallback without outdoor temperature verification."
                )
            ctx.candidate_emitters[space.id] = [e.id for e in selected]
            for e in selected:
                if isinstance(e, HydronicEmitter):
                    ctx.requested_boiler_zones.add((e.producer_id, e.zone_id))

    def _build_space_source_options(
        self,
        space: Space,
        outdoor_temp_f: float,
    ) -> list[list[DeliveryUnit]]:
        """Group viable online heating delivery units in `space` into mutually exclusive source options.

        Returns one option for all viable HP heads (`MiniSplitHead`) plus one option per
        online fossil producer serving `space`.
        """
        safety_band = self.config.heat_pump_min_temp_safety_band_f
        hp_heads: list[DeliveryUnit] = []
        fossil_by_prod: dict[str, list[DeliveryUnit]] = {}
        for emitter in space.emitters:
            prod = self.topology.get_producer(emitter.producer_id)
            if prod is None or prod.offline:
                continue
            if isinstance(prod, InverterHeatPumpProducer):
                if prod.is_within_envelope(outdoor_temp_f, safety_band):
                    hp_heads.append(emitter)
            else:
                fossil_by_prod.setdefault(emitter.producer_id, []).append(emitter)

        options: list[list[DeliveryUnit]] = []
        if hp_heads:
            options.append(hp_heads)
        for ems in fossil_by_prod.values():
            options.append(ems)
        return options

    @staticmethod
    def _option_uses_hydronic_zone(opt: Sequence[DeliveryUnit], zone_key: tuple[str, str]) -> bool:
        return any(isinstance(e, HydronicEmitter) and (e.producer_id, e.zone_id) == zone_key for e in opt)

    def _build_decision_blocks(
        self,
        eval_spaces: Sequence[Space],
        options_by_space: dict[str, list[list[DeliveryUnit]]],
        ctx: _EvalContext,
        *,
        enforce_shared_zone: bool = True,
    ) -> list[list[dict[str, list[DeliveryUnit]]]]:
        """Partition `eval_spaces` into decision blocks honoring shared hydronic valves.

        Physical constraint for a shared hydronic loop `(boiler_id, zone_id)`:
        `SECONDARY` produces on the loop if and only if `PRIMARY` produces on it.
        - If no `PRIMARY` can fire the loop for `SECONDARY`, strip the loop from `SECONDARY`.
        - If `PRIMARY` and `SECONDARY`(s) are jointly active/maintaining, group them into one
          coupled block whose choices are Valve OPEN (all use loop) or Valve CLOSED (none use loop).
        """
        solvable_spaces = [s for s in eval_spaces if options_by_space.get(s.id)]
        if not solvable_spaces:
            return []

        if not enforce_shared_zone:
            return [[{sp.id: list(opt)} for opt in options_by_space[sp.id]] for sp in solvable_spaces]

        working_options: dict[str, list[list[DeliveryUnit]]] = {
            sp.id: [list(opt) for opt in options_by_space[sp.id]] for sp in solvable_spaces
        }
        eval_by_id = {sp.id: sp for sp in solvable_spaces}

        shared_zones: list[tuple[str, str]] = []
        seen_zones: set[tuple[str, str]] = set()
        for sp in solvable_spaces:
            for em in sp.emitters:
                if isinstance(em, HydronicEmitter):
                    zk = (em.producer_id, em.zone_id)
                    if zk not in seen_zones:
                        seen_zones.add(zk)
                        if len(self.topology.get_shared_hydronic_spaces(em.producer_id, em.zone_id)) > 1:
                            shared_zones.append(zk)

        blocks: list[list[dict[str, list[DeliveryUnit]]]] = []
        grouped_ids: set[str] = set()

        for zk in shared_zones:
            shared_spaces = self.topology.get_shared_hydronic_spaces(*zk)
            primaries = [
                p
                for p in shared_spaces
                if p.shared_boiler_role == SharedBoilerRole.PRIMARY and p.id in eval_by_id and p.id not in grouped_ids
            ]
            secondaries = [
                s
                for s in shared_spaces
                if s.shared_boiler_role == SharedBoilerRole.SECONDARY and s.id in eval_by_id and s.id not in grouped_ids
            ]
            if not secondaries:
                continue

            coupled_primaries: list[Space] = []
            coupled_secondaries: list[Space] = []
            for sec in secondaries:
                sec_active = sec.id in ctx.actively_calling_heat_ids
                eligible_primaries = [
                    p
                    for p in primaries
                    if (not sec_active or p.id in ctx.actively_calling_heat_ids)
                    and any(self._option_uses_hydronic_zone(o, zk) for o in working_options.get(p.id, []))
                ]
                sec_has_zk = any(self._option_uses_hydronic_zone(o, zk) for o in working_options.get(sec.id, []))
                if not eligible_primaries or not sec_has_zk:
                    working_options[sec.id] = [
                        o for o in working_options[sec.id] if not self._option_uses_hydronic_zone(o, zk)
                    ]
                else:
                    coupled_secondaries.append(sec)
                    for p in eligible_primaries:
                        if p not in coupled_primaries:
                            coupled_primaries.append(p)

            if not coupled_secondaries:
                continue

            block_choices: list[dict[str, list[DeliveryUnit]]] = []
            # 1. Valve OPEN: primary fires zk AND all coupled secondaries participate in zk
            p_open = [
                [o for o in working_options[p.id] if self._option_uses_hydronic_zone(o, zk)] for p in coupled_primaries
            ]
            s_open = [
                [o for o in working_options[s.id] if self._option_uses_hydronic_zone(o, zk)]
                for s in coupled_secondaries
            ]
            if all(p_open) and all(s_open):
                for p_combo in itertools.product(*p_open):
                    for s_combo in itertools.product(*s_open):
                        choice: dict[str, list[DeliveryUnit]] = {}
                        for p, opt in zip(coupled_primaries, p_combo):
                            choice[p.id] = list(opt)
                        for s, opt in zip(coupled_secondaries, s_combo):
                            choice[s.id] = list(opt)
                        block_choices.append(choice)

            # 2. Valve CLOSED: no primary fires zk AND no coupled secondary uses zk
            p_closed = [
                [o for o in working_options[p.id] if not self._option_uses_hydronic_zone(o, zk)]
                for p in coupled_primaries
            ]
            s_closed = [
                [o for o in working_options[s.id] if not self._option_uses_hydronic_zone(o, zk)]
                for s in coupled_secondaries
            ]
            if all(p_closed) and all(s_closed):
                for p_combo in itertools.product(*p_closed):
                    for s_combo in itertools.product(*s_closed):
                        choice = {}
                        for p, opt in zip(coupled_primaries, p_combo):
                            choice[p.id] = list(opt)
                        for s, opt in zip(coupled_secondaries, s_combo):
                            choice[s.id] = list(opt)
                        block_choices.append(choice)

            if block_choices:
                blocks.append(block_choices)
                for m in coupled_primaries + coupled_secondaries:
                    grouped_ids.add(m.id)

        for sp in solvable_spaces:
            if sp.id in grouped_ids:
                continue
            opts = working_options.get(sp.id, [])
            if opts:
                blocks.append([{sp.id: list(opt)} for opt in opts])

        return blocks

    def _evaluate_heating_assignment(
        self,
        eval_spaces: Sequence[Space],
        assigned: dict[str, list[DeliveryUnit]],
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        ctx: _EvalContext,
    ) -> tuple[float, float, dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        """Evaluate total hourly cost ($/hr) and per-space unit costs for a coupled assignment.

        Returns `(total_cost_hr, unit_cost_sum, space_costs_mmbtu, space_cops, odu_lfs, hp_lfs)`.
        """
        safety_band = self.config.heat_pump_min_temp_safety_band_f
        per_space_cost: dict[str, float] = {}
        per_space_cop: dict[str, float] = {}
        hp_lfs: dict[str, float] = {}

        # 1. Evaluate all fossil producers jointly across spaces assigned to each producer
        fossil_groups: dict[str, list[tuple[Space, list[DeliveryUnit]]]] = {}
        hp_spaces: list[Space] = []
        hp_active_ids: dict[str, set[str]] = {}
        for space in eval_spaces:
            chosen = assigned.get(space.id, [])
            if not chosen:
                per_space_cost[space.id] = float("inf")
                per_space_cop[space.id] = 0.0
                continue
            if any(isinstance(e, MiniSplitHead) for e in chosen):
                hp_spaces.append(space)
                hp_active_ids[space.id] = {e.id for e in chosen if isinstance(e, MiniSplitHead)}
            else:
                prod_id = chosen[0].producer_id
                fossil_groups.setdefault(prod_id, []).append((space, chosen))

        for prod_id, members in fossil_groups.items():
            prod = self.topology.get_producer(prod_id)
            if isinstance(prod, ModulatingBoilerProducer):
                zone_loads: dict[str, float] = {}
                for sp, ems in members:
                    sp_req = ctx.space_required_rates.get(sp.id, 0.0)
                    for em in ems:
                        if isinstance(em, HydronicEmitter):
                            zone_loads[em.zone_id] = zone_loads.get(em.zone_id, 0.0) + sp_req
                            break
                open_zones = set(zone_loads.keys())
                canonical_ems, rts = self._collect_open_zone_emitters_and_temps(
                    boiler_id=prod_id,
                    open_zone_ids=open_zones,
                    snapshot=snapshot,
                )
                call_mins = float(snapshot.boiler_call_minutes.get(prod_id, 0.0))
                total_load = sum(zone_loads.values())
                b_state = prod.estimate_hydronic_state(
                    active_emitters=canonical_ems,
                    outdoor_temp_f=outdoor_temp_f,
                    room_temps_by_zone=rts,
                    call_minutes=call_mins,
                    load_btu=total_load,
                    zone_loads_btu=zone_loads,
                )
                eff = b_state.efficiency
                cost = prod.cost_per_mmbtu_at_efficiency(snapshot.tariffs, eff)
            else:
                total_load = sum(ctx.space_required_rates.get(sp.id, 0.0) for sp, _ in members)
                eff = (
                    prod.efficiency_at(load_btu=total_load)
                    if hasattr(prod, "efficiency_at")
                    else getattr(prod, "rated_afue", 0.81)
                )
                cost = prod.delivered_cost_per_mmbtu(
                    outdoor_temp_f=outdoor_temp_f,
                    tariffs=snapshot.tariffs,
                    load_btu=total_load,
                    telemetry=snapshot.telemetry,
                    part_load=True,
                )
            for sp, _ in members:
                per_space_cost[sp.id] = cost
                per_space_cop[sp.id] = eff

        # 2. Evaluate all HP-assigned spaces jointly with exact post-assignment ODU & head load fractions
        odu_lfs: dict[str, float] = {}
        if hp_spaces:
            hp_space_ids = {sp.id for sp in hp_spaces}
            odu_lfs = compute_odu_load_fractions(
                topology=self.topology,
                heating_spaces=hp_spaces,
                space_required_rates=ctx.space_required_rates,
                outdoor_temp_f=outdoor_temp_f,
                calling_space_ids=hp_space_ids,
                safety_band_f=safety_band,
                flat_extrapolate_below_min=False,
                active_emitter_ids_by_space=hp_active_ids,
                round_digits=None,
            )
            hp_tel = dict(snapshot.telemetry)
            if odu_lfs:
                hp_tel["odu_load_fractions"] = odu_lfs

            for sp in hp_spaces:
                sp_cap = compute_space_hp_capacity_btu(
                    space=sp,
                    outdoor_temp_f=outdoor_temp_f,
                    topology=self.topology,
                    peer_spaces=hp_spaces,
                    safety_band_f=safety_band,
                    flat_extrapolate_below_min=False,
                )
                sp_req = ctx.space_required_rates.get(sp.id, 0.0)
                sp_lf = min(1.0, sp_req / sp_cap) if sp_cap > 0.0 else 1.0
                hp_lfs[sp.id] = sp_lf

                heads = [e for e in assigned.get(sp.id, []) if isinstance(e, MiniSplitHead)]
                weighted_cost = 0.0
                weighted_cop = 0.0
                weight_total = 0.0
                for head in heads:
                    h_cost, h_cop = self.economics.evaluate_delivery_unit_cost(
                        delivery_unit=head,
                        outdoor_temp_f=outdoor_temp_f,
                        tariffs=snapshot.tariffs,
                        topology=self.topology,
                        load_btu=sp_req,
                        telemetry=hp_tel,
                        part_load=True,
                        safety_band_f=safety_band,
                        load_fraction=sp_lf,
                    )
                    if h_cost == float("inf"):
                        weighted_cost = float("inf")
                        weight_total = 0.0
                        break
                    w = max(1.0, float(getattr(head, "nominal_btu", 12000.0)))
                    weighted_cost += h_cost * w
                    weighted_cop += h_cop * w
                    weight_total += w
                if weight_total > 0.0:
                    per_space_cost[sp.id] = weighted_cost / weight_total
                    per_space_cop[sp.id] = weighted_cop / weight_total
                else:
                    per_space_cost[sp.id] = float("inf")
                    per_space_cop[sp.id] = 0.0

        total_cost_hr = 0.0
        unit_cost_sum = 0.0
        for sp in eval_spaces:
            c = per_space_cost.get(sp.id, float("inf"))
            if c == float("inf"):
                return float("inf"), float("inf"), per_space_cost, per_space_cop, odu_lfs, hp_lfs
            total_cost_hr += (ctx.space_required_rates.get(sp.id, 0.0) / 1_000_000.0) * c
            unit_cost_sum += c

        return total_cost_hr, unit_cost_sum, per_space_cost, per_space_cop, odu_lfs, hp_lfs

    def _solve_optimal_heating_assignment(
        self,
        eval_spaces: Sequence[Space],
        options_by_space: dict[str, list[list[DeliveryUnit]]],
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        ctx: _EvalContext,
        *,
        enforce_shared_zone: bool = True,
    ) -> tuple[dict[str, list[DeliveryUnit]], dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
        """Find the global minimum-total-$/hr valid assignment across `eval_spaces`."""
        blocks = self._build_decision_blocks(
            eval_spaces=eval_spaces,
            options_by_space=options_by_space,
            ctx=ctx,
            enforce_shared_zone=enforce_shared_zone,
        )
        if not blocks:
            return {}, {}, {}, {}, {}

        eval_by_id = {s.id: s for s in eval_spaces}
        solvable_ids = {sid for blk in blocks for sid in blk[0]}
        active_solvable = [eval_by_id[s.id] for s in eval_spaces if s.id in solvable_ids]
        total_combos = math.prod(len(blk) for blk in blocks)

        def score_key(tot_hr: float, unit_sum: float) -> tuple[float, float]:
            return (round(tot_hr, 9), round(unit_sum, 6))

        best_key: tuple[float, float] = (float("inf"), float("inf"))
        best_result: tuple[
            dict[str, list[DeliveryUnit]],
            dict[str, float],
            dict[str, float],
            dict[str, float],
            dict[str, float],
        ] = ({}, {}, {}, {}, {})

        if total_combos <= _EXACT_SOLVER_MAX_COMBINATIONS:
            for combo in itertools.product(*blocks):
                candidate: dict[str, list[DeliveryUnit]] = {}
                for part in combo:
                    candidate.update(part)
                tot_hr, unit_sum, sc, scop, olf, hlf = self._evaluate_heating_assignment(
                    active_solvable, candidate, snapshot, outdoor_temp_f, ctx
                )
                key = score_key(tot_hr, unit_sum)
                if key < best_key:
                    best_key = key
                    best_result = (candidate, sc, scop, olf, hlf)
        else:
            # Coordinate-descent local search over coupled decision blocks for large (>10 space) topologies
            seeds: list[list[dict[str, list[DeliveryUnit]]]] = []
            for prefer_hp in (True, False):
                seed_blocks: list[dict[str, list[DeliveryUnit]]] = []
                for blk in blocks:
                    if prefer_hp:
                        chosen = next(
                            (
                                b
                                for b in blk
                                if all(any(isinstance(e, MiniSplitHead) for e in ems) for ems in b.values())
                            ),
                            blk[0],
                        )
                    else:
                        chosen = next(
                            (
                                b
                                for b in blk
                                if all(not any(isinstance(e, MiniSplitHead) for e in ems) for ems in b.values())
                            ),
                            blk[0],
                        )
                    seed_blocks.append(chosen)
                seeds.append(seed_blocks)
            for seed_blocks in seeds:
                cur_blocks = list(seed_blocks)
                cur: dict[str, list[DeliveryUnit]] = {}
                for part in cur_blocks:
                    cur.update(part)
                tot_hr, unit_sum, sc, scop, olf, hlf = self._evaluate_heating_assignment(
                    active_solvable, cur, snapshot, outdoor_temp_f, ctx
                )
                cur_key = score_key(tot_hr, unit_sum)
                for _ in range(8):
                    improved = False
                    for b_idx, blk in enumerate(blocks):
                        for choice in blk:
                            if choice == cur_blocks[b_idx]:
                                continue
                            trial = dict(cur)
                            trial.update(choice)
                            t_hr, u_sum, t_sc, t_scop, t_olf, t_hlf = self._evaluate_heating_assignment(
                                active_solvable, trial, snapshot, outdoor_temp_f, ctx
                            )
                            t_key = score_key(t_hr, u_sum)
                            if t_key < cur_key:
                                cur_blocks[b_idx] = choice
                                cur, cur_key = trial, t_key
                                sc, scop, olf, hlf = t_sc, t_scop, t_olf, t_hlf
                                improved = True
                    if not improved:
                        break
                if cur_key < best_key:
                    best_key = cur_key
                    best_result = (cur, sc, scop, olf, hlf)

        return best_result

    def _compute_counterfactual_baselines(
        self,
        eval_spaces: Sequence[Space],
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        ctx: _EvalContext,
    ) -> None:
        """Populate per-space all-fossil and all-HP counterfactual $/MMBtu rates in `ctx`."""
        safety_band = self.config.heat_pump_min_temp_safety_band_f

        # 1. All-fossil baseline across all eval_spaces that have any online fossil emitter
        fossil_spaces: list[Space] = []
        fossil_assigned: dict[str, list[DeliveryUnit]] = {}
        for sp in eval_spaces:
            fossil_by_prod: dict[str, list[DeliveryUnit]] = {}
            for em in sp.emitters:
                prod = self.topology.get_producer(em.producer_id)
                if prod is not None and not prod.offline and not isinstance(prod, InverterHeatPumpProducer):
                    fossil_by_prod.setdefault(em.producer_id, []).append(em)
            if fossil_by_prod:
                fossil_spaces.append(sp)
                # Use first (or cheapest if multiple) fossil producer for this space
                if len(fossil_by_prod) == 1:
                    fossil_assigned[sp.id] = next(iter(fossil_by_prod.values()))
                else:
                    best_ems = min(
                        fossil_by_prod.values(),
                        key=lambda ems: self.economics.evaluate_delivery_unit_cost(
                            delivery_unit=ems[0],
                            outdoor_temp_f=outdoor_temp_f,
                            tariffs=snapshot.tariffs,
                            topology=self.topology,
                            load_btu=ctx.space_required_rates.get(sp.id, 0.0),
                            telemetry=snapshot.telemetry,
                            part_load=True,
                            safety_band_f=safety_band,
                        )[0],
                    )
                    fossil_assigned[sp.id] = best_ems

        if fossil_spaces:
            _, _, f_costs, _, _, _ = self._evaluate_heating_assignment(
                fossil_spaces, fossil_assigned, snapshot, outdoor_temp_f, ctx
            )
            for sp in fossil_spaces:
                c = f_costs.get(sp.id, float("inf"))
                if math.isfinite(c):
                    ctx.space_fossil_baseline_costs[sp.id] = round(c, 4)

        # 2. All-HP baseline across all eval_spaces that have any online HP emitter
        hp_viable_spaces: list[Space] = []
        hp_assigned: dict[str, list[DeliveryUnit]] = {}
        hp_locked_spaces: list[Space] = []
        for sp in eval_spaces:
            all_heads = [
                em
                for em in sp.emitters
                if isinstance(em, MiniSplitHead)
                and isinstance((prod := self.topology.get_producer(em.producer_id)), InverterHeatPumpProducer)
                and not prod.offline
            ]
            if not all_heads:
                continue
            viable_heads = [
                em
                for em in all_heads
                if self.topology.get_producer(em.producer_id).is_within_envelope(outdoor_temp_f, safety_band)
            ]
            if viable_heads:
                hp_viable_spaces.append(sp)
                hp_assigned[sp.id] = viable_heads
            else:
                hp_locked_spaces.append(sp)

        if hp_viable_spaces:
            _, _, h_costs, _, _, _ = self._evaluate_heating_assignment(
                hp_viable_spaces, hp_assigned, snapshot, outdoor_temp_f, ctx
            )
            for sp in hp_viable_spaces:
                c = h_costs.get(sp.id, float("inf"))
                if math.isfinite(c):
                    ctx.space_hp_baseline_costs[sp.id] = round(c, 4)

        if hp_locked_spaces:
            # COP=1.0 electric resistance fallback when HP is locked out by low ambient
            elec_rate = snapshot.tariffs.marginal_electric_cost_from_telemetry(snapshot.telemetry)
            resistance_cost = round(max(0.0, elec_rate) / MMBTU_PER_KWH, 4)
            for sp in hp_locked_spaces:
                ctx.space_hp_baseline_costs[sp.id] = resistance_cost

    def _select_heating_emitters(
        self,
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        ctx: _EvalContext,
    ) -> None:
        """Run joint system-level minimum-cost dispatch, counterfactual baselines, and physical overrides."""
        if not ctx.heating_spaces:
            return

        # 1. Determine active/plateau spaces vs satisfied idle standby spaces
        active_spaces = [s for s in ctx.heating_spaces if s.id in ctx.plateau_heating_ids]
        idle_spaces = [s for s in ctx.heating_spaces if s.id not in ctx.plateau_heating_ids]
        if not active_spaces:
            active_spaces = list(ctx.heating_spaces)
            idle_spaces = []

        options_by_space = {s.id: self._build_space_source_options(s, outdoor_temp_f) for s in ctx.heating_spaces}

        # 2. Solve joint global minimum-cost assignment over active/plateau spaces
        best_assigned, opt_costs, opt_cops, post_odu_lfs, post_hp_lfs = self._solve_optimal_heating_assignment(
            eval_spaces=active_spaces,
            options_by_space=options_by_space,
            snapshot=snapshot,
            outdoor_temp_f=outdoor_temp_f,
            ctx=ctx,
        )

        # Populate counterfactual all-fossil and all-HP baselines for all heating spaces
        self._compute_counterfactual_baselines(active_spaces, snapshot, outdoor_temp_f, ctx)
        if idle_spaces:
            # Also compute baselines for satisfied idle spaces without perturbing active spaces
            for sp in idle_spaces:
                self._compute_counterfactual_baselines([sp], snapshot, outdoor_temp_f, ctx)

        # Record fossil coalition spaces & post-coalition ODU load fractions for diagnostics/crossover
        ctx.odu_load_fractions = {k: round(v, 3) for k, v in post_odu_lfs.items()}
        for sp in active_spaces:
            for em in best_assigned.get(sp.id, []):
                prod = self.topology.get_producer(em.producer_id)
                if prod is not None and not isinstance(prod, InverterHeatPumpProducer):
                    coal = ctx.coalition_spaces_by_boiler.setdefault(em.producer_id, [])
                    if sp not in coal:
                        coal.append(sp)

        # Compute capacity peers and space HP load fractions (post-assignment for HP spaces)
        hp_dispatched_ids = {
            sp.id for sp in active_spaces if any(isinstance(e, MiniSplitHead) for e in best_assigned.get(sp.id, []))
        }
        ctx.capacity_peer_ids = (
            hp_dispatched_ids
            if hp_dispatched_ids
            else (ctx.actively_calling_heat_ids or {s.id for s in ctx.heating_spaces})
        )
        hp_caps_btu: dict[str, float] = {}
        for space in ctx.heating_spaces:
            hp_cap = self._space_available_hp_capacity_btu(
                space=space,
                outdoor_temp_f=outdoor_temp_f,
                calling_space_ids=hp_dispatched_ids | {space.id},
            )
            hp_caps_btu[space.id] = hp_cap
            if space.id in post_hp_lfs:
                ctx.space_hp_load_fractions[space.id] = round(post_hp_lfs[space.id], 3)
            else:
                lf = min(1.0, ctx.space_required_rates[space.id] / hp_cap) if hp_cap > 0 else 1.0
                ctx.space_hp_load_fractions[space.id] = round(lf, 3)

        # 3. For satisfied idle standby spaces, pick cheapest option independently
        #    (shared-zone arbitration runs next and handles satisfied/unverified secondary vetoes)
        for sp in idle_spaces:
            sp_opts = options_by_space.get(sp.id, [])
            if not sp_opts:
                continue
            sp_best, sp_c, sp_cop, _, _ = self._solve_optimal_heating_assignment(
                eval_spaces=[sp],
                options_by_space={sp.id: sp_opts},
                snapshot=snapshot,
                outdoor_temp_f=outdoor_temp_f,
                ctx=ctx,
                enforce_shared_zone=False,
            )
            if sp.id in sp_best:
                best_assigned[sp.id] = sp_best[sp.id]
                opt_costs[sp.id] = sp_c[sp.id]
                opt_cops[sp.id] = sp_cop[sp.id]

        # 4. Apply physical/comfort overrides (rapid recovery, secondary shortfall rescue, capacity shortfall)
        secondary_needs_shared_zone = self._find_shared_zones_needed_by_secondaries(hp_caps_btu, ctx)

        for space in ctx.heating_spaces:
            cond = snapshot.spaces[space.id]
            if space.id in ctx.freeze_protection_ids:
                all_safe = self._viable_heating_emitters_for_space(
                    space,
                    outdoor_temp_f,
                    ctx.actively_calling_heat_ids,
                    allow_shared_secondary=True,
                )
                if all_safe:
                    best_cost = opt_costs.get(space.id, 0.0)
                    best_eff = opt_cops.get(space.id, 0.0)
                    ctx.space_costs[space.id] = round(best_cost, 4)
                    ctx.space_optimal_costs[space.id] = round(best_cost, 4)
                    ctx.space_cops[space.id] = round(best_eff, 2)
                    ctx.optimal_emitters[space.id] = [e.id for e in (best_assigned.get(space.id) or all_safe)]
                    ctx.candidate_emitters[space.id] = [e.id for e in all_safe]
                    for e in all_safe:
                        if isinstance(e, HydronicEmitter):
                            zk = (e.producer_id, e.zone_id)
                            ctx.requested_boiler_zones.add(zk)
                            ctx.freeze_protected_boiler_zones.add(zk)
                else:
                    ctx.candidate_space_modes[space.id] = HvacMode.OFF
                    ctx.candidate_emitters[space.id] = []
                    ctx.explanations.append(
                        f"Space '{space.name}' freeze protection active but no safe online heating emitters available."
                    )
                continue

            chosen_emitters = best_assigned.get(space.id)
            if not chosen_emitters:
                ctx.candidate_space_modes[space.id] = HvacMode.OFF
                ctx.candidate_emitters[space.id] = []
                any_offline = any(
                    (p := self.topology.get_producer(e.producer_id)) is not None and p.offline for e in space.emitters
                )
                has_online_hp = any(
                    isinstance((p := self.topology.get_producer(e.producer_id)), InverterHeatPumpProducer)
                    and not p.offline
                    for e in space.emitters
                )
                has_shared_secondary_boiler = space.shared_boiler_role == SharedBoilerRole.SECONDARY and any(
                    isinstance(e, HydronicEmitter)
                    and (p := self.topology.get_producer(e.producer_id)) is not None
                    and not p.offline
                    and len(self.topology.get_shared_hydronic_spaces(e.producer_id, e.zone_id)) > 1
                    for e in space.emitters
                )
                if has_shared_secondary_boiler and not has_online_hp:
                    ctx.space_override_reasons[space.id] = _REASON_SHARED_BOILER_UNAVAILABLE
                    ctx.explanations.append(
                        f"Space '{space.name}' heating unavailable: shared hydronic zone is closed "
                        "because its primary space is not calling for heat."
                    )
                elif any_offline and not has_online_hp:
                    ctx.space_override_reasons[space.id] = _REASON_PRODUCER_OFFLINE
                    ctx.explanations.append(
                        f"Space '{space.name}' heating unavailable: all heating producer(s) are offline or unavailable."
                    )
                else:
                    ctx.space_override_reasons[space.id] = _REASON_HP_LOCKOUT
                    ctx.explanations.append(
                        f"Space '{space.name}' heating unavailable: all delivery units locked out "
                        f"due to low outdoor temperature ({outdoor_temp_f:.1f}°F)."
                    )
                continue

            best_cost = opt_costs.get(space.id, 0.0)
            best_eff = opt_cops.get(space.id, 0.0)
            ctx.space_costs[space.id] = round(best_cost, 4)
            ctx.space_optimal_costs[space.id] = round(best_cost, 4)
            ctx.space_cops[space.id] = round(best_eff, 2)
            ctx.optimal_emitters[space.id] = [e.id for e in chosen_emitters]

            selected_emitters = list(chosen_emitters)
            actively_calling = space.id in ctx.actively_calling_heat_ids

            if cond.recovery_mode == RecoveryMode.RAPID_ALL_SOURCES and cond.verified_demands_heat():
                all_viable = self._viable_heating_emitters_for_space(
                    space, outdoor_temp_f, ctx.actively_calling_heat_ids
                )
                if all_viable:
                    selected_emitters = all_viable
                    ctx.space_override_reasons[space.id] = _REASON_RAPID_RECOVERY
                    ctx.explanations.append(
                        f"Space '{space.name}' rapid recovery active: engaging all viable heating sources."
                    )
            elif actively_calling:
                # Build quick per-emitter cost map for override telemetry fallback
                ranked_by_id = {em.id: (best_cost, best_eff) for em in selected_emitters}
                for opt in options_by_space.get(space.id, []):
                    if opt and opt[0].id not in ranked_by_id:
                        c_alt = (
                            ctx.space_hp_baseline_costs.get(space.id, best_cost)
                            if isinstance(opt[0], MiniSplitHead)
                            else ctx.space_fossil_baseline_costs.get(space.id, best_cost)
                        )
                        for em in opt:
                            ranked_by_id[em.id] = (c_alt, best_eff)
                selected_emitters = self._apply_active_heating_overrides(
                    space=space,
                    selected_emitters=selected_emitters,
                    winning_type=type(selected_emitters[0]),
                    best_cost=best_cost,
                    best_eff=best_eff,
                    ranked_by_id=ranked_by_id,
                    hp_cap_btu=hp_caps_btu.get(space.id, 0.0),
                    secondary_needs_shared_zone=secondary_needs_shared_zone,
                    snapshot=snapshot,
                    outdoor_temp_f=outdoor_temp_f,
                    ctx=ctx,
                )

            ctx.candidate_emitters[space.id] = [e.id for e in selected_emitters]
            for e in selected_emitters:
                if isinstance(e, HydronicEmitter):
                    ctx.requested_boiler_zones.add((e.producer_id, e.zone_id))

            self._record_hp_lockout_explanation(space, selected_emitters, outdoor_temp_f, ctx)

        self._align_secondaries_with_open_shared_zones(ctx)

    def _align_secondaries_with_open_shared_zones(self, ctx: _EvalContext) -> None:
        """Align calling SECONDARY spaces to participate when an override opens their PRIMARY's shared zone."""
        open_primary_zones: dict[tuple[str, str], str] = {}
        for space in ctx.heating_spaces:
            if space.id not in ctx.actively_calling_heat_ids or space.shared_boiler_role != SharedBoilerRole.PRIMARY:
                continue
            cand_ids = set(ctx.candidate_emitters.get(space.id, []))
            for em in space.emitters:
                if isinstance(em, HydronicEmitter) and em.id in cand_ids:
                    zk = (em.producer_id, em.zone_id)
                    if len(self.topology.get_shared_hydronic_spaces(*zk)) > 1:
                        open_primary_zones[zk] = space.name

        if not open_primary_zones:
            return

        for space in ctx.heating_spaces:
            if space.id not in ctx.actively_calling_heat_ids or space.shared_boiler_role != SharedBoilerRole.SECONDARY:
                continue
            if ctx.space_override_reasons.get(space.id) == _REASON_RAPID_RECOVERY:
                continue
            cand_ids = ctx.candidate_emitters.get(space.id, [])
            for em in space.emitters:
                if not isinstance(em, HydronicEmitter):
                    continue
                zk = (em.producer_id, em.zone_id)
                primary_name = open_primary_zones.get(zk)
                if primary_name is None or em.id in cand_ids:
                    continue
                ctx.candidate_emitters[space.id] = [em.id]
                ctx.requested_boiler_zones.add(zk)
                ctx.explanations.append(
                    f"Space '{space.name}' participating in open shared boiler zone '{em.zone_id}' "
                    f"driven by '{primary_name}'."
                )
                break

    def _find_shared_zones_needed_by_secondaries(
        self,
        hp_caps_btu: dict[str, float],
        ctx: _EvalContext,
    ) -> set[tuple[str, str]]:
        """Find shared boiler zones where an actively calling SECONDARY has an HP shortfall/lockout."""
        needed: set[tuple[str, str]] = set()
        for space in ctx.heating_spaces:
            if space.id not in ctx.actively_calling_heat_ids or space.shared_boiler_role != SharedBoilerRole.SECONDARY:
                continue
            hp_cap = hp_caps_btu.get(space.id, 0.0)
            net_hp = hp_cap - ctx.space_losses[space.id]
            hp_rise = (
                net_hp / space.thermal_capacitance_btu_per_f
                if space.thermal_capacitance_btu_per_f > 0
                else float("inf")
            )
            if hp_cap <= 0.0 or net_hp <= 0.0 or hp_rise < self.config.min_progress_rate_f_per_hr:
                for e in space.emitters:
                    if isinstance(e, HydronicEmitter):
                        needed.add((e.producer_id, e.zone_id))
        return needed

    def _apply_active_heating_overrides(
        self,
        *,
        space: Space,
        selected_emitters: list[DeliveryUnit],
        winning_type: type[DeliveryUnit],
        best_cost: float,
        best_eff: float,
        ranked_by_id: dict[str, tuple[float, float]],
        hp_cap_btu: float,
        secondary_needs_shared_zone: set[tuple[str, str]],
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        ctx: _EvalContext,
    ) -> list[DeliveryUnit]:
        """Apply shared-zone PRIMARY protection or physical capacity-shortfall switch/supplementation."""
        forced_shared_hydronics = [
            e
            for e in space.emitters
            if space.shared_boiler_role == SharedBoilerRole.PRIMARY
            and isinstance(e, HydronicEmitter)
            and (e.producer_id, e.zone_id) in secondary_needs_shared_zone
        ]
        if forced_shared_hydronics:
            first_cost, first_eff = ranked_by_id.get(forced_shared_hydronics[0].id, (best_cost, best_eff))
            ctx.space_costs[space.id] = round(first_cost, 4)
            ctx.space_cops[space.id] = round(first_eff, 2)
            ctx.space_override_reasons[space.id] = _REASON_SUPPORTING_SHARED_ZONE
            ctx.explanations.append(
                f"Space '{space.name}' dispatched boiler-only on shared zone "
                f"'{forced_shared_hydronics[0].zone_id}' to support secondary space with HP shortfall."
            )
            selected_emitters = list(forced_shared_hydronics)
            winning_type = HydronicEmitter

        q_loss = ctx.space_losses[space.id]
        primary_cap = self._emitters_capacity_btu(space, selected_emitters, snapshot, hp_cap_btu, use_max_ramp=False)
        sustained_cap = self._emitters_capacity_btu(space, selected_emitters, snapshot, hp_cap_btu, use_max_ramp=True)
        net_btu = primary_cap - q_loss
        sustained_net = sustained_cap - q_loss
        sustained_rise = (
            sustained_net / space.thermal_capacitance_btu_per_f
            if space.thermal_capacitance_btu_per_f > 0
            else float("inf")
        )
        permanent_shortfall = sustained_net <= 0.0 or sustained_rise < self.config.min_progress_rate_f_per_hr
        transient_ramp_deficit = (not permanent_shortfall) and net_btu <= 0.0
        if not (permanent_shortfall or transient_ramp_deficit):
            return selected_emitters

        alt_emitters = [
            e
            for e in self._viable_heating_emitters_for_space(space, outdoor_temp_f, ctx.actively_calling_heat_ids)
            if not isinstance(e, winning_type)
        ]
        if not alt_emitters:
            return selected_emitters

        alt_cap = self._emitters_capacity_btu(space, alt_emitters, snapshot, hp_cap_btu, use_max_ramp=True)
        alt_net = alt_cap - q_loss
        alt_rise = (
            alt_net / space.thermal_capacitance_btu_per_f if space.thermal_capacitance_btu_per_f > 0 else float("inf")
        )
        shortfall_reason = _REASON_HP_SHORTFALL if winning_type is MiniSplitHead else _REASON_BOILER_SHORTFALL
        ctx.space_override_reasons[space.id] = shortfall_reason

        if (
            not forced_shared_hydronics
            and permanent_shortfall
            and alt_net > 0.0
            and alt_rise >= self.config.min_progress_rate_f_per_hr
        ):
            alt_cost, alt_eff = ranked_by_id.get(alt_emitters[0].id, (best_cost, best_eff))
            ctx.space_costs[space.id] = round(alt_cost, 4)
            ctx.space_cops[space.id] = round(alt_eff, 2)
            ctx.explanations.append(
                f"Space '{space.name}' capacity shortfall on primary source "
                f"({sustained_cap:.0f} BTU/hr vs {q_loss:.0f} BTU/hr load, "
                f"{sustained_rise:.2f}°F/hr): switched to higher-capacity alternative."
            )
            return alt_emitters

        ctx.explanations.append(
            f"Space '{space.name}' capacity shortfall ({primary_cap:.0f} BTU/hr vs "
            f"{q_loss:.0f} BTU/hr load): engaging supplemental heating sources."
        )
        return list(selected_emitters) + alt_emitters

    def _record_hp_lockout_explanation(
        self,
        space: Space,
        selected_emitters: list[DeliveryUnit],
        outdoor_temp_f: float,
        ctx: _EvalContext,
    ) -> None:
        """Record an explanation if fossil heat was chosen while an HP head was locked out."""
        if not any(not isinstance(e, MiniSplitHead) for e in selected_emitters):
            return
        safety_band = self.config.heat_pump_min_temp_safety_band_f
        for e in space.emitters:
            if not isinstance(e, MiniSplitHead):
                continue
            prod = self.topology.get_producer(e.producer_id)
            if isinstance(prod, InverterHeatPumpProducer) and not prod.is_within_envelope(outdoor_temp_f, safety_band):
                ctx.space_override_reasons.setdefault(space.id, _REASON_HP_LOCKOUT)
                effective_cutoff = prod.effective_min_temp_f(safety_band)
                ctx.explanations.append(
                    f"Heat pump '{prod.name}' locked out: outdoor temperature "
                    f"{outdoor_temp_f:.1f}°F "
                    f"is below safe operational threshold {effective_cutoff:.1f}°F "
                    f"({prod.min_operational_temp_f:.1f}°F envelope + "
                    f"{safety_band:.1f}°F safety band). "
                    "Dispatched fossil backup heat."
                )
                return

    def _compute_space_crossover_temps(self, snapshot: SystemSnapshot, ctx: _EvalContext) -> None:
        """Compute instantaneous per-space economic crossover temperatures."""
        heating_space_ids = {s.id for s in ctx.heating_spaces}
        odu_peer_space_ids_by_odu: dict[str, set[str]] = {}
        if not ctx.outdoor_unavailable and ctx.heating_spaces:
            hp_dispatched_ids = {
                sp.id
                for sp in ctx.heating_spaces
                if ctx.resolved_modes.get(sp.id) == HvacMode.HEAT
                and any(
                    isinstance(em, MiniSplitHead) and em.id in ctx.candidate_emitters.get(sp.id, [])
                    for em in sp.emitters
                )
            }
            for prod in self.topology.producers:
                if not isinstance(prod, InverterHeatPumpProducer):
                    continue
                odu_spaces = [
                    sp
                    for sp in ctx.heating_spaces
                    if any(isinstance(em, MiniSplitHead) and em.producer_id == prod.id for em in sp.emitters)
                ]
                if not odu_spaces:
                    continue
                dispatched_on_odu = [sp for sp in odu_spaces if sp.id in hp_dispatched_ids]
                if dispatched_on_odu:
                    peers = dispatched_on_odu
                else:
                    calling_on_odu = [sp for sp in odu_spaces if sp.id in ctx.plateau_heating_ids]
                    peers = calling_on_odu if calling_on_odu else odu_spaces
                odu_peer_space_ids_by_odu[prod.id] = {sp.id for sp in peers}

        for space in self.topology.spaces:
            in_heating = (not ctx.outdoor_unavailable) and (space.id in heating_space_ids)
            sp_boiler_spaces: dict[str, list[Space]] = {}
            sp_boiler_emitters: dict[str, list[HydronicEmitter]] = {}
            sp_boiler_rts: dict[str, dict[str, float]] = {}

            if in_heating and space.id in ctx.plateau_heating_ids:
                space_fossil_ids = {
                    e.producer_id
                    for e in space.emitters
                    if (p := self.topology.get_producer(e.producer_id)) is not None
                    and not isinstance(p, InverterHeatPumpProducer)
                }
                for f_id in space_fossil_ids:
                    coal = ctx.coalition_spaces_by_boiler.get(f_id) or []
                    peers_for_fossil = list(coal) if any(sp.id == space.id for sp in coal) else list(coal) + [space]
                    prod_f = self.topology.get_producer(f_id)
                    if isinstance(prod_f, ModulatingBoilerProducer):
                        open_zones = {
                            e.zone_id
                            for sp in peers_for_fossil
                            for e in sp.emitters
                            if isinstance(e, HydronicEmitter) and e.producer_id == f_id
                        }
                        b_emitters, b_rts = self._collect_open_zone_emitters_and_temps(
                            boiler_id=f_id,
                            open_zone_ids=open_zones,
                            snapshot=snapshot,
                        )
                        if b_emitters:
                            sp_boiler_spaces[f_id] = peers_for_fossil
                            sp_boiler_emitters[f_id] = b_emitters
                            sp_boiler_rts[f_id] = b_rts
                    else:
                        sp_boiler_spaces[f_id] = peers_for_fossil

            space_xover = self.economics.compute_space_crossover_temperature(
                space=space,
                tariffs=snapshot.tariffs,
                topology=self.topology,
                indoor_temp_f=ctx.space_indoor_temps.get(space.id, 68.0),
                telemetry=snapshot.telemetry,
                part_load=True,
                pullup_btu=ctx.space_pullups.get(space.id, 0.0) if in_heating else 0.0,
                space_pullups=ctx.space_pullups if in_heating else None,
                space_indoor_temps=ctx.space_indoor_temps if in_heating else None,
                hp_peer_space_ids=ctx.capacity_peer_ids if in_heating else None,
                odu_peer_space_ids_by_odu=odu_peer_space_ids_by_odu if in_heating else None,
                boiler_coalition_spaces=sp_boiler_spaces or None,
                boiler_coalition_emitters=sp_boiler_emitters or None,
                boiler_room_temps_by_zone=sp_boiler_rts or None,
                boiler_call_minutes=snapshot.boiler_call_minutes if in_heating else None,
                use_dynamic_hp_load_fraction=in_heating,
            )
            if space_xover is not None:
                ctx.space_crossover_temps[space.id] = space_xover

    def _build_space_directives(self, snapshot: SystemSnapshot, ctx: _EvalContext) -> dict[str, SpaceDirective]:
        """Synthesize final SpaceDirective objects from resolved modes and emitters."""
        space_directives: dict[str, SpaceDirective] = {}
        for space in self.topology.spaces:
            cond = snapshot.spaces.get(space.id)
            final_mode = ctx.resolved_modes.get(space.id, HvacMode.OFF)
            emitter_ids = ctx.candidate_emitters.get(space.id, [])
            target = ctx.target_temps.get(space.id)

            if (
                cond
                and cond.window_open
                and self.config.passive_ventilation_override
                and space.id not in ctx.freeze_protection_ids
            ):
                action = HvacAction.PASSIVE_VENTILATION
                final_mode = HvacMode.OFF
                emitter_ids = []
            elif final_mode == HvacMode.HEAT:
                if space.id in ctx.freeze_protection_ids and emitter_ids:
                    action = HvacAction.HEATING
                else:
                    action = (
                        HvacAction.HEATING
                        if cond and cond.verified_maintains_heat(self.config.deadband_maintenance_buffer_f)
                        else HvacAction.IDLE
                    )
            elif final_mode in (HvacMode.COOL, HvacMode.DRY):
                action = (
                    HvacAction.COOLING
                    if cond and cond.verified_maintains_cool(self.config.deadband_maintenance_buffer_f)
                    else HvacAction.IDLE
                )
            else:
                action = HvacAction.OFF

            active_producer_id: str | None = None
            active_emitter_types: set[type] = set()
            for e in space.emitters:
                if e.id in emitter_ids:
                    if active_producer_id is None:
                        active_producer_id = e.producer_id
                    active_emitter_types.add(type(e))

            recovery_mode = cond.recovery_mode if cond else RecoveryMode.AUTO
            deficit = cond.verified_heat_deficit() if cond else 0.0
            q_loss = ctx.space_losses.get(space.id, 0.0)
            q_req = ctx.space_required_rates.get(space.id, 0.0)
            in_recovery = (action == HvacAction.HEATING) and (
                recovery_mode == RecoveryMode.RAPID_ALL_SOURCES
                or deficit >= self.config.recovery_delta_threshold_f
                or (deficit >= 1.5 and q_req >= 1.5 * max(q_loss, 1.0))
            )

            if action == HvacAction.PASSIVE_VENTILATION:
                space_expl = _REASON_WINDOW_OPEN
            elif action == HvacAction.IDLE:
                space_expl = _REASON_IDLE_SATISFIED
            else:
                space_expl = ctx.space_override_reasons.get(space.id, "")

            space_directives[space.id] = SpaceDirective(
                space_id=space.id,
                action=action,
                hvac_mode=final_mode,
                target_temp=target,
                active_delivery_unit_ids=emitter_ids,
                active_producer_id=active_producer_id,
                explanation=space_expl,
                supplemental_active=len(active_emitter_types) > 1,
                recovery_mode=recovery_mode,
                in_recovery=in_recovery,
            )
        return space_directives

    def _build_producer_directives(
        self,
        snapshot: SystemSnapshot,
        space_directives: dict[str, SpaceDirective],
        ctx: _EvalContext,
    ) -> tuple[dict[str, ProducerDirective], dict[str, HvacMode]]:
        """Synthesize per-producer directives and resolved ODU operational modes."""
        producer_directives: dict[str, ProducerDirective] = {}
        odu_operational_modes: dict[str, HvacMode] = {}

        for producer in self.topology.producers:
            if producer.offline:
                if isinstance(producer, InverterHeatPumpProducer):
                    odu_operational_modes[producer.id] = HvacMode.OFF
                producer_directives[producer.id] = ProducerDirective(
                    producer_id=producer.id,
                    operational_mode=HvacMode.OFF,
                    is_active=False,
                )
                ctx.explanations.append(f"Producer '{producer.name}' is marked offline; excluded from dispatch.")
                continue

            if isinstance(producer, InverterHeatPumpProducer):
                if snapshot.outdoor_temp is not None and not producer.is_within_envelope(
                    snapshot.outdoor_temp, self.config.heat_pump_min_temp_safety_band_f
                ):
                    odu_operational_modes[producer.id] = HvacMode.OFF
                    producer_directives[producer.id] = ProducerDirective(
                        producer_id=producer.id,
                        operational_mode=HvacMode.OFF,
                        is_active=False,
                    )
                    continue

                active_modes = [
                    s_dir.hvac_mode
                    for s in self.topology.get_spaces_for_producer(producer.id)
                    if (s_dir := space_directives.get(s.id)) is not None
                    and s_dir.hvac_mode != HvacMode.OFF
                    and any(
                        e.id in s_dir.active_delivery_unit_ids
                        for e in s.emitters
                        if isinstance(e, MiniSplitHead) and e.producer_id == producer.id
                    )
                ]
                odu_mode = active_modes[0] if active_modes else HvacMode.OFF
                odu_operational_modes[producer.id] = odu_mode
                producer_directives[producer.id] = ProducerDirective(
                    producer_id=producer.id,
                    operational_mode=odu_mode,
                    is_active=odu_mode != HvacMode.OFF,
                )
            elif isinstance(producer, ModulatingBoilerProducer):
                active_zones = [zone_id for b_id, zone_id in ctx.approved_boiler_zones if b_id == producer.id]
                is_active = bool(active_zones)
                active_zone_set = set(active_zones)
                zone_loads_btu: dict[str, float] = {}
                for s in self.topology.get_spaces_for_producer(producer.id):
                    s_dir = space_directives.get(s.id)
                    if s_dir is None or s_dir.hvac_mode == HvacMode.OFF:
                        continue
                    for e in s.emitters:
                        if (
                            isinstance(e, HydronicEmitter)
                            and e.producer_id == producer.id
                            and e.zone_id in active_zone_set
                            and e.id in s_dir.active_delivery_unit_ids
                        ):
                            zone_loads_btu[e.zone_id] = zone_loads_btu.get(
                                e.zone_id, 0.0
                            ) + ctx.space_required_rates.get(s.id, 0.0)
                            break
                active_load_btu = sum(zone_loads_btu.values())
                active_ems, room_temps_by_zone = self._collect_open_zone_emitters_and_temps(
                    boiler_id=producer.id,
                    open_zone_ids=active_zone_set,
                    snapshot=snapshot,
                )
                call_mins = float(snapshot.boiler_call_minutes.get(producer.id, 0.0))
                hydronic_state = producer.estimate_hydronic_state(
                    active_emitters=active_ems if is_active else None,
                    outdoor_temp_f=snapshot.outdoor_temp,
                    room_temps_by_zone=room_temps_by_zone or None,
                    call_minutes=call_mins,
                    load_btu=active_load_btu if (is_active and not ctx.outdoor_unavailable) else None,
                    zone_loads_btu=zone_loads_btu if (is_active and not ctx.outdoor_unavailable) else None,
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
                active_zones = [zone_id for b_id, zone_id in ctx.approved_boiler_zones if b_id == producer.id]
                active_load_btu = 0.0
                has_active_emitter = False
                for s in self.topology.get_spaces_for_producer(producer.id):
                    s_dir = space_directives.get(s.id)
                    if not s_dir or s_dir.hvac_mode == HvacMode.OFF:
                        continue
                    if any(e.producer_id == producer.id and e.id in s_dir.active_delivery_unit_ids for e in s.emitters):
                        has_active_emitter = True
                        active_load_btu += ctx.space_required_rates.get(s.id, 0.0)
                is_active = bool(active_zones) or has_active_emitter
                eff = (
                    producer.efficiency_at(
                        load_btu=active_load_btu if (is_active and not ctx.outdoor_unavailable) else None
                    )
                    if hasattr(producer, "efficiency_at")
                    else getattr(producer, "rated_afue", 0.80)
                )
                producer_directives[producer.id] = ProducerDirective(
                    producer_id=producer.id,
                    operational_mode=HvacMode.HEAT if is_active else HvacMode.OFF,
                    is_active=is_active,
                    active_zones=active_zones,
                    estimated_load_btu=round(active_load_btu, 1) if is_active else 0.0,
                    estimated_efficiency=round(eff, 3),
                )

        return producer_directives, odu_operational_modes

    def _build_diagnostics(
        self,
        *,
        snapshot: SystemSnapshot,
        baseline_crossover: float,
        system_phase: SystemPhase,
        space_directives: dict[str, SpaceDirective],
        producer_directives: dict[str, ProducerDirective],
        odu_modes: dict[str, HvacMode],
        ctx: _EvalContext,
    ) -> Diagnostics:
        """Assemble post-dispatch Diagnostics including UA-weighted crossover and ODU load fractions."""
        crossover_temp = baseline_crossover
        if ctx.space_crossover_temps:
            active_weights: list[tuple[float, float]] = []
            all_weights: list[tuple[float, float]] = []
            for space in self.topology.spaces:
                if space.id not in ctx.space_crossover_temps:
                    continue
                pair = (ctx.space_crossover_temps[space.id], space.ua_factor)
                all_weights.append(pair)
                cond = snapshot.spaces.get(space.id)
                window_blocked = bool(cond and cond.window_open and self.config.passive_ventilation_override)
                if cond is not None and cond.comfort.heat_to is not None and not window_blocked:
                    active_weights.append(pair)
            chosen = active_weights or all_weights
            total_weight = sum(w for _, w in chosen)
            if total_weight > 0:
                crossover_temp = sum(x * w for x, w in chosen) / total_weight

        dispatched_hp_spaces = [
            s
            for s in ctx.heating_spaces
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
                actively_calling_heat_ids=ctx.plateau_heating_ids,
                space_required_rates=ctx.space_required_rates,
                outdoor_temp_f=snapshot.outdoor_temp,
                active_emitter_ids_by_space={
                    s_id: set(s_dir.active_delivery_unit_ids) for s_id, s_dir in space_directives.items()
                },
            )
            if snapshot.outdoor_temp is not None
            else {}
        )

        if not ctx.outdoor_unavailable and snapshot.outdoor_temp is not None:
            self._recompute_final_dispatched_costs(
                snapshot=snapshot,
                outdoor_temp_f=snapshot.outdoor_temp,
                space_directives=space_directives,
                producer_directives=producer_directives,
                diagnostic_odu_load_fractions=diagnostic_odu_load_fractions,
                ctx=ctx,
            )

        return Diagnostics(
            economic_crossover_temp=round(crossover_temp, 1),
            system_phase=system_phase,
            odu_modes=odu_modes,
            space_costs_per_mmbtu=ctx.space_costs,
            space_optimal_costs_per_mmbtu=ctx.space_optimal_costs,
            space_fossil_baseline_costs_per_mmbtu=ctx.space_fossil_baseline_costs,
            space_hp_baseline_costs_per_mmbtu=ctx.space_hp_baseline_costs,
            space_cops=ctx.space_cops,
            space_crossover_temps=ctx.space_crossover_temps,
            space_hp_load_fractions=ctx.space_hp_load_fractions,
            odu_load_fractions=diagnostic_odu_load_fractions,
            boiler_supply_temps={
                p_id: p_dir.estimated_supply_temp_f
                for p_id, p_dir in producer_directives.items()
                if p_dir.estimated_supply_temp_f is not None
            },
            boiler_return_temps={
                p_id: p_dir.estimated_return_temp_f
                for p_id, p_dir in producer_directives.items()
                if p_dir.estimated_return_temp_f is not None
            },
            boiler_efficiencies={
                p_id: p_dir.estimated_efficiency
                for p_id, p_dir in producer_directives.items()
                if p_dir.estimated_efficiency is not None
            },
            boiler_condensing_states={
                p_id: p_dir.condensing_state
                for p_id, p_dir in producer_directives.items()
                if p_dir.condensing_state is not None
            },
            outdoor_temp_unavailable=ctx.outdoor_unavailable,
            explanations=ctx.explanations,
        )

    def _space_available_hp_capacity_btu(
        self,
        space: Space,
        outdoor_temp_f: float,
        calling_space_ids: set[str],
    ) -> float:
        """Estimate available heating capacity (BTU/hr) for within-envelope mini-split heads in `space`."""
        peer_spaces = [sp for sp in self.topology.spaces if sp.id in calling_space_ids]
        return compute_space_hp_capacity_btu(
            space=space,
            outdoor_temp_f=outdoor_temp_f,
            topology=self.topology,
            peer_spaces=peer_spaces,
            safety_band_f=self.config.heat_pump_min_temp_safety_band_f,
            flat_extrapolate_below_min=False,
        )

    def _viable_heating_emitters_for_space(
        self,
        space: Space,
        outdoor_temp_f: float,
        actively_calling_heat_ids: set[str],
        *,
        allow_shared_secondary: bool = False,
    ) -> list[DeliveryUnit]:
        """Return all online heating delivery units in `space` currently within safe operating envelopes."""
        viable: list[DeliveryUnit] = []
        for emitter in space.emitters:
            producer = self.topology.get_producer(emitter.producer_id)
            if producer is None or producer.offline:
                continue
            if isinstance(producer, InverterHeatPumpProducer):
                if producer.is_within_envelope(outdoor_temp_f, self.config.heat_pump_min_temp_safety_band_f):
                    viable.append(emitter)
            elif isinstance(emitter, HydronicEmitter):
                if allow_shared_secondary or self._is_hydronic_zone_available_for_coalition(
                    space, emitter, actively_calling_heat_ids
                ):
                    viable.append(emitter)
            else:
                viable.append(emitter)
        return viable

    def _collect_open_zone_emitters_and_temps(
        self,
        boiler_id: str,
        open_zone_ids: set[str],
        snapshot: SystemSnapshot,
    ) -> tuple[list[HydronicEmitter], dict[str, float]]:
        """Collect canonical physical emitters and blended room temperatures for each open zone."""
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
        """Compute per-ODU compressor load fraction (0.0 to 1.0) independently per ODU."""
        return compute_odu_load_fractions(
            topology=self.topology,
            heating_spaces=heating_spaces,
            space_required_rates=space_required_rates,
            outdoor_temp_f=outdoor_temp_f,
            calling_space_ids=actively_calling_heat_ids,
            safety_band_f=self.config.heat_pump_min_temp_safety_band_f,
            flat_extrapolate_below_min=False,
            active_emitter_ids_by_space=active_emitter_ids_by_space,
            round_digits=3,
        )

    def _emitters_capacity_btu(
        self,
        space: Space,
        emitters: list[DeliveryUnit],
        snapshot: SystemSnapshot,
        hp_cap_btu: float,
        use_max_ramp: bool = False,
    ) -> float:
        """Estimate heating capacity (BTU/hr) for a selected list of emitters in `space`."""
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
                    if emitter.elements or space.shared_boiler_role != SharedBoilerRole.SECONDARY:
                        q_out, _ = emitter.estimate_output_and_delta_t(t_sup, room_temp_f=room_temp)
                    else:
                        shared_spaces = self.topology.get_shared_hydronic_spaces(emitter.producer_id, emitter.zone_id)
                        canonical_ems, rts = self._collect_open_zone_emitters_and_temps(
                            emitter.producer_id, {emitter.zone_id}, snapshot
                        )
                        phys_em = next((ce for ce in canonical_ems if ce.elements), None)
                        if phys_em is not None:
                            z_q, _ = phys_em.estimate_output_and_delta_t(
                                t_sup, room_temp_f=rts.get(emitter.zone_id, room_temp)
                            )
                            sp_req = (
                                space.estimated_heat_loss_btu_per_hr(room_temp, snapshot.outdoor_temp)
                                if snapshot.outdoor_temp is not None
                                else 0.0
                            )
                            z_req = sum(
                                (
                                    sh.estimated_heat_loss_btu_per_hr(
                                        snapshot.spaces[sh.id].current_temp if sh.id in snapshot.spaces else 68.0,
                                        snapshot.outdoor_temp,
                                    )
                                    if snapshot.outdoor_temp is not None
                                    else 0.0
                                )
                                for sh in shared_spaces
                            )
                            share = (
                                (sp_req / z_req)
                                if (z_req > 0.0 and sp_req > 0.0)
                                else (1.0 / max(1, len(shared_spaces)))
                            )
                            q_out = z_q * share
                        else:
                            q_out, _ = emitter.estimate_output_and_delta_t(t_sup, room_temp_f=room_temp)
                    if prod.nominal_btu > 0:
                        q_out = min(q_out, prod.nominal_btu * prod.rated_afue)
                    total_cap += q_out
                else:
                    total_cap += prod.nominal_btu * getattr(prod, "rated_afue", 0.82)
            else:
                prod = self.topology.get_producer(emitter.producer_id)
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

    def _recompute_final_dispatched_costs(
        self,
        *,
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        space_directives: dict[str, SpaceDirective],
        producer_directives: dict[str, ProducerDirective],
        diagnostic_odu_load_fractions: dict[str, float],
        ctx: _EvalContext,
    ) -> None:
        """Update `ctx.space_costs` when any space's emitters changed after overrides/arbitration."""
        # Clear stale cost/COP entries for any space turned OFF / PASSIVE_VENTILATION by arbitration
        any_shutoff = False
        for sp in ctx.heating_spaces:
            s_dir = space_directives.get(sp.id)
            if s_dir is None or s_dir.action in (HvacAction.OFF, HvacAction.PASSIVE_VENTILATION):
                if sp.id in ctx.space_costs or sp.id in ctx.space_cops:
                    ctx.space_costs.pop(sp.id, None)
                    ctx.space_cops.pop(sp.id, None)
                    any_shutoff = True

        any_changed = any_shutoff or any(
            (
                (s_dir := space_directives.get(sp.id)) is not None
                and s_dir.hvac_mode != HvacMode.OFF
                and bool(s_dir.active_delivery_unit_ids)
                and list(s_dir.active_delivery_unit_ids) != ctx.optimal_emitters.get(sp.id)
            )
            for sp in ctx.heating_spaces
        )
        if not any_changed:
            return

        safety_band = self.config.heat_pump_min_temp_safety_band_f
        hp_tel = dict(snapshot.telemetry)
        if diagnostic_odu_load_fractions:
            hp_tel["odu_load_fractions"] = diagnostic_odu_load_fractions

        final_hp_spaces = [
            sp
            for sp in ctx.heating_spaces
            if (sd := space_directives.get(sp.id)) is not None
            and sd.hvac_mode != HvacMode.OFF
            and any(isinstance(e, MiniSplitHead) and e.id in sd.active_delivery_unit_ids for e in sp.emitters)
        ]

        for space in ctx.heating_spaces:
            s_dir = space_directives.get(space.id)
            if s_dir is None or s_dir.hvac_mode == HvacMode.OFF or not s_dir.active_delivery_unit_ids:
                continue
            final_ids = list(s_dir.active_delivery_unit_ids)

            # Blend actual dispatched emitters weighted by estimated heating output capacity
            cond = snapshot.spaces.get(space.id)
            room_temp = cond.current_temp if cond else 68.0
            sp_req = ctx.space_required_rates.get(space.id, 0.0)
            if space in final_hp_spaces:
                sp_cap = compute_space_hp_capacity_btu(
                    space=space,
                    outdoor_temp_f=outdoor_temp_f,
                    topology=self.topology,
                    peer_spaces=final_hp_spaces,
                    safety_band_f=safety_band,
                    flat_extrapolate_below_min=False,
                )
                sp_lf: float | None = min(1.0, sp_req / sp_cap) if sp_cap > 0.0 else 1.0
            else:
                sp_lf = ctx.space_hp_load_fractions.get(space.id)

            weighted_cost = 0.0
            weighted_eff = 0.0
            weight_total = 0.0
            for em in space.emitters:
                if em.id not in final_ids:
                    continue
                prod = self.topology.get_producer(em.producer_id)
                if prod is None:
                    continue
                if isinstance(prod, InverterHeatPumpProducer):
                    c_unit, eff_unit = self.economics.evaluate_delivery_unit_cost(
                        delivery_unit=em,
                        outdoor_temp_f=outdoor_temp_f,
                        tariffs=snapshot.tariffs,
                        topology=self.topology,
                        load_btu=sp_req,
                        telemetry=hp_tel,
                        part_load=True,
                        safety_band_f=safety_band,
                        load_fraction=sp_lf,
                    )
                    prod_nom = prod.nominal_btu or 0.0
                    scale = (prod.max_capacity_at(outdoor_temp_f) / prod_nom) if prod_nom > 0 else 1.0
                    cap_w = max(1.0, float(getattr(em, "nominal_btu", 12000.0)) * max(0.1, scale))
                else:
                    p_dir = producer_directives.get(prod.id)
                    if (
                        p_dir is not None
                        and p_dir.is_active
                        and p_dir.estimated_efficiency is not None
                        and p_dir.estimated_efficiency > 0.0
                    ):
                        eff_unit = p_dir.estimated_efficiency
                        c_unit = (
                            prod.cost_per_mmbtu_at_efficiency(snapshot.tariffs, eff_unit)
                            if hasattr(prod, "cost_per_mmbtu_at_efficiency")
                            else snapshot.tariffs.fuel_cost_per_mmbtu_input(prod.fuel_type) / eff_unit
                        )
                    else:
                        c_unit, eff_unit = self.economics.evaluate_delivery_unit_cost(
                            delivery_unit=em,
                            outdoor_temp_f=outdoor_temp_f,
                            tariffs=snapshot.tariffs,
                            topology=self.topology,
                            load_btu=sp_req,
                            telemetry=snapshot.telemetry,
                            part_load=True,
                            safety_band_f=safety_band,
                        )
                    if isinstance(em, HydronicEmitter) and isinstance(prod, ModulatingBoilerProducer):
                        call_mins = float(snapshot.boiler_call_minutes.get(prod.id, 0.0))
                        t_sup = (
                            p_dir.estimated_supply_temp_f
                            if p_dir is not None and p_dir.estimated_supply_temp_f is not None
                            else prod.estimate_supply_temperature(
                                active_emitters=[em],
                                outdoor_temp_f=outdoor_temp_f,
                                call_minutes=call_mins,
                            )
                        )
                        if em.elements:
                            q_out, _ = em.estimate_output_and_delta_t(t_sup, room_temp_f=room_temp)
                            cap_w = max(1.0, q_out if q_out > 0 else sp_req)
                        else:
                            # Placeholder SECONDARY hydronic emitter on a shared zone: apportion the
                            # canonical PRIMARY emitter's physical output instead of falling back to
                            # an uncalibrated legacy 35,000 BTU/h default.
                            shared_spaces = self.topology.get_shared_hydronic_spaces(em.producer_id, em.zone_id)
                            canonical_ems, rts = self._collect_open_zone_emitters_and_temps(
                                em.producer_id, {em.zone_id}, snapshot
                            )
                            phys_em = next((ce for ce in canonical_ems if ce.elements), None)
                            if phys_em is not None:
                                z_q, _ = phys_em.estimate_output_and_delta_t(
                                    t_sup, room_temp_f=rts.get(em.zone_id, room_temp)
                                )
                                z_req = sum(ctx.space_required_rates.get(sh.id, 0.0) for sh in shared_spaces)
                                share = (
                                    (sp_req / z_req)
                                    if (z_req > 0.0 and sp_req > 0.0)
                                    else (1.0 / max(1, len(shared_spaces)))
                                )
                                cap_w = max(1.0, z_q * share if z_q > 0 else sp_req)
                            else:
                                cap_w = max(1.0, sp_req)
                    else:
                        cap_w = max(1.0, sp_req)

                if math.isfinite(c_unit):
                    weighted_cost += c_unit * cap_w
                    weighted_eff += eff_unit * cap_w
                    weight_total += cap_w

            if weight_total > 0.0:
                final_cost = round(weighted_cost / weight_total, 4)
                ctx.space_costs[space.id] = final_cost
                ctx.space_cops[space.id] = round(weighted_eff / weight_total, 2)
                if space.id in ctx.space_optimal_costs:
                    ctx.space_optimal_costs[space.id] = min(ctx.space_optimal_costs[space.id], final_cost)

    def _decide_secondary_space_fallback(
        self,
        secondary: Space,
        zone_key: tuple[str, str],
        primary_name: str,
        snapshot: SystemSnapshot,
        ctx: _EvalContext,
    ) -> None:
        """Apply alternative heating emitter fallback for a secondary space whose shared zone was vetoed."""
        _, zone_id = zone_key
        cond = snapshot.spaces.get(secondary.id)
        if not cond or not cond.verified_maintains_heat(self.config.deadband_maintenance_buffer_f):
            if not ctx.candidate_emitters.get(secondary.id):
                ctx.candidate_space_modes[secondary.id] = HvacMode.OFF
            ctx.explanations.append(
                f"Shared hydronic zone '{zone_id}' call cancelled: Secondary space '{secondary.name}' "
                f"is satisfied and primary space '{primary_name}' is not calling."
            )
            return

        if ctx.candidate_emitters.get(secondary.id):
            ctx.explanations.append(
                f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                f"is satisfied / not calling. Secondary space '{secondary.name}' continues on remaining emitter(s)."
            )
            return

        if snapshot.outdoor_temp is None:
            non_vetoed = [
                e
                for e in secondary.emitters
                if not (isinstance(e, HydronicEmitter) and (e.producer_id, e.zone_id) == zone_key)
            ]
            selected, _ = self._select_outdoor_unavailable_emitters(non_vetoed)
            if selected:
                ctx.candidate_emitters[secondary.id] = [e.id for e in selected]
                ctx.candidate_space_modes[secondary.id] = HvacMode.HEAT
                ctx.explanations.append(
                    f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                    f"is satisfied / not calling. Secondary space '{secondary.name}' falling back to "
                    f"alternative emitter '{selected[0].id}' (outdoor temperature unavailable)."
                )
            else:
                ctx.candidate_space_modes[secondary.id] = HvacMode.OFF
                ctx.explanations.append(
                    f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                    f"is satisfied / not calling. Secondary space '{secondary.name}' heating unavailable "
                    "(no alternative emitters available)."
                )
            return

        load_btu = secondary.estimated_heat_loss_btu_per_hr(cond.current_temp, snapshot.outdoor_temp)
        fallback_tel = dict(snapshot.telemetry)
        if ctx.odu_load_fractions:
            fallback_tel["odu_load_fractions"] = ctx.odu_load_fractions
        ranked = self.economics.rank_space_emitters_by_cost(
            space=secondary,
            outdoor_temp_f=snapshot.outdoor_temp,
            tariffs=snapshot.tariffs,
            topology=self.topology,
            load_btu=load_btu,
            telemetry=fallback_tel,
            part_load=True,
            safety_band_f=self.config.heat_pump_min_temp_safety_band_f,
            load_fraction=ctx.space_hp_load_fractions.get(secondary.id),
        )
        viable_alts = [
            (unit, cost, eff)
            for unit, cost, eff in ranked
            if not (isinstance(unit, HydronicEmitter) and (unit.producer_id, unit.zone_id) == zone_key)
            and cost != float("inf")
        ]

        ctx.space_override_reasons[secondary.id] = _REASON_SHARED_BOILER_UNAVAILABLE
        if viable_alts:
            best_unit, best_cost, best_eff = viable_alts[0]
            viable_ids = {u.id for u, _, _ in viable_alts}
            all_of_type = _select_all_of_winning_type(secondary.emitters, best_unit, viable_ids)
            ctx.candidate_emitters[secondary.id] = [e.id for e in all_of_type]
            ctx.candidate_space_modes[secondary.id] = HvacMode.HEAT
            ctx.space_costs[secondary.id] = round(best_cost, 4)
            ctx.space_cops[secondary.id] = round(best_eff, 2)
            ctx.explanations.append(
                f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                f"is satisfied / not calling. Secondary space '{secondary.name}' falling back to "
                f"alternative emitter '{best_unit.id}' (delivered cost ${best_cost:.2f}/MMBtu)."
            )
        else:
            if not ctx.candidate_emitters.get(secondary.id):
                ctx.candidate_space_modes[secondary.id] = HvacMode.OFF
            ctx.explanations.append(
                f"Shared hydronic zone '{zone_id}' call cancelled: Primary space '{primary_name}' "
                f"is satisfied / not calling. Secondary space '{secondary.name}' heating unavailable "
                "(no viable alternative emitters within operational limits)."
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
        """Convenience keyword-argument evaluation method constructing a SystemSnapshot internally."""
        space_conditions: dict[str, SpaceCondition] = {}
        for s_id, s_data in spaces.items():
            raw_rec = s_data.get("recovery_mode", RecoveryMode.AUTO)
            rec_mode = raw_rec if isinstance(raw_rec, RecoveryMode) else RecoveryMode(str(raw_rec))
            raw_conf_range = s_data.get("temp_confidence_range")
            conf_range: tuple[float, float] | None = (
                (float(raw_conf_range[0]), float(raw_conf_range[1]))
                if isinstance(raw_conf_range, tuple | list) and len(raw_conf_range) == 2
                else None
            )
            space_conditions[s_id] = SpaceCondition(
                current_temp=float(s_data["current"]),
                comfort=ComfortRange(heat_to=s_data.get("heat_to"), cool_to=s_data.get("cool_to")),
                window_open=bool(s_data.get("window_open", False)),
                occupied=bool(s_data.get("occupied", True)),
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
