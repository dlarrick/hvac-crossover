"""Main DualFuelCoordinator facade and central evaluation pipeline."""

from __future__ import annotations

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
from .models.tariffs import TariffSchedule
from .models.topology import SystemTopology

_REASON_WINDOW_OPEN = "Paused (window open)"
_REASON_OUTDOOR_UNAVAILABLE = "Outdoor temp unavailable"
_REASON_HP_LOCKOUT = "HP cold lockout"
_REASON_RAPID_RECOVERY = "Rapid recovery"
_REASON_SUPPORTING_SHARED_ZONE = "Supporting shared zone"
_REASON_HP_SHORTFALL = "HP capacity shortfall"
_REASON_BOILER_SHORTFALL = "Boiler capacity shortfall"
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
    space_cops: dict[str, float] = field(default_factory=dict)
    space_crossover_temps: dict[str, float] = field(default_factory=dict)
    space_hp_load_fractions: dict[str, float] = field(default_factory=dict)
    heating_spaces: list[Space] = field(default_factory=list)
    actively_calling_heat_ids: set[str] = field(default_factory=set)
    plateau_heating_ids: set[str] = field(default_factory=set)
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
        )
        boilers = [p for p in self.topology.producers if p.producer_type in boiler_types]
        hps = [p for p in self.topology.producers if isinstance(p, InverterHeatPumpProducer)]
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
        for space in self.topology.spaces:
            cond = snapshot.spaces.get(space.id)
            ctx.space_indoor_temps[space.id] = cond.current_temp if cond is not None else 68.0
            if not cond:
                ctx.candidate_space_modes[space.id] = HvacMode.OFF
                ctx.candidate_emitters[space.id] = []
                ctx.target_temps[space.id] = None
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
                ctx.candidate_space_modes[space.id] = HvacMode.COOL
                ctx.target_temps[space.id] = cond.comfort.cool_to
                ctx.candidate_emitters[space.id] = [e.id for e in space.emitters if isinstance(e, MiniSplitHead)]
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
        """Choose non-ambient-limited emitters when outdoor temperature is unavailable.

        Returns `(selected_emitters, fell_back_to_hp)`.
        """
        non_hp = [
            e for e in emitters if not isinstance(self.topology.get_producer(e.producer_id), InverterHeatPumpProducer)
        ]
        if non_hp:
            return _select_all_of_winning_type(non_hp, non_hp[0]), False
        hp_heads = [e for e in emitters if isinstance(e, MiniSplitHead)]
        return hp_heads, bool(hp_heads)

    def _dispatch_outdoor_unavailable(self, ctx: _EvalContext) -> None:
        """Fail-safe heating dispatch when outdoor temperature is unavailable."""
        ctx.explanations.append(
            "Outdoor temperature unavailable; failing safe to non-ambient-limited heating where available."
        )
        for space in ctx.heating_spaces:
            ctx.space_override_reasons[space.id] = _REASON_OUTDOOR_UNAVAILABLE
            selected, fell_back_to_hp = self._select_outdoor_unavailable_emitters(space.emitters)
            if fell_back_to_hp:
                ctx.explanations.append(
                    f"Space '{space.name}' has no non-ambient-limited heating source; "
                    "allowing heat pump fallback without outdoor temperature verification."
                )
            ctx.candidate_emitters[space.id] = [e.id for e in selected]
            for e in selected:
                if isinstance(e, HydronicEmitter):
                    ctx.requested_boiler_zones.add((e.producer_id, e.zone_id))

    def _select_heating_emitters(
        self,
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        ctx: _EvalContext,
    ) -> None:
        """Run ODU capacity sharing, boiler coalition pruning, and per-space emitter selection."""
        hp_caps_btu: dict[str, float] = {}
        ctx.capacity_peer_ids = (
            ctx.actively_calling_heat_ids if ctx.actively_calling_heat_ids else {s.id for s in ctx.heating_spaces}
        )
        for space in ctx.heating_spaces:
            hp_cap = self._space_available_hp_capacity_btu(
                space=space,
                outdoor_temp_f=outdoor_temp_f,
                calling_space_ids=ctx.capacity_peer_ids | {space.id},
            )
            hp_caps_btu[space.id] = hp_cap
            lf = min(1.0, ctx.space_required_rates[space.id] / hp_cap) if hp_cap > 0 else 1.0
            ctx.space_hp_load_fractions[space.id] = round(lf, 3)

        ctx.odu_load_fractions = self._compute_odu_load_fractions(
            heating_spaces=ctx.heating_spaces,
            actively_calling_heat_ids=ctx.plateau_heating_ids,
            space_required_rates=ctx.space_required_rates,
            outdoor_temp_f=outdoor_temp_f,
        )

        coalition_boiler_eval = self._evaluate_boiler_coalitions(
            heating_spaces=ctx.heating_spaces,
            actively_calling_heat_ids=ctx.actively_calling_heat_ids,
            plateau_heating_ids=ctx.plateau_heating_ids,
            snapshot=snapshot,
            outdoor_temp_f=outdoor_temp_f,
            space_required_rates=ctx.space_required_rates,
            space_hp_load_fractions=ctx.space_hp_load_fractions,
            odu_load_fractions=ctx.odu_load_fractions,
            out_coalition_spaces=ctx.coalition_spaces_by_boiler,
        )

        secondary_needs_shared_zone = self._find_shared_zones_needed_by_secondaries(hp_caps_btu, ctx)

        for space in ctx.heating_spaces:
            cond = snapshot.spaces[space.id]
            q_req = ctx.space_required_rates[space.id]
            lf = ctx.space_hp_load_fractions[space.id]
            actively_calling = space.id in ctx.actively_calling_heat_ids

            ranked = self._rank_space_emitters_with_coalition(
                space=space,
                snapshot=snapshot,
                outdoor_temp_f=outdoor_temp_f,
                load_btu=q_req,
                load_fraction=lf,
                coalition_eval=coalition_boiler_eval.get(space.id),
                odu_load_fractions=ctx.odu_load_fractions,
            )
            if not ranked:
                continue

            best_emitter, best_cost, best_eff = ranked[0]
            if best_cost == float("inf"):
                ctx.candidate_space_modes[space.id] = HvacMode.OFF
                ctx.candidate_emitters[space.id] = []
                ctx.space_override_reasons[space.id] = _REASON_HP_LOCKOUT
                ctx.explanations.append(
                    f"Space '{space.name}' heating unavailable: all delivery units locked out "
                    f"due to low outdoor temperature ({outdoor_temp_f:.1f}°F)."
                )
                continue

            ctx.space_costs[space.id] = round(best_cost, 2)
            ctx.space_cops[space.id] = round(best_eff, 2)
            ranked_by_id = {em.id: (c, ef) for em, c, ef in ranked}
            viable_ids = {em.id for em, c, _ in ranked if c != float("inf")}
            selected_emitters = _select_all_of_winning_type(space.emitters, best_emitter, viable_ids)

            if cond.recovery_mode == RecoveryMode.RAPID_ALL_SOURCES and cond.comfort.demands_heat(cond.current_temp):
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
                selected_emitters = self._apply_active_heating_overrides(
                    space=space,
                    selected_emitters=selected_emitters,
                    winning_type=type(best_emitter),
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
            ctx.space_costs[space.id] = round(first_cost, 2)
            ctx.space_cops[space.id] = round(first_eff, 2)
            ctx.space_override_reasons[space.id] = _REASON_SUPPORTING_SHARED_ZONE
            ctx.explanations.append(
                f"Space '{space.name}' dispatched boiler-only on shared zone "
                f"'{forced_shared_hydronics[0].zone_id}' to support secondary space with HP shortfall."
            )
            return forced_shared_hydronics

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

        if permanent_shortfall and alt_net > 0.0 and alt_rise >= self.config.min_progress_rate_f_per_hr:
            alt_cost, alt_eff = ranked_by_id.get(alt_emitters[0].id, (best_cost, best_eff))
            ctx.space_costs[space.id] = round(alt_cost, 2)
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
        """Record an explanation if hydronic heat was chosen while an HP head was locked out."""
        if not any(isinstance(e, HydronicEmitter) for e in selected_emitters):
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
                    "Dispatched hydronic heat."
                )
                return

    def _compute_space_crossover_temps(self, snapshot: SystemSnapshot, ctx: _EvalContext) -> None:
        """Compute instantaneous per-space economic crossover temperatures."""
        heating_space_ids = {s.id for s in ctx.heating_spaces}
        odu_peer_space_ids_by_odu: dict[str, set[str]] = {}
        if not ctx.outdoor_unavailable and ctx.heating_spaces:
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
                calling_on_odu = [sp for sp in odu_spaces if sp.id in ctx.plateau_heating_ids]
                peers = calling_on_odu if calling_on_odu else odu_spaces
                odu_peer_space_ids_by_odu[prod.id] = {sp.id for sp in peers}

        for space in self.topology.spaces:
            in_heating = (not ctx.outdoor_unavailable) and (space.id in heating_space_ids)
            sp_boiler_spaces: dict[str, list[Space]] = {}
            sp_boiler_emitters: dict[str, list[HydronicEmitter]] = {}
            sp_boiler_rts: dict[str, dict[str, float]] = {}

            if in_heating and space.id in ctx.plateau_heating_ids:
                space_mod_boiler_ids = {
                    e.producer_id
                    for e in space.emitters
                    if isinstance(e, HydronicEmitter)
                    and isinstance(self.topology.get_producer(e.producer_id), ModulatingBoilerProducer)
                }
                for b_id in space_mod_boiler_ids:
                    coal = ctx.coalition_spaces_by_boiler.get(b_id) or []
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

            if cond and cond.window_open and self.config.passive_ventilation_override:
                action = HvacAction.PASSIVE_VENTILATION
                final_mode = HvacMode.OFF
                emitter_ids = []
            elif final_mode == HvacMode.HEAT:
                action = (
                    HvacAction.IDLE
                    if cond
                    and cond.comfort.is_satisfied_heating(cond.current_temp, self.config.deadband_maintenance_buffer_f)
                    else HvacAction.HEATING
                )
            elif final_mode in (HvacMode.COOL, HvacMode.DRY):
                action = (
                    HvacAction.IDLE
                    if cond
                    and cond.comfort.is_satisfied_cooling(cond.current_temp, self.config.deadband_maintenance_buffer_f)
                    else HvacAction.COOLING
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
                active_load_btu = sum(
                    ctx.space_required_rates.get(s.id, 0.0)
                    for s in self.topology.get_spaces_for_producer(producer.id)
                    if (s_dir := space_directives.get(s.id)) is not None
                    and s_dir.hvac_mode != HvacMode.OFF
                    and any(
                        isinstance(e, HydronicEmitter)
                        and e.producer_id == producer.id
                        and e.id in s_dir.active_delivery_unit_ids
                        for e in s.emitters
                    )
                )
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
                    load_btu=active_load_btu if (is_active and not ctx.outdoor_unavailable) else None,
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

        return Diagnostics(
            economic_crossover_temp=round(crossover_temp, 1),
            system_phase=system_phase,
            odu_modes=odu_modes,
            space_costs_per_mmbtu=ctx.space_costs,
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
    ) -> list[DeliveryUnit]:
        """Return all heating delivery units in `space` currently within safe operating envelopes."""
        viable: list[DeliveryUnit] = []
        for emitter in space.emitters:
            producer = self.topology.get_producer(emitter.producer_id)
            if isinstance(producer, InverterHeatPumpProducer):
                if producer.is_within_envelope(outdoor_temp_f, self.config.heat_pump_min_temp_safety_band_f):
                    viable.append(emitter)
            elif isinstance(emitter, HydronicEmitter):
                if self._is_hydronic_zone_available_for_coalition(space, emitter, actively_calling_heat_ids):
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

    def _best_non_boiler_cost(
        self,
        space: Space,
        boiler_id: str,
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        load_btu: float,
        load_fraction: float,
        odu_load_fractions: dict[str, float] | None,
    ) -> float:
        """Return lowest delivered $/MMBtu among `space`'s emitters not served by `boiler_id`."""
        alt_tel = dict(snapshot.telemetry)
        if odu_load_fractions:
            alt_tel["odu_load_fractions"] = odu_load_fractions
        best_alt = float("inf")
        for e in space.emitters:
            if e.producer_id == boiler_id:
                continue
            cost, _ = self.economics.evaluate_delivery_unit_cost(
                delivery_unit=e,
                outdoor_temp_f=outdoor_temp_f,
                tariffs=snapshot.tariffs,
                topology=self.topology,
                load_btu=load_btu,
                telemetry=alt_tel,
                part_load=True,
                safety_band_f=self.config.heat_pump_min_temp_safety_band_f,
                load_fraction=load_fraction,
            )
            if cost < best_alt:
                best_alt = cost
        return best_alt

    def _solve_single_boiler_coalition(
        self,
        *,
        boiler: ModulatingBoilerProducer,
        eligible: list[Space],
        heating_spaces: list[Space],
        actively_calling_heat_ids: set[str],
        coalition_candidate_ids: set[str],
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        space_required_rates: dict[str, float],
        space_hp_load_fractions: dict[str, float],
    ) -> tuple[list[Space], float, float]:
        """Fixed-point prune a modulating boiler's eligible zone coalition."""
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
                outdoor_temp_f=outdoor_temp_f,
                room_temps_by_zone=room_temps_by_zone,
                call_minutes=call_mins,
                load_btu=total_load,
            )
            b_eff = b_state.efficiency
            b_cost = boiler.cost_per_mmbtu_at_efficiency(snapshot.tariffs, b_eff)

            coalition_ids = {s.id for s in coalition}
            non_coalition_active_ids = coalition_candidate_ids - coalition_ids
            next_coalition: list[Space] = []
            for s in coalition:
                leave_peer_ids = non_coalition_active_ids | {s.id}
                leave_spaces = [sp for sp in heating_spaces if sp.id in leave_peer_ids]
                leave_odu_lfs = self._compute_odu_load_fractions(
                    heating_spaces=leave_spaces,
                    actively_calling_heat_ids=leave_peer_ids,
                    space_required_rates=space_required_rates,
                    outdoor_temp_f=outdoor_temp_f,
                )
                best_alt = self._best_non_boiler_cost(
                    space=s,
                    boiler_id=boiler.id,
                    snapshot=snapshot,
                    outdoor_temp_f=outdoor_temp_f,
                    load_btu=space_required_rates[s.id],
                    load_fraction=space_hp_load_fractions[s.id],
                    odu_load_fractions=leave_odu_lfs,
                )
                if b_cost <= best_alt:
                    next_coalition.append(s)

            next_calling_ids = {s.id for s in next_coalition} & actively_calling_heat_ids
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

        return coalition, final_cost, final_eff

    def _evaluate_boiler_coalitions(
        self,
        heating_spaces: list[Space],
        actively_calling_heat_ids: set[str],
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        space_required_rates: dict[str, float],
        space_hp_load_fractions: dict[str, float],
        odu_load_fractions: dict[str, float] | None = None,
        out_coalition_spaces: dict[str, list[Space]] | None = None,
        plateau_heating_ids: set[str] | None = None,
    ) -> dict[str, dict[str, tuple[float, float]]]:
        """Solve multi-zone modulating boiler interdependence via top-down fixed-point pruning."""
        del odu_load_fractions  # per-leave ODU load fractions are recomputed inside fixed-point loop
        result: dict[str, dict[str, tuple[float, float]]] = {}
        coalition_candidate_ids = plateau_heating_ids if plateau_heating_ids is not None else actively_calling_heat_ids
        active_spaces = [s for s in heating_spaces if s.id in coalition_candidate_ids]
        if not active_spaces:
            return result

        for boiler in self.topology.producers:
            if not isinstance(boiler, ModulatingBoilerProducer):
                continue
            eligible = [
                s
                for s in active_spaces
                if any(
                    isinstance(e, HydronicEmitter)
                    and e.producer_id == boiler.id
                    and self._is_hydronic_zone_available_for_coalition(s, e, actively_calling_heat_ids)
                    for e in s.emitters
                )
            ]
            if not eligible:
                continue

            coalition, final_cost, final_eff = self._solve_single_boiler_coalition(
                boiler=boiler,
                eligible=eligible,
                heating_spaces=heating_spaces,
                actively_calling_heat_ids=actively_calling_heat_ids,
                coalition_candidate_ids=coalition_candidate_ids,
                snapshot=snapshot,
                outdoor_temp_f=outdoor_temp_f,
                space_required_rates=space_required_rates,
                space_hp_load_fractions=space_hp_load_fractions,
            )
            if out_coalition_spaces is not None:
                out_coalition_spaces[boiler.id] = list(coalition)
            for s in coalition:
                result.setdefault(s.id, {})[boiler.id] = (final_cost, final_eff)

        return result

    def _rank_space_emitters_with_coalition(
        self,
        space: Space,
        snapshot: SystemSnapshot,
        outdoor_temp_f: float,
        load_btu: float,
        load_fraction: float,
        coalition_eval: dict[str, tuple[float, float]] | None,
        odu_load_fractions: dict[str, float] | None = None,
    ) -> list[tuple[DeliveryUnit, float, float]]:
        """Rank space emitters using load-interpolated HP COP and joint coalition boiler economics."""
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
                    outdoor_temp_f=outdoor_temp_f,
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
            ctx.space_costs[secondary.id] = round(best_cost, 2)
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
