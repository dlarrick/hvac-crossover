"""Refrigerant mode safety and shared-zone arbitration engine."""

from __future__ import annotations

from typing import overload

from ..config import CoordinatorConfig
from ..models.delivery import DeliveryUnit, FurnaceRegister, HydronicEmitter, MiniSplitHead
from ..models.enums import HvacMode, SharedBoilerRole
from ..models.producers import InverterHeatPumpProducer
from ..models.spaces import Space, SpaceCondition
from ..models.topology import SystemTopology


def _yield_head(
    space: Space,
    head: MiniSplitHead,
    resolved_modes: dict[str, HvacMode],
    resolved_emitters: dict[str, list[str]] | None,
) -> None:
    """Remove a conflicting head from candidate emitters, turning the space OFF if none remain."""
    if resolved_emitters is not None:
        emitters = resolved_emitters.get(space.id, [])
        if head.id in emitters:
            emitters.remove(head.id)
        if not emitters:
            resolved_modes[space.id] = HvacMode.OFF
    else:
        resolved_modes[space.id] = HvacMode.OFF


def _collect_odu_heads(
    odu_id: str,
    topology: SystemTopology,
    resolved_modes: dict[str, HvacMode],
    resolved_emitters: dict[str, list[str]] | None,
) -> tuple[list[tuple[Space, MiniSplitHead]], list[tuple[Space, MiniSplitHead]]]:
    """Return `(heating_heads, cooling_heads)` currently requesting operation on `odu_id`."""
    heating_heads: list[tuple[Space, MiniSplitHead]] = []
    cooling_heads: list[tuple[Space, MiniSplitHead]] = []

    for space in topology.spaces:
        mode = resolved_modes.get(space.id, HvacMode.OFF)
        if mode == HvacMode.OFF:
            continue
        for d in space.emitters:
            if not (isinstance(d, MiniSplitHead) and d.producer_id == odu_id):
                continue
            if resolved_emitters is not None and d.id not in resolved_emitters.get(space.id, []):
                continue
            if mode == HvacMode.HEAT:
                heating_heads.append((space, d))
            elif mode in (HvacMode.COOL, HvacMode.DRY):
                cooling_heads.append((space, d))

    return heating_heads, cooling_heads


def _usable_fossil_emitters(
    space: Space,
    topology: SystemTopology,
    space_conditions: dict[str, SpaceCondition],
    passive_ventilation_override: bool = True,
) -> list[DeliveryUnit]:
    """Return fossil emitters (hydronic or furnace) in `space` physically usable during an ODU conflict."""
    usable: list[DeliveryUnit] = []
    for emitter in space.emitters:
        if not isinstance(emitter, HydronicEmitter | FurnaceRegister):
            continue
        prod = topology.get_producer(emitter.producer_id)
        if prod is None or prod.offline:
            continue
        if isinstance(emitter, HydronicEmitter):
            shared = topology.get_shared_hydronic_spaces(emitter.producer_id, emitter.zone_id)
            if len(shared) > 1 and space.shared_boiler_role == SharedBoilerRole.SECONDARY:
                primaries = [p for p in shared if p.shared_boiler_role == SharedBoilerRole.PRIMARY]
                if any(
                    p.id in space_conditions
                    and not (passive_ventilation_override and space_conditions[p.id].window_open)
                    and space_conditions[p.id].verified_demands_heat()
                    for p in primaries
                ):
                    usable.append(emitter)
            else:
                usable.append(emitter)
        else:
            usable.append(emitter)
    return usable


class ArbitratorEngine:
    """
    Enforces hardware physical safety constraints:
    1. Multi-split single-refrigerant mode locks (preventing heat/cool conflict faults).
    2. Shared hydronic zone valve arbitration (primary/secondary relationships).
    3. Window/skylight cutoffs for passive thermal banking.
    """

    def __init__(self, config: CoordinatorConfig) -> None:
        self.config = config

    @overload
    def arbitrate_odu_modes(
        self,
        requested_space_modes: dict[str, HvacMode],
        topology: SystemTopology,
        space_conditions: dict[str, SpaceCondition],
        candidate_emitters: None = None,
        requested_boiler_zones: None = None,
        freeze_protection_ids: set[str] | None = None,
    ) -> tuple[dict[str, HvacMode], list[str]]: ...

    @overload
    def arbitrate_odu_modes(
        self,
        requested_space_modes: dict[str, HvacMode],
        topology: SystemTopology,
        space_conditions: dict[str, SpaceCondition],
        candidate_emitters: dict[str, list[str]],
        requested_boiler_zones: set[tuple[str, str]] | None = None,
        freeze_protection_ids: set[str] | None = None,
    ) -> tuple[dict[str, HvacMode], dict[str, list[str]], set[tuple[str, str]], list[str]]: ...

    def arbitrate_odu_modes(
        self,
        requested_space_modes: dict[str, HvacMode],
        topology: SystemTopology,
        space_conditions: dict[str, SpaceCondition],
        candidate_emitters: dict[str, list[str]] | None = None,
        requested_boiler_zones: set[tuple[str, str]] | None = None,
        freeze_protection_ids: set[str] | None = None,
    ) -> (
        tuple[dict[str, HvacMode], list[str]]
        | tuple[dict[str, HvacMode], dict[str, list[str]] | None, set[tuple[str, str]], list[str]]
    ):
        """
        Ensures all heads on each ODU operate in a compatible refrigerant mode.
        """
        resolved_modes = dict(requested_space_modes)
        resolved_emitters = (
            {k: list(v) for k, v in candidate_emitters.items()} if candidate_emitters is not None else None
        )
        resolved_boiler_zones = set(requested_boiler_zones) if requested_boiler_zones is not None else set()
        explanations: list[str] = []

        for odu in topology.producers:
            if not isinstance(odu, InverterHeatPumpProducer) or odu.supports_simultaneous_heat_cool:
                continue
            heating_heads, cooling_heads = _collect_odu_heads(odu.id, topology, resolved_modes, resolved_emitters)
            if not heating_heads or not cooling_heads:
                continue
            self._resolve_odu_conflict(
                odu_id=odu.id,
                heating_heads=heating_heads,
                cooling_heads=cooling_heads,
                topology=topology,
                space_conditions=space_conditions,
                resolved_modes=resolved_modes,
                resolved_emitters=resolved_emitters,
                resolved_boiler_zones=resolved_boiler_zones,
                explanations=explanations,
                freeze_protection_ids=freeze_protection_ids or set(),
            )

        if candidate_emitters is None and requested_boiler_zones is None:
            return resolved_modes, explanations
        return resolved_modes, resolved_emitters, resolved_boiler_zones, explanations

    def _resolve_odu_conflict(
        self,
        *,
        odu_id: str,
        heating_heads: list[tuple[Space, MiniSplitHead]],
        cooling_heads: list[tuple[Space, MiniSplitHead]],
        topology: SystemTopology,
        space_conditions: dict[str, SpaceCondition],
        resolved_modes: dict[str, HvacMode],
        resolved_emitters: dict[str, list[str]] | None,
        resolved_boiler_zones: set[tuple[str, str]],
        explanations: list[str],
        freeze_protection_ids: set[str],
    ) -> None:
        """Resolve an opposing heat vs. cool request conflict on a single ODU."""

        # Emergency freeze protection unconditionally overrides cooling on the same ODU
        if any(s.id in freeze_protection_ids for s, _ in heating_heads):
            for s, head in cooling_heads:
                _yield_head(s, head, resolved_modes, resolved_emitters)
                explanations.append(
                    f"ODU Mode Conflict on '{odu_id}': Head '{head.id}' in Space '{s.name}' cooling paused; "
                    "freeze protection heating prioritized on shared ODU."
                )
            return

        def is_in_deadband(sp: Space) -> bool:
            if sp.id in freeze_protection_ids:
                return False
            c = space_conditions.get(sp.id)
            return bool(c) and not c.verified_demands_heat() and not c.verified_demands_cool()

        if all(is_in_deadband(s) for s, _ in heating_heads) and any(not is_in_deadband(s) for s, _ in cooling_heads):
            for s, head in heating_heads:
                _yield_head(s, head, resolved_modes, resolved_emitters)
                explanations.append(
                    f"ODU Mode Conflict on '{odu_id}': Head '{head.id}' in Space '{s.name}' turned OFF "
                    "(space in deadband float) to allow cooling on active space(s)."
                )
            return

        if all(is_in_deadband(s) for s, _ in cooling_heads) and any(not is_in_deadband(s) for s, _ in heating_heads):
            for s, head in cooling_heads:
                _yield_head(s, head, resolved_modes, resolved_emitters)
                explanations.append(
                    f"ODU Mode Conflict on '{odu_id}': Head '{head.id}' in Space '{s.name}' turned OFF "
                    "(space in deadband float) to allow heating on active space(s)."
                )
            return

        remaining_heaters: list[tuple[Space, MiniSplitHead]] = []
        threshold_f = self.config.boiler_conflict_recovery_threshold_f
        for s, head in heating_heads:
            cond = space_conditions.get(s.id)
            deficit = cond.verified_heat_deficit() if cond else 0.0
            in_recovery = deficit >= threshold_f
            has_other_active_emitter = resolved_emitters is not None and any(
                e_id != head.id for e_id in resolved_emitters.get(s.id, [])
            )
            usable_fossil = _usable_fossil_emitters(
                s,
                topology,
                space_conditions,
                passive_ventilation_override=self.config.passive_ventilation_override,
            )

            if in_recovery and usable_fossil:
                f_emitter = usable_fossil[0]
                if resolved_emitters is not None:
                    resolved_emitters[s.id] = [
                        e_id
                        for e_id in resolved_emitters.get(s.id, [])
                        if not any(isinstance(e, MiniSplitHead) and e.id == e_id for e in s.emitters)
                    ]
                    if f_emitter.id not in resolved_emitters[s.id]:
                        resolved_emitters[s.id].append(f_emitter.id)
                if isinstance(f_emitter, HydronicEmitter):
                    resolved_boiler_zones.add((f_emitter.producer_id, f_emitter.zone_id))
                resolved_modes[s.id] = HvacMode.HEAT
                backup_label = "hydronic boiler" if isinstance(f_emitter, HydronicEmitter) else "furnace"
                explanations.append(
                    f"ODU Mode Conflict on '{odu_id}': Space '{s.name}' in setback recovery "
                    f"(deficit {deficit:.1f}°F >= {threshold_f:.1f}°F) "
                    f"diverted heating to {backup_label} to allow cooling on other space(s)."
                )
            elif has_other_active_emitter:
                if resolved_emitters is not None and head.id in resolved_emitters.get(s.id, []):
                    resolved_emitters[s.id].remove(head.id)
                explanations.append(
                    f"ODU Mode Conflict on '{odu_id}': Head '{head.id}' in Space '{s.name}' "
                    f"paused to allow cooling; Space '{s.name}' maintains heating via other delivery unit(s)."
                )
            elif not in_recovery:
                _yield_head(s, head, resolved_modes, resolved_emitters)
                explanations.append(
                    f"ODU Mode Conflict on '{odu_id}': Space '{s.name}' heating paused on '{head.id}' "
                    f"(deficit {deficit:.1f}°F < {threshold_f:.1f}°F); cooling prioritized without boiler fallback."
                )
            else:
                remaining_heaters.append((s, head))

        if not remaining_heaters:
            return

        max_cooling_priority = max(s.priority for s, _ in cooling_heads)
        max_heating_priority = max(s.priority for s, _ in remaining_heaters)
        if max_cooling_priority > max_heating_priority:
            for s, head in remaining_heaters:
                _yield_head(s, head, resolved_modes, resolved_emitters)
                explanations.append(
                    f"ODU Mode Conflict on '{odu_id}': Space '{s.name}' heating paused; "
                    "cooling prioritized on higher-priority space."
                )
        else:
            for s, head in cooling_heads:
                _yield_head(s, head, resolved_modes, resolved_emitters)
                explanations.append(
                    f"ODU Mode Conflict on '{odu_id}': Space '{s.name}' cooling paused; "
                    "heating prioritized on higher-priority space."
                )

    def arbitrate_shared_boiler_zones(
        self,
        requested_boiler_zones: set[tuple[str, str]],
        topology: SystemTopology,
        space_conditions: dict[str, SpaceCondition],
        candidate_emitters: dict[str, list[str]] | None = None,
        force_approved_zones: set[tuple[str, str]] | None = None,
    ) -> tuple[set[tuple[str, str]], list[tuple[Space, tuple[str, str], str]]]:
        """
        Arbitrates multiple spaces sharing the same boiler zone valve (e.g. Floor 2 Z2).
        Returns: `(approved_boiler_zones, vetoed_secondary_spaces)` where each vetoed entry
        is `(secondary_space, zone_key, primary_name)`.
        """
        approved_zones = set(requested_boiler_zones)
        vetoed_secondaries: list[tuple[Space, tuple[str, str], str]] = []
        forced = force_approved_zones or set()

        all_zones = {
            (d.producer_id, d.zone_id) for s in topology.spaces for d in s.emitters if isinstance(d, HydronicEmitter)
        }

        for boiler_id, zone_id in all_zones:
            zone_key = (boiler_id, zone_id)
            if zone_key not in approved_zones:
                continue
            if zone_key in forced:
                continue
            shared_spaces = topology.get_shared_hydronic_spaces(boiler_id, zone_id)
            if len(shared_spaces) <= 1:
                continue

            primaries = [s for s in shared_spaces if s.shared_boiler_role == SharedBoilerRole.PRIMARY]
            secondaries = [s for s in shared_spaces if s.shared_boiler_role == SharedBoilerRole.SECONDARY]

            def space_calls_zone(sp: Space) -> bool:
                return any(
                    isinstance(e, HydronicEmitter)
                    and (e.producer_id, e.zone_id) == zone_key
                    and (candidate_emitters is None or e.id in candidate_emitters.get(sp.id, []))
                    for e in sp.emitters
                )

            primary_calling = any(
                p.id in space_conditions
                and space_conditions[p.id].verified_demands_heat()
                and (candidate_emitters is None or space_calls_zone(p))
                for p in primaries
            )
            if primary_calling:
                continue

            primary_maintaining = any(
                p.id in space_conditions
                and space_conditions[p.id].verified_maintains_heat(self.config.deadband_maintenance_buffer_f)
                and (candidate_emitters is None or space_calls_zone(p))
                for p in primaries
            )
            any_sec_calling = any(
                sec.id in space_conditions and space_conditions[sec.id].verified_demands_heat() for sec in secondaries
            )
            if not (primary_maintaining and not any_sec_calling):
                approved_zones.discard(zone_key)
            primary_name = primaries[0].name if primaries else "Primary space"
            for secondary in secondaries:
                if not space_calls_zone(secondary):
                    continue
                sec_calling = (
                    secondary.id in space_conditions and space_conditions[secondary.id].verified_demands_heat()
                )
                if primary_maintaining and not sec_calling:
                    # Both Primary and Secondary are idle inside the deadband maintenance buffer
                    # while Primary holds this boiler zone; keep Secondary aligned to prevent
                    # flip-flopping onto an alternative ODU on every thermostat off-cycle.
                    continue
                if candidate_emitters is not None:
                    candidate_emitters[secondary.id] = [
                        e_id
                        for e_id in candidate_emitters.get(secondary.id, [])
                        if not any(
                            isinstance(e, HydronicEmitter) and (e.producer_id, e.zone_id) == zone_key and e.id == e_id
                            for e in secondary.emitters
                        )
                    ]
                vetoed_secondaries.append((secondary, zone_key, primary_name))

        return approved_zones, vetoed_secondaries
