"""Space (Room), Comfort Range, and dynamic Space Condition models."""

from dataclasses import dataclass, field

from .delivery import DeliveryUnit
from .enums import RecoveryMode, SharedBoilerRole
from .producers import interpolate_points

# Whole-house gross UA per sq ft (BTU/(hr-°F-sqft)) anchored to Manual J / ASHRAE / PHIUS benchmarks:
# - UA: Overall heat-loss coefficient (envelope conduction A/R + air infiltration) in BTU/(hr-°F),
#   normalized here by conditioned floor area. https://en.wikipedia.org/wiki/Thermal_transmittance
# - ACH50: Air Changes per Hour at 50 Pa blower-door test pressure (airtightness; lower is tighter).
#   https://en.wikipedia.org/wiki/Blower_door
# - ERV: Energy Recovery Ventilator (recovers heat/moisture from exhaust air).
#   https://en.wikipedia.org/wiki/Energy_recovery_ventilation
# - Manual J (ACCA residential load calc): https://www.acca.org/standards/technical-manuals/manual-j
# - ASHRAE Fundamentals: https://www.ashrae.org/technical-resources/ashrae-handbook
# - PHIUS (Passive House Institute US): https://www.phius.org/passive-building/what-passive-building
ENVELOPE_UA_ANCHORS: tuple[tuple[float, float], ...] = (
    (1.0, 0.70),  # Uninsulated & very drafty (pre-1920s, ~18 ACH50)
    (3.0, 0.42),  # Older, minimal wall insulation (~12 ACH50)
    (5.0, 0.26),  # Average existing home (1970s-90s, ~7 ACH50)
    (7.0, 0.16),  # Modern code-built / well-insulated & air-sealed (~3 ACH50)
    (9.0, 0.09),  # High-performance / net-zero ready (~1.5 ACH50)
    (10.0, 0.06),  # Airtight Passive House (PHIUS/PHI, 0.6 ACH50 + ERV)
)

# Effective thermal capacitance multipliers over enclosed air mass (~0.018 BTU/(cuft-°F))
THERMAL_MASS_ANCHORS: tuple[tuple[float, float], ...] = (
    (1.0, 6.0),  # Lightweight & fast-changing (drywall/carpet)
    (2.0, 10.0),  # Low
    (3.0, 14.0),  # Average (wood/plaster)
    (4.0, 28.0),  # High (heavy plaster/hardwood)
    (5.0, 48.0),  # Heavy thermal mass (masonry/concrete slab)
)

# Conservative baseline internal heat gains (appliances, lighting, occupants)
DEFAULT_INTERNAL_GAIN_BTU_PER_HR_SQFT: float = 1.0


@dataclass(frozen=True)
class ComfortRange:
    """
    Dual-boundary comfort range supporting open-ended floats and deadbands.
    - heat_to=None: Uncontrolled on the low end (no heating).
    - cool_to=None: Uncontrolled on the high end (no cooling).
    - Both None: Completely uncontrolled (e.g. passive thermal mass banking).
    """

    heat_to: float | None = None
    cool_to: float | None = None

    def demands_heat(self, current_temp: float) -> bool:
        """True if temperature has fallen below the heating comfort boundary."""
        return self.heat_to is not None and current_temp < self.heat_to

    def demands_cool(self, current_temp: float) -> bool:
        """True if temperature has risen above the cooling comfort boundary."""
        return self.cool_to is not None and current_temp > self.cool_to

    def is_in_deadband(self, current_temp: float) -> bool:
        """True if current temperature sits comfortably inside the deadband (zero energy needed)."""
        return not self.demands_heat(current_temp) and not self.demands_cool(current_temp)

    def is_satisfied_heating(self, current_temp: float, buffer: float = 0.5) -> bool:
        """True if current temperature has cleared the heating maintenance buffer."""
        if self.heat_to is None:
            return True
        return current_temp >= self.heat_to + buffer

    def is_satisfied_cooling(self, current_temp: float, buffer: float = 0.5) -> bool:
        """True if current temperature has cleared the cooling maintenance buffer."""
        if self.cool_to is None:
            return True
        return current_temp <= self.cool_to - buffer

    def heat_deficit(self, current_temp: float) -> float:
        """Returns degrees below heating setpoint, or 0.0."""
        if self.heat_to is not None:
            return max(0.0, self.heat_to - current_temp)
        return 0.0

    def cool_deficit(self, current_temp: float) -> float:
        """Returns degrees above cooling setpoint, or 0.0."""
        if self.cool_to is not None:
            return max(0.0, current_temp - self.cool_to)
        return 0.0


@dataclass
class Space:
    """
    A distinct living space / room with associated delivery hardware and thermal geometry.
    """

    id: str
    name: str
    emitters: list[DeliveryUnit] = field(default_factory=list)

    # Geometry & Thermal Mass
    floor_area_sqft: float = 300.0
    ceiling_height_ft: float = 9.0
    envelope_score: float = 5.0  # 1.0 (uninsulated) to 10.0 (Passive House)
    thermal_mass: float = 3.0  # 1.0 (very low) to 5.0 (very high), decimals supported
    load_factor: float = 1.0  # Heat-loss & coupled-mass multiplier (>1.0 for stack effect / stairwell)

    # Arbitration & Priority
    priority: int = 5  # Higher values win ODU mode conflicts
    shared_boiler_role: SharedBoilerRole = SharedBoilerRole.INDEPENDENT

    @property
    def volume_cuft(self) -> float:
        return self.floor_area_sqft * self.ceiling_height_ft

    @property
    def ua_factor(self) -> float:
        """
        Approximate overall gross heat loss coefficient (BTU/hr per °F delta)
        derived from the 1-10 envelope_score using a non-linear piecewise curve
        anchored to Manual J / ASHRAE / PHIUS whole-house benchmarks.
        """
        return self.floor_area_sqft * interpolate_points(ENVELOPE_UA_ANCHORS, float(self.envelope_score))

    @property
    def thermal_capacitance_btu_per_f(self) -> float:
        """
        Combined thermal storage mass (enclosed air + walls/framing/flooring)
        derived from the 1.0-5.0 thermal_mass rating (piecewise-linearly interpolated),
        scaled by `load_factor` to account for thermally coupled stairwell/hallway
        structure. Used to calculate required BTUs for setback recovery pull-up and
        capacity-shortfall rise rate.
        """
        # Air mass: ~0.018 BTU/cuft-°F
        air_mass = self.volume_cuft * 0.018
        multiplier = interpolate_points(THERMAL_MASS_ANCHORS, float(self.thermal_mass))
        # Scale capacitance upward for thermally coupled stairwell/hallway mass (load_factor > 1.0),
        # without shrinking a sheltered interior room's own structural thermal mass below 1.0x.
        return air_mass * multiplier * max(1.0, float(self.load_factor))

    def estimated_heat_loss_btu_per_hr(
        self,
        indoor_temp_f: float,
        outdoor_temp_f: float,
        include_internal_gains: bool = True,
    ) -> float:
        """
        Calculates instantaneous net mechanical heating load (BTU/hr).

        `load_factor` scales gross envelope/infiltration heat loss (e.g. stack effect
        and open stairwells) before subtracting baseline internal heat gains
        (1.0 BTU/(hr-sqft) for appliances, lighting, and occupants).
        """
        delta_t = max(0.0, indoor_temp_f - outdoor_temp_f)
        gross_loss = self.ua_factor * delta_t * max(0.0, float(self.load_factor))
        if include_internal_gains:
            internal_gains = self.floor_area_sqft * DEFAULT_INTERNAL_GAIN_BTU_PER_HR_SQFT
            return max(0.0, gross_loss - internal_gains)
        return gross_loss


@dataclass(frozen=True)
class SpaceCondition:
    """
    Dynamic snapshot of conditions and demand within a space at evaluation time.

    Optional `temp_confidence_range` carries a directional uncertainty interval
    `(t_low, t_high)` in °F (e.g. when a space's only reading comes from an `off`
    exterior-wall mini-split thermistor). Heating recovery and shortfall logic
    uses the conservative upper bound so unverified cold-soak bias does not
    trigger spurious overrides.
    """

    current_temp: float
    comfort: ComfortRange
    window_open: bool = False
    occupied: bool = True
    recovery_mode: RecoveryMode = RecoveryMode.AUTO
    temp_confidence_range: tuple[float, float] | None = None

    def verified_heat_deficit(self) -> float:
        """Conservative heating deficit (°F) accounting for upper temperature uncertainty."""
        if self.temp_confidence_range is None:
            return self.comfort.heat_deficit(self.current_temp)
        t_low, t_high = self.temp_confidence_range
        upper_temp = max(self.current_temp, float(t_low), float(t_high))
        return self.comfort.heat_deficit(upper_temp)

    def verified_demands_heat(self) -> bool:
        """True if space has a verified heating deficit even at the upper confidence bound."""
        return self.verified_heat_deficit() > 0.0

    def verified_maintains_heat(self, buffer: float = 0.5) -> bool:
        """True if space is actively heating or maintaining plateau inside `buffer`,
        accounting for upper temperature uncertainty when degraded."""
        if self.comfort.heat_to is None:
            return False
        if self.temp_confidence_range is None:
            upper_temp = self.current_temp
        else:
            t_low, t_high = self.temp_confidence_range
            upper_temp = max(self.current_temp, float(t_low), float(t_high))
        return not self.comfort.is_satisfied_heating(upper_temp, buffer)

    def verified_cool_deficit(self) -> float:
        """Conservative cooling deficit (°F) accounting for lower temperature uncertainty."""
        if self.temp_confidence_range is None:
            return self.comfort.cool_deficit(self.current_temp)
        t_low, t_high = self.temp_confidence_range
        lower_temp = min(self.current_temp, float(t_low), float(t_high))
        return self.comfort.cool_deficit(lower_temp)

    def verified_demands_cool(self) -> bool:
        """True if space has a verified cooling deficit even at the lower confidence bound."""
        return self.verified_cool_deficit() > 0.0

    def verified_maintains_cool(self, buffer: float = 0.5) -> bool:
        """True if space is actively cooling or maintaining plateau inside `buffer`,
        accounting for lower temperature uncertainty when degraded."""
        if self.comfort.cool_to is None:
            return False
        if self.temp_confidence_range is None:
            lower_temp = self.current_temp
        else:
            t_low, t_high = self.temp_confidence_range
            lower_temp = min(self.current_temp, float(t_low), float(t_high))
        return not self.comfort.is_satisfied_cooling(lower_temp, buffer)
