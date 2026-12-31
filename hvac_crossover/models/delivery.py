"""Terminal delivery units (Mini-split heads, baseboard loops, radiators, TRVs, air handlers)."""

from abc import ABC
from dataclasses import dataclass
from typing import TypedDict

from .enums import EmitterType


class HydronicEmitterSpec(TypedDict):
    """Nominal hydronic design operating specs per emitter type."""

    design_water_temp_f: float
    design_delta_t_f: float
    design_gpm: float
    odr_temp_range: tuple[float, float]


# Fitted power-law constants for standard 3/4" residential fin-tube baseboard
# (Slant/Fin Fine/Line 30 I=B=R ratings, 110-180°F AWT at 65°F entering air):
# q_per_ft = FIN_TUBE_BASEBOARD_COEFF * (AWT - T_room) ** FIN_TUBE_BASEBOARD_EXP
FIN_TUBE_BASEBOARD_COEFF: float = 0.4371
FIN_TUBE_BASEBOARD_EXP: float = 1.518
HYDRONIC_RATING_REF_DELTA_T_F: float = 115.0  # 180°F water - 65°F entering air

HYDRONIC_EMITTER_EXPONENTS: dict[EmitterType, float] = {
    EmitterType.FIN_TUBE_BASEBOARD: FIN_TUBE_BASEBOARD_EXP,
    EmitterType.CAST_IRON_RADIATOR: 1.3,
    EmitterType.IN_FLOOR_RADIANT: 1.1,
    EmitterType.KICKSPACE: 1.0,
    EmitterType.HYDRO_AIR: 1.0,
}

HYDRONIC_EMITTER_CHARACTERISTICS: dict[EmitterType, HydronicEmitterSpec] = {
    EmitterType.FIN_TUBE_BASEBOARD: {
        "design_water_temp_f": 160.0,
        "design_delta_t_f": 20.0,
        "design_gpm": 3.5,
        "odr_temp_range": (180.0, 120.0),  # at 0°F -> 65°F outdoor
    },
    EmitterType.CAST_IRON_RADIATOR: {
        "design_water_temp_f": 150.0,
        "design_delta_t_f": 20.0,
        "design_gpm": 3.5,
        "odr_temp_range": (160.0, 110.0),
    },
    EmitterType.IN_FLOOR_RADIANT: {
        "design_water_temp_f": 110.0,
        "design_delta_t_f": 10.0,
        "design_gpm": 4.5,
        "odr_temp_range": (110.0, 85.0),
    },
    EmitterType.KICKSPACE: {
        "design_water_temp_f": 140.0,
        "design_delta_t_f": 15.0,
        "design_gpm": 3.0,
        "odr_temp_range": (150.0, 115.0),
    },
    EmitterType.HYDRO_AIR: {
        "design_water_temp_f": 130.0,
        "design_delta_t_f": 25.0,
        "design_gpm": 4.0,
        "odr_temp_range": (140.0, 110.0),
    },
}


@dataclass(kw_only=True)
class DeliveryUnit(ABC):
    """Abstract base class for heat/cool delivery hardware in a room."""

    id: str
    name: str = ""
    emitter_type: EmitterType
    producer_id: str


@dataclass(kw_only=True)
class MiniSplitHead(DeliveryUnit):
    """
    Ductless indoor head (wall, cassette, floor) or ducted air handler.
    Connected to a specific Inverter Heat Pump ODU.
    """

    emitter_type: EmitterType = EmitterType.DUCTLESS_HEAD
    nominal_btu: float = 12000.0
    unconditioned_line_length_ft: float = 0.0

    def effective_cop(self, base_cop: float, outdoor_temp_f: float) -> float:
        """
        Adjusts COP for convective thermal loss along unconditioned line runs
        (e.g., lines passing through freezing attics or exterior chases in winter).
        """
        if self.unconditioned_line_length_ft <= 0:
            return base_cop

        # Heat loss is proportional to delta between vapor line (~135°F) and unconditioned ambient
        temp_delta = max(0.0, 135.0 - outdoor_temp_f)
        # Approximate 0.06% loss per foot per 100°F delta for R-3/R-4 insulated lines
        loss_fraction = (self.unconditioned_line_length_ft * 0.0006) * (temp_delta / 100.0)
        derate_factor = max(0.80, 1.0 - loss_fraction)
        return base_cop * derate_factor


@dataclass(frozen=True)
class HydronicElement:
    """
    A passive hydronic heat-emitting sub-element within a controlled zone loop
    (e.g., a run of fin-tube baseboard or a kickspace fan-coil sharing one zone thermostat).
    """

    emitter_type: EmitterType = EmitterType.FIN_TUBE_BASEBOARD
    length_ft: float | None = None
    rated_btu_at_180f: float | None = None
    fan_speed_factor: float = 1.0
    aquastat_cutin_f: float | None = None
    exponent: float | None = None

    def output_btu_per_hr(self, avg_water_temp_f: float, room_temp_f: float = 68.0) -> float:
        """
        Calculates steady-state heat emission (BTU/hr) at a given average water temperature
        and entering room air temperature.
        """
        if self.aquastat_cutin_f is not None and avg_water_temp_f < self.aquastat_cutin_f:
            return 0.0
        dt_wa = max(0.0, avg_water_temp_f - room_temp_f)
        if dt_wa <= 0.0:
            return 0.0

        exp = (
            self.exponent
            if self.exponent is not None
            else HYDRONIC_EMITTER_EXPONENTS.get(self.emitter_type, FIN_TUBE_BASEBOARD_EXP)
        )
        if self.emitter_type == EmitterType.FIN_TUBE_BASEBOARD and self.length_ft is not None:
            return max(0.0, self.length_ft) * FIN_TUBE_BASEBOARD_COEFF * (dt_wa**exp)
        if self.rated_btu_at_180f is not None:
            scaled = max(0.0, self.rated_btu_at_180f) * ((dt_wa / HYDRONIC_RATING_REF_DELTA_T_F) ** exp)
            return scaled * max(0.0, self.fan_speed_factor)
        return 0.0


def solve_elements_output_and_delta_t(
    elements: tuple["HydronicElement", ...] | list["HydronicElement"],
    supply_temp_f: float,
    room_temp_f: float = 68.0,
    flow_gpm: float = 3.5,
) -> tuple[float, float]:
    """
    Self-consistently solves coupled water-to-air heat transfer and mass-flow energy
    balance for a collection of passive hydronic elements sharing one zone loop.
    Returns (total_output_btu_per_hr, zone_delta_t_f).
    """
    gpm = max(0.1, float(flow_gpm))
    if not elements or supply_temp_f <= room_temp_f:
        return 0.0, 0.0

    max_dt = max(0.0, supply_temp_f - room_temp_f)
    # f(dt) = Q(T_sup - dt/2) / (500 * gpm) - dt is strictly decreasing in dt.
    # Bisection converges monotonically even across discontinuous kickspace aquastat cut-ins.
    lo = 0.0
    hi = max_dt
    for _ in range(32):
        mid = 0.5 * (lo + hi)
        awt = supply_temp_f - (mid / 2.0)
        q_mid = sum(el.output_btu_per_hr(awt, room_temp_f) for el in elements)
        if q_mid / (500.0 * gpm) > mid:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.005:
            break

    dt = 0.5 * (lo + hi)
    awt_lo = supply_temp_f - (lo / 2.0)
    awt_hi = supply_temp_f - (hi / 2.0)
    q_lo = sum(el.output_btu_per_hr(awt_lo, room_temp_f) for el in elements)
    q_hi = sum(el.output_btu_per_hr(awt_hi, room_temp_f) for el in elements)
    # At a discontinuous aquastat threshold, the physical loop cycles to maintain
    # energy balance Q == 500 * gpm * dt bounded between q_hi and q_lo.
    q_balance = 500.0 * gpm * dt
    if q_hi <= q_balance <= q_lo:
        q_total = q_balance
    else:
        q_total = min(q_lo, 500.0 * gpm * max_dt)
        dt = min(max_dt, q_total / (500.0 * gpm))
    return q_total, dt


@dataclass(kw_only=True)
class HydronicEmitter(DeliveryUnit):
    """
    Hydronic water loop emitter (fin-tube baseboard, cast-iron radiator, in-floor radiant, etc.).
    Connected to a central boiler producer via a shared or dedicated zone valve.
    """

    emitter_type: EmitterType = EmitterType.FIN_TUBE_BASEBOARD
    zone_id: str = "z1"
    design_water_temp_f: float = 160.0
    design_delta_t_f: float = 20.0
    design_gpm: float = 3.5
    elements: tuple[HydronicElement, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.elements, list):
            self.elements = tuple(self.elements)
        if self.emitter_type in HYDRONIC_EMITTER_CHARACTERISTICS:
            specs = HYDRONIC_EMITTER_CHARACTERISTICS[self.emitter_type]
            if self.design_water_temp_f == 160.0 and self.emitter_type != EmitterType.FIN_TUBE_BASEBOARD:
                self.design_water_temp_f = specs["design_water_temp_f"]
            if self.design_delta_t_f == 20.0 and self.emitter_type != EmitterType.FIN_TUBE_BASEBOARD:
                self.design_delta_t_f = specs["design_delta_t_f"]
            if self.design_gpm == 3.5 and self.emitter_type != EmitterType.FIN_TUBE_BASEBOARD:
                self.design_gpm = specs["design_gpm"]

    def estimate_output_and_delta_t(
        self,
        supply_temp_f: float,
        room_temp_f: float = 68.0,
        flow_gpm: float | None = None,
    ) -> tuple[float, float]:
        """
        Estimates (output_btu_per_hr, zone_delta_t_f) for this emitter at a given supply
        water temperature and room air temperature.

        When passive `elements` are configured, solves the coupled water-to-air heat transfer
        and mass-flow energy balance self-consistently. When `elements` is empty, falls back
        to the configured `design_delta_t_f` and `design_gpm`.
        """
        gpm = max(0.1, flow_gpm if flow_gpm is not None else self.design_gpm)
        if not self.elements:
            dt = min(self.design_delta_t_f, max(0.0, supply_temp_f - room_temp_f))
            return 500.0 * gpm * dt, dt

        return solve_elements_output_and_delta_t(
            elements=self.elements,
            supply_temp_f=supply_temp_f,
            room_temp_f=room_temp_f,
            flow_gpm=gpm,
        )


@dataclass(kw_only=True)
class FurnaceRegister(DeliveryUnit):
    """
    Central ducted warm-air supply register or zone.
    Connected to a central FurnaceProducer.
    """

    emitter_type: EmitterType = EmitterType.DUCTED_AIR_HANDLER


@dataclass(kw_only=True)
class SmartRadiatorValve(DeliveryUnit):
    """
    Individual Thermostatic Radiator Valve (TRV) providing 1:1 micro-zoning.
    """

    emitter_type: EmitterType = EmitterType.TRV
    zone_id: str = "z1"
    valve_id: str = "trv_1"
    design_water_temp_f: float = 180.0
