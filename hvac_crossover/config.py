"""Coordinator configuration, policies, and operational thresholds."""

from dataclasses import dataclass


@dataclass
class CoordinatorConfig:
    """
    Configurable policies, thresholds, and safety parameters for the DualFuelCoordinator.
    """

    # Thermal Recovery vs Plateau Boundaries
    recovery_delta_threshold_f: float = 3.0  # Deficit >= 3.0°F -> engage high-capacity boiler recovery
    plateau_delta_threshold_f: float = 1.0  # Deficit <= 1.0°F -> hand off to heat pump plateau
    boiler_conflict_recovery_threshold_f: float = (
        2.0  # Deficit >= 2.0°F during ODU conflict -> allow fallback to boiler
    )

    # Absolute Outdoor Temperature Safeguards
    heat_pump_min_temp_safety_band_f: float = (
        5.0  # Configurable safety band in °F above operational envelope before lockout
    )

    # Space Freeze-Protection Fail-Safe
    # When any space drops below this temperature (°F), engage all available safe online
    # heating emitters regardless of schedule, OFF/COOL mode, or open-window interlocks.
    # Set to None (or <= 0) to disable.
    freeze_protection_temp_f: float | None = 45.0
    freeze_protection_hysteresis_f: float = 2.0

    # Operational Interlocks
    passive_ventilation_override: bool = True  # Open window/skylight forces space delivery units to OFF
    enforce_odu_mode_locks: bool = True  # Enforce single-refrigerant mode lock across heads on same ODU

    # Setpoint Plateau Maintenance
    # Degrees in °F inside comfort boundary where an inverter head maintains plateau rather than idling
    deadband_maintenance_buffer_f: float = 0.5

    # Physics-Based Recovery & Capacity Shortfall Thresholds
    # Time horizon (hours) over which thermal deficit is converted to required recovery heating rate
    # for computing load-dependent heat pump COP.
    recovery_horizon_hours: float = 1.0
    # Minimum acceptable net temperature rise rate (°F/hr) when calling for heat; below this
    # threshold a producer is treated as experiencing a true capacity shortfall.
    min_progress_rate_f_per_hr: float = 0.5
