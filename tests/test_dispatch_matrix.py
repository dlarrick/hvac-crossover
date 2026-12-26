"""Comprehensive first-principles multi-dimensional dispatch matrix tests.

Exercises 1,082 cells across four structured matrices:
1. Main Exhaustive Matrix (861 cells): ALL 15 non-empty subsets of 4 spaces
   x 2-3 phases (plateau, recovery, mixed) x 3 tariff scenarios
   x 7 outdoor temperatures (±15°F around each tariff's crossover center).
2. Boiler Reset Mode x Firing Duration Sub-Matrix (112 cells):
   DEMAND_RAMP (0m cold start vs 60m hot burn), OUTDOOR_RESET, FIXED (160°F).
3. Emitter & Producer Archetypes Sub-Matrix (84 cells):
   IN_FLOOR_RADIANT (ODR deep condensing), CAST_IRON_RADIATOR (ODR),
   and Condensing FurnaceProducer (80k BTU/h, AFUE 0.95).
4. Boundary Regimes Sub-Matrix (25 cells):
   Plateau-buffer (+0.2°F inside deadband), low-ambient HP lockout (-10°F),
   and secondary HP capacity shortfall forcing PRIMARY onto boiler.

Expected source codes ('B' = boiler/furnace, 'H' = heat pump, 'X' = off/locked)
were derived strictly from first-principles global minimum hourly cost ($/hr)
without invoking `hvac_crossover` code, and locked in before any production edits.
"""

import unittest

from hvac_crossover import (
    BoilerResetMode,
    DualFuelCoordinator,
    EmitterType,
    FuelType,
    FurnaceProducer,
    FurnaceRegister,
    HydronicElement,
    HydronicEmitter,
    InverterHeatPumpProducer,
    MiniSplitHead,
    ModulatingBoilerProducer,
    SharedBoilerRole,
    Space,
    SystemTopology,
    TariffSchedule,
)

HEAT_TO_F = 68.0
COOL_TO_F = 78.0
SATISFIED_TEMP_F = 70.0  # > HEAT_TO_F + 0.5°F deadband buffer

ZONE_SUBSETS: dict[str, tuple[str, ...]] = {
    "f1_only": ("first_floor",),
    "pb_only": ("primary_bedroom",),
    "gb_only": ("guest_bedroom",),
    "loft_only": ("loft",),
    "f1_pb": ("first_floor", "primary_bedroom"),
    "f1_gb": ("first_floor", "guest_bedroom"),
    "f1_loft": ("first_floor", "loft"),
    "pb_gb": ("primary_bedroom", "guest_bedroom"),
    "pb_loft": ("primary_bedroom", "loft"),
    "gb_loft": ("guest_bedroom", "loft"),
    "f1_pb_gb": ("first_floor", "primary_bedroom", "guest_bedroom"),
    "f1_pb_loft": ("first_floor", "primary_bedroom", "loft"),
    "f1_gb_loft": ("first_floor", "guest_bedroom", "loft"),
    "pb_gb_loft": ("primary_bedroom", "guest_bedroom", "loft"),
    "all_four": ("first_floor", "primary_bedroom", "guest_bedroom", "loft"),
}

TARIFF_SCENARIOS: dict[str, tuple[float, float]] = {
    "balanced": (0.26, 1.88),  # ±15°F around 32°F -> 17..47°F
    "gas_favored": (0.29, 1.95),  # ±15°F around 45°F -> 30..60°F
    "hp_favored": (0.18, 2.20),  # ±15°F around 15°F ->  0..30°F
}

# 1. Exhaustive 15-subset reference-house matrix (861 cells)
MAIN_EXPECTED_MATRIX: tuple[tuple[str, str, str, str], ...] = (
    ("f1_only", "plateau", "balanced", "17:B 22:B 27:B 32:B 37:B 42:B 47:H"),
    ("f1_only", "plateau", "gas_favored", "30:B 35:B 40:B 45:B 50:H 55:H 60:H"),
    ("f1_only", "plateau", "hp_favored", "0:H 5:H 10:H 15:H 20:H 25:H 30:H"),
    ("f1_only", "recovery", "balanced", "17:B 22:B 27:B 32:B 37:B 42:B 47:B"),
    ("f1_only", "recovery", "gas_favored", "30:B 35:B 40:B 45:B 50:B 55:B 60:B"),
    ("f1_only", "recovery", "hp_favored", "0:B 5:B 10:B 15:B 20:H 25:H 30:H"),
    ("pb_only", "plateau", "balanced", "17:B 22:B 27:B 32:B 37:H 42:H 47:H"),
    ("pb_only", "plateau", "gas_favored", "30:B 35:B 40:H 45:H 50:H 55:H 60:H"),
    ("pb_only", "plateau", "hp_favored", "0:B 5:B 10:H 15:H 20:H 25:H 30:H"),
    ("pb_only", "recovery", "balanced", "17:B 22:B 27:B 32:B 37:B 42:B 47:B"),
    ("pb_only", "recovery", "gas_favored", "30:B 35:B 40:B 45:B 50:B 55:B 60:B"),
    ("pb_only", "recovery", "hp_favored", "0:B 5:B 10:B 15:H 20:H 25:H 30:H"),
    ("gb_only", "plateau", "balanced", "17:H 22:H 27:H 32:H 37:H 42:H 47:H"),
    ("gb_only", "plateau", "gas_favored", "30:H 35:H 40:H 45:H 50:H 55:H 60:H"),
    ("gb_only", "plateau", "hp_favored", "0:H 5:H 10:H 15:H 20:H 25:H 30:H"),
    ("gb_only", "recovery", "balanced", "17:H 22:H 27:H 32:H 37:H 42:H 47:H"),
    ("gb_only", "recovery", "gas_favored", "30:H 35:H 40:H 45:H 50:H 55:H 60:H"),
    ("gb_only", "recovery", "hp_favored", "0:H 5:H 10:H 15:H 20:H 25:H 30:H"),
    ("loft_only", "plateau", "balanced", "17:B 22:B 27:B 32:B 37:H 42:H 47:H"),
    ("loft_only", "plateau", "gas_favored", "30:B 35:B 40:H 45:H 50:H 55:H 60:H"),
    ("loft_only", "plateau", "hp_favored", "0:H 5:H 10:H 15:H 20:H 25:H 30:H"),
    ("loft_only", "recovery", "balanced", "17:B 22:B 27:B 32:B 37:B 42:B 47:B"),
    ("loft_only", "recovery", "gas_favored", "30:B 35:B 40:B 45:B 50:B 55:B 60:H"),
    ("loft_only", "recovery", "hp_favored", "0:B 5:B 10:B 15:H 20:H 25:H 30:H"),
    ("f1_pb", "plateau", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:HH 47:HH"),
    ("f1_pb", "plateau", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:HH 55:HH 60:HH"),
    ("f1_pb", "plateau", "hp_favored", "0:HB 5:HH 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("f1_pb", "recovery", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("f1_pb", "recovery", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:BB 55:BB 60:BB"),
    ("f1_pb", "recovery", "hp_favored", "0:BB 5:BB 10:BB 15:BH 20:HH 25:HH 30:HH"),
    ("f1_pb", "mixed", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("f1_pb", "mixed", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:BB 55:BB 60:BB"),
    ("f1_pb", "mixed", "hp_favored", "0:BB 5:BB 10:BB 15:BH 20:HH 25:HH 30:HH"),
    ("f1_gb", "plateau", "balanced", "17:BH 22:BH 27:BH 32:BH 37:HH 42:HH 47:HH"),
    ("f1_gb", "plateau", "gas_favored", "30:BH 35:BH 40:BH 45:HH 50:HH 55:HH 60:HH"),
    ("f1_gb", "plateau", "hp_favored", "0:HH 5:HH 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("f1_gb", "recovery", "balanced", "17:BH 22:BH 27:BH 32:BH 37:BH 42:BH 47:BH"),
    ("f1_gb", "recovery", "gas_favored", "30:BH 35:BH 40:BH 45:BH 50:BH 55:BH 60:BH"),
    ("f1_gb", "recovery", "hp_favored", "0:BH 5:BH 10:BH 15:BH 20:HH 25:HH 30:HH"),
    ("f1_gb", "mixed", "balanced", "17:BH 22:BH 27:BH 32:BH 37:BH 42:BH 47:BH"),
    ("f1_gb", "mixed", "gas_favored", "30:BH 35:BH 40:BH 45:BH 50:BH 55:BH 60:BH"),
    ("f1_gb", "mixed", "hp_favored", "0:BH 5:BH 10:BH 15:BH 20:HH 25:HH 30:HH"),
    ("f1_loft", "plateau", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:HH 47:HH"),
    ("f1_loft", "plateau", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:HH 55:HH 60:HH"),
    ("f1_loft", "plateau", "hp_favored", "0:HH 5:HH 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("f1_loft", "recovery", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("f1_loft", "recovery", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:BB 55:BB 60:BH"),
    ("f1_loft", "recovery", "hp_favored", "0:BB 5:BB 10:BB 15:BH 20:HH 25:HH 30:HH"),
    ("f1_loft", "mixed", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("f1_loft", "mixed", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:BB 55:BB 60:BB"),
    ("f1_loft", "mixed", "hp_favored", "0:BH 5:BH 10:BH 15:BH 20:HH 25:HH 30:HH"),
    ("pb_gb", "plateau", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:HH 47:HH"),
    ("pb_gb", "plateau", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:HH 55:HH 60:HH"),
    ("pb_gb", "plateau", "hp_favored", "0:BB 5:BB 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("pb_gb", "recovery", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("pb_gb", "recovery", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:BB 55:BB 60:BB"),
    ("pb_gb", "recovery", "hp_favored", "0:BB 5:BB 10:BB 15:BB 20:HH 25:HH 30:HH"),
    ("pb_gb", "mixed", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("pb_gb", "mixed", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:BB 55:BB 60:BB"),
    ("pb_gb", "mixed", "hp_favored", "0:BB 5:BB 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("pb_loft", "plateau", "balanced", "17:BB 22:BB 27:BB 32:BB 37:HH 42:HH 47:HH"),
    ("pb_loft", "plateau", "gas_favored", "30:BB 35:BB 40:HH 45:HH 50:HH 55:HH 60:HH"),
    ("pb_loft", "plateau", "hp_favored", "0:BB 5:HH 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("pb_loft", "recovery", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("pb_loft", "recovery", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:BB 55:BB 60:BH"),
    ("pb_loft", "recovery", "hp_favored", "0:BB 5:BB 10:BB 15:HH 20:HH 25:HH 30:HH"),
    ("pb_loft", "mixed", "balanced", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("pb_loft", "mixed", "gas_favored", "30:BB 35:BB 40:BB 45:BB 50:BB 55:BB 60:BB"),
    ("pb_loft", "mixed", "hp_favored", "0:BB 5:BH 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("gb_loft", "plateau", "balanced", "17:HB 22:HB 27:HB 32:HB 37:HH 42:HH 47:HH"),
    ("gb_loft", "plateau", "gas_favored", "30:HB 35:HB 40:HH 45:HH 50:HH 55:HH 60:HH"),
    ("gb_loft", "plateau", "hp_favored", "0:HH 5:HH 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("gb_loft", "recovery", "balanced", "17:HB 22:HB 27:HB 32:HB 37:HB 42:HB 47:HB"),
    ("gb_loft", "recovery", "gas_favored", "30:HB 35:HB 40:HB 45:HB 50:HB 55:HB 60:HH"),
    ("gb_loft", "recovery", "hp_favored", "0:HB 5:HB 10:HB 15:HH 20:HH 25:HH 30:HH"),
    ("gb_loft", "mixed", "balanced", "17:HB 22:HB 27:HB 32:HB 37:HH 42:HH 47:HH"),
    ("gb_loft", "mixed", "gas_favored", "30:HB 35:HB 40:HH 45:HH 50:HH 55:HH 60:HH"),
    ("gb_loft", "mixed", "hp_favored", "0:HH 5:HH 10:HH 15:HH 20:HH 25:HH 30:HH"),
    ("f1_pb_gb", "plateau", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:HHH 42:HHH 47:HHH"),
    ("f1_pb_gb", "plateau", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:BBB 55:HHH 60:HHH"),
    ("f1_pb_gb", "plateau", "hp_favored", "0:HBB 5:HBB 10:HHH 15:HHH 20:HHH 25:HHH 30:HHH"),
    ("f1_pb_gb", "recovery", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:BBB 42:BBB 47:BBB"),
    ("f1_pb_gb", "recovery", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:BBB 55:BBB 60:BBB"),
    ("f1_pb_gb", "recovery", "hp_favored", "0:BBB 5:BBB 10:BBB 15:BBB 20:HHH 25:HHH 30:HHH"),
    ("f1_pb_gb", "mixed", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:BBB 42:BBB 47:BBB"),
    ("f1_pb_gb", "mixed", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:BBB 55:BBB 60:BBB"),
    ("f1_pb_gb", "mixed", "hp_favored", "0:BBB 5:BBB 10:BBB 15:BHH 20:HHH 25:HHH 30:HHH"),
    ("f1_pb_loft", "plateau", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:BBB 42:HHH 47:HHH"),
    ("f1_pb_loft", "plateau", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:HHH 55:HHH 60:HHH"),
    ("f1_pb_loft", "plateau", "hp_favored", "0:HBB 5:HBH 10:HHH 15:HHH 20:HHH 25:HHH 30:HHH"),
    ("f1_pb_loft", "recovery", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:BBB 42:BBB 47:BBB"),
    ("f1_pb_loft", "recovery", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:BBB 55:BBB 60:BBH"),
    ("f1_pb_loft", "recovery", "hp_favored", "0:BBB 5:BBB 10:BBB 15:BHH 20:HHH 25:HHH 30:HHH"),
    ("f1_pb_loft", "mixed", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:BBB 42:BBB 47:BHH"),
    ("f1_pb_loft", "mixed", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:BBB 55:BBB 60:BBB"),
    ("f1_pb_loft", "mixed", "hp_favored", "0:BBH 5:BBH 10:BHH 15:BHH 20:HHH 25:HHH 30:HHH"),
    ("f1_gb_loft", "plateau", "balanced", "17:BHB 22:BHB 27:BHB 32:BHB 37:HHH 42:HHH 47:HHH"),
    ("f1_gb_loft", "plateau", "gas_favored", "30:BHB 35:BHB 40:HHH 45:HHH 50:HHH 55:HHH 60:HHH"),
    ("f1_gb_loft", "plateau", "hp_favored", "0:HHH 5:HHH 10:HHH 15:HHH 20:HHH 25:HHH 30:HHH"),
    ("f1_gb_loft", "recovery", "balanced", "17:BHB 22:BHB 27:BHB 32:BHB 37:BHB 42:BHB 47:BHB"),
    ("f1_gb_loft", "recovery", "gas_favored", "30:BHB 35:BHB 40:BHB 45:BHB 50:BHB 55:BHB 60:BHH"),
    ("f1_gb_loft", "recovery", "hp_favored", "0:BHB 5:BHB 10:BHB 15:BHH 20:HHH 25:HHH 30:HHH"),
    ("f1_gb_loft", "mixed", "balanced", "17:BHB 22:BHB 27:BHB 32:BHB 37:BHB 42:BHB 47:BHB"),
    ("f1_gb_loft", "mixed", "gas_favored", "30:BHB 35:BHB 40:BHB 45:BHB 50:BHB 55:BHB 60:BHB"),
    ("f1_gb_loft", "mixed", "hp_favored", "0:BHH 5:BHH 10:BHH 15:BHH 20:HHH 25:HHH 30:HHH"),
    ("pb_gb_loft", "plateau", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:BBB 42:HHH 47:HHH"),
    ("pb_gb_loft", "plateau", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:HHH 55:HHH 60:HHH"),
    ("pb_gb_loft", "plateau", "hp_favored", "0:BBB 5:BBH 10:HHH 15:HHH 20:HHH 25:HHH 30:HHH"),
    ("pb_gb_loft", "recovery", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:BBB 42:BBB 47:BBB"),
    ("pb_gb_loft", "recovery", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:BBB 55:BBB 60:BBH"),
    ("pb_gb_loft", "recovery", "hp_favored", "0:BBB 5:BBB 10:BBB 15:BBB 20:HHH 25:HHH 30:HHH"),
    ("pb_gb_loft", "mixed", "balanced", "17:BBB 22:BBB 27:BBB 32:BBB 37:BBB 42:BBB 47:BBB"),
    ("pb_gb_loft", "mixed", "gas_favored", "30:BBB 35:BBB 40:BBB 45:BBB 50:BBB 55:BBB 60:BBB"),
    ("pb_gb_loft", "mixed", "hp_favored", "0:BBB 5:BBB 10:HHH 15:HHH 20:HHH 25:HHH 30:HHH"),
    ("all_four", "plateau", "balanced", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:HHHH 42:HHHH 47:HHHH"),
    ("all_four", "plateau", "gas_favored", "30:BBBB 35:BBBB 40:BBBB 45:HHHH 50:HHHH 55:HHHH 60:HHHH"),
    ("all_four", "plateau", "hp_favored", "0:HBBB 5:HBBH 10:HHHH 15:HHHH 20:HHHH 25:HHHH 30:HHHH"),
    ("all_four", "recovery", "balanced", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:BBBB 42:BBBB 47:BBBB"),
    ("all_four", "recovery", "gas_favored", "30:BBBB 35:BBBB 40:BBBB 45:BBBB 50:BBBB 55:BBBB 60:BBBH"),
    ("all_four", "recovery", "hp_favored", "0:BBBB 5:BBBB 10:BBBB 15:BBBH 20:HHHH 25:HHHH 30:HHHH"),
    ("all_four", "mixed", "balanced", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:BBBB 42:BBBB 47:BBBB"),
    ("all_four", "mixed", "gas_favored", "30:BBBB 35:BBBB 40:BBBB 45:BBBB 50:BBBB 55:BBBB 60:BBBB"),
    ("all_four", "mixed", "hp_favored", "0:BBBH 5:BBBH 10:BHHH 15:BHHH 20:HHHH 25:HHHH 30:HHHH"),
)

# 2. Boiler Reset Mode x Firing Duration sub-matrix (112 cells, balanced tariff, plateau)
RESET_DURATION_EXPECTED_MATRIX: tuple[tuple[str, str, str], ...] = (
    ("demand_ramp_0m", "f1_only", "17:B 22:B 27:B 32:B 37:B 42:B 47:H"),
    ("demand_ramp_0m", "loft_only", "17:B 22:B 27:B 32:H 37:H 42:H 47:H"),
    ("demand_ramp_0m", "f1_loft", "17:BB 22:BB 27:BB 32:BB 37:BB 42:HH 47:HH"),
    ("demand_ramp_0m", "all_four", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:BBBB 42:HHHH 47:HHHH"),
    ("demand_ramp_60m", "f1_only", "17:B 22:B 27:B 32:B 37:B 42:H 47:H"),
    ("demand_ramp_60m", "loft_only", "17:B 22:B 27:B 32:B 37:H 42:H 47:H"),
    ("demand_ramp_60m", "f1_loft", "17:BB 22:BB 27:BB 32:BB 37:BB 42:HH 47:HH"),
    ("demand_ramp_60m", "all_four", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:HHHH 42:HHHH 47:HHHH"),
    ("outdoor_reset", "f1_only", "17:B 22:B 27:B 32:B 37:B 42:B 47:H"),
    ("outdoor_reset", "loft_only", "17:B 22:B 27:B 32:B 37:H 42:H 47:H"),
    ("outdoor_reset", "f1_loft", "17:BB 22:BB 27:BB 32:BB 37:BB 42:HH 47:HH"),
    ("outdoor_reset", "all_four", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:HHHH 42:HHHH 47:HHHH"),
    ("fixed_160f", "f1_only", "17:B 22:B 27:B 32:B 37:B 42:H 47:H"),
    ("fixed_160f", "loft_only", "17:B 22:B 27:B 32:B 37:H 42:H 47:H"),
    ("fixed_160f", "f1_loft", "17:BB 22:BB 27:BB 32:BB 37:BB 42:HH 47:HH"),
    ("fixed_160f", "all_four", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:HHHH 42:HHHH 47:HHHH"),
)

# 3. Emitter & Producer Archetypes sub-matrix (84 cells, balanced tariff, plateau)
ARCHETYPE_EXPECTED_MATRIX: tuple[tuple[str, str, str], ...] = (
    ("radiant_odr", "f1_only", "17:B 22:B 27:B 32:B 37:B 42:B 47:B"),
    ("radiant_odr", "loft_only", "17:B 22:B 27:B 32:B 37:H 42:H 47:H"),
    ("radiant_odr", "f1_loft", "17:BB 22:BB 27:BB 32:BB 37:BB 42:BB 47:BB"),
    ("radiant_odr", "all_four", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:BBBB 42:HHHH 47:HHHH"),
    ("cast_iron_odr", "f1_only", "17:B 22:B 27:B 32:B 37:B 42:B 47:H"),
    ("cast_iron_odr", "loft_only", "17:B 22:B 27:B 32:H 37:H 42:H 47:H"),
    ("cast_iron_odr", "f1_loft", "17:BB 22:BB 27:BB 32:BB 37:HH 42:HH 47:HH"),
    ("cast_iron_odr", "all_four", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:HHHH 42:HHHH 47:HHHH"),
    ("furnace_95", "f1_only", "17:B 22:B 27:B 32:B 37:H 42:H 47:H"),
    ("furnace_95", "loft_only", "17:B 22:B 27:B 32:B 37:H 42:H 47:H"),
    ("furnace_95", "f1_loft", "17:BB 22:BB 27:BB 32:BB 37:HH 42:HH 47:HH"),
    ("furnace_95", "all_four", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:BBBB 42:HHHH 47:HHHH"),
)

# 4. Boundary Regimes: Plateau-buffer (+0.2°F inside deadband) + Cold Lockout / Secondary Shortfall (25 cells)
PLATEAU_BUFFER_EXPECTED_MATRIX: tuple[tuple[str, str], ...] = (
    ("f1_loft", "17:BB 22:BB 27:BB 32:BB 37:HH 42:HH 47:HH"),
    ("f1_pb", "17:BB 22:BB 27:BB 32:BB 37:HH 42:HH 47:HH"),
    ("all_four", "17:BBBB 22:BBBB 27:BBBB 32:BBBB 37:HHHH 42:HHHH 47:HHHH"),
)


def _build_odus() -> tuple[InverterHeatPumpProducer, InverterHeatPumpProducer]:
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
    return odu1, odu2


def _build_house_coordinator(
    *,
    reset_mode: BoilerResetMode = BoilerResetMode.DEMAND_RAMP,
    archetype: str = "reference",
    guest_envelope_score: float = 5.25,
) -> DualFuelCoordinator:
    """Build the 4-space dual-fuel house for the requested boiler reset mode & emitter archetype."""
    odu1, odu2 = _build_odus()

    if archetype == "furnace_95":
        fossil = FurnaceProducer(
            id="boiler",
            name="Furnace",
            nominal_btu=80000.0,
            fuel_type=FuelType.NATURAL_GAS,
            rated_afue=0.95,
        )
        f1_fossil = FurnaceRegister(id="f1_b", producer_id="boiler")
        pb_fossil = FurnaceRegister(id="pb_b", producer_id="boiler")
        gb_fossil = FurnaceRegister(id="gb_b", producer_id="boiler")
        l_fossil = FurnaceRegister(id="l_b", producer_id="boiler")
        pb_role = SharedBoilerRole.INDEPENDENT
        gb_role = SharedBoilerRole.INDEPENDENT
    else:
        fossil = ModulatingBoilerProducer(
            id="boiler",
            name="Boiler",
            nominal_btu=150000.0,
            fuel_type=FuelType.NATURAL_GAS,
            rated_afue=0.95,
            turndown_ratio=7.5,
            primary_flow_gpm=14.0,
            reset_mode=reset_mode,
            demand_ramp_base_temp_f=135.0,
            demand_ramp_rate_f_per_min=0.5,
            demand_ramp_max_temp_f=180.0,
        )
        pb_role = SharedBoilerRole.PRIMARY
        gb_role = SharedBoilerRole.SECONDARY
        if archetype == "reference":
            f1_fossil = HydronicEmitter(
                id="f1_b",
                producer_id="boiler",
                zone_id="z1",
                design_gpm=4.2,
                elements=(
                    HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=31.0),
                    HydronicElement(
                        emitter_type=EmitterType.KICKSPACE,
                        rated_btu_at_180f=12045.0,
                        aquastat_cutin_f=110.0,
                        fan_speed_factor=0.85,
                    ),
                    HydronicElement(
                        emitter_type=EmitterType.KICKSPACE,
                        rated_btu_at_180f=8840.0,
                        aquastat_cutin_f=110.0,
                        fan_speed_factor=0.85,
                    ),
                ),
            )
            pb_fossil = HydronicEmitter(
                id="pb_b",
                producer_id="boiler",
                zone_id="z2",
                design_gpm=3.3,
                elements=(HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=46.0),),
            )
            gb_fossil = HydronicEmitter(id="gb_b", producer_id="boiler", zone_id="z2")
            l_fossil = HydronicEmitter(
                id="l_b",
                producer_id="boiler",
                zone_id="z3",
                design_gpm=4.0,
                elements=(HydronicElement(emitter_type=EmitterType.FIN_TUBE_BASEBOARD, length_ft=46.0),),
            )
        elif archetype == "radiant_odr":
            f1_fossil = HydronicEmitter(
                id="f1_b",
                producer_id="boiler",
                zone_id="z1",
                emitter_type=EmitterType.IN_FLOOR_RADIANT,
                design_gpm=4.5,
                elements=(HydronicElement(emitter_type=EmitterType.IN_FLOOR_RADIANT, rated_btu_at_180f=80000.0),),
            )
            pb_fossil = HydronicEmitter(
                id="pb_b",
                producer_id="boiler",
                zone_id="z2",
                emitter_type=EmitterType.IN_FLOOR_RADIANT,
                design_gpm=3.5,
                elements=(HydronicElement(emitter_type=EmitterType.IN_FLOOR_RADIANT, rated_btu_at_180f=32000.0),),
            )
            gb_fossil = HydronicEmitter(
                id="gb_b", producer_id="boiler", zone_id="z2", emitter_type=EmitterType.IN_FLOOR_RADIANT
            )
            l_fossil = HydronicEmitter(
                id="l_b",
                producer_id="boiler",
                zone_id="z3",
                emitter_type=EmitterType.IN_FLOOR_RADIANT,
                design_gpm=4.0,
                elements=(HydronicElement(emitter_type=EmitterType.IN_FLOOR_RADIANT, rated_btu_at_180f=48000.0),),
            )
        elif archetype == "cast_iron_odr":
            f1_fossil = HydronicEmitter(
                id="f1_b",
                producer_id="boiler",
                zone_id="z1",
                emitter_type=EmitterType.CAST_IRON_RADIATOR,
                design_gpm=4.0,
                elements=(HydronicElement(emitter_type=EmitterType.CAST_IRON_RADIATOR, rated_btu_at_180f=32000.0),),
            )
            pb_fossil = HydronicEmitter(
                id="pb_b",
                producer_id="boiler",
                zone_id="z2",
                emitter_type=EmitterType.CAST_IRON_RADIATOR,
                design_gpm=3.3,
                elements=(HydronicElement(emitter_type=EmitterType.CAST_IRON_RADIATOR, rated_btu_at_180f=18000.0),),
            )
            gb_fossil = HydronicEmitter(
                id="gb_b", producer_id="boiler", zone_id="z2", emitter_type=EmitterType.CAST_IRON_RADIATOR
            )
            l_fossil = HydronicEmitter(
                id="l_b",
                producer_id="boiler",
                zone_id="z3",
                emitter_type=EmitterType.CAST_IRON_RADIATOR,
                design_gpm=3.5,
                elements=(HydronicElement(emitter_type=EmitterType.CAST_IRON_RADIATOR, rated_btu_at_180f=20000.0),),
            )
        else:
            raise ValueError(f"Unknown archetype: {archetype}")

    f1 = Space(
        id="first_floor",
        name="First Floor",
        floor_area_sqft=800.0,
        ceiling_height_ft=9.0,
        envelope_score=6.25,
        thermal_mass=4.5,
        load_factor=1.35,
        emitters=[
            f1_fossil,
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
        shared_boiler_role=pb_role,
        emitters=[
            pb_fossil,
            MiniSplitHead(id="pb_o1", producer_id="odu1", nominal_btu=6000.0),
        ],
    )
    gb = Space(
        id="guest_bedroom",
        name="Guest Bedroom",
        floor_area_sqft=300.0,
        ceiling_height_ft=8.0,
        envelope_score=guest_envelope_score,
        thermal_mass=4.5,
        load_factor=0.9,
        shared_boiler_role=gb_role,
        emitters=[
            gb_fossil,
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
            l_fossil,
            MiniSplitHead(id="l_o1", producer_id="odu1", nominal_btu=12000.0),
        ],
    )
    return DualFuelCoordinator(SystemTopology(producers=[fossil, odu1, odu2], spaces=[f1, pb, gb, loft]))


def _build_space_inputs(
    calling_zones: tuple[str, ...],
    phase: str,
    call_mins_override: float | None = None,
) -> tuple[dict[str, dict[str, float]], float]:
    all_spaces = ("first_floor", "primary_bedroom", "guest_bedroom", "loft")
    if phase == "plateau":
        call_mins = 15.0 if call_mins_override is None else call_mins_override
        calling_temps = {sid: 67.8 for sid in calling_zones}
    elif phase == "recovery":
        call_mins = 30.0 if call_mins_override is None else call_mins_override
        calling_temps = {sid: 64.0 for sid in calling_zones}
    elif phase == "mixed":
        call_mins = 20.0 if call_mins_override is None else call_mins_override
        calling_temps = {sid: (64.0 if idx == 0 else 67.8) for idx, sid in enumerate(calling_zones)}
    elif phase == "plateau_buffer":
        call_mins = 15.0 if call_mins_override is None else call_mins_override
        calling_temps = {sid: (67.5 if idx == 0 else 68.2) for idx, sid in enumerate(calling_zones)}
    else:
        raise ValueError(f"Unknown phase: {phase}")

    spaces: dict[str, dict[str, float]] = {}
    for sid in all_spaces:
        cur = calling_temps.get(sid, SATISFIED_TEMP_F)
        spaces[sid] = {"current": cur, "heat_to": HEAT_TO_F, "cool_to": COOL_TO_F}
    return spaces, call_mins


def _classify_dispatched_source(active_producer_id: str | None) -> str:
    if active_producer_id == "boiler":
        return "B"
    if active_producer_id in ("odu1", "odu2"):
        return "H"
    return "X"


class TestFirstPrinciplesDispatchMatrix(unittest.TestCase):
    """Compare DualFuelCoordinator dispatch against all 1,082 first-principles matrix cells."""

    def setUp(self) -> None:
        self.coordinator = _build_house_coordinator()

    def test_matrix_completeness(self) -> None:
        main_n = sum(len(s.split()) for _, _, _, s in MAIN_EXPECTED_MATRIX)
        reset_n = sum(len(s.split()) for _, _, s in RESET_DURATION_EXPECTED_MATRIX)
        arch_n = sum(len(s.split()) for _, _, s in ARCHETYPE_EXPECTED_MATRIX)
        buf_n = sum(len(s.split()) for _, s in PLATEAU_BUFFER_EXPECTED_MATRIX)
        self.assertEqual(main_n, 861)
        self.assertEqual(reset_n, 112)
        self.assertEqual(arch_n, 84)
        self.assertEqual(buf_n, 21)

    def test_main_15_subset_matrix(self) -> None:
        mismatches: list[str] = []
        for subset_key, phase, tariff_key, sweep_spec in MAIN_EXPECTED_MATRIX:
            calling_zones = ZONE_SUBSETS[subset_key]
            elec, gas = TARIFF_SCENARIOS[tariff_key]
            tariffs = TariffSchedule(elec_cost_per_kwh=elec, gas_cost_per_therm=gas)
            spaces_input, call_mins = _build_space_inputs(calling_zones, phase)

            for token in sweep_spec.split():
                t_str, expected_codes = token.split(":")
                t_out = float(t_str)
                plan = self.coordinator.evaluate_conditions(
                    outdoor_temp=t_out,
                    tariffs=tariffs,
                    spaces=spaces_input,
                    boiler_call_minutes={"boiler": call_mins},
                )
                actual_codes = "".join(
                    _classify_dispatched_source(plan.space_directives[sid].active_producer_id) for sid in calling_zones
                )
                if actual_codes != expected_codes:
                    b_eff = plan.producer_directives["boiler"].estimated_efficiency
                    mismatches.append(
                        f"{subset_key:10s} {phase:8s} {tariff_key:11s} T={t_out:4.0f}F | "
                        f"expected={expected_codes:4s} actual={actual_codes:4s} "
                        f"(boiler_eff={b_eff}, odu_lfs={plan.diagnostics.odu_load_fractions})"
                    )
        if mismatches:
            self.fail(f"{len(mismatches)} / 861 main cells disagreed:\n" + "\n".join(mismatches))

    def test_reset_mode_and_firing_duration_matrix(self) -> None:
        configs = {
            "demand_ramp_0m": (BoilerResetMode.DEMAND_RAMP, 0.0),
            "demand_ramp_60m": (BoilerResetMode.DEMAND_RAMP, 60.0),
            "outdoor_reset": (BoilerResetMode.OUTDOOR_RESET, 15.0),
            "fixed_160f": (BoilerResetMode.FIXED, 15.0),
        }
        tariffs = TariffSchedule(elec_cost_per_kwh=0.26, gas_cost_per_therm=1.88)
        mismatches: list[str] = []
        for cfg_name, subset_key, sweep_spec in RESET_DURATION_EXPECTED_MATRIX:
            rmode, cmins = configs[cfg_name]
            coord = _build_house_coordinator(reset_mode=rmode)
            calling_zones = ZONE_SUBSETS[subset_key]
            spaces_input, call_mins = _build_space_inputs(calling_zones, "plateau", cmins)
            for token in sweep_spec.split():
                t_str, expected_codes = token.split(":")
                t_out = float(t_str)
                plan = coord.evaluate_conditions(
                    outdoor_temp=t_out,
                    tariffs=tariffs,
                    spaces=spaces_input,
                    boiler_call_minutes={"boiler": call_mins},
                )
                actual_codes = "".join(
                    _classify_dispatched_source(plan.space_directives[sid].active_producer_id) for sid in calling_zones
                )
                if actual_codes != expected_codes:
                    b_dir = plan.producer_directives["boiler"]
                    mismatches.append(
                        f"{cfg_name:15s} {subset_key:9s} T={t_out:4.0f}F | "
                        f"expected={expected_codes:4s} actual={actual_codes:4s} "
                        f"(sup={b_dir.estimated_supply_temp_f}, ret={b_dir.estimated_return_temp_f}, "
                        f"eff={b_dir.estimated_efficiency}, odu_lfs={plan.diagnostics.odu_load_fractions})"
                    )
        if mismatches:
            self.fail(f"{len(mismatches)} / 112 reset/duration cells disagreed:\n" + "\n".join(mismatches))

    def test_emitter_and_producer_archetypes_matrix(self) -> None:
        tariffs = TariffSchedule(elec_cost_per_kwh=0.26, gas_cost_per_therm=1.88)
        mismatches: list[str] = []
        for archetype, subset_key, sweep_spec in ARCHETYPE_EXPECTED_MATRIX:
            rmode = BoilerResetMode.OUTDOOR_RESET if archetype != "furnace_95" else BoilerResetMode.FIXED
            coord = _build_house_coordinator(reset_mode=rmode, archetype=archetype)
            calling_zones = ZONE_SUBSETS[subset_key]
            spaces_input, call_mins = _build_space_inputs(calling_zones, "plateau", 15.0)
            for token in sweep_spec.split():
                t_str, expected_codes = token.split(":")
                t_out = float(t_str)
                plan = coord.evaluate_conditions(
                    outdoor_temp=t_out,
                    tariffs=tariffs,
                    spaces=spaces_input,
                    boiler_call_minutes={"boiler": call_mins},
                )
                actual_codes = "".join(
                    _classify_dispatched_source(plan.space_directives[sid].active_producer_id) for sid in calling_zones
                )
                if actual_codes != expected_codes:
                    b_dir = plan.producer_directives["boiler"]
                    mismatches.append(
                        f"{archetype:13s} {subset_key:9s} T={t_out:4.0f}F | "
                        f"expected={expected_codes:4s} actual={actual_codes:4s} "
                        f"(eff={b_dir.estimated_efficiency}, odu_lfs={plan.diagnostics.odu_load_fractions})"
                    )
        if mismatches:
            self.fail(f"{len(mismatches)} / 84 archetype cells disagreed:\n" + "\n".join(mismatches))

    def test_boundary_regimes_matrix(self) -> None:
        tariffs_bal = TariffSchedule(elec_cost_per_kwh=0.26, gas_cost_per_therm=1.88)
        mismatches: list[str] = []
        for subset_key, sweep_spec in PLATEAU_BUFFER_EXPECTED_MATRIX:
            calling_zones = ZONE_SUBSETS[subset_key]
            spaces_input, call_mins = _build_space_inputs(calling_zones, "plateau_buffer", 15.0)
            for token in sweep_spec.split():
                t_str, expected_codes = token.split(":")
                t_out = float(t_str)
                plan = self.coordinator.evaluate_conditions(
                    outdoor_temp=t_out,
                    tariffs=tariffs_bal,
                    spaces=spaces_input,
                    boiler_call_minutes={"boiler": call_mins},
                )
                actual_codes = "".join(
                    _classify_dispatched_source(plan.space_directives[sid].active_producer_id) for sid in calling_zones
                )
                if actual_codes != expected_codes:
                    mismatches.append(
                        f"plateau_buffer {subset_key:9s} T={t_out:4.0f}F | "
                        f"expected={expected_codes:4s} actual={actual_codes:4s} "
                        f"(odu_lfs={plan.diagnostics.odu_load_fractions})"
                    )

        # Cold HP lockout (-10°F < -8°F cutoff) and secondary HP capacity shortfall (drafty guest room at 5°F)
        tariffs_hp = TariffSchedule(elec_cost_per_kwh=0.18, gas_cost_per_therm=2.20)
        for label, coord, subset_key, t_out, expected_codes in (
            ("lock_all", self.coordinator, "all_four", -10.0, "BBBB"),
            ("lock_pbgb", self.coordinator, "pb_gb", -10.0, "BB"),
            ("lock_gb", self.coordinator, "gb_only", -10.0, "X"),
            ("shortfall_pbgb", _build_house_coordinator(guest_envelope_score=1.5), "pb_gb", 5.0, "BB"),
        ):
            calling_zones = ZONE_SUBSETS[subset_key]
            spaces_input, call_mins = _build_space_inputs(calling_zones, "plateau", 15.0)
            plan = coord.evaluate_conditions(
                outdoor_temp=t_out,
                tariffs=tariffs_hp,
                spaces=spaces_input,
                boiler_call_minutes={"boiler": call_mins},
            )
            actual_codes = "".join(
                _classify_dispatched_source(plan.space_directives[sid].active_producer_id) for sid in calling_zones
            )
            if actual_codes != expected_codes:
                mismatches.append(
                    f"{label:14s} {subset_key:9s} T={t_out:4.0f}F | "
                    f"expected={expected_codes:4s} actual={actual_codes:4s} "
                    f"(expl={plan.diagnostics.explanations})"
                )

        if mismatches:
            self.fail(f"{len(mismatches)} / 25 boundary cells disagreed:\n" + "\n".join(mismatches))


if __name__ == "__main__":
    unittest.main()
