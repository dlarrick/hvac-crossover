"""Shared test fixtures and factory helpers for hvac-crossover unit tests."""

from __future__ import annotations

import os

from hvac_crossover.models.enums import BoilerResetMode, FuelType, NetMeteringMode
from hvac_crossover.models.producers import InverterHeatPumpProducer, ModulatingBoilerProducer
from hvac_crossover.models.tariffs import TariffSchedule

PROFILES_ROOT = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "hvac_crossover",
    "profiles",
    "producers",
)


def make_default_tariffs(
    *,
    elec_cost_per_kwh: float = 0.25,
    gas_cost_per_therm: float = 1.88,
    solar_export_credit: float = 0.05,
    net_metering_mode: NetMeteringMode = NetMeteringMode.ONE_TO_ONE,
    propane_cost_per_gal: float = 0.0,
    oil_cost_per_gal: float = 0.0,
    tou_peak_rate: float | None = None,
    tou_peak_start_hour: int | None = None,
    tou_peak_end_hour: int | None = None,
) -> TariffSchedule:
    return TariffSchedule(
        elec_cost_per_kwh=elec_cost_per_kwh,
        gas_cost_per_therm=gas_cost_per_therm,
        solar_export_credit=solar_export_credit,
        net_metering_mode=net_metering_mode,
        propane_cost_per_gal=propane_cost_per_gal,
        oil_cost_per_gal=oil_cost_per_gal,
        tou_peak_rate=tou_peak_rate,
        tou_peak_start_hour=tou_peak_start_hour,
        tou_peak_end_hour=tou_peak_end_hour,
    )


def make_cold_climate_hp(
    *,
    producer_id: str = "odu1",
    name: str = "Test Cold-Climate HP",
    nominal_btu: float = 24000.0,
    min_operational_temp_f: float = -13.0,
) -> InverterHeatPumpProducer:
    return InverterHeatPumpProducer(
        id=producer_id,
        name=name,
        nominal_btu=nominal_btu,
        cop_curve_full_load={47.0: 3.30, 17.0: 2.00, 5.0: 1.95, -13.0: 1.75},
        cop_curve_part_load={47.0: 4.00, 17.0: 2.65, 5.0: 2.30},
        capacity_derate_curve={47.0: 1.0, 17.0: 1.0, 5.0: 1.0, -13.0: 0.748},
        min_operational_temp_f=min_operational_temp_f,
    )


def make_mod_con_boiler(
    *,
    producer_id: str = "alta150",
    name: str = "Test Mod-Con Boiler",
    nominal_btu: float = 100000.0,
    fuel_type: FuelType = FuelType.NATURAL_GAS,
    rated_afue: float = 0.95,
    turndown_ratio: float = 7.5,
    primary_flow_gpm: float = 12.0,
    reset_mode: BoilerResetMode | None = None,
) -> ModulatingBoilerProducer:
    return ModulatingBoilerProducer(
        id=producer_id,
        name=name,
        nominal_btu=nominal_btu,
        fuel_type=fuel_type,
        rated_afue=rated_afue,
        turndown_ratio=turndown_ratio,
        primary_flow_gpm=primary_flow_gpm,
        reset_mode=reset_mode,
    )
