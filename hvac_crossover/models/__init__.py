"""Domain models and data structures for hvac_crossover."""

from .delivery import (
    HYDRONIC_EMITTER_CHARACTERISTICS,
    DeliveryUnit,
    FurnaceRegister,
    HydronicElement,
    HydronicEmitter,
    MiniSplitHead,
    SmartRadiatorValve,
)
from .enums import (
    BoilerResetMode,
    CondensingState,
    EmitterType,
    FuelType,
    HvacAction,
    HvacMode,
    NetMeteringMode,
    ProducerType,
    RecoveryMode,
    SharedBoilerRole,
    SystemPhase,
)
from .plan import (
    Diagnostics,
    DispatchPlan,
    ProducerDirective,
    SpaceDirective,
)
from .producers import (
    AtmosphericBoilerProducer,
    BoilerHydronicState,
    FurnaceProducer,
    InverterHeatPumpProducer,
    ModulatingBoilerProducer,
    Producer,
    ProducerProfileFactory,
    SteamBoilerProducer,
)
from .serialization import project_mapping, serialize_dataclass, serialize_value
from .snapshot import SystemSnapshot, Telemetry
from .spaces import (
    ComfortRange,
    Space,
    SpaceCondition,
)
from .tariffs import TariffSchedule
from .topology import SystemTopology

__all__ = [
    "HvacMode",
    "HvacAction",
    "ProducerType",
    "EmitterType",
    "FuelType",
    "NetMeteringMode",
    "SharedBoilerRole",
    "SystemPhase",
    "BoilerResetMode",
    "CondensingState",
    "RecoveryMode",
    "TariffSchedule",
    "Producer",
    "BoilerHydronicState",
    "InverterHeatPumpProducer",
    "ModulatingBoilerProducer",
    "AtmosphericBoilerProducer",
    "SteamBoilerProducer",
    "FurnaceProducer",
    "ProducerProfileFactory",
    "DeliveryUnit",
    "MiniSplitHead",
    "HydronicElement",
    "HydronicEmitter",
    "FurnaceRegister",
    "SmartRadiatorValve",
    "HYDRONIC_EMITTER_CHARACTERISTICS",
    "ComfortRange",
    "Space",
    "SpaceCondition",
    "SystemSnapshot",
    "Telemetry",
    "serialize_value",
    "serialize_dataclass",
    "project_mapping",
    "SpaceDirective",
    "ProducerDirective",
    "Diagnostics",
    "DispatchPlan",
    "SystemTopology",
]
