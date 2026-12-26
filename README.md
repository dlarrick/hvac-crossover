# hvac-crossover

**Intelligent multi-source HVAC efficiency optimizer and thermodynamic crossover coordinator.**

[![PyPI version](https://img.shields.io/pypi/v/hvac-crossover.svg)](https://pypi.org/project/hvac-crossover/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)

`hvac-crossover` is a pure Python, zero-external-dependency library designed to optimize multi-source climate control (such as hybrid inverter heat pumps paired with condensing hydronic boilers). It solves the physical, economic, and constraint-arbitration challenges of running disparate heating and cooling systems together.

## Key Features

- **Thermodynamic Break-Even ($COP^*$):** Dynamic marginal delivered cost ranking ($/MMBtu) computed from live electric ($P_{\text{elec}}$) and gas ($P_{\text{gas}}$) utility tariffs against manufacturer multi-point performance curves.
- **Setback Recovery vs. Plateau Maintenance:** Automatically engages high-capacity boilers for large recovery pulls ($\Delta T \ge 3.0^\circ\text{F}$) while handing off steady-state maintenance ($\Delta T \le 1.0^\circ\text{F}$) to modulating heat pumps in their peak efficiency range.
- **Refrigerant Mode Arbitrator:** Prevents multi-split outdoor units (ODUs) from faulting due to opposing heat/cool calls across shared-refrigerant indoor heads, safely diverting conflicting calls to alternate heat sources.
- **Hydronic Shared-Zone Arbitration:** Resolves $N:M$ bedroom baseboard couplings (primary/secondary arbitration) and supports 1:1 smart radiator valves (TRVs).
- **Boiler Short-Cycling Derating:** Accounts for burner turndown limits and cycling penalties when zone calls drop below minimum boiler firing rates.

## Installation

```bash
pip install hvac-crossover
```

## Quick Start

```python
from hvac_crossover import (
    ProducerProfileFactory,
    Space,
    MiniSplitHead,
    HydronicEmitter,
    SystemTopology,
    TariffSchedule,
    DualFuelCoordinator,
    ComfortRange,
)

# 1. Define Equipment Topology
odu = ProducerProfileFactory.load_from_json(
    "generic/cold_climate_heat_pump.json", producer_id="odu1", name="Cold-Climate HP", nominal_btu=30000.0
)
boiler = ProducerProfileFactory.load_from_json(
    "generic/modulating_condensing_boiler.json", producer_id="alta150", name="Mod-Con Boiler", nominal_btu=150000.0
)

loft = Space(
    id="loft",
    name="3rd Floor Loft",
    emitters=[
        MiniSplitHead(id="loft_head", producer_id="odu1", nominal_btu=12000.0),
        HydronicEmitter(id="loft_baseboard", producer_id="alta150", zone_id="z3"),
    ],
)

topology = SystemTopology(producers=[odu, boiler], spaces=[loft])
coordinator = DualFuelCoordinator(topology)

# 2. Evaluate Live Conditions
plan = coordinator.evaluate_conditions(
    outdoor_temp=36.0,
    tariffs=TariffSchedule(gas_cost_per_therm=1.88, electric_cost_per_kwh=0.25),
    spaces={"loft": {"current": 66.5, "heat_to": 68.0, "cool_to": 74.0}},
)

directive = plan.space_directives["loft"]
print(f"Action: {directive.action.value}")
print(f"Active Emitter: {directive.active_delivery_unit_id}")
print(f"Economic Crossover Temp: {plan.diagnostics.economic_crossover_temp}°F")
```

## Deep Dive: Why One Crossover Temperature Isn't Enough

Computing a single economic crossover point from utility tariffs is easy—real buildings, equipment modulation curves, hydronic emitters, and schedules make the optimal decision move by 15–30°F under the exact same tariff (with simultaneous mixed-producer operation optimal in nearly 1 in 4 multi-zone scenarios).

- Read the white paper: [Why a Single Economic Crossover Temperature Isn't Enough](docs/why_single_crossover_isnt_enough.md)
- Browse all 1,082 verified dispatch scenarios: [Dispatch Matrix Visualization (PDF)](docs/dispatch_matrix_visualization.pdf)

## Development & Testing

```bash
git clone https://github.com/dlarrick/hvac-crossover.git
cd hvac-crossover
python3 -m unittest discover -s tests
```

## License

MIT License. See [LICENSE](LICENSE) for details.
