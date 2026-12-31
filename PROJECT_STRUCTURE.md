# HVAC Crossover - Project Structure & Architecture

`hvac-crossover` is a standalone, pure-Python, zero-dependency library that optimizes multi-source residential HVAC setups (such as dual-fuel configurations pairing inverter heat pumps with condensing hydronic boilers). It handles the thermodynamics, marginal economic cost calculations, hardware constraint arbitration, and operational phase dispatching.

---

## 1. Directory Structure

```text
hvac-crossover/
├── hvac_crossover/                 # Main Python package
│   ├── __init__.py                 # Exports public API and version (__version__)
│   ├── config.py                   # CoordinatorConfig dataclass
│   ├── coordinator.py              # DualFuelCoordinator: orchestrates full evaluation pipeline
│   ├── engines/                    # Analytical and arbitration engines
│   │   ├── __init__.py
│   │   ├── arbitrator.py           # Multi-split ODU mode locks & shared boiler zone arbitration
│   │   ├── economics.py            # Delivered $/MMBtu, dynamic crossover temperature, COP*
│   │   └── recovery.py             # Setback recovery vs. plateau maintenance detection
│   ├── models/                     # Core domain models
│   │   ├── __init__.py
│   │   ├── delivery.py             # DeliveryUnit, MiniSplitHead, HydronicEmitter, FurnaceRegister
│   │   ├── enums.py                # HvacMode, HvacAction, SharedBoilerRole, ProducerType, etc.
│   │   ├── plan.py                 # SpaceDirective, ProducerDirective, DispatchPlan, Diagnostics
│   │   ├── producers.py            # Producer base & subclasses (Inverter HP, Mod-Con Boiler, Atmospheric Boiler, Steam Boiler, Furnace), ProducerProfileFactory
│   │   ├── serialization.py        # Pure-Python dataclass serialization & declarative field-mapping helpers
│   │   ├── snapshot.py             # SystemSnapshot runtime input container & Telemetry TypedDict
│   │   ├── spaces.py               # Space, SpaceCondition, ComfortRange
│   │   ├── tariffs.py              # TariffSchedule (electric, gas, propane, oil rate math)
│   │   └── topology.py             # SystemTopology (graph of producers, emitters, spaces)
│   └── profiles/                   # Built-in generic fallback equipment performance profiles (JSON)
│       └── producers/
│           └── generic/            # Cold-climate HP, standard HP, mod-con boiler, atmospheric boiler, steam boiler, furnace
├── tests/                          # Complete unit test suite
│   ├── fixtures.py                 # Shared producer, tariff, and profile-path test factories
│   ├── test_arbitrator.py          # ODU mode locking, shared-zone fallback arbitration
│   ├── test_comfort_range.py       # Deadband, heating/cooling deficits, float logic
│   ├── test_coordinator.py         # End-to-end evaluation pipeline dispatch tests
│   ├── test_dispatch_matrix.py     # 1,082-cell first-principles multi-zone/tariff/reset/archetype/boundary matrix tests
│   ├── test_economics.py           # Marginal costs, efficiency curves, cycling deratings
│   ├── test_generic_profiles.py    # Baseline profile validation and interpolation
│   ├── test_hydronic_recovery.py   # Demand-ramp hydronics, hybrid zones, load-dependent COP, boiler coalitions, shortfall & rapid recovery
│   ├── test_problem_space_invariants.py # Universal DispatchPlan oracle, safety/arbitration/furnace/tariff matrices, continuity & thermal trajectories
│   ├── test_recovery.py            # Setback recovery detection and thermal energy math
│   └── test_serialization.py       # Dataclass serialization, project_mapping, model .to_dict(), and TOU current_hour tests
├── docs/                           # Technical analysis & visual test artifacts
│   ├── why_single_crossover_isnt_enough.md  # White paper on multi-dimensional crossover drivers & surprises
│   └── dispatch_matrix_visualization.pdf    # 4-page color-coded visual map of all 1,082 dispatch matrix cells
├── pyproject.toml                  # Packaging and build specification (PEP 517/621)
└── README.md                       # High-level overview and mathematical primer
```

---

## 2. Core Concepts & Subsystems

### A. DualFuelCoordinator (`coordinator.py`)
The central orchestrator. When `evaluate()` or `evaluate_conditions()` is called, it executes the pipeline:
1. **Phase Determination:** `RecoveryEngine` checks thermal deficits across spaces to select `SETBACK_RECOVERY` or `PLATEAU_MAINTENANCE`.
2. **Demand & ODU Capacity Sharing:** Computes per-space heat loss (scaling gross envelope loss by `Space.load_factor` before subtracting internal gains), thermal capacitance (scaled by `max(1.0, load_factor)`), recovery heating rate, available ODU-shared heat pump capacity (`max_capacity_at()`), per-space inverter `load_fraction`, and per-ODU `odu_load_fractions` for load-interpolated & low-load short-cycling COP (`cop_at_load`).
3. **Joint System-Level Dispatch & Counterfactual Rates:** Finds the global minimum-total-$/hr valid assignment across active/plateau spaces (exact over valid $2^N$ combinations up to 1,024 states, coordinate-descent fallback above that)—coupling multi-zone boiler union duty cycles ($1 - \prod_z (1 - d_z)$), non-modulating furnace/boiler aggregate loads, post-assignment ODU & head load fractions, capacity-weighted multi-head HP blending, and shared-zone `PRIMARY`/`SECONDARY` constraints—while computing per-space counterfactual `space_optimal_costs_per_mmbtu`, `space_fossil_baseline_costs_per_mmbtu`, and `space_hp_baseline_costs_per_mmbtu` rates.
4. **Candidate Selection, Capacity Shortfall & Comfort Lever:** Picks the winning emitter economically, applies true physical capacity-shortfall overrides (`min_progress_rate_f_per_hr`, including protecting calling `PRIMARY` spaces on shared zones as boiler-only when `SECONDARY` has an HP shortfall/lockout), or engages all viable heating sources when `RecoveryMode.RAPID_ALL_SOURCES` is requested.
5. **Shared Hydronic Zone Arbitration:** `ArbitratorEngine` checks multi-space boiler zone couplings. If the primary space is satisfied or not calling, secondary spaces fall back to their next best viable emitter (e.g. mini-split) within safety limits.
6. **ODU Mode Lock Arbitration:** `ArbitratorEngine` resolves opposing heat/cool demands across indoor heads sharing a single-refrigerant multi-split condenser.
7. **Directive Synthesis:** Generates `SpaceDirective`, `ProducerDirective` (with `estimated_supply_temp_f`, `estimated_return_temp_f`, `estimated_load_btu`, `condensing_state`, `boiler_call_minutes`), and `Diagnostics` (including post-dispatch `odu_load_fractions`) inside a `DispatchPlan`.

### B. Hardware Arbitration (`engines/arbitrator.py`)
Enforces physical and equipment constraints:
* **Shared Hydronic Zones:** Uses `SharedBoilerRole.PRIMARY` and `SharedBoilerRole.SECONDARY` to arbitrate spaces sharing a physical boiler zone valve where the thermostat is located in the primary space.
* **ODU Single-Refrigerant Mode Locks:** Guarantees indoor heads on the same outdoor unit cannot call for contradictory modes (Heat vs. Cool/Dry).

### C. Economics Engine (`engines/economics.py`)
Computes marginal delivered heating cost per million BTU:
$$\text{Cost}_{\text{elec}} = \frac{P_{\text{elec}}}{\text{COP}(T_{\text{ambient}}, \text{load\_fraction}) \times 0.003412}$$
$$\text{Cost}_{\text{gas}} = \frac{P_{\text{gas}}}{\eta_{\text{boiler}} \times 0.100}$$
Accounts for inverter part-load vs. full-load COP blending, ODU-level low-load inverter short-cycling below `min_modulation_ratio`, continuous demand-ramp / ODR / fixed boiler reset curves, nonlinear fin-tube ($\Delta T^{1.518}$) and linear forced-convection kickspace ($\Delta T^{1.0}$) zone element heat transfer, decoupler bypass mixing, flue-gas dew-point efficiency shifts, burner min-fire short-cycling losses, and low hourly duty-cycle fossil-producer standby/purge losses below `min_duty_cycle_threshold`.

---

## 3. Developer Quick Reference

### Running Unit Tests
Always run with the project's Python environment:
```bash
# Using standard unittest discovery (pure Python, zero dependencies)
python3 -m unittest discover -s tests
```

### Versioning
* Version is defined in `pyproject.toml` (`project.version`) and `hvac_crossover/__init__.py` (`__version__`).
* Always update the matching dependency version pin under `"requirements"` in `/home/doug/Projects/hvac-fusion/custom_components/hvac_fusion/manifest.json`.
* When updating `hvac-crossover`, bump the version and reinstall in editable mode into the consumer environment:
  ```bash
  pip install -e /home/doug/Projects/hvac-crossover
  ```
