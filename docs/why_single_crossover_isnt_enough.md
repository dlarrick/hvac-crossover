# Why a Single Economic Crossover Temperature Isn't Enough

*Lessons from a 1,082-cell first-principles evaluation of dual-fuel residential heating*

---

## 1. The Seductive Simplicity of One Number

Computing a single economic crossover temperature for a dual-fuel home is straightforward. Compare the marginal cost of electricity to the marginal cost of gas (or propane or oil), convert both into cost per million BTU of delivered heat, and solve for the break-even heat pump Coefficient of Performance:

$$\text{COP}^* = \frac{P_{\text{elec}} / 0.003412}{P_{\text{gas}} / (0.100 \times \eta_{\text{fossil}})}$$

Plug your utility rates and your boiler or furnace's rated AFUE into that ratio, walk down the heat pump's published COP-vs-outdoor-temperature curve until the curve crosses $\text{COP}^*$, and out pops a clean, intuitive rule of thumb—say, *"use the heat pump above 35°F and the boiler below 35°F."*

As a back-of-the-envelope starting point, that calculation is genuinely useful. It tells you whether your electric-to-gas rate ratio puts you in heat-pump country, gas country, or right on the knife-edge.

The trouble is that **real buildings, real heating equipment, and real human schedules do not operate at a single point on a datasheet curve.** Once you move from a textbook single-zone heat pump paired with a constant-efficiency furnace into an actual multi-zone home—with inverter modulation limits, multiple indoor heads sharing outdoor condensers, setback recovery pulls, hydronic return-water temperatures, shared boiler zones, and cycling losses—the "crossover temperature" stops being a single number and becomes a moving surface that shifts by **20°F to 30°F under the exact same utility tariff**.

To map that surface rigorously (and audit `hvac-crossover` against first-principles physics), we evaluated **1,082 distinct operating scenarios** across all 15 non-empty room subsets of a 4-space reference home (paired with a 150,000 BTU/h 7.5:1 modulating-condensing boiler and two cold-climate multi-split outdoor units), three operating phases, three tariff regimes, four boiler-reset/firing-duration regimes, three emitter/producer archetypes, and cold-lockout/shortfall boundaries. The full test suite lives in [`tests/test_dispatch_matrix.py`](../tests/test_dispatch_matrix.py), and a color-coded visual map of all 1,082 cells is available in [`dispatch_matrix_visualization.pdf`](dispatch_matrix_visualization.pdf).

What follows summarizes the biggest real-world drivers of cost differential, the surprises that contradict naive intuition, six concrete corners where a single crossover temperature misses badly, and why **absolute hourly dollars** matter far more than headline percentages.

---

## 2. What Actually Drives the Cost Differential

### Utility Tariffs Set the Center of Gravity—Not the Whole Answer
Unsurprisingly, the electric-to-gas price ratio sets the broad neighborhood where switching occurs. Across our three reference tariffs—heat-pump-favored (`$0.18/kWh`, `$2.20/therm`), balanced (`$0.26/kWh`, `$1.88/therm`), and gas-favored (`$0.29/kWh`, `$1.95/therm`)—the typical transition moves by roughly 30°F, from the teens into the mid-40s.

What is much less obvious is how much movement remains **even when utility rates are held completely fixed**. Under the exact same balanced tariff (`$0.26/kWh`, `$1.88/therm`, naive single crossover around 35°F), optimal dispatch flips to heat pump as low as **32°F** in some operating conditions (a cold-starting boiler serving a single light zone below its 20k BTU/h minimum fire) and stays firmly on the boiler past **52°F to 60°F** in others (heavy setback recovery)—a spread of **20°F to 30°F** driven purely by what the house and its schedules are doing right now.

### Operating Phase: Plateau Maintenance vs. Setback Recovery
Schedule changes are one of the strongest non-tariff wedges in dual-fuel economics because setback recovery pushes **both** heating sources in opposite efficiency directions at the same time:

* **Inverter heat pumps lose efficiency under heavy load.** During gentle steady-state maintenance ("plateau"), an inverter mini-split coasts near its part-load sweet spot (often `COP ~3.8–4.0` at 47°F). During a 4°F morning recovery pull, thermal mass pulls up total BTU demand sharply, driving indoor heads and outdoor condensers toward full-load operation (`COP ~3.1` at 47°F—a ~22% efficiency drop).
* **Fossil boilers and furnaces *gain* efficiency under heavy load.** At very light demand, a large boiler or furnace spends most of the hour off, burning fuel on pre/post-purge cycles and jacket standby losses (low hourly duty cycle) or cycling against its minimum firing rate. A brisk recovery pull pushes the burner cleanly above both thresholds, erasing cycling penalties.

Put those two effects together and a room that comfortably favors the heat pump at 37–42°F during steady-state maintenance can decisively favor the boiler all the way to **52–60°F** during a 4°F morning recovery—with no change in outdoor weather or utility prices.

### Heat Pump Modulation Windows and Shared Outdoor Units
A mini-split's real COP is not just a function of outdoor temperature; it is a function of **how hard both the indoor head and the outdoor condenser (ODU) are working**. Inverter compressors have a goldilocks zone—roughly 20% to 50% of available capacity:

* **Too light (< ~20% ODU capacity):** The inverter hits its minimum turndown floor and begins cycling on and off, incurring short-cycling efficiency losses.
* **Too heavy (approaching 100% head or ODU load):** Compressor speed ramps up, coil temperature lift widens, and COP falls from the part-load curve down toward the full-load curve.

In a multi-split house where several rooms share one or two outdoor units, **one room's heat pump cost depends on which other rooms are running on the same condenser**. Adding a second calling room can rescue a lightly loaded ODU from short-cycling (lowering everyone's electric cost), or push an already-busy ODU into full-load derating (raising everyone's electric cost).

### Hydronic Emitters, Boiler Reset Curves, and Firing Duration
A "95% AFUE condensing boiler" does not deliver 95% efficiency across all plumbing or all minutes of a burn. Condensing boilers only reclaim latent heat from flue gas when the water **returning** from the building is cool enough (roughly below 130°F)—see the [Appendix](#appendix-return-water-temperature-vs-flue-temperature-in-condensing-boilers) for why return water temperature, rather than raw flue-sensor temperature, governs useful condensing efficiency. Above that dew point, the same boiler behaves like an ~86.5% dry non-condensing unit.

That single physical constraint creates huge divergence across emitter types and control strategies:

* **In-floor radiant loops on outdoor reset (ODR)** circulate cool water, keeping return temperatures deep in the condensing zone (`95–96.5%` efficiency) even in mild 40–47°F weather.
* **Fin-tube baseboard** needs hotter supply water to shed meaningful heat, so its return water quickly climbs out of the condensing band.
* **Demand-ramp firing duration matters.** A boiler that starts a call at 135°F supply water and ramps upward by 0.5°F/min begins with return water **near the upper edge of the condensing zone** (`0 minutes`, return water ~125–128°F) and finishes completely dry (`60 minutes`, supply 165°F), while hotter supply water also raises per-zone emitter output (helping a solo zone clear minimum fire, yet lowering hourly duty cycle when all zones call). As a result, a boiler's optimal choice at minute 0 of a burn can flip completely by minute 60.

### Multi-Zone Boiler Aggregation and Shared Physical Zones
When multiple independent hydronic zones call on the same boiler, they share the boiler's fixed firing overhead. Even if each zone individually runs only 15–20% of the hour, their combined union duty cycle—the fraction of the hour that *at least one* zone is keeping the boiler productively firing—rises monotonically as more zones join (`1 - Π(1 - d_z)`), and staggered overlap raises the expected open radiation while the burner is firing. Running the boiler for two or three zones can therefore be meaningfully cheaper per BTU than running it for one.

Conversely, many real homes have **shared hydronic zones** where two rooms sit on one physical boiler loop controlled by a thermostat in a `PRIMARY` room, while a `SECONDARY` room has no independent zone valve (only its own mini-split). The `SECONDARY` room cannot turn the boiler on by itself—and whenever `PRIMARY` opens the shared zone valve, hot water circulates through `SECONDARY`'s baseboards too.

---

## 3. Surprises in the Math vs. Naive Intuition

### Surprise #1: Simultaneous Mixed-Producer Operation Is Common, Not Rare
Most homeowners—and most conventional dual-fuel thermostats—assume a house should be in **either** "Heat Pump Mode" **or** "Boiler/Furnace Mode" at any given outdoor temperature.

The 1,082-cell matrix shows that assumption leaves real money on the table. Across the **693 multi-zone scenarios** in the main 15-subset reference-house matrix:

| Dispatch Regime | Multi-Zone Scenarios | Share of Multi-Zone Scenarios |
| :--- | :---: | :---: |
| All-Boiler (`B`) | 327 | 47.2% |
| All-Heat-Pump (`H`) | 220 | 31.7% |
| **Mixed-Producer (`B + H` simultaneously)** | **146** | **21.1%** |

More than **one in five** multi-zone operating conditions minimizes total hourly heating cost by running **both** the boiler and the heat pumps simultaneously! Mixed-producer operation appears across all three tariff regimes (`hp_favored`: 46, `balanced`: 52, `gas_favored`: 48) and all three phases (`plateau`: 27, `recovery`: 61, `mixed`: 58).

Part of that 21.1% comes from physical topology (when Guest Bedroom—a `SECONDARY` room on a shared zone—calls while Primary Bedroom is satisfied, Guest Bedroom must use its heat pump even while other zones use the boiler). Yet even if you **exclude every subset where Guest Bedroom is physically forced onto its heat pump**, **33 of the remaining 504 unconstrained multi-zone scenarios (6.5%) are purely economic mixed-producer regimes**—including 20 where Guest Bedroom is not even calling.

Why? Because rooms differ in phase (one recovering while another holds plateau), differ in indoor head sizing relative to heat loss (a tiny 6k bedroom head hits full-load COP long before a 12k loft head does), and sit on different outdoor condensers with different load curves.

### Surprise #2: Why There Is No Clean Closed-Form Solution
It is tempting to look for a neat closed-form equation that yields an exact crossover temperature per room. In practice, none exists once the system has multiple coupled zones and producers:

* Assigning Room A to the boiler changes the boiler's aggregate duty cycle, expected open radiation, and return-water temperature, which alters the boiler's delivered `$/MMBtu` for Room B and Room C.
* Moving Room A *off* ODU1 changes ODU1's load fraction—potentially pushing ODU1 into short-cycling or rescuing it from full-load COP loss—which alters the electric `$/MMBtu` for Room D.
* Shared hydronic zones introduce discrete coupling constraints (`PRIMARY` and `SECONDARY` move together when `PRIMARY` runs boiler), and multi-head spaces blend two differently-priced ODUs simultaneously.

Because every room's marginal cost depends on the discrete subset of other rooms assigned to each producer, the problem is a small coupled combinatorial optimization rather than a separable single-variable root-finding problem. Fortunately, real residential homes have few enough spaces (typically 1–10) that searching valid system assignments directly—evaluating total whole-house `$/hr`—is both instantaneous in pure Python and exact.

---

## 4. Percentages vs. Real Dollars: Where Savings Actually Add Up

A crucial practical lesson from inspecting the matrix is that **percentage cost differentials mean very little without the underlying BTU load**. Heating demand scales linearly with indoor-outdoor temperature difference—and spikes dramatically during setback recovery. As a result, a modest 2–3% optimization in bitter cold can easily save more real money than a 10–20% edge on a mild 60°F afternoon:

| Scenario (`all_four`) | Demand (BTU/h) | Optimal Cost | vs. Wrong Single Source | % Saved | **Actual Savings** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `plateau \| gas_fav @ 60°F` (`HHHH`) | 3,878 | `$0.091/hr` | `$0.101/hr` (All-Boiler) | 9.8% | **`$0.010/hr`** (1.0¢/hr) |
| `plateau \| balanced @ 47°F` (`HHHH`) | 9,766 | `$0.190/hr` | `$0.212/hr` (All-Boiler) | 10.5% | **`$0.022/hr`** (2.2¢/hr) |
| `plateau \| hp_fav @ 0°F` (`HBBB`) | 31,053 | `$0.778/hr` | `$0.801/hr` (All-HP) | **2.9%** | **`$0.023/hr`** (2.3¢/hr) |
| `recovery \| balanced @ 47°F` (`BBBB`) | 52,598 | `$1.143/hr` | `$1.288/hr` (All-HP) | 11.2% | **`$0.144/hr`** (14.4¢/hr) |
| `plateau \| balanced @ 17°F` (`BBBB`) | 23,353 | `$0.508/hr` | `$0.719/hr` (All-HP) | 29.4% | **`$0.211/hr`** (~$5/day) |
| `recovery \| balanced @ 17°F` (`BBBB`) | 66,185 | `$1.438/hr` | `$2.443/hr` (All-HP) | 41.1% | **`$1.004/hr`** ($1/hr!) |

Look at rows 1 and 3: at `0°F` (`hp_favored`), a razor-thin **2.9%** mixed-producer win (`HBBB` over `HHHH`) saves **`2.3¢/hr`**—more than **twice** the real-dollar savings of a headline **9.8%** win at `60°F` (`1.0¢/hr`)! And look at row 4: getting recovery right even at a mild `47°F` (`BBBB` instead of `HHHH`) saves **`14.4¢/hr`**—over **6×** as much per hour as getting plateau right at the exact same `47°F` outdoor temperature (`2.2¢/hr`).

That is why a smart dual-fuel controller earns the lion's share of its keep during **cold snaps and morning recoveries**, rather than agonizing over pennies at 58°F.

---

## 5. Six Corners Where a Single Crossover Fails Substantially

All six examples below can be traced directly in [`dispatch_matrix_visualization.pdf`](dispatch_matrix_visualization.pdf) and reproduced via [`tests/test_dispatch_matrix.py`](../tests/test_dispatch_matrix.py). (Letter order matches the subset key: `f1` = First Floor, `pb` = Primary Bedroom, `gb` = Guest Bedroom, `loft` = Loft; `B` = Boiler/Furnace, `H` = Heat Pump.)

### Corner 1: Mixed-Phase Simultaneous Dispatch
* **Cells:** `f1_pb_loft | mixed | balanced @ 47°F → BHH` (Page 3); `f1_loft | mixed | hp_fav @ 0–15°F → BH` (Page 2)
* **What happens:** First Floor is recovering from a 4°F setback while Primary Bedroom and Loft are merely maintaining plateau. Even at a mild 47°F under balanced rates, First Floor's heavy recovery load drives its dual mini-split heads into full-load COP while keeping the boiler busy—so First Floor takes the boiler (`B`) while the two plateau rooms coast at peak part-load COP on ODU1 (`H`, `H`), saving **`$0.074/hr` (9.4%)** vs. running all three rooms on heat pumps (`$0.713/hr` vs. `$0.787/hr`).

### Corner 2: Small-Head Overload on a Shared Condenser
* **Cells:** `f1_pb_loft | plateau | hp_fav @ 5°F → HBH` (Page 3); `all_four | plateau | hp_fav @ 5°F → HBBH` (Page 3)
* **What happens:** Even when electricity is cheap (`$0.18/kWh`) and gas is expensive (`$2.20/therm`), Primary Bedroom's modest 6,000 BTU/h head approaches full load in bitter 5°F cold, collapsing toward its full-load COP curve, while First Floor's 15k+12k heads and the Loft's 12k head remain comfortably in part-load territory. Sending Primary Bedroom (along with its shared `z2` loop partner, Guest Bedroom, when both call) to the boiler while keeping First Floor and Loft on heat pump beats both all-HP (`$0.715/hr` vs. `$0.726/hr`) and all-boiler (`$0.732/hr`).

### Corner 3: Boiler Minimum-Fire Coalition Rescue (7.5:1 Turndown Physics)
* **Cells:** `loft_only` (`0°F: H`) vs. `pb_loft` (`0°F: BB`) and `all_four` (`0°F: HBBB`) in `plateau | hp_fav` (Pages 1–3); plus `loft_only` / `pb_only` (`37°F: H`) vs. `f1_loft` / `pb_gb` (`37°F: BB`) in `plateau | balanced`
* **What happens:** A 150,000 BTU/h boiler with 7.5:1 turndown has a 20,000 BTU/h minimum firing rate (`~17,300 BTU/h` dry output)—larger than a single bedroom or loft baseboard loop (`~13,000 BTU/h`). Under `hp_fav` at 0°F, Loft alone prefers its heat pump (`H`), while Primary Bedroom's overloaded 6k head prefers the boiler (`B`). When **both** call (`pb_loft @ 0°F`), firing the boiler for Primary Bedroom's `z2` loop alone incurs burner short-cycling; pulling Loft (`z3`) onto the boiler raises both union duty cycle and expected open radiation during staggered calls, cutting total hourly cost (`BB`, and `HBBB` in `all_four`—saving **`$0.023/hr`** vs. all-HP). Likewise under `balanced` rates at `37°F`, solo bedroom/loft calls flip to HP (`37°F: H`) while multi-zone calls stay on boiler (`37°F: BB/BBB`).

### Corner 4: Shared Hydronic Loop Coupling (`PRIMARY` ⇔ `SECONDARY`)
* **Cells:** `f1_gb_loft | mixed | balanced @ 17–47°F → BHB` vs. `all_four | plateau | hp_fav @ 5°F → HBBH` (Page 3)
* **What happens:** Because Primary Bedroom (`PRIMARY`) and Guest Bedroom (`SECONDARY`) share a single baseboard loop (`z2`) with one zone valve, Guest Bedroom's hydronic loop produces heat **if and only if** Primary Bedroom fires `z2`. That creates two opposite realities that a single-temperature crossover never captures:
  * **When `PRIMARY` is satisfied (`f1_gb_loft`):** Even at 17°F under balanced or gas-favored rates where the boiler is dramatically cheaper, `z2` is closed—so Guest Bedroom must run its mini-split (`BHB`), and if outdoor temp drops below heat-pump lockout (`-10°F`), Guest Bedroom cannot heat at all (`X`) unless `PRIMARY` opens `z2`.
  * **When `PRIMARY` fires `z2` (`all_four | plateau @ 5°F`):** Hot water is already circulating through Guest Bedroom's baseboards, so Guest Bedroom participates in `z2` (`HBBH`) rather than running its mini-split against open hot baseboards—even though Guest Bedroom's mini-split looks slightly cheaper in isolation.

### Corner 5: Emitter Type and Firing Duration Shift Crossover by 15°F+
* **Cells (Page 4, all under the exact same `balanced` tariff in plateau):**
  * **In-floor radiant (`radiant_odr`) vs. 95% furnace (`furnace_95`):** For `f1_loft`, deep-condensing ODR radiant stays on boiler past **47°F** (`47°F: BB`), while an 80k central furnace—penalized by lower hourly duty cycle on two plateau rooms—flips to heat pump ten degrees colder at **37°F** (`37°F: HH`).
  * **Cold start (`demand_ramp_0m`) vs. hot burn (`demand_ramp_60m`) flip in *opposite* directions depending on zone count:** For `loft_only` at **32°F**, cold-start `135°F` supply water yields only `~10.8k BTU/h` on a 20k min-fire boiler (short-cycling → **`32°F: H`**), whereas 60 minutes into a burn at `165°F` supply water, baseboard output climbs past min-fire (`32°F: B`). Meanwhile for `all_four` at **37°F**, the opposite happens: `135°F` cold start puts return water near the upper edge of the condensing zone (`37°F: BBBB`), while `165°F` hot burn runs completely dry (`86.5%`) with lower hourly duty cycle, flipping cleanly to **`37°F: HHHH`**.

### Corner 6: System Optimum vs. Locally Selfish Room Picks
* **Shared-zone cooperation (`pb_gb | recovery | hp_fav @ 15°F → BB`, Page 2):** Evaluated in isolation, Primary Bedroom prefers ODU1 (`$25.02/MMBtu`) over the boiler (`$25.72/MMBtu`). If Primary Bedroom greedily picks ODU1, Guest Bedroom is stranded on ODU2 at `$27.05/MMBtu` because `PRIMARY` didn't fire the shared `z2` loop. Putting both bedrooms on `z2` boiler costs Primary Bedroom slightly more locally while saving Guest Bedroom far more—cutting total hourly cost from `$0.502/hr` to `$0.496/hr` (**1.2%** overall).
* **Multi-head cherry-picking (`f1_only | recovery | hp_fav @ 15°F → B`, Page 1):** First Floor has two indoor heads on two different ODUs (`f1_o1` on ODU1 and `f1_o2` on ODU2). At 15°F recovery (`36,246 BTU/h`), `f1_o1` alone (`$25.02/MMBtu`) looks cheaper than the boiler (`$25.43/MMBtu`), but First Floor's electric dispatch runs *both* heads together; `f1_o2` on ODU2 (`$27.05/MMBtu`) pulls the capacity-weighted blended electric cost up to `$25.92/MMBtu`, so the boiler wins (`$0.922/hr` vs. `$0.940/hr`, saving **`$0.018/hr`**—nearly twice the hourly savings of a 10% win at 60°F).

---

## 6. What `hvac-crossover` Does Instead

A single economic crossover temperature still has value as a **human-readable diagnostic indicator**—a quick sanity check of where your utility rates sit today. `hvac-crossover` continues to report it in `Diagnostics.economic_crossover_temp`.

For actual dispatch and cost accounting, however, `DualFuelCoordinator` does not rely on any single crossover threshold:

1. **Joint system-level optimization:** Every evaluation solves for the valid combination of producers across calling and plateau-buffer spaces that minimizes total whole-house hourly heating cost (`$/hr`), accounting for coupled union boiler duty cycles, staggered expected open radiation against minimum fire, return-water condensing efficiency, demand-ramp supply temperature, mild-weather Carnot COP extension, post-assignment ODU and head load fractions, multi-head capacity blending, and shared-zone hardware constraints.
2. **Authoritative counterfactual baselines:** Alongside the chosen dispatch plan, `Diagnostics` emits per-space `space_optimal_costs_per_mmbtu`, `space_fossil_baseline_costs_per_mmbtu`, and `space_hp_baseline_costs_per_mmbtu` computed on the exact same coupled physics—so downstream integrations like `hvac-fusion` can show accurate savings without re-implementing a simplified solver.

To explore all 1,082 verified scenarios at a glance, see [`dispatch_matrix_visualization.pdf`](dispatch_matrix_visualization.pdf).

---

## Appendix: Return Water Temperature vs. Flue Temperature in Condensing Boilers

A natural physics question comes up when modeling modulating-condensing (mod-con) boilers: *isn't it the **flue-gas temperature**—not the return water temperature—that actually determines whether water vapor condenses and how much efficiency you get?*

The short answer is that **flue-gas temperature (plus excess air) is the direct measure of stack loss, while boiler-inlet return water temperature is the boundary condition that governs it.**

### 1. Why Return Water Sets the Floor Inside the Heat Exchanger
Thermal efficiency is an energy balance on the exhaust leaving the vent: $1 - (\text{sensible flue loss} + \text{uncondensed latent loss} + \text{jacket loss})$. Water vapor in combustion products begins condensing when it contacts a surface below the flue-gas dew point (~130–135°F for natural gas at typical excess air; ~120–125°F for propane).

Modern mod-con boilers use counter-flow heat exchangers where the coldest exiting flue gas meets the coldest entering water—the **boiler-inlet return water** (after any primary-secondary decoupler bypass mixing). Because water-side heat transfer dominates gas-side heat transfer ($h_{\text{water}} \gg h_{\text{gas}}$), the tube wall near the cold end sits only a few degrees above $T_{\text{return}}$, and exiting flue gas leaving the water-cooled tubes obeys:

$$T_{\text{flue,HX}} = T_{\text{return}} + \Delta T_{\text{approach}}$$

By the second law of thermodynamics, water-side heat transfer cannot cool flue gas below $T_{\text{return}}$. Low firing rates shrink $\Delta T_{\text{approach}}$ (yielding a ~1–3% efficiency edge at fixed $T_{\text{return}}$ compared to high fire), but you cannot recover condensing latent heat *into the heating water* unless $T_{\text{return}}$ itself drops below the dew point.

### 2. The Low-Fire Paradox ($T_{\text{flue}} < T_{\text{return}}$) and the Heat-Capacity Math
On real sealed-combustion or concentric-vent mod-con boilers, an onboard flue thermistor can occasionally read **10–20°F *below* the return water temperature** during low-fire operation—for example, showing a ~133°F flue temperature while actively firing into 150°F return water.

That reading does **not** mean the heat exchanger is condensing into 150°F water. Instead, because the flue sensor sits downstream of the water-cooled tubes (typically in a plastic collector or exhaust collar exposed to cold outdoor intake air inside a sealed cabinet plenum, and sometimes near residual condensate), a tiny amount of downstream heat loss—or evaporative cooling toward wet-bulb—can pull a slow low-fire flue stream right down to the ~130–135°F dew point.

Comparing the **thermal capacity rates** ($\dot{m}c_p$) of the three streams at a representative **30,000 BTU/h** low-fire natural-gas burn shows both why the flue probe drops so easily and why any resulting flue-to-intake-air heat exchange barely moves overall efficiency:

| Stream at 30,000 BTU/h Low Fire | Typical Flow Rate | Heat-Capacity Rate ($\dot{m}c_p$) | Relative Sink Capacity |
| :--- | :---: | :---: | :---: |
| **Incoming combustion air** | ~26 lb/hr | **~6.2 BTU/(hr·°F)** | 1× |
| **Exiting flue gas** | ~27.5 lb/hr | **~7.2 BTU/(hr·°F)** | ~1.2× |
| **Primary hydronic water loop** | ~12–16 GPM | **~6,000–8,000 BTU/(hr·°F)** | **~1,000×** |

Three practical consequences follow immediately from that table:

1. **Cooling the flue stream downstream takes almost no energy.** Dropping 27.5 lb/hr of flue gas by 17°F (from 150°F down to 133°F) requires losing only **$7.2 \times 17 \approx 122\text{ BTU/hr}$ (~36 W)**—trivial for cold winter intake air washing over an internal flue duct inside a sealed cabinet.
2. **Flue-to-intake-air recuperation is real, but thermally capped.** Even if 100% of that ~122 BTU/hr preheats incoming combustion air (raising it ~20°F and returning the energy to the burner, just like a concentric vent), it recovers only **$122 / 30{,}000 \approx 0.4\%$** of burner input. Even an idealized +70°F intake-air preheat (e.g., warming 30°F outdoor air to 100°F) is physically capped at **$6.2 \times 70 \approx 430\text{ BTU/hr}$ (~1.4% of input)**.
3. **Only cool return water has the thermal sink for true condensing efficiency.** Going from dry operation (~86.5%) to deep condensing (~96.5%) at 30,000 BTU/h input requires absorbing **~3,000 BTU/hr (~10% of input)** of latent heat. Combustion air would have to be heated by nearly **500°F** to carry that much energy—impossible against a ~130°F exhaust stream. Only the hydronic loop, with roughly **1,000× the heat-capacity rate**, can absorb the latent-heat jump.

### 3. Modeling Takeaway
Because raw flue sensors can produce false positives below $T_{\text{return}}$ during low-fire cabinet cooling or post-purge—while water-side heat transfer controls ~90%+ of the condensing efficiency swing—modeling boiler efficiency as a function of **blended boiler-inlet return water temperature** (explicitly capturing emitter output, reset curves, and primary-secondary decoupler bypass dilution) is both physically faithful and far more reliable than keying off an uncalibrated flue-probe reading.
