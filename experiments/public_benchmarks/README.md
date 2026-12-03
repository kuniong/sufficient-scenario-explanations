# Public network and facility benchmarks

This experiment uses four public transportation networks and four capacitated warehouse sources. Each source has three simulated disruption streams. All streams use 100 scenarios. The first stream per source also has 200- and 500-scenario prefixes. Each of the resulting 40 matrices has six prespecified property directions. Exactly 98 of the 240 full problems have a strictly positive property gap. The other 142 directions remain in the signed query data. Two facility sources share the original 50-customer demand panel, giving seven source families. Prefixes and properties on one geometry share source observations. [Model and scenario protocol](protocols/public.json) · [Signed query data](observations/queries.csv)

## Reproduce the paper

Run from the repository root after installing the project dependencies. Both commands operate offline. Verification performs fresh CP-SAT solves, replays cut witnesses and checks the retained certificates in a temporary directory. The report reads the distributed measurements and checks both objectives against their independent optimum records.

```sh
python -m experiments.public_benchmarks report --output reproduced/public
python -m experiments.public_benchmarks verify
```

| Output | Scientific question | Direct evidence |
|---|---|---|
| `table_5.csv` | How much evidence is needed under exact and separated certification? | [Cardinalities and weights](observations/prices.csv), [independent optima](observations/independent_optima.csv) |
| `figure_2.pdf`, `figure_2.png` | How is the relative reduction in minimum evidence cost distributed across eligible queries? | Same 98 rows as Table 5. The steps include the mass at zero. |
| `table_6.csv` | Which outages in the capa example exclude which rival openings? | [Realized outages](observations/facility_case_scenarios.csv), [every violating opening](observations/facility_case_coverage.csv), [singleton and pair margins](observations/facility_case_minimality.csv) |
| `table_7.csv` | How does minimum evidence cost change with the number of available witnesses? | [Eight-query frontiers](observations/portfolio_frontiers.csv), [individual certificates](observations/portfolio_certificates.jsonl) |
| `table_10.csv` | How many separation calls, new cuts, transferred cuts and priced rows did each algorithm require? | [Per-query method returns](observations/methods.csv), [completion and transfer trace](observations/trace.jsonl.gz) |

Objective costs and evidence weights have different units. A matrix entry is the full operating cost of a decision in one scenario, in integer thousandths of source time or adapted monetary units. Each scenario has a hypothetical administrative price of one point for desk verification, plus three for a designated multi-region assessment, seven for severity at least 65, and eleven for the third regime. These prices quantify modeled evidence effort. Computation time is recorded separately.

## Regenerate and solve

Each command takes a separate output location. The default dataset lives beside this README. `--data DIRECTORY` before the command selects another directory with the same input structure. For example, the third command below solves the new cost matrices created by the second.

```sh
python -m experiments.public_benchmarks nominal --output reproduced/public-nominal
python -m experiments.public_benchmarks generate --output reproduced/public-models
python -m experiments.public_benchmarks --data reproduced/public-models solve --output reproduced/public-solves
python -m experiments.public_benchmarks case --output reproduced/public-capa
python -m experiments.public_benchmarks portfolios --output reproduced/public-portfolios
python -m experiments.public_benchmarks complete-network --output reproduced/public-all-paths
python -m experiments.public_benchmarks margins --output reproduced/public-margins
python -m experiments.public_benchmarks reuse-order --output reproduced/public-order
```

The nominal facility check solves the unadapted cap41 and cap131 benchmarks. The generation command rebuilds the disrupted network matrices by integer arc summation and the facility matrices by integer min-cost flow. The distributed nominal route menus support offline generation. To derive the menus again from the original TNTP networks, add `--select network --download-networks`. To re-enumerate the full Sioux Falls path set from the native network, add `--download-network` to `complete-network`. These options use the network if the checksum-pinned input is absent from the local temporary cache. [Source files, terms and acknowledgements](sources/README.md)

The facility adaptation selects eight source sites and fifty customers by evenly spaced indices, opens four sites, and uses divisible demand with capacity-constrained service and an emergency supplier. The regional disruptions affect capacity, demand and tariffs. The network adaptation uses 48 nominal least-cost loopless routes on one fixed origin–destination pair per source. The regional and regime shocks affect arc travel times. The separate Sioux Falls sensitivity includes all 4,027 simple paths on one origin–destination pair for one stream. The six property signs agree with the menu; its three eligible directions retain minimum cardinalities 2, 2 and 3 and minimum weights 9, 16 and 24. [Path comparison](observations/complete_network.csv)

## Evidence and methods

- Each `matrices/BASE.npz` contains integer `costs[decision, scenario]`, Boolean `properties[decision, property]`, and positive integer `weights[scenario]`. The corresponding JSON lists the source, seed, scenario count, fixed property order, model files and matrix checksum. Each `models/` file fixes the decision decoding and/or realized scenario inputs. All decision and scenario indices are zero-based.
- The finite exact solver starts with a feasible separated greedy incumbent, tests a separated-value bound, and searches for a bad completion when that bound is inconclusive. A transferred cut is charged and accepted only if a globally optimal decision on its source completion violates the target property. The four ablations start with empty caches per objective and matrix. Returned certificates include their worst integer margins. The independent audit uses an interval representation of the canonical rows and OR-Tools CP-SAT. [Separation algorithm](separation.py) · [Independent checks](audit.py)
- For `capa_930602_m100/use_any_0_2`, the property requires opening at least one of local sites 0 and 2, corresponding to source site rows 0 and 28. Scenarios 18 and 46 are simulated outages in two service regions. Together they exclude all 15 violating openings, with worst-completion gap 21,376,974 and evidence cost two. Row 46 forces scenario 83 under the separated rule, and row 53 forces scenario 79. Their combined price is 16. The case command checks all 100 singletons and 4,950 pairs. [Case reconstruction](facility_case.py)
- The portfolio study includes two positive-saving and two zero-saving properties from each application, selected using recorded scenario-only objectives. It uses a one-thread SCIP binary covering model with seed 41310 and a 60-second limit per width. The certificate files list scenario IDs, desirable row IDs, worst completions, lower bounds and verification costs. Equality with the unrestricted optimum proves the remaining larger widths. All eight full-row endpoints are independently checked. [Selection population](observations/portfolio_selection.csv) · [Witness constraints and solver](witnesses.py)
- The margin analysis uses 256 uniform triples with replacement across draws on each eligible 100-scenario query, reusing the same triples across properties on one matrix. It distinguishes initial reproduction failure from the existence of a defeating completion after success. The 64 queries yield 16,384 query-trials, including 5,500 initial failures and 7,873 defeatable reductions among the 10,884 initial successes. The association table also records source-family deletion ranges. [Per-query rates](analysis/margin_query_rates.csv) · [Associations](analysis/margin_associations.csv)
- The order sensitivity uses both property orders, both objectives and the same 24 100-scenario streams, with five repetitions per arm. Saved wall times are measurements on the original system; a new run reports times on the current system. [Sampling and order](protocols/reuse_order.json) · [Order summaries](analysis/order_summary.csv)
