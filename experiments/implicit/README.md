# Implicit path selection and adaptive routing

This experiment reproduces the equal-margin depot example in Section 6.4, the implicit-model comparisons in Section 6.5, Table 9 and Figure 3. All commands below run from the repository root. They work offline after the Python dependencies are installed. Scenario, arc and depot indices start at zero.

~~~sh
python -m experiments.implicit --help
python -m experiments.implicit verify
python -m experiments.implicit report --output build/implicit
python -m experiments.implicit c101
~~~

`report` reads the individual solver records and writes `table_9.csv`, `figure_3.pdf`, `figure_3.png`, `routing_reference.csv` and `enrollment.csv`. Figure 3 marks capped path searches with crosses. Its routing bars count actual calls in the exact-reference cohort. The two panels concern different instances and measure different units. In the hard routing enrollment row, the counts use every sound conclusion reached across the original walk stage and the exploratory elementary stage. This is the row reported as “partially known” in Table 3.

## Inputs

The four synthetic path graphs have 16 or 24 binary lane stages and 100 or 500 scenarios. The generator combines corridor, crossing and diagonal disruption regimes. The first property requires the northern entrance. The second excludes the southern central bridge. The fixed seeds, regime weights and graph sizes appear in [the geometry settings](settings/geometry.json). Each graph JSON records its topology and arc labels. The adjacent NPZ stores integer costs by arc and scenario. [Path models](models/paths)

The routing study uses three seeded synthetic geometries and customer subsets of R101 and C101 from M. M. Solomon's vehicle-routing benchmark. SINTEF hosts the 100-customer input definitions and identifies Solomon as their source. The benchmark page and the downloaded ZIP provide no explicit dataset license. Provenance for the numeric inputs is preserved separately from the authors' experiment code. The `In/r101.txt` and `In/c101.txt` member hashes and the full source archive SHA-256 are recorded with the extracted customer identifiers, coordinates and demands. The simulation uses customer order, location, transformed demand and the nominal depot. Its two alternative depots are coordinate quartiles. Distances are Manhattan lengths with scenario-dependent regional tolls. A route costs its distance plus 35, and depot opening costs are 40, 44 and 48. Time windows and the Solomon fleet objective do not enter this model. [Benchmark inputs and hashes](models/routing/benchmark_coordinates.json) · [SINTEF source page](https://www.sintef.no/projectweb/top/vrptw/100-customers/) · [Instance definitions](https://www.sintef.no/globalassets/project/top/vrptw/solomon/solomon-100.zip?download=true)

Every source and customer count has a deterministic 500-scenario stream. Prefixes at a fixed customer count share their initial scenarios across experiments and capacities. The stream shock raises demand on the affected side of a median barrier and raises travel cost for crossing it. Source names identify geometries, not five independent samples of every prefix. The adapted inputs include demand, tolls, matrices, geographic strips and sweep orders. A run of the following command reconstructs all four graphs and all ten routing models, checks every generated array against the packaged input, and writes the reconstructed files to a new directory. The verification command performs the same comparisons in memory. [Routing models](models/routing) · [Data and recorded evidence hashes](checksums.json)

~~~sh
python -m experiments.implicit models --output build/implicit-models
~~~

## Path optimization

The cold method alternates hitting-set optimization with a disjunctive path-flow MILP that searches for an admissible defeating completion. The warm classical method adds a feasible separated-greedy incumbent, a lower-bound stopping test and a separated candidate test. This ablation uses the six directions that remained open in the preliminary ten-second search. Cold and hybrid also include one previously proved direction and one ineligible direction. The hybrid derives extra removal constraints from exact desirable-value supports, and bounds every continuation of a partial lane path using shortest scenario-wise suffixes. Each surviving leaf receives an exact completion check. The minimum separated comparator uses its own master and exact violating-path oracle. [Solver modules](paths) · [Time limits and directions](settings/paths.json) · [Preliminary cohort selection](records/paths/preliminary.csv)

~~~sh
python -m experiments.implicit rerun paths --method hybrid --graph 42601 --direction include --output build/path-example
python -m experiments.implicit rerun paths --method all --output build/path-comparison
python -m experiments.implicit audit paths
~~~

Fresh optimizations write separate incumbents, bounds, status and event traces. The default wall limit is 120 seconds per method and query, with single-threaded internal MILPs. A shorter exploratory run can set `--seconds` and `--milp-seconds`. New values reflect the execution environment and solver version. The recorded experiment had unequal workstation concurrency across arms. In particular, both classical methods reached the cap on the two largest-graph queries. Cold retained bounds [1,500] and warm retained [1,5] on both. The hybrid proved cardinality two in both cases. Of the six targeted queries, four exact minima improve on the optimized separated cardinality. [Individual records, event streams and independently replayed bounds](records/paths)

The path audit independently reconstructs feasible walks from their original arc IDs, validates the recorded bad completions and master cuts, solves a covering lower bound, and checks upper certificates using a reverse corridor search. On graph 42604, exclusion, it certifies a strength between 1 and 16 for scenarios {290,441}, where the separated test returns −195. The separately verified minimum separated size is four.

## Adaptive recourse

~~~sh
python -m experiments.implicit rerun routing --stage reference --source syn73103 --scenarios 100 --output build/routing-reference
python -m experiments.implicit rerun routing --stage hard --output build/routing-walk
python -m experiments.implicit rerun routing --stage elementary --walk-run build/routing-walk --output build/routing-elementary
python -m experiments.implicit rerun c101 --output build/routing-c101
~~~

At capacity 40, a route can visit at most three customers under these demands. The exact oracle enumerates all feasible customer sets, prices each shortest elementary route and solves a complete integer set partition. All three policies generate common initial lower and upper bounds anew in each batch. They have independent evaluated sets and share observations across the two prespecified questions within their own batch. Eager prices every cell. Fixed and adaptive share stopping rules and skip closed cells. Fixed draws its seeded permutation. Adaptive prioritizes cells whose possible values could decide the full sign or singleton sufficiency. With one depot open and at most two violating depots, any eligible property has a separated certificate of size at most two.

On ten reference configurations, all three policies obtained 15 positive minima and five ineligible directions. The recorded 79 adaptive calls, 1,290 fixed calls and 1,800 eager calls all closed the queried cell. The same 20-scenario prefix is charged again in the separate 100-scenario batch. Independent verification covers 1,500 distinct optima. Recorded online times include initial bounds, scheduling, comparison and pricing. Shared startup/JIT compilation and the independent audits are timed separately. The unit of Figure 3(b) is cells, with no implied conversion between the call and wall-time reductions. [Policy implementations](routing) · [Reference and walk budgets](settings/routing.json)

At capacity 80, the first stage spends up to twelve cell refinements per arm and configuration. A load-state dynamic program finds minimum reduced-cost walks without immediate reversals. A scaled integer dual valid for all these walks bounds every elementary route. An elementary feasible partition supplies an upper bound. The policy retains any unresolved sign. Adaptive proved two of twenty directions ineligible, and fixed one. The other signs remained open. The elementary extension covered all five 20-customer geometries and allowed twenty more cells per arm. It enumerates every feasible customer subset, prices its best tour by Held–Karp dynamic programming, and bounds the complete integer partition. Adaptive proved four minima and two ineligible directions, leaving four open, with 54 further calls. Fixed proved one ineligible direction and left nine open, with 100 further calls. All ten 100-customer directions remained open. Explicitly supplying `--walk-run` continues a fresh run. Omitting it starts elementary escalation from the supplied first-stage evidence. [Elementary limits](settings/elementary.json) · [Signed properties, primal routes, duals and traces](records/routing)

The separate C101 example uses 100 customers and 100 scenarios at capacity 40. It tightens at most four cells per depot at each of the 20-, 50- and 100-scenario prefixes and carries earlier refinements forward. The saved 17 cell refinements are checked against every feasible route inequality and any feasible upper route plan. The full depot values are 13,365, 14,115 and 14,897. Inclusion of depot 0 and exclusion of depot 1 both have full gap 750. Inclusion needs two scenarios, for example {1,51}. Exclusion needs only {51}. A 73-scenario completion containing 51 places depot 2 at or below 12,331 and depot 0 at or above 12,957. The bound-based canonical singleton check rules out all 100 singleton inclusion certificates. [Evidence and completion indices](records/c101)

## Independent replay

~~~sh
python -m experiments.implicit audit reference
python -m experiments.implicit audit hard
python -m experiments.implicit audit elementary
python -m experiments.implicit audit c101
python -m experiments.implicit audit all --output build/implicit-audit
~~~

These commands run verification algorithms on copies of the records. Without an output option they use temporary storage. Reference replay prices routes by independent tour enumeration and proves 1,500 distinct optima with single-worker OR-Tools CP-SAT. Walk replay checks 229 feasible plans and 229 integer duals by a reverse recursion. The elementary audit independently enumerates route orders and checks 987,222 inequalities across 154 call records. It exhausts cheaper partitions for each of 148 bounds stronger than its route-LP bound. That arithmetic establishes all seven resolved property/arm records. CP-SAT also checks one sampled hard cell per adaptive geometry requiring extra calls, subject to a five-second cap. A feasible incumbent from that bounded spot check does not certify the sample's optimum. The fixed objective bounds and proof statuses are distinct from environment-sensitive replay times. [Audit implementations](routing/audit.py) · [Elementary integer replay](routing/elementary_audit.py)
