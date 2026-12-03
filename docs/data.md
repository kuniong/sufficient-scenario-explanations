# Data and attribution

## Experimental units

A geometry is a fixed network, facility layout or customer/depot configuration. A scenario stream applies simulated disruptions to a geometry. A prefix contains the first $m$ scenarios of that stream. One directed query is one specified property on one scenario matrix. Different directions and nested prefixes can share the same data. The experiment readers retain ineligible properties and uncertain signs.

The finite-matrix experiments store integer decision-by-scenario cost arrays. A Boolean decision mask encodes which feasible choices satisfy the stated property. Model records identify the path arcs, open sites or depot choice represented by each row. On the implicit models a complete decision-by-scenario table can be prohibitively large. Those studies record arc costs or recourse bounds, feasible solutions and certificate traces instead.

## Sources

| Study | Source and use |
|---|---|
| Synthetic paths, facility location and routing | Seeded generators produce the geometries, disruptions and fixed direction rules. The holdout uses 100 path geometries and 100 capacitated facility layouts, with two directed queries per geometry. [Models and sampling design](../experiments/synthetic/README.md) |
| Road networks | The Sioux Falls, Anaheim, Eastern Massachusetts and Chicago Sketch adaptations use nominal network structure from Transportation Networks for Research. Six properties apply to a 48-route menu per source. A separate Sioux Falls comparison uses all 4,027 simple routes for one origin–destination pair. The source repository specifies academic research use and requests source acknowledgement. [Transportation Networks for Research](https://github.com/bstabler/TransportationNetworks) |
| Capacitated facilities | The OR-Library instances cap41, cap131, capa and capb supply original site, demand and assignment data. The robust model selects four of eight sites and permits emergency supply. The original OR-Library permission and copyright notice accompanies the distributed source files. [J. E. Beasley's OR-Library](https://people.brunel.ac.uk/~mastjjb/jeb/orlib/capinfo.html) |
| Location routing | The R101 and C101 experiments use Solomon customer geometries in a scenario-dependent, capacitated depot-choice problem. The routing model uses its own depot, fleet, toll and demand assumptions. [Solomon benchmark collection](https://www.sintef.no/projectweb/top/vrptw/100-customers/) |

The disruption regimes and verification tariffs for the public adaptations are synthetic. Verification points measure the modeled cost of selecting evidence. Travel or assignment cost is the robust objective. CPU or wall-clock seconds measure computation. These quantities have different units.

## Reading a result

For selected scenarios $C$, the signed reduced margin compares the best violating and desirable decisions on $C$. The strength $\Gamma(C)$ is the smallest such margin over all completions containing $C$. Both use the violating value minus the desirable value. All numerical exhibits use a strict positive threshold at tolerance zero. A feasible explanation gives an upper bound on its minimum cost. Matching lower and upper bounds certify minimum cost.

Historical timings include the work described in each study's timing protocol. The implicit-path methods ran under different levels of workstation concurrency. The adaptive routing study shares compilation overhead across methods and reports that overhead separately. Use the per-method statuses and intervals when comparing capped runs.
