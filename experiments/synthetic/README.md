# Synthetic experiments

This module reproduces the initial synthetic examples, the prespecified geometry holdout and the controlled full-margin intervention in Sections 6.1–6.4, together with the exhaustive-versus-canonical comparison in Section 6.5. The data include both directed questions on every holdout geometry. An ineligible direction remains in the query table and receives no explanation.

Run these commands from the repository root after installing the project.

```sh
python -m experiments.synthetic --help
python -m experiments.synthetic verify
python -m experiments.synthetic report --output output/synthetic
```

The report writes `table_4.csv`, `table_8.csv`, `figure_1.pdf`, `figure_1.png` and the two plotting tables. It also writes the enrollment counts for Table 3, cardinality comparisons, value-preservation results, the seed-13000 path example, the layout-832000 facility reversal, the controlled-margin means and the sampling denominators. The original paired timing observations are taken from [canonical_timing.csv](data/observations/canonical_timing.csv). The timing ratios in the paper use the median of five paired ratios at each scenario count.

### Cohorts and model construction

| Design | Geometries and queries | Decisions and uncertainty |
|---|---|---|
| Initial synthetic | 40 paths, 40 facilities and 10 location-routing instances. One selected direction per geometry. | Clustered and individual-shock regimes. Paths use a complete layered DAG. Uncapacitated facilities use the cheapest open site per customer or emergency supply. Small routing instances open two of four depots for six customers; optimal elementary tours and a subset-partition dynamic program compute exact integer recourse for every opening under all eight scenarios. Paths and facilities use eight or twenty scenarios. |
| Prespecified holdout | 100 graphs and 100 layouts, 100 scenarios and two fixed directions per geometry, yielding 400 signed queries and 214 eligible directions. | Each six-stage path chooses one of two lanes at each stage. Scenarios induce spatially correlated failures along the graph. Each facility opening chooses three of eight sites for 18 customers under regional outages, demand migration or corridor embargoes. Integer min-cost flow allocates scarce capacity with finite emergency supply. |
| Development | 20 graphs and 16 facility layouts, with two questions on nested scenario prefixes of 20, 50, 100, 200 and 500. | The first 100 scenarios of each stream furnish the intervention sample, including directions whose unmodified full gap is nonpositive. Four integer offsets target a one-unit gap or at least 1%, 5% or 15% of the absolute full desirable value. All violating costs are shifted by the same offset. Every desirable row and scenario identity is held fixed. |

In the initial cohort, candidate indices follow a seed-specific permutation. A full-model tie advances to the next index. The cheaper full-model class determines the eventual inclusion or exclusion orientation. The 92 candidate-attempt records document 90 selected directions and two discarded ties. The holdout instead fixes northern entrance inclusion and southern bridge exclusion on graphs, and opening site 0 and excluding site 1 on layouts.

### Rebuild from seeds and solve

```sh
python -m experiments.synthetic regenerate --output output/synthetic_matrices
python -m experiments.synthetic run --matrices output/synthetic_matrices --output output/synthetic_observations
python -m experiments.synthetic verify --matrices output/synthetic_matrices --observations output/synthetic_observations
python -m experiments.synthetic report --observations output/synthetic_observations --output output/synthetic_rerun
python -m experiments.synthetic timing --output output/synthetic_timing
python -m experiments.synthetic report --timing-file output/synthetic_timing/canonical_timing.csv --output output/synthetic_new_times
```

`regenerate` checks the cost and Boolean feature fingerprints of every reconstructed stream. It enumerates and reprices physical paths, uses OR-Tools min-cost flow with sampled independent primal-dual checks for capacitated assignments, and solves the small routing recourse exactly. The catalog stores each development stream at 500 scenarios. Prefixes are views of the same realized matrix. The holdout facility generator draws a length-500 vector of regimes before drawing regions and severities, so regeneration constructs that sequence and prices its original first 100 columns.

`run` recomputes eligibility, both minimum-cardinality covers, greedy selection and property deletion. It also solves minimum value preservation on the initial cohort. The cover solver must provide an optimal status and an integral lower bound equal to the returned set size before a minimum is reported. The holdout rerun regenerates the 24 uniform triples and 64 reinstatement chains on each eligible direction. For a short model-and-solver check, add `--cohort holdout --seed 832000` to both `regenerate` and `run` and use separate output directories. `report` and `verify` expect the full cohorts. Output commands refuse destinations inside the distributed data directory.

### Verification and statistical summaries

The independent certificate check recomputes the margin on each selected set and archived worst completion. It checks that all tied costs enter each canonical completion together and evaluates the smallest admissible threshold margin for every violating decision. It also recreates every eligible holdout triple and chain permutation and checks the prespecified initial property-selection rule. The full `run` additionally resolves the integer covering problems. Different solver versions may choose another minimum set.

For Table 4, the denominator in the “defeatable” comparison is the number of initially successful sets. A negative worst margin is a strict reversal and zero is a tie-only worst case. Uniform triples are draws within queries. For Table 8, the Spearman coefficient uses average ranks. Each application resamples eligible geometries 2,000 times with seed 209193, keeping any paired property directions together. The 2.5% and 97.5% quantiles of finite replicate correlations give the descriptive percentile interval. The output stores the actual number of eligible geometries and defined replicates for each endpoint.

### Files and conventions

| File | Contents |
|---|---|
| [streams.csv](data/streams.csv) and `data/matrices/<stream_id>.npz` | 326 distinct matrix streams with their model, design, sizes, seeds and SHA-256 digests of C-contiguous array bytes. NPZ keys `costs` and `features` have aligned decision rows. A cost column denotes a scenario and a feature column denotes an arc, site or depot. |
| [substream_seeds.csv.gz](data/substream_seeds.csv.gz) | Fixed 64-bit identifiers for distinct deletion, triple and reinstatement randomizations. Each identifier supplies the second component of NumPy's SeedSequence `[916211, identifier]`. Offsets on a development query reuse its original permutation. |
| [queries.csv.gz](data/observations/queries.csv.gz) | 1,138 signed records keyed by `query_id`. Each fixes a stream, prefix, property and margin intervention. There are 90 initial directions, 400 holdout directions, 360 natural development query-prefixes and 288 transformed development directions. |
| [certificates.csv.gz](data/observations/certificates.csv.gz) | Selected zero-based scenarios, restricted integer costs, the worst-completion margin and a completion bitset, solver status and available lower bound. Hex bit `s` denotes scenario `s`. Each trial's retained original objective-computation time is `recorded_method_s`. A fresh run gives newly measured `method_s`. |
| [uniform_triples.csv.gz](data/observations/uniform_triples.csv.gz) and [reinstatement.csv.gz](data/observations/reinstatement.csv.gz) | All 5,136 uniform triples, with initial and worst margins, and all 13,696 property-deletion reinstatement chains. The chain file gives the first failing step, number of failing intermediate steps, minimum gap and terminal gap. |
| [initial_property_selection.csv](data/observations/initial_property_selection.csv) and [margin_correlations.csv](data/observations/margin_correlations.csv) | Initial candidate-selection history and the six published clustered-bootstrap coefficients/intervals used to check the report. |

Dependencies are NumPy, pandas, SciPy and Matplotlib. Regenerating the capacitated models also uses OR-Tools. The archived and fresh timing files hold machine-specific elapsed seconds. All statistical and economic objectives use the original integer matrices, and a tie fails strict necessity.
