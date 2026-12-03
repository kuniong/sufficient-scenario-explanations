# Sufficient scenario explanations in robust optimization

Code, experiment inputs and numerical results for *Sufficient scenario explanations in robust optimization: From optimal decisions to necessary decisions* by Hung Q. Nguyen.

A sufficient scenario explanation is a set of scenarios that makes a decision property necessary: every optimal decision has the property, even after any subset of the omitted scenarios is reinstated. The experiments compare the minimum evidence needed for this guarantee with property reproduction and separated-value certification.

## Reproduce the paper

Use Python 3.14 to reproduce the recorded environment. From the repository root, create and activate a virtual environment, then run

~~~sh
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m experiments reproduce --output build/paper
~~~

The command generates **Tables 3–10** as CSV files and **Figures 1–3** as PDF and PNG files. It uses the included observations and preserves the measured times from the paper. The rendered exhibits are also available in [paper/](paper/). Tables 1 and 2 describe theoretical results and the algorithm.

| Manuscript | Experiment | Outputs |
|---|---|---|
| §6.1 | Cohorts, prespecified directions and eligibility | [Table 3](paper/table_3.csv) |
| §6.2 | Reproduction and strict reversal on the initial and holdout samples | [Table 4](paper/table_4.csv) · [Figure 1](paper/figure_1.pdf) |
| §6.3 | Weighted evidence on public-derived networks and facilities | [Table 5](paper/table_5.csv) · [Figure 2](paper/figure_2.pdf) |
| §6.3 | Facility opening thresholds and bounded witness portfolios on **capa** | [Table 6](paper/table_6.csv) · [Table 7](paper/table_7.csv) |
| §6.4 | Full-model margin, holdout rank correlations and geometry-level bootstrap intervals | [Table 8](paper/table_8.csv) |
| §6.5 | Six implicit path minima, public cut reuse and adaptive routing recourse | [Table 9](paper/table_9.csv) · [Table 10](paper/table_10.csv) · [Figure 3](paper/figure_3.pdf) |

## Check the evidence or rerun a solver

~~~sh
python -m pytest -q
python -m experiments verify
~~~

The tests include comparisons with literal enumeration of scenario completions. The verification command works through the study inputs, recorded solutions and proof checks. To check one study, pass its name, for example `python -m experiments verify --study public_benchmarks`.

Each study has its own command-line entry point for generating inputs, solving instances and inspecting a certificate.

- [Synthetic models and holdout](experiments/synthetic/README.md) covers paths, facility location, small location routing, property deletion, reinstatement, the margin intervention and canonical verification timings.
- [Public benchmarks](experiments/public_benchmarks/README.md) covers capacitated assignment, road route menus, effort weights, the worked facility example, cut reuse and the eight witness-portfolio frontiers.
- [Implicit paths and routing](experiments/implicit/README.md) covers nested path separation, proof bounds, adaptive recourse pricing and the equal-margin depot example.

The included inputs support offline reproduction of the paper's exhibits. Recomputing a time-limited solver run can produce a different incumbent or proof time on another machine. The recorded cases retain the original bounds and time limits. Data sources, transformations and units are documented in [Data and attribution](docs/data.md).

## Solve a finite example

Rows represent feasible decisions and columns represent scenarios. In this example the first two decisions satisfy the property. The minimum-cost explanation consists of scenario 0, which costs one evidence point. Its worst-completion margin is one objective unit.

~~~python
from sse import Canonical, cover

costs = [[1, 10, 1], [1, 1, 10], [2, 11, 0], [2, 0, 11]]
good = [True, True, False, False]
oracle = Canonical(costs, good)
selected, proof = cover(oracle.rows(0), m=3, weights=[1, 4, 4])

assert proof["status"] == "OPTIMAL" and selected == [0]
witness = oracle.strength(selected)
assert witness["gamma"] == 1
~~~

`witness["U"]` gives an attaining completion. A positive margin certifies the property, zero permits a violating tie and a negative margin admits a strict reversal. Costs and tolerances in the finite-matrix API are integers. Scenario and decision indices are zero-based.

Use the [citation record](CITATION.cff) when citing the work.
