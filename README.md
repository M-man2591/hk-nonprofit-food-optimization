# Hong Kong Nonprofit Food Access: Fair and Efficient Site Screening

Prescriptive analytics and operations research portfolio project.

**Author:** Melvin Man  
**Role:** Optimization Modeling & Pipeline Architecture

This repository screens 115 community halls down to an open set of `p` sites and assigns each of 452 census demand zones to one open hall. The outputs are a recommended screening portfolio under an explicit budget and explicit policy constraints.

Halls are strategic screening candidates. Availability, food-safety suitability, storage, and staffing still require field verification. Need weights are normalized census proxies. The load cap is a policy concentration bound on the share of territory-wide estimated need assigned to any one hall. Disruption runs are policy unavailability scenarios. The pipeline writes solver diagnostics, validation logs, comparison tables, and figures.

## Architecture

`main.py` is the only entrypoint. Each module owns one stage, and every solve returns the same `SolveResult`.

| Module | Responsibility |
| --- | --- |
| `src/config.py` | Headline parameters, macro-regions, and experiment grids |
| `src/data_prep.py` | Ingestion, district audit, `Need_A`–`Need_Pop`, water-barrier matrix |
| `src/models.py` | M0 greedy baseline and the M1 / M2 / M3 mixed-integer programs |
| `src/solver_adapter.py` | `SolverAdapter`: COPT, then Gurobi, then PuLP-HiGHS |
| `src/validate.py` | Feasibility assertions and closed-form checks |
| `src/metrics.py` | Unified efficiency, equity, and effectiveness metrics |
| `src/experiments.py` | Milestone 1 headline and the milestone 2 experiment matrix |
| `src/visualize.py` | `fig1`–`fig4` from the solved assignments |
| `tests/test_data_prep.py` | Solver-free ingestion, weight, and water-barrier checks |

Observed inputs are the census counts and HK1980 grid coordinates. Derived inputs are Euclidean distances in kilometres, the need weights, and the water-barrier flags. Assumed policy inputs are the open-site budget `p`, the coverage interpretation radii, the worst-case distance cap `D_max`, the load-concentration factor `tau`, the district-presence rule, and the closure scenarios.

```text
data/*.csv
    -> audited zones, sites, distances
    -> M0 and MILP solves
    -> SolveResult (status, objective, bound, gap, y, x)
    -> outputs/tables/*.csv
    -> outputs/figures/*.png
```

## Formulation

### Need weight

`Need_A` is the headline weight. Each component is first divided by its territory total, and the three shares are then mixed with fixed policy weights. The composite sums to 1.

$$
w_i^{A} = 0.50\,\tilde{L}_i + 0.30\,\tilde{E}_i + 0.20\,\tilde{P}_i
$$

`Need_B` is the low-income share, `Need_C` the elderly share, `Need_D` the deeper low-income share, and `Need_Pop` the population share. Alternative weights are a sensitivity test. They are re-solved at the same distance cap and cross-evaluated on every weight.

### Water barrier

Hong Kong Island zones assign only to Hong Kong Island halls. Islands zones assign only to Islands halls. Kowloon and New Territories mainland zones may assign across those two regions. A zone whose nearest compatible hall already exceeds a distance cap stays linked to that hall, so the cap does not delete its only feasible site.

### Decision variables

- \(y_j \in \{0,1\}\): open hall \(j\).
- \(x_{ij} \in \{0,1\}\): assign zone \(i\) to hall \(j\), created only for a geography-feasible pair.
- \(L \ge 0\): effective worst-case distance, used by the minimax models. A zone already at its structural minimum distance does not raise \(L\).

### Shared constraints

$$
\sum_j y_j = p
$$

$$
\sum_{j:\,(i,j)\ \text{feasible}} x_{ij} = 1 \quad \forall i
$$

$$
x_{ij} \le y_j
$$

When `tau` is finite, the policy load-concentration bound is

$$
\sum_i w_i x_{ij} \le \frac{\tau}{p}\, y_j \quad \forall j
$$

The headline uses \(p = 25\) and \(\tau = 1.6\), so one open hall can receive at most 6.4% of territory-wide `Need_A`. M3-Quota adds one open hall in every district, and it is solved only for \(p \ge 18\).

### Models

| Model | What it optimizes |
| --- | --- |
| M0 | Highest-need-first greedy. Compatible halls are preferred. A zone with no open compatible hall uses the nearest open hall and the violation is counted. |
| M1-Raw | Minimize need-weighted average distance over all zone–hall pairs. |
| M1-Geo | Same objective with the water barrier. This is the price-of-fairness reference. |
| M2 | Minimize \(L + 0.01 \times\) (need-weighted average distance), without the load cap. |
| M2-Load | The same effective minimax at \(\tau = 1.6\). |
| M3 | Need-weighted average distance, water barrier, effective \(D_{\max}\), and the load cap. |
| M3-Quota | M3 plus one open hall in each district. |

M1 minimizes

$$
\sum_{i,j} w_i d_{ij} x_{ij}
$$

M2 and M2-Load minimize

$$
L + 0.01 \sum_{i,j} w_i d_{ij} x_{ij}
$$

with \(\sum_j d_{ij} x_{ij} \le L\) on pairs that are not structural pins. The headline \(D_{\max}\) is the knee of the \(\tau = 1.6\) Pareto curve: the feasible point closest to the best need-weighted average distance and the smallest effective distance cap. Milestone 1 first records a provisional midpoint of the load-capped effective \(L_{\min}\) and the M1-Geo effective worst case, rounded to 0.1 km.

Coverage at 1.0, 1.5, and 2.0 km is reported. It is not an extra constraint.

### How to read the metrics

- **Efficiency:** need-weighted average assigned distance.
- **Equity:** price of fairness against M1-Geo, the weighted Gini of assigned distance, and the average distance of the highest-need fifth of zones. Harbour distortion compares a geography-aware objective with M1-Raw.
- **Effectiveness:** share of need served inside 1.0, 1.5, and 2.0 km, plus peak hall load and the coefficient of variation of load across open halls.

An infeasible grid point stays in the CSV with blank assignment metrics, and the sweep continues.

## SolverAdapter

`SolverAdapter` builds one PuLP model and solves it with the first backend that imports, falling through if that backend raises:

1. `coptpy`
2. `gurobipy`
3. PuLP with HiGHS (`PULP_CBC_CMD` only if HiGHS is absent)

Every call returns a `SolveResult`:

| Field | Meaning |
| --- | --- |
| `solver_package` | Package and version, for example `PuLP-HiGHS 1.15.1` |
| `status` | `OPTIMAL`, `FEASIBLE_AT_TIME_LIMIT`, or `INFEASIBLE` |
| `obj_value` | Primal objective |
| `best_bound` | Dual / best bound |
| `mip_gap_pct` | \(100 \times \lvert \text{obj} - \text{bound} \rvert / \max(10^{-10}, \lvert \text{obj} \rvert)\) |
| `runtime_sec` | Wall-clock seconds |
| `y_sol` | Open halls |
| `x_sol` | Zone-to-hall assignment |

The configured time limit is 120 seconds and the HiGHS relative MIP gap is `1e-6`. HiGHS thread count is the machine core count. M0 is labeled `heuristic-M0` and does not call the MILP backend.

On the reference run, `coptpy` was not installed and the size-limited Gurobi license rejected these models, so the adapter used PuLP with HiGHS 1.15.1. Installing `coptpy` or a full `gurobipy` license changes the selected backend without changing the formulation.

## Run

From this repository root:

```bash
git clone https://github.com/M-man2591/hk-nonprofit-food-optimization.git && cd hk-nonprofit-food-optimization
pip install -r requirements.txt
python main.py --milestone 1
python main.py --milestone 2
python -m unittest tests.test_data_prep
```

`python main.py --milestone 1` audits the three model CSVs, then solves the headline case (`p = 25`, `Need_A`):

- M0, M1-Raw, M1-Geo, uncapacitated M2, M2-Load at `tau = 1.6`, and provisional M3.
- Closed-form checks: `p = 1` on M1-Raw, and `p = 115` on M1-Geo.
- `outputs/tables/exp1_core_comparison.csv`, `outputs/tables/exp1_solver_diagnostics.csv`, `outputs/tables/validation_audit_log.csv`, and `outputs/figures/fig1_spatial_network_map.png`.

`python main.py --milestone 2` keeps that run, copies the provisional comparison to `outputs/tables/exp1_core_comparison_provisional.csv`, then:

- Sweeps `p` in `{10, 15, 20, 25, 30, 35, 40}` and recalibrates `D_max` at each budget. M3-Quota is added for `p >= 18`.
- Builds the Pareto frontier at `p = 25`: 12 effective `D_max` values on the `tau = 1.6` curve and 12 on the uncapped curve, then a tau sweep `{1.3, 1.4, 1.5, 1.6, 1.8, 2.0, inf}` at the knee.
- Refreshes M3, fig1, the headline comparison, and the parameter note at the knee `D_max`.
- Re-solves `Need_A`, `Need_B`, `Need_C`, `Need_D`, and `Need_Pop` at the knee.
- Drops halls whose names match `only.*room` and re-solves M1-Geo and M3. No hall id is hardcoded.
- Closes the three highest-load halls of a fixed open set, then closes 5 of 25 halls over 50 trials with seed `3010`, keeping one hall in each isolated macro-region when possible. A zone with no compatible survivor is left unserved.

Milestone 2 is a long run: each MILP carries the 120-second limit. `pyproj` is used only when a GeoJSON file is in longitude/latitude and must be checked against HK1980. Matplotlib uses the Agg backend so figures save without a display.

## Figures

Spatial comparison of M0, M1-Geo, and M3. Each panel reports average kilometres, peak load, and cross-water assignments.

![Spatial screening map](outputs/figures/fig1_spatial_network_map.png)

Left: need-weighted average distance against the effective distance cap, with and without the load cap. Right: the tau sweep at the knee. Optimal and time-limit incumbents use different markers.

![Pareto tradeoff](outputs/figures/fig2_pareto_tradeoff_curve.png)

Access distribution and open-hall load.

![Access and load](outputs/figures/fig3_access_distribution_comparison.png)

District change from M1-Geo to M3.

![District change](outputs/figures/fig4_district_winners_losers.png)

## Tables

| File | Contents |
| --- | --- |
| `outputs/cleaned_data/` | Audited zones, halls, distances, and the 18-district summary |
| `outputs/tables/exp1_core_comparison.csv` | Headline comparison at the knee `D_max` after milestone 2 |
| `outputs/tables/exp1_core_comparison_provisional.csv` | Headline comparison at the provisional midpoint |
| `outputs/tables/exp1_solver_diagnostics.csv` | Solver identity, status, objective, bound, gap, runtime |
| `outputs/tables/validation_audit_log.csv` | Audit lines, closed-form checks, feasibility checks |
| `outputs/tables/exp2_budget_sensitivity.csv` | Budget sweep, including M0 water-barrier fallback counts |
| `outputs/tables/exp3_pareto_frontier.csv` | Both effective-cap curves, the knee, and the tau sweep |
| `outputs/tables/exp4a_need_sensitivity.csv` | Need re-solves and cross-evaluation |
| `outputs/tables/exp4b_site_filter.csv` | Full hall set versus restricted-room exclusion |
| `outputs/tables/exp5_disruption_resilience.csv` | Baseline, targeted closures, trial summaries, and post-closure peak load |

## Data

| File | Rows | Role |
| --- | --- | --- |
| `data/demand_zones.csv` | 452 | Census counts and HK1980 coordinates |
| `data/candidate_sites.csv` | 115 | Candidate halls and HK1980 coordinates |
| `data/distance_matrix.csv` | 51,980 | Complete zone–hall Euclidean kilometres |
| `data/demand_zones.geojson` | 452 points | CRS check against the zone CSV |
| `data/candidate_sites.geojson` | 115 points | CRS check against the hall CSV |

Parameter values live in `src/config.py`.

Source attribution: Underlying demographic counts and community hall locations are derived from Hong Kong public data (2021 Population Census by DCCA, Census and Statistics Department; Community Halls and Community Centres list, Home Affairs Department).

## License

MIT. See [LICENSE](LICENSE).
