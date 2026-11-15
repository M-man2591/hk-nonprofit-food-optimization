# Methodology and formulation specification

**Author: Melvin Man | Role: Optimization Modeling, Experimental Design & Pipeline Lead**

This note records the specifications I set for the Hong Kong pop-up pantry screening model. Halls are strategic screening candidates. Census fields are proxies for need. They are not observed food insecurity, meals, or kilograms.

## 1. Sets

| Symbol | Definition |
| --- | --- |
| \(I\) | 452 demand zones, one 2021 District Council Constituency Area each, indexed by \(i\) |
| \(J\) | 115 candidate Home Affairs Department community halls and centres, indexed by \(j\) |
| \(K\) | 18 District Council districts, indexed by \(k\), with \(J_k \subseteq J\) the halls in district \(k\) |
| \(R\) | Four macro-regions: Hong Kong Island, Kowloon, New Territories mainland, Islands |

## 2. Input classification

| Input | Class | Definition |
| --- | --- | --- |
| Census counts | Observed | `population`, `elderly_population`, `lone_parent_households`, `dhi_1`, `dhi_2`, `dhi_3` from the 2021 Population Census by DCCA |
| Coordinates | Observed | HK1980 Grid easting and northing of the zone representative point and the geocoded hall |
| Euclidean distance | Derived | \(d_{ij} = \sqrt{(X_i-X_j)^2+(Y_i-Y_j)^2}/1000\), in kilometres |
| Low-income households | Derived | \(\mathrm{LIH}_i = \mathrm{dhi\_1}_i + \mathrm{dhi\_2}_i + \mathrm{dhi\_3}_i\), households below HK$20,000 a month |
| Need weights | Derived | \(w_i\) below. Each vector sums to 1 |
| Water-barrier flag | Derived | \(a_{ij} \in \{0,1\}\) from the macro-region rule |
| Structural minimum | Derived | \(d_i^{\min} = \min_{j: a_{ij}=1} d_{ij}\) |
| Open-site budget \(p\) | Assumed | Headline \(p = 25\). Sensitivity uses \(\{10,15,20,25,30,35,40\}\) |
| Load factor \(\tau\) | Assumed | Headline \(\tau = 1.6\) |
| Distance cap \(D_{\max}\) | Assumed | Calibrated from the effective worst-case, then replaced by the knee |
| District quota | Assumed | Optional, and only when \(p \ge 18\) |
| Closures | Assumed | Policy unavailability. Not observed NGO or rainfall failure rates |

### Data-use guardrails

- Do not claim the model optimises meals, kilograms, storage volume, refrigeration, or staff rosters.
- Call the load cap a policy concentration bound on the share of derived need, not a measured building capacity.
- Call closures policy scenarios, not estimated black-rainstorm or NGO failure rates.
- Straight-line distance is not walking time, road time, or a public-transport trip.
- A selected hall still needs field checks for availability, food safety, storage, and staffing.

## 3. Need weights

Each component is divided by its territory total before the weights are mixed, so a large count and a small count are on the same scale. The headline composite then sums to 1, and the p-median objective is a need-weighted average distance in kilometres.

Let \(\mathrm{ELD}_i\) be population aged 65 or over and \(\mathrm{LPH}_i\) lone-parent households.

**Need_A, headline composite.** Financial hardship is half the index, mobility limitation is 30 percent, and caregiving time is 20 percent.

\[
w_i^{(A)} = 0.50 \frac{\mathrm{LIH}_i}{\sum_m \mathrm{LIH}_m} + 0.30 \frac{\mathrm{ELD}_i}{\sum_m \mathrm{ELD}_m} + 0.20 \frac{\mathrm{LPH}_i}{\sum_m \mathrm{LPH}_m}
\]

**Need_B, low-income share.**

\[
w_i^{(B)} = \frac{\mathrm{LIH}_i}{\sum_m \mathrm{LIH}_m}
\]

**Need_C, elderly share.**

\[
w_i^{(C)} = \frac{\mathrm{ELD}_i}{\sum_m \mathrm{ELD}_m}
\]

**Need_D, deeper income hardship.** Households below HK$10,000 a month, the first two census bands only.

\[
w_i^{(D)} = \frac{\mathrm{dhi\_1}_i + \mathrm{dhi\_2}_i}{\sum_m (\mathrm{dhi\_1}_m + \mathrm{dhi\_2}_m)}
\]

**Need_Pop, population share.** A reference, not a vulnerability index.

\[
w_i^{(\mathrm{Pop})} = \frac{\mathrm{population}_i}{\sum_m \mathrm{population}_m}
\]

## 4. Water barrier, decisions, effective cap, and load bound

### Compatibility \(a_{ij}\)

Hong Kong Island zones may use only Hong Kong Island halls. Islands zones may use only Islands halls. Kowloon and New Territories mainland form one landmass and may be assigned across that landmass.

\[
a_{ij} =
\begin{cases}
1 & \text{if } i \text{ and } j \text{ are both on Hong Kong Island} \\
1 & \text{if } i \text{ and } j \text{ are both in Islands} \\
1 & \text{if both are in Kowloon or New Territories mainland} \\
0 & \text{otherwise}
\end{cases}
\]

The straight-line distance would otherwise treat Victoria Harbour as land.

### Decisions

\[
y_j \in \{0,1\}
\]

equals 1 when hall \(j\) is opened.

\[
x_{ij} \in \{0,1\}
\]

equals 1 when zone \(i\) is assigned to hall \(j\). Each zone is single-sourced: it is assigned to exactly one open hall. Variables are built only for pairs that survive the active geography and distance filters.

### Effective worst-case cap

Zone T09, Islands — Lamma and Po Toi, has nearest compatible hall S047, Cheung Chau Community Hall, at 24.73 km. That distance is structural. No geography-feasible assignment can serve T09 more closely, so a raw minimax of \(d_{ij}\) cannot fall below 24.73 km and the distance frontier collapses.

The implemented rule keeps a pair only when

\[
d_{ij} \le \max(D_{\max},\, d_i^{\min} + 10^{-6}).
\]

A zone whose nearest compatible hall already exceeds the cap stays pinned to that hall. Zones that can be served inside the cap must be served inside it. In the minimax models the same idea is one linear row per zone. Pins are omitted from the sum:

\[
\sum_{j:\, d_{ij} > d_i^{\min} + 10^{-6}} d_{ij}\, x_{ij} \le L.
\]

\(L\) is then the worst avoidable assigned distance. T09 does not raise \(L\).

### Policy load-concentration bound

At the headline, \(\tau = 1.6\) and \(p = 25\), so no open hall may carry more than \(1.6/25 = 6.4\%\) of territory-wide need.

\[
\sum_{i \in I} w_i x_{ij} \le \frac{\tau}{p} y_j \qquad \forall j \in J.
\]

This is a policy bound on derived need, not a measured hall capacity. The heaviest zone is well below 6.4 percent of Need_A, so the bound does not require splitting a zone.

## 5. Models

Shared constraints, written once:

\[
\sum_{j \in J} y_j = p, \qquad \sum_{j} x_{ij} = 1 \ \forall i, \qquad x_{ij} \le y_j, \qquad x_{ij}, y_j \in \{0,1\}.
\]

### M0, highest-need-first greedy

Sort zones by descending \(w_i\). For each zone, open its nearest compatible hall until \(p\) halls are open. If the open set still has room, keep filling from the nearest unused compatible hall. Then assign every zone to the nearest open compatible hall. If that zone's macro-region has no open compatible hall, assign the nearest open hall overall and count a water-barrier violation. M0 is a heuristic. It is not a MILP.

### M1-Raw, unconstrained p-median

\[
\min \sum_{i \in I} \sum_{j \in J} w_i d_{ij} x_{ij}
\]

subject to the shared constraints on every Euclidean pair, with no water barrier. This is the harbour-distortion benchmark, not the fairness reference.

### M1-Geo, geography-aware p-median

The same objective and shared constraints, with \(x_{ij} = 0\) whenever \(a_{ij} = 0\). Price of fairness uses this objective as the reference.

### M2, uncapacitated effective minimax

\[
\min \ L + 0.01 \sum_{i \in I} \sum_{j} w_i d_{ij} x_{ij}
\]

subject to the M1-Geo constraints and the effective minimax row above. The secondary weight 0.01 breaks ties toward shorter average trips. It is large enough to sit outside a \(10^{-6}\) relative MIP gap and small enough not to trade a worse \(L\) for a slightly shorter average. HiGHS is run at relative gap \(10^{-6}\) with multiple threads.

### M2-Load, load-capped effective minimax

M2 plus the policy load bound at \(\tau = 1.6\). Its effective \(L\) is \(L_{\min}\) for the load-capped frontier. If the solve stops at the time limit, that \(L\) is the effective worst case of the incumbent, an upper bound, not a proven minimum.

### M3, equitable load-balanced p-median

\[
\min \sum_{i \in I} \sum_{j} w_i d_{ij} x_{ij}
\]

subject to the M1-Geo constraints, the effective distance filter \(\max(D_{\max}, d_i^{\min}+10^{-6})\), and the load bound at the stated \(\tau\).

### M3-Quota

M3 plus one open hall in every district:

\[
\sum_{j \in J_k} y_j \ge 1 \qquad \forall k \in K.
\]

Used only when \(p \ge 18\). At the headline \(p = 25\) it is a comparison variant, not a change to the definition of M3.

## 6. Metrics

For an assignment \(i \mapsto j(i)\) with distance \(d_i = d_{i,j(i)}\):

| Metric | Formula |
| --- | --- |
| Need-weighted average km | \(\sum_i w_i d_i\) |
| Unweighted average km | \(\frac{1}{\lvert I \rvert} \sum_i d_i\) |
| Price of fairness | \(100 \times (Z - Z_{\mathrm{M1\text{-}Geo}}) / Z_{\mathrm{M1\text{-}Geo}}\). M1-Raw is harbour distortion, not this reference |
| Coverage at radius \(R\) | \(100 \times \sum_{i: d_i \le R} w_i\) for \(R \in \{1.0, 1.5, 2.0\}\) km |
| Peak load | \(100 \times \max_{j: y_j=1} \sum_{i: j(i)=j} w_i\) |
| Load CV | Coefficient of variation of open-hall need shares |
| Worst and 95th percentile km | \(\max_i d_i\) and the need-weighted 95th percentile of \(d_i\) |
| Weighted Gini | Need-weighted Gini of assigned distances |
| Top-20% vulnerable average | Mean assigned distance among the zones with the highest 20 percent of \(w_i\) |
| Effective worst case | Smallest \(L\) such that every assigned distance satisfies the pin rule |
| Post-closure peak load | After a policy closure and reassignment, the largest surviving hall's share of territory-wide need |

## 7. Experiments

**Experiment 1.** At \(p = 25\) and Need_A, compare M0, M1-Raw, M1-Geo, M2, M2-Load, and M3. Provisional \(D_{\max}\) is the midpoint of load-capped \(L_{\min}\) and the M1-Geo effective worst case, rounded up to 0.1 km so it is not below \(L_{\min}\). Milestone 2 replaces it with the knee.

**Experiment 2.** Repeat M0, M1-Geo, M2, M2-Load, and M3 for \(p \in \{10,15,20,25,30,35,40\}\), recalibrating \(D_{\max}\) at each budget. Add M3-Quota for \(p \ge 18\). Coverage radii are metrics, not extra constraints.

**Experiment 3.** At \(p = 25\), sweep 12 effective \(D_{\max}\) values from the load-capped \(L_{\min}\) to the M1-Geo effective \(L_{\max}\) at \(\tau = 1.6\), and 12 values from the uncapacitated M2 effective \(L\) to the same \(L_{\max}\) with no load cap. The knee is the feasible \(\tau = 1.6\) point closest, in normalised Euclidean distance, to the best average distance and the smallest \(D_{\max}\). A tau sweep \(\{1.3, 1.4, 1.5, 1.6, 1.8, 2.0, \infty\}\) is solved at that knee. Infeasible grid points are recorded and the sweep continues.

**Experiment 4.** Re-solve M3 at the knee under Need_A, Need_B, Need_C, Need_D, and Need_Pop, and cross-evaluate each assignment on every weight. Separately, drop halls whose names match `only` followed by `room`, and re-solve M1-Geo and M3. No hall id is hardcoded.

**Experiment 5.** Fix the open sets. Scenario 5a closes the three highest-load halls and reassigns zones to the nearest surviving compatible hall. Scenario 5b closes 5 of 25 halls over 50 trials with seed 3010, keeping one hall in each isolated macro-region when possible. A zone with no compatible survivor is unserved. It is not sent across the water barrier. Each row records average kilometres, unserved zones, and `post_closure_peak_load_pct`.

## 8. Solver record

The course solver is COPT. On the machine that produced the published run, COPT was not installed and the installed Gurobi licence rejected a model of this size. The recorded solves use PuLP with HiGHS 1.15.1, relative MIP gap \(10^{-6}\), and multiple threads. Status is `OPTIMAL`, `FEASIBLE_AT_TIME_LIMIT`, or `INFEASIBLE`. The validation log for the published run has 483 pass lines.

Closed-form checks: at \(p = 1\), M1-Raw must match an independent minimum over halls of \(\sum_i w_i d_{ij}\). At \(p = 115\), M1-Geo must match \(\sum_i w_i \min_{j: a_{ij}=1} d_{ij}\).
