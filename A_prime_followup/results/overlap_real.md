# Real-trajectory-derived overlapping groups experiment (direction A)

Participant trajectories come from T-Drive; preferences are synthetic. Overlap labels are capability tier × spatial east/west, one unit lower bound per group. Budget is set to exact MILP OPT to check greedy budget false negatives.

| valid instances | greedy budget false negatives | false-negative rate | greedy/OPT mean | greedy/OPT max |
|---:|---:|---:|---:|---:|
| 10 | 0 | 0.0 | 1.0 | 1.0 |

## Scope limitation

* Real part: GPS trajectories from T-Drive. Satisfaction/preferences are synthetic.
* Spatial east/west split is a geometric partition of candidate cells, not a social or administrative group.
* Results apply to this trajectory dataset and this grouping definition only; they do not generalize to real preference fairness.
