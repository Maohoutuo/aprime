# Fixed-budget boundary for overlapping-quota greedy (direction A)

For every exact-feasible instance, the budget is set to the exact minimum-cost OPT. If greedy cost exceeds OPT, greedy calls a budget-feasible instance infeasible: a fixed-budget false negative.

| n | groups | overlap | instances | exact feasible | false negatives | false-negative rate | ratio mean | ratio max | bound violations |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 14 | 4 | 0.45 | 300 | 300 | 53 | 17.67% | 1.0530 | 1.6667 | 0 |
| 12 | 6 | 0.35 | 400 | 389 | 140 | 35.99% | 1.0668 | 1.5714 | 0 |
| 18 | 8 | 0.25 | 250 | 239 | 104 | 43.51% | 1.0757 | 1.4667 | 0 |
| **all** | — | — | 950 | 928 | 297 | 32.00% | 1.0646 | 1.6667 | 0 |

## Conclusion

* An exact-feasible instance with greedy cost > OPT proves greedy is an approximate solver, not a complete fixed-budget feasibility checker.
* Bound violations = 0 is required for the implementation to respect the `1+ln(Q)` submodular set-cover bound on these instances.
* Backend should use exact/MILP for feasibility, and greedy only as a constructive scheme or an approximate-cost heuristic.
