# Multi-period behavioral portfolio selection with transaction costs

Code for the paper

> Chi Seng Pun (2026). *Multi-period behavioral portfolio selection with transaction costs:
> Well-posedness and policy structure.* Working paper.

The scripts compute every number, table and figure of the paper and of its online supplement (Sections
S1–S3). Result numbers below (Theorem 3.10, Table 2, ...) refer to the paper.

## Requirements

Python 3.12 with numpy, scipy and matplotlib (`pip install -r requirements.txt`; tested with numpy 2.5.5,
scipy 1.18.1, matplotlib 3.11.2). Every script runs on one core (`sensitivity_fine_nodes.py` can use several); set `OMP_NUM_THREADS=1`,
`MKL_NUM_THREADS=1` and `OPENBLAS_NUM_THREADS=1`. Run times below are for one core of a desktop PC.

Run the scripts from this folder. They write to `output/` (problem with borrowing) and
`output_longonly/` (long-only problem). Both folders already hold the results reported in the paper
(CSV files and figures), so most checks can be read without rerunning anything. The arrays of the
long-only solver (`output_longonly/*.npz`, about 530 MB) are not included: rerun `bps_longonly.py` (below)
before the scripts that read them.

## Which script produces what

| In the paper | Script | Output |
|---|---|---|
| Table 1 (critical costs, base case); Section 3.4 | `check_return_nodes.py` (c*, 2001 angles and 6000 return nodes); `sensitivity.py --scenario base` and `summarize_sensitivity.py` (c_bh and c_even) | `output/sensitivity/return_nodes_check.csv`, `summary.csv` |
| Figure 1 (well-posed horizon against the cost) | `wellposed_horizon.py` (after `frictionless_comparison.py`) | `output/fig_wellposed_horizon.pdf` (and `.png`) |
| Table 2, Section 3.5, Figure S1 (other frequencies and preferences) | `sensitivity.py` (all scenarios), `summarize_sensitivity.py` (c_bh, c_even and c* with 400 return nodes); `sensitivity_fine_nodes.py` (c* with 6000 return nodes, the values reported); `summarize_sensitivity.py` again for Figure S1 | `output/sensitivity/summary.csv`, `summary_nq6000.csv` |
| Section 3.5 (26 and 52 periods a year) | `sensitivity.py --scenario biweekly` / `weekly`, then `sensitivity_fine_nodes.py` | `output/sensitivity/biweekly_k26-26.csv`, `weekly_k52-52*.csv`, `summary_nq6000.csv` |
| Corollary 3.12, Remark 3.13, Supplement S1 (comparison bound) | `frictionless_comparison.py` | `output/frictionless_*.csv` |
| Section 3.6 (long horizons, up to 416 trading dates a year, the bound of Theorem 3.15) | `long_horizons.py horizon / frequency / bound` | `output/long_horizons/` |
| Table S1 (return nodes) | `check_return_nodes.py` | `output/sensitivity/return_nodes_check.csv` |
| Remark 4.9 (base-case ratios and angles); checks in Section 4.5 and Supplement S2 | `c2_checks.py refine / nonsp / robust` | screen |
| Remark 4.14 and Example 4.15 (last-period targets) | `last_period_targets.py` | screen |
| Section 4.5 (one-period counts over 576 parameter sets) | `c2_unimodality.py` | `output/c2/unimodality.csv` |
| Table 3, Table S2, Section 4.5 (regions over several periods) | `c2_regions_quad.py` | `output/c2/quad_breakpoints/regions_quad.csv`, `regions_quad_detail.csv`, `compare.txt` |
| Section 4.5 and Supplement S2 (3000 return nodes, for comparison) | `c2_regions.py` | `output/c2/regions.csv`, `output/c2/regions_detail.csv` |
| Figure 2 (trade regions) | `c2_figure.py` | `output/c2/fig_regions.pdf` (and `.png`) |
| Proposition 4.16 and Remark A.5 (numerical checks) | `c2_lognormal_check.py` | screen |
| Section 5, Figure 3, Table 4 (long-only) | `bps_longonly.py`, `analyze_longonly.py`, `longonly_check.py` | `output_longonly/` |
| Supplement S3 (long-only accuracy, the jump at 0.5%) | `longonly_refine_compare.py`, `check_convergence.py` | `output_longonly/refined_*/compare_log.txt` |
| Section 5, Supplement S3 and Table S3 (long-only, loss aversion 3 and quarterly periods) | `bps_longonly.py` (options below), `longonly_robustness.py` | `output_longonly/robust_*/robustness_summary.csv` |

## Solver for the problem with borrowing

- `bps_tc_prototype.py`: value iteration on a grid of angles, using the degree-θ homogeneity of the value
  function (Lemma 2.2). Its function `solve` is used by the scripts below. Run on its own with
  `--T 2 --cost 0 0.01`; it writes `output/summary_T{T}.json` (trade intervals at each date, and `CB`, the
  well-posedness test value C_t(ψ_B), which must be at most 0) and `.npz` arrays. Without costs it checks
  itself against the frictionless recursion (as in Shi, Cui and Li, 2015, without short selling).

## Well-posedness (Section 3)

- `wellposed_horizon.py`: for costs α = β = δ from 0 to 5% in steps of 0.25%, the exact well-posed horizon
  (recursion of Theorem 3.1 on C_t(ψ_B), 2001 angles, up to 6 periods) and the buy-and-hold bound
  b^(k) ≤ λ of Proposition 3.6. Writes `output/wellposed_horizon.csv`, `output/critical_cost.csv` (critical
  costs on the 0.25% grid; the values reported in the paper are found by bisection, see below)
  and `output/fig_wellposed_horizon.pdf` and `.png` (Figure 1) in about 2 minutes; when
  `output/frictionless_comparison.csv` exists the figure also shows the sufficient bound of Theorem 3.10.
  `--confirm 0.005` rechecks one cost on 4001 and 8001 angles; `--plot_only` redraws from the CSVs.
- `frictionless_comparison.py`: the sufficient condition of Theorem 3.10 (comparison with a frictionless
  market at deterministic marks inside the bid-ask band; a scalar recursion for the induced loss
  aversion). For α = β = δ = c and k = 1..6 it finds c_even(k), the smallest cost that passes with evenly
  spread marks (20,000 quantiles), and the explicit bound of Corollary 3.12(ii); probes uneven marks for
  k = 2, 3; and checks V ≤ Φ(y + a z) against `bps_tc_prototype.solve` at five (k, c) pairs. About
  3.5 minutes. Results: c_even = 0, 0.85, 2.79, 4.90, 7.10, 9.37%; uneven marks gain under 0.01 points;
  smallest value-check gap −3e−15.
- `sensitivity.py`: critical costs for the scenarios `base`, `quarterly`, `monthly`, `lam1.5`, `lam3.0`,
  `theta0.6`, `theta0.75` (annual r = 1.02, E[rR] = 1.07 and σ = 0.18, converted to the period). For each
  horizon k it computes c_bh (Proposition 3.6), c_even (Theorem 3.10) and the exact c* by bisection in
  [c_bh, c_even] with the angle-grid solver (bisection is valid by Proposition 3.8). Run one scenario and a
  few horizons per job, for example `--scenario monthly --kmin 9 --kmax 11` (1.5-4 minutes per horizon).
  Writes `output/sensitivity/{scenario}_k{a}-{b}.csv` after every k (with `_psi{n}` appended when
  `--n_psi` is not 2001). The scenarios `biweekly` and `weekly` (26 and 52 periods a year) are run only
  for one year, `--kmin 26 --kmax 26` and `--kmin 52 --kmax 52` (about 2.5 and 5 minutes; 14 minutes
  with `--n_psi 4001`): one-year c* = 0.428% (biweekly), 0.476% (weekly), 0.477% (weekly, 4001 angles);
  these runs are not in summary.csv.
- `summarize_sensitivity.py`: merges those files into `output/sensitivity/summary.csv` and draws
  `output/sensitivity/fig_sensitivity.png` (Figure S1, with the 6000-node values of c* when
  `summary_nq6000.csv` exists). Results with 400 return nodes: one-year c* = 0 (annual), 0.074%
  (quarterly), 0.338% (monthly); base c* = 0, 0.648, 1.946, 3.397, 4.956, 6.592% for k = 1..6;
  c_bh ≤ c* ≤ c_even in all 50 cases.
- `check_return_nodes.py`: recomputes the base-case c*(k) on (angles, return nodes) = (2001, 400),
  (2001, 3000), (2001, 6000) and (4001, 6000) (Table S1). The column (2001, 6000) gives c* in Table 1:
  0, 0.650, 1.947, 3.399, 4.959, 6.596%. The largest change from 400 nodes is 0.005 percentage points.
- `sensitivity_fine_nodes.py`: repeats the bisection for c* with 6000 return nodes in every case of
  `summary.csv` and for one year of biweekly and weekly trading, starting from the 400-node values. Writes
  `output/sensitivity/summary_nq6000.csv` (Table 2 and Section 3.5) in about 13 minutes with 4 processes
  (`--workers 4`). The largest change is 0.009 percentage points (λ = 1.5, six periods); one-year c* =
  0.427% (biweekly) and 0.476% (weekly).
- `long_horizons.py`: the numbers of Section 3.6, in the base case. Its solver is the recursion of Theorem 3.1 with
  the best trades found by running maxima along the lines of trade, so that one date takes one pass over the
  grid of angles. `horizon` gives c_bh and c* for 2 to 60 years; `frequency` gives the one-year c* for 4 to
  416 trading dates on three grids; `bound` gives c_bar(τ) of Theorem 3.15; `check` recomputes Table 1
  (0.65, 1.95, 3.40, 4.96, 6.60%). Writes `output/long_horizons/base_case_horizons.csv`,
  `one_year_frequency.csv` and `c_bar.csv`; `frequency` takes the longest, about an hour.

## Policy structure (Section 4)

- `last_period_targets.py` (about a minute): the last-period target ratios of Remark 4.14 (base case with
  δ = β, and with free liquidation δ = 0), the two-point example of Remark 4.14, and Example 4.15.
- `c2_unimodality.py`: one period to go. Counts the local maxima of the four ray functions
  κ ↦ E U(±1 + κ q), q = q_a or q_b, for lognormal returns, by Gauss-Legendre quadrature split at the kink,
  over 576 parameter sets. Writes `output/c2/unimodality.csv` in about 2.5 minutes. In all 147 well-posed
  sets with E q_a > 0 and E U(q_b) < 0 the four functions are single-peaked; the 128 failures are of the
  two shapes behind the interior buy arcs and the detached sell arcs of Remark 4.11 (explained in Remark 4.17).
- `c2_regions_quad.py`: several periods (Table 3). For five scenarios and six costs up to 6 periods it
  solves the problem on 3001 angles (plus ψ_S, ψ_B, ψ_0) with the expectation over the lognormal return
  computed by Gauss-Legendre quadrature in the normal variable, split where the next state crosses a kink
  of V_{t+1} (its zero angle and the region boundaries of the next date), with the cusp of V_{t+1} kept in
  the interpolation between angles. It reads off the regions, evaluates the four ray functions by the same
  quadrature, and compares the solver's policy with the exact rule of Proposition 4.1 (running maxima of
  the four functions) and with the four-ratio rule of Theorem 4.6. Writes
  `output/c2/quad_breakpoints/regions_quad.csv`, `regions_quad_detail.csv` and `compare.txt` (case by case
  against `c2_regions.py`) in about 5 minutes. The exact rule matches in all 117 cases up to two grid
  cells; SP_t holds in 89 of the 96 cases of the first four scenarios and in 9 of the 21 with θ = 0.6;
  the four-ratio rule matches in 91 and 11. `--test` checks the number of quadrature nodes (24 against
  48 per half-piece: C_t changes by at most 6e-8 of its maximum) and the one-period ray functions
  against `c2_unimodality.py` (5e-9). Imports `c2_regions.py`, `c2_unimodality.py` and
  `bps_tc_prototype.py`.
- `c2_regions.py`: the same with 3000 equiprobable return nodes (`bps_tc_prototype.solve`, about
  2.5 minutes; `output/c2/regions.csv`, `regions_detail.csv`). The regions are the same up to three grid
  cells, except three cases with θ = 0.6 and k = 1 in which the sell arc splits, but the kinks of the
  discrete law add small spurious local maxima to the ray functions (Supplement S2).
  With 400 return nodes they also create spurious bands.
- `c2_figure.py`: draws `output/c2/fig_regions.pdf` and `.png` (Figure 2) with the solver of
  `c2_regions_quad.py`, in about 10 seconds.
- `c2_checks.py refine|nonsp|robust` (about 2 minutes in all; prints to the screen). `refine` gives the
  base-case target ratios 3.33 / 4.95 / 14.41 / 6.85 and the angles of Remark 4.9. `nonsp` shows, for the
  3000-node solver, where the extra maxima lie in the cases without single-peakedness in which the four
  ratios still match (with `c2_regions_quad.py` only two such cases remain). `robust` shows that the sign of
  C_t(ψ_S) ≈ −1e-4 for quarterly periods with k = 5 is the same with 6000 return nodes (and with the
  quadrature of `c2_regions_quad.py`).
- `c2_lognormal_check.py` (about 30 seconds): checks the Gaussian representation of the weighted mean S̄(b)
  (Remark A.5) used in the proof of Proposition 4.16, the sign patterns of Step 4 of that proof for
  60 random parameter sets, and the quasi-concavity of the ray functions whenever m ≤ E S and
  E U(S − m) ≤ 0.

## Long-only investors (Section 5 and Supplement S3)

- `bps_longonly.py`: value iteration on the unit square (ω, π), with ω = 1/(1+w), w = wealth relative to
  the discounted reference point, and π = stock share. Homogeneity in (cash, stock, B) keeps the value
  bounded there, and every trade target is a grid point, so trading needs only one-dimensional
  interpolation. Default grid: 1,101 ω points (dense on [0.25, 0.75], that is w in [1/3, 3]), 201 π points,
  400 return nodes.
  - `--selftest` (about 100 s): without costs φ does not depend on π and values and policies match an
    independent one-dimensional solver; the last-period policy matches the frictionless targets; ω = 0 gives the power-utility value. Writes `output_longonly/selftest.json`.
  - `--T 4` (about 140 s per cost) writes `output_longonly/LO_T4_cost{c}.npz` for the default costs
    `--cost 0 0.005 0.01 0.02`, the ones used in the paper.
  - Grid options: `--nq` return nodes, `--n_base` uniform ω points on [0, 1], `--n_dense` extra ω points on
    [0.25, 0.75], `--n_pi` π points, `--out` output folder. The refined run in
    `output_longonly/refined_nq2000/` used `--nq 2000 --n_base 401 --n_dense 2001` (about 1,300 s per
    cost); `output_longonly/refined_npi401/` used `--n_pi 401` (about 165 s per cost).
- `analyze_longonly.py`: reads every `LO_T4_cost*.npz` and writes `regions.csv` (trade intervals in π at
  chosen wealth levels), `summary.csv` and `fig_longonly_regions.pdf` and `.png` (Figure 3).
- `longonly_check.py` (a few seconds): the last-period targets of the model with borrowing by quadrature,
  the identity (1−β)·(sell target) = frictionless target when δ = β (Remark 4.14), a check of
  Proposition 5.3 (last period: the borrowing policy capped at zero cash) against
  `output_longonly/regions.csv` (27 of 8,442 grid points differ, all within two π-steps of a predicted
  boundary), and Table 4 from `LO_T4_cost*.npz`.
- `longonly_refine_compare.py` (under a minute): compares the default and refined solutions at their
  common grid points (Supplement S3). Actions agree at
  more than 99.9% of the points with 0.5 < w < 2 for every cost and horizon; there are no sales with two
  or more periods to go in either run; at 0.5% cost with two periods to go the target share drops from
  0.51 to 0.05 at w ≈ 1.006. `--fine refined_npi401` compares with the 401-point π grid instead.
- `check_convergence.py`: compares the 1% runs on the 201- and 401-point π grids (the second from
  `bps_longonly.py --T 2 --cost 0.01 --n_pi 401 --out output_longonly/conv_npi401`).
- `longonly_robustness.py` (a few seconds per run; `--detail` adds the trade intervals at chosen wealth
  levels with one and two periods to go): for each run folder and every number of periods to go, the wealth
  levels at which some state sells and the Table 4 wealth range (Supplement S3, Table S3). The runs, with
  the default grids:
  - `robust_lam3_T8`: `bps_longonly.py --T 8 --lam 3.0 --out output_longonly/robust_lam3_T8` (about 2.5
    minutes per cost);
  - `robust_quarterly_T16`: `bps_longonly.py --T 16 --r 1.0049629 --Ep 1.0170585 --sigma 0.09 --out
    output_longonly/robust_quarterly_T16` (quarterly periods with the base-case annual moments; about 4
    minutes per cost);
  - `robust_lam3` and `robust_quarterly`: the same with `--T 4`; their policies equal those of the longer
    runs in the last four periods.

## License

MIT; see `LICENSE`.
