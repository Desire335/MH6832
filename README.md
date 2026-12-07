# MH6832 assignment: reproducible experiments

## Setup
Python 3.11 or newer, NumPy and ReportLab are required. From this directory run:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5 reportlab==4.4.9
```

Then run any task independently from this directory:

```sh
python task1_value_iteration.py
python task2_policy_iteration.py
python task3_monte_carlo.py
```

Task 1 prints the stopping sweep, value, portfolio and residual and writes `value_iteration.pdf` (Figure 1). Task 2 prints policy rounds and values, writing `policy_iteration.pdf` (Figure 2); its printed policies give Table 1. Task 3 trains exploring-starts and two on-policy epsilon-greedy algorithms, prints checkpoint gaps, policies and test outcomes, and writes `exploration_sensitivity.pdf` (Figure 3). It also runs Task 2 to obtain the benchmark and rewrites Figure 2. The two exit-test lines give Table 2. Report figures were produced with Python 3.11 and fixed seeds; small floating-point differences across systems are possible. No input data or internet connection is needed after dependencies are installed.

The ten independent stock returns have r+=0.5, r-=-0.5 and distinct up probabilities (0.55, 0.51, 0.52, 0.53, 0.54, 0.56, 0.57, 0.58, 0.59, 0.60). Portfolios hold only stock 1, so the exact transition calculation analytically marginalizes the other nine stocks, and simulation samples only the return that can affect wealth. Utility is computed before projection; an exit earns its last reward. The grid is {10,...,15}, x0=13, H=16, alpha=0.05 and gamma=0.9; the two portfolios invest $2 or $4 in stock 1. Cash earns zero.

Policy evaluation solves a linear system; tie retention tolerance is 1e-12. MC uses sample means of first-visit discounted returns, updates after complete episodes, picks the lower investment on exact Q ties, and leaves unvisited states unchanged. Exploring starts draws uniformly from all 12 state-action pairs; each epsilon run starts at 13. Training seeds are 101, 202 and 303, with 50,000 episodes each; independent exit tests use seeds 404 and 505 and 10,000 episodes per policy. Figure 3 uses exact evaluation of each frozen behavior policy including its epsilon exploration. Results are computed, not read from the report.

The supplied report source is in `report/`. To compile it, copy the three generated PDFs into that directory, then run `pdflatex main.tex` twice. Before submitting, replace the identity line with your own details and review the disclosure statement. Create your own GitHub repository, upload these files, and verify its visibility to your instructor.
