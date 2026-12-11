# Z3 scheduler (`z3_optimize.py`)

Schedules jobs over a 24-hour horizon with Z3. Each job has an arrival hour `A`, a latest start `L` and an hourly CPU profile `U`. The scheduler picks a start hour for every job so that each hour's load `u_t` stays at most 1.

It can:
- minimize **peak power**, **energy**, or a **weighted sum** of the two;
- just find **any feasible schedule** (SAT);
- enforce a **power cap** `P_t ≤ a` in every hour.

Benchmark results against Gurobi are in [RESULTS.md](RESULTS.md).

## Setup

```bash
pip install -r requirements.txt z3-solver
```

Run everything from the project folder, so that `collect_jobs.py` and the instance files are found.

The instances are in `job_subsets/`. There are 10 nested levels, from `level_01_n10.json` (10 jobs) to `level_10_n96.json` (96 jobs).

## Running from the shell

```bash
python z3_optimize.py INSTANCE --objective {peak,energy,weighted,sat} [options]
```

```bash
# full model (proves optimality on small instances)
python z3_optimize.py job_subsets/level_05_n50.json --objective peak --out result.json
python z3_optimize.py job_subsets/level_03_n30.json --objective energy --out result.json
python z3_optimize.py job_subsets/level_03_n30.json --objective weighted --out result.json

# SAT: is there any feasible schedule?
python z3_optimize.py job_subsets/level_10_n96.json --objective sat --out result.json

# power cap P_t <= 0.8 AND minimize by energy
python z3_optimize.py job_subsets/level_05_n50.json --objective energy --cap 0.8 --out result.json

# batched heuristic (large instances), save the schedule
python z3_optimize.py job_subsets/level_10_n96.json --objective energy --batched --batch-size 2 --out result.json
```

| Option | Default | Meaning |
|---|---|---|
| `--objective` | `peak` | `peak`, `energy`, `weighted` or `sat` |
| `--batched` | off | Use the batched heuristic (section 4) |
| `--batch-size N` | 7 for peak, 2 otherwise | Jobs per batch |
| `--search` | `bisection` for peak; `linear` for weighted and batched energy | How the next target is picked |
| `--w-p`, `--w-e` | 0.5, 0.5 | Weights for `--objective weighted` |
| `--cap A` | none | Power cap `P_t ≤ A` |
| `--cap-curve` | `piecewise` | Curve used to convert the cap (section 3) |
| `--timeout-ms` | 15000 full, 2000 batched | Time limit per solver check |
| `--seed` | Z3's default | Z3 random seed |
| `--out FILE` | none | Write the summary, the schedule (`start`: job id → start hour) and the hourly `u`/`P` to a JSON file. Works for every objective, full or batched, with or without a cap; nothing is written if no schedule is found. |
| `--quiet` | off | Hide solver progress messages |
| `--no-pb` | off | Use the real-arithmetic encoding instead of `QF_FD` (much slower) |
| `--no-simplify` | off | Don't pre-fix zero-slack jobs |
| `--demo` | off | Run a built-in 4-job example |

The command prints a summary: `p_max`, `u_max`, `E`, `weighted`, `optimal`, `time_s`, plus `lower_bound` and `upper_bound` when a full-model bisection run (`--search bisection`) times out before converging, showing the proven range the optimum lies in. 

If Z3 proves that no schedule exists (for example, the cap is too tight), it prints `UNSAT` and `time_s` and exits with code 0. If it times out before finding any schedule, it prints `no schedule found` and exits with code 1.

To run every level in a loop:

```bash
#!/bin/sh
for f in job_subsets/level_*.json; do
  echo "== $f"
  python z3_optimize.py "$f" --objective energy --batched --batch-size 2 --seed 1 --quiet
done
```