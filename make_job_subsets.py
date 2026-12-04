"""Build 10 nested job instances of increasing size from jobs.json, for benchmarking.

Level 1 is exactly jobs_small.json. Each later level adds the next jobs from jobs.json
(in file order, the order collect_jobs.py picked them), so every level contains the one
before it. Jobs that use more than the whole machine in some hour (max U > 1) are
skipped, since they make every instance infeasible under u_t <= 1.

Output: job_subsets/level_XX_nYY.json, in the same {"jobs": {id: {"A", "L", "U"}}}
format as collect_jobs.py, so collect_jobs.load_instance / Optimize.from_instance read them.
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "job_subsets"
SIZES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 96]
H = 24


def main():
    big = json.loads((ROOT / "jobs.json").read_text())["jobs"]
    small = json.loads((ROOT / "jobs_small.json").read_text())["jobs"]

    # jobs_small's jobs first (its own A/L/U), then the rest of jobs.json in order
    pool = dict(small)
    for cid, job in big.items():
        if cid not in pool and max(job["U"]) <= 1:
            pool[cid] = job
    ids = list(pool)
    if SIZES[-1] > len(ids):
        raise ValueError(f"only {len(ids)} usable jobs, but largest level asks for {SIZES[-1]}")

    OUT_DIR.mkdir(exist_ok=True)
    print(f"{'level':>5} {'jobs':>5} {'movable':>8} {'start opts':>11} {'schedules':>10} {'trace peak u':>13}  file")
    for level, n in enumerate(SIZES, start=1):
        jobs = {cid: pool[cid] for cid in ids[:n]}
        path = OUT_DIR / f"level_{level:02d}_n{n}.json"
        path.write_text(json.dumps({"jobs": jobs}, indent=2))

        windows = [min(j["L"], H - len(j["U"])) - j["A"] + 1 for j in jobs.values()]
        hourly = [0.0] * H
        for j in jobs.values():
            for tau, v in enumerate(j["U"]):
                hourly[j["A"] + tau] += v
        log_sched = sum(math.log10(w) for w in windows)
        print(f"{level:>5} {n:>5} {sum(w > 1 for w in windows):>8} {sum(windows):>11} "
              f"{'10^%.1f' % log_sched:>10} {max(hourly):>13.3f}  {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
