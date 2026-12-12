import csv
import sys
import collect_jobs
from fractions import Fraction
from pathlib import Path
import time
import signal

"""
Run opti_setup.sh first to use the optimathsat package
"""

sys.path.insert(0, str(Path(__file__).parent / "solvers" / "optimathsat-1.7.4-linux-64-bit" / "python"))
from optimathsat import *


H = 24 # Planning horizon / Deadline (all jobs must finish within it)
SEGMENT_WIDTH = 0.2
SEGMENT_SLOPES = [1.7651, 1.3582, 0.9824, 0.6221, 0.2722]
OBJECTIVE_WEIGHTS = {"peak power": (1, 0), "balanced": (0.5, 0.5), "total energy": (0, 1)}  # (w_p, w_e)
POWER_CAP = 0.8
TRIALS = 1
SUBSET_DIR = Path(__file__).parent / "job_subsets"

# msat_solve runs in C, so let we need to add this to let Ctrl-C kill the process
signal.signal(signal.SIGINT, signal.SIG_DFL)

# ---- Helper functions from msat -----
def make_number(env, v):
    return msat_make_number(env, str(Fraction(v).limit_denominator(10**9)))

def make_exact_number(env, v):
    # The value exactly as written in decimal (e.g. in the JSON), the same number z3 and cvc5 use
    return msat_make_number(env, str(Fraction(repr(v))))

def add(env, terms):
    total = make_number(env, 0)
    for term in terms:
        total = msat_make_plus(env, total, term)
    return total

def multiply(env, c, term):
    constant_term = make_number(env, c)
    return msat_make_times(env, constant_term, term)

def value_if(env, v, cond):
    value_term = make_number(env, v)
    zero = make_number(env, 0)
    return msat_make_term_ite(env, cond, value_term, zero)

def get_value(env, term):
    # The model gives the value as a fraction string like "3/10", so convert it to a float
    model_value = msat_get_model_value(env, term)
    text = msat_term_repr(model_value)
    return float(Fraction(text))


def get_start_hours(instance, job):
    d = instance["jobs"][job]
    return range(d["A"], d["L"]+1)
    
def make_var(env, name, vtp):
    """
    Taken from: https://github.com/PatrickTrentin88/omt_python_examples/blob/master/include/wrapper.py
    """
    assert not MSAT_ERROR_ENV(env)
    assert not MSAT_ERROR_TYPE(vtp)
    decl = msat_declare_function(env, name, vtp)
    assert not MSAT_ERROR_DECL(decl)
    term = msat_make_constant(env, decl)
    assert not MSAT_ERROR_TERM(term)
    return term

def declare_variables(env, instance):
    """
    x_j = job start hours.
    u_t = utilization at time t
    p_t = 
    """
    bool_type = msat_get_bool_type(env)
    real_type = msat_get_rational_type(env)

    x = dict()
    for job in instance["jobs"]:
        for start in get_start_hours(instance, job):
            x[job, start] = make_var(env, f"x_{job}_{start}", bool_type)

    u = [make_var(env, f"u_{t}", real_type) for t in range(H)]
    p = [make_var(env, f"P_{t}", real_type) for t in range(H)] 
    p_max = make_var(env, "p_max", real_type) 
    return x, u, p, p_max

def encode_constraint_start(env, instance, x):
    """
    (12): every job starts exactly once.
    """
    for j in instance["jobs"]:
        started = list()
        for s in get_start_hours(instance, j):
            started.append(value_if(env, 1, x[j,s]))
        nstarts = add(env, started)
        start_once = msat_make_equal(env, nstarts, make_number(env, 1))
        msat_assert_formula(env, start_once)

def encode_constraint_utilization(env ,instance, x, u):
    """
    (13): u_t is the sum of all CPU utilizations of all jobs at time t
    (14): u_t is at most 1 (Utilization <= 100%)
    """
    cpu_by_hour = [[] for h in range(H)]

    # We'll iterate through every job and every possible start it could have, summing them
    for job, job_data in instance["jobs"].items():
        cpu_per_hour = job_data["U"]
        # For this start, go through all its possible utilization
        for start in get_start_hours(instance, job):
            for step, cpu in enumerate(cpu_per_hour):
                if cpu == 0:  # skip zero-usage steps (as z3 / cvc5 / gurobi do)
                    continue
                hour = start + step
                cpu_if_started = msat_make_term_ite(env, x[job, start], make_exact_number(env, cpu), make_number(env, 0))
                cpu_by_hour[hour].append(cpu_if_started)

    for hour in range(H):
        total_cpu = add(env, cpu_by_hour[hour])
        total_util = msat_make_equal(env, u[hour], total_cpu)
        msat_assert_formula(env, total_util)
        at_most_one = msat_make_leq(env, u[hour], make_number(env, 1))
        msat_assert_formula(env, at_most_one)

def make_segment_lines(env, utilization_t):
    """
    One line per segment of the power curve. Segment k starts at height_at_start when utilization is
    k * WIDTH and rises with SLOPES[k], so its line is slope * u + (height_at_start - slope * k * WIDTH).
    We return the list of 5 linear functions
    """
    lines = []
    height_at_start = 0 

    # Build the line for each segment, left to right
    for k, slope in enumerate(SEGMENT_SLOPES):
        # height = slope * (k*WIDTH) + intercept
        intercept = make_number(env, height_at_start - slope * k * SEGMENT_WIDTH)
        slope_term = multiply(env, slope, utilization_t) # mx term
        lines.append(add(env, [slope_term, intercept])) # mx+b

        # Next segment start at the next width
        height_at_start += slope * SEGMENT_WIDTH
    return lines


def encode_power_ite(env, utilization, power):
    """
    Power in each hour equals the if-then-else chain over that hour's utilization.
    """
    num_segments = len(SEGMENT_SLOPES)
    for hour in range(H):
        u_t  = utilization[hour]
        p_t = power[hour]

        lines = make_segment_lines(env, u_t)
        curve = lines[num_segments - 1]
        k = num_segments - 2
        while k >= 0:
            end_util = make_number(env, (k+1)*SEGMENT_WIDTH)
            util_below_end = msat_make_leq(env, u_t, end_util)
            # Recursive: if u_t <= end_util of lines[k], then lines[k], else curve
            # at top level: if u_t <= 0.2, then lines[0], else (if u_t <= 0.4, then ...)
            curve = msat_make_term_ite(env, util_below_end, lines[k], curve)                                           
            k -= 1

        power_val = msat_make_equal(env, p_t, curve)
        msat_assert_formula(env, power_val)


def encode_power_piecewise(env, utilization, power):
    for hour in range(H):
        u_t = utilization[hour]
        p_t = power[hour]
        lines = make_segment_lines(env, u_t)
        
        for k in range(len(SEGMENT_SLOPES)):
            # Condition: WIDTH*k <= u_t <= WIDTH*(k+1)
            segment_start = make_number(env, k*SEGMENT_WIDTH)
            segment_end = make_number(env, (k+1)*SEGMENT_WIDTH)
            above_start = msat_make_leq(env, segment_start, u_t)
            below_end = msat_make_leq(env, u_t, segment_end)
            in_segment = msat_make_and(env, above_start, below_end)

            # Implication: u_t in segment -> p_t in p_k(u_t)
            # We write as not p or q
            not_in_segment = msat_make_not(env, in_segment)
            power_on_line = msat_make_equal(env, p_t, lines[k])
            segment_imply_line = msat_make_or(env, not_in_segment, power_on_line)
            msat_assert_formula(env, segment_imply_line)


def encode_power_segment_booleans(env, utilization, power):
    bool_type = msat_get_bool_type(env)
    real_type = msat_get_rational_type(env)
    width = make_number(env, SEGMENT_WIDTH)
    nsegments = len(SEGMENT_SLOPES)

    # Each hour gets its own set of segment variables and constraints
    for hour in range(H):
        utilization_t = utilization[hour]
        power_t = power[hour]

        sigma = []
        power_terms = []

        # For each segment: sigma is how much utilization falls in it, between 0 and WIDTH,
        # and it contributes slope * sigma to the power
        for k in range(nsegments):
            segment = make_var(env, f"sigma_{k}_{hour}", real_type)
            sigma.append(segment)

            segment_nonnegative = msat_make_leq(env, make_number(env, 0), segment)
            msat_assert_formula(env, segment_nonnegative)
            segment_at_most_width = msat_make_leq(env, segment, width)
            msat_assert_formula(env, segment_at_most_width)

            power_term = multiply(env, SEGMENT_SLOPES[k], segment)
            power_terms.append(power_term)

        # For each segment except the last: the next segment can be used only if this one is full
        for k in range(nsegments - 1):
            full = make_var(env, f"delta_{k}_{hour}", bool_type)
            width_if_full = value_if(env, SEGMENT_WIDTH, full)

            # (8): sigma[k] >= WIDTH * full
            current_is_filled = msat_make_leq(env, width_if_full, sigma[k])
            msat_assert_formula(env, current_is_filled)

            # (9): sigma[k + 1] <= WIDTH * full
            next_is_allowed = msat_make_leq(env, sigma[k + 1], width_if_full)
            msat_assert_formula(env, next_is_allowed)

        # (7): utilization is the sum of the segments
        sigma_total = add(env, sigma)
        utilization_is_sigma_total = msat_make_equal(env, utilization_t, sigma_total)
        msat_assert_formula(env, utilization_is_sigma_total)

        # (10): power is the sum of slope * sigma
        power_total = add(env, power_terms)
        power_is_total = msat_make_equal(env, power_t, power_total)
        msat_assert_formula(env, power_is_total)


def encode_power_min_linear_functions(env, utilization, power):
    # Concave curve: take the minimum result of all the linear functions
    for hour in range(H):
        u_t = utilization[hour]
        p_t = power[hour]
        lines = make_segment_lines(env, u_t)

        for line in lines:
            power_below_line = msat_make_leq(env, p_t, line)
            msat_assert_formula(env, power_below_line)

        power_on_some_line = msat_make_false(env)
        for line in lines:
            power_on_line = msat_make_equal(env, p_t, line)
            power_on_some_line = msat_make_or(env, power_on_line, power_on_some_line)
        msat_assert_formula(env, power_on_some_line)

POWER_ENCODINGS = {
    "ite": encode_power_ite,
    "piecewise": encode_power_piecewise,
    "min_linear": encode_power_min_linear_functions,
    "segment_boolean": encode_power_segment_booleans

}

def encode_constraint_power(env, u, p, p_max, power_encoding):
    power_cap = make_number(env, POWER_CAP)

    # Peak power cannot be negative
    peak_power_non_negative = msat_make_leq(env, make_number(env, 0), p_max)
    msat_assert_formula(env, peak_power_non_negative)

    # Each P_t must be both below peak power and below power cap
    for power_t in p:
        below_peak = msat_make_leq(env, power_t, p_max)
        msat_assert_formula(env, below_peak)

        below_cap = msat_make_leq(env, power_t, power_cap)
        msat_assert_formula(env, below_cap)

    encode_power = POWER_ENCODINGS[power_encoding]
    encode_power(env, u, p)

def solve(instance, w_p, w_e, w_t, power_encoding, lexicographic, time_limit, sat_only=False):
    # Model generation true so we can get the actual job schedule output. Also use lex instead of w_t
    cfg = msat_create_config()
    msat_set_option(cfg, "model_generation", "true")
    msat_set_option(cfg, "opt.strategy", "lin")  # linear search: the default (bin) gets stuck proving the objective >= 0
    if lexicographic:
        msat_set_option(cfg, "opt.priority", "lex") 
    env = msat_create_opt_env(cfg)
    try:
        # Encode the constraints and variables
        t0 = time.perf_counter()
        start_vars, u, p, p_max = declare_variables(env, instance)
        encode_constraint_start(env, instance, start_vars)
        encode_constraint_utilization(env, instance, start_vars, u)
        encode_constraint_power(env, u, p, p_max, power_encoding)

        # Objective optimization
        peak_term = multiply(env, w_p, p_max)
        total_power = add(env, p)
        energy_term = multiply(env, w_e, total_power)

        # Tiebreaker: sum the total start hours weighted by w_t, so as we minimize we prefer the smaller sum => earlier start. 
        # Otherwise, we use lexicographic ordering
        start_hours = list()
        for (job, start), x in start_vars.items():
            start_hours.append(value_if(env, start, x))
        total_start_hours = add(env, start_hours)

        if sat_only:
            pass  # SMT only: no objective, stop at the first schedule found
        elif lexicographic:
            weighted_sum = add(env, [peak_term, energy_term])
            objective = msat_make_minimize(env, weighted_sum)
            msat_assert_objective(env, objective)

            # Ordering matters. We enforce lexicographic ordering after the first objective is reached.
            tie_break = msat_make_minimize(env, total_start_hours)
            msat_assert_objective(env, tie_break)
        else:
            tie_break_term = multiply(env, w_t, total_start_hours)
            weighted_sum = add(env, [peak_term, energy_term, tie_break_term])
            objective = msat_make_minimize(env, weighted_sum)
            msat_assert_objective(env, objective)
            
        encode_time = time.perf_counter() - t0

        # Solve
        t0 = time.perf_counter()
        # time_limit None: no limit inside, the shell's timeout stops the process
        if time_limit is not None:
            deadline = t0 + time_limit

            # The solver calls this every so often while searching, and stops once it returns True
            def time_is_up():
                return time.perf_counter() > deadline

            msat_set_termination_test(env, time_is_up)
        status = msat_solve(env)
        solve_time = time.perf_counter() - t0

        # Load the solution found so far
        if sat_only:
            load_failed = status != MSAT_SAT
        else:
            load_failed = msat_load_objective_model(env, objective)
            if lexicographic:
                msat_load_objective_model(env, tie_break)
        result = {"sat": not load_failed, "encode_time": encode_time, "solve_time": solve_time}
        # False when time_limit ran out first: the schedule is the best found, not proven optimal
        result["optimal"] = sat_only or msat_objective_result(env, tie_break if lexicographic else objective) == MSAT_OPT_SAT_OPTIMAL

        # We obtained SAT results so get the schedule
        if result["sat"]:
            # Dictionary of start hour of each job, corresponding to the ones whose start variable is true
            # First constraint guarantee only one is true per job
            starts = {} 
            for (job, start), x in start_vars.items():
                x_val = msat_get_model_value(env, x)
                if msat_term_is_true(env, x_val):
                    starts[job] = start
            result["starts"] = starts

            result["u"] = []
            result["p"] = []
            for hour in range(H):
                result["u"].append(get_value(env, u[hour]))
                result["p"].append(get_value(env, p[hour]))
        return result  
    finally:
        msat_destroy_config(cfg)
        msat_destroy_env(env)

def print_schedule_report(instance, result):
    """
    Print the job hours 
    """
    print("Job hours")
    for j, s in result["starts"].items():
        print(f"  {j}: hours {s}-{s + len(instance['jobs'][j]['U']) - 1}")
    print("Hourly Schedule")
    print("hour  u_t    P_t")
    for t, (u, p) in enumerate(zip(result["u"], result["p"])):
        print(f"  {t:2d}  {u:.3f}  {p:.3f}")


def average_times(instance, w_p, w_e, w_t, power_encoding, lexicographic, time_limit):
    """
    Solve the same setting TRIALS times and return the average encode, solve and total time,
    plus the average peak power and total energy of the schedules.
    """
    encode_sum = 0
    solve_sum = 0
    peak_sum = 0
    energy_sum = 0
    solved_trials = 0
    for trial in range(TRIALS):
        result = solve(instance, w_p, w_e, w_t, power_encoding, lexicographic, time_limit)
        njobs = len(instance["jobs"])
        print(f"\tnjobs={njobs} encoding={power_encoding} time_limit={time_limit} trial {trial + 1}/{TRIALS}: solve={result['solve_time']:.3f}s", flush=True)
        encode_sum += result["encode_time"]
        solve_sum += result["solve_time"]

        # Only a SAT trial has a schedule. An UNSAT time is not comparable with a SAT time
        if result["sat"]:
            trial_peak = max(result["p"])
            trial_energy = sum(result["p"])
            peak_sum += trial_peak
            energy_sum += trial_energy
            solved_trials += 1

    encode_time = encode_sum / TRIALS
    solve_time = solve_sum / TRIALS
    total_time = encode_time + solve_time

    # A trial can run out of time with no schedule, so average over the trials that found one
    peak_power = ""
    total_energy = ""
    if solved_trials > 0:
        peak_power = peak_sum / solved_trials
        total_energy = energy_sum / solved_trials
    return encode_time, solve_time, total_time, peak_power, total_energy

# ---- optimathsat experiments: python3 optisolver.py tiebreak|encoding|bounded ----
# Writes one CSV row per solve to stdout. tiebreak and encoding have no time limit
# bounded stops each solve after 60 seconds and keeps the best schedule found so far.
OBJECTIVE_NAMES = {"balanced": "balanced", "peak": "peak power", "energy": "total energy"}

def write_row(writer, experiment, objective, power_encoding, tie_break, instance, result):
    total_time = result["encode_time"] + result["solve_time"]
    if not result["sat"]:  # bounded: 60 s ran out before any schedule was found
        values = ["timeout", f"{total_time:.3f}", "", "", ""]
    else:
        w_p, w_e = OBJECTIVE_WEIGHTS[OBJECTIVE_NAMES[objective]]
        peak, energy = max(result["p"]), sum(result["p"])
        values = ["ok" if result["optimal"] else "best", f"{total_time:.3f}", w_p * peak + w_e * energy, peak, energy]
    writer.writerow([experiment, objective, power_encoding, tie_break, len(instance["jobs"]), *values])
    sys.stdout.flush()

def experiment_tiebreak(writer):
    """10 jobs, balanced: lexicographic vs weighted (w_t = 0.001) tie-break, every encoding"""
    instance = collect_jobs.load_instance(SUBSET_DIR / "level_01_n10.json")
    w_p, w_e = OBJECTIVE_WEIGHTS["balanced"]
    for power_encoding in POWER_ENCODINGS:
        result = solve(instance, w_p, w_e, 0, power_encoding, True, None)
        write_row(writer, "tiebreak", "balanced", power_encoding, "lex", instance, result)
        result = solve(instance, w_p, w_e, 0.001, power_encoding, False, None)
        write_row(writer, "tiebreak", "balanced", power_encoding, "0.001", instance, result)

def experiment_encoding(writer):
    """10 jobs: every objective x every encoding, lexicographic tie-break"""
    instance = collect_jobs.load_instance(SUBSET_DIR / "level_01_n10.json")
    for objective in OBJECTIVE_NAMES:
        w_p, w_e = OBJECTIVE_WEIGHTS[OBJECTIVE_NAMES[objective]]
        for power_encoding in POWER_ENCODINGS:
            result = solve(instance, w_p, w_e, 0, power_encoding, True, None)
            write_row(writer, "encoding", objective, power_encoding, "lex", instance, result)

def experiment_bounded(writer):
    """10-40 jobs: every objective x every encoding, lexicographic tie-break, best schedule found"""
    for instance_path in sorted(SUBSET_DIR.glob("level_0[1-4]_*.json")):
        instance = collect_jobs.load_instance(instance_path)
        for objective in OBJECTIVE_NAMES:
            w_p, w_e = OBJECTIVE_WEIGHTS[OBJECTIVE_NAMES[objective]]
            for power_encoding in POWER_ENCODINGS:
                result = solve(instance, w_p, w_e, 0, power_encoding, True, 60)
                write_row(writer, "bounded", objective, power_encoding, "lex", instance, result)

EXPERIMENTS = {"tiebreak": experiment_tiebreak, "encoding": experiment_encoding, "bounded": experiment_bounded}

if len(sys.argv) > 1 and sys.argv[1] in EXPERIMENTS:
    writer = csv.writer(sys.stdout)
    writer.writerow(["experiment", "objective", "encoding", "tie_break", "njobs", "status", "total_time_s",
                     "objective_value", "peak_power", "total_energy"])
    EXPERIMENTS[sys.argv[1]](writer)
    sys.exit(0)

# Otherwise this is for the cross-solver comparison:
#  python3 optisolver.py INSTANCE [sat | lex | W_T] [balanced | peak | energy] [ENCODING] [TIME_LIMIT]
# sat: no objective; lex: lexicographic tie-break; W_T: weighted tie-break w_t * (sum of starts).
# ENCODING: ite, piecewise, min_linear or segment_boolean (default).
# Without TIME_LIMIT there is no limit inside: the shell's timeout stops the process.
# Prints RESULT,ok (proven optimal, or any schedule for sat),
# RESULT,best (TIME_LIMIT ran out first: best schedule found) or RESULT,error
if len(sys.argv) > 1:
    instance = collect_jobs.load_instance(sys.argv[1])

    mode = sys.argv[2] if len(sys.argv) > 2 else "0.0001"
    w_t = 0 if mode in ("sat", "lex") else float(mode)

    objective = {"peak": "peak power", "energy": "total energy"}.get(sys.argv[3] if len(sys.argv) > 3 else "", "balanced")
    w_p, w_e = OBJECTIVE_WEIGHTS[objective]

    power_encoding = sys.argv[4] if len(sys.argv) > 4 else "segment_boolean"
    time_limit = float(sys.argv[5]) if len(sys.argv) > 5 else None

    
    result = solve(instance, w_p, w_e, w_t, power_encoding, mode == "lex", time_limit, sat_only=mode == "sat")
    if not result["sat"]:
        print("RESULT,error")
    else:
        peak, energy = max(result["p"]), sum(result["p"])
        status = "ok" if result["optimal"] else "best"
        print(f"RESULT,{status},{result['encode_time'] + result['solve_time']:.4f},{w_p * peak + w_e * energy:.6f},{peak:.6f},{energy:.6f}")
    sys.exit(0)
