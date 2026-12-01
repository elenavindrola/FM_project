"""
Notation (equation numbers refer to the spec):
    t in T = {0..H-1}        hours of the planning horizon
    j in J                   jobs
    tau in {0..D_j-1}        hourly step within job j's run
    s in S_j = {A_j..L_j}    feasible start hours, L_j = min(A_j + slack, H - D_j)
    k in K = {1..5}          segments of the piecewise-linear power curve

    U[j][tau]   fraction of CPU capacity job j uses at step tau
    x[j][s]     1 if job j starts in hour s            (StartEncoding.BOOL_ONE_HOT)
    start[j]    start hour of job j, A_j <= start_j <= L_j   (StartEncoding.INTEGER)
    u[t]        total CPU utilization in hour t                   (6)
    sigma[k][t] portion of u[t] in segment k, in [0, 0.2]         (7)  (SEGMENT_BOOLEANS)
    delta[k][t] 1 if segment k is full in hour t                  (8)-(9) (SEGMENT_BOOLEANS)
    P[t]        dynamic power in hour t                           (10)
    p_max       peak power                                        (11)  (PeakMetric.POWER)
    u_max       peak utilization, u_t <= u_max                          (PeakMetric.UTILIZATION)
"""
import time
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

import z3

import collect_jobs

K = 5  # number of power-curve segments
SEG_WIDTH = 1 / K  # 0.2


def power_curve(u):
    """Dynamic power above idle, normalized to [0, 1]   (1)"""
    return 2 * u - u ** 1.9


# m_k = [P(0.2k) - P(0.2(k-1))] / 0.2  ->  1.7651, 1.3582, 0.9824, 0.6221, 0.2722
m = {k: round((power_curve(SEG_WIDTH * k) - power_curve(SEG_WIDTH * (k - 1))) / SEG_WIDTH, 4)
     for k in range(1, K + 1)}

# Exact rational versions of the constants. Floats would make neighboring pieces disagree
# by ~1e-16 at shared endpoints (e.g. 0.2*3 = 0.6000000000000001), which makes PIECEWISE unsat.
_W = Fraction(1, K)  # 0.2
_m = {k: Fraction(str(m[k])) for k in m}

# b_k = sum_{k' < k} 0.2 m_k' : value of the piecewise-linear curve at the left end of segment k
b = {k: sum((_W * _m[kk] for kk in range(1, k)), Fraction(0)) for k in range(1, K + 1)}

# l_k(u) = a_k + m_k u : chord through segment k's endpoints; a_k = b_k - m_k * 0.2(k-1)
a_lin = {k: b[k] - _m[k] * _W * (k - 1) for k in range(1, K + 1)}


def _Q(fr):
    """Exact z3 rational from a Fraction."""
    return z3.Q(fr.numerator, fr.denominator)


def pwl_power(u):
    """The piecewise-linear power curve the model uses (same value as all three encodings)."""
    u = min(max(float(u), 0.0), 1.0)
    k = min(K, int(u / SEG_WIDTH) + 1)
    return float(b[k]) + (u - SEG_WIDTH * (k - 1)) * m[k]


def pwl_power_exact(u):
    """pwl_power in exact rationals, for a Fraction u in [0, 1]."""
    u = min(max(Fraction(u), Fraction(0)), Fraction(1))
    k = min(K, int(u / _W) + 1)
    return b[k] + (u - _W * (k - 1)) * _m[k]


def u_star(a, curve="exact", tol=1e-12):
    """Offline inverse of the power curve: the u* in [0, 1] with P(u*) = a.

    curve="exact"     inverts 2u - u^1.9 (as in the spec).
    curve="piecewise" inverts the piecewise-linear curve the model's P_t uses, so that
                      u_t <= u* is exactly equivalent to the POWER cap P_t <= a.
    The PWL curve lies just below the exact one, so the exact u* is slightly smaller
    (stricter), e.g. a=0.8: 0.5743 (exact) vs 0.5785 (piecewise).

    Both curves are increasing on [0, 1], so P_t <= a  <=>  u_t <= u*. Returns None if
    a >= P(1) = 1 (the cap can never bind). The exact-curve result is rounded down to
    9 decimals so the rational bound handed to Z3 never exceeds the true u*.
    """
    if a < 0:
        raise ValueError("power cap a must be >= 0")
    if curve == "piecewise":
        # invert exactly, segment by segment, in rationals
        a_fr = Fraction(str(a))
        for k in range(1, K + 1):
            if a_fr <= b[k] + _W * _m[k]:
                return _W * (k - 1) + (a_fr - b[k]) / _m[k]
        return None
    if curve != "exact":
        raise ValueError("curve must be 'exact' or 'piecewise'")
    if a >= power_curve(1.0):
        return None
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if power_curve(mid) <= a:
            lo = mid
        else:
            hi = mid
    return Fraction(int(lo * 1e9), 10 ** 9)


class Objective(Enum):
    WEIGHTED = "weighted"  # eq (3): w_p * p_max + w_e * sum_t P_t (+ tie-break)
    SAT = "sat"  # eqs (12)-(15) only: find any feasible schedule
    PEAK = "peak"  # minimize p_max
    ENERGY = "energy"  # minimize E = sum_t P_t
    PEAK_BISECTION = "peak_bisection"  # minimize the peak by bisection over SAT checks "peak <= c"


class StartEncoding(Enum):
    BOOL_ONE_HOT = "bool_one_hot"  # x_js Bool, exactly one true per job   (4)
    INTEGER = "integer"  # start_j Int with A_j <= start_j <= L_j


class TieBreak(Enum):
    EPSILON = "epsilon"  # add w_t * sum of starts to the (last) objective
    LEXICOGRAPHIC = "lexicographic"  # minimize sum of starts as a separate, final objective


class PowerEncoding(Enum):
    SEGMENT_BOOLEANS = "segment_booleans"  # sigma_kt / delta_kt fill-in-order   (7)-(10)
    PIECEWISE = "piecewise"  # 0.2(k-1) <= u_t <= 0.2k  =>  P_t = p_k(u_t)
    MIN_LINEAR = "min_linear"  # P_t = min_k l_k(u_t)


class PeakMetric(Enum):
    POWER = "power"  # peak = p_max >= P_t; cap P_t <= a                         (11), (15)
    UTILIZATION = "utilization"  # peak = u_max >= u_t; cap u_t <= u*, 2u* - u*^1.9 = a


@dataclass
class Job:
    """A job j with arrival A_j and per-step CPU fractions U_{j,tau}; D_j = len(U)."""
    id: str
    A: int  # arrival hour (relative to horizon start)
    U: list  # U[tau] = fraction of CPU capacity used at step tau
    L: int | None = None  # latest start hour; None = A + slack (set in Optimize)

    @property
    # job duration
    def D(self):
        return len(self.U)


class Optimize:
    """Schedule jobs J over horizon T = {0..H-1}.

    objective:
        Objective.WEIGHTED - eq (3): w_p * p_max + w_e * sum_t P_t, plus the tie-break
        Objective.SAT      - eqs (12)-(15) only: find any feasible schedule
        Objective.PEAK_BISECTION - minimize the peak (p_max, or u_max with
                           PeakMetric.UTILIZATION) by bisection: a series of SAT checks
                           "is there a schedule with peak <= c?" (see solve_bisection).
                           No tie-break; timeout_ms applies to each SAT check.
        Objective.PEAK / Objective.ENERGY, or a list of them in priority order,
                           e.g. [Objective.PEAK, Objective.ENERGY], solved
                           lexicographically (OMT), plus the tie-break.
    start_encoding: StartEncoding.BOOL_ONE_HOT (x_js) or StartEncoding.INTEGER (start_j).
    tie_break:      TieBreak.EPSILON (w_t * sum of starts added to the last objective)
                    or TieBreak.LEXICOGRAPHIC (sum of starts minimized after everything else).
    power_encoding: PowerEncoding.SEGMENT_BOOLEANS, .PIECEWISE or .MIN_LINEAR.
    peak_metric:    PeakMetric.POWER (minimize p_max / cap P_t <= a) or
                    PeakMetric.UTILIZATION (minimize u_max / cap u_t <= u*, with
                    u* = u_star(a) computed offline). Since P(u) is increasing, both give the
                    same PEAK schedule; with UTILIZATION the power curve is not encoded at all
                    unless the objective needs energy (ENERGY or WEIGHTED). In WEIGHTED, the
                    peak term becomes w_p * u_max, so the weights trade u (not P) against energy.
    a:      optional power cap, P_t <= a for all t                       (15)
    precision:    Objective.PEAK_BISECTION only: the search stops once the best schedule's
                  peak is proven within `precision` of the optimum (default 1e-3 = 3 decimals),
                  in the units of the peak metric (P for POWER, u for UTILIZATION).
    u_star_curve: with PeakMetric.UTILIZATION, which curve u* is computed from:
                  "exact" (2u - u^1.9, the spec's default) or "piecewise" (the model's PWL
                  curve, making u_t <= u* exactly equivalent to P_t <= a).
    slack:  hours a job may be delayed past its arrival (L_j = A_j + slack); only used
            for jobs without their own L (jobs from from_instance carry L)

    The encoding options can also be overridden per call: build(power_encoding=...).
    """

    def __init__(self, J, H, slack=0, objective=Objective.WEIGHTED, w_p=1.0, w_e=1.0, w_t=1e-4,
                 a=None, timeout_ms=None, start_encoding=StartEncoding.BOOL_ONE_HOT,
                 tie_break=TieBreak.EPSILON, power_encoding=PowerEncoding.SEGMENT_BOOLEANS,
                 peak_metric=PeakMetric.POWER, u_star_curve="exact", precision=1e-3):
        self.J = list(J)
        self.H = H
        self.T = range(H)
        self.slack = slack
        # normalize to either Objective.WEIGHTED / Objective.SAT or a tuple of PEAK/ENERGY
        if objective in (Objective.PEAK, Objective.ENERGY):
            objective = (objective,)
        if isinstance(objective, Objective):
            if objective not in (Objective.WEIGHTED, Objective.SAT, Objective.PEAK_BISECTION):
                raise ValueError(f"unsupported objective {objective}")
        else:
            objective = tuple(objective)
            if not objective or not all(o in (Objective.PEAK, Objective.ENERGY) for o in objective):
                raise ValueError("priority list may only contain Objective.PEAK and Objective.ENERGY")
        self.objective = objective
        # weights of each objective (min max power, min total energy, tie-breaking)
        self.w_p, self.w_e, self.w_t = w_p, w_e, w_t
        self.a = a
        self.timeout_ms = timeout_ms
        self.t0 = 0  # absolute hour corresponding to t = 0 (set by from_dataframe)
        self.start_encoding = StartEncoding(start_encoding)
        self.tie_break = TieBreak(tie_break)
        self.power_encoding = PowerEncoding(power_encoding)
        self.peak_metric = PeakMetric(peak_metric)
        self.u_star_curve = u_star_curve
        self.precision = precision  # PEAK_BISECTION: stop once upper - lower bound <= precision

        self.S = {}  # j -> S_j
        for j in self.J:
            # latest start: from the job if given (collect_jobs), else arrival + slack;
            # capped so the job still finishes inside the horizon
            L = min(j.A + slack if j.L is None else j.L, H - j.D)
            if j.A < 0 or L < j.A:
                raise ValueError(f"job {j.id} (A={j.A}, L={j.L}, D={j.D}) does not fit in H={H}")
            # possible start times for j
            self.S[j.id] = range(j.A, L + 1)

        self.opt = None
        self._reset_vars()

    def _reset_vars(self):
        # one-hot bool starts / integer starts, utilizations, piecewise vars for u, power
        self.x, self.start, self.u, self.sigma, self.delta, self.P = {}, {}, {}, {}, {}, {}
        self.p_max = None
        self.u_max = None

    # ---- construction -------------------------------------------------

    @classmethod
    def from_instance(cls, instance="jobs_small.json", H=collect_jobs.H, **kwargs):
        """Build J from an instance written by collect_jobs.py (the same input the other solvers use).

        instance: a path to the JSON file (loaded with collect_jobs.load_instance), or the
                  already-loaded dict. Format:
                      {"jobs": {collection_id: {"A": int, "L": int, "U": [float, ...]}}}
                  A = arrival hour, L = latest start hour (slack already drawn by
                  collect_jobs), U[tau] = CPU used at step tau of the run, used as-is as
                  the fraction of capacity (no rescaling, matching optisolver.py).
        H:        planning horizon; defaults to collect_jobs.H (24).
        **kwargs: passed to Optimize (objective, encodings, a, timeout_ms, ...).
                  `slack` is ignored, since each job's L comes from the file.
        """
        if not isinstance(instance, dict):
            instance = collect_jobs.load_instance(instance)
        J = [Job(id=str(cid), A=int(d["A"]), U=[float(v) for v in d["U"]], L=int(d["L"]))
             for cid, d in instance["jobs"].items()]
        return cls(J, H, **kwargs)

    # ---- start encodings ---------------------------------------------

    def each_job_starts_exactly_once(self, opt):
        """Create x_js binary variables and add sum_{s in S_j} x_js = 1 for every j   (4)/(12)"""
        for j in self.J:
            # propogates each id in x with all possible starts
            self.x[j.id] = {s: z3.Bool(f"x_{j.id}_{s}") for s in self.S[j.id]}
            # PbEq is weighted sum of vars and the value they should equal
            opt.add(z3.PbEq([(x, 1) for x in self.x[j.id].values()], 1))

    def integer_starts_within_bounds(self, opt):
        """Create start_j Int with A_j <= start_j <= L_j for every j (same window as S_j)."""
        for j in self.J:
            self.start[j.id] = z3.Int(f"start_{j.id}")
            opt.add(self.start[j.id] >= self.S[j.id].start, self.start[j.id] <= self.S[j.id][-1])

    def _starts_at(self, j, s):
        """Bool expression: job j starts in hour s (for either start encoding)."""
        if self.start_encoding is StartEncoding.BOOL_ONE_HOT:
            return self.x[j.id][s]
        return self.start[j.id] == s

    def _start_sum(self):
        """sum_j start time of j: sum_{j,s} s * x_js, or sum_j start_j."""
        if self.start_encoding is StartEncoding.BOOL_ONE_HOT:
            return z3.Sum([z3.If(x, s, 0) for j in self.J for s, x in self.x[j.id].items()])
        return z3.Sum(list(self.start.values()))

    # ---- utilization -------------------------------------------------

    def util_t_leq_1(self, opt, t):
        """Define u_t = sum_j sum_s U_{j,t-s} [j starts at s] (6)/(13) and add 0 <= u_t <= 1 (14)."""
        self.u[t] = z3.Real(f"u_{t}")
        terms = []
        for j in self.J:
            for s in self.S[j.id]:
                # job j started at s is running in hour t
                if s <= t <= s + j.D - 1:
                    tau = t - s  # step of j's run that falls in hour t
                    if j.U[tau] != 0:  # skip zero-usage steps
                        terms.append(z3.If(self._starts_at(j, s), z3.RealVal(j.U[tau]), 0))
        opt.add(self.u[t] == (z3.Sum(terms) if terms else z3.RealVal(0)))
        opt.add(self.u[t] >= 0, self.u[t] <= 1)  # (14)

    # ---- power encodings ---------------------------------------------

    def segments_fill_in_order(self, opt, t):
        """Create sigma_kt in [0, 0.2] and delta_kt, and add (8)-(9) for hour t, so that
        segment k+1 can only be used once segment k is full."""
        for k in range(1, K + 1):
            self.sigma[(k, t)] = z3.Real(f"sigma_{k}_{t}")
            # bounds for segment
            opt.add(self.sigma[(k, t)] >= 0, self.sigma[(k, t)] <= SEG_WIDTH)
        for k in range(1, K):
            self.delta[(k, t)] = z3.Bool(f"delta_{k}_{t}")
            d = z3.If(self.delta[(k, t)], SEG_WIDTH, 0)
            opt.add(self.sigma[(k, t)] >= d)  # (8)
            opt.add(self.sigma[(k + 1, t)] <= d)  # (9)

    def power_segment_booleans(self, opt, t):
        """P_t = sum_k m_k sigma_kt with sigma filling in order   (7)-(10)"""
        self.segments_fill_in_order(opt, t)
        # segments add to utilization
        opt.add(self.u[t] == z3.Sum([self.sigma[(k, t)] for k in range(1, K + 1)]))  # (7)
        opt.add(self.P[t] == z3.Sum([_Q(_m[k]) * self.sigma[(k, t)] for k in range(1, K + 1)]))  # (10)

    def power_piecewise(self, opt, t):
        """AND_k [0.2(k-1) <= u_t <= 0.2k  =>  P_t = p_k(u_t)],
        p_k(u) = sum_{k'<k} 0.2 m_k' + (u - 0.2(k-1)) m_k.
        Neighboring p_k agree at shared endpoints, so the overlapping guards are consistent."""
        for k in range(1, K + 1):
            lo, hi = _W * (k - 1), _W * k
            
            p_k = _Q(b[k]) + (self.u[t] - _Q(lo)) * _Q(_m[k])
            # bounds
            guard = z3.And(self.u[t] >= _Q(lo), self.u[t] <= _Q(hi))
            # implies respective linear function
            opt.add(z3.Implies(guard, self.P[t] == p_k))

    def power_min_linear(self, opt, t):
        """P_t = min_k l_k(u_t), l_k(u) = a_k + m_k u (chords of the concave curve):
        P_t <= l_k(u_t) for all k, and P_t equals at least one of them."""
        lines = [_Q(a_lin[k]) + _Q(_m[k]) * self.u[t] for k in range(1, K + 1)]
        for l_k in lines:
            opt.add(self.P[t] <= l_k)
        opt.add(z3.Or([self.P[t] == l_k for l_k in lines]))

    # ---- build -------------------------------------------------------

    def build(self, start_encoding=None, tie_break=None, power_encoding=None, peak_metric=None):
        """Build the z3.Optimize instance. Any option passed here overrides the one from __init__."""
        if start_encoding is not None:
            self.start_encoding = StartEncoding(start_encoding)
        if tie_break is not None:
            self.tie_break = TieBreak(tie_break)
        if power_encoding is not None:
            self.power_encoding = PowerEncoding(power_encoding)
        if peak_metric is not None:
            self.peak_metric = PeakMetric(peak_metric)
        self._reset_vars()

        opt = z3.Optimize()
        if self.timeout_ms is not None:
            opt.set(timeout=self.timeout_ms)

        if self.start_encoding is StartEncoding.BOOL_ONE_HOT:
            self.each_job_starts_exactly_once(opt)
        else:
            self.integer_starts_within_bounds(opt)

        power = {
            PowerEncoding.SEGMENT_BOOLEANS: self.power_segment_booleans,
            PowerEncoding.PIECEWISE: self.power_piecewise,
            PowerEncoding.MIN_LINEAR: self.power_min_linear,
        }[self.power_encoding]

        by_util = self.peak_metric is PeakMetric.UTILIZATION
        # the power curve is only needed for a power peak/cap or for energy
        needs_power = (not by_util or self.objective is Objective.WEIGHTED
                       or (isinstance(self.objective, tuple) and Objective.ENERGY in self.objective))
        cap_u = u_star(self.a, self.u_star_curve) if (by_util and self.a is not None) else None

        for t in self.T:
            self.util_t_leq_1(opt, t)
            if needs_power:
                self.P[t] = z3.Real(f"P_{t}")
                power(opt, t)
                opt.add(self.P[t] >= 0)

            if self.a is not None:
                if not by_util:
                    opt.add(self.P[t] <= self.a)  # (15)
                elif cap_u is not None:
                    opt.add(self.u[t] <= _Q(cap_u))  # u_t <= u*, equivalent to P(u_t) <= a

        if by_util:
            # u_t <= u_max
            self.u_max = z3.Real("u_max")
            opt.add(self.u_max >= 0)
            for t in self.T:
                opt.add(self.u[t] <= self.u_max)
            peak = self.u_max
        else:
            # P_t <= p_max   (11)
            self.p_max = z3.Real("p_max")
            opt.add(self.p_max >= 0)
            for t in self.T:
                opt.add(self.P[t] <= self.p_max)
            peak = self.p_max
        self.peak = peak  # the variable PEAK / PEAK_BISECTION minimize

        E = z3.Sum([self.P[t] for t in self.T]) if needs_power else None
        # builds tie-breaker sum
        start_sum = self._start_sum()

        if self.objective in (Objective.SAT, Objective.PEAK_BISECTION):
            goals = []  # bisection adds its caps itself, one SAT check at a time
        elif self.objective is Objective.WEIGHTED:  # (3)
            goals = [self.w_p * peak + self.w_e * E]
        else:  # lexicographic OMT over the priority list
            terms = {Objective.PEAK: peak, Objective.ENERGY: E}
            goals = [terms[o] for o in self.objective]

        if goals:
            if self.tie_break is TieBreak.EPSILON:
                goals[-1] = goals[-1] + self.w_t * start_sum
            else:
                goals.append(start_sum)
        # z3.Optimize treats multiple minimize() calls lexicographically, in order
        for g in goals:
            opt.minimize(g)

        self.opt = opt
        return self

    # ---- solving -----------------------------------------------------

    def solve(self):
        """Solve and return a result dict, or None if no schedule was found.

        Z3 keeps improving the schedule and tries to prove it optimal until timeout_ms.
        result["optimal"] is True if that proof finished (status sat). If time ran out
        (status unknown), the best schedule found so far is returned with optimal=False.
        For a lexicographic objective, optimal=False means the later objectives (e.g. the
        tie-break) may not have been optimized at all.
        """
        if self.opt is None:
            self.build()
        if self.objective is Objective.PEAK_BISECTION:
            return self.solve_bisection()
        status = self.opt.check()
        if status == z3.unsat:
            print("solver returned unsat: no feasible schedule")
            return None
        if status == z3.unknown:
            reason = self.opt.reason_unknown()
            try:
                mdl = self.opt.model()  # best schedule found before the timeout
            except z3.Z3Exception:
                print(f"solver returned unknown ({reason}) before finding any schedule")
                return None
            # With nothing to optimize (SAT) or before the first schedule is found, the model
            # left after a timeout is just a partial guess; only return it if it is a real schedule.
            if not all(z3.is_true(mdl.eval(c, model_completion=True)) for c in self.opt.assertions()):
                print(f"solver returned unknown ({reason}) before finding any schedule")
                return None
            print(f"solver returned unknown ({reason}); returning best schedule found, not proven optimal")
        else:
            mdl = self.opt.model()
        result = self._result(mdl)
        result["optimal"] = status == z3.sat  # False = time ran out before optimality was proven
        return result

    def _result(self, mdl):
        """Read a schedule, u_t, P_t and its peak / energy out of a model."""
        if self.start_encoding is StartEncoding.BOOL_ONE_HOT:
            start = {jid: next(s for s, x in xs.items() if z3.is_true(mdl.eval(x, model_completion=True)))
                     for jid, xs in self.x.items()}
        else:
            start = {jid: mdl.eval(s, model_completion=True).as_long() for jid, s in self.start.items()}
        u = {t: _to_float(mdl.eval(self.u[t])) for t in self.T}
        if self.P:
            P = {t: _to_float(mdl.eval(self.P[t])) for t in self.T}
        else:  # power curve not encoded (UTILIZATION peak): evaluate the same curve afterwards
            P = {t: pwl_power(u[t]) for t in self.T}
        return {
            "start": start,  # job id -> chosen s (relative hour; add self.t0 for absolute)
            "u": u,
            "P": P,
            "p_max": max(P.values(), default=0.0),
            "u_max": max(u.values(), default=0.0),
            "E": sum(P.values()),
        }

    def _peak_of(self, mdl):
        """Exact peak of a model's schedule: max_t P_t (POWER) or max_t u_t (UTILIZATION)."""
        u_max = max((_to_fraction(mdl.eval(self.u[t])) for t in self.T), default=Fraction(0))
        if self.peak_metric is PeakMetric.UTILIZATION:
            return u_max
        # P is increasing in u, so max_t P(u_t) = P(max_t u_t); same curve as the encoded P_t
        return pwl_power_exact(u_max)

    def solve_bisection(self, precision=None):
        """Minimize the peak by bisection over SAT checks.

        Lower bound: no hour can be below the average load (total work / H) or below the
        largest single U, so u_max >= max(those); for POWER this is mapped through the curve.
        Upper bound: the peak of a first schedule found with no cap.
        Each step asks "is there a schedule with peak <= c?" for c = midpoint:
            sat     -> upper bound = the actual peak of the schedule found (often < c)
            unsat   -> lower bound = c
            unknown -> stop (that check hit timeout_ms) and return the best schedule so far.
        The model is built once; each cap is added with push/pop, so Z3 keeps what it learned.

        Returns the best schedule's result dict plus:
            lower_bound, upper_bound  the optimum peak is proven to lie in [lower, upper]
            optimal                   True when upper - lower <= precision
            checks                    list of (cap, status, seconds) for every SAT check
        """
        precision = Fraction(str(self.precision if precision is None else precision))
        if self.opt is None:
            self.build()
        opt = self.opt
        checks = []

        def check(cap):
            if cap is not None:
                opt.push()
                opt.add(self.peak <= _Q(cap))
            t = time.time()
            status = opt.check()
            mdl = opt.model() if status == z3.sat else None
            if cap is not None:
                opt.pop()
            checks.append((None if cap is None else float(cap), str(status), round(time.time() - t, 3)))
            return status, mdl

        status, mdl = check(None)
        if status != z3.sat:
            print("no feasible schedule" if status == z3.unsat else
                  f"first SAT check returned unknown ({opt.reason_unknown()})")
            return None
        best, hi = mdl, self._peak_of(mdl)
        # total CPU all jobs need
        work = sum((Fraction(v) for j in self.J for v in j.U), Fraction(0))
        # lower bound on peak util
        # work / self.H is the average load when spreading work evenly
        # compared with largest U used by a job
        u_lb = max([work / self.H] + [Fraction(v) for j in self.J for v in j.U])
        lo = u_lb if self.peak_metric is PeakMetric.UTILIZATION else pwl_power_exact(u_lb)

        while hi - lo > precision:
            mid = (lo + hi) / 2
            status, mdl = check(mid)
            if status == z3.sat:
                best, hi = mdl, self._peak_of(mdl)
            elif status == z3.unsat:
                lo = mid
            else:
                print(f"SAT check for peak <= {float(mid):.6f} returned unknown "
                      f"({opt.reason_unknown()}); stopping with gap {float(hi - lo):.6f}")
                break

        result = self._result(best)
        result.update(lower_bound=float(lo), upper_bound=float(hi), optimal=hi - lo <= precision,
                      checks=checks)
        return result


def _to_fraction(v):
    """Exact Fraction from a z3 rational value."""
    return Fraction(v.numerator_as_long(), v.denominator_as_long())


def _to_float(v):
    if z3.is_rational_value(v):
        return v.numerator_as_long() / v.denominator_as_long()
    return float(v.as_decimal(12).rstrip("?"))


if __name__ == "__main__":
    demo = [
        Job("a", A=0, U=[0.4, 0.4, 0.3]),
        Job("b", A=0, U=[0.3, 0.3]),
        Job("c", A=1, U=[0.3, 0.2]),
        Job("d", A=2, U=[0.5]),
    ]

    res = Optimize(demo, H=6, slack=3, objective=Objective.WEIGHTED, a=0.9).solve()
    print(Objective.WEIGHTED, res)
