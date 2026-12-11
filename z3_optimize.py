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
import math
import time
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

import z3

import collect_jobs

# ---- piecewise linear enconding of power curve ---------------------------------------------------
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
    ENERGY_BISECTION = "energy_bisection"  # minimize energy by bisection over SAT checks "E <= c"
    WEIGHTED_BISECTION = "weighted_bisection"  # minimize w_p * peak + w_e * E by bisection

# ---- variables for QF FD ---------------------------------------------------
# pseudo_boolean=True: every U is scaled by this and rounded down to an integer weight
PB_SCALE = 10 ** 6
# pseudo_boolean energy: coarser scale for the credit variables (keeps their bit counts small)
PB_ENERGY_SCALE = 10 ** 4

# objectives with nothing for OMT to minimize: built on a plain z3.Solver (yes/no checks)
BISECTION_OBJECTIVES = (Objective.SAT, Objective.PEAK_BISECTION, Objective.ENERGY_BISECTION,
                        Objective.WEIGHTED_BISECTION)


class StartEncoding(Enum):
    BOOL_ONE_HOT = "bool_one_hot"  # x_js Bool, exactly one true per job   (4)
    INTEGER = "integer"  # start_j Int with A_j <= start_j <= L_j


class TieBreak(Enum):
    EPSILON = "epsilon"  # add w_t * sum of starts to the (last) objective
    LEXICOGRAPHIC = "lexicographic"  # minimize sum of starts as a separate, final objective
    NONE = "none"  # no tie-break: any schedule optimal for the main objective(s)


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
        Objective.ENERGY_BISECTION - minimize total energy the same way, with SAT checks
                           "E <= c" starting from energy_lower_bound() (see
                           solve_energy_bisection).
        Objective.WEIGHTED_BISECTION - minimize w_p * peak + w_e * E the same way, with
                           SAT checks "w_p * peak + w_e * E <= c" (see
                           solve_weighted_bisection). No tie-break.
        Objective.PEAK / Objective.ENERGY, or a list of them in priority order,
                           e.g. [Objective.PEAK, Objective.ENERGY], solved
                           lexicographically (OMT), plus the tie-break.
    start_encoding: StartEncoding.BOOL_ONE_HOT (x_js) or StartEncoding.INTEGER (start_j).
    tie_break:      TieBreak.EPSILON (w_t * sum of starts added to the last objective)
                    or TieBreak.LEXICOGRAPHIC (sum of starts minimized after everything else)
                    or TieBreak.NONE.
    power_encoding: PowerEncoding.SEGMENT_BOOLEANS, .PIECEWISE or .MIN_LINEAR.
    peak_metric:    PeakMetric.POWER (minimize p_max / cap P_t <= a) or
                    PeakMetric.UTILIZATION (minimize u_max / cap u_t <= u*, with
                    u* = u_star(a) computed offline). Since P(u) is increasing, both give the
                    same PEAK schedule; with UTILIZATION the power curve is not encoded at all
                    unless the objective needs energy (ENERGY or WEIGHTED). In WEIGHTED, the
                    peak term becomes w_p * u_max, so the weights trade u (not P) against energy.
    a:      optional power cap, P_t <= a for all t                       (15)
    background: optional list of H fixed loads added to every u_t (jobs already placed
                elsewhere, e.g. earlier batches in solve_batched).
    precision:    PEAK_BISECTION / ENERGY_BISECTION / WEIGHTED_BISECTION only: the search stops once the best
                  schedule's value is proven within `precision` of the optimum (default
                  1e-3 = 3 decimals), in the units of what is minimized (P or u for the peak,
                  P-hours for energy).
    search:       how the *_BISECTION objectives pick the next cap c. "bisection" (default):
                  c = (lower + upper) / 2. "linear": c = upper - precision, a downward search
                  where almost every check is sat (finds a better schedule) until the final
                  unsat check proves the best schedule is within precision of the optimum.
    u_star_curve: with PeakMetric.UTILIZATION, which curve u* is computed from:
                  "exact" (2u - u^1.9, the spec's default) or "piecewise" (the model's PWL
                  curve, making u_t <= u* exactly equivalent to P_t <= a).
    pseudo_boolean: PEAK_BISECTION (with PeakMetric.UTILIZATION), ENERGY_BISECTION,
                  WEIGHTED_BISECTION or SAT,
                  one-hot starts only.
                  Builds a model with only the Bool starts x_js: every U is scaled by PB_SCALE
                  (1e6) and rounded down to an integer weight, so each hour's cap is a
                  pseudo-Boolean constraint sum w * x_js <= floor(c * 1e6), solved on Z3's
                  QF_FD (SAT-based) solver. Rounding down only loosens the caps, so unsat is
                  still a proof for the exact U; peaks are always re-evaluated exactly.
                  ENERGY_BISECTION uses E = m_1 W - sum_k D_k sum_t (u_t - b_k)^+ (see
                  _build_pb_energy), so "E <= C" becomes one PB constraint on credit bits.
    simplify:     if True, jobs with only one possible start (L_j = A_j) are fixed there and
                  moved into the background load before the model is built. Exact: the
                  optimum does not change, the solver just has fewer variables.
    simplify_tol: with simplify=True, also fix every job whose max U is below this value
                  at its arrival hour A_j (e.g. 1e-3). An approximation: those jobs can no
                  longer move, so the result may be (slightly) worse than the true optimum.
    slack:  hours a job may be delayed past its arrival (L_j = A_j + slack); only used
            for jobs without their own L (jobs from from_instance carry L)

    The encoding options can also be overridden per call: build(power_encoding=...).
    """

    def __init__(self, J, H, slack=0, objective=Objective.WEIGHTED, w_p=1.0, w_e=1.0, w_t=1e-4,
                 a=None, timeout_ms=None, start_encoding=StartEncoding.BOOL_ONE_HOT,
                 tie_break=TieBreak.EPSILON, power_encoding=PowerEncoding.SEGMENT_BOOLEANS,
                 peak_metric=PeakMetric.POWER, u_star_curve="exact", precision=1e-3, background=None,
                 simplify=False, simplify_tol=None, pseudo_boolean=False, search="bisection"):
        self.J = list(J)
        self.H = H
        self.T = range(H)
        self.slack = slack
        # normalize to either Objective.WEIGHTED / Objective.SAT or a tuple of PEAK/ENERGY
        if objective in (Objective.PEAK, Objective.ENERGY):
            objective = (objective,)
        if isinstance(objective, Objective):
            if objective not in (Objective.WEIGHTED, Objective.SAT, Objective.PEAK_BISECTION,
                                 Objective.ENERGY_BISECTION, Objective.WEIGHTED_BISECTION):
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
        self.precision = precision  # bisection: stop once upper - lower bound <= precision
        if search not in ("bisection", "linear"):
            raise ValueError("search must be 'bisection' or 'linear'")
        self.search = search
        # fixed CPU load per hour from jobs scheduled elsewhere (used by solve_batched); added to u_t
        self.background = [0.0] * H if background is None else [float(v) for v in background]
        if len(self.background) != H:
            raise ValueError(f"background must have one value per hour (H={H})")

        self.S = {}  # j -> S_j
        for j in self.J:
            # latest start: from the job if given (collect_jobs), else arrival + slack;
            # capped so the job still finishes inside the horizon
            L = min(j.A + slack if j.L is None else j.L, H - j.D)
            if j.A < 0 or L < j.A:
                raise ValueError(f"job {j.id} (A={j.A}, L={j.L}, D={j.D}) does not fit in H={H}")
            # possible start times for j
            self.S[j.id] = range(j.A, L + 1)

        # simplify: take jobs whose start is already decided out of the model and add their
        # load to the background, so the solver only sees the jobs it can actually move
        self.fixed_start = {}  # job id -> start of every job removed this way
        if simplify:
            free = []
            for j in self.J:
                no_choice = len(self.S[j.id]) == 1  # zero slack: exact, same optimum
                tiny = simplify_tol is not None and max(j.U) < simplify_tol  # approximation
                if no_choice or tiny:
                    s = self.S[j.id][0]  # = A_j
                    self.fixed_start[j.id] = s
                    for tau, v in enumerate(j.U):
                        self.background[s + tau] += float(v)
                else:
                    free.append(j)
            self.J = free

        # pseudo_boolean: pure Bool/PB model on Z3's QF_FD (SAT-based) solver, see _build_pb
        self.pseudo_boolean = pseudo_boolean
        if pseudo_boolean:
            if self.start_encoding is not StartEncoding.BOOL_ONE_HOT:
                raise ValueError("pseudo_boolean=True needs one-hot starts (StartEncoding.BOOL_ONE_HOT): "
                                 "QF_FD bit-blasts integer starts, which is far slower")
            if self.objective not in (Objective.PEAK_BISECTION, Objective.ENERGY_BISECTION,
                                      Objective.WEIGHTED_BISECTION, Objective.SAT):
                raise ValueError("pseudo_boolean=True supports Objective.PEAK_BISECTION, ENERGY_BISECTION, "
                                 "WEIGHTED_BISECTION and SAT only")
            if self.objective is Objective.PEAK_BISECTION and self.peak_metric is not PeakMetric.UTILIZATION:
                raise ValueError("pseudo_boolean=True with PEAK_BISECTION needs "
                                 "peak_metric=PeakMetric.UTILIZATION (no power curve in the model)")

        self.opt = None
        self._reset_vars()

    def _reset_vars(self):
        # one-hot bool starts / integer starts, utilizations, piecewise vars for u, power
        self.x, self.start, self.u, self.sigma, self.delta, self.P = {}, {}, {}, {}, {}, {}
        self.p_max = None
        self.peak = None
        self.E = None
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
        if self.background[t]:
            terms.append(z3.RealVal(self.background[t]))  # load of jobs fixed elsewhere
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
        """Build the solver: z3.Solver for SAT / bisection, z3.Optimize for OMT objectives.
        Any option passed here overrides the one from __init__."""
        if start_encoding is not None:
            self.start_encoding = StartEncoding(start_encoding)
        if tie_break is not None:
            self.tie_break = TieBreak(tie_break)
        if power_encoding is not None:
            self.power_encoding = PowerEncoding(power_encoding)
        if peak_metric is not None:
            self.peak_metric = PeakMetric(peak_metric)
        self._reset_vars()
        if self.pseudo_boolean:
            return self._build_pb()

        # SAT and the bisection searches only ask yes/no questions, so they use a plain
        # z3.Solver; z3.Optimize is only needed when there is something to minimize (OMT).
        if self.objective in BISECTION_OBJECTIVES:
            opt = z3.Solver()
        else:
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
        needs_power = (not by_util or self.objective in (Objective.WEIGHTED, Objective.ENERGY_BISECTION,
                                                         Objective.WEIGHTED_BISECTION)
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
        self.E = E  # total energy (ENERGY / ENERGY_BISECTION minimize it)
        # builds tie-breaker sum
        start_sum = self._start_sum()

        if self.objective in BISECTION_OBJECTIVES:
            goals = []  # bisection adds its caps itself, one SAT check at a time
        elif self.objective is Objective.WEIGHTED:  # (3)
            goals = [self.w_p * peak + self.w_e * E]
        else:  # lexicographic OMT over the priority list
            terms = {Objective.PEAK: peak, Objective.ENERGY: E}
            goals = [terms[o] for o in self.objective]

        if goals and self.tie_break is not TieBreak.NONE:
            if self.tie_break is TieBreak.EPSILON:
                goals[-1] = goals[-1] + self.w_t * start_sum
            else:
                goals.append(start_sum)
        # z3.Optimize treats multiple minimize() calls lexicographically, in order
        for g in goals:
            opt.minimize(g)

        self.opt = opt
        return self
# ---- functions converting to QF FD ---------------------------------------------------
    def _build_pb(self):
        """Pure pseudo-Boolean model on QF_FD: one-hot x_js, integer weights, u_t <= 1 (and the cap)."""
        opt = z3.SolverFor("QF_FD")
        if self.timeout_ms is not None:
            opt.set(timeout=self.timeout_ms)
        self.each_job_starts_exactly_once(opt)
        # hour t's load as (x_js, weight) pairs, weight = floor(U * PB_SCALE)
        self._pb_terms = {t: [] for t in self.T}
        for j in self.J:
            for s, x in self.x[j.id].items():
                for tau, v in enumerate(j.U):
                    w = math.floor(Fraction(v) * PB_SCALE)
                    if w > 0:
                        self._pb_terms[s + tau].append((x, w))
        self._pb_bg = [math.floor(Fraction(v) * PB_SCALE) for v in self.background]
        opt.add(*self._pb_caps(Fraction(1)))  # u_t <= 1   (14)
        if self.a is not None:
            cap_u = u_star(self.a, self.u_star_curve)
            if cap_u is not None:
                opt.add(*self._pb_caps(cap_u))  # u_t <= u*, i.e. P_t <= a
        self.opt = opt
        if self.objective in (Objective.ENERGY_BISECTION, Objective.WEIGHTED_BISECTION):
            self._build_pb_energy()
        if self.objective is Objective.WEIGHTED_BISECTION:
            self._build_pb_peak_term()
        return self

    def _build_pb_energy(self):
        """Energy as PB constraints, for "E <= C" checks (see _pb_energy_caps).

        P is concave piecewise linear, so P(u) = m_1 u - sum_k D_k (u - b_k)^+ with
        D_k = m_k - m_{k+1} > 0 and b_k = k / K. Summed over hours, with total work W fixed:
            E = m_1 W - sum_k D_k sum_t (u_t - b_k)^+,
        so E <= C  <=>  sum_k D_k sum_t (u_t - b_k)^+ >= m_1 W - C.
        Each (u_t - b_k)^+ is a credit v_tk (binary bits) with only an upper bound
        v_tk <= (u_t - b_k)^+ (an on-bit y_tk makes it 0 below b_k); the energy constraint
        pushes credits up, so no exact equality or segment ordering is needed. Load weights
        are rounded UP here and the target DOWN, so the check is a relaxation (unsat = proof).
        """
        S = PB_ENERGY_SCALE
        opt = self.opt
        up = {t: [] for t in self.T}  # hour t's load, weights ceil(U * S)
        for j in self.J:
            for s, x in self.x[j.id].items():
                for tau, v in enumerate(j.U):
                    w = math.ceil(Fraction(v) * S)
                    if w > 0:
                        up[s + tau].append((x, w))
        bg = [Fraction(v) for v in self.background]
        D = {k: int((_m[k] - _m[k + 1]) * 10 ** 4) for k in range(1, K)}  # slopes have 4 decimals
        self._pb_credit = []  # (literal, weight) terms of sum_k D_k sum_t v_tk
        self._pb_credit_const = 0  # credit that is the same in every schedule
        for t in self.T:
            bgc = math.ceil(bg[t] * S)
            u_max = min(bgc + sum(w for _, w in up[t]), S + len(up[t]))  # loose cap on u_t * S
            for k in range(1, K):
                bkS = int(Fraction(k, K) * S)
                vmax = u_max - bkS
                if vmax <= 0:
                    continue  # hour t can never reach b_k
                if not up[t]:  # no movable job can run in hour t: credit is a constant
                    self._pb_credit_const += D[k] * (bgc - bkS)
                    continue
                if bgc >= bkS:  # fixed load alone passes b_k: credit = (bg - b_k) + load, linear
                    self._pb_credit_const += D[k] * (bgc - bkS)
                    self._pb_credit += [(x, D[k] * w) for x, w in up[t]]
                    continue
                # QF-FD doesn't actually have integer values so have to encode in binary
                bits = [(z3.Bool(f"v_{t}_{k}_{i}"), 2 ** i) for i in range(vmax.bit_length())]
                y = z3.Bool(f"y_{t}_{k}")
                opt.add(z3.PbLe(bits + [(y, -vmax)], 0))  # v <= vmax * y
                M = vmax + bkS  # y false: the next constraint is always satisfied
                opt.add(z3.PbLe(bits + [(x, -w) for x, w in up[t]] + [(y, M)], bgc - bkS + M))  # y -> v <= u_t - b_k
                self._pb_credit += [(b, D[k] * c) for b, c in bits]
        self._pb_W = sum((Fraction(v) for j in self.J for v in j.U), Fraction(0)) + sum(bg)

    def _build_pb_peak_term(self):
        """Peak term for WEIGHTED_BISECTION, on the same scale as the energy credits.

        An integer z (binary bits) with z >= u_t * S for every hour (weights rounded down) is
        the peak utilization. With PeakMetric.UTILIZATION the peak term is z itself; with POWER
        it is P(z) = m_1 z - sum_k D_k (z - b_k)^+, written with credit bits exactly like energy.
        The weighted check charges the peak term, so the solver keeps z as small as it can.
        """
        S = PB_ENERGY_SCALE
        opt = self.opt
        down = {t: [] for t in self.T}  # floor weights: z may come out slightly low (relaxation)
        for j in self.J:
            for s, x in self.x[j.id].items():
                for tau, v in enumerate(j.U):
                    w = math.floor(Fraction(v) * S)
                    if w > 0:
                        down[s + tau].append((x, w))
        zbits = [(z3.Bool(f"zpk_{i}"), 2 ** i) for i in range(S.bit_length())]
        for t in self.T:  # z >= u_t:  sum w x - z <= -bg_t
            bgf = math.floor(Fraction(self.background[t]) * S)
            opt.add(z3.PbLe(down[t] + [(b, -c) for b, c in zbits], -bgf))
        # peak term (scaled by S * 1e4, like the credits): list of (literal, weight)
        if self.peak_metric is PeakMetric.UTILIZATION:
            self._pb_peak = [(b, c * 10 ** 4) for b, c in zbits]
        else:
            D = {k: int((_m[k] - _m[k + 1]) * 10 ** 4) for k in range(1, K)}
            m1 = int(_m[1] * 10 ** 4)
            self._pb_peak = [(b, m1 * c) for b, c in zbits]
            for k in range(1, K):
                bkS = int(Fraction(k, K) * S)
                vmax = S - bkS
                bits = [(z3.Bool(f"vpk_{k}_{i}"), 2 ** i) for i in range(vmax.bit_length())]
                y = z3.Bool(f"ypk_{k}")
                opt.add(z3.PbLe(bits + [(y, -vmax)], 0))  # v <= vmax * y
                M = vmax + bkS
                opt.add(z3.PbLe(bits + [(b, -c) for b, c in zbits] + [(y, M)], -bkS + M))  # y -> v <= z - b_k
                self._pb_peak += [(b, -D[k] * c) for b, c in bits]

    def _pb_weighted_caps(self, C):
        """PB constraint for "w_p * peak + w_e * E <= C", everything scaled by S * 1e4.

        With w_p = a/d, w_e = b/d:  a * peak + b * (m_1 W - credits) <= d * C, i.e.
        a * peak - b * credits <= d * C - b * m_1 W  (right side rounded down; the left side
        only ever under-counts, so the check stays a relaxation).
        """
        wp, we = Fraction(str(self.w_p)), Fraction(str(self.w_e))
        d = wp.denominator * we.denominator // math.gcd(wp.denominator, we.denominator)
        a, b = int(wp * d), int(we * d)
        unit = PB_ENERGY_SCALE * 10 ** 4
        rhs = math.floor((d * Fraction(C) - b * _m[1] * self._pb_W) * unit) + b * self._pb_credit_const
        terms = [(lit, a * w) for lit, w in self._pb_peak] + [(lit, -b * w) for lit, w in self._pb_credit]
        return [z3.PbLe(terms, rhs)]

    def _pb_energy_caps(self, C):
        """PB constraint for "E <= C": credits >= m_1 W - C (target rounded down)."""
        rhs = math.floor((_m[1] * self._pb_W - Fraction(C)) * PB_ENERGY_SCALE * 10 ** 4) - self._pb_credit_const
        return [z3.PbGe(self._pb_credit, rhs)] if rhs > 0 and self._pb_credit else (
            [] if rhs <= 0 else [z3.BoolVal(False)])

    def _pb_caps(self, c):
        """PB constraints "u_t <= c" for every hour (weights rounded down, so never too strict)."""
        k = math.floor(Fraction(c) * PB_SCALE)
        caps = []
        for t in self.T:
            if self._pb_terms[t]:
                caps.append(z3.PbLe(self._pb_terms[t], k - self._pb_bg[t]))
            elif self._pb_bg[t] > k:
                caps.append(z3.BoolVal(False))  # fixed load alone is already over the cap
        return caps

    def _exact_u(self, start):
        """Exact u_t (Fractions) of a schedule {job id: start}, background included."""
        u = [Fraction(v) for v in self.background]
        for j in self.J:
            for tau, v in enumerate(j.U):
                u[start[j.id] + tau] += Fraction(v)
        return u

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
        if self.objective is Objective.ENERGY_BISECTION:
            return self.solve_energy_bisection()
        if self.objective is Objective.WEIGHTED_BISECTION:
            return self.solve_weighted_bisection()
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
        start = {**self.fixed_start, **start}  # jobs taken out by simplify keep their fixed start
        if self.pseudo_boolean:  # no u_t variables: compute the loads from the starts
            u = {t: float(v) for t, v in enumerate(self._exact_u(start))}
        else:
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
        if self.pseudo_boolean:
            start = {jid: next(s for s, x in xs.items() if z3.is_true(mdl.eval(x, model_completion=True)))
                     for jid, xs in self.x.items()}
            u_max = max(self._exact_u(start), default=Fraction(0))
            return u_max if self.peak_metric is PeakMetric.UTILIZATION else pwl_power_exact(u_max)
        u_max = max((_to_fraction(mdl.eval(self.u[t])) for t in self.T), default=Fraction(0))
        if self.peak_metric is PeakMetric.UTILIZATION:
            return u_max
        # P is increasing in u, so max_t P(u_t) = P(max_t u_t); same curve as the encoded P_t
        return pwl_power_exact(u_max)

# ---- bisection ---------------------------------------------------
    def solve_bisection(self, precision=None):
        """Minimize the peak by bisection over SAT checks "peak <= c" (see _bisect).

        Lower bound: no hour can be below the average load (total work / H) or below the
        largest single U, so u_max >= max(those); for POWER this is mapped through the curve.
        Upper bound: the peak of a first schedule found with no cap.
        """
        if self.opt is None:
            self.build()
        target = self._pb_caps if self.pseudo_boolean else self.peak
        return self._bisect(target, self._peak_of, self.peak_lower_bound, "peak", precision)

    def peak_lower_bound(self):
        """Lower bound on the peak (u_max, or p_max for POWER) over all feasible schedules."""
        bg = [Fraction(v) for v in self.background]
        # total CPU all jobs need (plus any fixed background load)
        work = sum((Fraction(v) for j in self.J for v in j.U), Fraction(0)) + sum(bg)
        # lower bound on peak util
        # work / self.H is the average load when spreading work evenly
        # compared with largest U used by a job (and the largest fixed background hour)
        u_lb = max([work / self.H] + [Fraction(v) for j in self.J for v in j.U] + bg)
        return u_lb if self.peak_metric is PeakMetric.UTILIZATION else pwl_power_exact(u_lb)

    def solve_energy_bisection(self, precision=None):
        """Minimize total energy E = sum_t P_t by bisection over SAT checks "E <= c" (see _bisect).

        Lower bound: energy_lower_bound() (max of W, packed and compulsory-part bounds).
        Upper bound: the energy of a first schedule found with no cap.
        """
        if self.opt is None:
            self.build()
        target = self._pb_energy_caps if self.pseudo_boolean else self.E
        return self._bisect(target, self._energy_of, self.energy_lower_bound, "energy", precision)

    def _bisect(self, target, value_of, lower_bound, name, precision=None):
        """Minimize `target` by bisection over SAT checks "target <= c".

        Each step asks "is there a schedule with target <= c?" for c = midpoint:
            sat     -> upper bound = the actual value of the schedule found (often < c)
            unsat   -> lower bound = c
            unknown -> stop (that check hit timeout_ms) and return the best schedule so far.
        The model is built once; each cap is added with push/pop, so Z3 keeps what it learned.

        Returns the best schedule's result dict plus:
            lower_bound, upper_bound  the optimum is proven to lie in [lower, upper]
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
                # target is a term (add "target <= cap") or a function returning the cap constraints
                opt.add(*(target(cap) if callable(target) else [target <= _Q(cap)]))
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
        best, hi = mdl, value_of(mdl)
        lo = min(lower_bound(), hi)

        while hi - lo > precision:
            # bisection: midpoint; linear: just below the best schedule found so far
            mid = hi - precision if self.search == "linear" else (lo + hi) / 2
            status, mdl = check(mid)
            if status == z3.sat:
                v = value_of(mdl)
                if v >= hi:  # no progress (only possible from PB rounding); stop rather than loop
                    break
                best, hi = mdl, v
            elif status == z3.unsat:
                lo = mid
            else:
                print(f"SAT check for {name} <= {float(mid):.6f} returned unknown "
                      f"({opt.reason_unknown()}); stopping with gap {float(hi - lo):.6f}")
                break

        result = self._result(best)
        result.update(lower_bound=float(lo), upper_bound=float(hi), optimal=hi - lo <= precision,
                      checks=checks)
        return result

    def solve_weighted_bisection(self, precision=None):
        """Minimize f = w_p * peak + w_e * E by bisection over SAT checks "f <= c" (see _bisect).

        peak is p_max, or u_max with PeakMetric.UTILIZATION, as for Objective.WEIGHTED.
        Lower bound: w_p * peak_lower_bound() + w_e * energy_lower_bound() (each term bounded
        on its own, so looser than either bound alone). Upper bound: f of a first schedule.
        """
        w_p, w_e = Fraction(str(self.w_p)), Fraction(str(self.w_e))
        if self.opt is None:
            self.build()
        target = self._pb_weighted_caps if self.pseudo_boolean else _Q(w_p) * self.peak + _Q(w_e) * self.E
        return self._bisect(target,
                            lambda mdl: w_p * self._peak_of(mdl) + w_e * self._energy_of(mdl),
                            lambda: w_p * self.peak_lower_bound() + w_e * self.energy_lower_bound(),
                            "weighted", precision)

    def _energy_of(self, mdl):
        """Exact energy of a model's schedule, sum_t P(u_t) on the encoded piecewise curve."""
        if self.pseudo_boolean:
            start = {jid: next(s for s, x in xs.items() if z3.is_true(mdl.eval(x, model_completion=True)))
                     for jid, xs in self.x.items()}
            return sum((pwl_power_exact(v) for v in self._exact_u(start)), Fraction(0))
        return sum((pwl_power_exact(_to_fraction(mdl.eval(self.u[t]))) for t in self.T), Fraction(0))

    def energy_lower_bound(self):
        """Lower bound on E = sum_t P(u_t) over all feasible schedules (exact Fraction).

        P is concave and increasing with P(0) = 0 and P(1) = 1, and total work
        W = sum_j sum_tau U_j,tau is the same in every schedule. Max of:
          W           P(u) >= u for all u (the chord from 0 to 1 lies below a concave curve).
          packed      floor(W) * P(1) + P(W - floor(W)): the minimum of sum_t P(u_t) over
                      sum_t u_t = W, 0 <= u_t <= 1 (all work stacked into full hours).
          compulsory  hour t must hold job j for every allowed start when
                      L_j <= t <= A_j + D_j - 1 (load c_t, at least the smallest U it could be).
                      Pay P(c_t) for it; any further e in hour t costs >= e (1 - P(c_t)) / (1 - c_t)
                      (a concave curve's chords get flatter further right), so place the
                      remaining work in the hours with the lowest such rate first.
        """
        bg = [Fraction(v) for v in self.background]  # fixed load counts as compulsory
        W = sum((Fraction(v) for j in self.J for v in j.U), Fraction(0)) + sum(bg)
        fl = int(W)
        packed = fl * pwl_power_exact(Fraction(1)) + pwl_power_exact(W - fl)

        comp = list(bg)
        for j in self.J:
            L = self.S[j.id][-1]
            for t in range(L, j.A + j.D):
                comp[t] += min(Fraction(j.U[t - s]) for s in self.S[j.id])
        remaining = W - sum(comp)
        rates = sorted(((1 - pwl_power_exact(c)) / (1 - c), 1 - c) for c in comp if c < 1)
        extra = Fraction(0)
        for rate, room in rates:
            if remaining <= 0:
                break
            take = min(room, remaining)
            extra += take * rate
            remaining -= take
        compulsory = sum((pwl_power_exact(c) for c in comp), Fraction(0)) + extra

        return max(W, packed, compulsory)


def _to_fraction(v):
    """Exact Fraction from a z3 rational value."""
    return Fraction(v.numerator_as_long(), v.denominator_as_long())


def _to_float(v):
    if z3.is_rational_value(v):
        return v.numerator_as_long() / v.denominator_as_long()
    return float(v.as_decimal(12).rstrip("?"))


# ---- batched heuristic ---------------------------------------------------


def evaluate_schedule(J, H, start):
    """u_t, P_t (piecewise curve), peak and energy of a full schedule {job id: start hour}."""
    u = [0.0] * H
    for j in J:
        for tau, v in enumerate(j.U):
            u[start[j.id] + tau] += v
    P = [pwl_power(x) for x in u]
    return {"start": dict(start), "u": dict(enumerate(u)), "P": dict(enumerate(P)),
            "u_max": max(u, default=0.0), "p_max": max(P, default=0.0), "E": sum(P)}


def _score(res, objective, peak_metric, w_p, w_e):
    """What the batched heuristic tries to lower, as a tuple compared lexicographically."""
    peak = res["u_max"] if peak_metric is PeakMetric.UTILIZATION else res["p_max"]
    if objective in (Objective.WEIGHTED, Objective.WEIGHTED_BISECTION):
        return (w_p * peak + w_e * res["E"],)
    if objective in (Objective.PEAK, Objective.PEAK_BISECTION):
        return (peak, res["E"])
    if objective in (Objective.ENERGY, Objective.ENERGY_BISECTION):
        return (res["E"], peak)
    if isinstance(objective, (list, tuple)):
        vals = {Objective.PEAK: peak, Objective.ENERGY: res["E"]}
        return tuple(vals[o] for o in objective)
    return (0.0,)  # SAT: any feasible schedule is as good as any other


def solve_batched(J, H, batch_size=10, improve_rounds=0, time_budget_s=None,
                  verbose=True, **kwargs):
    """Heuristic: schedule the jobs a batch at a time with Z3, then optionally improve.

    1. Sort the jobs by total CPU, largest first (so the jobs that matter most get the best
       hours) and cut them into batches.
    2. Solve each batch with Optimize(**kwargs) (any objective / encoding / bisection),
       with every job from earlier batches fixed and passed in as background load.
    3. improve_rounds > 0: re-solve each batch with all other jobs fixed, keeping the new
       placement only if the overall score improves (stops early at time_budget_s).

    simplify=True (and optionally simplify_tol, see Optimize) is applied once, up front:
    the jobs it fixes are placed before the first batch, so every batch sees their load as
    background, and only the remaining free jobs are cut into batches.

    Not optimal in general: a batch cannot move jobs that were already fixed. Returns None
    if some batch has no feasible placement.

    Extra result keys: batches (job ids per batch), history (score after each step), time.
    """
    t_start = time.time()
    J = list(J)
    objective = kwargs.get("objective", Objective.WEIGHTED)
    peak_metric = PeakMetric(kwargs.get("peak_metric", PeakMetric.POWER))
    w_p, w_e = kwargs.get("w_p", 1.0), kwargs.get("w_e", 1.0)
    simplify, simplify_tol = kwargs.pop("simplify", False), kwargs.pop("simplify_tol", None)

    # simplify once for the whole instance: fixed jobs start out placed, the rest get batched
    fixed = {}
    if simplify:
        fixed = Optimize(J, H, slack=kwargs.get("slack", 0), simplify=True,
                         simplify_tol=simplify_tol).fixed_start
        if verbose:
            print(f"simplify: fixed {len(fixed)} of {len(J)} jobs up front")
    free = [j for j in J if j.id not in fixed]

    free.sort(key=lambda j: -sum(j.U))  # largest total CPU first
    batches = [free[i:i + batch_size] for i in range(0, len(free), batch_size)]

    def load_of(jobs, start):
        bg = [0.0] * H
        for j in jobs:
            for tau, v in enumerate(j.U):
                bg[start[j.id] + tau] += v
        return bg

    def solve_batch(batch, background):
        res = Optimize(batch, H, background=background, **kwargs).solve()
        return None if res is None else {j.id: res["start"][j.id] for j in batch}

    # 1-2: greedy pass, batch by batch. If a batch cannot be placed around the jobs already
    # fixed (e.g. ENERGY packed an earlier batch up to u = 1 in hours this batch needs), un-fix
    # the previous batch and solve the two together, going further back if needed.
    start, history, groups = dict(fixed), [], []  # fixed jobs are never un-fixed by repair
    for k, batch in enumerate(batches):
        unfixed = list(batch)
        while True:
            placed = [j for j in J if j.id in start]
            starts = solve_batch(unfixed, load_of(placed, start))
            if starts is not None:
                break
            if not groups:
                print(f"no feasible placement for batch {k + 1}/{len(batches)}, even with all "
                      f"earlier batches re-solved together")
                return None
            prev = groups.pop()
            for j in prev:
                del start[j.id]
            unfixed = prev + unfixed
            if verbose:
                print(f"batch {k + 1} did not fit; re-solving it together with the previous "
                      f"{len(unfixed) - len(batch)} jobs")
        start.update(starts)
        groups.append(unfixed)
    batches = groups  # improvement passes re-solve the (possibly merged) groups
    best = evaluate_schedule(J, H, start)
    best_score = _score(best, objective, peak_metric, w_p, w_e)
    history.append(("greedy", best_score))
    if verbose:
        print(f"greedy pass: score={best_score} ({time.time() - t_start:.1f}s)")

    # 3: improvement passes (re-solve one batch at a time, everything else fixed)
    for rnd in range(improve_rounds):
        improved = False
        for k, batch in enumerate(batches):
            if time_budget_s is not None and time.time() - t_start > time_budget_s:
                break
            ids = {j.id for j in batch}
            others = [j for j in J if j.id not in ids]
            starts = solve_batch(batch, load_of(others, start))
            if starts is None:
                continue
            trial = dict(start, **starts)
            res = evaluate_schedule(J, H, trial)
            sc = _score(res, objective, peak_metric, w_p, w_e)
            if sc < best_score:
                start, best, best_score, improved = trial, res, sc, True
        history.append((f"round {rnd + 1}", best_score))
        if verbose:
            print(f"improvement round {rnd + 1}: score={best_score} ({time.time() - t_start:.1f}s)")
        if not improved or (time_budget_s is not None and time.time() - t_start > time_budget_s):
            break

    best.update(batches=[[j.id for j in b] for b in batches], history=history,
                optimal=False, time=time.time() - t_start)
    return best


def main(argv=None):
    """Command line: python z3_optimize.py INSTANCE --objective peak|energy|weighted|sat [options]."""
    import argparse
    import json

    p = argparse.ArgumentParser(
        description="Schedule jobs with Z3 (QF_FD pseudo-Boolean encoding by default).")
    p.add_argument("instance", nargs="?", help="instance JSON, e.g. job_subsets/level_05_n50.json")
    p.add_argument("--objective", choices=["peak", "energy", "weighted", "sat"], default="peak")
    p.add_argument("--batched", action="store_true", help="use the batched heuristic")
    p.add_argument("--batch-size", type=int,
                   help="jobs per batch (default: 7 for peak, 2 otherwise)")
    p.add_argument("--search", choices=["bisection", "linear"],
                   help="how the next target is picked (default: bisection for peak, "
                        "linear for weighted and for batched energy)")
    p.add_argument("--w-p", type=float, default=0.5, help="peak weight for --objective weighted")
    p.add_argument("--w-e", type=float, default=0.5, help="energy weight for --objective weighted")
    p.add_argument("--cap", type=float, help="power cap a: P_t <= a in every hour")
    p.add_argument("--cap-curve", choices=["piecewise", "exact"], default="piecewise",
                   help="curve used to turn the power cap into a utilization cap")
    p.add_argument("--timeout-ms", type=int,
                   help="time limit per solver check (default: 15000 full, 2000 batched)")
    p.add_argument("--seed", type=int, help="Z3 random seed")
    p.add_argument("--no-pb", action="store_true",
                   help="real-arithmetic encoding instead of QF_FD (much slower)")
    p.add_argument("--no-simplify", action="store_true", help="do not pre-fix zero-slack jobs")
    p.add_argument("--out", help="write the result (schedule included) to this JSON file")
    p.add_argument("--quiet", action="store_true", help="hide solver progress messages")
    p.add_argument("--demo", action="store_true", help="run the small built-in 4-job example")
    args = p.parse_args(argv)

    if args.demo:
        demo = [Job("a", A=0, U=[0.4, 0.4, 0.3]), Job("b", A=0, U=[0.3, 0.3]),
                Job("c", A=1, U=[0.3, 0.2]), Job("d", A=2, U=[0.5])]
        print(Optimize(demo, H=6, slack=3, objective=Objective.WEIGHTED, a=0.9).solve())
        return 0
    if args.instance is None:
        p.error("an instance file is required (or use --demo)")

    if args.seed is not None:
        z3.set_param("sat.random_seed", args.seed)
        z3.set_param("smt.random_seed", args.seed)

    pb = not args.no_pb
    kw = {"pseudo_boolean": pb, "simplify": not args.no_simplify,
          "timeout_ms": args.timeout_ms or (2000 if args.batched else 15000)}
    if args.objective == "peak":
        kw.update(objective=Objective.PEAK_BISECTION, peak_metric=PeakMetric.UTILIZATION)
    elif args.objective == "energy":
        kw.update(objective=Objective.ENERGY_BISECTION)
    elif args.objective == "weighted":
        kw.update(objective=Objective.WEIGHTED_BISECTION, w_p=args.w_p, w_e=args.w_e,
                  peak_metric=PeakMetric.POWER)
    else:
        kw.update(objective=Objective.SAT)
    if args.objective != "sat":
        default_search = "linear" if args.objective == "weighted" or (
            args.batched and args.objective == "energy") else "bisection"
        kw["search"] = args.search or default_search
    if args.cap is not None:
        kw.update(a=args.cap, u_star_curve=args.cap_curve)

    import contextlib
    import io
    log = io.StringIO()
    with contextlib.redirect_stdout(log):  # solver messages, shown below unless --quiet
        t = time.time()
        if args.batched:
            if args.objective == "sat":
                p.error("--batched needs an objective to optimize (peak, energy or weighted)")
            J = Optimize.from_instance(args.instance).J
            r = solve_batched(J, collect_jobs.H, verbose=not args.quiet,
                              batch_size=args.batch_size or (7 if args.objective == "peak" else 2),
                              **kw)
        else:
            r = Optimize.from_instance(args.instance, **kw).solve()
        elapsed = time.time() - t
    unsat = r is None and "no feasible" in log.getvalue()  # proven: no schedule exists
    if not args.quiet and not unsat:
        print(log.getvalue(), end="")

    if r is None:
        if unsat:
            print("UNSAT")
            print(f"{'time_s':12} {round(elapsed, 3)}")
            return 0
        print("no schedule found (timed out before finding one)")  # feasibility unknown
        return 1
    summary = {"objective": args.objective, "mode": "batched" if args.batched else "full",
               "p_max": r["p_max"], "u_max": r["u_max"], "E": r["E"],
               "weighted": args.w_p * r["p_max"] + args.w_e * r["E"],
               "optimal": bool(r.get("optimal", False)), "time_s": round(elapsed, 3)}
    # proven range: only worth showing when bisection stopped (timeout) before converging
    if kw.get("search") == "bisection" and not args.batched and not r.get("optimal", False):
        for k in ("lower_bound", "upper_bound"):
            if k in r:
                summary[k] = r[k]
    if args.objective == "sat":  # nothing was optimized
        del summary["weighted"], summary["optimal"]
    for k, v in summary.items():
        print(f"{k:12} {v}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(summary, start=r["start"], u=r["u"], P=r["P"]), f, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
