#!/usr/bin/env bash
# Compare z3, optimathsat, cvc5 and gurobi on the segment-boolean encoding, power cap 0.8.
# Experiments (time limit, instances). 60 jobs has no schedule under the power cap: only sat runs it.
#   balanced  60 s, 10-50 jobs: minimize 0.5 * peak + 0.5 * energy + W_T * (sum of start hours).
#             Measures the gap to the optimum: each method returns the best schedule it has after
#             the limit (status "best"; "ok" = proven optimal). optimathsat and z3 stop themselves
#             (internal limit); cvc5 prints every improvement and the shell stops it, keeping the
#             last one; gurobi (milliseconds) has only the shell's timeout.
#   balanced  300 s, 10 jobs: the same, for the run time on 10 jobs.
#   peak      300 s, 10-50 jobs: minimize peak power (no tie-break), exact optimum. Measures run
#             time; a run that hits the limit is "error". The shell's timeout stops the run.
#   sat       60 s, 10-60 jobs: no objective, any feasible schedule (60 jobs: proving there is none).
#             Run time, shell timeout.
# Every method gets the same weights and W_T. Z3 runs the full model: no QF_FD, no simplify,
# no batching. Each method runs RUNS times per instance. All rows go to one CSV,
# results/compare/all.csv (with a time_limit_s column); plot it with plot_compare.py.
#
#   ./compare.sh                       # detaches itself: safe to close the ssh session
#   tail -f results/compare_results/compare.log
#
# Stop it with: kill -- -$(cat results/compare_results/compare.pid)

set -u
cd "$(dirname "$0")"

if [ -x venv/bin/python ]; then DEFAULT_PYTHON=venv/bin/python; else DEFAULT_PYTHON=.venv/bin/python; fi
PYTHON=${PYTHON:-$DEFAULT_PYTHON}
GRACE=30  # balanced: the shell stops a method with an internal limit only if it overruns by this much
RUNS=${RUNS:-3}
W_T=${W_T:-0.0001}
OUT_DIR=${OUT_DIR:-results/compare_results}  # logs
CSV=${CSV:-results/compare/all.csv}
METHODS="z3 optimathsat cvc5 gurobi"
NCORES=${NCORES:-3}
J=job_subsets
# experiment, time limit (s), instances
EXPERIMENTS=(
    "balanced 60 $J/level_01_n10.json $J/level_02_n20.json $J/level_03_n30.json $J/level_04_n40.json $J/level_05_n50.json"
    "balanced 300 $J/level_01_n10.json"
    "peak 300 $J/level_01_n10.json $J/level_02_n20.json $J/level_03_n30.json $J/level_04_n40.json $J/level_05_n50.json"
    "sat 60 $J/level_01_n10.json $J/level_02_n20.json $J/level_03_n30.json $J/level_04_n40.json $J/level_05_n50.json $J/level_06_n60.json"
)

mkdir -p "$OUT_DIR" "$(dirname "$CSV")"

# Re-launch detached from the terminal (new session, no SIGHUP) unless already done
if [ "${COMPARE_DETACHED:-}" != 1 ]; then
    COMPARE_DETACHED=1 nohup setsid "$0" "$@" > "$OUT_DIR/compare.log" 2>&1 < /dev/null &
    echo $! > "$OUT_DIR/compare.pid"
    echo "Started in background (pid $!). Log: $OUT_DIR/compare.log  CSV: $CSV"
    exit 0
fi

command_for() {  # experiment method instance time_limit -> solver command
    local z3="$PYTHON z3_optimize.py $3 --cap 0.8 --no-qffd --no-simplify --timeout-ms $(($4 * 1000)) --quiet"
    case "$1" in
        peak)
            case "$2" in
                z3)          echo "$z3 --objective weighted --omt --w-p 1 --w-e 0 --w-t 0" ;;
                optimathsat) echo "$PYTHON optisolver.py $3 0 peak" ;;
                cvc5)        echo "$PYTHON cvc5-gurobi.py $3 cvc5 0 peak" ;;
                gurobi)      echo "$PYTHON cvc5-gurobi.py $3 gurobi 0 peak" ;;
            esac ;;
        sat)
            case "$2" in
                z3)          echo "$z3 --objective sat" ;;
                optimathsat) echo "$PYTHON optisolver.py $3 sat" ;;
                cvc5)        echo "$PYTHON cvc5-gurobi.py $3 cvc5-sat" ;;
                gurobi)      echo "$PYTHON cvc5-gurobi.py $3 gurobi-sat" ;;
            esac ;;
        balanced)
            case "$2" in
                z3)          echo "$z3 --objective weighted --omt --w-p 0.5 --w-e 0.5 --w-t $W_T" ;;
                optimathsat) echo "$PYTHON optisolver.py $3 $W_T balanced segment_boolean $4" ;;
                cvc5)        echo "$PYTHON cvc5-gurobi.py $3 cvc5 $W_T balanced" ;;
                gurobi)      echo "$PYTHON cvc5-gurobi.py $3 gurobi $W_T balanced" ;;
            esac ;;
    esac
}

export OMP_NUM_THREADS=1  # no hidden extra threads

# One run -> one row file. Args: experiment time_limit method instance njobs run core
run_one() {
    local exp timeout method instance njobs run core log row start code total result limit status
    exp=$1; timeout=$2; method=$3; instance=$4; njobs=$5; run=$6; core=$7
    log="$OUT_DIR/${exp}_${timeout}s_${method}_n${njobs}_run${run}.log"
    row="$ROWS/${exp}_${timeout}s_$(printf '%03d' "$njobs")_${method}_${run}.csv"
    # balanced: methods with an internal limit (optimathsat, z3) get GRACE extra seconds before the shell stops them
    limit=$timeout
    [ "$exp" = balanced ] && { [ "$method" = optimathsat ] || [ "$method" = z3 ]; } && limit=$((timeout + GRACE))
    echo "[$(date '+%F %T')] start $exp ${timeout}s $method njobs=$njobs run $run/$RUNS (core $core)"

    start=$(date +%s.%N)
    # -k: SIGKILL if the solver ignores SIGTERM 30 s after the limit
    taskset -c "$core" timeout -k 30 "$limit" $(command_for "$exp" "$method" "$instance" "$timeout") > "$log" 2>&1
    code=$?
    total=$(awk -v s="$start" -v e="$(date +%s.%N)" 'BEGIN { printf "%.3f", e - s }')

    result=$(grep '^RESULT,' "$log" | tail -n 1)
    if [ "${result#RESULT,ok,}" != "$result" ]; then
        echo "$exp,$timeout,$method,$njobs,$run,ok,$total,${result#RESULT,ok,}" > "$row"; status="ok: ${result#RESULT,ok,}"
    elif [ "$exp" = balanced ] && [ "${result#RESULT,best,}" != "$result" ]; then
        # best schedule found when time ran out (not proven optimal)
        echo "$exp,$timeout,$method,$njobs,$run,best,$total,${result#RESULT,best,}" > "$row"; status="best: ${result#RESULT,best,}"
    elif [ "$code" -eq 124 ] || [ "$code" -eq 137 ] || [ "${result#RESULT,best,}" != "$result" ]; then
        echo "$exp,$timeout,$method,$njobs,$run,error,$timeout,,,," > "$row"; status="timeout"
    else
        echo "$exp,$timeout,$method,$njobs,$run,error,$total,,,," > "$row"; status="error (exit $code, see $log)"
    fi
    echo "[$(date '+%F %T')] done  $exp ${timeout}s $method njobs=$njobs run $run: $status"
}

ROWS="$OUT_DIR/rows"
rm -rf "$ROWS"; mkdir -p "$ROWS"

# task list: "experiment time_limit method instance njobs run"
TASKS=()
for line in "${EXPERIMENTS[@]}"; do
    read -r exp timeout instances <<< "$line"
    for instance in $instances; do
        njobs=$($PYTHON -c "import json,sys; print(len(json.load(open(sys.argv[1]))['jobs']))" "$instance")
        for method in $METHODS; do
            for run in $(seq 1 "$RUNS"); do
                TASKS+=("$exp $timeout $method $instance $njobs $run")
            done
        done
    done
done

# Every run goes through NCORES workers, each pinned to its own core (CPUs 0..NCORES-1).
# Worker w runs tasks w, w + NCORES, ... one after another on core w.
echo "[$(date '+%F %T')] ${#TASKS[@]} runs on $NCORES cores, PYTHON=$PYTHON"
for worker in $(seq 0 $((NCORES - 1))); do
    (
        for i in $(seq "$worker" "$NCORES" $((${#TASKS[@]} - 1))); do
            run_one ${TASKS[$i]} "$worker"
        done
    ) &
done
wait

echo "experiment,time_limit_s,method,njobs,run,status,total_time_s,solve_time_s,objective,peak_power,total_energy" > "$CSV"
cat "$ROWS"/*.csv >> "$CSV"
echo "[$(date '+%F %T')] COMPARE.SH FINISHED: ALL RUNS DONE. Results: $CSV"
