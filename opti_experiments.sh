#!/usr/bin/env bash
# Local runner (not pushed) for optisolver.py's experiments (tiebreak, encoding, bounded).
# Repeats them RUNS times: repeat r goes on core r-1, experiments one after another.
# tiebreak and encoding: one call per solve, each stopped from outside after TIMEOUT seconds
# (recorded as "timeout"). bounded stops its own solves. Detaches itself, so it keeps running
# after closing ssh. Results: results/opti_results/<experiment>_run<r>.csv
#
#   ./opti_experiments.sh
#   tail -f results/opti_results/opti.log
#   kill -- -$(cat results/opti_results/opti.pid)      # stop everything
# Then: venv/bin/python plot_opti.py

cd "$(dirname "$0")"
if [ -x venv/bin/python ]; then PYTHON=venv/bin/python; else PYTHON=.venv/bin/python; fi
RUNS=${RUNS:-3}
TIMEOUT=${TIMEOUT:-60}
ENCODINGS="ite piecewise min_linear segment_boolean"
HEADER="experiment,objective,encoding,tie_break,njobs,status,total_time_s,objective_value,peak_power,total_energy"
mkdir -p results/opti_results

if [ "${OPTI_DETACHED:-}" != 1 ]; then
    OPTI_DETACHED=1 nohup setsid "$0" "$@" > results/opti_results/opti.log 2>&1 < /dev/null &
    echo $! > results/opti_results/opti.pid
    echo "Started in background (pid $!). Log: results/opti_results/opti.log"
    exit 0
fi
export OMP_NUM_THREADS=1

# one solve under the shell's timeout; appends its row (or a timeout row) to CSV
# Args: core csv timeout_row optisolver.py-arguments...
solve_once() {
    local core=$1 csv=$2 timeout_row=$3 out code
    shift 3
    out=$(timeout -k 30 "$TIMEOUT" taskset -c "$core" "$PYTHON" optisolver.py "$@")
    code=$?
    if [ "$code" -eq 0 ]; then
        echo "$out" | tail -n +2 >> "$csv"
    else
        echo "$timeout_row" >> "$csv"
    fi
    echo "$(date '+%F %T') $* (core $core): $([ "$code" -eq 0 ] && echo done || echo "timeout/exit $code")"
}

for run in $(seq 1 "$RUNS"); do
    (
        core=$((run - 1))
        csv=results/opti_results/tiebreak_run$run.csv
        echo "$HEADER" > "$csv"
        for enc in $ENCODINGS; do
            for tie in lex 0.001; do
                solve_once "$core" "$csv" "tiebreak,balanced,$enc,$tie,10,timeout,$TIMEOUT,,," tiebreak "$enc" "$tie"
            done
        done
        csv=results/opti_results/encoding_run$run.csv
        echo "$HEADER" > "$csv"
        for obj in balanced peak energy; do
            for enc in $ENCODINGS; do
                solve_once "$core" "$csv" "encoding,$obj,$enc,lex,10,timeout,$TIMEOUT,,," encoding "$enc" "$obj"
            done
        done
        taskset -c "$core" "$PYTHON" optisolver.py bounded > "results/opti_results/bounded_run$run.csv"
        echo "$(date '+%F %T') bounded run $run done"
    ) &
done
wait
echo "OPTI_EXPERIMENTS.SH FINISHED: ALL RUNS DONE. Results: results/opti_results/"
