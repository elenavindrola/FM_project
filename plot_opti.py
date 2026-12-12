"""Plots for opti_experiments.sh results (all plots are PDFs).

    venv/bin/python plot_opti.py [RESULTS_DIR] [OUT_DIR]

Defaults: results/opti_results/linear/ (every <experiment>_run<r>.csv from optisolver.py) -> <that dir>/plots/.
A directory with encoding.csv and tiebreak.csv instead (the older optisolver.py experiment block, e.g.
results/opti_results/binary/: averages over its trials, every solve finished) gives the two bar charts.
Default
TIMEOUT=60 (env), optisolver.py's TIME_LIMIT
  opti_tiebreak.pdf      bar chart, 10 jobs: total time per encoding, lexicographic vs w_t tie-break
  opti_encoding.pdf      bar chart, 10 jobs: total time per objective, one bar per encoding
  opti_peak_power.pdf    bounded experiment, peak objective: peak power gap to gurobi vs njobs
  opti_total_energy.pdf  bounded experiment, energy objective: total energy gap to gurobi vs njobs
In the bar charts a solve stopped by the time limit counts as TIMEOUT seconds. In the line plots each point is the average over the runs
that returned a schedule; a filled marker means every run proved it optimal, a hollow marker
means the time limit ran out first (best schedule found).
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(sys.argv[1] if len(sys.argv) > 1 else "results/opti_results/linear")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else RESULTS / "plots")
TIMEOUT = int(os.environ.get("TIMEOUT", 60))

ENCODINGS = ["ite", "piecewise", "min_linear", "segment_boolean"]
OBJECTIVES = ["peak", "energy", "balanced"]
OBJECTIVE_TITLES = {"peak": "peak power", "energy": "total energy", "balanced": "balanced"}
TIE_LABELS = {"lex": "lexicographic", "0.001": "w_t = 0.001"}

# Fixed colors in a fixed order (categorical slots 1-4)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
ENCODING_COLOR = dict(zip(ENCODINGS, COLORS))
MARKERS = dict(zip(ENCODINGS, ["o", "s", "^", "D"]))
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

WIDE = (7, 2.4)  # inches: full text width of a LaTeX paper

plt.rcParams.update({
    "font.size": 8, "font.family": "serif", "mathtext.fontset": "stix",  # Times, matching a Times LaTeX document
    "font.serif": ["Times New Roman", "Nimbus Roman", "Liberation Serif"],  # first one installed is used
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embedded TrueType fonts (no Type 3) for LaTeX
    "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def grouped_bars(df, x_col, xs, x_labels, bar_col, bars, bar_labels, colors, timeout, out):
    """One group of bars per x value, one bar per `bars` value: total time (timeouts count as `timeout` s)."""
    fig, ax = plt.subplots(figsize=WIDE)
    n = len(bars)
    width = 0.8 / n
    for i, b in enumerate(bars):
        d = df[df[bar_col] == b]
        positions, heights = [], []
        for k, x in enumerate(xs):
            runs = d[d[x_col] == x]
            if not len(runs):
                continue
            positions.append(k + (i - (n - 1) / 2) * width)
            heights.append(runs["total_time_s"].mean())
        drawn = ax.bar(positions, heights, width=width * 0.9, color=colors[i], label=bar_labels.get(b, b))
        for bar, h in zip(drawn, heights):
            text = f"{h:.2f} s" if h < 1 else f"{h:.1f} s"
            ax.annotate(text, (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                        fontsize=6, color=TEXT)
    if (df["status"] == "timeout").any():  # the limit only matters if some solve hit it
        ax.axhline(timeout, color=TEXT2, lw=0.8, ls="--", label=f"timeout ({timeout} s)")
        ax.set_ylim(0, timeout * 1.3)
    else:
        ax.set_ylim(0, df.groupby([x_col, bar_col])["total_time_s"].mean().max() * 1.15)
    ax.set_xticks(range(len(xs)), [x_labels.get(x, x) for x in xs])
    ax.set_ylabel("total time (s)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=n + 1, handlelength=1.5, columnspacing=1)
    fig.savefig(out)
    plt.close(fig)


def bounded_lines(df, objective, column, ylabel, out, reference):
    """Runs with `objective`, one line per encoding: gap (%) of the schedule's `column` to gurobi's
    optimal schedule for that objective (reference), over the runs with a schedule."""
    found = df[df["status"].isin(["ok", "best"]) & (df["objective"] == objective)]
    ref = reference[reference["objective"] == objective].set_index("njobs")[column]
    found = found.assign(gap=100 * (found[column] - found["njobs"].map(ref)) / found["njobs"].map(ref))
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    ax.axhline(0, color=TEXT, lw=1, ls="--", label="gurobi (optimum)", zorder=3)
    for enc in ENCODINGS:
        e = found[found["encoding"] == enc]
        avg = e.groupby("njobs")["gap"].mean()
        if not len(avg):
            ax.plot([], [], color=ENCODING_COLOR[enc], marker=MARKERS[enc], lw=1.5, label=f"{enc} (no schedule)")
            continue
        proven = e.groupby("njobs")["status"].agg(lambda s: (s == "ok").all())
        ax.plot(avg.index, avg.values, color=ENCODING_COLOR[enc], lw=1.5, label=enc)
        for x, y in avg.items():
            filled = proven[x]
            ax.plot(x, y, marker=MARKERS[enc], markersize=4, color=ENCODING_COLOR[enc],
                    markerfacecolor=ENCODING_COLOR[enc] if filled else "white",
                    markeredgecolor=ENCODING_COLOR[enc] if not filled else "white", markeredgewidth=1)
    ax.set_xticks(sorted(df["njobs"].unique()))
    ax.set_xlabel("number of jobs")
    ax.set_ylabel(ylabel)
    handles, labels = ax.get_legend_handles_labels()
    handles += [plt.Line2D([], [], marker="o", ls="", color=TEXT2, markersize=4),
                plt.Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=TEXT2, markersize=4)]
    labels += ["proven optimal", "timeout (best found)"]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2,
              handlelength=1.5, columnspacing=1)
    fig.savefig(out)
    plt.close(fig)


def load_trial_averages(results):
    """encoding.csv and tiebreak.csv of the older experiment block, in the per-run format."""
    tiebreak = pd.read_csv(results / "tiebreak.csv").assign(
        experiment="tiebreak", objective="balanced",
        tie_break=lambda d: d["tie_break"].map({"lexicographic": "lex", "w_t=0.001": "0.001"}))
    encoding = pd.read_csv(results / "encoding.csv").assign(
        experiment="encoding", tie_break="lex",
        objective=lambda d: d["objective"].map({"peak power": "peak", "total energy": "energy", "balanced": "balanced"}))
    return pd.concat([tiebreak, encoding], ignore_index=True).assign(
        status="ok", total_time_s=lambda d: d["total_time"], objective_value=float("nan"))


def main():
    if (RESULTS / "encoding.csv").exists():
        df = load_trial_averages(RESULTS)
    else:
        paths = sorted(RESULTS.glob("*_run*.csv"))
        if not paths:
            sys.exit(f"no <experiment>_run<r>.csv files in {RESULTS}")
        df = pd.concat([pd.read_csv(p, dtype={"tie_break": str}) for p in paths], ignore_index=True)
    for col in ("total_time_s", "objective_value", "peak_power", "total_energy"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["njobs"] != 60]  # infeasible under the power cap
    OUT.mkdir(parents=True, exist_ok=True)
    written = []

    d = df[df["experiment"] == "tiebreak"]
    if len(d):
        grouped_bars(d, "encoding", ENCODINGS, {}, "tie_break", ["lex", "0.001"], TIE_LABELS, COLORS,
                     TIMEOUT, OUT / "opti_tiebreak.pdf")
        written.append("opti_tiebreak.pdf")

    d = df[df["experiment"] == "encoding"]
    if len(d):
        grouped_bars(d, "objective", OBJECTIVES, OBJECTIVE_TITLES, "encoding", ENCODINGS, {},
                     [ENCODING_COLOR[e] for e in ENCODINGS], TIMEOUT, OUT / "opti_encoding.pdf")
        written.append("opti_encoding.pdf")

    d = df[df["experiment"] == "bounded"]
    if len(d):
        reference = pd.read_csv(RESULTS / "gurobi_reference.csv")  # gurobi, every objective, no tie-break
        bounded_lines(d, "peak", "peak_power", "peak power gap to gurobi (%)", OUT / "opti_peak_power.pdf", reference)
        bounded_lines(d, "energy", "total_energy", "total energy gap to gurobi (%)", OUT / "opti_total_energy.pdf", reference)
        written += ["opti_peak_power.pdf", "opti_total_energy.pdf"]

    print(f"wrote {OUT}/: {', '.join(written)}")


if __name__ == "__main__":
    main()
