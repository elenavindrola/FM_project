"""Plots of the combined compare.sh results (PDFs), all in results/compare/:

    venv/bin/python plot_compare.py      (after ./combine_results.sh)

Reads results/compare/all.csv and writes:
  balanced/total_time.pdf   60 s runs: average total time vs njobs, timeouts as x
  balanced/gap.pdf          60 s runs, 10-50 jobs: average gap (%) of each method's schedule (proven
                            optimal or best found within the limit) to gurobi's proven optimum
  balanced/time_10jobs.pdf  300 s runs: average total time per method on 10 jobs
  peak/total_time.pdf       300 s runs: average total time vs njobs, timeouts as x
  peak/time_10jobs.pdf      300 s runs: average total time per method on 10 jobs
  sat/total_time.pdf        60 s runs: average total time vs njobs, timeouts as x
  sat/time_10jobs.pdf       60 s runs: average total time per method on 10 jobs
The objective excludes the tie-break term, so a schedule can be up to ~w_t * (sum of starts) below
the optimum: tiny negative gaps are possible.
60 jobs is left out: no schedule satisfies the power cap (every method returns error).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DIR = Path(__file__).parent / "results" / "compare"

# Fixed color + marker per method (marker is a second cue besides color)
STYLE = {
    "z3":          ("#257de0", "o"),
    "optimathsat": ("#e34948", "s"),
    "cvc5":        ("#00b894", "^"),
    "gurobi":      ("#f2a600", "D"),
}
TEXT, TEXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
FIGSIZE = (3.4, 2.4)  # inches: one column of a two-column LaTeX paper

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


def methods_in(df):
    return [m for m in STYLE if m in set(df["method"])] + sorted(set(df["method"]) - set(STYLE))


def style(method):
    return STYLE.get(method, ("#6a4ce2", "v"))


def legend_below(ax, ncol=3):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=ncol, handlelength=1.5, columnspacing=1)


def plot_metric(ax, df, column, ylabel, log=False, timeout=None):
    """One line per method through the average of its successful runs, per njobs."""
    ok = df[df["status"] == "ok"]
    njobs = sorted(df["njobs"].unique())
    any_timeout = False
    for m in methods_in(df):
        color, marker = style(m)
        avg = ok[ok["method"] == m].groupby("njobs")[column].mean()
        if len(avg):
            ax.plot(avg.index, avg.values, color=color, marker=marker, markersize=4, lw=1.5,
                    label=m, markeredgecolor="white", markeredgewidth=0.6)
        else:
            ax.plot([], [], color=color, marker=marker, lw=1.5, label=f"{m} (no result)")
        if timeout is not None:  # runs that used the whole limit (error, or best schedule found): x at the limit
            failed = df[(df["method"] == m) & (df["status"] != "ok")]
            if len(failed):
                any_timeout = True
                ax.scatter(failed["njobs"], [timeout] * len(failed), color=color, marker="x", s=20, lw=1.2)
    if timeout is not None:
        ax.axhline(timeout, color=TEXT2, lw=0.8, ls="--")
        if any_timeout:
            ax.scatter([], [], color=TEXT2, marker="x", s=20, lw=1.2, label="timeout")
    if log:
        ax.set_yscale("log")
    ax.set_xticks(njobs)
    ax.set_xlabel("number of jobs")
    ax.set_ylabel(ylabel)


def plot_total_time(df, out, timeout):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    plot_metric(ax, df, "total_time_s", "total time (s)", log=True, timeout=timeout)
    legend_below(ax)
    fig.savefig(out)
    plt.close(fig)


def plot_time_bars(df, out, timeout):
    """Average total time per method on the smallest instance (legend says which bar is which)."""
    njobs = df["njobs"].min()
    ok = df[(df["njobs"] == njobs) & (df["status"] == "ok")]
    avg = ok.groupby("method")["total_time_s"].mean()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for i, m in enumerate(methods_in(df)):
        if m in avg.index:
            ax.bar(i, avg[m], width=0.7, color=style(m)[0], label=m)
            ax.annotate(f"{avg[m]:.2f} s" if avg[m] < 1 else f"{avg[m]:.1f} s", (i, avg[m]),
                        xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7, color=TEXT)
        else:  # no run finished: empty slot, said in the legend
            ax.bar(i, 0, width=0.7, color=style(m)[0], label=f"{m} (no run finished)")
    ax.set_xticks([])
    ax.set_ylabel(f"total time on {njobs} jobs (s)")
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, (avg.max() if len(avg) else 1) * 1.15)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), ncol=2, handlelength=1.5, columnspacing=1)
    fig.savefig(out)
    plt.close(fig)


def add_gap(df):
    """gap (%) of every run with a schedule (ok or best) to gurobi's proven optimum on that instance"""
    optimum = df[(df["method"] == "gurobi") & (df["status"] == "ok")].groupby("njobs")["objective"].min()
    return df.assign(gap=100 * (df["objective"] - df["njobs"].map(optimum)) / df["njobs"].map(optimum))


def plot_gap(df, out, timeout):
    found = add_gap(df[df["status"].isin(["ok", "best"])]).assign(status="ok")  # plot_metric averages "ok" rows
    fig, ax = plt.subplots(figsize=FIGSIZE)
    plot_metric(ax, found, "gap", f"gap to optimum after {timeout} s (%)")
    ax.axhline(0, color=TEXT2, lw=0.8)
    legend_below(ax, ncol=4)
    fig.savefig(out)
    plt.close(fig)


def main():
    df = pd.read_csv(DIR / "all.csv")
    for col in ("total_time_s", "objective", "peak_power", "total_energy"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["njobs"] != 60]  # infeasible under the power cap

    # (experiment, plot, time limit of the runs it uses, plot function)
    written = []
    for exp, name, limit, plot in [("balanced", "total_time", 60, plot_total_time),
                                   ("balanced", "gap", 60, plot_gap),
                                   ("balanced", "time_10jobs", 300, plot_time_bars),
                                   ("peak", "total_time", 300, plot_total_time),
                                   ("peak", "time_10jobs", 300, plot_time_bars),
                                   ("sat", "total_time", 60, plot_total_time),
                                   ("sat", "time_10jobs", 60, plot_time_bars)]:
        d = df[(df["experiment"] == exp) & (df["time_limit_s"] == limit)]
        (DIR / exp).mkdir(exist_ok=True)
        plot(d, DIR / exp / f"{name}.pdf", limit)
        written.append(f"{exp}/{name}.pdf")

    print(f"wrote {DIR}/: {', '.join(written)}")


if __name__ == "__main__":
    main()
