"""Figures, tables and number macros for the asynchrony experiments
(run_async_experiments.py), built only from the saved run files.

Usage:
    .venv\\Scripts\\python.exe async_figures.py <async_exp_dir> <thesis_dir>
Writes
    <thesis_dir>/images/gen/async_straggler.pdf, async_dropout.pdf, async_bandwidth.pdf
    <thesis_dir>/generated/tab_async_{straggler,dropout,bandwidth}.tex   (table rows)
    <thesis_dir>/generated/numbers_async.tex                              (\\num... macros)
    <async_exp_dir>/summary_all_runs.csv                                  (one row per run)

Definitions (identical for both methods):
  total time        simulated wall-clock time at which the 750th update attempt resolves
  T85 / T90         simulated time of the first evaluation with test accuracy >= 85% / 90%
  budget accuracy   test accuracy of the last evaluation at or before the paired time
                    budget B = min(total time of Sync, total time of Async) for the same
                    seed and level, i.e. what each method has achieved when the faster one
                    has finished
  time saving       1 - total_time(Async) / total_time(Sync), per seed, then averaged
"""
import collections
import glob
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

SYNC, ASYNC = "#eb6834", "#2a78d6"
INK, SEC, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": SEC, "xtick.color": SEC, "ytick.color": SEC,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
EXPERIMENTS = ("straggler", "dropout", "bandwidth")
SLOW_DISTRICT = "Sangli"


def load(d):
    runs = collections.defaultdict(dict)  # (exp, level, mode) -> {seed: record}
    for f in sorted(glob.glob(str(Path(d) / "*_seed*.json"))):
        r = json.loads(Path(f).read_text())
        runs[(r["experiment"], r["level"], r["mode"])][r["seed"]] = r
    return runs


def acc_at(evals, t):
    ok = [e["accuracy"] for e in evals if e["elapsed_s"] <= t + 1e-9]
    return ok[-1] if ok else float("nan")


def first_time(evals, target):
    return next((e["elapsed_s"] for e in evals if e["accuracy"] >= target), None)


def per_seed(runs, exp, level):
    """Paired per-seed metrics for one (experiment, level)."""
    s_runs, a_runs = runs[(exp, level, "sync")], runs[(exp, level, "async")]
    seeds = sorted(set(s_runs) & set(a_runs))
    rows = []
    for sd in seeds:
        S, A = s_runs[sd], a_runs[sd]
        B = min(S["summary"]["total_time_s"], A["summary"]["total_time_s"])
        row = {"seed": sd, "budget_s": B}
        for tag, R in (("sync", S), ("async", A)):
            sm, ev = R["summary"], R["eval_history"]
            row.update({
                f"{tag}_acc": sm["accuracy"] * 100, f"{tag}_f1": sm["f1"],
                f"{tag}_time": sm["total_time_s"],
                f"{tag}_budget_acc": acc_at(ev, B) * 100,
                f"{tag}_t70": first_time(ev, 0.70), f"{tag}_t75": first_time(ev, 0.75),
                f"{tag}_t80": first_time(ev, 0.80),
                f"{tag}_t85": first_time(ev, 0.85), f"{tag}_t90": first_time(ev, 0.90),
                f"{tag}_applied": sm["applied_updates"], f"{tag}_lost": sm["lost_updates"],
                f"{tag}_late": sm["late_updates"], f"{tag}_deadline_rounds": sm["rounds_hit_deadline"],
                f"{tag}_stale": sm["mean_staleness"], f"{tag}_stale_max": sm["max_staleness"],
                f"{tag}_behind": sm["mean_versions_behind"],
                f"{tag}_slow_share": 100 * sm["applied_per_client"].get(SLOW_DISTRICT, 0) / max(1, sm["applied_updates"]),
                f"{tag}_energy": sm["energy_j"], f"{tag}_lat": sm["lat_e2e_s"],
                f"{tag}_wall": R["wall_s"],
            })
        row["saving"] = 100 * (1 - row["async_time"] / row["sync_time"])
        rows.append(row)
    return rows


def agg(rows, key):
    v = np.array([r[key] for r in rows if r[key] is not None and not np.isnan(r[key])], dtype=float)
    return (v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, len(v)) if len(v) else (np.nan, np.nan, 0)


def welch(rows, a, b):
    x = [r[a] for r in rows]
    y = [r[b] for r in rows]
    if len(x) < 2:
        return np.nan
    return float(stats.ttest_ind(x, y, equal_var=False).pvalue)


def fmt_p(p):
    if p != p:
        return "n/a"
    return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"


def pm(rows, key, dec=1):
    m, s, n = agg(rows, key)
    return "--" if n == 0 else f"{m:.{dec}f} $\\pm$ {s:.{dec}f}"


def tt(rows, key, n_total):
    """Time to target: mean over seeds that reached it, with a count if not all did."""
    m, s, n = agg(rows, key)
    if n == 0:
        return "n/r"
    txt = f"{m:.1f}"
    return txt if n == n_total else f"{txt}$^{{{n}/{n_total}}}$"


def level_label(exp, level):
    return {"straggler": f"{level:g}\\,s", "dropout": f"{level:g}", "bandwidth": f"{level:g}\\,Mbps"}[exp]


# ------------------------------------------------------------------------ tables
def table_rows(runs, exp, levels):
    lines = []
    for lv in levels:
        rows = per_seed(runs, exp, lv)
        n = len(rows)
        for tag, name in (("sync", "Sync"), ("async", "Async")):
            cells = [level_label(exp, lv) if tag == "sync" else "", name,
                     pm(rows, f"{tag}_acc", 2), pm(rows, f"{tag}_time", 1),
                     tt(rows, f"{tag}_t75", n), tt(rows, f"{tag}_t85", n),
                     pm(rows, f"{tag}_budget_acc", 2)]
            if exp == "dropout":
                applied = agg(rows, f"{tag}_applied")[0]
                lost = agg(rows, f"{tag}_lost")[0]
                late = agg(rows, f"{tag}_late")[0]
                cells += [f"{applied:.0f}", f"{lost:.0f}",
                          f"{late:.0f}" if tag == "sync" else "--",
                          f"{agg(rows, 'sync_deadline_rounds')[0]:.0f}" if tag == "sync" else "--"]
            else:
                cells += [f"{agg(rows, f'{tag}_stale')[0]:.2f}" if tag == "async" else "--",
                          f"{agg(rows, f'{tag}_slow_share')[0]:.1f}"]
            lines.append(" & ".join(cells) + " \\\\")
        if lv != levels[-1]:
            lines.append("\\midrule")
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------ figures
def _errplot(ax, xs, rows_by_level, key, color, label, marker, ls="-"):
    m = [agg(r, key)[0] for r in rows_by_level]
    s = [agg(r, key)[1] for r in rows_by_level]
    ax.errorbar(xs, m, yerr=s, color=color, marker=marker, markersize=4, linewidth=1.5,
                linestyle=ls, capsize=2.5, elinewidth=0.8, label=label)


def figure(runs, exp, levels, xlabel, out, xlog=False):
    rbl = [per_seed(runs, exp, lv) for lv in levels]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
    ax = axes[0]
    _errplot(ax, levels, rbl, "sync_time", SYNC, "Sync (FedAvg)", "s")
    _errplot(ax, levels, rbl, "async_time", ASYNC, "Async (FedAsync)", "o")
    ax.set_ylabel("Total simulated time (s)")
    ax.set_title("(a) Time for 750 update attempts")
    if exp == "straggler":
        ax.set_yscale("log")
    ax = axes[1]
    _errplot(ax, levels, rbl, "sync_acc", SYNC, "Sync (FedAvg), final", "s")
    _errplot(ax, levels, rbl, "async_acc", ASYNC, "Async (FedAsync), final", "o")
    _errplot(ax, levels, rbl, "sync_budget_acc", SYNC, "Sync at time budget $B$", "s", ls="--")
    _errplot(ax, levels, rbl, "async_budget_acc", ASYNC, "Async at time budget $B$", "o", ls="--")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("(b) Final accuracy and accuracy at $B$")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.07), fontsize=7.5)
    ax = axes[2]
    m = [agg(r, "saving")[0] for r in rbl]
    s = [agg(r, "saving")[1] for r in rbl]
    ax.errorbar(levels, m, yerr=s, color=INK, marker="D", markersize=3.5, linewidth=1.4,
                capsize=2.5, elinewidth=0.8)
    ax.axhline(0, color=MUTED, linewidth=0.8, linestyle="--")
    ax.set_ylabel("Async time saving (%)")
    ax.set_title("(c) $1 - T_{\\mathrm{async}}/T_{\\mathrm{sync}}$")
    for a in axes:
        a.set_xlabel(xlabel)
        a.set_xticks(levels)
        if xlog:
            a.set_xscale("log")
            a.set_xticks(levels)
            a.set_xticklabels([f"{v:g}" for v in levels])
            a.minorticks_off()
        else:
            a.set_xticklabels([f"{v:g}" for v in levels])
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------------ numbers
def macros(runs, levels_by_exp):
    out = {}
    words = {"straggler": "Strag", "dropout": "Drop", "bandwidth": "Bw"}
    idx = ["A", "B", "C", "D"]
    for exp, levels in levels_by_exp.items():
        for i, lv in enumerate(levels):
            rows = per_seed(runs, exp, lv)
            p = f"num{words[exp]}{idx[i]}"
            for key, dec, name in (("sync_time", 1, "SyncTime"), ("async_time", 1, "AsyncTime"),
                                   ("sync_acc", 2, "SyncAcc"), ("async_acc", 2, "AsyncAcc"),
                                   ("sync_budget_acc", 2, "SyncBudgetAcc"), ("async_budget_acc", 2, "AsyncBudgetAcc"),
                                   ("budget_s", 1, "Budget"), ("saving", 1, "Saving"),
                                   ("async_stale", 2, "AsyncStale"), ("async_slow_share", 1, "AsyncSlowShare"),
                                   ("async_applied", 0, "AsyncApplied"), ("sync_applied", 0, "SyncApplied"),
                                   ("sync_lost", 0, "SyncLost"), ("async_lost", 0, "AsyncLost"),
                                   ("sync_late", 0, "SyncLate"), ("sync_deadline_rounds", 0, "SyncDeadlineRounds")):
                m, s, n = agg(rows, key)
                out[p + name] = f"{m:.{dec}f}"
                if key in ("saving", "sync_acc", "async_acc"):
                    out[p + name + "Std"] = f"{s:.{dec}f}"
            for tag in ("sync", "async"):
                T = "Sync" if tag == "sync" else "Async"
                for tk, tn in (("t70", "TSe"), ("t75", "TSeF"), ("t80", "TEi"), ("t85", "TEF"), ("t90", "TNi")):
                    m, _, n = agg(rows, f"{tag}_{tk}")
                    out[p + T + tn] = "n/r" if n == 0 else f"{m:.1f}"
                    out[p + T + tn + "n"] = str(n)
            out[p + "PAcc"] = fmt_p(welch(rows, 'sync_acc', 'async_acc'))
            out[p + "PTime"] = fmt_p(welch(rows, 'sync_time', 'async_time'))
            out[p + "PBudget"] = fmt_p(welch(rows, 'sync_budget_acc', 'async_budget_acc'))
            both = [r for r in rows if r["sync_t85"] is not None and r["async_t85"] is not None]
            out[p + "PTEF"] = fmt_p(welch(both, 'sync_t85', 'async_t85')) if len(both) >= 2 else "n/a"
    return out


def main():
    run_dir, thesis = Path(sys.argv[1]), Path(sys.argv[2])
    runs = load(run_dir)
    levels_by_exp = {}
    for exp in EXPERIMENTS:
        lv = sorted({k[1] for k in runs if k[0] == exp})
        complete = [l for l in lv if runs[(exp, l, "sync")] and runs[(exp, l, "async")]]
        levels_by_exp[exp] = complete
        print(exp, "levels:", complete, "seeds per level:",
              [len(per_seed(runs, exp, l)) for l in complete])
    img, gen = thesis / "images" / "gen", thesis / "generated"
    img.mkdir(parents=True, exist_ok=True)
    gen.mkdir(parents=True, exist_ok=True)
    figure(runs, "straggler", levels_by_exp["straggler"], "Slow client's additional delay (s)", img / "async_straggler.pdf")
    figure(runs, "dropout", levels_by_exp["dropout"], "Probability an update attempt is lost", img / "async_dropout.pdf")
    figure(runs, "bandwidth", levels_by_exp["bandwidth"], "Uplink bandwidth (Mbps, log scale)", img / "async_bandwidth.pdf", xlog=True)
    for exp in EXPERIMENTS:
        (gen / f"tab_async_{exp}.tex").write_text(table_rows(runs, exp, levels_by_exp[exp]))
    mac = macros(runs, levels_by_exp)
    (gen / "numbers_async.tex").write_text(
        "% Generated by AsyncFL/async_figures.py from the saved runs. Do not edit.\n" +
        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(mac.items())) + "\n")
    # One CSV row per run pair, for inspection outside LaTeX.
    import csv
    with open(run_dir / "summary_all_runs.csv", "w", newline="") as fh:
        w = None
        for exp in EXPERIMENTS:
            for lv in levels_by_exp[exp]:
                for r in per_seed(runs, exp, lv):
                    row = {"experiment": exp, "level": lv, **r}
                    if w is None:
                        w = csv.DictWriter(fh, fieldnames=list(row))
                        w.writeheader()
                    w.writerow(row)
    print("written:", img, gen)


if __name__ == "__main__":
    main()
