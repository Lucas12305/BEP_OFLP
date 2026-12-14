#!/usr/bin/env python3
'''
Reads the results of run_all.sh and compares the different settings.

Usage:   python analyze_results.py [--csv results/final/summary.csv] [--out results/final/analysis]

It makes in the output folder:
    report.md     the tables, the same text is printed on the screen
    all_runs.csv  every run with the best known L of its instance and how far the run is below it
    results.json  the dictionary results[instance][setting] (see load_results)
    *.png         the plots, time and quality per number of facilities

A setting is the tuple (mode, precutting, seperator, update), mode 0 is LP and mode 1 is GS.
The time is the time of the whole program (also the initial solution and the hulls), a run that hit the limit has the time limit as time.
'''
import re
import csv
import json
import math
import argparse
import statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D

TOL = 1e-4  # Solutions that differ less than this (relative) are seen as equal, this is about the tolerance of SCIP

# For each of the questions: the factor (0 mode, 1 precutting, 2 seperator, 3 update), the levels that are compared and the lines of the plot.
# A line is (label, setting, linestyle). The settings that are not in the lines stay at 0 (mode stays at 1, except when mode is the question).
QUESTIONS = {
    "mode": dict(title="GS (mode 1) against LP (mode 0) for making the hull", factor=0, a=1, b=0,
                 lines=[("GS", (1, 0, 0, 0), "-"), ("LP", (0, 0, 0, 0), "-"),
                        ("GS, precutting", (1, 1, 0, 0), "--"), ("LP, precutting", (0, 1, 0, 0), "--")]),
    "precutting": dict(title="Precutting (subproblems) against no precutting, with GS", factor=1, a=1, b=0,
                       lines=[("no precutting", (1, 0, 0, 0), "-"), ("precutting", (1, 1, 0, 0), "-"),
                              ("no precutting, separator", (1, 0, 1, 0), "--"), ("precutting, separator", (1, 1, 1, 0), "--")]),
    "update": dict(title="Updating the hull during the program, with GS (0 none, 1 from scratch, 2 from the last hull)", factor=3, a=1, b=0,
                   lines=[("no update", (1, 0, 0, 0), "-"), ("update from scratch", (1, 0, 0, 1), "-"), ("update from last hull", (1, 0, 0, 2), "-"),
                          ("no update, separator 1", (1, 0, 1, 0), "--"), ("from scratch, separator 1", (1, 0, 1, 1), "--"), ("from last hull, separator 1", (1, 0, 1, 2), "--")]),
    "separator": dict(title="Separator (1) against no separator (0), with GS", factor=2, a=1, b=0,
                      lines=[("separator 0", (1, 0, 0, 0), "-"), ("separator 1", (1, 0, 1, 0), "-"),
                             ("separator 0, precutting", (1, 1, 0, 0), "--"), ("separator 1, precutting", (1, 1, 1, 0), "--")]),
}
# The extra comparison for the update, the update from scratch against from the last hull
UPDATE_PAIRS = [("update 1 against none", 1, 0), ("update 2 against none", 2, 0), ("update 2 (from last hull) against 1 (from scratch)", 2, 1)]
FACTOR_NAMES = ["mode", "precutting", "seperator", "update"]

# Every setting gets its own colour, the same in every plot, so that a line can be recognised over all the plots
ALL_SETTINGS = [(m, p, s, u) for m in (1, 0) for p in (0, 1) for s in (0, 1) for u in ((0, 1, 2) if m == 1 else (0, 1))]
COLORS = {s: plt.get_cmap("tab20")(k % 20) for k, s in enumerate(ALL_SETTINGS)}


def label(setting : tuple) -> str:
    return f"mode{setting[0]}_pre{setting[1]}_sep{setting[2]}_upd{setting[3]}"


def parse_name(instance : str) -> tuple:
    '''
    ofl_8_100i gives (8, 100, 'i'): the facilities, the communities and the letters after it.
    '''
    m = re.match(r"ofl_(\d+)_(\d+)([a-z]*)", instance)
    return int(m.group(1)), int(m.group(2)), m.group(3)


def to_float(x : str):
    return float(x) if x not in ("", None) else None


def solving_time_from_file(file : Path):
    '''
    The 'Solving Time' that SCIP wrote in the output file of a run, None when there is none.
    SCIP counts the time that the laptop sleeps, our own timer does not, so a big difference means that the run was disturbed.
    '''
    if not file.exists():
        return None
    found = None
    try:
        with open(file, errors="ignore") as f:
            for line in f:
                if line.startswith("Solving Time (sec)"):
                    found = float(line.split(":")[1])
    except OSError: # The file is locked (for example by iCloud), we then skip this check for this run
        return None
    return found


def load_results(csv_file : Path, time_limit : float = 3600) -> dict:
    '''
    Reads summary.csv and gives results[instance][setting] = a dictionary with
    file, status, time, L, nodes, gap, done, total (subproblems), suspect, best_L, deficit.
    A run is called suspect (and left out of the comparisons) when it ended as timelimit while it had not used the time limit yet, or when SCIP's own time
    in the output file is much longer than our time. Both happen when the laptop sleeps during a run.
    Rows that appear twice are only used once, when a run was done several times the median time is taken.
    '''
    raw = {}
    with open(csv_file) as f:
        for row in csv.DictReader(f):
            setting = (int(row["mode"]), int(row["precutting"]), int(row["seperator"]), int(row["update"]))
            done = total = None
            if row["subproblems"]:
                done, total = (int(v) for v in row["subproblems"].split("/"))
            run = dict(status=row["status"], time=to_float(row["time"]), L=to_float(row["L"]), nodes=int(row["nodes"]) if row["nodes"] else None,
                       gap=to_float(row["gap"]), done=done, total=total, rep=int(row["repeat"]),
                       file=f"{row['instance']}_mode{setting[0]}_pre{setting[1]}_sep{setting[2]}_upd{setting[3]}_rep{row['repeat']}.txt")
            raw.setdefault(row["instance"], {}).setdefault(setting, {})[run["rep"]] = run   # a duplicate line has the same repeat, so it is overwritten

    results = {}
    for inst, settings in raw.items():
        results[inst] = {}
        for setting, reps in settings.items():
            runs = [reps[k] for k in sorted(reps)]
            run = dict(runs[0])
            run["time"] = statistics.median(r["time"] for r in runs if r["time"] is not None) if any(r["time"] is not None for r in runs) else None
            run["repeats"] = len(runs)
            solving = solving_time_from_file(csv_file.parent / run["file"])
            too_early = run["status"] == "timelimit" and run["time"] is not None and run["time"] < 0.95 * time_limit
            sleeping = run["status"] == "timelimit" and solving is not None and run["time"] is not None and solving > run["time"] + 60
            run["suspect"] = bool(too_early or sleeping)
            results[inst][setting] = run

    # The best known solution of every instance (L is maximised) and how far every run is below it
    for inst, settings in results.items():
        values = [r["L"] for r in settings.values() if r["L"] is not None and not r["suspect"]]
        best = max(values) if values else None
        for r in settings.values():
            r["best_L"] = best
            r["deficit"] = None if (best is None or r["L"] is None) else max(0.0, (best - r["L"]) / best)
    return results


def usable(run) -> bool:
    '''A run that has really been done (not skipped, not disturbed by the laptop sleeping).'''
    return run is not None and run["status"] in ("optimal", "timelimit") and not run["suspect"] and run["time"] is not None


def instances_sorted(results : dict, communities : int = None) -> list:
    names = [i for i in results if communities is None or parse_name(i)[1] == communities]
    return sorted(names, key=lambda n: (parse_name(n)[1], parse_name(n)[0], parse_name(n)[2]))


def pair_stats(results : dict, pairs : list, communities : int = None) -> dict:
    '''
    Compares the setting A with the setting B on all the instances that have both, pairs is a list of (A, B).
    Time ratio A / B (below 1 means that A is faster) is only used when both runs finished (status optimal).
    '''
    ratios, tl_a, tl_b, tl_both, better, worse, equal, n = [], 0, 0, 0, 0, 0, 0, 0
    for inst in instances_sorted(results, communities):
        for a, b in pairs:
            ra, rb = results[inst].get(a), results[inst].get(b)
            if not (usable(ra) and usable(rb)):
                continue
            n += 1
            if ra["status"] == "optimal" and rb["status"] == "optimal":
                ratios.append(ra["time"] / rb["time"])
            elif ra["status"] == "timelimit" and rb["status"] == "timelimit":
                tl_both += 1
            elif ra["status"] == "timelimit":
                tl_a += 1
            else:
                tl_b += 1
            if ra["L"] is not None and rb["L"] is not None:
                if abs(ra["L"] - rb["L"]) <= TOL * max(ra["L"], rb["L"]):
                    equal += 1
                elif ra["L"] > rb["L"]:
                    better += 1
                else:
                    worse += 1
    geo = math.exp(statistics.mean(math.log(r) for r in ratios)) if ratios else None
    return dict(n=n, both_opt=len(ratios), geo=geo, median=statistics.median(ratios) if ratios else None,
                a_faster=sum(r < 1 for r in ratios), b_faster=sum(r > 1 for r in ratios),
                tl_a=tl_a, tl_b=tl_b, tl_both=tl_both, L_a_better=better, L_equal=equal, L_a_worse=worse)


def describe_ratio(geo) -> str:
    if geo is None:
        return "-"
    return f"{geo:.2f} (A {1 / geo:.1f}x faster)" if geo < 1 else f"{geo:.2f} (B {geo:.1f}x faster)"


def contexts(results : dict, factor : int, a: int, b : int) -> list:
    '''
    All the pairs of settings that differ only in one factor (the factor has the value a for the first and b for the second setting).
    Only GS (mode 1) is used, except when the factor is the mode.
    '''
    allsettings = {s for settings in results.values() for s in settings}
    pairs = []
    for s in sorted(allsettings):
        if s[factor] != a or (factor != 0 and s[0] != 1):  # only GS, except when the question is GS against LP
            continue
        other = list(s)
        other[factor] = b
        other = tuple(other)
        if other in allsettings:
            pairs.append((s, other))
    return pairs


def baseline_pair(q : dict) -> tuple:
    a = [1, 0, 0, 0] # The baseline: GS and the other settings 0
    b = list(a)
    a[q["factor"]], b[q["factor"]] = q["a"], q["b"]
    return tuple(a), tuple(b)


def table_line(name : str, s : dict) -> str:
    return (f"| {name} | {s['n']} | {s['both_opt']} | {describe_ratio(s['geo'])} | {s['a_faster']} / {s['b_faster']} | "
            f"{s['tl_a']} / {s['tl_b']} / {s['tl_both']} | {s['L_a_better']} / {s['L_equal']} / {s['L_a_worse']} |")


TABLE_HEAD = ("| comparison | pairs | both optimal | time A / B (geometric mean) | A faster / B faster | time limit only A / only B / both | L: A better / equal / A worse |\n"
              "|---|---|---|---|---|---|---|")


def fmt_run(run) -> str:
    if run is None:
        return "-"
    if run["status"] == "skipped":
        return "skip"
    if run["suspect"]:
        return "sleep?"
    return f"{run['time']:.1f}{'*' if run['status'] == 'timelimit' else ''}"


def fmt_deficit(run) -> str:
    if run is None or run["deficit"] is None or run["status"] == "skipped" or run["suspect"]:
        return "-"
    return "=" if run["deficit"] <= TOL else f"{100 * run['deficit']:.2f}%"


def question_report(results : dict, name : str, q : dict, groups : list) -> list:
    out = [f"## {q['title']}", "", "A is the first setting, B the second. A time ratio below 1 means that A is faster. `*` is a run that hit the time limit.", ""]
    a, b = baseline_pair(q)
    names = {0: ("LP", "GS"), 1: ("no precutting", "precutting"), 2: ("separator 0", "separator 1"), 3: ("update 0", "update")}
    out += [f"Baseline: A = {label(a)}, B = {label(b)} (the other settings stay 0, mode stays 1).", ""]
    if name == "update":
        out += ["Note: with separator 0 and update 0 there is no separator at all, while update 1 and 2 also switch the separator on. So the lines 'with separator 1' compare the update itself, the baseline also contains the effect of the separator.", ""]
    out += ["Note: the time is the time of the whole program, including the initial solution. Runs that were made before the cap on the initial solution (ofl_5 to ofl_7) contain a longer initial solution time.", ""]
    for g in groups:
        gname = "all instances" if g is None else f"{g} communities"
        out += [f"### {gname}", "", TABLE_HEAD]
        out.append(table_line("baseline", pair_stats(results, [(a, b)], g)))
        out.append(table_line("all other combinations together", pair_stats(results, contexts(results, q["factor"], q["a"], q["b"]), g)))
        if name == "update":
            for text, x, y in UPDATE_PAIRS:
                out.append(table_line(text + ", baseline", pair_stats(results, [((1, 0, 0, x), (1, 0, 0, y))], g)))
                out.append(table_line(text + ", with separator 1", pair_stats(results, [((1, 0, 1, x), (1, 0, 1, y))], g)))
                out.append(table_line(text + ", all combinations", pair_stats(results, contexts(results, 3, x, y), g)))
        out.append("")
        # The time and the quality per instance for the lines of the plot
        lines = q["lines"]
        out += ["| instance | " + " | ".join(f"{l[0]}: time (s) / below best" for l in lines) + " |", "|---|" + "---|" * len(lines)]
        for inst in instances_sorted(results, g):
            cells = [f"{fmt_run(results[inst].get(l[1]))} / {fmt_deficit(results[inst].get(l[1]))}" for l in lines]
            out.append(f"| {inst} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def overview_report(results : dict) -> list:
    settings = sorted({s for r in results.values() for s in r})
    out = ["## Overview per setting", "", "| setting | optimal | time limit | skipped | sleep? | median time of the optimal runs (s) |", "|---|---|---|---|---|---|"]
    for s in settings:
        runs = [r[s] for r in results.values() if s in r]
        times = [r["time"] for r in runs if r["status"] == "optimal" and not r["suspect"]]
        out.append(f"| {label(s)} | {sum(r['status'] == 'optimal' for r in runs)} | {sum(r['status'] == 'timelimit' and not r['suspect'] for r in runs)} | "
                   f"{sum(r['status'] == 'skipped' for r in runs)} | {sum(r['suspect'] for r in runs)} | {statistics.median(times):.1f} |" if times else
                   f"| {label(s)} | 0 | {sum(r['status'] == 'timelimit' for r in runs)} | {sum(r['status'] == 'skipped' for r in runs)} | {sum(r['suspect'] for r in runs)} | - |")
    return out + [""]


def quality_report(results : dict) -> list:
    out = ["## Quality of the solutions", "",
           f"The best known L of an instance is the highest L over all the runs. A run counts as equal when it is within {TOL:g} (relative) of it.", "",
           "| instance | best L | runs | runs equal to the best | worst run (below best) |", "|---|---|---|---|---|"]
    bad = []
    for inst in instances_sorted(results):
        runs = [(s, r) for s, r in results[inst].items() if usable(r) and r["deficit"] is not None]
        if not runs:
            continue
        equal = sum(r["deficit"] <= TOL for s, r in runs)
        s_w, r_w = max(runs, key=lambda x: x[1]["deficit"])
        out.append(f"| {inst} | {runs[0][1]['best_L']:.8f} | {len(runs)} | {equal} | {100 * r_w['deficit']:.2f}% ({label(s_w)}) |")
        bad += [(inst, s, r) for s, r in runs if r["deficit"] > TOL]
    out += ["", "### Runs below the best known solution", "", "| instance | setting | status | L | below best | time (s) |", "|---|---|---|---|---|---|"]
    for inst, s, r in sorted(bad, key=lambda x: -x[2]["deficit"]):
        out.append(f"| {inst} | {label(s)} | {r['status']} | {r['L']:.8f} | {100 * r['deficit']:.2f}% | {r['time']:.1f} |")
    return out + [""]



UPDATE_NAMES = {0: "no update", 1: "update from scratch", 2: "update from the last hull"}


def ratio_stats(results : dict, a : tuple, b : tuple, communities : int) -> dict:
    '''
    Compares setting a with setting b on the instances with this number of communities.
    The time and node ratios (a / b, geometric mean) only use the instances where both runs are optimal.
    '''
    pairs = []
    for inst in instances_sorted(results, communities):
        ra, rb = results[inst].get(a), results[inst].get(b)
        if usable(ra) and usable(rb):
            pairs.append((ra, rb))
    both = [(ra, rb) for ra, rb in pairs if ra["status"] == "optimal" and rb["status"] == "optimal"]
    times = [ra["time"] / rb["time"] for ra, rb in both]
    nodes = [ra["nodes"] / rb["nodes"] for ra, rb in both if ra["nodes"] and rb["nodes"]]
    geo = lambda v: math.exp(statistics.mean(math.log(x) for x in v)) if v else None
    only_a = sum(ra["status"] == "timelimit" and rb["status"] != "timelimit" for ra, rb in pairs)
    only_b = sum(rb["status"] == "timelimit" and ra["status"] != "timelimit" for ra, rb in pairs)
    both_tl = sum(ra["status"] == "timelimit" and rb["status"] == "timelimit" for ra, rb in pairs)
    return dict(n=len(pairs), opt=len(both), time=geo(times), nodes=geo(nodes),
                a_faster=sum(t < 1 for t in times), b_faster=sum(t > 1 for t in times), tl=(only_a, only_b, both_tl))


def update_comparison_report(results : dict, groups : list) -> list:
    '''
    The three comparisons of the update (no update against from scratch, no update against from the last hull,
    from scratch against from the last hull), for every number of communities, precutting and separator, always with GS.
    '''
    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    out = ["# Updating the hull during branch-and-bound", "",
           "All runs use GS (mode 1). Time A / B and nodes A / B are geometric means over the instances where both runs are optimal, below 1 means A is faster or needs fewer nodes.",
           "The rows with separator 1 are the fairest comparison: with separator 0, no update has the hull as model constraints while update 1 and 2 add it as cuts.", ""]
    for a_upd, b_upd in ((1, 0), (2, 0), (2, 1)):
        out += [f"## {UPDATE_NAMES[b_upd].capitalize()} vs {UPDATE_NAMES[a_upd]}", "", f"A = {UPDATE_NAMES[a_upd]} ({a_upd}), B = {UPDATE_NAMES[b_upd]} ({b_upd}).", "",
                "| Communities | Precutting | Separator | Instances (both optimal) | Time A / B | Nodes A / B | A faster / B faster | Time limit only A / only B / both |",
                "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for g in groups:
            for pre in (0, 1):
                for sep in (1, 0):
                    st = ratio_stats(results, (1, pre, sep, a_upd), (1, pre, sep, b_upd), g)
                    if st["n"] == 0:
                        continue
                    out.append(f"| {g} | {'yes' if pre else 'no'} | {sep} | {st['n']} ({st['opt']}) | {fmt(st['time'])} | {fmt(st['nodes'])} | "
                               f"{st['a_faster']} / {st['b_faster']} | {st['tl'][0]} / {st['tl'][1]} / {st['tl'][2]} |")
        out.append("")
    # The times per instance, so that you can see where the differences come from
    out += ["## Time (s) and nodes per instance, no precutting", "", "`*` is a run that hit the time limit.", ""]
    for sep in (1, 0):
        out += [f"### Separator {sep}", "", "| Instance | " + " | ".join(UPDATE_NAMES[u] for u in (0, 1, 2)) + " |", "|---|---|---|---|"]
        for inst in instances_sorted(results):
            cells = []
            for u in (0, 1, 2):
                r = results[inst].get((1, 0, sep, u))
                cells.append(fmt_run(r) + ("" if not usable(r) or r["nodes"] is None else f" / {r['nodes']}"))
            if any(c not in ("-", "skip") for c in cells):
                out.append(f"| {inst} | " + " | ".join(cells) + " |")
        out.append("")
    return out


def plot_question(results : dict, name : str, q : dict, groups : list, out_dir : Path, time_limit : float) -> Path:
    '''
    Time (top) and how far below the best known solution (bottom) against the number of facilities, one column for each number of communities.
    When an instance has two variants (i and ii) the mean is plotted. A hollow marker means that at least one of them hit the time limit.
    '''
    fig, axes = plt.subplots(2, len(groups), figsize=(6.5 * len(groups), 8), squeeze=False)
    for col, g in enumerate(groups):
        for lab, setting, style in q["lines"]:
            by_f = {}
            for inst in instances_sorted(results, g):
                r = results[inst].get(setting)
                if usable(r):
                    by_f.setdefault(parse_name(inst)[0], []).append(r)
            fs = sorted(by_f)
            if not fs:
                continue
            times = [statistics.mean(r["time"] for r in by_f[f]) for f in fs]
            censored = [any(r["status"] == "timelimit" for r in by_f[f]) for f in fs]
            color = COLORS[setting]
            axes[0][col].plot(fs, times, style, label=lab, marker="o", markersize=4, color=color)
            for f, t, c in zip(fs, times, censored):
                if c:
                    axes[0][col].plot([f], [t], linestyle="none", marker="o", markersize=9, markerfacecolor="none", markeredgecolor=color)
            defs = [statistics.mean(r["deficit"] if r["deficit"] is not None else 0 for r in by_f[f]) * 100 for f in fs]
            axes[1][col].plot(fs, [max(d, 1e-4) for d in defs], style, label=lab, marker="o", markersize=4, color=color)
        axes[0][col].axhline(time_limit, color="grey", linewidth=0.8, linestyle=":")
        axes[0][col].set_yscale("log")
        axes[0][col].set_title(f"{g} communities")
        axes[0][col].set_ylabel("time of the whole program (s)")
        axes[1][col].set_yscale("log")
        axes[1][col].set_ylabel("below the best known solution (%)  (1e-4 = equal)")
        axes[1][col].set_xlabel("facilities")
        for row in range(2):
            axes[row][col].grid(True, alpha=0.3)
            axes[row][col].xaxis.set_major_locator(MaxNLocator(integer=True))
    # One legend for the whole figure with all the lines, also the ones that have no data in a column
    handles = [Line2D([], [], color=COLORS[setting], linestyle=style, marker="o", markersize=4, label=lab) for lab, setting, style in q["lines"]]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 3), fontsize=9, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(q["title"] + "\nhollow circle: at least one run hit the time limit", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    path = out_dir / f"plot_{name}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def plot_overview(results : dict, groups : list, out_dir : Path, time_limit : float) -> Path:
    '''All the settings in one plot per number of communities, to see which one is the best overall.'''
    settings = sorted({s for r in results.values() for s in r})
    fig, axes = plt.subplots(1, len(groups), figsize=(8 * len(groups), 6), squeeze=False)
    for col, g in enumerate(groups):
        for s in settings:
            by_f = {}
            for inst in instances_sorted(results, g):
                r = results[inst].get(s)
                if usable(r):
                    by_f.setdefault(parse_name(inst)[0], []).append(r["time"])
            fs = sorted(by_f)
            if fs:
                axes[0][col].plot(fs, [statistics.mean(by_f[f]) for f in fs], marker="o", markersize=3, color=COLORS.get(s, "black"), linestyle="-" if s[0] == 1 else "--", label=label(s))
        axes[0][col].axhline(time_limit, color="grey", linewidth=0.8, linestyle=":")
        axes[0][col].set_yscale("log")
        axes[0][col].set_title(f"{g} communities")
        axes[0][col].set_xlabel("facilities")
        axes[0][col].set_ylabel("time of the whole program (s)")
        axes[0][col].grid(True, alpha=0.3)
        axes[0][col].xaxis.set_major_locator(MaxNLocator(integer=True))
    handles = [Line2D([], [], color=COLORS.get(s, "black"), linestyle="-" if s[0] == 1 else "--", marker="o", markersize=3, label=label(s)) for s in settings]
    axes[0][-1].legend(handles=handles, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    path = out_dir / "plot_all_settings.png"
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def save_files(results : dict, out_dir : Path) -> None:
    with open(out_dir / "all_runs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "facilities", "communities", "mode", "precutting", "seperator", "update", "status", "time", "L", "best_L", "deficit", "nodes", "gap", "done", "total", "suspect"])
        for inst in instances_sorted(results):
            fac, com, _ = parse_name(inst)
            for s, r in sorted(results[inst].items()):
                w.writerow([inst, fac, com, *s, r["status"], r["time"], r["L"], r["best_L"], r["deficit"], r["nodes"], r["gap"], r["done"], r["total"], r["suspect"]])
    as_json = {inst: {label(s): r for s, r in settings.items()} for inst, settings in results.items()}
    (out_dir / "results.json").write_text(json.dumps(as_json, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compares the results of run_all.sh")
    parser.add_argument("--csv", default="results/final/summary.csv", help="The csv file that run_all.sh made")
    parser.add_argument("--out", default=None, help="The folder for the report and the plots (default: analysis next to the csv)")
    parser.add_argument("--time-limit", type=float, default=3600, help="The time limit of the runs, only used for the line in the plots")
    args = parser.parse_args()

    csv_file = Path(args.csv)
    out_dir = Path(args.out) if args.out else csv_file.parent / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = load_results(csv_file, args.time_limit)
    groups = sorted({parse_name(i)[1] for i in results})

    report = [f"# Results of {csv_file}", "", f"{len(results)} instances, {sum(len(s) for s in results.values())} runs.", ""]
    suspects = [(i, s) for i, st in results.items() for s, r in st.items() if r["suspect"]]
    if suspects:
        report += ["Runs that are left out of the comparisons because they ended as timelimit before the time limit was used up (the laptop probably slept): " + ", ".join(f"{i} {label(s)}" for i, s in suspects), ""]
    report += overview_report(results) + quality_report(results)
    for name, q in QUESTIONS.items():
        report += question_report(results, name, q, groups + [None])
    text = "\n".join(report)
    (out_dir / "report.md").write_text(text)
    print(text)
    (out_dir / "update_comparison.md").write_text("\n".join(update_comparison_report(results, groups)))

    save_files(results, out_dir)
    plots = [plot_question(results, name, q, groups, out_dir, args.time_limit) for name, q in QUESTIONS.items()] + [plot_overview(results, groups, out_dir, args.time_limit)]
    print("\nFiles in", out_dir, ":", ", ".join(p.name for p in plots), ", report.md, update_comparison.md, all_runs.csv, results.json")
    return None


if __name__ == "__main__":
    main()