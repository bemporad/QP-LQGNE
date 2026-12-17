"""
Print the numerical results reported in Section VI of

A. Bemporad, T. Tatarenko, "On Solving Monotone Linear-Quadratic Generalized Nash
Equilibrium Problems via Quadratic Programming," 2026.

from the files saved by random_lq_gnep.py, nonunique_vgne.py, and gtmpc.py in results/.

Usage:
    python summarize_results.py main       # Table I (LaTeX rows) and statistics of Section VI-A
    python summarize_results.py nonunique  # Table II (LaTeX rows) and statistics of Section VI-B
    python summarize_results.py mpc        # statistics of Fig. 1 and Section VI-C
"""

import os
import sys
import pickle
import numpy as np

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def load(name):
    with open(os.path.join(RESULTS_DIR, f"{name}.pkl"), "rb") as fh:
        return pickle.load(fh)


def arr(rows, key):
    return np.array([v.get(key, np.nan) for v in rows], dtype=float)


def latex_row(prefix, means):
    best = int(np.nanargmin(means))
    cells = [(r"\textbf{%.2f}" if j == best else "%.2f") % v for j, v in enumerate(means)]
    return prefix + " & ".join(cells) + r" \\"


def sci1(v):
    """v > 0 rounded to one significant digit, as LaTeX."""
    mant, ex = ("%.0e" % v).split("e")
    return r"$%s\cdot 10^{%d}$" % (mant, int(ex))


def table_main():
    names = ["EG", "EG-aug", "C", "C-r", "D-p", "D-r-p"]
    res = load("random_main")
    print("Table I: mean CPU time (ms), including setup")
    print("% N & m & q & " + " & ".join(names))
    for cfg in sorted(res, key=lambda c: (c[0], c[3], c[2])):
        N, n, m, q, m_act = cfg
        means = [np.nanmean(arr(res[cfg][nm], "wall")) * 1e3 for nm in names]
        print(latex_row(f"  {N} & {m} & {q} & ", means))
    print()
    for nm in names:
        allr = [v for cfg in res for v in res[cfg][nm]]
        print(f"  {nm:7s} solved={sum(v['ok'] for v in allr)}/{len(allr)}"
              + (f"  max PPA steps={np.nanmax(arr(allr, 'prox_iters')):.0f}" if nm.startswith("D-") else ""))


def table_nonunique():
    names = ["EG", "EG-aug", "D-p", "D-r-p"]
    res = load("nonunique_main")
    print("Table II: mean CPU time (ms), including setup, and max distance from the set of v-GNEs")
    print(r"% N & m & q & \ell & & " + " & ".join(names))
    for (N, n, m, q, r), c in res.items():
        rows = c["rows"]
        means = [np.nanmean(arr(rows[nm], "wall")) * 1e3 for nm in names]
        print(latex_row(f"  {N} & {m} & {q} & {r} & time & ", means))
        print("   &  &  &  & dist & " + " & ".join(sci1(np.nanmax(arr(rows[nm], "dist"))) for nm in names)
              + r" \\")
    print()
    for (N, n, m, q, r), c in res.items():
        rows = c["rows"]
        print(f"  N={N}: " + "  ".join(f"{nm} solved={sum(v['ok'] for v in rows[nm])}" for nm in names)
              + "  max PPA steps (D-p, D-r-p)="
              f"{max(np.nanmax(arr(rows['D-p'], 'prox_iters')), np.nanmax(arr(rows['D-r-p'], 'prox_iters'))):.0f}"
              f"  largest distance between the v-GNEs of different methods >= {np.min(c['spread']):.2f}")


def table_mpc():
    def med(r):
        return np.median(r["times"]) * 1e3

    fig = load("mpc_fig")
    print("Fig. 1: median CPU time per closed-loop step (ms)")
    speedup, setup, prox, dev, worst = [], [], [], [], []
    for yc in fig:
        print(f"  {'with' if yc else 'without'} output constraints")
        for T, c in fig[yc].items():
            d, dr = c["D-r-p"], c["DR-DAQP"]
            speedup.append(med(dr) / med(d))
            setup.append(np.median(d["setup"] / d["times"]))
            prox.append(max(c[k]["prox"].max() for k in ["D-p", "D-r-p"]))
            dev += [c[k]["dev"] for k in c if c[k] is not None]
            worst.append(d["times"].max() < dr["times"].max())
            print(f"    T={T:3d}: " + "  ".join(f"{k} {med(v):7.2f}" for k, v in c.items()))
    print(f"  D-r-p vs. DR-DAQP median speedup: {min(speedup):.1f}-{max(speedup):.1f}x;"
          f" D-r-p worst case lower: {all(worst)}; max PPA steps (D-p, D-r-p): {max(prox)};"
          f" setup / CPU time of D-r-p (median): {100*min(setup):.0f}-{100*max(setup):.0f}%;"
          f" max input deviation among solvers: {max(dev):.1e}")


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "main"
    {"main": table_main, "nonunique": table_nonunique, "mpc": table_mpc}[part]()
