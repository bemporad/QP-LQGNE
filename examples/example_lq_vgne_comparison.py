"""
Benchmark merely (and not strongly) monotone variational GNEP (vGNE) LQ problems with N players,
each with n decision variables.

Player i solves:
    min_{x_i}  f_i(x) = (1/2) x^T Q_i x + c_i^T x
    subject to  A x <= b,   A_eq x = b_eq,   lb <= x <= ub

Monotonicity is enforced by computing

    sigma = lambda_min((G + G^T)/2)

and adding (-sigma+MONOTONE_EPS)*I_n to every diagonal block Q_i^{(ii)}.

This shifts all eigenvalues of (G + G^T)/2 by -sigma exactly, giving
lambda_min((G_new + G_new^T)/2) = MONOTONE_EPS.

This code has been used to generate the results of Section 7.1 in the paper:

[1] A. Bemporad, T. Tatarenko, "Solving Monotone Linear-Quadratic Generalized Nash Equilibrium Problems via Quadratic Programming," 2026.

(C) 2026 A. Bemporad
"""

import numpy as np
import warnings
from nashopt import GNEP_LQ
import daqp
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from generate_random_lq_gnep import generate_lq_gnep
from extragrad_gnep import extragradient_gnep
from qp_gnep import qp_gnep
from apg_qp_gnep import apg_qp_gnep
from extragrad_gnep_outer_numba import extragradient_gnep as extragradient_gnep_outer

N_INSTANCES = 10 # 100
CONFIGS = [2, 5, 10, 50] #, 50, 100] # Values of N to test; n, m, q are determined by RUNS
MONOTONE_EPS = 0.e-8   # 0 = merely monotone, >0 = strongly monotone with this eps as lambda_min((G+G^T)/2)
#MONOTONE_EPS = 1. # strongly monotone
#MONOTONE_EPS = -3. # non-monotone
GAP_TOL = 1.e-6 # tolerance for complementarity slackness gap termination
daqp_rho = max(1.e-4,1.e-4-MONOTONE_EPS)

PROX_ONLY = False # set to True to test only proximal variants of qp_gnep();
REDUCED_ONLY = False # set to True to test only reduced QP (opt. vars = lambda's only)
USE_ANDERSON_ACCEL = False # set to True to test Anderson acceleration for daqp
USE_GULER_ACCEL = True # set to True to test Güler acceleration for daqp with proximal-point iters
EVAL_BEST_RESPONSE_GAP = False # set to True to evaluate the best-response gap of the computed solution, which requires solving N QPs (one per player). This is the sum over i=1...N of f_i(x_i^*, x_{-i}^*) - min_{x_i} f_i(x_i, x_{-i}^*), where x^* is the computed solution. This is a measure of how close the computed solution is to a true Nash equilibrium.
SHOW_GAP = False # evaluate and show the complimentarity slackness violation, GAP = lambda'(b-Ax)
SHOW_ITER = False # show number of iterations for solvers that report it

# QP_GNEP_SOLVERS: base solver names supported by qp_gnep() with all 4 (proximal x reduced) cases
QP_GNEP_SOLVERS = ["daqp", "clarabel"]
SOLVERS = ["clarabel", "daqp", "extragrad", "apg_qp_gnep"] #, "extragrad_outer"

# Effective solver list: (display_name, solver_name, proximal, reduced)
# QP_GNEP_SOLVERS are expanded into all 4 combinations; other solvers appear once.
EFFECTIVE_SOLVERS = []
for _s in SOLVERS:
    if _s in QP_GNEP_SOLVERS:
        for _prox in [True] if PROX_ONLY else [False, True]:
            for _red in [True] if REDUCED_ONLY else [True, False]:
                _prox_tag = "prox"   if _prox else "direct"
                _red_tag  = "red"    if _red  else "full"
                EFFECTIVE_SOLVERS.append((f"{_s}/{_red_tag}/{_prox_tag}", _s, _prox, _red, False))
        if _s == "daqp" and USE_ANDERSON_ACCEL:
            EFFECTIVE_SOLVERS.append(("D-r-a", "daqp", True, True, True))
    elif _s == "apg_qp_gnep":
        EFFECTIVE_SOLVERS.append(("APG-QP", _s, None, None, False))
    else:
        EFFECTIVE_SOLVERS.append((_s, _s, None, None, False))

# N, n, m, q, m_act varies per run
RUNS = [
    ("no equalities ($q=0$), few inequalities",    lambda N: (N, 2, N//2,    0, N//8)),
    ("no equalities ($q=0$), many inequalities",   lambda N: (N, 2, 2*N,    0, N//2)),
    ("equalities ($q=\\lfloor N/3 \\rfloor$)",     lambda N: (N, 2, 2*N, N//3, N//2)),
]

def solve_one(N, n, Q_sym, c_nash, AA, bb, lb, ub, Aeq, beq, solver, proximal=None, reduced=False, anderson=False):
    """
    Returns (elapsed_time, success, x, num_iters).
    elapsed_time is NaN when the solver is skipped, raises, or returns None.
    proximal and reduced are passed to qp_gnep() for QP_GNEP_SOLVERS; ignored for others.
    """

    # daqp without proximal and without reduction has a semidefinite Hessian -- skip
    if solver == "daqp" and not proximal and not anderson:
        return float("nan"), False, None, None, None, None
    if solver == "clarabel" and proximal:
        return float("nan"), False, None, None, None, None

    try:
        if solver == "apg_qp_gnep":
            res = apg_qp_gnep(
                dim=[n] * N, Q=Q_sym, c=c_nash,
                A=AA, b=bb, lb=lb, ub=ub, Aeq=Aeq, beq=beq,
                nu=0.99, tol=GAP_TOL, maxiter=10000, verbose=False
            )
        elif solver == "extragrad":
            res = extragradient_gnep(
                dim=[n] * N, Q=Q_sym, c=c_nash,
                A=AA, b=bb, lb=lb, ub=ub, Aeq=Aeq, beq=beq,
                tol=GAP_TOL, maxiter=20000, verbose=False, get_lambda = False
            )
        elif solver == "extragrad_outer":
            res = extragradient_gnep_outer(
                dim=[n] * N, Q=Q_sym, c=c_nash,
                A=AA, b=bb, lb=lb, ub=ub, Aeq=Aeq, beq=beq,
                tol=GAP_TOL, feas_tol=GAP_TOL, maxiter=100000, verbose=False
            )
        elif solver == "daqp":
            res = qp_gnep(
                dim=[n] * N, Q=Q_sym, c=c_nash,
                A=AA, b=bb, lb=lb, ub=ub, Aeq=Aeq, beq=beq,
                proximal=proximal, solver=solver, reduced=reduced, verbose=False,
                anderson=anderson, rho=daqp_rho, tol=GAP_TOL, guler=USE_GULER_ACCEL            
                )            
        elif solver in QP_GNEP_SOLVERS:
            res = qp_gnep(
                dim=[n] * N, Q=Q_sym, c=c_nash,
                A=AA, b=bb, lb=lb, ub=ub, Aeq=Aeq, beq=beq,
                proximal=proximal, solver=solver, reduced=reduced, verbose=False,
                anderson=anderson, tol = GAP_TOL
            )
        else:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                gnep = GNEP_LQ(
                    dim=[n] * N, Q=Q_sym, c=c_nash,
                    A=AA, b=bb, lb=lb, ub=ub, Aeq=Aeq, beq=beq,
                    variational=True, solver=solver
                )
            res = gnep.solve() # see https://darnstrom.github.io/daqp/parameters/ for DR-DAQP solver parameters
    except Exception:
        return float("nan"), False, None, None, None, None

    t = float(res.elapsed_time)
    iters = int(res.num_iters) if hasattr(res, "num_iters") else None

    # Determine success from solver-specific fields
    if hasattr(res, "success"):
        ok = bool(res.success)
    elif hasattr(res, "info") and isinstance(res.info, dict):
        ok = bool(res.info.get("converged", True))
    else:
        ok = True
        
    if EVAL_BEST_RESPONSE_GAP:
        xstar = res.x

        ni_value = 0.0
        for i in range(N):        
            # f_i(x_i^*, x_{-i}^*) - min_{x_i} f_i(x_i, x_{-i}^*)
            ii = np.arange(n*i, n*(i+1))
            not_i = np.hstack((np.arange(n*i), np.arange(n*(i+1), N*n)))
            xmi = xstar[not_i]
            Qi = np.array(Q_sym[i][ii,:][:,ii])
            ci = c_nash[i][ii]+(Q_sym[i][ii, :][:, not_i]@xmi).reshape(-1)
            bi = bb-(AA[:,not_i]@xmi).reshape(-1)
            beqi = beq-(Aeq[:,not_i]@xmi).reshape(-1)

            Ai = AA[:,ii] if AA is not None else None
            Aeqi = Aeq[:,ii] if Aeq is not None else None
            
            lbi = lb[ii] if lb is not None else None
            ubi = ub[ii] if ub is not None else None

            ncon = Ai.shape[0] if Ai is not None else 0
            nvar = n
            neq = Aeqi.shape[0] if Aeqi is not None else 0
            
            AAi = np.zeros((ncon+neq, nvar))
            bui = np.zeros(ncon+neq)
            bli = np.zeros(ncon+neq)
        
            if ncon>0:
                AAi[:ncon, :] = Ai
                bui[:ncon] = bi
                bli[:ncon] = -np.inf*np.ones(ncon)
            if neq>0:
                AAi[ncon:ncon+neq, :] = Aeqi
                bui[ncon:ncon+neq] = beqi
                bli[ncon:ncon+neq] = beqi
            if lbi is not None or ubi is not None:
                AAi = np.vstack((AAi, np.eye(n)))
            if lbi is not None:
                bli = np.hstack((bli, lbi))
            if ubi is not None:
                bui = np.hstack((bui, ubi))
        
            # Extend with slack epsilon: relax AAi*x <= bui to AAi*x <= bui + epsilon,
            # penalized by .5*rho_eps*epsilon**2 in the objective
            rho_eps = 1e6
            nvar_ext = nvar + 1
            Qi_ext = np.zeros((nvar_ext, nvar_ext))
            Qi_ext[:nvar, :nvar] = Qi
            Qi_ext[nvar, nvar] = rho_eps
            ci_ext = np.zeros(nvar_ext)
            ci_ext[:nvar] = ci
            n_rows_AAi = AAi.shape[0]
            AAi_ext = np.zeros((n_rows_AAi, nvar_ext))
            AAi_ext[:, :nvar] = AAi
            if ncon > 0:
                AAi_ext[:ncon, nvar] = -1.0  # AAi*x - epsilon <= bui

            # Initial active set
            sense = np.zeros(n_rows_AAi, dtype=np.int32)
            #if neq>0:
            #    sense[ncon:ncon+neq] = 5 # equality constraints are active and immutable

            xii_ext, _, flag, report = daqp.solve(Qi_ext, ci_ext, AAi_ext, bui+1.e-10, bli-1.e-10, sense=sense)

            if flag < 1:
                raise ValueError(f"QP solver failed with flag {flag}. See report for details:\n {report}")

            xii = xii_ext[:nvar]

            xi = xstar.copy()            
            xi[ii] = xii
            fi = 0.5 * xstar @ Q_sym[i] @ xstar + c_nash[i] @ xstar
            fi_min = 0.5 * xi @ Q_sym[i] @ xi + c_nash[i] @ xi
            gap_i = fi - fi_min
            ni_value += gap_i
    else:
        ni_value = None

    if SHOW_GAP:
        if solver == "extragrad" or solver == "extragrad_outer":
            gap = res.info["final_gap"]
        elif hasattr(res, "lam"):
            gap = res.lam[:len(bb)] @ (bb - AA @ res.x)  # complimentarity slackness violation
            # take first len(bb) entries of lam, since the rest are for equality constraints in some 
        else:
            gap = np.nan
    else:
        gap = np.nan
        
    return t, ok, res.x, iters, ni_value, gap

def warmup():
    return


def run_benchmark(expand_fn, rng):
    """Run all configs/solvers for one expand function; return (times, success, solutions, iters_data)."""
    names      = [name for name, _, _, _, _ in EFFECTIVE_SOLVERS]
    times      = {name: [[] for _ in CONFIGS] for name in names}
    success    = {name: [[] for _ in CONFIGS] for name in names}
    solutions  = {name: [[] for _ in CONFIGS] for name in names}
    iters_data = {name: [[] for _ in CONFIGS] for name in names}
    NI_values  = {name: [[] for _ in CONFIGS] for name in names}
    gaps       = {name: [[] for _ in CONFIGS] for name in names}

    for cfg_idx, N_raw in enumerate(CONFIGS):
        N, n, m, q, m_act = expand_fn(N_raw)
        nvar = N * n
        print(f"\n{'='*66}")
        print(f"  Config {cfg_idx + 1}/{len(CONFIGS)}: "
              f"N={N}, n={n}, m={m}, q={q}, m_act={m_act}  (nvar={nvar})")
        print(f"{'='*66}")

        for inst in range(N_INSTANCES):
            if (inst + 1) % 5 == 0:
                print(f"  instance {inst + 1}/{N_INSTANCES}")

            data = generate_lq_gnep(
                N=N,
                n=n,
                m=m,
                m_act=m_act,
                q=q,
                seed=None,
                monotone_eps=MONOTONE_EPS,
            )
            Q_sym, c_nash, AA, bb, Aeq, beq = data["Q"], data["c"], data["A"], data["b"], data["E"], data["h"]
            lb = None
            ub = None

            for name, solver, proximal, reduced, anderson in EFFECTIVE_SOLVERS:
                t, ok, x, it, ni_value, gap = solve_one(
                    N, n, Q_sym, c_nash, AA, bb, lb, ub, Aeq, beq,
                    solver, proximal, reduced, anderson
                )
                times[name][cfg_idx].append(t)
                success[name][cfg_idx].append(ok)
                solutions[name][cfg_idx].append(x)
                iters_data[name][cfg_idx].append(it)
                NI_values[name][cfg_idx].append(ni_value)
                gaps[name][cfg_idx].append(gap)

                # if ok:
                #     print(f"# active constraints = {np.sum([AA@x-bb >= -1.e-8])}")

        # Print per-config timing summary to console
        col = max(len(nm) for nm in names)
        print(f"\n  {'Solver':<{col}}  {'mean(s)':>10}  {'succ':>8}")
        print(f"  {'-'*col}  {'-'*10}  {'-'*8}")
        for name in names:
            ts    = times[name][cfg_idx]
            scs   = success[name][cfg_idx]
            valid = [t for t in ts if not np.isnan(t)]
            if not valid:
                continue
            n_ok  = sum(scs)
            print(f"  {name:<{col}}  {np.mean(valid):10.6f}"
                  f"  {n_ok:3d}/{N_INSTANCES}")

    return times, success, solutions, iters_data, NI_values, gaps


_LABEL_MAP = {
    "daqp/red/prox":       "D-r-p",
    "daqp/red/direct":     "D-r",
    "daqp/full/prox":      "D-p",
    "daqp/full/direct":    "D",
    "clarabel/red/prox":   "C-r-p",
    "clarabel/red/direct": "C-r",
    "clarabel/full/prox":  "C-p",
    "clarabel/full/direct":"C",
    "APG-QP":              "APG-QP",
    "extragrad":           "EG",
    "extragrad_outer":     "EG-out",
}
_DESIRED_ORDER = ["EG", "EG-out", "APG-QP", "C", "C-r", "D-r", "D-p", "D-r-p"]


def _col_label(name):
    return _LABEL_MAP.get(name, name)


def _ordered_active(names, all_results):
    active = [nm for nm in names
              if any(v is not None and not (isinstance(v, float) and np.isnan(v))
                     for _, data, _, _, _, _ in all_results
                     for cfg_ts in data[nm]
                     for v in cfg_ts)]
    _reverse_map = {v: k for k, v in _LABEL_MAP.items()}
    ordered = [_reverse_map[lbl] for lbl in _DESIRED_ORDER
               if _reverse_map.get(lbl) in active]
    for nm in active:
        if nm not in ordered:
            ordered.append(nm)
    return ordered


def _build_col_spec_header(ordered_active):
    col_spec = "rrr|"
    for nm in ordered_active:
        col_spec += "r|" if _col_label(nm) == "EG" else "r"
    header = " & ".join(["$N$", "$m$", "$q$"] + [_col_label(n) for n in ordered_active]) + r" \\"
    return col_spec, header


def make_latex_table(all_results):
    """Return a single LaTeX table of mean CPU times (ms) for all RUNs combined."""
    names = [name for name, _, _, _, _ in EFFECTIVE_SOLVERS]
    ordered_active = _ordered_active(names, all_results)
    col_spec, header = _build_col_spec_header(ordered_active)

    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Mean CPU time (ms)}",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        r"  \hline",
        f"  {header}",
        r"  \hline",
    ]

    rows_dict = {}
    for _, times, expand_fn, _, _ in all_results:
        for cfg_idx, N_raw in enumerate(CONFIGS):
            N, _, m, q, m_act = expand_fn(N_raw)
            key = (N, m, q, m_act)
            if key not in rows_dict:
                rows_dict[key] = {}
            for name in ordered_active:
                if name not in rows_dict[key]:
                    valid = [t for t in times[name][cfg_idx] if not np.isnan(t)]
                    rows_dict[key][name] = np.mean(valid) * 1000 if valid else None

    for key in sorted(rows_dict):
        N, m, q, m_act = key
        vals = {name: rows_dict[key].get(name) for name in ordered_active}
        numeric = [v for v in vals.values() if v is not None]
        best = min(numeric) if numeric else None
        cells = [str(N), str(m), str(q)]
        for name in ordered_active:
            v = vals[name]
            if v is None:
                cells.append("--")
            elif best is not None and v == best:
                cells.append(r"\textbf{" + f"{v:.2f}" + "}")
            else:
                cells.append(f"{v:.2f}")
        lines.append("  " + " & ".join(cells) + r" \\")

    lines += [
        r"  \hline",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def make_latex_table_worst(all_results):
    """Return a single LaTeX table of worst-case CPU times (ms) for all RUNs combined."""
    names = [name for name, _, _, _, _ in EFFECTIVE_SOLVERS]
    ordered_active = _ordered_active(names, all_results)
    col_spec, header = _build_col_spec_header(ordered_active)

    lines = [
        r"\begin{table}[t]",
        r"  \centering",
        r"  \caption{Worst-case CPU time (ms)}",
        f"  \\begin{{tabular}}{{{col_spec}}}",
        r"  \hline",
        f"  {header}",
        r"  \hline",
    ]

    rows_dict = {}
    for _, times, expand_fn, _, _ in all_results:
        for cfg_idx, N_raw in enumerate(CONFIGS):
            N, _, m, q, m_act = expand_fn(N_raw)
            key = (N, m, q, m_act)
            if key not in rows_dict:
                rows_dict[key] = {}
            for name in ordered_active:
                if name not in rows_dict[key]:
                    valid = [t for t in times[name][cfg_idx] if not np.isnan(t)]
                    rows_dict[key][name] = np.max(valid) * 1000 if valid else None

    for key in sorted(rows_dict):
        N, m, q, m_act = key
        vals = {name: rows_dict[key].get(name) for name in ordered_active}
        numeric = [v for v in vals.values() if v is not None]
        best = min(numeric) if numeric else None
        cells = [str(N), str(m), str(q)]
        for name in ordered_active:
            v = vals[name]
            if v is None:
                cells.append("--")
            elif best is not None and v == best:
                cells.append(r"\textbf{" + f"{v:.2f}" + "}")
            else:
                cells.append(f"{v:.2f}")
        lines.append("  " + " & ".join(cells) + r" \\")

    lines += [
        r"  \hline",
        r"  \end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def _render_table(header, rows, bold=None, seps=None):
    """
    Render a plain-text table for terminal output.
    header: list of column header strings.
    rows: list of data rows (each a list of strings), same number of columns as header.
    bold: optional list of per-row bool lists (same shape as rows); True cells are
        rendered with ANSI bold.
    seps: optional set of column indices after which a " | " separator is drawn
        instead of the default "  " gap (used to visually group columns).
    Returns the table as a single string.
    """
    ncols = len(header)
    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def join(cells, bolds=None):
        parts = []
        for i, cell in enumerate(cells):
            text = cell.rjust(widths[i])
            if bolds is not None and bolds[i]:
                text = "\033[1m" + text + "\033[0m"
            parts.append(text)
        out = parts[0]
        for i in range(1, ncols):
            out += " | " if (seps and (i - 1) in seps) else "  "
            out += parts[i]
        return out

    header_line = join(header)
    lines = [header_line, "-" * len(header_line)]
    for ridx, row in enumerate(rows):
        lines.append(join(row, bold[ridx] if bold else None))
    return "\n".join(lines)


def make_terminal_table_combined(all_results):
    """Return a terminal table with mean CPU times, iterations, and optionally gap."""
    names = [name for name, _, _, _, _ in EFFECTIVE_SOLVERS]
    ordered_active = _ordered_active(names, all_results)

    def solver_subheaders(name):
        headers = ["ms"]
        if SHOW_GAP:
            headers.append("gap")
        if SHOW_ITER and "clarabel" not in name:
            headers.append("it")
        return headers

    header = ["N", "m", "q"]
    seps = {2}
    col_idx = 3
    for i, nm in enumerate(ordered_active):
        lbl = _col_label(nm)
        subs = solver_subheaders(nm)
        for sh in subs:
            header.append(f"{lbl}[{sh}]" if len(subs) > 1 else lbl)
        col_idx += len(subs)
        if i < len(ordered_active) - 1:
            seps.add(col_idx - 1)

    rows_dict = {}
    for _, times, expand_fn, iters_data, _, gap_data in all_results:
        for cfg_idx, N_raw in enumerate(CONFIGS):
            N, _, m, q, m_act = expand_fn(N_raw)
            key = (N, m, q, m_act)
            if key not in rows_dict:
                rows_dict[key] = {}
            for name in ordered_active:
                if name not in rows_dict[key]:
                    valid_t = [t for t in times[name][cfg_idx] if not np.isnan(t)]
                    valid_i = [it for it in iters_data[name][cfg_idx] if it is not None]
                    valid_g = [g for g in gap_data[name][cfg_idx] if not np.isnan(g)]
                    t_mean = np.mean(valid_t) * 1000 if valid_t else None
                    i_mean = int(round(np.mean(valid_i))) if valid_i else None
                    g_mean = np.mean(valid_g) if valid_g else None
                    rows_dict[key][name] = (t_mean, i_mean, g_mean)

    data_rows, bold_rows = [], []
    for key in sorted(rows_dict):
        N, m, q, m_act = key
        vals = {name: rows_dict[key].get(name) for name in ordered_active}
        numeric_t = [v[0] for v in vals.values() if v is not None and v[0] is not None]
        best_t = min(numeric_t) if numeric_t else None
        row = [str(N), str(m), str(q)]
        bold = [False, False, False]
        for name in ordered_active:
            v = vals[name]
            subs = solver_subheaders(name)
            if v is None or v[0] is None:
                row.extend(["--"] * len(subs))
                bold.extend([False] * len(subs))
                continue
            t_val, i_val, g_val = v
            t_str = f"{t_val:.2f}"
            row.append(t_str)
            bold.append(best_t is not None and t_val == best_t)
            if SHOW_GAP:
                row.append(f"{g_val:.0e}" if g_val is not None else "--")
                bold.append(False)
            if SHOW_ITER and "clarabel" not in name:
                row.append(str(i_val) if i_val is not None else "--")
                bold.append(False)
        data_rows.append(row)
        bold_rows.append(bold)

    title_items = ["Mean CPU time (ms)"]
    if SHOW_ITER:
        title_items.append("mean iterations")
    if SHOW_GAP:
        title_items.append("mean complementarity gap")
    if len(title_items) == 1:
        title = title_items[0]
    elif len(title_items) == 2:
        title = " and ".join(title_items)
    else:
        title = ", ".join(title_items[:-1]) + ", and " + title_items[-1]

    table = _render_table(header, data_rows, bold=bold_rows, seps=seps)
    return f"{title}\n\n{table}"


def make_terminal_ni_values(all_results):
    """Return a terminal table of mean Nikaido-Isoda values (best-response gap) for all RUNs."""
    names = [name for name, _, _, _, _ in EFFECTIVE_SOLVERS]

    active = [nm for nm in names
              if any(v is not None
                     for _, _, _, _, ni_data, _ in all_results
                     for cfg_vals in ni_data[nm]
                     for v in cfg_vals)]
    _reverse_map = {v: k for k, v in _LABEL_MAP.items()}
    ordered_active = [_reverse_map[lbl] for lbl in _DESIRED_ORDER
                      if _reverse_map.get(lbl) in active]
    for nm in active:
        if nm not in ordered_active:
            ordered_active.append(nm)

    header = ["N", "m", "q"] + [_col_label(nm) for nm in ordered_active]
    seps = {2}

    rows_dict = {}
    for _, _, expand_fn, _, ni_data, _ in all_results:
        for cfg_idx, N_raw in enumerate(CONFIGS):
            N, _, m, q, m_act = expand_fn(N_raw)
            key = (N, m, q, m_act)
            if key not in rows_dict:
                rows_dict[key] = {}
            for name in ordered_active:
                if name not in rows_dict[key]:
                    valid = [v for v in ni_data[name][cfg_idx] if v is not None]
                    rows_dict[key][name] = np.mean(valid) if valid else None

    data_rows, bold_rows = [], []
    for key in sorted(rows_dict):
        N, m, q, m_act = key
        vals = {name: rows_dict[key].get(name) for name in ordered_active}
        numeric = [v for v in vals.values() if v is not None]
        best = min(numeric) if numeric else None
        row = [str(N), str(m), str(q)]
        bold = [False, False, False]
        for name in ordered_active:
            v = vals[name]
            if v is None:
                row.append("--")
                bold.append(False)
            else:
                row.append(f"{v:.2e}")
                bold.append(best is not None and v == best)
        data_rows.append(row)
        bold_rows.append(bold)

    table = _render_table(header, data_rows, bold=bold_rows, seps=seps)
    return f"Mean Nikaido-Isoda value (best-response gap)\n\n{table}"


warmup()
rng = np.random.default_rng(0)

all_results = []
for run_label, expand_fn in RUNS:
    print(f"\n{'#'*66}")
    print(f"  RUN: {run_label}")
    print(f"{'#'*66}")
    times, _, solutions, iters_data, ni_data, gap_data = run_benchmark(expand_fn, rng)
    all_results.append((run_label, times, expand_fn, iters_data, ni_data, gap_data))
    print()

    names = [name for name, _, _, _, _ in EFFECTIVE_SOLVERS]
    for i in range(len(names) - 1):
        try:
            diff = np.linalg.norm(solutions[names[i]][0][0] - solutions[names[-1]][0][0])
            print(f"solution difference ({names[i]} vs {names[-1]}): {diff}")
        except Exception:
            pass

print(f"\n\n{'='*66}")
print("  RESULTS: mean CPU time / iterations")
print(f"{'='*66}\n")
print(make_terminal_table_combined(all_results))

if EVAL_BEST_RESPONSE_GAP:
    print(f"\n\n{'='*66}")
    print("  RESULTS: Nikaido-Isoda values")
    print(f"{'='*66}\n")
    print(make_terminal_ni_values(all_results))
