"""
Random merely-monotone LQ-GNEPs: Section VI-A and Table I of

A. Bemporad, T. Tatarenko, "On Solving Monotone Linear-Quadratic Generalized Nash
Equilibrium Problems via Quadratic Programming," 2026.

Usage:
    python random_lq_gnep.py    # Table I (6 methods, 17 configs x 100 instances)

Methods (labels as in Table I):
    EG      extragradient method, step 0.99/||F||_2, projections by DAQP, stopped when the
            gap function (6), evaluated by solving an LP with DAQP, is below 1e-6
    EG-aug  extragradient method on the augmented game with a dual player, stopped when the
            complementarity gap, constraint violation, and stationarity residual are below 1e-6
    C       QP (9) solved by Clarabel
    C-r     reduced dual QP (20) solved by Clarabel
    D-p     PPA iterations (17) on QP (9) with DAQP, z^0 = 0, gamma_k = 1e4 (rho = 1e-4),
            warm-started active sets
    D-r-p   PPA iterations (17) on the reduced dual QP (20) with DAQP, z^0 = 0, gamma_k = 1e4
D-p and D-r-p stop when lambda'(b - A x) <= 1e-6. The QP-based methods are implemented in
NashOpt (nashopt.lq.qp_gnep). The reported CPU time includes all setup operations.

Results are saved to results/random_main.pkl; use summarize_results.py to print Table I.
Set N_INSTANCES and CONFIGS (comma-separated list of N) as environment variables for a quick
test; test results are saved with suffix _test.
"""

import os
import sys

# single-threaded BLAS, as in the paper (must be set before importing numpy)
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import time
import pickle
import warnings
import numpy as np
from nashopt.lq.qp_gnep import qp_gnep

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from generate_random_lq_gnep import generate_lq_gnep
from extragrad_gnep import extragradient_gnep
from extragrad_gnep_aug import extragradient_gnep as extragradient_gnep_aug

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
N_INSTANCES = int(os.environ.get("N_INSTANCES", 100))
SEED = 0
CONFIGS = [int(v) for v in os.environ.get("CONFIGS", "2,5,10,20,50,100").split(",")]
RUNS = [
    lambda N: (N, 2, N//2, 0, N//8),
    lambda N: (N, 2, 2*N, 0, N//2),
    lambda N: (N, 2, 2*N, N//3, N//2),
]
GAP_TOL = 1e-6
RHO = 1e-4

SOLVERS = {
    "EG": dict(kind="eg"),
    "EG-aug": dict(kind="eg_aug"),
    "C": dict(kind="qp", solver="clarabel", proximal=False, reduced=False),
    "C-r": dict(kind="qp", solver="clarabel", proximal=False, reduced=True),
    "D-p": dict(kind="qp", solver="daqp", proximal=True, reduced=False, guler=False, rho=RHO),
    "D-r-p": dict(kind="qp", solver="daqp", proximal=True, reduced=True, guler=False, rho=RHO),
}


def instance_seed(N, n, m, q, m_act, inst):
    return int(np.random.SeedSequence([SEED, N, n, m, q, m_act, inst]).generate_state(1)[0])


def run_solver(name, d, opts=None):
    """Return (result, wall-clock time including setup). result is None on exception."""
    N, n = d["N"], d["n"]
    E = d["E"] if d["E"].shape[0] > 0 else None
    h = d["h"] if d["E"].shape[0] > 0 else None
    args = dict(dim=[n]*N, Q=d["Q"], c=d["c"], A=d["A"], b=d["b"], Aeq=E, beq=h)
    s = dict(SOLVERS[name]) if name in SOLVERS else {}
    if opts is not None:
        s.update(opts)
    kind = s.pop("kind")
    t0 = time.perf_counter()
    try:
        if kind == "eg":
            res = extragradient_gnep(**args, tol=GAP_TOL, maxiter=20000)
        elif kind == "eg_aug":
            res = extragradient_gnep_aug(**args, tol=GAP_TOL, feas_tol=GAP_TOL, maxiter=100000)
        else:
            res = qp_gnep(**args, tol=GAP_TOL, **s)
    except Exception as e:
        return None, np.nan, str(e)
    return res, time.perf_counter() - t0, ""


def metrics(res, wall):
    if res is None:
        return dict(ok=False, wall=np.nan)
    return dict(ok=bool(res.info.get("converged", True)), wall=wall, solve=float(res.elapsed_time),
                setup=float(getattr(res, "setup_time", np.nan)), iters=int(res.num_iters),
                prox_iters=int(res.info.get("prox_iters", -1)))


def gen(N, n, m, q, m_act, inst):
    d = generate_lq_gnep(N=N, n=n, m=m, m_act=m_act, q=q, seed=instance_seed(N, n, m, q, m_act, inst),
                         monotone_eps=0.)
    if q == 0:
        d["E"] = np.zeros((0, N*n))
        d["h"] = np.zeros(0)
    return d


def warmup():
    d = gen(5, 2, 10, 1, 5, 0)
    for name in SOLVERS:
        run_solver(name, d)


def configs():
    seen = []
    for run in RUNS:
        for N in CONFIGS:
            cfg = run(N)
            if cfg not in seen:
                seen.append(cfg)
    return sorted(seen, key=lambda c: (c[0], c[3], c[2]))


def part_main():
    out = {}
    for cfg in configs():
        N, n, m, q, m_act = cfg
        print(f"N={N} m={m} q={q}", flush=True)
        rows = {name: [] for name in SOLVERS}
        for inst in range(N_INSTANCES):
            d = gen(N, n, m, q, m_act, inst)
            for name in SOLVERS:
                res, wall, _ = run_solver(name, d)
                rows[name].append(metrics(res, wall))
        out[cfg] = rows
        summarize_cfg(cfg, rows)
    return out


def summarize_cfg(cfg, rows):
    for name, r in rows.items():
        ok = sum(1 for v in r if v["ok"])
        w = np.array([v["wall"] for v in r]) * 1e3
        px = np.nanmax([v.get("prox_iters", np.nan) for v in r])
        print(f"  {name:7s} ok={ok:3d} CPU time mean={np.nanmean(w):9.3f} max={np.nanmax(w):9.3f} ms"
              + (f"  PPA steps max={px:.0f}" if name.startswith("D-") else ""), flush=True)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    warmup()
    res = part_main()
    full = N_INSTANCES == 100 and CONFIGS == [2, 5, 10, 20, 50, 100]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    fname = os.path.join(RESULTS_DIR, f"random_main{'' if full else '_test'}.pkl")  # test runs do not overwrite
    with open(fname, "wb") as fh:
        pickle.dump(res, fh)
    print(f"results saved to {fname}")
