"""
Game-theoretic MPC: Section VI-C and Fig. 1 of

A. Bemporad, T. Tatarenko, "On Solving Monotone Linear-Quadratic Generalized Nash
Equilibrium Problems via Quadratic Programming," 2026.

The condensed GT-MPC game of [Bemporad, 2026, Section 5.2] is built by
nashopt.NashLinearMPC (N = 4 agents, 8 states, 8 inputs, 8 outputs). With constraint horizon
Tc = 2, prediction horizon T in {25, 50, 75, 100}, and without/with soft output constraints,
at each of 50 closed-loop steps from x(0) = 0 the v-GNE is computed by the following solvers:
    DR-DAQP  Douglas-Rachford splitting with DAQP (strongly monotone LQ-GNEPs)
    D-r-p    PPA iterations (17) on the reduced dual QP (20) with DAQP, gamma_k = 1e4 (rho = 1e-4)
    D-p      PPA iterations (17) on QP (9) with DAQP, gamma_k = 1e4
    C-r      reduced dual QP (20) solved by Clarabel
D-p and D-r-p stop when lambda'(b - A x) <= 1e-8. The QP-based solvers are NashOpt's
qp_gnep, called by nashopt.GNEP_LQ; a thin wrapper only records the setup time and the
number of PPA steps. The reported CPU times are those measured by GNEP_LQ around the
solver call and include all setup operations (for D-r-p, the factorization of K and the
formation of H at every step).

The script also plots the closed-loop outputs y(t) and inputs u(t) for T = 50 with output
constraints (computed by D-r-p; all solvers return the same input trajectories, up to 2e-5),
with dashed lines showing the bounds 0 <= y <= 2 and -3 <= u <= 3.

Usage:
    python gtmpc.py         # run the closed-loop simulations, save results, and plot
    python gtmpc.py plot    # only redraw the figures from results/mpc_fig.pkl
Results are saved to results/mpc_fig.pkl, Fig. 1 to figures/example_mpc_timing*.pdf, and the
closed-loop trajectories to figures/example_mpc_closed_loop.pdf; use summarize_results.py mpc
to print the statistics quoted in the paper.
"""

import os

# single-threaded BLAS, as in the paper (must be set before importing numpy)
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")

import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nashopt import NashLinearMPC
import nashopt.lq.gnep_lq as _gnep_lq

_LAST = []


_qp_gnep_nashopt = _gnep_lq.qp_gnep


def _qp_gnep_wrap(*args, **kwargs):
    res = _qp_gnep_nashopt(*args, **kwargs)
    _LAST.append(res)
    return res


_gnep_lq.qp_gnep = _qp_gnep_wrap  # NashOpt's qp_gnep, wrapped to record setup time and PPA steps

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

N = 4
nui = 2
sizes = [nui] * N
nu = sum(sizes)
nx = 2 * N
ny = nu
Tsim = 50
ref = np.array([1., 2.] * N)
RHO = 1e-4  # gamma_k = 1/RHO
TOL = 1e-8

SOLVERS = [
    ("DR-DAQP", "dr_daqp", {}),
    ("D-r-p", "qp_gnep", dict(solver="daqp", proximal=True, reduced=True, guler=False, rho=RHO, tol=TOL)),
    ("D-p", "qp_gnep", dict(solver="daqp", proximal=True, reduced=False, guler=False, rho=RHO, tol=TOL)),
    ("C-r", "qp_gnep", dict(solver="clarabel", proximal=False, reduced=True)),
]


def make_plant(seed):
    rng = np.random.RandomState(seed)
    np.random.seed(seed)
    A = rng.randn(nx, nx)
    B = rng.randn(nx, nu)
    C = rng.randn(ny, nx)
    A = A / max(abs(np.linalg.eigvals(A))) * 0.95
    DC = C @ np.linalg.inv(np.eye(nx) - A) @ B
    C = np.linalg.inv(DC) @ C
    return A, B, C


def build_mpc(plant, T, Tc, yc, Qdu_weight=3.):
    A, B, C = plant
    Qy, Qdu = [], []
    for i in range(N):
        Qyi = np.eye(ny)
        Qyi[i*nui:(i+1)*nui, i*nui:(i+1)*nui] = 2. * np.eye(nui)
        Qy.append(Qyi)
        Qdu.append(Qdu_weight * np.eye(nui))
    ymin = np.zeros(ny) if yc else None
    ymax = 2. * np.ones(ny) if yc else None
    mpc = NashLinearMPC(sizes, A, B, C, Qy, Qdu, T, ymin=ymin, ymax=ymax,
                        umin=-3. * np.ones(nu), umax=3. * np.ones(nu), dumin=None, dumax=None,
                        Qeps=1e3 / 2., Qeps2=1e3, Tc=Tc)
    return mpc


def pseudo_gradient(mpc):
    nz = sum(mpc.sizes)
    F = np.zeros((nz, nz))
    off = 0
    for i in range(N):
        F[off:off+mpc.sizes[i], :] = mpc.H[i][off:off+mpc.sizes[i], :]
        off += mpc.sizes[i]
    return F


def min_eig_Fs(mpc):
    F = pseudo_gradient(mpc)
    return np.linalg.eigvalsh(0.5 * (F + F.T))[0]


def num_constraints(mpc):
    return mpc.A_con.shape[0] + int(np.sum(np.isfinite(mpc.lb))) + int(np.sum(np.isfinite(mpc.ub)))


def closed_loop(mpc, plant, solver, opts):
    A, B, C = plant
    x = np.zeros(nx)
    u1 = np.zeros(nu)
    mpc.solve(x, u1, ref, variational=True, solver=solver, solver_options=dict(opts))  # warm-up
    times, U, setup, prox, fails = [], [], [], [], 0
    for k in range(Tsim):
        _LAST.clear()
        try:
            sol = mpc.solve(x, u1, ref, variational=True, solver=solver, solver_options=dict(opts))
        except Exception:
            return None
        if _LAST:
            r = _LAST[-1]
            setup.append(r.setup_time)
            prox.append(r.info.get("prox_iters", 1))
            fails += int(not r.info.get("converged", True))
        times.append(sol.elapsed_time_solver)
        U.append(sol.u)
        x = A @ x + B @ sol.u
        u1 = sol.u
    return dict(times=np.array(times), U=np.array(U), setup=np.array(setup), prox=np.array(prox), fails=fails)


def run_case(mpc, plant, label=""):
    out = {}
    U0 = None
    for name, solver, opts in SOLVERS:
        r = closed_loop(mpc, plant, solver, opts)
        if r is None:
            print(f"  {label} {name:8s}: FAILED", flush=True)
            out[name] = None
            continue
        if U0 is None:
            U0 = r["U"]
        r["dev"] = np.max(np.abs(r["U"] - U0))
        out[name] = r
        t = r["times"] * 1e3
        extra = ""
        if len(r["setup"]):
            extra = (f" setup med={1e3*np.median(r['setup']):.3f}ms prox(max)={r['prox'].max()}"
                     f" fails={r['fails']}")
        print(f"  {label} {name:8s}: min={t.min():8.3f} med={np.median(t):8.3f} max={t.max():8.3f} ms"
              f"  dev={r['dev']:.1e}{extra}", flush=True)
    return out


def part_fig():
    plant = make_plant(29)
    res = {}
    for yc in [False, True]:
        res[yc] = {}
        for T in [25, 50, 75, 100]:
            mpc = build_mpc(plant, T, 2, yc)
            print(f"yc={yc} T={T}: n={sum(mpc.sizes)} m={num_constraints(mpc)} "
                  f"min eig(F_s)={min_eig_Fs(mpc):.3e}", flush=True)
            res[yc][T] = run_case(mpc, plant, f"T={T}")
        plot_fig(res[yc], yc)
    plot_trajectories(res[True][50], plant)
    return res


def plot_fig(res_yc, yc):
    T_values = sorted(res_yc.keys())
    labels = [s[0] for s in SOLVERS]
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    bw = 1.0 / len(labels)
    fig, ax = plt.subplots(figsize=(2.6, 1.9))
    for idx, label in enumerate(labels):
        t_ms = [res_yc[T][label]["times"] * 1e3 for T in T_values]
        med = np.array([np.median(t) for t in t_ms])
        mn = np.array([np.min(t) for t in t_ms])
        mx = np.array([np.max(t) for t in t_ms])
        xp = np.arange(len(T_values)) + (idx - (len(labels) - 1) / 2) * bw
        ax.bar(xp, mx - mn, bottom=mn, width=bw * 0.9, color=colors[idx], alpha=0.5, label=label)
        ax.hlines(med, xp - bw * 0.45, xp + bw * 0.45, colors=colors[idx], linewidth=1.5)
    ax.set_xticks(np.arange(len(T_values)))
    ax.set_xticklabels(T_values, fontsize=6)
    ax.tick_params(axis="y", labelsize=6)
    ax.set_xlabel("prediction horizon $T$", fontsize=7)
    ax.set_ylabel("CPU time (ms)", fontsize=7)
    ax.set_yscale("log")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), fontsize=6, ncol=len(labels), frameon=False,
              handlelength=1.0, handletextpad=0.4, columnspacing=0.8, borderaxespad=0.1)
    ax.grid(True, which="both", linestyle="--", linewidth=0.4, axis="y")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, f'example_mpc_timing{"_yc" if yc else ""}.pdf'), bbox_inches="tight")


def plot_trajectories(res_T, plant, solver="D-r-p", ymin=0., ymax=2., umin=-3., umax=3.):
    """Plot the closed-loop outputs y(t) = C x(t) and inputs u(t), with x(0) = 0 and
    x(t+1) = A x(t) + B u(t), where u(t) are the inputs applied by the given solver."""
    A, B, C = plant
    U = res_T[solver]["U"]
    x = np.zeros(nx)
    Y = []
    for u in U:
        Y.append(C @ x)
        x = A @ x + B @ u
    Y.append(C @ x)
    Y = np.array(Y)
    t = np.arange(Y.shape[0])
    colors = plt.get_cmap("tab10").colors
    fig, (ay, au) = plt.subplots(2, 1, figsize=(3.6, 1.8), sharex=True)
    for j in range(ny):
        ay.plot(t, Y[:, j], color=colors[j], linewidth=1.0)
    for j in range(nu):
        au.step(t, np.append(U[:, j], U[-1, j]), where="post", color=colors[j], linewidth=1.0)
    for ax, lo, hi, lab in [(ay, ymin, ymax, "outputs $y(t)$"), (au, umin, umax, "inputs $u(t)$")]:
        ax.axhline(lo, color="k", linestyle="--", linewidth=0.8)
        ax.axhline(hi, color="k", linestyle="--", linewidth=0.8)
        ax.set_ylim(lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo))
        ax.tick_params(axis="both", labelsize=6)
        ax.set_ylabel(lab, fontsize=7)
        ax.grid(True, linestyle="--", linewidth=0.4)
    au.set_xlim(t[0], t[-1])
    au.set_xlabel("time step $t$", fontsize=7)
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, "example_mpc_closed_loop.pdf"), bbox_inches="tight")


if __name__ == "__main__":
    import sys
    import warnings
    warnings.simplefilter("ignore")
    fname = os.path.join(RESULTS_DIR, "mpc_fig.pkl")
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        with open(fname, "rb") as fh:
            res = pickle.load(fh)
        for yc in res:
            plot_fig(res[yc], yc)
        plot_trajectories(res[True][50], make_plant(29))
        print(f"figures saved to {FIG_DIR}")
        sys.exit()
    res = part_fig()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(fname, "wb") as fh:
        pickle.dump(res, fh)
    print(f"results saved to {fname}")
