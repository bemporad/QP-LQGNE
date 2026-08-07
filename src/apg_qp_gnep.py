"""
Accelerated projected gradient (APG / FISTA) (apg_qp_gnep.tex) to solve
variational GNE of LQ games.

Gradient is evaluated at the Nesterov momentum point y_k, not at z_k:

    z_{k+1}   = Pi_{C cap D}(y_k - alpha_bar * grad_f1(y_k))
    theta_{k+1}^2 = (1 - theta_{k+1}) * theta_k^2,   theta_{k+1} in (0, 1]
    beta_k    = theta_{k+1} * (1 / theta_k - 1)
    y_{k+1}   = z_{k+1} + beta_k * (z_{k+1} - z_k)

with alpha_bar = nu / (2 ||Fs||_2). The theta recursion uses the decreasing
parametrization of (Guler, 1992); it is numerically identical to the increasing
FISTA sequence t_k = 1/theta_k, but matches eq:APG in lq-gne_qp.tex.

Adaptive restart (restart=True): whenever f1(z_{k+1}) > f1(z_k), the
momentum is reset (theta <- 1, y <- z_{k+1}) to prevent overshooting.

Convergence rate: O(1/k^2) vs O(1/k) for the non-accelerated v2.
Each iteration requires one QP solve (projection onto C cap D) via DAQP
with active-set warm start reused across iterations.

Reference: Beck & Teboulle (2009); O'Donoghue & Candes (2015) for restart.

[1] A. Bemporad, T. Tatarenko, "Solving Monotone Linear-Quadratic Generalized Nash Equilibrium Problems via Quadratic Programming," 2026.

(C) 2026 A. Bemporad
"""

import numpy as np
import time
from types import SimpleNamespace
import daqp


def apg_qp_gnep(
    dim, Q, c, A=None, b=None, lb=None, ub=None, Aeq=None, beq=None,
    nu=0.99, tol=1e-6, maxiter=10000, restart=True, verbose=False
):
    """
    Accelerated Projected Gradient (APG) solver based on QP for the variational GNE of a LQ game.

    Parameters
    ----------
    dim : list of int
        Decision-variable count per agent; nvar = sum(dim).
    Q : list of ndarray (nvar x nvar)
        Symmetrized full quadratic cost matrices.
    c : list of ndarray (nvar,)
        Linear cost vectors; only the i-th block c[i][si:ei] enters F.
    A : ndarray (m x nvar), optional
        Shared inequality constraint matrix.
    b : ndarray (m,), optional
        Shared inequality RHS.
    lb : ndarray (nvar,), optional
        Variable lower bounds.
    ub : ndarray (nvar,), optional
        Variable upper bounds.
    Aeq : ndarray (q x nvar), optional
        Shared equality constraint matrix.
    beq : ndarray (q,), optional
        Shared equality RHS.
    nu : float
        Step-size safety factor in (0, 1] (default 0.99).
        alpha_bar = nu / (2 ||Fs||_2); theory uses nu=1.
    tol : float
        Stop when optimal cost f(z) = complimentarity slackness gap < tol.
    maxiter : int
        Maximum iterations.
    restart : bool
        If True, reset momentum when f1(z_{k+1}) > f1(z_k) (default True).
    verbose : bool
        Print per-iteration residuals.

    Returns
    -------
    SimpleNamespace with fields:
        x            : ndarray -- variational GNE
        elapsed_time : float   -- wall-clock seconds
        status_str   : str     -- 'converged', 'max_iterations_reached', or 'solver_failed'
        num_iters    : int     -- number of iterations performed
        num_restarts : int     -- number of momentum restarts (0 if restart=False)
        info         : dict    -- {'converged': bool, 'final_err': float}
        final_gap   : float   -- final complementarity slackness gap (f(z) = x^T Fs x + f^T x + b^T lam + beq^T mu)
    """
    
    N = len(dim)
    nvar = sum(dim)
    i2 = np.cumsum(dim)
    i1 = np.concatenate(([0], i2[:-1]))

    # Build pseudogradient matrix F and linear term f
    F = np.zeros((nvar, nvar))
    f_vec = np.zeros(nvar)
    for i in range(N):
        s, e = i1[i], i2[i]
        F[s:e, :] = Q[i][s:e, :]
        f_vec[s:e] = c[i][s:e]

    Fs = 0.5 * (F + F.T)

    # Fold box constraints into AA, bb (shared inequality A x <= b)
    AA = A.copy() if A is not None else np.zeros((0, nvar))
    bb = b.copy() if b is not None else np.zeros(0)
    if lb is not None or ub is not None:
        _lb = np.asarray(lb) if lb is not None else np.full(nvar, -np.inf)
        _ub = np.asarray(ub) if ub is not None else np.full(nvar, np.inf)
        idx_lb = np.where(np.isfinite(_lb))[0]
        idx_ub = np.where(np.isfinite(_ub))[0]
        if len(idx_lb) > 0:
            rows = np.zeros((len(idx_lb), nvar))
            rows[np.arange(len(idx_lb)), idx_lb] = 1.0
            AA = np.vstack((AA, -rows))
            bb = np.concatenate((bb, -_lb[idx_lb]))
        if len(idx_ub) > 0:
            rows = np.zeros((len(idx_ub), nvar))
            rows[np.arange(len(idx_ub)), idx_ub] = 1.0
            AA = np.vstack((AA, rows))
            bb = np.concatenate((bb, _ub[idx_ub]))

    nAA = AA.shape[0]
    _Aeq = Aeq if Aeq is not None else np.zeros((0, nvar))
    _beq = beq if beq is not None else np.zeros(0)
    nAeq = _Aeq.shape[0]
    nx = nvar + nAA + nAeq   # z = (x, lam, mu)

    # Lipschitz constant and effective stepsize
    L1 = 2.0 * np.linalg.norm(Fs, ord=2)
    alpha_bar = nu / L1

    # Precompute constant gradient contributions
    two_Fs = 2.0 * Fs
    alpha_bb = alpha_bar * bb
    alpha_beq = alpha_bar * _beq

    # Build DAQP constraint data: bl_d <= A_d z <= bu_d
    rows_d, bu_parts, bl_parts, s0_parts = [], [], [], []
    if nAA > 0:
        rows_d.append(np.hstack((AA, np.zeros((nAA, nAA + nAeq)))))
        bu_parts.append(bb)
        bl_parts.append(np.full(nAA, -np.inf))
        s0_parts.append(np.zeros(nAA, dtype=np.int32))

        rows_d.append(np.hstack((np.zeros((nAA, nvar)), -np.eye(nAA), np.zeros((nAA, nAeq)))))
        bu_parts.append(np.zeros(nAA))
        bl_parts.append(np.full(nAA, -np.inf))
        s0_parts.append(np.zeros(nAA, dtype=np.int32))
    if nAeq > 0:
        rows_d.append(np.hstack((_Aeq, np.zeros((nAeq, nAA + nAeq)))))
        bu_parts.append(_beq)
        bl_parts.append(_beq.copy())
        s0_parts.append(5 * np.ones(nAeq, dtype=np.int32))
    rows_d.append(np.hstack((F, AA.T, _Aeq.T)))   # stationarity
    bu_parts.append(-f_vec)
    bl_parts.append(-f_vec.copy())
    s0_parts.append(5 * np.ones(nvar, dtype=np.int32))

    AA_d = np.vstack(rows_d)
    bu_d = np.concatenate(bu_parts)
    bl_d = np.concatenate(bl_parts)
    sense0 = np.concatenate(s0_parts).astype(np.int32)
    ncon_d = AA_d.shape[0]
    ineq_d = (sense0 != 5)
    fin_bl_d = np.isfinite(bl_d)

    # One-time DAQP setup: H = I, factorization reused every iteration
    H_daqp = np.eye(nx)
    model = daqp.Model()
    model.setup(H_daqp, np.zeros(nx), AA_d, bu_d, bl_d, sense0)
    sense = sense0.copy()

    t_start = time.perf_counter()

    # Find initial feasible z_1 in C cap D by projecting z=0
    z_new, _, flag, info_d = model.solve()
    if flag != 1:
        model.update(sense=sense0)
        z_new, _, flag, info_d = model.solve()
    if z_new is None or flag != 1:
        return SimpleNamespace(
            x=np.zeros(nvar),
            elapsed_time=time.perf_counter() - t_start,
            status_str="solver_failed",
            num_iters=0,
            num_restarts=0,
            info={"converged": False, "final_gap": np.nan}
        )

    z = z_new
    lam_d = info_d.get("lam", np.zeros(ncon_d))
    new_sense = sense0.copy()
    new_sense[ineq_d & (lam_d > 1e-8)] = 1
    new_sense[ineq_d & fin_bl_d & (lam_d < -1e-8)] = 3
    sense = new_sense

    # APG state: y_0 = z_0, theta_0 = 1
    y = z.copy()
    theta = 1.0

    # f1(z_1) for restart comparisons and stopping criterion: x^T Fs x + f^T x + b^T lam + beq^T mu
    f1_z = (z[:nvar] @ (Fs @ z[:nvar])
            + f_vec @ z[:nvar]
            + (bb @ z[nvar:nvar + nAA] if nAA > 0 else 0.0)
            + (_beq @ z[nvar + nAA:] if nAeq > 0 else 0.0))

    status_str = "max_iterations_reached"
    err = np.nan
    num_restarts = 0
    k = 0
    while k < maxiter:
        
        # Check convergence of cost function
        if f1_z < tol:
            status_str = "converged"
            break
        
        # Gradient at momentum point y_k
        y_x = y[:nvar]
        p = y.copy()
        p[:nvar] -= alpha_bar * (two_Fs @ y_x + f_vec)
        if nAA > 0:
            p[nvar:nvar + nAA] -= alpha_bb
        if nAeq > 0:
            p[nvar + nAA:] -= alpha_beq

        # Projection: z_{k+1} = Pi_{C cap D}(p)
        model.update(f=-p, sense=sense)
        z_new, _, flag, info_d = model.solve()
        if flag != 1:
            model.update(sense=sense0)
            z_new, _, flag, info_d = model.solve()
        if z_new is None or flag != 1:
            status_str = "solver_failed"
            break

        # Update warm-start active set from dual variables
        lam_d = info_d.get("lam", np.zeros(ncon_d))
        new_sense = sense0.copy()
        new_sense[ineq_d & (lam_d > 1e-8)] = 1
        new_sense[ineq_d & fin_bl_d & (lam_d < -1e-8)] = 3
        sense = new_sense

        err = np.linalg.norm(z_new - z)

        # Nesterov theta update (Guler decreasing parametrization, theta in (0, 1])
        theta_new = theta * (np.sqrt(theta * theta + 4.0) - theta) / 2.0

        f1_new = (z_new[:nvar] @ (Fs @ z_new[:nvar])
                    + f_vec @ z_new[:nvar]
                    + (bb @ z_new[nvar:nvar + nAA] if nAA > 0 else 0.0)
                    + (_beq @ z_new[nvar + nAA:] if nAeq > 0 else 0.0))
        
        # Momentum update with optional function-value restart
        restarted = False
        if restart:
            if f1_new > f1_z:
                # Restart: discard accumulated momentum
                theta = 1.0
                y = z_new.copy()
                num_restarts += 1
                restarted = True
            else:
                beta = theta_new * (1.0 / theta - 1.0)
                y = z_new + beta * (z_new - z)
                theta = theta_new
        else:
            beta = theta_new * (1.0 / theta - 1.0)
            y = z_new + beta * (z_new - z)
            theta = theta_new

        z = z_new
        f1_z = f1_new
        k += 1
        if verbose:
            theta_next = theta * (np.sqrt(theta * theta + 4.0) - theta) / 2.0
            beta_disp = theta_next * (1.0 / theta - 1.0)
            print(f"  iter {k}: f(z) = {f1_z:.2e}  ||dz||={err:.2e}  theta={theta:.3f}  beta={beta_disp:.3f}"
                  + ("  [restart]" if restarted else ""))

    elapsed = time.perf_counter() - t_start

    return SimpleNamespace(
        x=z[:nvar],
        lam=z[nvar:nvar + nAA] if nAA > 0 else np.zeros(0),
        mu=z[nvar + nAA:] if nAeq > 0 else np.zeros(0),
        elapsed_time=elapsed,
        status_str=status_str,
        num_iters=k,
        num_restarts=num_restarts,
        info={"converged": status_str == "converged", "final_gap": float(f1_z)}
    )
