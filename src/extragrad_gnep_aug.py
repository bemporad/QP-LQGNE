"""
Extragradient method on the augmented game (EG-aug) for the variational GNE of LQ games.

The shared constraints are handled by an additional dual player [Tatarenko, Kamgarpour,
2019]: Korpelevich's extragradient method is applied to the monotone primal-dual operator
    (x, lam, nu) -> (F x + f + A' lam + Aeq' nu, b - A x, beq - Aeq x)
with projections onto {lb <= x <= ub} x R^m_+ x R^q, so no projection onto the shared
constraint set X is needed. The iteration loop is JIT-compiled with Numba.

The first call triggers compilation (a few seconds); subsequent calls are fast.

(C) 2026 A. Bemporad
"""

import numpy as np
from types import SimpleNamespace
import time
import numba


@numba.njit(cache=True, fastmath=True)
def _clip_box(x, lb, ub, has_lb, has_ub):
    """In-place clipping of x to [lb, ub]."""
    if has_lb:
        for j in range(x.shape[0]):
            if x[j] < lb[j]:
                x[j] = lb[j]
    if has_ub:
        for j in range(x.shape[0]):
            if x[j] > ub[j]:
                x[j] = ub[j]


@numba.njit(cache=True, fastmath=True)
def _lagr_grad(G_mat, r_vec, A, Aeq, has_A, has_Aeq, x, lam, nu):
    """grad_x L(x, lam, nu) = G x + r + A^T lam + Aeq^T nu."""
    g = G_mat @ x + r_vec
    if has_A:
        g = g + A.T @ lam
    if has_Aeq:
        g = g + Aeq.T @ nu
    return g


@numba.njit(cache=True, fastmath=True)
def _eg_loop(G_mat, r_vec, A, b, Aeq, beq, lb, ub,
             has_A, has_Aeq, has_lb, has_ub,
             xk, lamk, nuk, alpha, tol, feas_tol, stat_tol, maxiter):
    """JIT-compiled Korpelevich extragradient kernel on the augmented game.

    Each step evaluates the primal-dual operator at a single point (z^k for the
    half step, zbar^k for the full step) and projects onto B x R^m_+ x R^q.
    Stops when the complementarity gap, the primal infeasibility, and the
    projected stationarity residual ||x - P_box(x - grad_x L)||_inf at z^{k+1}
    are all below tolerance.
    """
    nvar = xk.shape[0]
    m    = A.shape[0]
    q_eq = Aeq.shape[0]
    status = 1   # 0 = converged, 1 = max_iterations_reached
    gap = 0.0
    feas_viol = 0.0
    stat = 0.0
    k = -1

    # Operator components at z^0 (recomputed at the end of each iteration and
    # reused in the next half step)
    grad = _lagr_grad(G_mat, r_vec, A, Aeq, has_A, has_Aeq, xk, lamk, nuk)
    if has_A:
        viol = A @ xk - b
    else:
        viol = np.zeros(0)
    if has_Aeq:
        viol_eq = Aeq @ xk - beq
    else:
        viol_eq = np.zeros(0)

    for k in range(maxiter):
        # --- half step: evaluate the operator at z^k ---
        xbar = xk - alpha * grad
        _clip_box(xbar, lb, ub, has_lb, has_ub)

        if has_A:
            lambar = np.empty(m)
            for l in range(m):
                v = lamk[l] + alpha * viol[l]
                lambar[l] = v if v > 0.0 else 0.0
        else:
            lambar = lamk

        if has_Aeq:
            nubar = nuk + alpha * viol_eq
        else:
            nubar = nuk

        # --- full step: evaluate the operator at zbar^k, step from z^k ---
        gradbar = _lagr_grad(G_mat, r_vec, A, Aeq, has_A, has_Aeq, xbar, lambar, nubar)
        xk1 = xk - alpha * gradbar
        _clip_box(xk1, lb, ub, has_lb, has_ub)

        if has_A:
            tmp = A @ xbar - b
            lamk1 = np.empty(m)
            for l in range(m):
                v = lamk[l] + alpha * tmp[l]
                lamk1[l] = v if v > 0.0 else 0.0
        else:
            lamk1 = lamk

        if has_Aeq:
            nuk1 = nuk + alpha * (Aeq @ xbar - beq)
        else:
            nuk1 = nuk

        xk = xk1
        lamk = lamk1
        nuk = nuk1

        # --- optimality measures at z^{k+1} ---
        grad = _lagr_grad(G_mat, r_vec, A, Aeq, has_A, has_Aeq, xk, lamk, nuk)

        feas_viol = 0.0
        gap = 0.0
        if has_A:
            viol = A @ xk - b
            for l in range(m):
                gap -= lamk[l] * viol[l]
                if viol[l] > feas_viol:
                    feas_viol = viol[l]
            if gap < 0.0:
                gap = -gap
        if has_Aeq:
            viol_eq = Aeq @ xk - beq
            for ll in range(q_eq):
                v = viol_eq[ll]
                if v < 0.0:
                    v = -v
                if v > feas_viol:
                    feas_viol = v

        # projected stationarity residual (accounts for active box bounds)
        pg = xk - grad
        _clip_box(pg, lb, ub, has_lb, has_ub)
        stat = 0.0
        for j in range(nvar):
            v = xk[j] - pg[j]
            if v < 0.0:
                v = -v
            if v > stat:
                stat = v

        if gap <= tol and feas_viol <= feas_tol and stat <= stat_tol:
            status = 0
            break

    return xk, lamk, nuk, k + 1, gap, feas_viol, stat, status


def extragradient_gnep(
    dim, Q, c, A=None, b=None, lb=None, ub=None, Aeq=None, beq=None,
    tol=1e-8, feas_tol=1e-8, maxiter=1000, alpha=None, x0=None, verbose=False,
    stat_tol=None
):
    """
    Extragradient method on the augmented game (EG-aug) for the variational GNE.

    Same API as extragrad_gnep.extragradient_gnep. The first call triggers JIT
    compilation; all subsequent calls execute the compiled kernel directly.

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
    tol : float
        GAP = lam^T (b - A x) <= tol is a requirement for convergence. Note that GAP can be negative at infeasible points, so the criterion must be combined with a feasibility check (see feas_tol).
    feas_tol : float
        Use ||max(A x - b, 0)||_inf <= feas_tol and ||Aeq x - beq||_inf <= feas_tol as requirements for convergence.
    stat_tol : float, optional
        Use ||x - P_box(x - (F(x) + A^T lam + Aeq^T nu))||_inf <= stat_tol as a requirement for
        convergence (projected stationarity of the Lagrangian). Default: feas_tol.
    maxiter : int
        Maximum iterations.
    alpha : float, optional
        Step size. Default: 1 / spectral_norm(H) - 1e-6.
    x0 : ndarray (nvar,), optional
        Initial point. Default: zeros.
    verbose : bool
        Print initial step-size info and final summary (no per-iteration output).

    Returns
    -------
    SimpleNamespace with fields:
        x            : ndarray -- approximate variational GNE
        lam          : ndarray -- dual variables for A x <= b (empty if no A)
        nu           : ndarray -- dual variables for Aeq x = beq (empty if no Aeq)
        elapsed_time : float   -- wall-clock seconds (excludes first-call JIT overhead)
        status_str   : str     -- 'converged' or 'max_iterations_reached'
        num_iters    : int     -- iterations performed
        info         : dict    -- {'converged': bool, 'final_gap': float, 'final_feas_viol': float,
                                   'final_stat': float}
    """
    nvar = sum(dim)

    # Build pseudo-gradient F(x) = G_mat @ x + r_vec
    G_mat = np.zeros((nvar, nvar))
    r_vec = np.zeros(nvar)
    offset = 0
    for i, ni in enumerate(dim):
        si, ei = offset, offset + ni
        G_mat[si:ei, :] = Q[i][si:ei, :]
        r_vec[si:ei] = c[i][si:ei]
        offset += ni

    m    = A.shape[0]   if A   is not None else 0
    q_eq = Aeq.shape[0] if Aeq is not None else 0

    has_A   = m    > 0
    has_Aeq = q_eq > 0
    has_lb  = lb is not None
    has_ub  = ub is not None

    # Ensure C-contiguous float64 arrays; pass empty arrays for absent constraints
    _A   = np.ascontiguousarray(A,   dtype=np.float64) if has_A   else np.zeros((0, nvar), dtype=np.float64)
    _b   = np.ascontiguousarray(b,   dtype=np.float64) if has_A   else np.zeros(0,         dtype=np.float64)
    _Aeq = np.ascontiguousarray(Aeq, dtype=np.float64) if has_Aeq else np.zeros((0, nvar), dtype=np.float64)
    _beq = np.ascontiguousarray(beq, dtype=np.float64) if has_Aeq else np.zeros(0,         dtype=np.float64)
    _lb  = np.ascontiguousarray(lb,  dtype=np.float64) if has_lb  else np.zeros(0,         dtype=np.float64)
    _ub  = np.ascontiguousarray(ub,  dtype=np.float64) if has_ub  else np.zeros(0,         dtype=np.float64)

    if alpha is None:
        nd = nvar + m + q_eq
        H = np.zeros((nd, nd))
        H[:nvar, :nvar] = G_mat
        if has_A:
            H[:nvar,         nvar:nvar + m] = _A.T
            H[nvar:nvar + m, :nvar]         = -_A
        if has_Aeq:
            H[:nvar,         nvar + m:]     = _Aeq.T
            H[nvar + m:,     :nvar]         = -_Aeq
        L = np.linalg.norm(H, 2)
        alpha = 1.0 / max(L, 1e-12) - 1e-6

        if verbose:
            print(f"EG-aug (numba): L={L:.4e}, alpha={alpha:.4e}")

    xk = np.ascontiguousarray(x0, dtype=np.float64).copy() if x0 is not None else np.zeros(nvar, dtype=np.float64)
    if has_lb:
        np.maximum(xk, _lb, xk)
    if has_ub:
        np.minimum(xk, _ub, xk)
    lamk = np.zeros(m,    dtype=np.float64)
    nuk  = np.zeros(q_eq, dtype=np.float64)

    t_start = time.perf_counter()

    if stat_tol is None:
        stat_tol = feas_tol

    xk, lamk, nuk, num_iters, gap, feas_viol, stat, status = _eg_loop(
        G_mat, r_vec, _A, _b, _Aeq, _beq, _lb, _ub,
        has_A, has_Aeq, has_lb, has_ub,
        xk, lamk, nuk, float(alpha), float(tol), float(feas_tol), float(stat_tol), int(maxiter)
    )

    elapsed = time.perf_counter() - t_start
    converged = (status == 0)
    status_str = "converged" if converged else "max_iterations_reached"

    if verbose:
        print(f"  {num_iters} iters, gap={gap:.3e}, feas_viol={feas_viol:.3e}, stat={stat:.3e}, {status_str}, {elapsed * 1e3:.2f} ms")

    return SimpleNamespace(
        x=xk,
        lam=lamk,
        nu=nuk,
        elapsed_time=elapsed,
        status_str=status_str,
        num_iters=num_iters,
        info={"converged": converged, "final_gap": float(gap), "final_feas_viol": float(feas_viol),
              "final_stat": float(stat)}
    )
