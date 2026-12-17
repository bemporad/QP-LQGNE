"""
Numba-accelerated Outer-Approximated Extra-Gradient algorithm for the variational GNE
of LQ games. Same API as extragrad_gnep_outer.py; the iteration loop is JIT-compiled.

The first call triggers compilation (a few seconds); subsequent calls are fast.

[1] A. Bemporad, T. Tatarenko, "Solving Monotone Linear-Quadratic Generalized Nash Equilibrium Problems via Quadratic Programming," 2026.

(C) 2026 A. Bemporad
"""

import numpy as np
from types import SimpleNamespace
import time
import numba


@numba.njit(cache=True, fastmath=True)
def _eg_loop(G_mat, r_vec, A, b, Aeq, beq, lb, ub,
             has_A, has_Aeq, has_lb, has_ub,
             xk, lamk, nuk, alpha, tol, feas_tol, maxiter):
    """JIT-compiled extragradient iteration kernel."""
    nvar = xk.shape[0]
    m    = A.shape[0]
    q_eq = Aeq.shape[0]
    status = 1   # 0 = converged, 1 = max_iterations_reached
    gap = 0.0
    feas_viol = 0.0
    k = -1

    for k in range(maxiter):
        # --- half step ---
        # grad = G_mat @ xk + r_vec [+ A^T lamk + Aeq^T nuk]
        grad = G_mat @ xk + r_vec
        if has_A:
            grad = grad + A.T @ lamk
        if has_Aeq:
            grad = grad + Aeq.T @ nuk

        xbar = xk - alpha * grad
        if has_lb:
            for j in range(nvar):
                if xbar[j] < lb[j]:
                    xbar[j] = lb[j]
        if has_ub:
            for j in range(nvar):
                if xbar[j] > ub[j]:
                    xbar[j] = ub[j]

        # lambar = max(lamk + alpha*(A xbar - b), 0)
        if has_A:
            tmp = A @ xbar - b
            for l in range(m):
                v = lamk[l] + alpha * tmp[l]
                tmp[l] = v if v > 0.0 else 0.0
            lambar = tmp
        else:
            lambar = lamk

        # nubar = nuk + alpha*(Aeq xbar - beq)
        if has_Aeq:
            nubar = nuk + alpha * (Aeq @ xbar - beq)
        else:
            nubar = nuk

        # --- full step ---
        # gradbar = G_mat @ xbar + r_vec [+ A^T lambar + Aeq^T nubar]
        gradbar = G_mat @ xbar + r_vec
        if has_A:
            gradbar = gradbar + A.T @ lambar
        if has_Aeq:
            gradbar = gradbar + Aeq.T @ nubar

        xk1 = xk - alpha * gradbar
        if has_lb:
            for j in range(nvar):
                if xk1[j] < lb[j]:
                    xk1[j] = lb[j]
        if has_ub:
            for j in range(nvar):
                if xk1[j] > ub[j]:
                    xk1[j] = ub[j]

        # lamk <- max(lamk + alpha*(A xk1 - b), 0);  gap = |lamk^T (b - A xk1)|
        feas_viol = 0.0
        if has_A:
            viol = A @ xk1 - b
            gap = 0.0
            for l in range(m):
                v = lamk[l] + alpha * viol[l]
                if v < 0.0:
                    v = 0.0
                gap -= v * viol[l]
                lamk[l] = v
                if viol[l] > feas_viol:
                    feas_viol = viol[l]
            if gap < 0.0:
                gap = -gap
        else:
            gap = 0.0

        if has_Aeq:
            viol_eq = Aeq @ xk1 - beq
            nuk = nuk + alpha * viol_eq
            for ll in range(q_eq):
                v = viol_eq[ll]
                if v < 0.0:
                    v = -v
                if v > feas_viol:
                    feas_viol = v

        xk = xk1

        if gap <= tol and feas_viol <= feas_tol:
            status = 0
            break

    return xk, lamk, nuk, k + 1, gap, feas_viol, status


def extragradient_gnep(
    dim, Q, c, A=None, b=None, lb=None, ub=None, Aeq=None, beq=None,
    tol=1e-8, feas_tol=1e-8, maxiter=1000, alpha=None, x0=None, verbose=False
):
    """
    Numba-accelerated Outer-Approximated Extra-Gradient algorithm for variational GNE.

    Identical API to extragrad_gnep_outer.extragradient_gnep. The first call triggers
    JIT compilation; all subsequent calls execute the compiled kernel directly.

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
        info         : dict    -- {'converged': bool, 'final_gap': float, 'final_feas_viol': float}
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
            print(f"Outer extragradient GNE (numba): L={L:.4e}, alpha={alpha:.4e}")

    xk = np.ascontiguousarray(x0, dtype=np.float64).copy() if x0 is not None else np.zeros(nvar, dtype=np.float64)
    if has_lb:
        np.maximum(xk, _lb, xk)
    if has_ub:
        np.minimum(xk, _ub, xk)
    lamk = np.zeros(m,    dtype=np.float64)
    nuk  = np.zeros(q_eq, dtype=np.float64)

    t_start = time.perf_counter()

    xk, lamk, nuk, num_iters, gap, feas_viol, status = _eg_loop(
        G_mat, r_vec, _A, _b, _Aeq, _beq, _lb, _ub,
        has_A, has_Aeq, has_lb, has_ub,
        xk, lamk, nuk, float(alpha), float(tol), float(feas_tol), int(maxiter)
    )

    elapsed = time.perf_counter() - t_start
    converged = (status == 0)
    status_str = "converged" if converged else "max_iterations_reached"

    if verbose:
        print(f"  {num_iters} iters, gap={gap:.3e}, feas_viol={feas_viol:.3e}, {status_str}, {elapsed * 1e3:.2f} ms")

    return SimpleNamespace(
        x=xk,
        lam=lamk,
        nu=nuk,
        elapsed_time=elapsed,
        status_str=status_str,
        num_iters=num_iters,
        info={"converged": converged, "final_gap": float(gap), "final_feas_viol": float(feas_viol)}
    )
