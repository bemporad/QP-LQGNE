import numpy as np
import time
from types import SimpleNamespace
import jax
import jax.numpy as jnp
import jaxopt
from jax_sysid._solvers import lbfgs_callback
from jaxopt import ProjectedGradient
from jaxopt.projection import projection_non_negative

def jaxopt_gnep(
    dim, Q, c, A=None, b=None, Aeq=None, beq=None, lb=None, ub=None, solver="pgd", rho=100., tol=1e-6, maxiter=10000, iprint=False
):
    """
    Limited-memory BFGS (L-BFGS) or Projected Gradient (PGD) method applied to solve QP associated with variational GNE of a LQ game.
    
    The chosen solver is used to minimize the complimentarity gap in the joint KKT system of the LQ game. This corresponds to solving the following (convex) optimization problem in the dual variable lam:
    
    min (b- A x(lam))' lam + .5*rho * ||max(0, b - A x(lam))||^2
    s.t. lam >= 0
    
    where x(lam) = -F^{-1} (f + A' lam) is the solution of the stationarity condition in the KKT system of the given LQ game and rho>>1 is a penalty parameter.

    When equality constraints are present, the problem is reformulated as follows (with E, e denoting the equality constraint matrix and RHS), x(lam) is computed as follows:
    
    [F, E'; E, 0]*[x;nu] + [f; -e]'[x;n] + [A'*lam;0] = 0.

    [1] A. Bemporad, T. Tatarenko, "Solving Monotone Linear-Quadratic Generalized Nash Equilibrium Problems via Quadratic Programming," 2026.
    
    (C) 2026 A. Bemporad
    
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
    Aeq : ndarray (me x nvar), optional
        Shared equality constraint matrix.
    beq : ndarray (me,), optional
        Shared equality RHS.
    lb : ndarray (nvar,), optional
        Variable lower bounds.
    ub : ndarray (nvar,), optional
        Variable upper bounds.
    solver : str
        Solver to use: "lbfgs" or "pgd".
    rho : float
        Penalty parameter for max^2 constraint violation.
    tol : float
        Stop when ||z_{k+1} - z_k|| < tol.
    maxiter : int
        Maximum iterations.
    iprint : bool
        Print level per iteration.

    Returns
    -------
    SimpleNamespace with fields:
        x            : ndarray -- variational GNE
        elapsed_time : float   -- wall-clock seconds
        status_str   : str     -- 'converged', 'max_iterations_reached', or 'solver_failed'
        num_iters    : int     -- number of iterations performed
        num_restarts : int     -- number of momentum restarts (0 if restart=False)
        info         : dict    -- {'converged': bool, 'final_err': float}
    """

    jax.config.update('jax_platform_name', 'cpu')
    if not jax.config.jax_enable_x64:
        # Enable 64-bit computations
        jax.config.update("jax_enable_x64", True)

    N = len(dim)
    nvar = sum(dim)
    i2 = np.cumsum(dim)
    i1 = np.concatenate(([0], i2[:-1]))

    # Build pseudogradient matrix F and linear term f
    F = np.zeros((nvar, nvar))
    f = np.zeros(nvar)
    for i in range(N):
        s, e = i1[i], i2[i]
        F[s:e, :] = Q[i][s:e, :]
        f[s:e] = c[i][s:e]

    # Fold box constraints into AA, bb
    AA = jnp.asarray(A) if A is not None else jnp.zeros((0, nvar))
    bb = jnp.asarray(b) if b is not None else jnp.zeros(0)
    if lb is not None or ub is not None:
        _lb = jnp.asarray(lb) if lb is not None else jnp.full(nvar, -jnp.inf)
        _ub = jnp.asarray(ub) if ub is not None else jnp.full(nvar, jnp.inf)
        idx_lb = jnp.where(jnp.isfinite(_lb))[0]
        idx_ub = jnp.where(jnp.isfinite(_ub))[0]
        if len(idx_lb) > 0:
            rows = jnp.zeros((len(idx_lb), nvar))
            rows = rows.at[jnp.arange(len(idx_lb)), idx_lb].set(1.0)
            AA = jnp.vstack((AA, -rows))
            bb = jnp.concatenate((bb, -_lb[idx_lb]))
        if len(idx_ub) > 0:
            rows = jnp.zeros((len(idx_ub), nvar))
            rows = rows.at[jnp.arange(len(idx_ub)), idx_ub].set(1.0)
            AA = jnp.vstack((AA, rows))
            bb = jnp.concatenate((bb, _ub[idx_ub]))

    has_eq = Aeq is not None           
    if not has_eq:
        LU_fact = jax.scipy.linalg.lu_factor(F)
        #Fs = jnp.asarray(0.5 * (F + F.T))
           
        def J(lam):
            x = -jax.scipy.linalg.lu_solve(LU_fact, f + AA.T @ lam)
            s = bb - AA @ x
            y = s.T@lam + rho * jnp.sum(jnp.maximum(-s, 0.0)**2)
            return y
    else:
        E = jnp.asarray(Aeq)
        e = jnp.asarray(beq)
        KKT_mat = jnp.block([[F, E.T], [E, jnp.zeros((E.shape[0], E.shape[0]))]])
        LU_fact = jax.scipy.linalg.lu_factor(KKT_mat)

        def J(lam):
            rhs = jnp.concatenate((f + AA.T @ lam, -e))
            sol = -jax.scipy.linalg.lu_solve(LU_fact, rhs)
            x = sol[:nvar]
            s = bb - AA @ x
            y = s.T@lam + rho * jnp.sum(jnp.maximum(-s, 0.0)**2)
            return y

    cb, cb_final = lbfgs_callback(maxiter, iprint, J)

    USE_LBFGS = (solver == "lbfgs")

    if USE_LBFGS:
        solver = jaxopt.ScipyBoundedMinimize(
            fun=J, tol=tol, method="L-BFGS-B", maxiter=maxiter, callback=cb)
    else:
        solver = ProjectedGradient(fun = J, projection=projection_non_negative, maxiter = maxiter, tol=tol)
    
    lb = jnp.zeros(AA.shape[0])  # lam >= 0
    ub = jnp.full(AA.shape[0], jnp.inf)
    lam = jnp.zeros(AA.shape[0])  # initial guess for lam
    
    t_start = time.perf_counter()

    if USE_LBFGS:
        lam, state = solver.run(lam, bounds=(lb, ub))
    else:
        lam, state = solver.run(lam)

    if cb_final is not None:
        cb_final(state.fun_val)
    if not has_eq:
        x = -jax.scipy.linalg.lu_solve(LU_fact, f + AA.T @ lam)
    else:
        rhs = jnp.concatenate((f + AA.T @ lam, -e))
        sol = -jax.scipy.linalg.lu_solve(LU_fact, rhs)
        x = sol[:nvar]
    iter_num = state.iter_num
    elapsed = time.perf_counter() - t_start

    return SimpleNamespace(
        x=np.asarray(x),
        lam=np.asarray(lam),
        elapsed_time=elapsed,
        num_iters=iter_num
    )
