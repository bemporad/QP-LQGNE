"""
Random merely-monotone LQ-GNEP with singular F and an r-dimensional polytope of v-GNEs
(Section VI-B of the paper, where r is denoted by ell).

(C) 2026 A. Bemporad

Construction (n = N*n_i variables, m = m_act + m_in inequalities, q equalities):
  * V in R^{n x r} with orthonormal columns; the rows of E and the active rows A_act of A
    are orthogonal to V
  * F_s = U diag(sigma) U', sigma > 0, where the columns of U are an orthonormal basis of the
    orthogonal complement of [V w1], w1 a unit vector orthogonal to V; hence F_s has
    r + 1 zero eigenvalues
  * F = F_s + S, where S = -S' has zero n_i x n_i diagonal blocks (so that F is the
    pseudogradient of a game with convex players), S w1 = 0 (so that F is singular), and
    S V = -A_act' D_lambda - E' D_nu for random D_lambda, D_nu; S is the skew-symmetric
    matrix closest to a random one satisfying these linear constraints
  * x*, lambda* (active entries in U[0.5,1.5]), nu*, b = A x* + s (s = 0 on the active rows,
    s in U[0.5,1.5] otherwise), e = E x*, f = -F x* - A' lambda* - E' nu*

Then x* + V t satisfies the KKT conditions with multipliers (lambda* + D_lambda t, nu* + D_nu t)
for all t in the polytope

    T = {t: lambda*_act + D_lambda t >= 0, A_in V t <= s_in}

and, generically, the set of v-GNEs is exactly x* + V T (checked by nonunique_vgne.py check).
The matrix K = [F E'; E 0] is nonsingular, so the reduced dual QP applies.
"""

import numpy as np
from scipy.linalg import null_space


def generate_nonunique_lq_gnep(N=5, n=2, r=2, q=2, m_act=4, m_in=8, seed=None):
    """
    Generate an LQ-GNEP whose set of v-GNEs is an r-dimensional polytope.

    Each agent i minimizes J_i(x) = 0.5 x' Q[i] x + c[i]' x over x_i, subject to the shared
    constraints A x <= b, E x = h, so that the pseudogradient is F x + f, with block row i of F
    equal to block row i of Q[i] and f_i = c[i][block i].

    Parameters
    ----------
    N : int
        Number of agents.
    n : int
        Number of variables per agent.
    r : int
        Dimension of the set of v-GNEs.
    q : int
        Number of shared equality constraints.
    m_act : int
        Number of active inequality constraints at the v-GNEs.
    m_in : int
        Number of inactive inequality constraints (they bound the set of v-GNEs).
    seed : int or None
        Random seed.

    Returns
    -------
    d : dict with keys
        N, n, Q, c, A, b, E, h       : game data (lists Q, c of length N)
        F, f, Fs                     : pseudogradient matrix and vector, symmetric part of F
        x_star, lambda_star, mu_star : one v-GNE and its multipliers
        V, D_lambda, D_mu            : x* + V t is a v-GNE with multipliers
                                       (lambda* + D_lambda t, mu* + D_mu t) for t in T
        T_A, T_b                     : T = {t: T_A t <= T_b}
        U                            : orthonormal basis of the range of F_s
        w1                           : direction in the kernel of F_s outside span(V)
                                       (F w1 = 0)
    """
    rng = np.random.default_rng(seed)
    nv = N*n
    V = np.linalg.qr(rng.standard_normal((nv, r)))[0]
    Pv = np.eye(nv) - V @ V.T
    A_act = rng.standard_normal((m_act, nv)) @ Pv
    E = rng.standard_normal((q, nv)) @ Pv
    x_star = rng.standard_normal(nv)
    lam_act = rng.uniform(0.5, 1.5, m_act)
    mu_star = rng.standard_normal(q)
    dL = 0.5*rng.standard_normal((m_act, r))
    dM = 0.5*rng.standard_normal((q, r))
    G = -A_act.T @ dL - E.T @ dM

    # w1 is orthogonal to V and to the columns of G (needed for S w1 = 0, S V = G, S = -S')
    B = null_space(np.hstack((V, G)).T)
    w1 = B @ rng.standard_normal(B.shape[1])
    w1 /= np.linalg.norm(w1)
    U = null_space(np.column_stack((V, w1)).T)
    Fs = U @ np.diag(rng.uniform(0.5, 2., U.shape[1])) @ U.T

    # skew-symmetric part: zero diagonal blocks, S V = G, S w1 = 0
    blk = np.repeat(np.arange(N), n)
    pairs = [(a, b) for a in range(nv) for b in range(a+1, nv) if blk[a] != blk[b]]
    cols = []
    for a, b in pairs:
        Eab = np.zeros((nv, nv))
        Eab[a, b], Eab[b, a] = 1., -1.
        cols.append(np.concatenate(((Eab @ V).ravel(), Eab @ w1)))
    L = np.array(cols).T
    rhs = np.concatenate((G.ravel(), np.zeros(nv)))
    s0 = rng.standard_normal(len(pairs))
    s = s0 + np.linalg.lstsq(L, rhs - L @ s0, rcond=None)[0]
    S = np.zeros((nv, nv))
    for (a, b), v in zip(pairs, s):
        S[a, b], S[b, a] = v, -v
    F = Fs + S

    A_in = rng.standard_normal((m_in, nv))
    slack = rng.uniform(0.5, 1.5, m_in)
    perm = rng.permutation(m_act + m_in)
    A = np.vstack((A_act, A_in))[perm]
    b = np.concatenate((A_act @ x_star, A_in @ x_star + slack))[perm]
    lambda_star = np.concatenate((lam_act, np.zeros(m_in)))[perm]
    D_lambda = np.vstack((dL, np.zeros((m_in, r))))[perm]
    f = -F @ x_star - A.T @ lambda_star - E.T @ mu_star
    h = E @ x_star

    Q, c = [], []
    for i in range(N):
        Ii = slice(n*i, n*(i+1))
        Qi = np.zeros((nv, nv))
        Qi[Ii, :] = F[Ii, :]
        Qi[:, Ii] = F[Ii, :].T
        ci = np.zeros(nv)
        ci[Ii] = f[Ii]
        Q.append(Qi)
        c.append(ci)

    T_A = np.vstack((-dL, A_in @ V))
    T_b = np.concatenate((lam_act, slack))
    return dict(N=N, n=n, Q=Q, c=c, A=A, b=b, E=E, h=h, F=F, f=f, Fs=Fs, x_star=x_star,
                lambda_star=lambda_star, mu_star=mu_star, V=V, D_lambda=D_lambda, D_mu=dM,
                T_A=T_A, T_b=T_b, U=U, w1=w1)
