"""
Generate a random merely-monotone linear-quadratic generalized Nash equilibrium problem
(LQ-GNEP) with a known v-GNE, as described in Section VI-A of

A. Bemporad, T. Tatarenko, "On Solving Monotone Linear-Quadratic Generalized Nash
Equilibrium Problems via Quadratic Programming," 2026.

(C) 2026 A. Bemporad
"""

import numpy as np

def generate_lq_gnep(
    N,
    n,
    m,
    m_act,
    q=0,
    seed=None,
    monotone_eps=0., # merely monotone GNE
    inactive_slack_min=0.5,
    inactive_slack_max=1.5,
    lambda_min=0.5,
    lambda_max=1.5,
    mu_scale=1.0,
):
    """
    Generate a linear-quadratic generalized Nash equilibrium problem.

    There are N agents, each with n variables, so the aggregate variable is

        x = col(x_1, ..., x_N) in R^(N*n).

    Each agent i minimizes

        J_i(x_i, x_-i) = 0.5 x^T Q_i x + c_i^T x_i,

    but only the block-gradient with respect to x_i is used:

        grad_{x_i} J_i(x) = Q_i[si:ei, :] x + c_i.

    The shared constraints are

        A x <= b,
        E x  = h.

    The function constructs a known variational GNE x_star satisfying

        G x_star + c + A^T lambda_star + E^T mu_star = 0,

    with exactly m_act active inequalities.

    Parameters
    ----------
    N : int
        Number of agents.
    n : int
        Number of variables per agent.
    m : int
        Number of shared inequality constraints.
    m_act : int
        Number of active inequalities at the constructed variational GNE.
    q : int, default 0
        Number of shared equality constraints.
    seed : int or None
        Random seed.
    monotone_eps : float
        Desired lower bound on lambda_min(0.5*(G+G.T)).
    inactive_slack_min, inactive_slack_max : float
        Range for strictly positive slacks of inactive inequalities.
    lambda_min, lambda_max : float
        Range for strictly positive active inequality multipliers.
    mu_scale : float
        Scale for equality multipliers.

    Returns
    -------
    data : dict
        Dictionary containing the generated LQ-GNEP data.
    """

    if N <= 0:
        raise ValueError("N must be positive.")
    if n <= 0:
        raise ValueError("n must be positive.")
    if m < 0:
        raise ValueError("m must be nonnegative.")
    if q < 0:
        raise ValueError("q must be nonnegative.")
    if not (0 <= m_act <= m):
        raise ValueError("m_act must satisfy 0 <= m_act <= m.")

    nvar = N * n
    rng = np.random.default_rng(seed)

    # ------------------------------------------------------------
    # 1. Choose a target variational equilibrium.
    # ------------------------------------------------------------
    x_star = rng.standard_normal(nvar)

    # ------------------------------------------------------------
    # 2. Generate quadratic cost matrices Q_i.
    #
    # Q_i = B_i.T @ B_i is symmetric PSD and has full coupling
    # across all agents.
    # ------------------------------------------------------------
    
    shift = -1.
    kmax = 100000 # maximum number of attempts to achieve the desired monotonicity level
    k = kmax
    while shift < 0. and k > 0:
        Q_sym = []
        for _ in range(N):
            B = rng.standard_normal((nvar, nvar))
            Q_sym.append(B.T @ B)
        k -= 1
        # ------------------------------------------------------------
        # 3. Build pseudogradient matrix G.
        #
        # Block row i is Q_i[si:ei, :].
        # ------------------------------------------------------------
        G = np.zeros((nvar, nvar))
        for i in range(N):
            si, ei = i * n, (i + 1) * n
            G[si:ei, :] = Q_sym[i][si:ei, :]

        # ------------------------------------------------------------
        # 4. Enforce strong monotonicity by shifting diagonal blocks.
        #
        # After shifting Q_i[si:ei, si:ei], the same shift is reflected
        # in the corresponding diagonal block of G.
        # ------------------------------------------------------------
        S = 0.5 * (G + G.T)
        lam_min_G = np.linalg.eigvalsh(S).min()
        shift = monotone_eps - lam_min_G
    
    if k == 0:
        raise RuntimeError(f"Failed to achieve the desired monotonicity level after {kmax} attempts.")
    
    for i in range(N):
        si, ei = i * n, (i + 1) * n
        Q_sym[i][si:ei, si:ei] += shift * np.eye(n)
        G[si:ei, si:ei] += shift * np.eye(n)

    # Numerical check after shifting
    lam_min_shifted = np.linalg.eigvalsh(0.5 * (G + G.T)).min()
    #print(f"Monotonicity check: lambda_min(0.5*(G+G.T)) = {lam_min_shifted:.4e} "
    #      f"(shift applied: {shift:.4e})")

    # ------------------------------------------------------------
    # 5. Generate inequality constraints A x <= b.
    # ------------------------------------------------------------
    A = rng.standard_normal((m, nvar))

    active = np.arange(m_act)
    inactive = np.arange(m_act, m)

    b = A @ x_star

    if m_act < m:
        slacks = rng.uniform(
            inactive_slack_min,
            inactive_slack_max,
            size=m - m_act,
        )
        b[inactive] += slacks
    else:
        slacks = np.zeros(0)

    # ------------------------------------------------------------
    # 6. Generate equality constraints E x = h.
    # ------------------------------------------------------------
    if q > 0:
        E = rng.standard_normal((q, nvar))
        h = E @ x_star
        mu_star = mu_scale * rng.standard_normal(q)
    else:
        E = np.zeros((0, nvar))
        h = np.zeros(0)
        mu_star = np.zeros(0)

    # ------------------------------------------------------------
    # 7. Choose inequality multipliers.
    #
    # Active constraints get strictly positive multipliers.
    # Inactive constraints get zero multipliers.
    # ------------------------------------------------------------
    lambda_star = np.zeros(m)

    if m_act > 0:
        lambda_star[active] = rng.uniform(lambda_min, lambda_max, size=m_act)

    # ------------------------------------------------------------
    # 8. Choose linear cost terms c so that stationarity holds:
    #
    #     G x_star + c + A.T lambda_star + E.T mu_star = 0.
    #
    # Therefore:
    #
    #     c = -G x_star - A.T lambda_star - E.T mu_star.
    # ------------------------------------------------------------
    c = -G @ x_star - A.T @ lambda_star - E.T @ mu_star

    # Split c into agent-wise linear terms c_i. The entries outside block i do not enter the
    # pseudogradient (only c_i[si:ei] does), so they do not affect the v-GNEs or any solver.
    c_agents = []
    for i in range(N):
        si, ei = i * n, (i + 1) * n
        ci = rng.standard_normal(nvar)
        ci[si:ei] = c[si:ei]
        c_agents.append(ci)

    # ------------------------------------------------------------
    # 9. Diagnostics.
    # ------------------------------------------------------------
    ineq_residual = A @ x_star - b
    eq_residual = E @ x_star - h
    stationarity = G @ x_star + c + A.T @ lambda_star + E.T @ mu_star

    detected_active = np.where(np.abs(ineq_residual) <= 1e-8)[0]

    data = {
        # Dimensions
        "N": N,
        "n": n,
        "nvar": nvar,
        "m": m,
        "m_act": m_act,
        "q": q,

        # Cost data
        "Q": Q_sym,
        "G": G,
        "c": c_agents,

        # Shared constraints
        "A": A,
        "b": b,
        "E": E,
        "h": h,

        # Constructed VE
        "x_star": x_star,
        "lambda_star": lambda_star,
        "mu_star": mu_star,

        # Active-set information
        "active": active,
        "inactive": inactive,
        "inactive_slacks": slacks,

        # Diagnostics
        "shift": shift,
        "lambda_min_symmetric_G_before_shift": lam_min_G,
        "lambda_min_symmetric_G_after_shift": lam_min_shifted,
        "ineq_residual": ineq_residual,
        "eq_residual": eq_residual,
        "stationarity_residual": stationarity,
        "stationarity_residual_norm": np.linalg.norm(stationarity),
        "eq_residual_norm": np.linalg.norm(eq_residual),
        "detected_active": detected_active,
    }

    return data