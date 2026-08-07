import time
import sys
import os
import numpy as np
from types import SimpleNamespace
from ctypes import c_double, c_int
import daqp
from qp_gnep import qp_gnep
from extragrad_gnep import extragradient_gnep
import jaxopt_gnep

DEFAULT_QEPS = 1.e3
DEFAULT_QEPS2 = 1.e3

class GTMPC:
    """
    Game-theoretic MPC problem builder for N-agent LQ-GNE problems.

    Time-invariant data (models, costs, constraints, T) are passed once at
    construction.  Qs, A, and E are precomputed and reused across calls.

    Decision variable layout per agent i:
        [du_i(0), x_i(1), ..., du_i(T-1), x_i(T), eps_i]

    Usage:
    
    gtmpc = GTMPC(models, costs, constraints, T)
    gtmpc.update(x, u1, refs) # updates linear terms cs, b, e for current state x, previous input u1, and refs
    u, info = gtmpc.solve(**kwargs) # solve LQ-GNEP, with options passed to qp_gnep.solve()
    
    [1] A. Bemporad, T. Tatarenko, "Solving Monotone Linear-Quadratic Generalized Nash Equilibrium Problems via Quadratic Programming," 2026.
    
    (C) 2026 A. Bemporad
    """

    def __init__(self, sizes, models, costs, constraints, T, check_pseudogradient=True):
        """
        Initialize a GT-MPC problem for N agents over horizon T.

        Each agent i optimizes over z_i = [du_i(0), x_i(1), ..., du_i(T-1), x_i(T), eps_i],
        where du_i(k) are input increments, x_i(k) are predicted states, and eps_i >= 0
        is a shared output-constraint slack.

        The quadratic cost for agent i is:

            sum_{k=0}^{T-1} [ ||C_i x_i(k+1) - y_ref||^2_{Q_y^i}
                             + ||du_i(k)||^2_{Q_du^i} ]
                           + Q_eps^i * eps_i + Q_eps2^i * eps_i^2

        The full decision vector z in R^n stacks all agents' z_i in order.
        
        The init function precomputes three state-independent matrices:

          Qs[i]  -- block-diagonal Hessian of agent i's cost in R^{n x n}
          E      -- equality constraint matrix (see below); RHS e filled by update()
          A      -- inequality constraint matrix (see below); RHS b filled by update()

        Equality constraints E z = e  (dynamics, filled per agent i, step k):

            x_i(k+1) = A_i x_i(k) + B_i u(k),  k = 0, ..., T-1

        where u(k) = u(-1) + sum_{l=0}^{k} du(l) are the command inputs.
        For k=0 the RHS involves x_i(0) and u(-1); for k>0 only u(-1).

        Inequality constraints A z <= b  (per agent i, step k):

            dumin_i <= du_i(k) <= dumax_i                  (increment bounds)
            umin_i  <= u_i(-1) + sum_{l=0}^{k} du_i(l) <= umax_i   (input bounds)
            ymin - sum_{j=1}^N eps_j <= C_i x_i(k+1) <= ymax + sum_{j=1}^N eps_j (soft output bounds)
            eps_i >= 0

        Also checks pseudogradient singularity and monotonicity at construction.
        """
        N = len(sizes) # number of agents
        self.N = N
        if len(models) != N or len(costs) != N or len(constraints) != N:
            raise ValueError("Length of models, costs, and constraints must match length of sizes.")
        self.models = models
        self.costs = costs
        self.constraints = constraints
        self.T = T # prediction horizon

        self.n_ui = sizes # number of inputs per agent
        self.n_xi = [models[i]["A"].shape[0] for i in range(N)] # number of states in each agent's global model
        self.m = sum(self.n_ui)
        self.col0 = list(np.cumsum([0] + self.n_ui))

        offsets, total = [], 0
        for i in range(N):
            offsets.append(total)
            total += T * (self.n_ui[i] + self.n_xi[i]) + 1
        self.n = total # total dimension of decision variables across all agents
        self.offsets = offsets # starting index of each agent's decision variables in the full vector
        self.dim = [T * (self.n_ui[i] + self.n_xi[i]) + 1 for i in range(N)] # dimension of each agent's decision variables

        self._precompute_Qs()
        self._compute_pseudograd_properties(verbose=check_pseudogradient)
        self._precompute_E()
        self._precompute_A()
        self.meta = {
            "n": self.n,
            "du_slice": self.du_slice,
            "x_slice": self.x_slice,
            "eps_idx": self.eps_idx,
            "agent_offsets": self.offsets,
        }

    # ------------------------------------------------------------------
    # index helpers
    # ------------------------------------------------------------------

    def du_slice(self, i, k):
        o = self.offsets[i] + k * (self.n_ui[i] + self.n_xi[i])
        return slice(o, o + self.n_ui[i])

    def x_slice(self, i, k_plus_1):
        k = k_plus_1 - 1
        o = self.offsets[i] + k * (self.n_ui[i] + self.n_xi[i]) + self.n_ui[i]
        return slice(o, o + self.n_xi[i])

    def eps_idx(self, i):
        return self.offsets[i] + self.T * (self.n_ui[i] + self.n_xi[i])

    # ------------------------------------------------------------------
    # precomputation (independent of x0, u_prev, refs)
    # ------------------------------------------------------------------

    def _precompute_Qs(self):
        N, T, n = self.N, self.T, self.n
        Qs = np.zeros((N, n, n))
        for i in range(N):
            Ci = self.models[i]["C"]
            H = Ci.T @ self.costs[i]["Qy"] @ Ci
            Qdu = self.costs[i]["Qdu"]
            for k in range(T):
                xs = self.x_slice(i, k + 1)
                Qs[i, xs, xs] += 2.0 * H
                dus = self.du_slice(i, k)
                Qs[i, dus, dus] += 2.0 * Qdu
            ei = self.eps_idx(i)
            Qs[i, ei, ei] += 2.0 * self.costs[i].get("Qeps2", DEFAULT_QEPS2)
        self.Qs = Qs

    def _precompute_E(self):
        N, T, n = self.N, self.T, self.n
        n_xi, col0 = self.n_xi, self.col0
        E_rows = []
        for i in range(N):
            Ai, Bi = self.models[i]["A"], self.models[i]["B"]
            for k in range(T):
                for row in range(n_xi[i]):
                    erow = np.zeros(n)
                    erow[self.x_slice(i, k + 1)][row] = 1.0
                    if k > 0:
                        erow[self.x_slice(i, k)] -= Ai[row, :]
                    for j in range(N):
                        Bj = Bi[:, col0[j]:col0[j + 1]]
                        for lag in range(k + 1):
                            erow[self.du_slice(j, lag)] -= Bj[row, :]
                    E_rows.append(erow)
        self.E = np.vstack(E_rows) if E_rows else np.zeros((0, n))

    def _precompute_A(self):
        N, T, n = self.N, self.T, self.n
        n_ui = self.n_ui
        A_rows = []
        for i in range(N):
            Ci = self.models[i]["C"]
            for k in range(T):
                for a in range(n_ui[i]):
                    row = np.zeros(n)
                    row[self.du_slice(i, k)][a] = 1.0
                    A_rows.append(row)
                    row = np.zeros(n)
                    row[self.du_slice(i, k)][a] = -1.0
                    A_rows.append(row)
                for a in range(n_ui[i]):
                    row = np.zeros(n)
                    for lag in range(k + 1):
                        row[self.du_slice(i, lag)][a] = 1.0
                    A_rows.append(row)
                    A_rows.append(-row.copy())
                for y in range(Ci.shape[0]):
                    row = np.zeros(n)
                    row[self.x_slice(i, k + 1)] = Ci[y, :]
                    for j in range(N):
                        row[self.eps_idx(j)] = -1.0
                    A_rows.append(row)
                    row = np.zeros(n)
                    row[self.x_slice(i, k + 1)] = -Ci[y, :]
                    for j in range(N):
                        row[self.eps_idx(j)] = -1.0
                    A_rows.append(row)
            row = np.zeros(n)
            row[self.eps_idx(i)] = -1.0
            A_rows.append(row)
        self.A = np.vstack(A_rows) if A_rows else np.zeros((0, n))

    # ------------------------------------------------------------------
    # runtime build (depends on x0, u_prev, refs)
    # ------------------------------------------------------------------

    def update(self, x0, u_prev, refs):
        """
        Compute cs, b, e for the current state x0, previous input u_prev,
        and reference outputs refs, storing them as self.cs, self.b, self.e.
        Qs, A, E, and meta are available as self attributes.
        """
        N, T, n = self.N, self.T, self.n
        n_ui, n_xi, col0 = self.n_ui, self.n_xi, self.col0
        u_prev = np.asarray(u_prev).ravel()
        self.u_prev = u_prev

        # linear cost vectors (depend on refs)
        cs = np.zeros((N, n))
        for i in range(N):
            Ci = self.models[i]["C"]
            g = -2.0 * Ci.T @ self.costs[i]["Qy"] @ np.asarray(refs).ravel()
            for k in range(T):
                cs[i, self.x_slice(i, k + 1)] += g
            cs[i, self.eps_idx(i)] += self.costs[i].get("Qeps", DEFAULT_QEPS)

        # equality RHS (depend on x0, u_prev)
        e_rows = []
        for i in range(N):
            Ai, Bi = self.models[i]["A"], self.models[i]["B"]
            xi0 = np.asarray(x0).ravel() # all models share the same initial state vector x0
            for k in range(T):
                for row in range(n_xi[i]):
                    if k == 0:
                        rhs = Ai[row, :] @ xi0 + Bi[row, :] @ u_prev
                    else:
                        rhs = Bi[row, :] @ u_prev
                    e_rows.append(rhs)
        e = np.asarray(e_rows)

        # inequality RHS (depend on u_prev)
        b_rows = []
        for i in range(N):
            con = self.constraints[i]
            umin = np.asarray(con["umin"][self.col0[i]:self.col0[i+1]]).ravel()
            umax = np.asarray(con["umax"][self.col0[i]:self.col0[i+1]]).ravel()
            dumin = np.asarray(con["dumin"][self.col0[i]:self.col0[i+1]]).ravel()
            dumax = np.asarray(con["dumax"][self.col0[i]:self.col0[i+1]]).ravel()
            ymin = np.asarray(con["ymin"]).ravel()
            ymax = np.asarray(con["ymax"]).ravel()
            Ci = self.models[i]["C"]
            ui_prev = u_prev[col0[i]:col0[i + 1]]
            for k in range(T):
                for a in range(n_ui[i]):
                    b_rows.append(dumax[a])
                    b_rows.append(-dumin[a])
                for a in range(n_ui[i]):
                    b_rows.append(umax[a] - ui_prev[a])
                    b_rows.append(ui_prev[a] - umin[a])
                for y in range(Ci.shape[0]):
                    b_rows.append(ymax[y])
                    b_rows.append(-ymin[y])
            b_rows.append(0.0)  # eps_i >= 0
        self.b = np.asarray(b_rows)
        self.cs = cs
        self.e = e

    # ------------------------------------------------------------------
    # solve
    # ------------------------------------------------------------------

    def solve(self, solver=None, reduced=True, **kwargs):
        """
        Solve the LQ-GNE for the current state.  Must call update() first.
        Returns (u0, info) where u0 is the first optimal input move u(0)
        and info is the SimpleNamespace returned by the underlying solver.

        Parameters
        ----------
        solver : str or None
            'extragrad' calls extragradient_gnep(); 'dr_daqp' calls daqp's
            AVI solver directly (requires strongly monotone game); any other
            value (or None) is passed as the solver name to qp_gnep().
        reduced : bool
            For 'dr_daqp': if True, eliminate equality constraints via null-space
            condensing before calling daqp; if False, pass them explicitly with
            sense=5. For qp_gnep: use the reduced (condensed dual) formulation
            (default True). Ignored when solver='extragrad'.
        **kwargs
            For 'extragrad': tol, maxiter, alpha, x0, verbose.
            For 'dr_daqp': options forwarded to daqp.solve().
            For qp_gnep: proximal, rho, tol, maxiter, anderson, etc.
        """
        if not hasattr(self, "cs"):
            raise RuntimeError("call update() before solve() to initialize cs, b, e")

        Q = [self.Qs[i] for i in range(self.N)]
        c = [self.cs[i] for i in range(self.N)]

        if reduced and self.pseudograd_properties.get("singular"):
            print("\033[1;33mWarning\033[0m: pseudogradient is singular -- forcing reduced=False.")
            reduced = False

        # Remove inf bounds
        fin_mask = np.isfinite(self.b)
        A = self.A[fin_mask, :]
        b = self.b[fin_mask]

        if solver == "extragrad":
            _valid = {'tol', 'maxiter', 'alpha', 'x0', 'verbose'}
            info = extragradient_gnep(
                self.dim, Q, c,
                A=A, b=b,
                Aeq=self.E, beq=self.e,
                **{k: v for k, v in kwargs.items() if k in _valid},
            )
        elif solver == "jaxopt":
            info = jaxopt_gnep.jaxopt_gnep(
                self.dim, Q, c,
                A=A, b=b, Aeq=self.E, beq=self.e,
                **kwargs,
            )
        elif solver == "dr_daqp":
            if not self.pseudograd_properties.get("strongly monotone"):
                raise ValueError("dr_daqp requires a strongly monotone game")
            info = self._solve_dr_daqp(c, A, b, reduced, **kwargs)
        elif solver == "prox-admm":
            info = self._solve_prox_admm(c, A, b, reduced, **kwargs)
        else:
            proximal = kwargs.pop("proximal", solver == "daqp")
            info = qp_gnep(
                self.dim, Q, c,
                A=A, b=b,
                Aeq=self.E, beq=self.e,
                solver=solver,
                reduced=reduced,
                proximal=proximal,
                **kwargs,
            )
        col0 = self.col0
        u0 = np.concatenate([
            self.u_prev[col0[i]:col0[i + 1]] + info.x[self.du_slice(i, 0)]
            for i in range(self.N)
        ])
        return u0, info

    def _solve_dr_daqp(self, c, A, b, reduced, **kwargs):
        """Call daqp's AVI solver directly on the pseudogradient AVI.

        When reduced=True the equality constraints self.E*x = self.e are
        condensed out via null-space parameterization: x = x_p + Z*v, where
        x_p = pinv(E)*e and Z is a basis for null(E).  daqp then solves the
        reduced AVI in v and x is recovered as x_p + Z*v.

        When reduced=False the equality constraints are passed to daqp
        explicitly via the sense=5 flag (two-sided bounds).
        """
        t0 = time.perf_counter()

        G = np.asarray(self.pseudogradient_matrix(), dtype=c_double)
        r = np.zeros(self.n, dtype=c_double)
        for i in range(self.N):
            i1 = self.offsets[i]
            i2 = self.offsets[i] + self.dim[i]
            r[i1:i2] = c[i][i1:i2]

        E, e = self.E, self.e
        has_eq = E.shape[0] > 0

        if reduced and has_eq:
            # Null-space condensing: x = x_p + Z*v
            x_p = np.linalg.lstsq(E, e, rcond=None)[0]
            _, s, Vt = np.linalg.svd(E, full_matrices=True)
            rank = int(np.sum(s > 1.0e-10))
            Z = Vt[rank:].T                        # (n x k)
            G_red = (Z.T @ G @ Z).astype(c_double)
            r_red = (Z.T @ (G @ x_p + r)).astype(c_double)
            A_red = (A @ Z).astype(c_double)
            b_red = (b - A @ x_p).astype(c_double)
            ncon = A_red.shape[0]
            if ncon > 0:
                AA_daqp = A_red
                bupper_daqp = b_red
                blower_daqp = -np.full(ncon, np.inf, dtype=c_double)
                sense_daqp = np.zeros(ncon, dtype=c_int)
            else:
                k = Z.shape[1]
                AA_daqp = np.zeros((0, k), dtype=c_double)
                bupper_daqp = np.zeros(0, dtype=c_double)
                blower_daqp = np.zeros(0, dtype=c_double)
                sense_daqp = np.zeros(0, dtype=c_int)
            v_daqp, _, exitflag, daqp_info = daqp.solve(
                G_red, r_red, AA_daqp, bupper_daqp, blower_daqp,
                sense=sense_daqp, is_avi=True, **kwargs,
            )
            x_sol = x_p + Z @ v_daqp
        else:
            ncon = A.shape[0]
            if ncon > 0 and has_eq:
                nconeq = E.shape[0]
                AA_daqp = np.vstack((A, E)).astype(c_double)
                bupper_daqp = np.concatenate((b, e)).astype(c_double)
                blower_daqp = np.concatenate(
                    (-np.full(ncon, np.inf, dtype=c_double),
                     e.astype(c_double))
                )
                sense_daqp = np.concatenate((
                    np.zeros(ncon, dtype=c_int),
                    5 * np.ones(nconeq, dtype=c_int),
                ))
            elif ncon > 0:
                AA_daqp = np.asarray(A, dtype=c_double)
                bupper_daqp = np.asarray(b, dtype=c_double)
                blower_daqp = -np.full(ncon, np.inf, dtype=c_double)
                sense_daqp = np.zeros(ncon, dtype=c_int)
            elif has_eq:
                nconeq = E.shape[0]
                AA_daqp = np.asarray(E, dtype=c_double)
                bupper_daqp = np.asarray(e, dtype=c_double)
                blower_daqp = np.asarray(e, dtype=c_double)
                sense_daqp = 5 * np.ones(nconeq, dtype=c_int)
            else:
                AA_daqp = np.zeros((0, self.n), dtype=c_double)
                bupper_daqp = np.zeros(0, dtype=c_double)
                blower_daqp = np.zeros(0, dtype=c_double)
                sense_daqp = np.zeros(0, dtype=c_int)
            x_sol, _, exitflag, daqp_info = daqp.solve(
                G, r, AA_daqp, bupper_daqp, blower_daqp,
                sense=sense_daqp, is_avi=True, **kwargs,
            )

        elapsed = time.perf_counter() - t0
        lam = daqp_info.pop("lam", None)
        num_iters = daqp_info.pop("iterations", None)
        return SimpleNamespace(
            x=np.asarray(x_sol),
            lam=lam,
            mu=None,
            status_str=str(exitflag),
            elapsed_time=elapsed,
            num_iters=num_iters,
            info=daqp_info,
        )

    # ------------------------------------------------------------------
    # monotonicity
    # ------------------------------------------------------------------

    def _compute_pseudograd_properties(self, verbose=True):
        """Compute and store singularity and monotonicity of the pseudogradient.

        Sets self.pseudograd_properties with keys:
            "singular"        -- True if G is rank-deficient
            "monotone"        -- True if sym(G) is positive semidefinite
            "strongly monotone" -- True if sym(G) is positive definite
        """
        G = self.pseudogradient_matrix()
        singular = int(np.linalg.matrix_rank(G)) < self.n
        Gsym = 0.5 * (G + G.T)
        min_eig = float(np.linalg.eigvalsh(Gsym)[0])
        monotone = min_eig >= -1.0e-12
        strongly_monotone = min_eig > 1.0e-12
        self.pseudograd_properties = {
            "singular": singular,
            "monotone": monotone,
            "strongly monotone": strongly_monotone,
        }
        if verbose:
            #print(f"||G-G^T||_F = {np.linalg.norm(G - G.T):.4e}")
            print(f"min eigenvalue of sym(G) = {min_eig:.4e}")
            tags = []
            if singular:
                tags.append("singular")
            else:
                tags.append("non-singular")
            if strongly_monotone:
                tags.append("strongly monotone")
            elif monotone:
                tags.append("monotone (not strongly)")
            else:
                tags.append("NOT monotone")
            print(f"Pseudogradient: {', '.join(tags)}")
        return self.pseudograd_properties

    def pseudogradient_matrix(self):
        """Get pseudogradient matrix of the game.

        Returns:
        -----------
        M : ndarray
            Pseudogradient matrix of the game.
        """
        M = np.zeros((self.n, self.n))
        for i in range(self.N):
            i1 = self.offsets[i]
            i2 = self.offsets[i] + self.dim[i]
            M[i1:i2, :] = self.Qs[i][i1:i2, :]
        return M

    def is_monotone(self, verbose=True, return_min_eig=False):
        """Check if the game is monotone by computing the minimum eigenvalue of the symmetric part of the pseudogradient matrix (i.e., the Jacobian of the pseudogradient mapping).

        Parameters:
        -----------
        verbose : bool, optional
            If True, print whether the game is monotone and the minimum eigenvalue of the symmetric part of the pseudogradient matrix.
        return_min_eig : bool, optional
            If True, also return the minimum eigenvalue of the symmetric part of the pseudogradient matrix, in addition to whether the game is monotone.

        Returns:
        --------
        monotone : bool
            True if the game is monotone, False otherwise.
        min_eig : float
            Minimum eigenvalue of the symmetric part of the pseudogradient matrix (only returned if return_min_eig is True).
        """
        M = self.pseudogradient_matrix()
        M = 0.5 * (M + M.T)
        eigvals = np.linalg.eigvalsh(M)
        min_eig = np.min(eigvals)
        if verbose:
            if min_eig < -1.0e-12:
                print("\n\033[1;31mWarning\033[0m: pseudo-gradient matrix is not positive semidefinite, game is not monotone.")
            elif min_eig > 1.0e-12:
                print("The pseudo-gradient matrix is positive definite, game is strongly monotone.")
            else:
                print("The pseudo-gradient matrix is positive semidefinite, game is monotone.")
            print(f"Minimum eigenvalue of pseudo-gradient matrix = {min_eig:.4e}\n")
        is_monotone_flag = min_eig >= -1.0e-12
        if return_min_eig:
            return is_monotone_flag, min_eig
        return is_monotone_flag
