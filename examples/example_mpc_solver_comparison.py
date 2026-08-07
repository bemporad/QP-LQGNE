"""
Game-theoretic linear MPC example comparing different solvers.

This code has been used to generate the results of Section 7.2 in the paper:

[1] A. Bemporad, T. Tatarenko, "Solving Monotone Linear-Quadratic Generalized Nash Equilibrium Problems via Quadratic Programming," 2026.

(C) 2026 A. Bemporad
"""

import numpy as np
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gtmpc import GTMPC
import matplotlib.pyplot as plt
import matplotlib as mpl

np.random.seed(0)

np.set_printoptions(precision=4, suppress=True)
plt.ion()

N = 2  # number of agents
nui = 2 # number of inputs per agent
sizes = [nui]*N # inputs per agent
nu = sum(sizes)  # total number of inputs in global model
nxi = 2
nx = nxi * N  # number of states in global model
ny = sum(sizes)  # number of outputs = number of inputs

# Random stable dynamics
A  = np.random.randn(nx, nx)
B  = np.random.randn(nx, nu)
C  = np.random.randn(ny, nx)

# scale A to have spectral radius = .95
A = A / max(abs(np.linalg.eigvals(A)))*0.95
# scale C to have DC gain = I
if nu == ny:
    DC = C@np.linalg.inv(np.eye(nx)-A)@B
    C = np.linalg.inv(DC)@C  

Qy = []
Qdu = []
Qeps = 1.e3
Qeps2 = 1.e3
for i in range(N):
    Qyi = 1.*np.eye(ny)
    Qyi[np.ix_(range(i*nui, (i+1)*nui), range(i*nui, (i+1)*nui))] = 2.*np.eye(nui)  # higher weight on own outputs
    Qy.append(Qyi)
    Qdui = np.eye(sizes[i])
    # Qdui[0,0] = 0.   # <--- this makes the game merely monotone, not strongly monotone
    Qdu.append(Qdui)

Tsim = 50  # number of closed-loop simulation steps
x0 = np.zeros(nx)
ref = np.array([1.,2.]*N)  # set-point for all outputs

T_values = [5, 10] #, 15, 20, 30]

solvers = [
    {'solver': 'clarabel', 'reduced': False},
    {'solver': 'clarabel', 'reduced': True},
    {'solver': 'dr_daqp',     'reduced': False},
    {'solver': 'dr_daqp',     'reduced': True},
    {'solver': 'daqp',     'reduced': False},
    {'solver': 'daqp',     'reduced': True},
    # #{'solver': 'extragrad', 'reduced': True},
    # #{'solver': 'jaxopt',    'reduced': True},
]
solver_labels = [
    f"{s['solver']}-{'reduced' if s['reduced'] else 'full'}" for s in solvers
]
display_label_map = {
    'clarabel-full':    'C',
    'clarabel-reduced': 'C-r',
    'daqp-full':        'D-p',
    'daqp-reduced':     'D-r-p',
    'dr_daqp-full':     'DR-DAQP',
    'dr_daqp-reduced':  'DR-DAQP (c)',
    'jaxopt-reduced':   'JAXOPT (c)',
    'prox-admm-reduced': 'ADMM (c)',
}

umin = -3.*np.ones(nu)
umax = 3.*np.ones(nu)
dumin = -np.inf*np.ones(nu)
dumax = np.inf*np.ones(nu)

umin = -3.*np.ones(nu)
umax = 3.*np.ones(nu)
dumin = -np.inf*np.ones(nu)
dumax = np.inf*np.ones(nu)

for output_constraints in [False, True]:
    
    if not output_constraints:
        ymin = -np.inf*np.ones(ny)
        ymax = np.inf*np.ones(ny)
    else:
        ymin = 0.*np.ones(ny)
        ymax = 2.*np.ones(ny)

    # Per-agent models, costs, constraints
    models = []
    costs = []
    constraints = []
    for i in range(N):
        models.append({
            "A": A, "B": B, "C": C,
        })
        costs.append({
            "Qy":   Qy[i],
            "Qdu":  Qdu[i],
            "Qeps": Qeps,
            "Qeps2": Qeps2,
        })
        constraints.append({
            "umin": umin,
            "umax": umax,
            "dumin": dumin,
            "dumax": dumax,
            "ymin": ymin,
            "ymax": ymax,
        })

    times_results = {label: [] for label in solver_labels}
    Y_traj = None
    U_traj = None

    for T in T_values:
        print(f"\n{'='*60}")
        print(f"  T = {T}")
        print(f"{'='*60}")

        nash_mpc = GTMPC(sizes, models, costs, constraints, T, check_pseudogradient=True)
        is_mono, min_eig = nash_mpc.is_monotone(verbose=True, return_min_eig=True)
        if not is_mono:
            print(f"\033[1;31mLQ-GNE is not monotone for T = {T}!\033[0m")
        
        for solver_cfg, label in zip(solvers, solver_labels):
            T_tot = []
            x = x0.copy()
            u1 = np.zeros(nu)
            collect = (T == T_values[-1] and solver_cfg is solvers[-1])
            if collect:
                Y_list, U_list = [], []

            for k in range(Tsim):
                if collect:
                    Y_list.append(C @ x)

                # Warm-up solvers at first run, without collecting times
                if k == 0 and T == T_values[0]:
                    G = nash_mpc.pseudogradient_matrix()
                    #print(f"  {label: <24}: ||G-G^T||_F = {np.linalg.norm(G-G.T):.4e}")
                    print(f"  {label: <24}: warm-up... ", end='', flush=True)
                    nash_mpc.update(x, u1, ref)
                    kwargs = {'solver': solver_cfg['solver'], 'reduced': solver_cfg['reduced']}
                    if solver_cfg['solver'] == "daqp-full" or solver_cfg['solver'] == "daqp-reduced":
                        kwargs['rho'] = 1.e-6
                        kwargs['guler'] = True
                    nash_mpc.solve(**kwargs)
                    print("done.")

                nash_mpc.update(x, u1, ref)
                u0, info = nash_mpc.solve(solver=solver_cfg['solver'], reduced=solver_cfg['reduced'])
                uk = u0
                if collect:
                    U_list.append(uk)
                u1 = uk
                x = A@x + B@uk
                T_tot.append(info.elapsed_time)
                print(f"  {label: <24}: step {k+1}/{Tsim}, iters = {info.num_iters}, time = {info.elapsed_time*1e3:.2f} ms", end='\r', flush=True)
                #print('.', end='', flush=True)

            if collect:
                Y_traj = np.array(Y_list)
                U_traj = np.array(U_list)
            times_results[label].append(np.array(T_tot))
            print(f"  {label: <24}: min={np.min(T_tot)*1e3:5.2f} ms  "
                    f"med={np.median(T_tot)*1e3:5.2f} ms  "
                    f"max={np.max(T_tot)*1e3:5.2f} ms")

    colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    n_solvers = len(solvers)
    group_width = 1.0
    bar_width = group_width / n_solvers

    fig, ax = plt.subplots(figsize=(11, 7))

    for idx, label in enumerate(solver_labels):
        color = colors[idx % len(colors)]
        medians = np.array([np.median(times_results[label][i]) for i in range(len(T_values))]) * 1e3
        mins    = np.array([np.min(   times_results[label][i]) for i in range(len(T_values))]) * 1e3
        maxs    = np.array([np.max(   times_results[label][i]) for i in range(len(T_values))]) * 1e3

        x_pos = np.arange(len(T_values)) + (idx - (n_solvers - 1) / 2) * bar_width
        ax.bar(x_pos, maxs - mins, bottom=mins, width=bar_width * 0.9,
            color=color, alpha=0.5, label=display_label_map.get(label, label))
        ax.hlines(medians, x_pos - bar_width * 0.4, x_pos + bar_width * 0.4,
                colors=color, linewidth=2.5)

    ax.set_xticks(np.arange(len(T_values)))
    ax.set_xticklabels(T_values, fontsize=24)
    ax.tick_params(axis='y', labelsize=24)

    ax.set_xlabel('prediction horizon $T$', fontsize=26)
    ax.set_ylabel('CPU time (ms)', fontsize=26)
    ax.set_yscale('log')
    ax.legend(title=None, loc='upper left', fontsize=20, labelspacing=0.2)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5, axis='y')
    fig.tight_layout()
    plt.show()
    
    cycle_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
    agent_colors = [cycle_colors[i % len(cycle_colors)] for i in range(N)]
    # Map each output/input index to its agent index
    signal_agent = []
    for ag, sz in enumerate(sizes):
        signal_agent.extend([ag] * sz)

    fig, ax = plt.subplots(2, 1, figsize=(8, 8))
    time = range(Tsim)
    for i in range(ny):
        c = agent_colors[signal_agent[i]]
        ax[0].plot(time, Y_traj[:, i], color=c,
                    linewidth=3, label=f'$y_{i+1}$')
        ax[0].plot(time, ref[i]*np.ones(Tsim), '--',
                    color=c, linewidth=2)
    y_by_agent = [[] for _ in range(N)]
    for i in range(ny):
        y_by_agent[signal_agent[i]].append(i + 1)
    u_by_agent = [[] for _ in range(N)]
    for i in range(nu):
        u_by_agent[signal_agent[i]].append(i + 1)

    y_handles = [mpl.lines.Line2D([0], [0], color=agent_colors[i], linewidth=3,
                                label='$' + ','.join(f'y_{{{j}}}' for j in y_by_agent[i]) + '$')
                for i in range(N)]
    u_handles = [mpl.lines.Line2D([0], [0], color=agent_colors[i], linewidth=3,
                                label='$' + ','.join(f'u_{{{j}}}' for j in u_by_agent[i]) + '$')
                for i in range(N)]

    ax[0].legend(handles=y_handles, loc='lower right', fontsize=16, labelspacing=0.2)
    ax[0].grid()

    for i in range(nu):
        ax[1].step(time, U_traj[:, i], linewidth=3,
                    color=agent_colors[signal_agent[i]])
    ax[1].legend(handles=u_handles, loc='lower right', fontsize=16, labelspacing=0.2)
    ax[1].grid()
    the_title = 'closed-loop MPC trajectories'
    the_title += f" ($T={T_values[-1]}$)"
    ax[0].set_title(the_title, fontsize=22)
    ax[1].set_xlabel('time step $t$', fontsize=22)
    plt.show()
