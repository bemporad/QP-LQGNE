# QP-LQGNE

Code to reproduce the numerical results (Section VI) of the paper

[1] A. Bemporad, T. Tatarenko, "On Solving Monotone Linear-Quadratic Generalized Nash Equilibrium Problems via Quadratic Programming,"
arXiv preprint arXiv:2608.07336, 2026.

The paper shows that the variational generalized Nash equilibria (v-GNEs) of a monotone linear-quadratic
GNEP are the zero-cost solutions of a convex quadratic program (QP), and solves it by proximal-point
(PPA) iterations, possibly on a reduced dual QP. These QP-based methods are implemented in the function `qp_gnep` of
the [NashOpt](https://github.com/bemporad/nashopt) library (`nashopt.lq.qp_gnep`), which this code calls.

## Contents

| File | Content | Paper |
|------|---------|-------|
| `examples/random_lq_gnep.py` | random merely-monotone LQ-GNEPs | Section VI-A, Table I |
| `examples/nonunique_vgne.py` | merely-monotone LQ-GNEPs with nonunique v-GNEs | Section VI-B, Table II |
| `examples/gtmpc.py` | game-theoretic MPC (also plots the closed-loop trajectories for T = 50) | Section VI-C, Fig. 1 |
| `examples/summarize_results.py` | prints Tables I-II and the statistics quoted in Section VI | Section VI |
| `examples/results/` | results of the runs reported in the paper | |
| `examples/figures/` | Fig. 1 (`example_mpc_timing*.pdf`) and closed-loop trajectories (`example_mpc_closed_loop.pdf`) | Fig. 1 |
| `src/generate_random_lq_gnep.py` | random LQ-GNEP generator with known v-GNE | Section VI-A |
| `src/generate_nonunique_lq_gnep.py` | random LQ-GNEP generator with singular F and an l-dimensional polytope of v-GNEs (l = `r` in the code) | Section VI-B |
| `src/extragrad_gnep.py` | extragradient method (EG) | Sections VI-A, VI-B |
| `src/extragrad_gnep_aug.py` | extragradient method on the augmented game (EG-aug) | Sections VI-A, VI-B |

## Requirements

Python 3.11 with `nashopt>=1.4.2`, `numpy`, `scipy`, `daqp`, `clarabel`, `numba`, and `matplotlib`:

```
pip install "nashopt>=1.4.2" numpy scipy daqp clarabel numba matplotlib
```

## Reproducing the results

From the `examples` folder:

```
python random_lq_gnep.py              # Table I
python nonunique_vgne.py              # Table II
python nonunique_vgne.py check        # verify that the set of v-GNEs is the generated polytope
python gtmpc.py                       # Fig. 1 and closed-loop trajectories
python gtmpc.py plot                  # redraw the figures from the saved results
python summarize_results.py main      # Table I and statistics of Section VI-A
python summarize_results.py nonunique # Table II and statistics of Section VI-B
python summarize_results.py mpc       # statistics of Fig. 1 and Section VI-C
```

Each script saves its results in `examples/results/` (and `gtmpc.py` also its figures in `examples/figures/`),
overwriting the files of the runs reported in the paper, which are included so that `summarize_results.py`
reproduces the numbers of the paper without rerunning the experiments. For a quick test, set the environment
variable `N_INSTANCES` (and, for `random_lq_gnep.py`, `CONFIGS`, a comma-separated list of values of N), e.g.,
`N_INSTANCES=5 CONFIGS=2,5,10 python random_lq_gnep.py`; test results are saved with suffix `_test` and do not
overwrite the reported ones.

The scripts use single-threaded BLAS, as in the paper. CPU times include all setup operations and depend on the
hardware (the paper uses a MacBook Pro with Apple M5 Max). `random_lq_gnep.py` takes the longest to run; the
other two scripts take a few minutes.

## Citing

```
@article{BT26,
    author={A. Bemporad and T. Tatarenko},
    title={On Solving Monotone Linear-Quadratic Generalized {Nash} Equilibrium Problems via Quadratic Programming},
    journal={arXiv preprint arXiv:2608.07336},
    year=2026,
}
```

## Acknowledgement
This work was partially supported by the European Union (ERC Advanced Research Grant COMPACT, No. 101141351). Views and opinions expressed are however those of the authors only and do not necessarily reflect those of the European Union or the European Research Council. Neither the European Union nor the granting authority can be held responsible for them.

<p align="center">
<img src="erc-logo.png" alt="ERC" width="400"/>
</p>
