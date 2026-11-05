# Car Merging

``N`` cars drive in two adjacent lanes and every car wants to be in the left lane at a common speed. About two thirds start in the left (main) lane, the rest in the right lane, with random longitudinal offsets and speeds, and the gaps in the main lane are in general too small for a comfortable merge, so the cars have to negotiate. This is the benchmark of the RD3G paper ([ZhangTsiotras2025](@cite), Sec. V-B.1, Table I) and of its reference code (`examples/car_merge_kinematic_bicycle.py`), registered for 2 to 8 cars.

!!! note "Status"
    The definition and the metrics are tested (`test/car_merging_test.jl` in `DifferentialGamesBenchmarks.jl`), and [RD3G](../solvers/rd3g.md) is run on the cases in its own test suite. The code on this page was run against the current sources but is not executed by the documentation build.

## The game

```julia
using DifferentialGamesBenchmarks, DifferentialGamesBase

params = CarMergingParameters()          # N = 20 steps of 0.2 s, seed = 1, ...
game_  = car_merging_game(5, params)     # a five-player PD-GNEP
case   = CAR_MERGING_5_V1                # CaseID(:CarMerging, :Cars5, v"1")
x0     = car_merging_initial_states(5, params)
```

Each car is a kinematic bicycle with state ``(x,y,v,\theta)`` (forward, leftward, speed, heading) and control ``(a,\delta)`` (acceleration, steering angle):

```math
\dot x=\begin{pmatrix}v\cos(\theta+\beta)\\ v\sin(\theta+\beta)\\ a\\ \tfrac{v}{l_r}\sin\beta\end{pmatrix},\qquad \beta=\arctan\!\Big(\tan\delta\,\tfrac{l_r}{l_f+l_r}\Big),\quad l_f=l_r=1 .
```

The cost of car ``i`` is

```math
J^i=\sum_k q_y(y_k-y_{\rm ref})^2+q_v(v_k-v_{\rm ref})^2+q_\theta\theta_k^2+r_u\|u_k\|^2\ +\ \big[q_y(y_T-y_{\rm ref})^2+q_v(v_T-v_{\rm ref})^2+q_\theta\theta_T^2\big],
```

with ``q=(0.1,0.01,1)``, ``r_u=0.3``, ``y_{\rm ref}=1`` (the centre of the left lane) and ``v_{\rm ref}=2`` for every car, and one shared inequality with a row per pair of cars, ``R^2-(x_i-x_j)^2-(y_i-y_j)^2\le0`` with ``R=2``. There are no control or state bounds.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `N`, `dt` | 20, 0.2 | steps and step length (4 s horizon) |
| `track_width`, `spacing` | 2.2, 5.4 | lane separation (the lanes are at ``\pm1.1``) and nominal longitudinal spacing |
| `main_fraction` | 0.67 | the main lane has `min(⌊0.67 N⌋, N-1)` cars |
| `collision_radius` | 2.0 | minimum centre distance |
| `y_ref`, `v_ref` | 1.0, 2.0 | target lateral position and speed |
| `q_y`, `q_v`, `q_θ`, `r_u` | 0.1, 0.01, 1.0, 0.3 | cost weights |
| `seed` | 1 | random initial conditions |

### Initial conditions

Main-lane cars start at ``y=+1.1`` with ``x=5.4k+U[0,1)``; the merge lane (``y=-1.1``) has one shared offset ``U[-2.5,2.5)`` plus ``5.4k+U[0,1)`` per car; speeds are ``2+U[0,1)`` and headings 0. These are the reference's distributions, drawn from a seeded generator so that a run is reproducible. The lanes are 2.2 apart and the exclusion radius is 2, so the initial state is always feasible.

### Differences from the reference script

| Reference | This benchmark |
|-----------|----------------|
| forward-Euler map ``x+\Delta t\,\dot x`` handed to the solver | the continuous right-hand side; each solver integrates it (RK4, zero-order hold) as for every case in the package |
| unseeded global random generator | `seed` selects the initial conditions |
| collision function with a literal x-scale of 1 labelled "ellipse" | the same circle, centre distance ``\ge R`` |
| solver tolerance 5e-4, 30 iterations | solver settings; not part of the case |

## Metrics

`evaluate(car_merging_evaluator(), game, sol)` adds to the default metrics `:min_separation` (the smallest centre distance over all cars and steps, to be compared with the radius 2) and `:lane_error` (the largest final ``|y-y_{\rm ref}|``). Both are recomputed from the returned trajectories. The horizon is 4 s, which is too short for every car to reach the target lane: expect `:lane_error` of about 1 m on three cars.

## Results

[RD3G](../solvers/rd3g.md#Car-merging-(Table-I-of-the-paper)) converges on most initial conditions for up to five cars and on about half of them at seven and eight, with every converged solution collision-free; the table, the comparison with the paper's timings and with `ALGAMES` are on its page.
