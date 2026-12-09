# RD3G

**Residual Descent Differential Dynamic Game** ([ZhangTsiotras2025](@cite)). Computes a local open-loop generalized Nash equilibrium of a constrained general-sum game by driving the primal-dual KKT residual to zero with Newton steps. Constraints that are currently *violated* are treated as equalities and constraints that are *satisfied* are kept satisfied by a log barrier, so the linear system carries multipliers only for the violated ones and stays small. This is a Julia implementation of the algorithm of the paper that follows its reference code (<https://github.com/Nick-Zhang1996/RD3G>) wherever the paper leaves a choice open.

!!! note "Status"
    Implemented in `DifferentialGamesBaseSolvers.jl` (`src/solvers/RD3G`) with a test suite, and run on the [car-merging benchmark](../benchmarks/car_merging.md) of the paper. The code blocks on this page were run against the current sources but are not executed by the documentation build. The results quoted are from one machine (Julia 1.12, default BLAS threads) and are not claims about other hardware.

## Algorithm

The game is ``\min_{u^i}J^i`` for every player ``i`` with discrete dynamics ``x^i_{k+1}=f^i(x^i_k,u^i_k)`` and constraints ``h(x_k,u_k)\le0``. The decision variables are ``y=(x,u,\lambda,\mu)``: the states of all players (multiple shooting, so the dynamics are equality constraints rather than a rollout), the controls, the dynamics multipliers ``\lambda`` and the constraint multipliers ``\mu``.

**Constraint partition.** At the current iterate the rows of ``h`` are split into ``H^+=\{h\ge0\}`` (violated) and ``H^-=\{h<0\}`` (satisfied). Player ``i``'s Lagrangian is

```math
\mathcal L^i=\sum_k\Big[J^i_k+\lambda^{i\top}_k\big(f^i_k-x^i_{k+1}\big)+\sum_{a\in H^+_k}\mu^{i,a}_k\,h_a+\sum_{b\in H^-_k}B(h_b)\Big]+\phi^i(x_T),\qquad B(h)=-\tfrac1\rho\log(-h).
```

**Residual and Newton step.** With ``F^i`` the dynamics residuals and ``h^{i,+}`` the violated rows,

```math
r^i(y)=\Big(\tfrac{\partial\mathcal L^i}{\partial x^i},\ \tfrac{\partial\mathcal L^i}{\partial u^i},\ F^i,\ h^{i,+}\Big),\qquad r=(r^1,\dots,r^N).
```

The barrier enters through its gradient only (the barrier *value* is not part of ``r``). Each iteration solves the linearised residual in the least-squares sense,

```math
\min_{\Delta y}\ \|r(y)+\nabla r(y)\,\Delta y\|_2 ,
```

with a sparse conjugate-gradient method on the normal equations (a clone of Eigen's `LeastSquaresConjugateGradient`, tolerance `1e-5`) and a sparse-QR fallback, then backtracks: a step ``t\Delta y`` is accepted when ``\|r(y+t\Delta y)\|\le(1-\alpha t)\|r(y)\|``, the summed violation of the violated rows does not increase, and no satisfied constraint has crossed its boundary. The active set is fixed during the line search.

**Barrier weight.** The reference keeps the weight ``1/\rho`` constant (``\rho=20``). The paper updates it with the interior-point rule of IPOPT ([WachterBiegler2006](@cite)), ``w\leftarrow\max\{\epsilon_{\rm tol}/10,\min\{\kappa w,w^\theta\}\}``, whose superlinear decrease gives superlinear convergence under the standard second-order conditions ([ByrdGilbertNocedal2000](@cite)); that is `rd3g_paper_options()` (`barrier_update = :ipopt`, ``\kappa=0.2``, ``\theta=1.5``, the IPOPT constants, which the paper does not state).

**Convergence test.** The solve stops when ``\|r\|_2<\texttt{tol}`` at the accepted trial and the active set had no violated *inequality* row at the iterate before the step, so that the residual is the plain barrier residual.

!!! warning "What is guaranteed"
    Nothing global. The method is local, and the reference's approximate Jacobian (below) carries no descent guarantee, so the line search can stall (`:line_search_failed`). With the reference's constant barrier weight a converged point is the equilibrium of the *barrier-smoothed* game (weight ``1/\rho=0.05``), not of the original constrained game: constraints that are active at the exact solution sit strictly inside the feasible set. Use `rd3g_paper_options()` or a larger `ρ_init` to approach the exact equilibrium, and certify a solution independently with `best_response_gap` (see [DGSQP](dgsqp.md#Certifying-a-solution)) on a game where KKT points are equilibria (convex problems).

## Usage

```julia
using DifferentialGamesBase, DifferentialGamesBaseSolvers

sol = solve(game, RD3G())                       # the reference implementation's settings
sol = solve(game, rd3g_paper_options())         # plus the paper's decreasing barrier weight
sol = solve(game, RD3G(linear_solver = :qr))    # exact sparse-QR step
sol.converged, sol.solver_info[:status]         # :converged, :max_iter, :line_search_failed, ...
sol.solver_info[:residual], sol.solver_info[:max_violation]
```

It accepts any `GameProblem` (`LQGameProblem`, `PDGNEProblem`) with private and shared inequality and equality constraints, and follows the cost-argument conventions of `ALGAMES` (joint state and control for nonlinear costs; see [Conventions](../ecosystem/conventions.md)). Dynamics are discretized as in `ALGAMES` (RK4 of a continuous right-hand side, the exact map for linear dynamics). Only `Float64` games are supported. The initial guess is zero controls (or the warm start) rolled out through the dynamics, with zero multipliers.

### Constraints and multipliers

Every row of every constraint is handled at the nodes where it is defined: rows that depend on the control live at nodes ``1\dots N``, state-only rows at nodes ``2\dots N`` and, with `terminal_constraints = true` (the reference), at the terminal node; rows that are infinite (a `StateBounds` with infinite limits) are dropped. A shared constraint over several players is split per row into the players it actually involves (a three-player constraint with rows for the pairs 12, 13, 23 gives owners ``\{1,2\}``, ``\{1,3\}``, ``\{2,3\}``).

- `multiplier_mode = :per_player` (the reference): every owner of a violated row has its own multiplier, so a pair constraint appears as two identical rows. The Newton matrix is then square but rank deficient and consistent; the least-squares step (minimum norm) resolves it.
- `multiplier_mode = :shared`: one multiplier per row, entering every owner's stationarity. The system is square and non-singular and sparse LU applies (`linear_solver = :lu`); this is a normalized equilibrium, as returned by `ALGAMES` and `DGSQP`.

Equality constraints are always in ``H^+``. Rows that are violated at the initial state itself cannot be repaired by the solver (``x_1`` is fixed) and are listed in `solver_info[:infeasible_initial_rows]`.

### Linear algebra

`linear_solver = :lscg_qr` (default) tries the reference's LSCG (diagonally preconditioned, from zero, at most `2·ncols` iterations) and falls back to sparse QR. `:qr` solves the Tikhonov-regularized problem ``\min\|AD\,y-b\|^2+\varepsilon^2\|y\|^2`` (``D`` scales the columns to unit norm, ``\varepsilon=10^{-8}``) with SPQR, which returns the minimum-norm solution of rank-deficient systems; plain `qr(A) \ b` returns an arbitrary *basic* solution whose null-space component forced tiny line-search steps on pair-constraint games. `:lu` is for the square `:shared` system and falls back when the factorization is singular. Empty columns (and, with `drop_empty_rows`, empty rows) are removed first, as in the reference.

!!! warning "LSCG tolerance"
    LSCG stops on the *normal-equation* residual, so the step error can be of the order of the condition number times `lscg_tol`. The reference value `1e-5` is the default here and works on the car-merging benchmark (about the same convergence and iteration counts as sparse QR), but it is too loose on a small two-unicycle test game (30 iterations without convergence; `linear_solver = :qr`, `:lu` or `lscg_tol ≤ 1e-6` converge).

## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `tol`, `max_iter` | `5e-4`, 30 | converged when ``\|r\|_2<\texttt{tol}`` (unnormalised); iteration cap |
| `ρ_init`, `ρ_factor` | 20, 1 | barrier ``-(1/\rho)\log(-h)``; ``\rho\leftarrow\rho\cdot\texttt{ρ\_factor}`` after each accepted step (constant in the reference) |
| `barrier_cap` | `1e10` | symmetric clamp of ``1/h`` in the barrier gradient |
| `ls_α`, `ls_β`, `ls_iter` | 0.1, 0.5, 20 | line-search sufficient-decrease constant, backtracking factor and number of trials |
| `linear_solver` | `:lscg_qr` | `:lscg_qr`, `:lscg`, `:qr`, `:lu` |
| `lscg_tol`, `lscg_max_iter` | `1e-5`, 0 | LSCG tolerance and iteration cap (0 ⇒ `2·ncols`) |
| `terminal_constraints` | `true` | enforce state-only rows at the terminal state (the reference constrains ``x_1\dots x_T``); `false` to compare with `ALGAMES`/`DGSQP` defaults |
| `drop_empty_rows` | `true` | drop zero rows of the Newton matrix (Python reference; C++ drops columns only) |
| `time_limit`, `reset_duals` | `Inf`, `true` | wall-clock limit (s); warm-start duals when `false` |
| `state_formulation` | `:auto` | `:own_block` (per-player dynamics multipliers, separable dynamics), `:full_state`, or `:auto` |
| `multiplier_mode` | `:per_player` | `:per_player` or `:shared` (see above) |
| `jacobian` | `:reference` | `:reference` drops ``\lambda\cdot\partial^2f`` and the mixed state–control blocks; `:full` is the exact Jacobian |
| `rollout_after_step` | `true` | replace ``x`` by the rollout of ``u`` after each accepted step (the reference does; the paper's Algorithm 2 does not) |
| `barrier_update`, `ipopt_κ`, `ipopt_θ` | `:geometric`, 0.2, 1.5 | `:ipopt` selects the paper's schedule |
| `tol_active`, `barrier_floor` | 0, 0 | hysteresis: rows with ``h\ge-\texttt{tol\_active}`` join ``H^+``; the barrier uses ``1/\min(h,-\texttt{barrier\_floor})`` |
| `fallback_full_jacobian` | `false` | retry a failed line search with the exact Jacobian |

`rd3g_reference_options(; variant = :cpp)` sets every field to the reference value explicitly (`variant = :python` uses a `1e20` cap and drops empty rows); `rd3g_paper_options()` adds the IPOPT barrier schedule.

## Differences from the reference implementation

Defects of the reference that are **not** replicated:

| Reference | Here |
|-----------|------|
| returns the iterate *before* the converging step | returns the converged trial (`solver_info[:residual_trial]` is the value that passed the test, `:residual` is recomputed at the returned iterate) |
| Python counts every `StopIteration`, including "not making progress", as converged | explicit statuses; converged only if ``\|r\|<\texttt{tol}`` and the active-set condition holds |
| Python `dr_du` evaluates the cost curvature at `x[k-1]` (``x_T`` at ``k=0``) | consistent ``(x_j,u_j)``; the Jacobian is checked by finite differences |
| `dynamics_residual_weight` differs between residual and Jacobian | no such weight |
| weak second-order check, Python only | none; `jacobian = :full` gives exact curvature |

Other differences: constraint support is general (the reference has pairwise collision constraints), dynamics are integrated by RK4 (the reference examples use a forward-Euler map), a violated row that returns restarts its multiplier at 0, and the Python-only null-space projection of the step is not implemented.

## Car merging (Table I of the paper)

The benchmark of the paper is the [car-merging game](../benchmarks/car_merging.md): ``N`` kinematic-bicycle cars in two lanes with pairwise circular exclusion zones, ``T=20`` steps of 0.2 s. The table is the reference preset (`RD3G()`, LSCG tolerance `1e-5`, ``\rho=20``) on 20 random initial conditions per row (the seed is the run index), with the paper's C++/Eigen timings for orientation. Times are means over the converged runs.

| Cars | Converged | Time (ms) | Iterations | Paper, RD3G (ms) | Paper, ALGAMES (ms) |
|------|-----------|-----------|------------|------------------|---------------------|
| 2 | 19/20 | 15 | 7.7 | 18 | 48 |
| 3 | 19/20 | 21 | 6.4 | 29 | 95 |
| 4 | 19/20 | 78 | 7.7 | 83 | 198 |
| 5 | 15/20 | 161 | 10.3 | 137 | 366 |
| 6 | 14/20 | 86 | 9.9 | 226 | 653 |
| 7 | 11/20 | 129 | 11.8 | 339 | 1103 |
| 8 | 12/20 | 179 | 11.7 | 430 | 1833 |

- Sparse QR instead of LSCG gives the same convergence counts and nearly the same iteration counts (one 2-car run differs), and is faster at 4–5 cars, where LSCG runs to its iteration cap before falling back.
- Failures are mostly `:line_search_failed` (e.g. 8 of 20 at 7 cars, 5 of 20 at 5 cars) and a few `:max_iter`; none were linear-solver breakdowns. `fallback_full_jacobian` and `jacobian = :full` change the count only marginally. The paper reports 91 % convergence at 3 cars (95 % here) and does not report rates for more cars.
- Every converged solution is strictly collision-free (minimum separation 2.11–2.15 against the exclusion radius 2).
- `ALGAMES` in this ecosystem (dense Newton, augmented Lagrangian) on 3 of the same initial conditions took 0.5 s for 2 cars and 0.8 s for 3 cars and converged on 1 of 3 and 2 of 3 runs (23 s and 1 of 3 at 4 cars) with its own stopping rules, so RD3G is one to two orders of magnitude faster in this ecosystem. This compares two implementations here, not the paper's.
- The times are not the paper's: different language, hardware, initial conditions (the reference draws unseeded random states) and integrator. They show the trend, not a replication of the absolute numbers. The scaling script is `src/solvers/RD3G/test/paper_study.jl` (scheduled in `.github/workflows/RD3G.yml`).

### Where the time goes

On 8 cars one iteration costs about 15–20 ms: the second-order node evaluation about 4 ms, the Newton matrix 0.35 ms, the step 7 ms (LSCG) or 11 ms (sparse QR), and each line-search trial about 2 ms. Three things matter for this: automatic differentiation is taken over each cost's support (a per-car cost depends on 5 of the 48 joint variables) and each constraint row's support, the Newton matrix is assembled from the supported columns only, and separable dynamics are differentiated per player. These changes cut the 8-car time from about 710 ms to 180 ms without changing any result.

## Comparison with FALCON

[FALCON](falcon.md) solves the same class of problems (partially decoupled games with coupled constraints) by sequential convexification: one SOCP (Clarabel) per iteration inside a trust region, with an augmented Lagrangian for the coupling constraints. It converges to a point where the active constraints are *exactly* active; RD3G's default point is strictly inside the feasible set. The table compares them on the [car-merging benchmark](../benchmarks/car_merging.md): 20 random initial conditions for each number of cars, one machine, times are means over the converged runs, and costs are the sum of the players' costs on the initial conditions where both solvers converged (the ratio to FALCON's cost on the same runs). The script is `src/solvers/RD3G/test/falcon_comparison.jl`.

FALCON uses `falcon(max_iterations = 300, ϵ_opt = 2e-2, ω_max = 1e6, β = 8.0)`. With its defaults (`ω_max = 1e3`, `β = 2`) it stops short on a few percent of the initial conditions (one of five initial conditions at 4, 5, 6 and 8 cars in a first run; the penalty weight saturates or the infeasibility stalls just above `ϵ_feas`); the settings above converge on all 140 initial conditions of 2–8 cars.

| Cars | FALCON, tuned | RD3G, reference preset | RD3G, `rd3g_paper_options` |
|------|---------------|------------------------|----------------------------|
| 2 | 20/20, 42 ms, 13 it | 19/20, 33 ms (14 ms with `:qr`), 7.7 it, cost ×1.38 | 16/20, 52 ms, 21 it, cost ×0.96 |
| 3 | 20/20, 51 ms, 15 it | 19/20, 21 ms, 6.4 it, cost ×1.48 | 15/20, 108 ms, 20 it, cost ×0.99 |
| 4 | 20/20, 91 ms, 17 it | 19/20, 75 ms (39 ms), 7.7 it, cost ×1.42 | 8/20, 183 ms, 26 it, cost ×0.99 |
| 5 | 20/20, 158 ms, 17 it | 15/20, 157 ms (97 ms), 10 it, cost ×1.49 | 8/20, 278 ms, 23 it, cost ×1.01 |
| 6 | 20/20, 220 ms, 17 it | 14/20, 83 ms (101 ms), 9.9 it, cost ×1.57 | 9/20, 407 ms, 31 it, cost ×0.99 |
| 7 | 20/20, 325 ms, 17 it | 11/20, 129 ms (164 ms), 11.8 it, cost ×1.49 | 7/20, 431 ms, 26 it, cost ×0.99 |
| 8 | 20/20, 453 ms, 18 it | 12/20, 180 ms (220 ms), 11.7 it, cost ×1.55 | 7/20, 938 ms, 40 it, cost ×0.98 |

- **Speed per solve.** RD3G's reference preset is up to about 2.5 times faster than FALCON when it converges (180 ms against 453 ms at 8 cars), and about as fast at 4–5 cars; its iterations are cheap (15–18 ms at 8 cars against about 25 ms for one FALCON SOCP).
- **Robustness.** FALCON (tuned) converged on every initial condition. RD3G converges on 55–95 % of them with the reference preset and on 35–80 % with the paper's barrier schedule, and its failures are line-search stalls. A solver that must succeed should use FALCON here; RD3G fits when a fast, mostly-successful solve with a retry or a fallback is acceptable.
- **Solution.** The reference preset returns the equilibrium of the barrier-smoothed game: the cars keep 2.11–2.15 against the exclusion radius 2, and the summed cost is 38–57 % higher than FALCON's exact-constraint solution. `rd3g_paper_options` (decreasing barrier weight) reaches the same cost as FALCON (within about 2 %, slightly below it on some runs because FALCON stops at `ϵ_opt = 2e-2`) and active constraints, but at lower robustness and 1.2–2.1 times FALCON's time.
- RD3G's times are the Phase-8 implementation (derivatives restricted to supports, per-player dynamics Jacobians); the paper's `ρ` schedule constants are IPOPT's and were not tuned for this problem, so the paper-barrier column is not RD3G's best case.

### Where FALCON's time goes

At 8 cars FALCON spends about 80 % of its time in Clarabel's interior-point solves (12–15 iterations of about 1.7 ms on a 1560-variable SOCP, roughly 20–27 ms per SCP iteration), about 11 % in linearising the game, and the rest in the step-acceptance test and SOCP assembly. Clarabel's AMD ordering and symbolic factorization are reused (2 fresh setups against 17 updates in a 19-iteration solve), so the structure caching already works. What was found to speed it up, each measured on 2–8 cars with 20 initial conditions, all keeping 100 % convergence and the same SCP iteration counts:

| Change | Effect |
|--------|--------|
| Clarabel `iterative_refinement_enable = false` (not exposed by FALCON; the settings are built in `solve_joint_socp`) | 20–30 % faster at every size (8 cars: 466 → 358 ms; 2 cars: 40 → 21 ms) |
| plus `socp_tol_loose = socp_tol_tight = 1e-5` | a further 3–6 % (8 cars: 349 ms) |
| `socp_tol = 1e-4` | 8 cars 327 ms, but 2 cars need 17.6 instead of 13.4 SCP iterations; not recommended |
| `linear_solver = :cholmod` | slower than the default `:qdldl` (630 against 455 ms at 8 cars) |
| `linear_solver = :falcon` (the package's own RCM LDL) | about 35 times slower |
| `equilibrate_enable = false`, larger static regularization | slower |

These were measured on a copy of FALCON with the extra Clarabel settings passed through; they are not in the released package.

## Capabilities

`:LQGame :NonlinearGame :GNEP :ConstrainedGame :UnconstrainedGame :DiscreteTime :SeparableDynamics :SharedConstraints :OpenLoopPolicies`; returns an `OpenLoopStrategy` and `equilibrium_type = :OpenLoopNash`. `solver_info` holds `:status`, `:residual`, `:residual_trial`, `:max_violation`, `:n_active`, `:barrier_weight`, `:history` (residual, step size, active rows, linear solver used, LSCG iterations, barrier weight per iteration), `:timing` and `:dual_variables` (`:λ_dyn_rd3g`, `:μ_rd3g`, `:ρ_rd3g`). Failures return `converged = false` with a status; numerical errors inside the solve are caught and reported with `:exception`.

## Limitations

- Local method; the equilibrium found depends on the initial guess. Games with several equilibria (lane-swap style) are solved to a point near one of them.
- No descent guarantee for the reference's approximate Jacobian; the line search can fail, and does on a sizeable fraction of 6–8 car merging games.
- The barrier-smoothed solution (constant `ρ`) is not the exact equilibrium; constraints are never exactly active at the returned point.
- Rows already violated at the initial state cannot be satisfied at that node; a constraint that is active at a barrier boundary drives `1/h` large, which makes the Newton matrix ill conditioned (condition numbers near `1e11` were observed after a step that lands just inside a boundary).
- `Float64` only; costs and constraints must be generic enough for nested `ForwardDiff` unless analytic derivatives are supplied.

## API

```@docs
RD3G
rd3g_reference_options
rd3g_paper_options
```

## References

- [ZhangTsiotras2025](@cite) Z. Zhang and P. Tsiotras, *Residual Descent Differential Dynamic Game (RD3G) – A Fast Newton Solver for Constrained General Sum Games*, ICRA 2025.
- [WachterBiegler2006](@cite) for the barrier update rule, [ByrdGilbertNocedal2000](@cite) for its convergence analysis.
