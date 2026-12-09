# LQ Games with a Known Answer

A learning curve shows how much reward a policy collects, not how far it is from an equilibrium. On an infinite-horizon linear-quadratic game every quantity that question needs has a closed form, so a learner can be scored against the Nash equilibrium itself. `StationaryLQGame` provides those quantities, `li2026_lq()` the two-player game of [Li2026](@cite), Appendix A.

!!! note "Status"
    The code on this page was run against the current sources and is not executed by the documentation build (it loads `DifferentialGamesMARL.jl`, which depends on Flux). The claims in the last section are checked by the package's tests.

## The game

```math
x_{k+1} = A x_k + \sum_i B_i u_{i,k}, \qquad
J_i = \mathbb{E}_{x_0} \sum_{k=0}^{\infty} \left( x_k^\top Q_i x_k + u_{i,k}^\top R_i u_{i,k} \right),
```

with ``x_0`` drawn uniformly from a finite set of start states and stationary linear policies ``u_i = -K_i x``. When the closed loop ``\bar A = A - \sum_i B_i K_i`` is stable, ``J_i = \operatorname{tr}(P_i S_0)``, with ``P_i = \bar A^\top P_i \bar A + Q_i + K_i^\top R_i K_i`` and ``S_0 = \mathbb{E}[x_0 x_0^\top]``.

| Function | Returns |
|----------|---------|
| `stationary_nash(g)` | the feedback Nash gains, the solution of the coupled Riccati equations, by simultaneous policy iteration |
| `lq_cost(g, K, i)` | ``J_i(K)``, `Inf` if ``K`` does not stabilise the game |
| `lq_best_response(g, K, i)` | player ``i``'s optimal gain against the others' fixed gains, and its cost, from a Riccati equation |
| `lq_exploitability(g, K)` | ``\varepsilon_i = J_i(K) - J_i(\mathrm{BR}_i, K_{-i}) \ge 0``, zero for every player exactly at a Nash equilibrium, the sum is NashConv |
| `lq_policy_gradient(g, K, i)` | ``\partial J_i / \partial K_i``, zero for every player at a Nash equilibrium |
| `gradient_play_stability(g, K)` | eigenvalues of the gradient-play Jacobian, largest stable step |
| `fit_linear_gains(agents, X)` | the linear gains that best describe learned actors on the states `X`, and the fraction of output variance explained |
| `lq_env(g)` | a [`MADDPGEnv`](environments.md) for the game |

`stationary_nash`, `lq_cost`, `lq_policy_gradient` and `gradient_play_stability` also take the guidance arguments `ρ`, `Kg` and `penalty` of the guided game below. `StationaryLQGame(A, B, Q, R, starts)` builds a game with any number of players.

## Checking the equilibrium

```julia
using DifferentialGamesMARL

g  = li2026_lq()
Ks = stationary_nash(g)                   # [[0.8138 0.0563], [0.2373 0.0231]]
lq_exploitability(g, Ks)                  # [2.2e-16, 4.4e-16]: no player gains by deviating
lq_cost(g, Ks, 1), lq_cost(g, Ks, 2)      # (1.2054, 1.0860)

K = [Ks[1] .+ [0.05 0.0], Ks[2]]
lq_exploitability(g, K)                   # [2.9e-4, 3.6e-5]: both players now have a better reply
```

## Scoring a learned policy

A learned actor is a network, not a gain. `fit_linear_gains` finds the gain that best describes it on fixed probe states, by least squares through the origin, and reports ``r^2``, the fraction of the actor's output variance the fit explains. `lq_probe_states(g)` gives the probe states: the start states plus 510 Gaussian draws with the state's second moment under the Nash gains and the process noise, the same every call. The exploitability of ``\hat K`` describes the actor only when ``r^2`` is close to 1: an actor that saturates, or carries a constant offset, can give a negative ``r^2``.

```julia
using Random

env = lq_env(g; noise = 0.05, rng = MersenneTwister(1001))
Random.seed!(1)
agents, _, _, evals = train!(MADDPGSolver(; episodes = 1200, γ = 0.99, track_best = false), env;
                             rng = Random.default_rng(), verbose = false)
K̂, r2 = fit_linear_gains(agents, lq_probe_states(g))
lq_exploitability(g, K̂)
```

`fit_linear_gains` works for MAPPO agents too: calling a MAPPO policy on a state returns its mean. The [guided policy search tutorial](../tutorials/marl_gps.md) runs MADDPG, guided MADDPG and MAPPO on this game.

## The environment

`lq_env(g; N = 50, noise = 0.05)` steps the game as the discrete map it is, starts every episode at one of the start states, lets every agent observe the full state and adds process noise ``\mathcal{N}(0, \text{noise}^2)`` after each step, which keeps the state excited once a policy has driven it near zero. `noise = 0` gives a deterministic environment.

Player ``i`` receives ``-\tfrac12 (x^\top Q_i x + u_i^\top R_i u_i)`` at the post-step state ``x``, DifferentialGamesBase's LQ cost convention. Without noise, over a long horizon, an episode's return under ``u = -Kx`` is ``-\tfrac12 (x_0^\top P_i x_0 - x_0^\top Q_i x_0)``: the reward and `lq_cost` differ by a factor and a policy-independent constant, so they have the same Nash gains.

## The guided game

In the analysis of [Li2026](@cite), guidance adds ``\rho\, (u_i - \check u_i)^\top W_i (u_i - \check u_i)`` to player ``i``'s stage cost, with ``\check u_i = -K_{g,i} x``. `penalty = :R` takes ``W_i = R_i``, the R-weighted form of their eq. 13, `penalty = :identity` takes ``W_i = I``. The guided game is still LQ, so `stationary_nash(g; ρ, Kg)` solves it exactly: a guide at the Nash gains leaves them the equilibrium, any other guide moves it, further for larger ``\rho``. The learners implement guidance differently, as a penalty ``\rho \cdot \operatorname{mean} \lVert \mu_i(o_i) - \check u_i \rVert^2`` on the actor loss, so the guided game describes the idea, not their exact objective.

```julia
stationary_nash(g; ρ = 1.0, Kg = Ks) ≈ Ks                       # true
stationary_nash(g; ρ = 1.0, Kg = [zeros(1, 2), zeros(1, 2)])    # [[0.7472 0.0498], [0.1970 0.0197]]
```

### Stationary guidance from the replay buffer

An actor has no clock, so it can only represent a stationary policy, and the natural guide is the stationary Nash policy of a model. `stationary_guidance_builder(g)` fits ``x' = Ax + \sum_i B_i u_i`` by least squares to the most recent transitions in the replay buffer (the true dynamics are never read), solves the stationary game of the fitted model with the game's cost weights, and returns the law ``\check u_i = \operatorname{clamp}(-K_i x, -1, 1)``. It returns `nothing`, and training continues unguided, when the buffer is too short or the fitted model has no stabilising equilibrium. `MADDPGSolver` records the joint state the fit needs whenever ``\rho > 0``.

The time-varying guide of [guided policy search](gps.md) has no stationary target to offer on this game: its finite-horizon feedback Nash gains (`FNELQ`, terminal cost ``Q_i``) settle into a cycle of period 4 that stays at least 0.28 from the stationary gains, checked up to 3000 stages.

## Why gradient learners are slow on this game

Simultaneous gradient play, ``K_i \leftarrow K_i - \eta\, \partial J_i / \partial K_i``, is the idealised form of what policy-gradient learners do. Linearised at the Nash gains it converges if and only if ``\eta < \min_\mu 2 \operatorname{Re}\mu / |\mu|^2``, over the eigenvalues ``\mu`` of the Jacobian of the stacked gradients.

```julia
μ, η_max = gradient_play_stability(g, Ks)
# μ ≈ [4.39e-5 ± 0.0188i, 0.0375, 0.550], η_max ≈ 0.249
```

The complex pair is almost purely imaginary, so along it gradient play circles the equilibrium rather than approaching it. At the best step, ``\eta = \operatorname{Re}\mu / |\mu|^2 \approx 0.124``, the error along that pair shrinks by a factor of ``1 - 2.7 \times 10^{-6}`` per step: about ``3.7 \times 10^5`` exact-gradient steps per factor of ``e``. This is a property of the game's gradient dynamics, not of a particular learner.

Guidance changes the game, and with it the dynamics. In the guided game with the guide at the Nash gains (penalty `:R`), whose equilibrium is still ``K^*``, the best contraction per step of linearised gradient play, at the best single step size, becomes:

| ``\rho`` | 0 | 0.01 | 0.1 | 1 |
|----------|---|------|-----|---|
| best contraction per step | ``1 - 2.7 \times 10^{-6}`` | ``1 - 8.7 \times 10^{-5}`` | ``1 - 5.0 \times 10^{-3}`` | ``1 - 5.9 \times 10^{-2}`` |
| ``\eta_{\max}`` | 0.249 | 1.40 | 3.61 | 3.38 |

This is the guide at its best: a guide built from a fitted model sits near ``K^*``, not at it, and pulls the equilibrium towards itself.

## What the tests check

`test/test_lq_benchmark.jl` checks the theory these pages rely on, on `li2026_lq` and on random three-player games:

- the Nash gains, against an independent computation, to ``10^{-6}``
- the coupled Riccati equations hold at the computed gains
- `FNELQ`, given the stationary value as terminal cost, returns the stationary gains at every stage, so the two solvers agree
- exploitability is zero at the Nash gains, each best response to ``K^*_{-i}`` is ``K^*_i``, a perturbation makes exploitability positive, an unstable ``K`` gives `Inf`
- the closed-form cost equals the sum over a 3000-step rollout, to ``10^{-10}``
- the policy gradient matches central differences, guided and unguided
- guided equilibria: zero gradient, distance from ``K^*`` increasing in ``\rho``, `:identity` at ``\rho`` equal to `:R` at ``100 \rho`` when ``R_i = 0.01 I``
- the unguided gradient-play eigenvalues and step limit quoted above
- `fit_linear_gains` recovers exact gains with ``r^2 = 1``, and an offset lowers ``r^2``
- the environment's reward convention and the return identity above, to ``10^{-10}``
- stationary guidance fitted from noise-free transitions recovers ``K^*``

## References

[Li2026](@cite)
