# Guide Learning with a Model

Guided policy search pulls each learned actor towards the control a model-based solution would apply, so that a learner can use a model where one exists. This tutorial runs it twice: on an infinite-horizon LQ game whose Nash equilibrium is known exactly, so the result can be scored against the equilibrium itself, and on a finite-horizon game, where the guide is the feedback Nash policy `FNELQ` computes around the current greedy rollout.

The first half is the package's `examples/gps_lq.jl`; [Guided policy search](../marl/gps.md) and [LQ games with a known answer](../marl/lq_benchmark.md) are the reference pages.

!!! note "Status"
    The code on this page was run against the current sources and is not executed by the documentation build (it loads `DifferentialGamesMARL.jl`, which depends on Flux). The package's CI runs `examples/gps_lq.jl` with a 4-episode budget, so the code cannot silently break; the results below come from one full run and are an illustration, not a comparison.

## A game with a known answer

`li2026_lq()` is the two-player LQ game of [Li2026](@cite), Appendix A. Its feedback Nash gains are computed exactly, and any pair of linear policies can be scored by its exploitability: how much each player could gain by deviating alone.

```julia
using DifferentialGamesMARL, LinearAlgebra, Random

g  = li2026_lq()
Ks = stationary_nash(g)          # K₁* = [0.8138 0.0563], K₂* = [0.2373 0.0231]
X  = lq_probe_states(g)          # fixed states on which learned actors are summarised
```

## Train with and without guidance

The same function trains plain MADDPG (`ρ = 0`) and guided MADDPG (`ρ = 1`). The guide comes from `stationary_guidance_builder(g)`: every `guide_every` episodes it fits a linear model to the replay buffer, solves the fitted model's stationary game and hands the actors its Nash policy. The true dynamics are never read.

```julia
function score_run(ρ; seed = 1)
    env = lq_env(g; noise = 0.05, rng = MersenneTwister(1000 + seed))
    solver = MADDPGSolver(; episodes = 1200, γ = 0.99, track_best = false,
                            eval_every = 25, n_eval_episodes = 2,
                            ρ = ρ, guide_every = 25,
                            guidance_builder = ρ > 0 ? stationary_guidance_builder(g) : nothing)
    Random.seed!(seed)
    agents, _, _, evals = train!(solver, env; rng = Random.default_rng(), verbose = false)
    K̂, r2 = fit_linear_gains(agents, X)
    return (gain_error = sqrt(sum(sum(abs2, K̂[i] .- Ks[i]) for i in 1:2)),
            nashconv = sum(lq_exploitability(g, K̂)), r2 = r2, guide_log = evals.guide_log)
end

maddpg = score_run(0.0)
gps    = score_run(1.0)
```

Both runs together took about 6 minutes on one core.

## Score the result

`fit_linear_gains` summarises each actor by the linear gain that best describes it on the probe states, and reports ``r^2``, the fraction of the actor's output variance the summary explains. The gain error and NashConv describe the actors only when ``r^2`` is close to 1.

| Run (seed 1) | ``\lVert \hat K - K^* \rVert`` | NashConv of ``\hat K`` | ``r^2`` per actor |
|--------------|------------------|-------------------|-------------------|
| MADDPG | 1.129 | 0.174 | −6.665, 0.093 |
| GPS, ``\rho = 1`` | 0.169 | 0.00896 | 0.909, 0.998 |
| MAPPO | 0.248 | 0.00900 | 0.917, 0.796 |

The MAPPO row is the package's `examples/mappo_lq.jl`, MAPPO with its default settings on the same game and seed, scored the same way. The guided actors are nearly linear and close to the Nash gains. The unguided MADDPG actors are not linear policies yet: a negative ``r^2`` means the summary fits worse than a constant, so 0.174 is not MADDPG's exploitability, only that of a gain that does not describe it. One seed shows what the scores look like; a claim that one learner beats another needs several seeds and a pre-set threshold.

Why guidance helps on this game is worked out in [LQ games with a known answer](../marl/lq_benchmark.md#Why-gradient-learners-are-slow-on-this-game): near the equilibrium, simultaneous gradient play circles it, contracting by a factor of ``1 - 2.7 \times 10^{-6}`` per step at best, while in the guided game with the guide at the Nash gains and ``\rho = 1`` the factor is ``1 - 5.9 \times 10^{-2}``.

`guide_log` records every rebuild of the guide, `(episode, "ok")` when a guide was built. A guided run whose log is mostly `"builder declined"` or `"failed: …"` trained unguided for most of its episodes.

## A finite-horizon game

On a finite-horizon game the guide is time-varying. `gps_builder` rolls out the current greedy policy, linearises the dynamics and quadraticises the costs around it, solves the local LQ game with `FNELQ` and returns the feedback law ``u = u^*(t) - K(t)(x - \bar x(t))``. On an LQ game the local model is exact, so the guide is the game's own feedback Nash policy, whatever the nominal.

```julia
import DifferentialGamesBase
using DifferentialGamesBaseSolvers: FNELQ

n = 4
game = DifferentialGamesBase.LQGameProblem(Matrix(0.95I(n)),
        [Matrix(1.0I(n))[:, 1:1], Matrix(1.0I(n))[:, 3:3]],
        [Matrix(1.0I(n)), Matrix(1.0I(n))], [fill(0.1, 1, 1), fill(0.1, 1, 1)],
        [Matrix(10.0I(n)), Matrix(10.0I(n))], [1.0, 0.0, -1.0, 0.0], 2.0; dt = 0.1)
env = MADDPGEnv(game; discrete_dynamics = true, cost_state = :joint, action_limit = 2.0)

agents = [Agent(n, 1, 2; hidden = 8) for _ in 1:2]          # untrained: an arbitrary nominal
gl  = build_guidance(agents, env, DeterministicLQNash(); clamp_to = (-Inf, Inf))
ref = DifferentialGamesBase.solve(game, FNELQ())
maximum(maximum(abs, gl.K[1][t] .- ref.strategy.gains[1][t]) for t in 1:20)   # 0.0
```

The package's tests check this agreement at every step, for both players. Training with it is one keyword:

```julia
solver = MADDPGSolver(; episodes = 15, warmup = 30, batch_size = 16, buffer_size = 1000,
                        eval_every = 5, hidden = 8, ρ = 0.1, guide_every = 5,
                        guidance_builder = gps_builder(DeterministicLQNash(); clamp_to = (-2.0, 2.0)))
_, _, _, evals = train!(solver, env; rng = MersenneTwister(3), verbose = false)
evals.guide_log                                             # [(6, "ok"), (11, "ok")]
```

The guide is rebuilt every `guide_every` episodes once the warm-up is over; `guidance_diagnostics(gl, states)` reports how far a batch of states lies from the nominal and how often the guide saturates.

## Limitations

- `gps_builder` fails on the built-in nonlinear tasks such as `cooperative_navigation`: their costs index the joint state, Base's `expand` passes each player its own slice (see [Conventions](../ecosystem/conventions.md)). The builder declines, and training continues unguided.
- `gps_builder` works with MADDPG only. MAPPO takes `stationary_guidance_builder` or a builder of your own (see [MAPPO](../marl/mappo.md#Guidance)).
- The guide is local: a linearisation around the current greedy rollout, meaningful near it.
