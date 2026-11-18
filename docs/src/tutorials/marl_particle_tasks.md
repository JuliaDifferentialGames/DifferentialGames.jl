# Train Agents on the MADDPG Benchmark Tasks

The four multi-agent particle tasks of the MADDPG paper ([Lowe2017](@cite)) are built in `DifferentialGamesMARL.jl` as ordinary Base games. This tutorial trains MADDPG on each, scores the policies greedily on held-out starts and rolls one out. The whole script is the package's `examples/particle_tasks.jl`; [Multi-agent particle tasks](../benchmarks/particle_tasks.md) defines the tasks and lists what differs from the paper.

!!! note "Status"
    The code on this page was run against the current sources and is not executed by the documentation build (it loads `DifferentialGamesMARL.jl`, which depends on Flux). The package's CI runs `examples/particle_tasks.jl` with a 3-episode budget, so the code cannot silently break. No result of the paper is claimed: the runs below use 2,000 of the paper's 25,000 episodes and one seed.

## One task, end to end

Cooperative navigation: three agents cover three landmarks and share one cost.

```julia
using DifferentialGamesMARL, Random

rng = MersenneTwister(1)
nav = cooperative_navigation()
env = MADDPGEnv(nav.game; obs_fn = nav.obs_fn,
                reset_fn = () -> nav.sample_start(rng = rng))
```

`reset_fn` draws a fresh collision-free start every episode, so the policy is trained, and scored, over a distribution of starts rather than along one path. `obs_fn` gives each agent its own 4-dimensional state, the landmark positions and the other agents' positions, 14 numbers for three agents. Without it every agent would observe the joint state.

```julia
solver = MADDPGSolver(; episodes = 2000, eval_every = 100, n_eval_episodes = 10)
Random.seed!(1)
agents, history, agent_history, evals = train!(solver, env; rng = rng, verbose = false)
```

`evals.rewards` holds one row per evaluation point (`evals.episodes`) and one column per agent: the greedy return, without exploration noise, averaged over 10 start states drawn once before training and replayed at every evaluation. Plot it against `evals.episodes` for a learning curve; `history` includes exploration noise and is not one. With the default `track_best = true` the returned `agents` are the best-evaluated policy, `evals.final_agents` the last.

## Roll out a policy

```julia
import CommonRLInterface as RL

function rollout(agents, env, x0)
    reset_to!(env, x0)
    X = [copy(env.state)]
    while !RL.terminated(env)
        u = select_actions(agents, local_observations(env); noise_std = 0.0)
        RL.act!(env, reduce(vcat, u))
        push!(X, copy(env.state))
    end
    return reduce(hcat, X)             # one column per step, 4 rows per agent: p_x, p_y, v_x, v_y
end

X = rollout(agents, env, evals.eval_starts[1])
X[1:2, :]                              # agent 1's path
```

## The competitive tasks

The other three tasks are built and wrapped the same way. Predator-prey, with obstacles and contact-only reward:

```julia
pp = predator_prey(; obstacles = default_obstacles(), reward_mode = :sparse_team)
env = MADDPGEnv(pp.game; obs_fn = pp.obs_fn, state_projection = pp.state_projection,
                reset_fn = () -> pp.sample_start(rng = rng))
solver = MADDPGSolver(; episodes = 2000, eval_every = 100, n_eval_episodes = 10, track_best = false)
```

- `track_best = false`: in a competitive game a higher summed score is not better, one side scoring well means the other is losing, so the last policy is kept and each side's score is read separately
- `state_projection` makes the arena wall and the obstacles impassable; without it they are only a cost
- `reward_mode = :sparse_team` rewards contact only, shared by all predators; the default `:distance` shapes the reward by distance

`keep_away()` and `physical_deception()` are competitive too, so they also take `track_best = false`. They have no obstacles and no projection: their arena wall is soft, a state bound, and its exponential barrier is unbounded once a player is far outside. Uncapped, a 2,000-episode run ended with returns of order ``-10^{19}``, so cap it:

```julia
ka  = keep_away()
env = MADDPGEnv(ka.game; obs_fn = ka.obs_fn, barrier_cap = 25.0,
                reset_fn = () -> ka.sample_start(rng = rng))
```

Their information asymmetry lives in `obs_fn`: the adversaries' slot for the target landmark is zeroed.

## Results after 2,000 episodes

`examples/particle_tasks.jl`, seed 1: greedy evaluation return per player, averaged over the 10 held-out starts, before training (episode 1, still inside the 1,000-step warm-up, so no update has happened) and at the last evaluation.

| Task | Players | Episode 1 | Episode 2,000 |
|------|---------|-----------|---------------|
| cooperative navigation | 3 agents, one shared cost | −55.55, −50.50, −53.52 | −61.01, −62.18, −61.86 |
| predator-prey | 3 predators, prey | −3.16, −11.47, −8.70, −18.12 | 0.57, −0.58, −0.73, −5.38 |
| keep-away, barrier capped | 2 agents, adversary | −28.71, −35.09, −31.98 | 5.50, 11.01, −44.08 |
| physical deception, barrier capped | 2 agents, adversary | −12.94, −28.23, −31.44 | 5.08, 2.05, −17.07 |

Read the competitive rows per side. Cooperative navigation ends worse than it started on these starts: 2,000 episodes are under a tenth of the paper's 25,000, and with `track_best = true` the policy `train!` returns is the best-evaluated one, not the last. None of these numbers reproduces a result of the paper, whose metrics differ.

## Comparing with a model-based solver

Because each task is a Base game, a model-based solver can be run on the very same task, see [Multi-agent particle tasks](../benchmarks/particle_tasks.md). For `keep_away` and `physical_deception` that solves the complete-information game: the adversary's ignorance of the target exists only in the learner's observations.
