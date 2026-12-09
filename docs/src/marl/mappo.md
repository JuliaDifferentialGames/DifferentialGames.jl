# MAPPO

`MAPPOSolver` configures multi-agent proximal policy optimisation ([Yu2022](@cite)) for general-sum games: each agent has a Gaussian policy on its own observation and a centralised critic on the joint observation that predicts the agent's own return. Agents share neither a critic nor an advantage, so the same learner runs on cooperative and competitive games. It takes the same environments and `train!` call as [MADDPG](maddpg.md).

## Usage

```julia
using DifferentialGamesMARL, Random

g   = li2026_lq()
env = lq_env(g; noise = 0.05, rng = MersenneTwister(1001))

solver = MAPPOSolver(; episodes = 1200, eval_every = 25, n_eval_episodes = 2)
Random.seed!(1)
agents, history, agent_history, evals = train!(solver, env; rng = Random.default_rng(), verbose = false)

K̂, r2 = fit_linear_gains(agents, lq_probe_states(g))    # a policy called on a state returns its mean
lq_exploitability(g, K̂)
```

This is `examples/mappo_lq.jl` of the package; training took 30 to 45 s on one core. See [LQ games with a known answer](lq_benchmark.md) for the scoring.

## Policy, critic and update

- policy: ``\mathcal{N}(\mu_i(o_i), \operatorname{diag}(\sigma_i)^2)``, ``\mu_i`` the MADDPG actor network (tanh output), ``\log \sigma_i`` a learned vector that does not depend on the state, started at 0
- critic: agent ``i``'s own discounted return from the joint observation
- actions are sampled unclipped, the environment clips them to ``[-1, 1]``, the log-probability is that of the unclipped sample
- one update every `episodes_per_collect` episodes of on-policy data: GAE(λ) advantages per agent from its own rewards and critic ([Schulman2016](@cite)), the clipped surrogate objective with an entropy bonus ([Schulman2017](@cite)), a clipped value loss, `epochs` passes over the batch in shuffled minibatches, gradients clipped to a global norm
- an episode that stops at the horizon is cut by a time limit, not terminated, so its last state is bootstrapped with the critic
- greedy evaluation uses the policy mean, and so does `fit_linear_gains`

## Hyperparameters

The defaults are the MAPPO settings of the MA-GPS authors' code ([Li2026](@cite)), except the networks: two hidden layers of 64, as MADDPG, so the two learners are compared at equal size (theirs are three layers of 512).

| Field | Default | Meaning |
|-------|---------|---------|
| `episodes` | `25_000` | training episodes |
| `episodes_per_collect` | `16` | episodes of on-policy data per update |
| `epochs`, `minibatch_size` | `10`, `2048` | passes over each batch, minibatch size |
| `γ`, `λ` | `0.99`, `0.99` | discount, GAE parameter |
| `clip` | `0.2` | ratio clip, also the value clip |
| `ent_coef`, `vf_coef` | `0.005`, `0.25` | entropy bonus, critic-loss scale (the critic has its own optimiser) |
| `lr_actor`, `lr_critic`, `hidden` | `1e-4`, `1e-4`, `64` | Adam learning rates, hidden width |
| `max_grad_norm` | `0.5` | global-norm gradient clip, 0 disables |
| `log_std_init` | `0.0` | initial ``\log \sigma`` |
| `norm_adv`, `value_clip`, `rew_norm` | `true`, `true`, `true` | advantages normalised per minibatch, value clipping, returns scaled by a running standard deviation |
| `eval_every`, `n_eval_episodes` | `50`, `1` | greedy evaluation cadence, number of held-out starts |
| `checkpoint_every`, `checkpoint_dir` | `0`, `""` | serialise agents every N episodes (`.jls`) |
| `ρ`, `guidance_builder`, `guide_every`, `buffer_size` | `0.0`, `nothing`, `50`, `100_000` | guidance, below |

Two deliberate departures from the authors' MAPPO:

1. one critic per agent on its own return, where theirs is one critic on the summed cost of all agents, which turns a general-sum game into a team problem
2. the critic is trained, where in their public code its optimiser is never stepped

## Guidance

With `ρ > 0` and a `guidance_builder`, the actor loss gains ``\rho \cdot \operatorname{mean} \lVert \mu_i(o_i) - \check u_i \rVert^2``, a behaviour-cloning term on the policy mean, as in the authors' MA-GPS code. MAPPO discards its data after every update, so it keeps a replay buffer for the builder alone (`buffer_size`), and calls the builder every `guide_every` episodes as `guidance_builder(agents, env, buffer)`, always with three arguments. [`stationary_guidance_builder`](lq_benchmark.md#Stationary-guidance-from-the-replay-buffer) has that form. `gps_builder` does not work with MAPPO: it takes two arguments, and the nominal rollout behind it (`select_actions`) is defined for MADDPG agents only, so every rebuild is logged as failed or declined in `evals.guide_log` and training runs unguided. `ρ = 0` never builds guidance.

## Return values of `train!`

As MADDPG's: `(agents, history, agent_history, evals)`, with `evals` a named tuple of `episodes`, `rewards` (greedy evaluations, per agent), `wall`, `eval_starts`, `guide_log` and `wall_total`. There is no `track_best`: MAPPO returns the last policy.

## References

[Yu2022](@cite), [Schulman2017](@cite), [Schulman2016](@cite), [Li2026](@cite)
