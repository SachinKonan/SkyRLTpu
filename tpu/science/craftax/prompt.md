# Improve a reinforcement-learning agent that learns a 2D survival game from pixels in 1M steps

## The task
You write the learning agent: its network, how it acts, and how it learns. The agent trains from scratch for just under
1,000,000 environment steps per training seed, then is scored. Your goal is a higher score than the parent program.
You may change anything inside the interface: architecture, losses, optimizer, schedules, replay of past experience,
auxiliary (self-supervised) losses, exploration, and how the agent uses memory.

## The game
A procedurally generated 2D open world (every training seed is a new world). Each step the agent sees one 63x63 RGB
image (a local top-down view plus a status/inventory strip; float32 values in [0, 1]) and picks one of 17 discrete
actions. There are 22 achievements, each worth +1 reward the first time it is unlocked in an episode; health changes
add small +/-0.1 rewards. The episode ends when the agent dies. Reward is sparse and some achievements require several
earlier ones first. The meaning of each action id and the order of the colour channels are randomly shuffled per
training seed, so the agent must learn them; do not hand-code game knowledge.

## Interface (one Python module, pure JAX)
```python
CONFIG = dict(num_envs=48, rollout_len=96)   # num_envs in {32, 48, 64}; rollout_len in {32, 64, 96, 128}

def init(key, num_actions, num_envs) -> (learner, carry)
    # learner: any pytree (params, optimizer state, replay buffer, target networks, statistics)
    # carry:   per-environment acting memory with leading dimension num_envs (e.g. RNN state)
def actor_view(learner) -> actor_params        # the read-only part of the learner used for acting
def act(actor_params, carry, obs, first, prev_action, prev_reward, key, progress) -> (action, carry, aux)
    # obs f32[E,63,63,3]; first bool[E] (obs starts a new episode); prev_action i32[E], prev_reward f32[E]
    # (0 when first); progress = fraction of the 1M steps done. action i32[E] in [0, 17).
    # aux: any pytree with leading [E] (e.g. log-probs, values); it is handed back to update().
def update(learner, batch, key, progress) -> (learner, metrics)
    # Called after every rollout of rollout_len steps. batch has leading [T, E]: obs, action, reward, done
    # (the episode ended after this action), first, prev_action, prev_reward, aux; plus carry0 (carry at the
    # start of the rollout), last_obs [E,...], last_first [E], last_carry (state after the rollout).
    # learner must keep the same structure/shapes/dtypes. metrics: dict of <= 32 scalars, reported back to you.
```
The harness steps the environments, runs floor(1,000,000 / (num_envs x rollout_len)) whole rollouts per training
seed (just under 1M steps), runs several training seeds in parallel (vmapped), and scores.
All four functions must be traceable by `jax.jit` and `jax.vmap` (no Python side effects, fixed shapes).

## Rules and limits
- Imports: jax, flax, optax, chex, numpy, math, functools, typing.
  No callbacks, no `lax.while_loop`/`fori_loop` (use `lax.scan`), no file/network/OS access, no private or
  double-underscore attributes, no getattr/hasattr/setattr/dir/vars/eval/exec/print, no `jax.debug`,
  `jax.config`, `jax.experimental`, `.load`/`.save`, `functools.wraps`, and no assigning to attributes of imported
  modules. Any of these scores 0. Source at most 8,500 characters (longer programs score 0: keep it compact and do not let it grow); at most 1M elements of constant
  data (compute parameters from the key).
- Learn only from this run's own experience. No pretrained weights or external data. Each training seed starts
  from scratch.
- Model-free: auxiliary prediction losses are allowed, but no planning with a learned model and no training the
  policy or value on imagined (model-generated) experience.
- One TPU v6e chip runs 8 training seeds together. Limits: training time at most 4x the baseline's (~326 s per
  seed; runs projected to exceed 1.25x that are stopped early), init + compile at most 600 s, memory must fit the
  chip (~31 GiB for all seeds). Exceeding a limit, an error, out-of-range actions, or NaN/Inf scores 0.

## Score and reward
score = {SCORE_DEFINITION}, over the episodes that end in the last 100,000 steps of training (a seed with none
scores 0), averaged over 8 training seeds (one seed varies by ~4 points). reward = clip(0.5 + (score - {BASELINE_SCORE})
/ 20, 0.01, 1) at or above {BASELINE_SCORE} and clip(0.5 + (score - {BASELINE_SCORE}) / 50, 0.01, 1) below it, where
{BASELINE_SCORE} is the seed program's average over 32 seeds. For scale, on the published metric
(episode return / 22 x 100) the seed program scores ~54, the best published model-free agent 55.5, the best
world-model agents 67-72, human experts ~65.

## The parent program
```python
{PARENT_CODE}
```

## Evaluator feedback on the parent
{PARENT_HISTORY}
{PARENT_FEEDBACK}

## Your answer
Start with one line `CHANGE: <what you change, at most 12 words>`. Then briefly say why (a few sentences), then give
the complete new module in one ```python block.
