# Write the daily learning rule for a market forecasting ensemble

Six recurrent networks forecast one market signal for up to 64 stocks at 968 moments
of each trading day. Two architectures, three random seeds each. The networks are
already trained and **frozen** — you do not train them.

Every morning, yesterday's true values arrive. Your rule decides what each network
learns from them. Then the networks forecast today. This repeats day after day over a
stretch of consecutive days (its length is not given, and it changes between
evaluations), and the forecasts are scored against what really happened.

The current rule is crude: a fresh AdamW optimizer every morning, one gradient step
on the main signal only, the same step for every network. Beat it.

## What you write

```python
def init_memory(params, tools):
    """Called once before the first update. Return a dict of handles and/or small
    NumPy arrays, or {}."""

def adapt(params, memory, day, tools, key):
    """Called every morning with yesterday's data. Return (new_params, new_memory)."""
```

Your code runs in its own process with no accelerator. `params`, `memory`, gradients
and `key` are **handles** to arrays that stay on the accelerator: you cannot read or
index them, only pass them to `tools`, which return new handles. `day` and the small
results tools give back are ordinary NumPy arrays you may compute with freely.

`memory` may hold tool handles *and* small NumPy arrays of your own, which is what
makes a closed-form refit possible: accumulate your own statistics across days and
write the result back with `set_out`.

`adapt` is called **once per architecture**, and every handle has a leading axis of
size 3 — one entry per network of that architecture. So a hyperparameter may be a
single float (applied to all three) or a `[3]` array (one value per network).

The first day is forecast before any update, so `adapt` first runs on the second
morning.

## The networks

Each network has four branches. Branch *i* predicts channel *i+1*; a small linear
combiner maps the four branch outputs to channel 0, the signal you are scored on.
The channels have different horizons: roughly 60, 8, 4 and 120 timestamps for
channels 1 to 4. Architecture A is three stacked recurrent layers and a linear head,
no dropout. Architecture B is one wider recurrent layer with dense heads and dropout.

## Interface

`day` is **yesterday**, handed to you only after it was already forecast:

- `day.y` `[968, 64, 5]` — true values, all five channels.
- `day.y_mask` `[968, 64, 5]` — 1 where `day.y` is present, 0 otherwise. Channels 1
  and 2 are sums over later timestamps, so near the end of a day they would need
  values not yet released; those entries are **absent**, not zero-valued data.
- `day.weight` `[968, 64]` — each row's weight in the score, 0 for absent stocks.
- `day.pred` `[3, 968, 64, 5]` — the forecast these networks made for that day. Free.

`tools`:

- `loss_and_grad(params, day, channel_weights, row_weights, key=None) -> (losses, grads)`
  — **costs 1 pass.**
  - `losses` is a NumPy `[3, 5]` array: `losses[n, c] = 1 - weighted R²` of channel
    `c` for network `n`, i.e. `sum(r*m*(yhat-y)²) / sum(r*m*y²)`.
  - `grads` is a handle: the gradient of `sum_c channel_weights[c] * losses[:, c]`.
  - `channel_weights` is 5 finite numbers. `row_weights` is `[968, 64]`, every entry
    `>= 0` — use `day.weight` to match the score's own weighting. `day.y_mask` is
    applied for you. A channel with no energy that day is skipped: loss 0, no gradient.
  - Passing a `key` turns on dropout as in training. This affects architecture B only.
- `forward(params, day) -> [3, 968, 64, 5]` NumPy, no dropout — **costs 0.35 pass.**
- `history(k)` — the day `k` mornings before yesterday, for `k` in 1..10, or `None` if
  that day is not available yet. Costs nothing by itself; using it in
  `loss_and_grad` costs a pass as usual.
- `adamw_init(params) -> state`
- `adamw_step(params, grads, state, lr, b1=0.9, b2=0.999, wd=0.0, eps=1e-8, scale=None) -> (params, state)`
  — the step is `p <- p*(1 - lr*s*wd) - lr*s*m_hat/(sqrt(v_hat) + eps)`, where `s`
  comes from `scale`. Every hyperparameter may be a float or a `[3]` array.
- `group_scale(gru=1., heads=1., out=1., branch=(1., 1., 1., 1.)) -> scale`
  — a tree of multipliers to pass as `scale` or to `tree.mul`. A scale of 0 freezes
  that part. `branch` scales the four branches separately.
- `tree` — `add(a, b)`, `sub(a, b)`, `scale(a, s)`, `mul(a, b)`, `lerp(a, b, t)`
  (= `a + t*(b - a)`), `zeros_like(a)`, `sign(a)`, `square(a)`, `sqrt(a)`,
  `clip_by_global_norm(a, max)`, `where(cond, a, b)` with `cond` a `[3]` condition.
  `dot(a, b)` and `global_norm(a)` return NumPy `[3]` arrays; the rest return handles.
- `get_out(params) -> (w [3, 4, 1], b [3, 1])` and `set_out(params, w, b) -> params`
  — read or replace the four-to-one combiner as NumPy, for closed-form refits.
- `tools.initial_params` — the weights before the first day, read-only.

## Rules and limits

- Imports: only `numpy` and `math`.
- No files, network, threads, subprocesses, or global state between calls.
- **At most {PASS_CAP} passes per network per morning.** Replayed days and extra steps count.
- The whole window must finish within {WALL_LIMIT_S} s, your Python time included.
- `memory` may be at most 3x the size of `params`, and must keep the structure and
  shapes it had after `init_memory`.
- Return parameters made by tools, with the same structure, shapes and dtype as the
  ones you were given, all finite.
- The same inputs and `key` must give the same result. If you need randomness, seed it
  from your inputs (e.g. `np.random.default_rng(...)` seeded from day data), never the
  global `np.random`.
- Learn only from what you are given. There are no dates or day numbers anywhere, and
  handles carry none.
- At most {SOURCE_CAP} characters of source. Comments, blank lines and docstrings all
  count: the limit is on the characters you return, not on the code that runs.
- An error, a non-finite value, a changed structure or an exceeded limit fails the
  whole run and scores 0.

## How you are scored

Each morning your rule updates every network; then all six forecast the day. The
channel-0 forecasts are clipped to [-5, 5] and averaged over the six networks, and
the score is the weighted R² over every row of every day:

    R² = 1 - sum w*(y - yhat)² / sum w*y²

Let `u = (R² - R²_noadapt) / (R²_base - R²_noadapt)`, where `R²_noadapt` is never
updating and `R²_base` is the current rule. The reward is
`max(1e-6, sigmoid(4*(u - 1)))`, so the current rule scores 0.5, never updating scores
about 0.02, and a failure scores 0.

Your feedback has two parts. The reward comes from hidden test days: you see only the
score and its change from the rule yours was edited from, with a likely range. If that
range spans zero the direction is unclear, not progress. The clues come from a separate
stretch of validation days that is not part of the reward: use them to understand what
the rule does, not as a target. The stretches use different days and different sets of
networks, so a rule tuned to one stretch, to a fixed number of days, or to one network
does not carry over. Final results come from other days and other networks you never see.
