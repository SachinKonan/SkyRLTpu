You are improving a neural-activity forecasting program for ZAPBench.

## Task
A larval zebrafish's whole brain was recorded: 71,721 neurons, one activity value per neuron per frame.
Given the last 4 frames of activity, predict the next 32 frames for every neuron.
The score is the mean absolute error (MAE) of the 32ND future frame only (32 steps ahead), over all neurons and
held-out windows, with the 8 stimulus conditions weighted equally. LOWER IS BETTER. This is the benchmark's standard
"32 steps ahead" number. Frames 1-31 of your output are reported but do not count towards the score, so spend the
model's capacity on frame 32.
Reference (frame-32 MAE on the held-out windows): repeat the last frame 0.0354; the starting program about {BASELINE_SCORE}.

## Contract
Write ONE Python file that defines:

    def forecast(X_train, predict_inputs, X_train_condition_lengths=None, random_state=None, time_budget_s=None, **kwargs) -> Y_pred

- X_train: float32 array (T, 71721), T about 3,650 frames. It is 8 stimulus conditions concatenated in time;
  X_train_condition_lengths gives the number of frames of each. Training windows must not cross a condition boundary.
- predict_inputs: float32 array (n, 4, 71721), n about 830 context windows.
- Return Y_pred: float32 array (n, 32, 71721), finite everywhere. Row i must be computed from predict_inputs[i] and the
  trained model only. Do not use other rows of predict_inputs to predict row i, and do not train on predict_inputs.
  (Programs are re-checked with windows predicted in isolation; a program whose score depends on other rows is
  disqualified.)
- forecast() must build its model, train it from scratch on X_train, and predict, all inside the call.
- Use random_state for all randomness.
- Optionally set a module-level dict LAST_INFO with up to 32 small diagnostics (epochs, steps, final validation error).

## Environment and limits
- One TPU v6e chip (about 30 GB device memory), JAX 0.4.38, optax, flax, chex and numpy. No PyTorch, no GPU.
- Imports: jax, flax, optax, chex, numpy, math, functools, typing, time, itertools, collections, dataclasses.
  No file, network, process or interpreter access (no open, os, sys, getattr, pickle, callbacks); only the
  arguments are your data. No double-underscore or private attributes, no global/nonlocal statements, and no
  assigning to attributes of imported modules. Any of these scores 0.
- Source at most 16,000 characters (longer programs score 0: keep it compact and do not let it grow).
- Total wall-clock limit: time_budget_s (1200 seconds) for the WHOLE call: compiling, training and predicting.
  A call that runs past the limit scores as a failure. Leave a margin and check the clock (time.time()).
- JAX compile time counts. Pass large arrays (X_train, batches) to jitted functions as ARGUMENTS.
  Never capture X_train or any large array inside a jitted function as a closure constant: it makes compilation take
  minutes.
- Keep X_train on the device once (jnp.asarray) and index it inside jitted steps.
- Predict in small chunks of windows (8 at a time works) to stay within device memory.

## What tends to matter
- The model is shared across neurons (each neuron is a training example), so per-neuron identity or embeddings can help.
- More training passes help up to a point; larger models are slower per pass and can lose within the time limit.

## Parent program
{PARENT_HISTORY}

```python
{PARENT_CODE}
```

{PARENT_FEEDBACK}

## Your job
Write an improved version of the parent program that gets a lower frame-32 MAE within the limits.
Reply with the COMPLETE new program in a single ```python code block and nothing after it.
