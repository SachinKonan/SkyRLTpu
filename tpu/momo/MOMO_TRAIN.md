# MOMO-train: synchronous RL update every k steps (design note, 2026-11-27; MOMO side built on CPU, see "Built")

User decisions (2026-11-27): every model trains on its OWN MOMO groups; an update every k = 2 step-equivalents
(2 x 512 = 1,024 graded programs = 4 MOMO jobs of 8 x 32), synchronous across models; Gemma and Qwen3.5 trainers AND their
inference on the idle v5p-128 slices (egl3, bbuh, to 12-03); Inkling-2-Mini trains on Tinker (train-ink owns that path);
launch as soon as possible; start with ONE circuit block.

## Scope of the first run
- Block: one circuit block (B1-B3 trees, 3 models x 3 seeds at step 12, merged pool, same specs as v2: 28k context
  for Gemma/Qwen, priors k 10/4, 8x32 jobs, 78 jobs = 19,968 programs, pending_cap 2, no virtual loss).
- One TRAINABLE adapter per model (hardware: a tvg trainer takes ~5 v5p hosts; 3 per model would not fit): the model's
  best step-12 seed in the block. All 9 trees stay in the pool; the model's other 2 adapters are not used (v1 rotated 3).
- Data per update: for each model, the trajectory groups of ITS jobs completed since the last update (0-4 jobs x 8
  groups x 32 samples). A model with no jobs in the window does not update.

## Loop
```
pool, table as in MOMO v2; trainable adapter per model; window = 4 jobs (k = 2 step-equivalents)
repeat until 78 jobs:
    dispatch jobs as in MOMO (PUCT batch -> Thompson model) until `window` jobs dispatched since the last update
    wait for all in-flight jobs to finish (barrier); commit children + table as usual
    for each model m with >= 1 job in the window (in parallel across models):
        groups = trajectory groups of m's window jobs (tokens, logprobs, rewards; constant-reward groups dropped)
        advantages = tvg estimator (entropic adaptive beta, as the trained runs); loss = importance sampling (as tvg)
        forward_backward + optim_step on m's training client  -> save weights for sampler -> new adapter version
        publish to m's farms (TPU: trainer weight sync; Inkling: new Tinker sampler path, published for key rotation?)
    resume dispatching with the new adapters
```

## What has to be built
1. FarmExpander keeps the TrajectoryGroup that `do_group_rollout_and_filter_constant_reward` already returns (today only
   the graded children are captured). Same for Inkling: the shim must return tokens / logprobs / rewards (train-ink).
2. Per TPU model, a training client against our TPU trainer (Tinker-compatible API, TINKER_BASE_URL) on the v5p-128,
   loaded from the step-12 adapter, with the same optimizer settings as the tvg trained runs (LR per model).
3. After each update: the new adapter reaches the model's farms and MOMO's sampling client for that model switches to it
   (the tvg train+infer path does this every step; reuse it rather than the frozen-adapter ingress tar upload).
4. Runner: a barrier every `window` jobs; jobs in flight at the barrier finish first; budget accounting unchanged
   (programs), training FLOPs reported separately; checkpoint + resume include the adapter versions.
5. Inkling on Tinker: training client from the step-12 TRAINING state of the adapter's org (not the sampler-only
   path), one RL step per update with Inkling's recipe, save sampler weights; publish the new checkpoint for 5-key
   rotation (user decision) or sample it on the owner key.

## Cost / timeline (estimates)
- 19-20 updates per block. Per cycle: ~4 jobs (circuit Gemma jobs ~40-80 min incl. grading) + train (~5-15 min) +
  publish -> ~1-1.5 h per cycle -> ~20-28 h per block.
- Train time per update (tvg medians, 512 rollouts, 22.5k): Gemma ~6 min, Qwen ~17 min; +20-30% at 28k; a window has
  <= 1,024 rollouts across all models.

## Comparisons
Same block: MOMO v1 (frozen, 22.5k), MOMO v2 (frozen, 28k, faster priors), ETC A (Inkling trained 12->25), ETC B, oracle.
Differences vs v2 that are not "training": one adapter per model instead of 3, and the barrier (less asynchrony).

## Fable review (2026-11-27) -> corrections adopted
- Advantages/loss: the tvg circuit trained runs use `piecewise_valid_entropic_centered_adaptive` (rho 0.5, invalid reward
  0, TTD_REJECT_TRUNCATED=1; needs transitions[0].metrics["correctness"]); LR 4e-5 for Gemma and Qwen.
- Trainer sequence length stays 22,528 (compiled buckets 18432/22528): train_max_seq=22528 drops longer datums from the
  gradient only (log train/dropped_too_long); sampling stays at 28k. No new 28k forward-backward compile.
- Trainable adapters must load the step-12 TRAINING state with optimizer (create_training_client_from_state_with_optimizer_async,
  ensemble.py:1760), not the HF-PEFT tar. Verify the state exists (GCS) for each chosen seed first, incl. Inkling.
- Train step: reuse do_train_step_and_get_sampling_client (train.py:1405); serve via the returned sampling client
  through the trainer's own remote-only ingress (external_pool_updates), still inside a borrowing phase.
- Keep the TrajectoryGroup in FarmExpander (backends.py:121 discards it) + its builder; persist groups per job.
- Inkling: groups stay in the vis1 shim keyed by job; POST /train {jobs} -> one step -> new sampler_path (train-ink).
- A model updates only when it has >= 2 jobs (16 groups x 32 = one tvg batch); fewer carry to the next barrier
  (still on-policy: that adapter did not change). Failed/refunded jobs retry after the barrier; shorter barrier timeout.
- Checkpoint: update index + state_path + sampler_path atomically at each barrier; SAVE_EVERY=1.
- Trainer = 1 v5p-16-shaped host per model (not ~5).
- Clean control: the same code with updates skipped (one adapter, barrier, frozen).
- Build order: (1) verify/load step-12 states on a v5p trainer; (2) keep+persist groups, offline prepare_minibatch on
  one saved job; (3) per-model train hook + swap sampling client, smoke 1 job/1 update; (4) barrier, 2-job minimum,
  version checkpoints; (5) Inkling /train; (6) frozen-barrier control.

## Open questions for review
- Off-policy-ness: groups are generated by the adapter version at dispatch; with the barrier every window is on-policy.
- Small, uneven batches (a model may get 1 job = 8 groups in a window): is one optimizer step on 8 groups stable with
  the tvg LR, or should the LR / number of steps scale with the batch size?
- Does training on other models' states (most of Gemma's/Qwen's v1 work was on Inkling-written parents) hurt?

## Corrections after the review (train-faster / trainer-side Fable review, 2026-11-27)
- LR per model from the trained-run profiles: Gemma 4e-5, Qwen 1.5e-4 (supersedes "4e-5 for both"); spec
  `models.<m>.learning_rate`.
- Trainer per model: 1 host, seq_buckets 18432,22528, inference.routing=ingress, external_pool_updates=true; its own
  ingress pushes the adapter to its leased farms after save_weights_for_sampler and serves sampling, ONLY inside a
  sampling phase. save_weights_for_sampler ends the phase and waits for active == 0; begin answers 409 while updating.
  A fresh trainer ingress has no committed adapter: save for the sampler once before the first sampling.
- An adapter upload to the trainer's ingress would retire the trained adapter (max_loras == 1): never upload there.
- Trainer API session timeout 1800 s: keep the Tinker session alive between updates.
- Step-12 states with optimizer exist for all seeds (gs://sk7524-tinker-tpu-us-east5/ray-training/
  tvg-circuit-{gemma,qwen35}-train-s{N}/checkpoints/model_<id>/000012.tar.gz); the exact state_path string the
  training client takes is unconfirmed, so it is an opaque spec string.
- Inkling shim /train reply: {update, sampler_path, state_path, n_groups, n_datums, n_dropped, seconds}, idempotent per
  job_ids; a child dropped by grading infrastructure comes back as (None, None, None, "[dropped: ...]") = invalid.

## Built (2026-11-27, branch worktree-momo-scheduler; CPU tests with fakes only)
- Capture: `backends._rollout_parent` keeps the TrajectoryGroup + builder on `ParentResult.trajectory`
  (`backends.TrainGroup`; pickled without the builder, logging tags kept for prepare_minibatch). The runner writes
  `out_dir/groups/<job>.pkl` after the results check and BEFORE the commit (a write failure is a refunded job).
- Barrier (`runner.py`, spec `train: {every_jobs, min_jobs, barrier_timeout_seconds, frozen}`): after every_jobs
  DISPATCHED jobs (failed ones count) dispatch stops; all in-flight jobs finish; past barrier_timeout the rest are
  cancelled + refunded; refunded budget is re-dispatched only after the barrier. Then each trainable model with
  >= min_jobs committed jobs since its last update trains (models in parallel, `asyncio.gather`); others carry.
  No update at the barrier that ends the budget. An update failure stops the run (successful updates of other
  models are checkpointed; --resume retrains the failed model on the same jobs). Selector logic unchanged.
- `backends.TrainableFarmExpander` (kind `farm_train`): ServiceClient(trainer_url) ->
  create_training_client_from_state_with_optimizer_async(state_path) -> save_weights_and_get_sampling_client
  ONCE (before the first phase); expand() samples with the current sampling client inside a phase on the trainer's
  ingress (`IngressSession` no-upload mode: waits for a committed adapter, retries a refused first begin within
  30 min, never uploads); train() ends the phase, runs `do_train_step_and_get_sampling_client` with a Config built
  like ensemble.py (save_every=1, i_batch = 12 + update so update k saves checkpoint 12 + k), swaps the returned
  sampling client, reads state/sampler paths from its checkpoints.jsonl (out_dir/train/<m>). The ServiceClient
  lives for the run (the SDK's session heartbeat covers the 1800 s timeout). A window whose groups all have constant
  reward skips the update (nothing to learn; the jobs are consumed).
- Inkling (`HttpTinkerExpander`, `models.inkling.train_url`): /sample gets `job_id` ('<block>:<incarnation>:<job>',
  from `runner.JOB_ID`; a retried job is a new dispatch with a new id) and the newest sampler_path; train(job_ids)
  POSTs /train {adapter, job_ids, base_sampler_path, expected_update} and samples the returned sampler_path
  afterwards. The shim refuses (409) a base_sampler_path / expected_update that is not its newest version, unless the
  job set was already applied (then it returns the recorded update). Use a fresh shim store per MOMO run.
- Checkpoint: `train[m] = {update, pending (committed job ids not yet trained on), updates (per update: model,
  update, barrier, jobs, n_groups, n_datums / n_trajectories, dropped_too_long, seconds, state/sampler paths),
  state (expander train_state: version, state_path, sampler_path)}`, `barriers`, `train_frozen`. Resume restores
  the expanders (TPU: reload state_path with optimizer + save for sampler once; Inkling: sampler_path), checks the
  pending jobs' group files exist, and starts a new window. Flipping `frozen` or dropping a trained model refuses.
- Accounting: jobs.jsonl rows of trainable models carry `update` (the adapter version that sampled the job);
  `updates.jsonl` one row per update (kept out of jobs.jsonl so the resume trim by jobs_done stays exact);
  summary.json `barriers`, `updates`, `train_frozen`. Budget stays graded programs.
- Control: `train.frozen: true` or `--frozen-control` = the same barriers and sampling path, every update skipped
  (no groups written).

### Deviations / not done
- TPU `n_datums` comes from a prepare_minibatch pass before the train step (KL pass off), since
  do_train_step_and_get_sampling_client does not return it; the step itself runs prepare_minibatch again.
- Untested against hardware: the real training client (state_path format, @scope outside the train loop,
  save_checkpoint_async naming in a fresh model id), the trainer ingress /status shape assumed equal to the frozen
  ingress's (`committed` / `committed_adapters`, `borrowing.phase`), and the pickled TrajectoryGroup size (likely
  tens of MB per job; ~78 files per block).
- farm_train models still need a `client_env` (rollout settings + the process-wide grading routing); with no frozen
  ingress runners, it must come from the trainer run's client env or a hand-written one.

## Fable review of the build -> fixes (2026-11-27)
1. Lost Inkling /train reply: each update first checkpoints a train intent (job ids, expected update index, base
   state) and the checkpoint after the update clears it. HttpTinkerExpander retries /train IN PLACE with the same
   job ids on transport errors / 5xx / 429 (up to 30 min) and sends `base_sampler_path` + `expected_update`, so the
   shim can refuse a mismatch (a 409, or any other 4xx, is fatal, not retried). A run stopped inside an update (any
   model) replays the intent on --resume BEFORE any dispatch, with the same job ids (TPU: retrains from the base state).
2. Each model's update is checkpointed as soon as it finishes (not after the whole barrier).
3. Job ids are unique across hard kills: external ids '<block>:<incarnation>:<job>'; the incarnation is +1 on every
   resume and written to the checkpoint at run start, before any id is handed out. Pending lists, group files
   (groups/<block>_<inc>_<job>.pkl), /sample job_id and /train job_ids all use the external id.
4. Skipped updates: TPU counts the datums prepare_minibatch would train on first; 0 datums (REJECT_TRUNCATED,
   train_max_seq, constant groups) or a ValueError from the estimator -> `skipped` (logged, jobs dropped, adapter and
   update index kept). An Inkling reply with 0 groups is skipped the same way.
5. A failed first save_weights_for_sampler no longer opens a second training client on the retry (lock held, the
   existing client reused).
7. /sample sends job_id only for trainable Inkling adapters: v1/v2 payloads are byte-identical to before.
Nits: a barrier-timeout cancel is refunded without backoff / failure streak / max_failures (counted in
`barrier_cancelled`); a farm_train client env must have TTD_REJECT_TRUNCATED, TTD_ADV_ESTIMATOR,
TTD_ADV_PIECEWISE_RHO and TTD_SAMPLING_PROGRESS_TIMEOUT >= 3600 (or < 0 = no stuck detection), else SpecError at
validation / build; spec adv_estimator must equal TTD_ADV_ESTIMATOR (default from it); per-model trainer keys
(LEARNING_RATE, LORA_RANK, KL_PENALTY_COEF, LOSS_FN, SAVE_EVERY, TTD_TRAIN_MAX_SEQ, TTD_ADV_ESTIMATOR(_BETA)) no
longer have to agree across models (MOMO passes them per model; a LEARNING_RATE different from the spec is warned);
group pickles are written / read in a thread; updates.jsonl is rewritten from the checkpoint on --resume (extra rows
-> updates.orphaned.jsonl).

6 (not changed): the update is one monolithic train_step (all of a model's window datums in one forward_backward,
then one optim_step), not the tvg pipelined forward_backward per group. Checked in the snapshot's
skyrl/backends/tunix_backend.py: the loss is token-mean per sequence, SUMMED over sequences ("Sum (not mean)"), and
optim_step divides the accumulated gradient by `accum_count` (the accumulated example count). So the gradient is the
mean over all rows of the step however many forward_backward calls carry them: monolithic vs pipelined gives the
same mean, and a 2-job update has the same expected step size as a 4-job one, with ~sqrt(2) more noise. The hardware
smoke must still compare a 2-job and a 4-job update (grad norm, step time, train_max_seq drops).

## Trainer loss mid-run (user decision 2026-11-27, relayed by train-faster)
The TPU trainer uploads its DB (`gs://.../ray-training/<run>/tinker-backup.db`) every ~60 s, so a checkpoint is not
restorable for ~1-2 min after its save. No trainer-side hook: after each TPU update MOMO waits (spec
`models.<m>.backup_db`, required for farm_train; `writeback_timeout` default 240 s) for two generation changes of that
object after the save (the first upload may have copied the DB before the save; the next one cannot), and only then
returns from train(), so MOMO's checkpoint never names a state the backup lacks. On timeout it warns and goes on.
Restart fallback (by hand): restart the trainer from its backup, then `--resume` MOMO; if MOMO's newest state_path is
missing from the restored DB (only after a writeback timeout), point the model's checkpointed state_path at the newest
state saved before the last DB upload whose `checkpoints/<model>/<N>.tar.gz` exists in GCS (at worst one update lost).

## MOMO-train v2: per-model streaming updates (user redesign 2026-11-28; replaces the global barrier)
Why: the synchronous barrier made every model wait for the slowest update (Gemma/Qwen whole-batch fb on one v5p host
~5 s/datum: 45-90 min per update; Inkling on Tinker ~7 min), and it drained every in-flight job before each update.
Rules (user decisions):
- Each trainable model updates after K = 4 of ITS OWN committed jobs that its CURRENT version sampled. No global
  barrier: other models never wait.
- Gradients STREAM: each parent's 32-child group is sent to the trainer (prepare_minibatch on that group alone +
  forward_backward) the moment it is graded, as the tvg ensemble v2 dataflow does; constant-reward groups skipped.
  The update is then optim_step + save + publish. Inkling streams the same way inside train-ink's shim.
- While a model updates, its queued jobs are HELD (they would sample the old version). When the new weights are ready
  to publish, every job of that model still in flight (generating OR grading, grades already dispatched included) is
  CANCELLED: budget refunded, parent locks released, not a failure, nothing recorded in the selector; the loop
  re-selects (possibly another model). Then the new adapter is committed and the held jobs start on it.
- No async RL: a job sampled by an older version (it finished during the update window) is committed for the search
  but never trained on (`stale_jobs`). Groups a cancelled job streamed before the cut stay in the gradient (on-policy
  data; counted per update) although the job's programs never enter the pool (user: fine).
Sequence per update (TPU): cut streaming -> optim_step (waits for the queued fbs) -> hooks.before_publish (runner
cancels the model's in-flight jobs; train-faster's cancel_inflight_on_commit makes the trainer ingress + farms abort
their work so the commit's drain is immediate) -> save_weights_for_sampler (commit v+1) -> swap -> hooks.after_publish
(held jobs start) -> trainer-DB GCS writeback wait -> checkpoint + updates.jsonl row.
Resume: each streamed group is pickled under <out>/train/<model>/stream/v<version>/ right before its fb is enqueued
(one uncancellable unit; a publish clears the new version's dir); a restarted MOMO reloads the version's state and re-streams those files (exact
accumulator); a train intent (job ids) replays an interrupted update before any dispatch.
While a model updates it stays selectable until it holds a full slate (its slots) of queued jobs; then the other
models take the picks. An update has a watchdog (train.update_timeout_seconds, default 7200): past it the run stops.
Spec: train = {"every_jobs": K, "frozen": bool, "update_timeout_seconds": s}; min_jobs / barrier_timeout_seconds are refused. Barrier-era
checkpoints are not resumable.
Expected latency per update, if the trainer keeps up with streaming: Gemma/Qwen ~2-4 min (last group's fb ~2-3 min
+ optim ~1 s + save/commit ~0.5-1 min), Inkling ~1-2 min; the GCS writeback wait (~1-2 min) runs after the publish.

## MOMO-train v3 (user decisions 2026-11-28; supersedes the hold rules of v2 above)
- While a model TRAINS it keeps sampling its old weights (no hold). Jobs that commit before the publish are
  search-only (`stale_jobs`, jobs.jsonl `trained: false`); they never train a version.
- When the new weights are ready (hooks.before_publish) the model is held for the short publish: its queued jobs
  wait, its still-running jobs are cancelled (refunded, parent locks released, not failures), the adapter is
  committed (trainers run cancel_inflight_on_commit, so the commit's drain is immediate), then the hold lifts and
  v+1 jobs count toward the next update.
- An interrupted update replays in the background on --resume; the replaying model is held and not offered to the
  selector until it publishes (its jobs would only wait in the trainer's re-stream); the others dispatch.
- Fair dispatch: the selector picks among all available models; a job for a busy model waits in its queue (up to
  max_waiting_per_model); when the picked model's queue is full, dispatch WAITS for it (runner.blocked) instead of
  giving the job to a faster model, so job shares and update counts follow the selector, not model speed. A held
  model (replay / publish) is skipped and a pick waiting on it lapses. A hung model is bounded by job_timeout.
- Known: a job in flight at the cut may already have streamed some groups into the gradient and then commit as
  stale or be cancelled (on-policy data; user: fine). Inkling still trains faster on Tinker: report update counts.

## MOMO-train v6 (user-approved design 2026-11-29; spec `train.mode: "v6"`; v3/v5 stay as the legacy mode)
Async: training never blocks generation; no global pause, no hold, no refund at a publish.
- Dispatch = the v2 rule (c6729534): the selector picks among the HEALTHY models (not slot-aware), the job goes on
  that model's queue, and nothing is dispatched while ANY healthy model's queue holds >= max_waiting_per_model jobs.
  Job shares follow the selector, never model speed. No blocked pick / max_block_seconds / pause_on_update (the spec
  refuses those keys, and every_jobs / frozen, in v6). Selector, PUCT, pending_cap unchanged.
- One update loop per trainable model (`runner._maybe_update`, triggered by commits, by the expander's notify and at
  each update's end): an update starts when the model is READY, none runs for it and budget is left
  (remaining >= children); models update concurrently; dispatch never waits.
- On-prem TPU model (`TrainableFarmExpander`, `streams_groups`):
  - each graded parent group of the CURRENT version with reward spread enters a max-heap keyed
    (best valid child value - parent value, reward spread); a group with no valid child (or no parent value) has the
    lowest gain; constant groups are skipped; groups of an older version, or graded after the cut, are stale;
  - a feeder keeps <= `inflight_fb` (default 2) fbs in flight, always popping the best group: prepare_minibatch ->
    pickle to `train/<m>/stream/v<version>/<ext>_<index>.pkl` -> enqueue fb -> retrieve it in a background task;
    feeding stops at trained + in flight = G (`groups_per_update`, default 16); READY once G fbs have completed;
  - train(): cut -> wait for in-flight fbs -> optim_step (constant LR) -> KILL: every parent of the model with a
    sample_async call in flight is cancelled; a parent that calls sample_async later on the old version (e.g. between
    phase 1 and phase 2) is killed at that call (a thin client proxy, `_GenTracker`, counts calls and refuses
    old-version ones) -> wait for the killed rollouts to unwind (<= 120 s) -> save state + sampler (commits v+1) -> swap, version
    + 1, the queue's old-version groups dropped (`stale_dropped`) -> killed parents restart from scratch inside their
    jobs on the new client -> the trainer-ingress session rechecks its phase at once (the save ended it) ->
    after_publish -> writeback wait. Parents already grading are untouched: they finish, their children reach the pool,
    their groups are stale. A killed restart is an internal retry: an external cancellation (job timeout, SIGTERM,
    sibling failure) still propagates. A job is never refunded or superseded at a publish (`_supersede` never runs).
  - an fb failure (enqueue / retrieve) makes the model READY with an error; its train() raises: the run stops.
- Inkling (`HttpTinkerExpander`, the shim trains): READY when the committed current-version Inkling jobs hold >= G
  parent groups with reward spread (MOMO side: children values not all equal, None counting as one value); train()
  sends those jobs' ids to /train as before. No kill / cancel: Inkling jobs in flight at its publish finish on the
  old sampler and are search-only (stale jobs; the shim marks their groups stale).
- Ledger (updates.jsonl + checkpoint) per update: model, update, n_groups, n_datums, groups (TPU: trained group ids)
  or jobs (Inkling: job ids), seconds, optim / kill / save / publish seconds (TPU), killed_generations,
  killed_generation_seconds, stale_dropped (TPU: queue leftovers; Inkling: jobs committed stale during the update),
  stale_groups, queue_max, ended_unix. summary.json `train_stats[m]`: graded / trained groups, trained fraction,
  stale groups (TPU) or stale jobs (Inkling), killed generations + seconds, queue max, update intervals, job share.
- Checkpoint / resume: `train_mode` is checkpointed (a v3 checkpoint does not resume as v6 and vice versa). TPU: no
  train intent; --resume restores the last published state (restore_train_state + _open: reload with optimizer,
  save for the sampler once) and re-streams the version's persisted groups, which count toward G. A crash inside an
  update therefore re-makes it from the same base state on the same groups (equivalent to the legacy replay);
  groups queued but never fed are lost. Inkling keeps the legacy train intent + replay, without the hold.
- Not available in v6: the frozen control (`train.frozen`, `--frozen-control`): the v6 control is a run with no
  train block (same v2 dispatch).
- Tests: tests/tpu_momo/test_train_v6.py (fakes with separate generation and grading phases), test_cli.py (v6 keys,
  dry run), test_ingress.py (phase recheck).


## MOMO v7-train (2026-12-04): every adapter trains, on its own groups

User decision 2026-12-04 ("option B"). Spec: `selection.rule tree_adapter_ts` + `"train": {"mode": "v7"}`. The
selector, the tree schedule, the budget and the capacity rules are MOMO v7's, unchanged; v7-gen and v6-train specs
behave exactly as before (pinned by digests in tests/tpu_momo/test_v7_train.py). Code: runner docstring "MOMO
v7-train", `backends.AdapterTrainExpander`, `runner.AdapterSetExpander`, `ingress.IngressSession.replace`,
`cli` (module docstring), `v7train_spec.py` (template from a v7-gen + a v6 spec).

| | v6-train | v7-train |
|---|---|---|
| training unit | one adapter per model | every adapter of the model (the block's 3 seeds) |
| TPU trainer | one trainer pair per model, one LoRA | the same pair holds K = 3 LoRAs (multi-adapter trainer, `nextgen/multilora-trainer`), `TUNIX_SAMPLER_PUBLISH=export` |
| start state | the trainer's own state_path | each seed's step-12 state, registered with `POST /api/v1/import_checkpoint` |
| data of an update | the model's groups | the adapter's OWN parent groups (the parents whose draw picked it), from COMMITTED jobs only |
| trigger | 16 trained groups of the model | `train.update_groups` (16; try 8) trained groups of that adapter |
| concurrency | models update concurrently | adapters update concurrently; optim_step and save + export of one model's adapters are serialized on its trainer |
| publish | trainer pushes to its own ingress | MOMO fetches `.../checkpoints/<id>/peft` and uploads the tar to THAT adapter's frozen ingress (the MOMO-gen one) |
| sampling | trainer's ingress | the adapter's frozen ingress, lora name `frozen-<sha16>` of the current version's tar |
| Inkling | one shim, one adapter | `/sample` and `/train` name the adapter; one sampler path per adapter |

Rules that needed a decision:
- **A draw during an update.** The selector never looks at training. A drawn batch samples the adapter's CURRENT
  published version and never waits for training (forward_backwards, optim_step). The only wait is the swap: from the
  start of that adapter's drain until its ingress serves the new tar, parents that have not started generating wait
  and then start on the new version; parents generating at the swap finish on the old version within
  `drain_timeout_seconds` (their groups are search-only) or are killed and restarted on the new one. Inkling has no
  swap window: in-flight batches finish on the old sampler (search-only), later ones use the new one.
- **Off-policy accounting.** jobs.jsonl `versions[i]` = the adapter version that generated parent i's group (None for
  a frozen adapter). A TPU update trains only groups generated by the version it replaces (older ones are dropped as
  stale and counted in `stale_groups`); updates.jsonl rows carry model, adapter, update, version, n_groups, n_datums,
  seconds, and for TPU the group ids `<batch id>_<index in the batch>`.
- **Committed groups only.** A v7 job commits when its slowest batch is back. A TPU unit keeps a batch's graded groups
  until the job commits (`commit_job`), so a job lost at a stop never reaches the gradient. The Inkling shim streams
  at grading time (its design); MOMO only counts committed batches toward the trigger and sends only those ids.
- **Serialization.** Trainer steps (optim_step; save + export + download) of one model's adapters take one lock. The
  drain of an adapter's own generations and its ingress upload are outside it (they do not touch the trainer), so a
  30 min drain of one adapter does not hold back the others' updates.
- **Interrupted publish.** The ingress retires the old adapter name at an upload, so "re-sample version v after a
  crash" is impossible once v+1 was uploaded. Each unit journals the publish (train/<model>/<adapter>/publish.json)
  before the upload; a restart whose checkpoint is one version behind adopts the journalled update if the ingress
  serves it, else re-makes the update from the persisted groups (v6 behaviour).
- **Swap time.** Not measured on hardware. v6 updates through the trainer's ingress took 55 to 100 s for save + commit
  (results/*/updates.jsonl `save_seconds`); v7-train adds the tar download and the upload (rank-32 27B adapter about
  0.8 GiB). updates.jsonl records `export_seconds`, `upload_seconds`, `save_seconds`, `drain_seconds`.

Checkpoint (`train`, keyed by adapter name): update count, unit state (version, state_path, sampler_path, peft_tar,
lora_name, import source), pending batches + spread and the train intent (Inkling; replayed with the same batch ids),
`train_mode: v7`. TPU units re-stream their version's persisted groups (train/<model>/<adapter>/stream/v<N>/).
A v7-train checkpoint cannot be resumed without its train block.
