# MOMO runner (arm E) — design note

Method (proposal v8, rq4-local/rebut/analysis/design_forest/main_v8.tex §MOMO): merge a block's 9 step-12 trees into
one PUCT pool; asynchronous jobs of 8 parents x 32 children; parents by the sampler's PUCT score (deterministic, no
virtual loss), at most `pending_cap` (2) in-flight jobs per state, at most one parent per lineage within a job; model by
Thompson sampling over a model x writer table with a home prior (select.TableSelector), adapters round-robin within the
model; budget = 39 steps x 512 programs per block, charged at dispatch, failed jobs refunded.

## Map to existing code (deployed tvg snapshot: rq4-local/tvg/momo/src-snapshot/pkg)

| MOMO step | reused | new |
|---|---|---|
| load trees | snapshot format of `ttt_discover.tinker_utils.sampler.PUCTSampler._save` (states, initial_states, puct_n, puct_m, puct_T) | `pool.Pool.from_trees`: union of states, n summed, m max, T summed; writer = `state.origin` (set by the ensemble's member_tag: 'gemma' / 'qwen' / 'muse'), else the tree owner |
| select parents | PUCTSampler.sample_states score, rank prior, scale, full-lineage blocking, visits +1 per rollout (32 per group) as update_states/record_failed_rollout — reimplemented on dicts; elite: 1 per 8-parent job (the TPU arms use 2 per 16; Inkling-2-Mini runs used 0) | per-state job cap (`pending_cap`, 2 in the block specs; no virtual loss in the score since 2026-11-26), `reserve` / `release` |
| choose model + adapter | — | `select.TableSelector`: Thompson over (model, writer) cells, home prior p_m / rho·p_m (strength 20 / 8), one draw per writer, adapters round-robin; `rule: uniform` = control arm |
| sample | `ttt_discover.rl.ensemble.DirectBaseSamplingClient` (remote-only ingress `/v1/completions`, thinking budget audit); the sampling phase of `borrowing_phase.sampling_phase` (begin / heartbeat / end), as `borrowing_phase.install` wraps every frozen-client sampling step | `ingress.IngressSession` (one refcounted phase per adapter ingress), `backends.FarmExpander` |
| rollout + parse + grade | `ttt_discover.rl.train.do_group_rollout_and_filter_constant_reward` (per-model two-phase completers: Gemma / Muse / Qwen), `SingleProblemDataset._make_env_group_builder`, env.step (answer-only code parsing via TTD_ANSWER_ONLY_CODE / TTD_ANSWER_MODEL_FAMILY, grading transport incl. open grading), `state_from_dict` | `backends.CaptureSampler` (env writes children to it instead of a PUCT sampler); `backends.gather_or_cancel` (a job's 8 groups; one failure cancels the rest) |
| commit | PUCTSampler.update_states semantics: m = max child, n += 1 for parent + listed ancestors, T += 1, top-k (2) children per parent, dedup by code, buffer trim by value | `Pool.check_results` (before any mutation), `Pool.commit` (+ writer/tree tags on new states) |
| Inkling | train-ink's HTTP shim (`inkling_sample.py serve`) | `backends.HttpTinkerExpander` |
| run / resume | — | `runner.MomoRunner`: dispatcher + one worker per model slot, per-model queues, job timeout, per-model failure backoff, checkpoint (pool + records + counters + selector RNG) every N jobs and on every exit, `resume` |

## Launch layout (built: Option A)

One ingress per (model, adapter): `local_notrain --driver ingress --adapter-tar T` per adapter (6 for a circuit
block), each its own small Ray controller, farm target and run id; `python -m tpu.momo.cli SPEC` on the same host
reads each runner's `ingress-ready.json` (url, instance, pid, lora name, sha256) and one `ingress-client-env.json` per
model.

## Launch layout, Option B (built 2026-12-05, branch momo-multilora): one MODEL-level ingress per (block, model)

`local_notrain --driver ingress --adapter-tars A B C` (its `inference.max_loras` = 3) commits all three adapters,
leases only farms that advertise `max_loras >= 3` (farm profile key `inference.max_loras`, default 1), publishes ALL
three on every farm it leases and serves a farm only once all of them are attested there; requests name their adapter
and the ingress's scheduler balances groups over its farms. Spec: `models.<m>.ingress: "model"` plus
`ingress_ready` / `ingress_url` on the model, no ingress key on its adapters; `backends.ModelIngressExpander` +
`ingress.ModelIngressSession` (one phase for all the model's adapters). The draw is untouched: a parent runs on the
(model, adapter) it drew. Capacity: the model's `slots x parents_per_job` still binds; its adapters' own cap
defaults to that whole amount (`models.<m>.max_parents_per_adapter` to lower it). Option A specs are unchanged.
Farm side: `tpu/swarm/ray_train/{serving,config}.py` (multi-adapter leases); ingress side:
`{borrowing,run_borrowing,multi_borrowing,local_notrain}.py`. Test + cut-over plan:
`rq4-local/nextgen/MULTILORA_SERVING_TEST.md`.

### Per-adapter hot swap, make-before-break (branch momo-v8-mbb)

MOMO-train publishes a new version of ONE adapter by uploading it to the model ingress with
`previous_lora_name` = the version it replaces (`ingress.ModelIngressSession.replace`). With a spare LoRA slot the swap
never stalls the model's other adapters:

- **Slots.** The ingress runs `local_notrain ... --adapter-tars A B C --adapter-spare-slots 1` (its
  `inference.max_loras` = adapters + 1 = 4) and leases only farms whose profile has `inference.max_loras` >= 4 and
  whose bundle advertises `capabilities.hot_swap`. The engines get `--max-loras 4`.
- **Replace.** The ingress commits the new name at once (the old name is refused for NEW requests, 409, as before;
  the phase stays open; nothing is cancelled except old-version requests whose caller is gone). Each leased farm
  loads the new version into its spare slot (`upload_lora_adapter` with `X-Hot-Swap: 1`: no admission pause, no wait
  for the groups in flight) and serves groups naming it from the farm's acknowledgement on. A group is routed to a
  farm that holds the adapter it names.
- **Old version.** It keeps serving its groups in flight. On each farm it is unloaded
  (`POST /skyrl/v1/unload_lora_adapter`) once none of its groups runs there and none waits for a farm: the spare is
  free again.
- **Second replace while the spare is occupied** (any adapter of the model): committed at once on the ingress; on
  each farm its load waits until a replaced version there is idle and unloaded. Nothing is drained.
- **The upload's answer** comes when the first farm serves the new version (`first_farm_serves`,
  `first_farm_seconds` in the receipt; bound `SKYRL_HOT_SWAP_FIRST_FARM_SECONDS`, default 1500), or at once when
  no farm is leased. What MOMO waits for is unchanged: the receipt's `lora_name` + `sha256`, and the name in
  `/status` `committed_adapters`.
- **Farms leased later / phases begun later** publish the current set (three adapters, current versions).
- **`/status` of the ingress**: `adapter_spare_slots`, `adapter_draining` ({replaced name: its requests still on the
  ingress}), and per farm in `leases[]`: `adapters` (current names served there), `draining_adapters` ({replaced
  name still loaded there: its groups in flight}), `loading_adapters`, `make_before_break`.
- **Fallbacks.** No spare slot (`max_loras` = adapters), or a farm without `capabilities.hot_swap`: the in-place
  swap of commit 8202ec24 (that farm lets all its groups finish first).
- **MOMO side is unchanged**: at a publish the expander still drains / kills its own adapter's generations
  (`train.drain_timeout_seconds`), and a parent asking for a new sampling call on the old version restarts on the new
  one. Hardware gate: `python -m tpu.momo.canary.canary_hotswap`.

Run the CLI with the frozen client's Python, not the controller's: `$R/envs/client/bin/python -m tpu.momo.cli SPEC`
(the controller env lacks chz, ttt_discover's deps and the grading client). For science (circuit) blocks the process
must also see the grading ingress's Ray session (RAY_ADDRESS from its client env; under systemd with PrivateTmp, join
that ingress unit's namespace, e.g. `JoinsNamespaceOf=`). `build()` starts Ray (training_env.connect) before the
signal handlers are installed, and a guard re-installs MOMO's SIGTERM/SIGINT handler if anything replaces it
(ray.init's driver handler exits without the final checkpoint and leaves phases open). One MOMO per out_dir:
`out_dir/.momo.lock` (flock, node-local on GPFS).

Rollouts grade with each model's TTD_EVAL_BACKEND (default `local`, as run_ttd_ensemble) and NUM_CPUS_PER_TASK from
its client env; science envs require `local` and 4 CPUs (checked in `model_spec_from_env`, before any farm is leased).

## Farm path: borrowing phases (tpu/momo/ingress.py)

A remote-only ingress serves `/v1/completions` only from farms leased inside a sampling phase with the committed
adapter published (run_borrowing `_eligible`, multi_borrowing `begin`); without a phase `DirectBaseSamplingClient`
retries forever. Per adapter, `IngressSession`:
- first in-flight job: checks `/status` that `frozen-<sha16>` is committed (the ingress runner commits it at start;
  MOMO uploads only if it is missing, retrying transport errors, 409/429 and 5xx with backoff for 30 min, because an
  upload ends the ingress's open phase and waits for drain); ends a stale phase of an earlier MOMO incarnation; then
  holds `sampling_phase(url, expected_n=children, phase_id='momo-<hash(out_dir, adapter)>-<cycle>')` (begin +
  heartbeat, exactly the frozen client's helper);
- while jobs are in flight: every heartbeat interval checks `/status` still shows the phase; if the ingress lost it
  (restart, concurrent upload) a new phase is begun; a foreign phase is left alone (logged);
- after the last job: ends the phase after `linger` (120 s), so a job dispatched right after does not cycle the farms;
  `run()` ending (done, fatal, SIGTERM) ends every phase at once (`Expander.aclose`);
- a failed or refused begin raises (`sampling_phase(strict=True)`): the job fails and is refunded instead of waiting
  on a phase that was never opened; jobs arriving while a lost phase is reopened wait for the new phase.

Phase end on the ingress (serving.py `end_borrowing`): with `external_pool_admission_lease` off (an external driver),
ending the current phase first cancels every generation request still queued or running on that ingress. The driver
ends a phase only when it has no job left on the adapter, so such requests belong to a dead client; the ingress
shields requests from HTTP disconnects, so without this they kept their farm leases after the phase ended.

Farm holding: `--driver ingress` turns `inference.external_pool_admission_lease` off on its local ingress (the profile
and bootstrap hashes are unchanged: the key is serialized only when off) and does not wait for a first farm, so
`MultiRunBorrower.wanted()` is 0 outside a phase. An adapter holds farms only while MOMO has jobs for it, and inside
a phase the existing demand rules apply (one farm before the first group, farms for the outstanding groups, idle
farms released once generation is done; grading never needs a lease). A SIGKILLed MOMO can leave a phase open; its
ingress then keeps at most one farm until the next MOMO start ends that phase (or the ingress unit is stopped).

## Process environment and grading routing (tpu/momo/cli.py process_environment)

env.step, the completers and the grading transport read os.environ (process-wide). `build()` applies the farm models'
client environments before any env is built: keys must agree across models (else SpecError), except
- per-model keys MOMO handles: TTD_ENSEMBLE_MODELS and TTD_M0_* (into each model's ModelSpec), TTD_ANSWER_MODEL_FAMILY
  (switched per env.step, `backends.answer_family_env`);
- routing keys of one ingress run (RAY_ADDRESS / NAMESPACE / AUTH_*, SKYRL_GRADING_URL / EVENTS / JOURNAL,
  SKYRL_RUN_ID, EXPERIMENT_NAME, TTD_RUN_DIR, TTD_SICK_MARKER), from the spec's `grading_model` (default: first farm
  model), i.e. from the ingress whose client env that model's `client_env` names;
- dropped: SKYRL_BORROWING_URL, TTD_FROZEN_BASE_URL / ADAPTER_TAR, TINKER_BASE_URL, TTD_M0_BASE_URL,
  SKYRL_BORROWING_BASE_MODEL, PYTHONPATH (MOMO talks to each adapter's own ingress), and systemd's per-unit
  variables (INVOCATION_ID, JOURNAL_STREAM, SYSTEMD_EXEC_PID, NOTIFY_SOCKET, WATCHDOG_*, LISTEN_*, ...: cli.SYSTEMD_KEYS).
`out_dir/process-env.json` records the key names (no values), the source file and the ambient keys replaced.

Grading routing (review finding 9, documented, not changed): the grading transport is a process singleton
(`GradingTransport.instance()`, from os.environ), so ALL grading of a block, every model, goes through the grading
ingress: its Ray cluster, its `/skyrl/v1/grading/farms` directory (only the farms IT leases, and only while its
adapter has a phase) and its journal, plus open-grading farms from the registry when SKYRL_OPEN_GRADING=1 (the tvg
profiles set it; the CLI warns otherwise). Per-adapter routing would need a per-call transport in
tpu/science/grading_transport.py (shared live code), so it was not done. If the grading ingress restarts, grading of
in-flight jobs fails or stalls (job timeout): stop MOMO (SIGTERM) and `--resume`.

Erdős: `SKYRL_GRADER_HASH_FILES` must be in the profile's client_env: local_notrain builds the client env with
`environment.workload_environment`, which drops ambient SKYRL_* settings. Without it the local grader hash covers all
of tpu/science and does not match slim math-only farms; the CLI warns (run and `--validate-only`) when problem=erdos
and it is absent. Circuit does not need it.

Ingress liveness: before use, every ready file's pid must run and its url must answer `/status` with the ready file's
instance (a SIGKILLed runner leaves its ready file; a restarted one has a new instance).

## Failure handling (runner.py)

- `job_timeout_seconds` (default 3 h): a hung job is cancelled (its 8 groups with it), refunded, parents released.
  The Inkling shim call runs in a thread and cannot be interrupted; its result is discarded.
- A failed job (exception, timeout, results not matching the job's parents) is refunded; nothing was committed.
- Per model: exponential backoff (`failure_backoff_seconds` 30, doubling, max 30 min) before the model's next job;
  failures of jobs already in flight when a failure happened count once. `max_identical_failures` (8) consecutive
  identical errors (digits ignored) of one model stop the run with that error; `max_failures` (50) bounds the total.
- After the commit, a failure (jobs.jsonl or checkpoint write) stops the run without a refund (never commit + refund).
- Checkpoint every `checkpoint_every` jobs and whenever `run()` exits; the CLI cancels `run()` on SIGTERM/SIGINT and
  exits 143. The Thompson RNG state is in the checkpoint, so a resumed run continues the same stream.
- Jobs dispatched but still queued when `run()` exits are released (parents' pending marks) at exit.

## MOMO-train (optional `train` block; details and status in MOMO_TRAIN.md)
Without a `train` block nothing below applies (v1/v2 behaviour). With one: a barrier after every `every_jobs`
dispatched jobs (in-flight jobs finish, `barrier_timeout_seconds` cancels + refunds the rest; refunds re-dispatch
after the barrier), then one RL update per trainable model with >= `min_jobs` committed jobs since its last update
(parallel), the rest carry; `frozen` / `--frozen-control` skips every update. Trainable kinds: `farm_train`
(`backends.TrainableFarmExpander`: training client from the step-12 state with optimizer, sampling client of the
trainer through the trainer's own ingress in a no-upload phase, `do_train_step_and_get_sampling_client`) and
`tinker` with `train_url` (`HttpTinkerExpander.train` -> shim /train). Trajectory groups: `ParentResult.trajectory`
-> `out_dir/groups/<block>_<incarnation>_<job>.pkl`; per-update rows in `updates.jsonl`, the checkpoint's `train`
and summary.json; `jobs.jsonl` rows of trainable models carry the sampling adapter version (`update`) and `job_ext`.
External job ids '<block>:<incarnation>:<job>' (`runner.JOB_ID`, incarnation +1 per resume) reach the Inkling shim
(trainable adapters only). Each update is bracketed by a checkpointed train intent; --resume replays an interrupted
update with the same job ids before dispatching.

## MOMO v7 (generation only; `selection.rule: tree_adapter_ts`, optional `tree_schedule`)
Approved 2026-12-04. Specs without these keys run exactly as before (pinned by `tests/tpu_momo/test_v7.py`).
The rules are in the `runner.py` docstring ("MOMO v7") and `select.TreeAdapterSelector`; in short:

- **Lever 1, keep trees alive** (`tree_schedule {warmup_steps 3, keep_value 3, keep_gain 1, phase_b_steps 2,
  parents_per_step 16}`; 9 trees, 144 jobs): A = jobs 1-54, every tree runs 3 tree-steps of 16 parents on its OWN
  PUCT (`Pool.scores(tree)`: candidates, rank prior, value scale and T of the tree; `Pool.tree_T` keeps T per tree);
  cut = top 3 trees by best value + the largest warmup gain among the other six, taken once every A job has
  committed; B = jobs 55-70, 2 more tree-steps per kept tree; C = jobs 71-144, the v6 merged-pool `Pool.select`
  (elite slot included). A tree-step is 2 jobs of 8, all of one tree; a tree's next step is selected only after both
  jobs of its previous step committed (strict). Trees run in parallel, so the prefix takes about 5 x the slowest
  batch (Inkling: up to ~55 min each). Not relaxed; relaxing it would mean selecting the next step with the previous
  step's parents still held (needs the pending cap in `select_tree_step`).
- **Lever 2, per-parent Thompson** over (tree, model, adapter): each of a job's 8 slots draws its adapter from its
  parent's tree cells (phases A/B too). Prior mean p0[tree owner] x (1 | rho 0.5), strength k 4, adapters of a
  model equal; an adapter's evidence is pooled over all trees into every cell's prior mean (formula in the class
  docstring; the pooled sums include the cell's own counts, and the prior strength stays k); gamma 0.9 fades a
  cell's counts when that cell is updated.
- **Dispatch**: the job is split by adapter into batches, one `expand(adapter, parents)` each on the adapter's
  expander (TPU: its ingress session; Inkling: one `/sample` per adapter on the shim). The job is the budget unit
  (256 programs) and the commit unit: it commits when its slowest batch is back.
- **Capacity counts parents**: per model `slots x parents_per_job` in flight (4 x 8 = 32, the v6 load), per adapter
  `max_parents_per_adapter` (default 16, at least parents_per_job). The draw never looks at capacity or failures
  (no load balancing: shares follow the posterior only). A drawn job is fixed and waits until all its adapters and
  models have room and none is in backoff; it is never redrawn or reassigned. Each round starts every waiting job
  that fits, oldest first, so a job waiting for Inkling does not block later jobs. Waiting jobs hold their budget,
  parents (pending) and plan slot; they are not checkpointed (drawn again on `--resume`, like jobs in flight).
  `max_waiting_per_model` / `max_block_seconds` are refused; `max_outstanding` (waiting + in flight) defaults
  to 40. A failed batch is retried in place after the model's backoff (no refund, no cell update).
- **jobs.jsonl**: the v6 fields plus `phase`, `tree`, `tree_step`, per-parent `trees`, `models`, `adapters`,
  `win_per_parent`, `wait_seconds` (draw -> dispatch; `seconds` is dispatch -> commit); `model` / `adapter` are '+'-joined tags for mixed jobs.
- **Grading record** (all rules, when the grading result carries it): `ChildResult.grading` = {grading_farm,
  grading_host_class, grading_cpu_model}; kept as `grading` on pool states, and per parent in jobs.jsonl as
  `grading_per_parent` (counts by host class), `best_child_farm`, `best_child_host_class`. Farm models: an env tap
  (`backends._grading_env`, frozen farm expanders only); Inkling: a 5th element per child from the shim
  (`tpu/tinker_inkling/inkling_sample.py`; shims started before this change send 4, so no record).
- **Checkpoint**: cells (faded + raw), phase, cut, each tree's step and its current step's parent lists; jobs of an
  interrupted step run again with the same parents, adapters re-drawn.
- Not run on hardware. Open risks: one adapter can now hold 16 parent groups on its ingress at once; the Inkling shim
  gets up to 32 one-parent `/sample` calls instead of 4 eight-parent ones; AHC grading is mixed v5p / v6e within a
  parent (re-grade finalists on one class before comparing).

## Needs from other sessions
- train-faster: the gen-host pkg bundle (tpu/momo/*.py ship in every code bundle since 97803431; rebuild after these
  changes), launcher units for the 6 ingress runners + `python -m tpu.momo.cli`, placement / math grading capacity.
- train-ink: the Inkling shim (HttpTinkerExpander contract in backends.py).

## Verified only on CPU (fakes); needs hardware
- Phase begin / heartbeat / end against a real ingress: farms acquired on begin, adapter published to them, released
  after the phase; no farm held between jobs (`external_pool_admission_lease` off on the real Ingress / Ray Serve).
- Rollouts parse and grade exactly like the freeze runs with the applied process environment (Ray connect, grading
  transport through the grading ingress, open grading), for Gemma and Qwen in one process.
- Hardware smoke test: 1 block, 2 jobs per model (examples/momo/circuit-b1-smoke.json).
