# MOMO runner (arm E) — design note

Method (proposal v6, rq4-local/rebut/analysis/design_forest/main_v6.tex §MOMO): merge a block's 9 step-12 trees into
one PUCT pool; asynchronous jobs of 8 parents x 32 children; parents by PUCT with virtual loss (pending jobs count as
visits, pending cap per state, at most one parent per lineage within a job); adapter by hierarchical Thompson sampling
(own-model / other-model parent records, prior = the model's pooled record, strength K); budget = 39 steps x 512
programs per block, charged at dispatch, failed jobs refunded.

## Map to existing code (deployed tvg snapshot: rq4-local/tvg/momo/src-snapshot/pkg)

| MOMO step | reused | new |
|---|---|---|
| load trees | snapshot format of `ttt_discover.tinker_utils.sampler.PUCTSampler._save` (states, initial_states, puct_n, puct_m, puct_T) | `pool.Pool.from_trees`: union of states, n summed, m max, T summed; writer = `state.origin` (set by the ensemble's member_tag: 'gemma' / 'qwen' / 'muse'), else the tree owner |
| select parents | PUCTSampler.sample_states score, rank prior, scale, elite slot, full-lineage blocking — reimplemented line for line on dicts | virtual loss (`n + pending`, `T + pending total`), pending cap, `reserve` / `release` |
| choose adapter | — | `select.ThompsonSelector` |
| sample | `ttt_discover.rl.ensemble.DirectBaseSamplingClient` (remote-only ingress `/v1/completions`, thinking budget audit) + the frozen-adapter upload of `_frozen_adapter_client` (`/skyrl/v1/upload_lora_adapter`, name `frozen-<sha16>`) | `backends.FarmExpander` |
| rollout + parse + grade | `ttt_discover.rl.train.do_group_rollout_and_filter_constant_reward` (per-model two-phase completers: Gemma / Muse / Qwen), `SingleProblemDataset._make_env_group_builder`, env.step (answer-only code parsing via TTD_ANSWER_ONLY_CODE / TTD_ANSWER_MODEL_FAMILY, grading transport incl. open grading), `state_from_dict` | `backends.CaptureSampler` (env writes children to it instead of a PUCT sampler) |
| commit | PUCTSampler.update_states semantics: m = max child, n += 1 for parent + listed ancestors, T += 1, top-k (2) children per parent, dedup by code, buffer trim by value | `Pool.commit` (+ writer/tree tags on new states) |
| Inkling | train-ink's Tinker client (`TTD_FROZEN_SAMPLER_PATH`, tml_v0, InklingTwoPhaseTokenCompleter, answer_only_code 'inkling') | `backends.TinkerExpander` around a per-job `inkling_sample` wrapper |
| run / resume | — | `runner.MomoRunner`: dispatcher + one worker per model slot, per-model queues, checkpoint (pool + records + counters) every N jobs, `resume` |

## Multi-model / multi-adapter in one process — cheapest path

The live runner (local_notrain) serves ONE model and ONE adapter per run: one ingress, one farm target, one
`TTD_FROZEN_ADAPTER_TAR`. The ingress refuses a second adapter unless `inference.max_loras` > 1
(serving.py upload_adapter: "adapter capacity reached"); all tvg profiles leave max_loras at the default.

Option A (recommended, no change to live code): one ingress per (model, adapter) — 3 Gemma/Muse + 3 Qwen ingresses for
a block — each started by local_notrain in an "ingress only" mode (start_ingress + the farm lease loop, no client
child), each with its own farm target. MOMO's FarmExpander gets `ingress_for[adapter] = url`. Cost: 6 small Ray
controller processes on the gen host; farm leases split per adapter (Thompson shifts load between adapters, so a lease
policy that lends idle farms between a model's ingresses helps; first version: equal static split).

Option B: one ingress per model with `inference.max_loras = 3` (farms must also serve 3 LoRAs at once; multi-LoRA
n=8 was proven on v5p/v6e farms in Nov). Fewer processes, shared leases, but changes the farm launch config.

## Needs from other sessions
- train-faster: (1) an ingress-only mode for local_notrain (or confirm Option B farm config), (2) a pkg bundle built
  from pinned submodules including tpu/momo, installed as a separate pkg dir on the gen host, (3) a launcher unit that
  runs `python -m tpu.momo.cli` (to be written) with the same client environment as a frozen run (PYTHONPATH, HF_HOME,
  SKYRL_OPEN_GRADING / SKYRL_GRADING_REGISTRY, SKYRL_GRADER_HASH_FILES, TTD_* answer parsing), (4) placement /
  math grading capacity for the block.
- train-ink: the per-job `inkling_sample(parent_states, sampler_path, api_key, n)` wrapper (interface in backends.py).

## Not yet done
- `tpu/momo/cli.py` (load block spec: tree paths + owners, adapter tars / sampler paths, model specs from the tvg
  profiles' client_env; build the expanders; run; write outputs) — straightforward once the launch mode is agreed.
- Hardware smoke test: 1 block, 2 jobs per model, checking that rollouts parse and grade exactly like the freeze runs.
