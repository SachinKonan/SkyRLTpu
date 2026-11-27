# One runtime for Inkling-2-Mini in MOMO (planned; not built)

User decision 2026-11-27: the 6 MOMO blocks run on the tested setup (MOMO -> HttpTinkerExpander -> train-ink's shim
`tpu/tinker_inkling/inkling_sample.py serve` on della-vis1 -> Tinker + grading, reached over an SSH tunnel). In
parallel, build a version where MOMO samples Inkling in-process via Tinker and grades through MOMO's own grading
transport (no vis1 shim, no tunnel), for later runs only, after its own review + smoke. Code is already on one branch
(worktree-momo-scheduler, merge 7db99cce of agent/tinker-inkling-erdos).

## What the Inkling recipe needs that the TPU discover lacks (train-ink, 2026-11-27)
Inkling's pinned discover fork (discover-tinker-inkling, dca72d3 / 0766e24) vs the TPU bundle overlay:
- 8d65c95: `completers.InklingTwoPhaseTokenCompleter` (fixed think budget, then injects the answer phase);
  `renderers` tml_v0 adapter; `misc_utils.get_tokenizer` route for Inkling (TML models have no HF tokenizer;
  tml-renderers package); `dataset_builder.answer_only_code` family 'inkling' (code from the content_text answer
  only; 5f89f1f adds gpt-oss).
- `examples/erdos_min_overlap/env.py`: TTD_ERDOS_LINE_LIMIT (dca72d3), TTD_ERDOS_EVAL_ALIAS (9a5b1f1),
  TTD_ERDOS_ANSWER_RULES (1dfa517, off), TTD_ERDOS_PROMPT_CPUS + seeded grading wrapper (7be4429), prompt fixes (b845f3b).
- `tinker_utils/state.py`: TTD_STATE_PROMPT_LEGACY (9a5b1f1; =1 = upstream start-state text = what TPU runs show).
- `rl/types.py`: TTD_PROMPT_EXTRA_RULE (0766e24; circuit 600-line rule).
- 19e6c11 (train.py): reject_truncated counts fixed-budget cut-offs (training path; check whether sampling needs it).
- Not needed: ensemble.py frozen-sampler / resume / streaming changes.
- Deps: tinker SDK 0.39.x (older rejected by the service) + tml-renderers.

## Process-wide settings that differ (TPU value -> Inkling value); must be scoped per model
MOMO runs every model in one process and env.step / completers read os.environ, so these must be switched per job
(as backends.answer_family_env already does for TTD_ANSWER_MODEL_FAMILY), or passed explicitly:
- Prompt-changing: TTD_ERDOS_LINE_LIMIT (unset -> 600), TTD_ERDOS_PROMPT_CPUS (unset -> 2), TTD_ERDOS_EVAL_ALIAS
  (unset -> 0), TTD_STATE_PROMPT_LEGACY (unset -> 1); circuit TTD_PROMPT_EXTRA_RULE ("Answer length: ...600 lines...").
- Generation: TTD_FIXED_THINK_TOKENS 22000, TTD_FIXED_TOTAL_TOKENS 32000, TTD_FIXED_BUDGET_FIT 1, CONTEXT_WINDOW /
  TTD_M0_CONTEXT_WINDOW / TTD_M0_PHASE1_MAX_TOKENS 65536, TTD_INKLING_EFFORT 0.8, TTD_NATIVE_THINKING_BUDGET 0,
  TTD_QWEN_TWO_PHASE 0, TTD_MIN_THINK_TOKENS 0 (all unset on TPU).
- Answer / reward: TTD_ANSWER_MODEL_FAMILY qwen -> inkling (already scoped); TTD_REJECT_TRUNCATED 1 -> 0 (Inkling keeps
  cut-off children as invalid); circuit TTD_MIN_VALID_PER_GROUP.
- Grading (same as TPU MOMO now): EVAL_TIMEOUT 1100, NUM_CPUS_PER_TASK 2; circuit SCIENCE_PLACEMENT_SUITE=ibm8-proxy-v1,
  HELPER=fast_proxy_v1, STARTS=abuplace-xplace-three-starts-v1, RUNTIME=cpu300-4g-v1, 1 CPU / 4 GiB per case.
- Training-only (ignore): ADV_*, LOSS_FN, OPTIM_EARLY, FB_*, LEAGUE_PIPELINE, KL_*, M0_TRAIN_MAX_SEQ.

## Build steps
1. Bring the listed discover changes into the TPU discover (one discover for both), behind their env switches so TPU
   behaviour is unchanged when unset; TPU parity test (prompts byte-identical for TPU models).
2. `InklingExpander` in tpu/momo/backends.py: per-job env scope (prompt / generation / answer keys above),
   InklingTwoPhaseTokenCompleter sampling via a Tinker sampling client, grading via the same env.step path as
   FarmExpander; published-adapter key rotation (inkling_sample._pick_key).
3. Tinker API keys on the gen hosts (user decision needed: today keys live only on della-vis1).
4. Tests; Fable + Codex review; a 3-model smoke comparing Inkling valid rates with the shim path.
